"""Stable online gradient-noise-scale and critical-batch estimation.

For two independent microbatch-mean gradient estimates ``g1`` and ``g2`` of
the same objective,

    E[g1 · g2] = ||E[g]||²
    E[0.5 * b * ||g1 - g2||²] = tr(Cov(per-example gradient))

where ``b`` is the number of examples in either microbatch.  Their ratio is
the simple gradient noise scale, also called the critical batch size.

This module deliberately keeps the pair statistics on the accelerator until
``DeviceObservationBuffer`` drains several rows in one transfer.  It also
stores the EMA in a shared logarithmic scale, so a finite large gradient
cannot overflow merely because its squared magnitude is represented.

The training-loop integration contract is:

1. Backpropagate microbatch means using the normal accumulation loss scale.
2. Read the gradient sketch after microbatch one and microbatch two.
3. Call :func:`gradient_pair_statistics` with
   ``gradient_multiplier=accumulation_steps`` (and the sketch's
   ``sum_estimator_multiplier`` when estimating full-gradient sums).
4. Append the result and the device-resident clipping predicate to
   :class:`DeviceObservationBuffer`.
5. At ``config.device_update_interval``, drain once and pass the rows to
   :meth:`OnlineCriticalBatchEstimator.update_many`.

An observation from a clipped optimizer step must be marked ``clipped``:
gradient clipping is nonlinear, so an unclipped pair moment is not an
observation of the gradient actually consumed by that optimizer step.
"""

from __future__ import annotations

import bisect
import math
import random
import sys
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import torch

from src.terminal_host import terminal_host_values


PAIR_STATISTIC_WIDTH = 5
SIGNAL_INDEX = 0
NOISE_INDEX = 1
ENERGY_INDEX = 2
LOG_SCALE_SQUARED_INDEX = 3
FINITE_INDEX = 4


class CriticalBatchConfig:
    """All estimator and batch-policy choices that affect an experiment.

    Every policy number is required so that a run cannot silently inherit a
    hidden EMA, warmup, transfer cadence, or batch bound.
    """

    def __init__(
        self,
        *,
        rate_bins: int,
        sketch_coordinates: int,
        sketch_seed: int,
        device_update_interval: int,
        ema_new_weight: float,
        minimum_effective_observations: float,
        minimum_signal_reliability: float,
        target_ratio: float,
        initial_effective_batch: int,
        minimum_effective_batch: int,
        maximum_effective_batch: int,
        maximum_target_change_factor: float,
    ) -> None:
        self.rate_bins = rate_bins
        self.sketch_coordinates = sketch_coordinates
        self.sketch_seed = sketch_seed
        self.device_update_interval = device_update_interval
        self.ema_new_weight = ema_new_weight
        self.minimum_effective_observations = minimum_effective_observations
        self.minimum_signal_reliability = minimum_signal_reliability
        self.target_ratio = target_ratio
        self.initial_effective_batch = initial_effective_batch
        self.minimum_effective_batch = minimum_effective_batch
        self.maximum_effective_batch = maximum_effective_batch
        self.maximum_target_change_factor = maximum_target_change_factor
        if self.rate_bins <= 0:
            raise ValueError("rate_bins must be positive")
        if self.sketch_coordinates <= 0:
            raise ValueError("sketch_coordinates must be positive")
        if self.device_update_interval <= 0:
            raise ValueError("device_update_interval must be positive")
        if not 0.0 < self.ema_new_weight <= 1.0:
            raise ValueError("ema_new_weight must lie in (0, 1]")
        if self.minimum_effective_observations <= 0.0:
            raise ValueError(
                "minimum_effective_observations must be positive"
            )
        maximum_ema_observations = (
            2.0 - self.ema_new_weight
        ) / self.ema_new_weight
        if self.minimum_effective_observations > maximum_ema_observations:
            raise ValueError(
                "minimum_effective_observations exceeds the EMA's "
                f"asymptotic effective sample size {maximum_ema_observations}"
            )
        if not 0.0 <= self.minimum_signal_reliability <= 1.0:
            raise ValueError(
                "minimum_signal_reliability must lie in [0, 1]"
            )
        if not math.isfinite(self.target_ratio) or self.target_ratio <= 0.0:
            raise ValueError("target_ratio must be finite and positive")
        if self.minimum_effective_batch <= 0:
            raise ValueError("minimum_effective_batch must be positive")
        if self.maximum_effective_batch < self.minimum_effective_batch:
            raise ValueError(
                "maximum_effective_batch must not be below the minimum"
            )
        if not (
            self.minimum_effective_batch
            <= self.initial_effective_batch
            <= self.maximum_effective_batch
        ):
            raise ValueError("initial_effective_batch must lie within bounds")
        if (
            not math.isfinite(self.maximum_target_change_factor)
            or self.maximum_target_change_factor < 1.0
        ):
            raise ValueError(
                "maximum_target_change_factor must be finite and at least 1"
            )

class GradientPairObservation(NamedTuple):
    """Host representation of one normalized pair of gradient moments.

    ``signal``, ``noise``, and ``energy`` are mantissas sharing the physical
    scale ``exp(log_scale_squared)``.  The common scale cancels from the
    critical-batch ratio.
    """

    signal: float
    noise: float
    energy: float
    log_scale_squared: float
    finite: bool

    @classmethod
    def from_row(cls, values: Sequence[float]) -> "GradientPairObservation":
        if len(values) != PAIR_STATISTIC_WIDTH:
            raise ValueError(
                f"gradient statistic row needs {PAIR_STATISTIC_WIDTH} values"
            )
        return cls(
            signal=float(values[SIGNAL_INDEX]),
            noise=float(values[NOISE_INDEX]),
            energy=float(values[ENERGY_INDEX]),
            log_scale_squared=float(values[LOG_SCALE_SQUARED_INDEX]),
            finite=bool(values[FINITE_INDEX]),
        )


class BufferedGradientPair(NamedTuple):
    rate_bin: int
    observation: GradientPairObservation
    clipped: bool


class CriticalBatchReport(NamedTuple):
    """Serializable report for one independently adapted rate bin."""

    rate_bin: int
    identifiable: bool
    critical_batch: float | None
    log_critical_batch: float | None
    critical_batch_exceeds_float_range: bool
    target_effective_batch: int
    accepted_observations: int
    effective_observations: float
    rejected_clipped: int
    rejected_nonfinite: int
    rejected_uninformative: int
    signal_reliability: float | None
    signal_to_energy: float | None
    noise_to_energy: float | None
    log_gradient_energy: float | None

    def as_dict(self) -> dict[str, int | float | bool | None]:
        return self._asdict()


class _RateState:
    def __init__(
        self,
        target: int,
        accepted: int = 0,
        rejected_clipped: int = 0,
        rejected_nonfinite: int = 0,
        rejected_uninformative: int = 0,
        reference_log_scale: float | None = None,
        signal: float = 0.0,
        signal_absolute: float = 0.0,
        noise: float = 0.0,
        energy: float = 0.0,
        squared_weight_sum: float = 0.0,
    ) -> None:
        self.target = target
        self.accepted = accepted
        self.rejected_clipped = rejected_clipped
        self.rejected_nonfinite = rejected_nonfinite
        self.rejected_uninformative = rejected_uninformative
        self.reference_log_scale = reference_log_scale
        self.signal = signal
        self.signal_absolute = signal_absolute
        self.noise = noise
        self.energy = energy
        self.squared_weight_sum = squared_weight_sum


def gradient_pair_statistics(
    first_gradient: torch.Tensor,
    accumulated_two_gradients: torch.Tensor,
    *,
    microbatch_examples: int,
    gradient_multiplier: float,
) -> torch.Tensor:
    """Compute normalized pair moments without synchronizing the accelerator.

    The last tensor dimension is interpreted as sketched gradient coordinates;
    arbitrary leading dimensions are supported for batched measurements.

    ``first_gradient`` is the gradient after the first microbatch and
    ``accumulated_two_gradients`` is the gradient after the second.  If the
    training loss was divided by ``accumulation_steps``, pass that count as
    ``gradient_multiplier``.  This restores a consistent microbatch-mean unit
    before observations collected under different accumulation counts enter
    the same EMA.
    """

    if microbatch_examples <= 0:
        raise ValueError("microbatch_examples must be positive")
    if not math.isfinite(gradient_multiplier) or gradient_multiplier <= 0.0:
        raise ValueError("gradient_multiplier must be finite and positive")
    if first_gradient.shape != accumulated_two_gradients.shape:
        raise ValueError("gradient sketches must have equal shapes")
    if first_gradient.ndim == 0 or first_gradient.shape[-1] == 0:
        raise ValueError("gradient sketches need a coordinate dimension")
    if first_gradient.device != accumulated_two_gradients.device:
        raise ValueError("gradient sketches must share a device")

    first = first_gradient.detach().float()
    second = accumulated_two_gradients.detach().float() - first
    finite = torch.isfinite(first).all(dim=-1) & torch.isfinite(second).all(
        dim=-1
    )
    scale = torch.maximum(
        first.abs().amax(dim=-1),
        second.abs().amax(dim=-1),
    )
    safe_scale = torch.where(
        finite & (scale > 0.0),
        scale,
        torch.ones_like(scale),
    )
    normalized_first = torch.nan_to_num(
        first / safe_scale.unsqueeze(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    normalized_second = torch.nan_to_num(
        second / safe_scale.unsqueeze(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    signal = (normalized_first * normalized_second).sum(dim=-1)
    noise = (
        (normalized_first - normalized_second)
        .square()
        .sum(dim=-1)
        .mul(0.5 * microbatch_examples)
    )
    energy = 0.5 * (
        normalized_first.square().sum(dim=-1)
        + normalized_second.square().sum(dim=-1)
    )
    log_scale_squared = 2.0 * (
        safe_scale.log() + math.log(gradient_multiplier)
    )
    return torch.stack(
        (
            signal,
            noise,
            energy,
            log_scale_squared,
            finite.to(signal.dtype),
        ),
        dim=-1,
    ).detach()


class GradientCoordinateSketch:
    """A fixed uniform coordinate sample of trainable parameter gradients.

    Sampling is without replacement and controlled by the externally recorded
    seed.  ``sum_estimator_multiplier`` converts sampled gradient coordinates
    into an unbiased estimate of full-coordinate quadratic sums when supplied
    as part of :func:`gradient_pair_statistics`' ``gradient_multiplier``.
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        *,
        coordinates: int,
        seed: int,
    ) -> None:
        if coordinates <= 0:
            raise ValueError("coordinates must be positive")
        self.parameters = [
            parameter for parameter in parameters if parameter.requires_grad
        ]
        if not self.parameters:
            raise ValueError("gradient sketch needs trainable parameters")
        devices = {parameter.device for parameter in self.parameters}
        if len(devices) != 1:
            raise ValueError("gradient sketch parameters must share a device")
        sizes = [parameter.numel() for parameter in self.parameters]
        self.total_coordinates = sum(sizes)
        self.coordinates = min(coordinates, self.total_coordinates)
        selected = sorted(
            random.Random(seed).sample(
                range(self.total_coordinates),
                self.coordinates,
            )
        )
        boundaries = []
        total = 0
        for size in sizes:
            total += size
            boundaries.append(total)
        local_indices: list[list[int]] = [
            [] for _ in self.parameters
        ]
        for position in selected:
            parameter_index = bisect.bisect_right(boundaries, position)
            start = (
                0 if parameter_index == 0 else boundaries[parameter_index - 1]
            )
            local_indices[parameter_index].append(position - start)
        self._selections = [
            torch.tensor(
                indices,
                dtype=torch.long,
                device=parameter.device,
            )
            for parameter, indices in zip(self.parameters, local_indices)
        ]
        self.sum_estimator_multiplier = math.sqrt(
            self.total_coordinates / self.coordinates
        )

    def read(
        self,
        gradients: Iterable[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        sources = (
            tuple(parameter.grad for parameter in self.parameters)
            if gradients is None
            else tuple(gradients)
        )
        pieces = []
        for parameter, gradient, indices in zip(
            self.parameters,
            sources,
            self._selections,
        ):
            if indices.numel() == 0:
                continue
            if gradient is None:
                pieces.append(
                    parameter.new_zeros(
                        indices.numel(),
                        dtype=torch.float32,
                    )
                )
            else:
                pieces.append(
                    gradient.detach().reshape(-1).index_select(
                        0,
                        indices,
                    ).float()
                )
        return torch.cat(pieces).detach()


class DeviceObservationBuffer:
    """Buffer compact statistic rows and drain them with one periodic D2H copy."""

    def __init__(self, config: CriticalBatchConfig) -> None:
        self.update_interval = config.device_update_interval
        self._statistics: list[torch.Tensor] = []
        self._clipped: list[torch.Tensor] = []
        self._rate_bins: list[int] = []
        self._count = 0
        self._device: torch.device | None = None

    def __len__(self) -> int:
        return self._count

    @property
    def ready(self) -> bool:
        return self._count >= self.update_interval

    def append(
        self,
        statistics: torch.Tensor,
        *,
        rate_bins: int | Sequence[int],
        clipped: bool | torch.Tensor,
    ) -> None:
        """Append one or more device rows without reading a device scalar."""

        if statistics.ndim == 1:
            rows = statistics.reshape(1, -1)
        else:
            rows = statistics.reshape(-1, statistics.shape[-1])
        if rows.shape[-1] != PAIR_STATISTIC_WIDTH:
            raise ValueError(
                f"statistics need width {PAIR_STATISTIC_WIDTH}"
            )
        count = rows.shape[0]
        if isinstance(rate_bins, int):
            if count != 1:
                raise ValueError("batched statistics need one rate bin per row")
            bins = [rate_bins]
        else:
            bins = [int(value) for value in rate_bins]
            if len(bins) != count:
                raise ValueError("rate bin count must match statistic rows")
        if isinstance(clipped, torch.Tensor):
            if clipped.device != rows.device:
                raise ValueError("clipping predicate must share the row device")
            clip_rows = clipped.detach().reshape(-1)
            if clip_rows.numel() == 1:
                clip_rows = clip_rows.expand(count)
            elif clip_rows.numel() != count:
                raise ValueError(
                    "clipping predicate count must match statistic rows"
                )
            clip_rows = clip_rows.to(dtype=torch.float32)
        else:
            clip_rows = torch.full(
                (count,),
                float(clipped),
                dtype=torch.float32,
                device=rows.device,
            )
        if self._device is None:
            self._device = rows.device
        elif rows.device != self._device:
            raise ValueError("buffered statistic rows must share a device")
        self._statistics.append(rows.detach())
        self._clipped.append(clip_rows)
        self._rate_bins.extend(bins)
        self._count += count

    def drain(self, *, force: bool = False) -> list[BufferedGradientPair]:
        """Transfer all pending rows once when the configured cadence is met."""

        if not self._statistics or (not force and not self.ready):
            return []
        packed = terminal_host_values(
            torch.cat(
                (
                    torch.cat(self._statistics, dim=0),
                    torch.cat(self._clipped, dim=0).unsqueeze(-1),
                ),
                dim=-1,
            )
        )
        rate_bins = self._rate_bins
        self._statistics = []
        self._clipped = []
        self._rate_bins = []
        self._count = 0
        self._device = None
        return [
            BufferedGradientPair(
                rate_bin=rate_bin,
                observation=GradientPairObservation.from_row(
                    row[:PAIR_STATISTIC_WIDTH]
                ),
                clipped=bool(row[PAIR_STATISTIC_WIDTH]),
            )
            for rate_bin, row in zip(rate_bins, packed)
        ]


class OnlineCriticalBatchEstimator:
    """Independent robust EMA and bounded batch policy for each rate bin."""

    def __init__(self, config: CriticalBatchConfig) -> None:
        self.config = config
        self._states = [
            _RateState(target=config.initial_effective_batch)
            for _ in range(config.rate_bins)
        ]

    def _state(self, rate_bin: int) -> _RateState:
        if not 0 <= rate_bin < self.config.rate_bins:
            raise ValueError(f"rate bin {rate_bin} is out of range")
        return self._states[rate_bin]

    def update(
        self,
        rate_bin: int,
        observation: GradientPairObservation,
        *,
        clipped: bool,
    ) -> CriticalBatchReport:
        state = self._state(rate_bin)
        if clipped:
            state.rejected_clipped += 1
            return self.report(rate_bin)
        values = (
            observation.signal,
            observation.noise,
            observation.energy,
            observation.log_scale_squared,
        )
        if not observation.finite or not all(
            math.isfinite(value) for value in values
        ):
            state.rejected_nonfinite += 1
            return self.report(rate_bin)
        if observation.energy <= 0.0 or observation.noise < 0.0:
            state.rejected_uninformative += 1
            return self.report(rate_bin)
        self._update_moments(state, observation)
        self._update_target(state)
        return self.report(rate_bin)

    def update_many(
        self,
        observations: Iterable[BufferedGradientPair],
    ) -> list[CriticalBatchReport]:
        return [
            self.update(
                item.rate_bin,
                item.observation,
                clipped=item.clipped,
            )
            for item in observations
        ]

    def _update_moments(
        self,
        state: _RateState,
        observation: GradientPairObservation,
    ) -> None:
        alpha = self.config.ema_new_weight
        if state.reference_log_scale is None or alpha == 1.0:
            state.reference_log_scale = observation.log_scale_squared
            state.signal = observation.signal
            state.signal_absolute = abs(observation.signal)
            state.noise = observation.noise
            state.energy = observation.energy
            state.squared_weight_sum = 1.0
        else:
            old_log_weight = (
                state.reference_log_scale + math.log1p(-alpha)
            )
            new_log_weight = (
                observation.log_scale_squared + math.log(alpha)
            )
            reference = max(old_log_weight, new_log_weight)
            old_factor = math.exp(old_log_weight - reference)
            new_factor = math.exp(new_log_weight - reference)
            state.signal = (
                old_factor * state.signal
                + new_factor * observation.signal
            )
            state.signal_absolute = (
                old_factor * state.signal_absolute
                + new_factor * abs(observation.signal)
            )
            state.noise = (
                old_factor * state.noise
                + new_factor * observation.noise
            )
            state.energy = (
                old_factor * state.energy
                + new_factor * observation.energy
            )
            state.reference_log_scale = reference
            state.squared_weight_sum = (
                (1.0 - alpha) ** 2 * state.squared_weight_sum
                + alpha**2
            )
        state.accepted += 1

    def _identifiable(self, state: _RateState) -> bool:
        if state.accepted == 0 or state.signal <= 0.0:
            return False
        if self._effective_observations(state) < (
            self.config.minimum_effective_observations
        ):
            return False
        reliability = state.signal / state.signal_absolute
        return reliability >= self.config.minimum_signal_reliability

    @staticmethod
    def _effective_observations(state: _RateState) -> float:
        if state.squared_weight_sum <= 0.0:
            return 0.0
        return 1.0 / state.squared_weight_sum

    def _update_target(self, state: _RateState) -> None:
        if not self._identifiable(state) or state.noise <= 0.0:
            return
        log_proposed = (
            math.log(state.noise)
            - math.log(state.signal)
            + math.log(self.config.target_ratio)
        )
        minimum = self.config.minimum_effective_batch
        maximum = self.config.maximum_effective_batch
        if log_proposed <= math.log(minimum):
            proposed = minimum
        elif log_proposed >= math.log(maximum):
            proposed = maximum
        else:
            proposed = math.ceil(math.exp(log_proposed))
        factor = self.config.maximum_target_change_factor
        lower = max(minimum, math.ceil(state.target / factor))
        upper = min(maximum, math.floor(state.target * factor))
        state.target = min(upper, max(lower, proposed))

    def report(self, rate_bin: int) -> CriticalBatchReport:
        state = self._state(rate_bin)
        effective = self._effective_observations(state)
        if state.accepted == 0:
            return CriticalBatchReport(
                rate_bin=rate_bin,
                identifiable=False,
                critical_batch=None,
                log_critical_batch=None,
                critical_batch_exceeds_float_range=False,
                target_effective_batch=state.target,
                accepted_observations=0,
                effective_observations=0.0,
                rejected_clipped=state.rejected_clipped,
                rejected_nonfinite=state.rejected_nonfinite,
                rejected_uninformative=state.rejected_uninformative,
                signal_reliability=None,
                signal_to_energy=None,
                noise_to_energy=None,
                log_gradient_energy=None,
            )
        reliability = (
            None
            if state.signal_absolute <= 0.0
            else state.signal / state.signal_absolute
        )
        identifiable = self._identifiable(state)
        log_critical = None
        critical = None
        overflow = False
        if identifiable and state.noise > 0.0:
            log_critical = math.log(state.noise) - math.log(state.signal)
            overflow = log_critical > math.log(sys.float_info.max)
            if not overflow:
                critical = math.exp(log_critical)
        log_energy = (
            None
            if state.energy <= 0.0
            else state.reference_log_scale + math.log(state.energy)
        )
        return CriticalBatchReport(
            rate_bin=rate_bin,
            identifiable=identifiable,
            critical_batch=critical,
            log_critical_batch=log_critical,
            critical_batch_exceeds_float_range=overflow,
            target_effective_batch=state.target,
            accepted_observations=state.accepted,
            effective_observations=effective,
            rejected_clipped=state.rejected_clipped,
            rejected_nonfinite=state.rejected_nonfinite,
            rejected_uninformative=state.rejected_uninformative,
            signal_reliability=reliability,
            signal_to_energy=(
                None if state.energy <= 0.0 else state.signal / state.energy
            ),
            noise_to_energy=(
                None if state.energy <= 0.0 else state.noise / state.energy
            ),
            log_gradient_energy=log_energy,
        )

    def state_dict(self) -> dict:
        return {
            "config": self.config.__dict__.copy(),
            "rate_states": [state.__dict__.copy() for state in self._states],
        }

    @classmethod
    def from_state_dict(cls, values: dict) -> "OnlineCriticalBatchEstimator":
        estimator = cls(CriticalBatchConfig(**values["config"]))
        states = values["rate_states"]
        if len(states) != estimator.config.rate_bins:
            raise ValueError("state rate-bin count does not match config")
        estimator._states = [_RateState(**state) for state in states]
        return estimator
