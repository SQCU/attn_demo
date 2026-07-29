"""Normalization primitives without modality or layout assumptions."""

from __future__ import annotations

import math

import torch


class RMSPostNorm(torch.nn.Module):
    """RMS-normalize a completed update along its final vector dimension.

    The module is intentionally ignorant of residual layout and sequence
    meaning. Callers compose the update they want and apply this module after
    that composition. Moments use fp32 for low-precision inputs and retain
    fp64 when the input is fp64.
    """

    def __init__(
        self,
        width: int,
        *,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if width <= 0:
            raise ValueError("RMS post-normalization width must be positive")
        if eps <= 0.0:
            raise ValueError("RMS post-normalization epsilon must be positive")
        self.width = int(width)
        self.eps = float(eps)
        if elementwise_affine:
            self.weight = torch.nn.Parameter(torch.ones(self.width))
        else:
            self.register_parameter("weight", None)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(values):
            raise TypeError("RMS post-normalization requires floating values")
        if values.ndim == 0 or values.shape[-1] != self.width:
            raise ValueError(
                f"RMS post-normalization expects final width {self.width}"
            )
        moment_dtype = (
            torch.float64
            if values.dtype == torch.float64
            else torch.float32
        )
        working = values.to(dtype=moment_dtype)
        inverse_rms = torch.rsqrt(
            working.square().mean(dim=-1, keepdim=True) + self.eps
        )
        normalized = values * inverse_rms.to(dtype=values.dtype)
        if self.weight is not None:
            normalized = normalized * self.weight.to(dtype=values.dtype)
        return normalized


class CausalSourceRelativeRMSGate(torch.nn.Module):
    """Bound one causal learned update in the prefix-RMS units of its source.

    A small output-projection initialization does not make a residual update
    small when an upstream normalization has already removed the source
    magnitude.  This operator instead gives the update an explicit relative
    scale:

    ``gate * update_i * source_scale_i / update_scale_i``

    where ``update_scale_i`` is the largest of the regularized raw-update
    prefix RMS, its current-position RMS, and the regularized source-prefix
    RMS.  ``source_scale`` is the zero-preserving soft RMS

    ``source_power / sqrt(source_power + eps**2)``.

    It approaches ordinary RMS away from the numerical floor, is exactly zero
    for an exactly zero source, and has a finite zero derivative there.
    Consequently every output position has RMS no greater than
    ``abs(gate) * prefix_rms(source)_i``; a late raw-update spike cannot acquire
    a square-root-of-prefix amplification.

    The source floor is also a Jacobian condition.  A nearly zero raw update
    is not magnified to a nonzero source radius, where its direction would be
    undefined and tangential gradients would scale as the reciprocal of its
    tiny norm.  Nor does the RMS epsilon invent a nonzero scale for an exactly
    zero source.  A weak update instead receives at most the effective gate's
    local gain and must learn a meaningful magnitude before using the full
    normalized branch budget.

    The quotient removes the update network's otherwise unconstrained global
    scale gauge.  The scalar gate retains isotropic coefficient units and can
    initialize an additive coupling at exact identity (zero) or at a
    source-relative near-identity (small nonzero).  The learned effective gate
    itself is constrained to a configured trust region:

    ``gate = maximum_update_fraction * tanh(gate_coordinate)``.

    This separates residual-branch conditioning from output-projection scale
    and prevents a scalar Adam update from turning a near-identity coupling
    into a large shear in a few steps.

    Prefix moments are the causal analogue of the successful reference's
    whole-sequence RMS quotient.  Away from the numerical floor, the last
    position approaches the same sequence-and-feature RMS statistic, while
    every earlier position uses only itself and preceding positions.  This
    preserves strict serialization causality and still lets a nonempty prefix
    drive learned completion into a zero-filled suffix.
    """

    def __init__(
        self,
        *,
        gate_initialization: float,
        maximum_update_fraction: float,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not math.isfinite(gate_initialization):
            raise ValueError(
                "source-relative RMS gate initialization must be finite"
            )
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("source-relative RMS epsilon must be positive")
        if (
            not math.isfinite(maximum_update_fraction)
            or maximum_update_fraction <= 0.0
            or maximum_update_fraction >= 1.0
        ):
            raise ValueError(
                "maximum update fraction must be finite and lie in (0, 1)"
            )
        if abs(gate_initialization) >= maximum_update_fraction:
            raise ValueError(
                "gate initialization magnitude must be below its maximum "
                "update fraction"
            )
        coordinate_initialization = math.atanh(
            gate_initialization / maximum_update_fraction
        )
        self.gate_coordinate = torch.nn.Parameter(
            torch.tensor(float(coordinate_initialization))
        )
        self.gate_initialization = float(gate_initialization)
        self.maximum_update_fraction = float(maximum_update_fraction)
        self.eps = float(eps)

    def _prefix_power(self, values: torch.Tensor) -> torch.Tensor:
        moment_dtype = (
            torch.float64
            if values.dtype == torch.float64
            else torch.float32
        )
        working = values.to(dtype=moment_dtype)
        per_position_square = working.square().mean(
            dim=-1,
            keepdim=True,
        )
        sequence = values.shape[-2]
        counts = torch.arange(
            1,
            sequence + 1,
            dtype=moment_dtype,
            device=values.device,
        ).reshape((1,) * (values.ndim - 2) + (sequence, 1))
        return per_position_square.cumsum(dim=-2).div(counts)

    def _position_power(self, values: torch.Tensor) -> torch.Tensor:
        moment_dtype = (
            torch.float64
            if values.dtype == torch.float64
            else torch.float32
        )
        working = values.to(dtype=moment_dtype)
        return working.square().mean(dim=-1, keepdim=True)

    def _regularized_rms(self, power: torch.Tensor) -> torch.Tensor:
        return power.add(self.eps * self.eps).sqrt()

    def _signal_rms(self, power: torch.Tensor) -> torch.Tensor:
        """A zero-preserving RMS with a finite Jacobian at zero."""
        return power / self._regularized_rms(power)

    def effective_gate(self) -> torch.Tensor:
        working = self.gate_coordinate.float()
        return self.maximum_update_fraction * torch.tanh(working)

    def forward(
        self,
        source: torch.Tensor,
        update: torch.Tensor,
    ) -> torch.Tensor:
        if source.shape != update.shape:
            raise ValueError(
                "source-relative RMS gate requires equal source/update shapes"
            )
        if source.ndim < 2:
            raise ValueError(
                "source-relative RMS gate requires sequence and feature axes"
            )
        if not torch.is_floating_point(source) or not torch.is_floating_point(
            update
        ):
            raise TypeError(
                "source-relative RMS gate requires floating source and update"
            )
        if source.dtype != update.dtype:
            raise TypeError(
                "source-relative RMS gate requires matching source/update dtypes"
            )
        source_power = self._prefix_power(source)
        source_rms = self._regularized_rms(source_power)
        source_scale = self._signal_rms(source_power)
        update_prefix_rms = self._regularized_rms(
            self._prefix_power(update)
        )
        update_position_rms = self._regularized_rms(
            self._position_power(update)
        )
        update_scale = torch.maximum(
            torch.maximum(
                update_prefix_rms,
                update_position_rms,
            ),
            source_rms,
        )
        scale = (
            self.effective_gate().to(dtype=source_scale.dtype)
            * source_scale
            / update_scale
        )
        return (
            update.to(dtype=scale.dtype) * scale
        ).to(dtype=update.dtype)

    def extra_repr(self) -> str:
        return (
            f"gate_initialization={self.gate_initialization:g}, "
            f"maximum_update_fraction={self.maximum_update_fraction:g}, "
            f"eps={self.eps:g}, reduction=causal_prefix_sequence_and_feature"
        )
