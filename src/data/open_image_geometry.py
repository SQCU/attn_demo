"""Deterministic image geometry with unbounded dyadic depth support."""

from collections.abc import Mapping
from dataclasses import dataclass
import math


MASK64 = (1 << 64) - 1


def _mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


@dataclass(frozen=True, slots=True)
class SampledDyadicImageGeometry:
    """One exact layout draw before channel and transform typing."""

    height: int
    width: int
    levels: int

    @property
    def scale_count(self) -> int:
        return self.levels + 1


@dataclass(frozen=True, slots=True)
class OpenDyadicImageGeometry:
    """Sample mixed depths without naming a largest image resolution.

    With an online frontier, half of draws use the newest admitted depth and
    geometrically fewer draws use each shallower depth. Without a frontier,
    the same geometric law extends upward from ``minimum_levels`` and has
    unbounded support. Spatial dimensions are constructed from a small
    approximation plane and are therefore exactly divisible by every sampled
    dyadic level.
    """

    target_coarsest_dimension: int
    minimum_levels: int
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    depth_step_probability: float
    sampling_seed: int
    aspect_mode: str = "constant_long_side"

    @classmethod
    def from_configuration(
        cls,
        *,
        scale_depth: Mapping[str, object],
        geometry: Mapping[str, object],
        sampling_seed: int,
    ) -> "OpenDyadicImageGeometry":
        if str(geometry["sampling"]) != "open_dyadic":
            raise ValueError("open geometry requires sampling='open_dyadic'")
        value = cls(
            target_coarsest_dimension=int(
                scale_depth["target_coarsest_dimension"]
            ),
            minimum_levels=int(scale_depth["minimum_levels"]),
            minimum_aspect_ratio=float(geometry["minimum_aspect_ratio"]),
            maximum_aspect_ratio=float(geometry["maximum_aspect_ratio"]),
            depth_step_probability=float(
                geometry["depth_step_probability"]
            ),
            sampling_seed=int(sampling_seed),
            aspect_mode=str(
                geometry.get("aspect_mode", "constant_long_side")
            ),
        )
        if value.aspect_mode not in ("constant_long_side", "constant_budget"):
            raise ValueError(
                f"unknown geometry aspect_mode {value.aspect_mode!r}"
            )
        if value.target_coarsest_dimension <= 0 or value.minimum_levels < 0:
            raise ValueError("coarsest dimension and minimum depth are invalid")
        if not (
            0.0 < value.minimum_aspect_ratio
            <= value.maximum_aspect_ratio
        ):
            raise ValueError("aspect-ratio interval must be positive and ordered")
        if not 0.0 <= value.depth_step_probability < 1.0:
            raise ValueError("depth_step_probability must lie in [0, 1)")
        return value

    def _draw(self, sample_identity: int, stream: int) -> int:
        return _mix64(
            (int(sample_identity) & MASK64)
            ^ (self.sampling_seed & MASK64)
            ^ ((int(stream) * 0xD1B54A32D192ED03) & MASK64)
        )

    def _geometric_steps(self, sample_identity: int) -> int:
        threshold = int(self.depth_step_probability * (1 << 64))
        steps = 0
        while self._draw(sample_identity, steps) < threshold:
            steps += 1
        return steps

    def sample(
        self,
        sample_identity: int,
        *,
        maximum_scale_count: int | None,
    ) -> SampledDyadicImageGeometry:
        """Draw one layout under an optional online hierarchy frontier."""

        steps = self._geometric_steps(sample_identity)
        if maximum_scale_count is None:
            levels = self.minimum_levels + steps
        else:
            maximum_levels = int(maximum_scale_count) - 1
            if maximum_levels < self.minimum_levels:
                raise ValueError(
                    "the active scale frontier is below the source minimum"
                )
            levels = max(self.minimum_levels, maximum_levels - steps)

        aspect_draw = self._draw(sample_identity, steps + 1) / (1 << 64)
        log_aspect = (
            math.log(self.minimum_aspect_ratio)
            + aspect_draw
            * math.log(
                self.maximum_aspect_ratio / self.minimum_aspect_ratio
            )
        )
        aspect = math.exp(log_aspect)
        coarsest = self.target_coarsest_dimension
        if self.aspect_mode == "constant_budget":
            # Roots stay within the D-per-side arena that sizes the root
            # ordinal stride and the Morton bit budget; the
            # aspect-induced area loss is compensated with bonus depth
            # (one extra level per factor-of-four area deficit,
            # rounded), clamped to the configured maximum level.
            symmetric_aspect = aspect if aspect >= 1.0 else 1.0 / aspect
            level_bonus = int(round(math.log2(symmetric_aspect) / 2.0))
            if aspect >= 1.0:
                root_width = coarsest
                root_height = max(1, round(coarsest / aspect))
            else:
                root_height = coarsest
                root_width = max(1, round(coarsest * aspect))
            if maximum_scale_count is not None:
                levels = min(int(maximum_scale_count) - 1, levels + level_bonus)
            else:
                levels = levels + level_bonus
            return SampledDyadicImageGeometry(
                height=root_height << levels,
                width=root_width << levels,
                levels=levels,
            )
        elif aspect >= 1.0:
            # constant_long_side: the long side holds the target dimension.
            root_width = coarsest
            root_height = max(1, round(coarsest / aspect))
        else:
            root_height = coarsest
            root_width = max(1, round(coarsest * aspect))
        return SampledDyadicImageGeometry(
            height=root_height << levels,
            width=root_width << levels,
            levels=levels,
        )


__all__ = [
    "OpenDyadicImageGeometry",
    "SampledDyadicImageGeometry",
]
