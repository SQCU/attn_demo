"""Source-owned hierarchy depth derived from sampled field geometry."""

from collections.abc import Mapping
from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class ScaleDepthSampling:
    """Map spatial geometry to a bounded dyadic hierarchy depth.

    ``target_coarsest_dimension`` names the desired largest dimension of the
    approximation plane. The serialization supplies the model's admitted
    maximum; an online source request may temporarily lower that maximum so a
    resolution curriculum does not construct fine-resolution documents before
    admitting their hierarchy depth.
    """

    target_coarsest_dimension: int
    minimum_levels: int
    maximum_levels: int

    @classmethod
    def from_configuration(
        cls,
        configuration: Mapping[str, object],
        *,
        maximum_levels: int,
    ) -> "ScaleDepthSampling":
        return cls(
            target_coarsest_dimension=int(
                configuration["target_coarsest_dimension"]
            ),
            minimum_levels=int(configuration["minimum_levels"]),
            maximum_levels=maximum_levels,
        )

    def levels_for_shape(
        self,
        height: int,
        width: int,
        *,
        maximum_scale_count: int | None = None,
    ) -> int:
        """Return the deepest legal transform for one sampled field shape."""

        ratio = max(height, width) / self.target_coarsest_dimension
        desired = max(0, math.ceil(math.log2(max(ratio, 1.0))))
        admitted_levels = (
            self.maximum_levels
            if maximum_scale_count is None
            else min(self.maximum_levels, maximum_scale_count - 1)
        )
        dyadic_levels = min(
            _dyadic_valuation(height),
            _dyadic_valuation(width),
        )
        return min(
            max(desired, self.minimum_levels),
            admitted_levels,
            dyadic_levels,
        )

    def shape_is_admitted(
        self,
        height: int,
        width: int,
        *,
        maximum_scale_count: int | None,
    ) -> bool:
        """Whether a shape's natural hierarchy fits the online frontier."""

        if maximum_scale_count is None:
            return True
        natural = self.levels_for_shape(height, width)
        return natural + 1 <= maximum_scale_count


def _dyadic_valuation(value: int) -> int:
    """Count complete dyadic splits admitted by an integer dimension."""

    count = 0
    while value > 0 and value % 2 == 0:
        value //= 2
        count += 1
    return count


__all__ = ["ScaleDepthSampling"]
