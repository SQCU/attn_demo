"""Image geometry to open-depth coefficient level selection."""


def coefficient_level_for_image(
    height: int,
    width: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
) -> int:
    ratio = max(
        (max(height, width) + target_coarsest_dimension - 1)
        // target_coarsest_dimension,
        1,
    )
    return max((ratio - 1).bit_length(), minimum_levels)


__all__ = ["coefficient_level_for_image"]
