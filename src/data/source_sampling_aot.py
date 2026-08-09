"""Source-neutral access to exact identity-keyed sampling operations.

The first native artifact still contains the historical Dragon parameter
operation, but open-dyadic geometry is a common source contract.  Callers use
this module so adding a source never creates a dependency on Dragon source
code or duplicates the established identity mapping.
"""

from .dragon_draw_params_aot import (
    draw_open_dyadic_geometry,
    load_dragon_draw_params_artifact,
)


def load_source_sampling_artifact():
    """Register the current native source-sampling artifact."""

    return load_dragon_draw_params_artifact()


__all__ = [
    "draw_open_dyadic_geometry",
    "load_source_sampling_artifact",
]
