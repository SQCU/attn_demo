"""Coefficient-native data boundary.

Training and evaluation import one source function through ``open_source``.
That function returns :class:`CoefficientBatch` objects; no raster tensor is a
data-library type. Dense display samples exist only after crossing the explicit
``src.data.export`` boundary, where they are CPU arrays or encoded files.
"""

from .coefficients import (
    CoefficientBatch,
    CoefficientLayout,
    pack_subbands,
    unpack_subbands,
)
from .morton import plane_order
from .source import CoefficientRequest, open_source

__all__ = [
    "CoefficientBatch",
    "CoefficientLayout",
    "CoefficientRequest",
    "open_source",
    "pack_subbands",
    "plane_order",
    "unpack_subbands",
]
