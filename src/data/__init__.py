"""Public coefficient storage authorities used by literal task-basis sources.

CONSOLIDATION (2026-08-28): coefficient PROCESSING — orders, lowering,
selection, packet construction, alignment, and support/value measurement —
is imported exclusively from ``src.data.header``. This package root exports
only the storage container types.
"""

from .coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientGeometry,
    CoefficientLayout,
)
from .image_serialization import ImageCoefficientSerialization


__all__ = [
    "CoefficientBatch",
    "CoefficientDocument",
    "CoefficientGeometry",
    "CoefficientLayout",
    "ImageCoefficientSerialization",
]
