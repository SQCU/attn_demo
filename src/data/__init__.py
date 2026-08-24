"""Public coefficient data authorities.

The package root exposes the correct fixed-depth Haar reference and open-depth
packed Haar ABI.  It does not aggregate model adapters or select a basis.
"""

from .analytic_sparse_haar import PackedSparseHaarCoefficients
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
    "PackedSparseHaarCoefficients",
]
