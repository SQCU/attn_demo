"""Coefficient-native data boundary.

Training and evaluation import one source function through ``open_source``.
That function returns independently shaped :class:`CoefficientDocument`
objects. ``prepare_batch`` concatenates them into a packed
:class:`CoefficientBatch` without shape grouping or padding. No raster tensor
is a data-library type. Dense display samples exist only after crossing the
explicit ``src.data.export`` boundary, where they are CPU arrays or encoded
files.
"""

from .coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    pack_documents,
    pack_subbands,
    unpack_subbands,
)
from .morton import plane_order
from .source import (
    CoefficientProducer,
    open_source,
    prepare_batch,
)

__all__ = [
    "CoefficientBatch",
    "CoefficientDocument",
    "CoefficientLayout",
    "CoefficientProducer",
    "open_source",
    "pack_documents",
    "pack_subbands",
    "plane_order",
    "prepare_batch",
    "unpack_subbands",
]
