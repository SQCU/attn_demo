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
    CoefficientExecutionCapacity,
    CoefficientGeometry,
    CoefficientLayout,
    EncoderCoefficientStream,
    pack_encoder_morton_prefixes,
    pack_documents,
    coefficient_execution_capacity,
    pack_subbands,
    unpack_subbands,
)
from .morton import plane_order
from .source import (
    CoefficientProducer,
    open_source,
    prepare_batch,
)
from .tokens import (
    PackedTokenPrefixes,
    PackedTokenSchedule,
    pack_token_prefixes,
    prefix_token_schedule,
    prefix_token_capacity_schedule,
    token_coefficient_pair_count,
)

__all__ = [
    "CoefficientBatch",
    "CoefficientDocument",
    "CoefficientExecutionCapacity",
    "CoefficientGeometry",
    "CoefficientLayout",
    "CoefficientProducer",
    "EncoderCoefficientStream",
    "PackedTokenSchedule",
    "PackedTokenPrefixes",
    "open_source",
    "pack_encoder_morton_prefixes",
    "pack_documents",
    "coefficient_execution_capacity",
    "pack_subbands",
    "pack_token_prefixes",
    "plane_order",
    "prefix_token_schedule",
    "prefix_token_capacity_schedule",
    "prepare_batch",
    "token_coefficient_pair_count",
    "unpack_subbands",
]
