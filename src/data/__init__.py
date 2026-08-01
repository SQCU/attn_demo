"""Coefficient-native data boundary.

Training and evaluation import one source function through ``open_source``.
That source receives unrelated sample identities together and returns one
packed :class:`CoefficientBatch` without shape grouping or padding. Sampling
and basis projection operate on flat ragged spans rather than issuing one
accelerator program per document. No raster tensor is a data-library type.
Dense display samples exist only after crossing the explicit
``src.data.export`` boundary, where they are CPU arrays or encoded files.
"""

from .coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientExecutionCapacity,
    CoefficientGeometry,
    CoefficientLayout,
    EncoderCoefficientExecution,
    EncoderCoefficientStream,
    encoder_coefficient_execution,
    encoder_coefficient_training,
    pack_coefficient_morton_prefixes,
    pack_encoder_morton_prefixes,
    pack_documents,
    coefficient_execution_capacity,
    coefficient_geometry,
    pack_subbands,
    unpack_subbands,
)
from .morton import plane_order
from .frame_header import (
    FRAME_HEADER_DIGIT_BITS,
    FRAME_HEADER_TOKEN_COUNT,
    FRAME_HEADER_VOCABULARY_SIZE,
    FRAME_HEADER_WORD_BITS,
    FrameHeaderValues,
    FramedTokenStream,
    OrderedFrameHeaderCodec,
    UnframedTokenStream,
    coefficient_geometry_from_frame_headers,
    frame_content_tokens,
    unframe_content_tokens,
)
from .dnn_inputs import (
    EmbeddingRows,
    PackedAttentionExecution,
    PreparedCausalDecoderSequence,
    PreparedCoefficientDestinations,
    PreparedDecoderInput,
    PreparedEncoderInput,
    PreparedFramedTokenInput,
    prepare_coefficient_destinations,
    prepare_causal_decoder_sequence,
    prepare_decoder_input,
    prepare_encoder_input,
    prepare_framed_token_input,
)
from .source import (
    CoefficientProducer,
    open_source,
    prepare_batch,
)
from .token_rate import LogUniformTokenRate
from .codec_tasks import (
    prepare_morton_prefix_autoencoding,
    select_coefficient_target_prefix,
)
from .tokens import (
    PackedTokenPrefixCapacity,
    PackedTokenPrefixes,
    PackedTokenSchedule,
    coefficient_frame_header_tokens,
    frame_coefficient_content_tokens,
    pack_token_fraction_prefixes_capacity,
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
    "EncoderCoefficientExecution",
    "EncoderCoefficientStream",
    "EmbeddingRows",
    "FRAME_HEADER_DIGIT_BITS",
    "FRAME_HEADER_TOKEN_COUNT",
    "FRAME_HEADER_VOCABULARY_SIZE",
    "FRAME_HEADER_WORD_BITS",
    "FrameHeaderValues",
    "FramedTokenStream",
    "LogUniformTokenRate",
    "OrderedFrameHeaderCodec",
    "UnframedTokenStream",
    "PackedTokenSchedule",
    "PackedAttentionExecution",
    "PackedTokenPrefixCapacity",
    "PackedTokenPrefixes",
    "PreparedCoefficientDestinations",
    "PreparedCausalDecoderSequence",
    "PreparedDecoderInput",
    "PreparedEncoderInput",
    "PreparedFramedTokenInput",
    "open_source",
    "pack_encoder_morton_prefixes",
    "pack_coefficient_morton_prefixes",
    "pack_documents",
    "coefficient_execution_capacity",
    "coefficient_frame_header_tokens",
    "coefficient_geometry",
    "coefficient_geometry_from_frame_headers",
    "encoder_coefficient_execution",
    "encoder_coefficient_training",
    "frame_content_tokens",
    "frame_coefficient_content_tokens",
    "pack_subbands",
    "pack_token_fraction_prefixes_capacity",
    "pack_token_prefixes",
    "plane_order",
    "prefix_token_schedule",
    "prefix_token_capacity_schedule",
    "prepare_batch",
    "prepare_coefficient_destinations",
    "prepare_causal_decoder_sequence",
    "prepare_decoder_input",
    "prepare_encoder_input",
    "prepare_framed_token_input",
    "prepare_morton_prefix_autoencoding",
    "select_coefficient_target_prefix",
    "token_coefficient_pair_count",
    "unpack_subbands",
    "unframe_content_tokens",
]
