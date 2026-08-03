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
    CoefficientGeometry,
    CoefficientLayout,
    EncoderCoefficientExecution,
    EncoderCoefficientStream,
    encoder_coefficient_execution,
    encoder_coefficient_training,
    pack_coefficient_morton_prefixes,
    pack_coefficient_prefix_counts,
    pack_encoder_morton_prefixes,
    pack_documents,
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
    PreparedEncoderInput,
    PreparedFramedTokenInput,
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
    PackedTokenPrefixes,
    coefficient_frame_header_tokens,
    frame_coefficient_content_tokens,
    pack_token_prefixes,
)
from .spectral_patches import (
    PackedSpectralPatches,
    SpectralPatchFraming,
    prepare_spectral_morton_chunks,
    prepare_spectral_patches,
    reconstruct_spectral_patches,
)
from .image_serialization import (
    ImageCoefficientSerialization,
    cast_coefficient_serialization,
)
from .spectral_autoencoding import (
    ScaleCoefficientLosses,
    ScaleFSQLikelihoodLosses,
    SpectralAutoencodingDataModule,
    SpectralAutoencodingTask,
    open_spectral_autoencoding_data_module,
    scale_coefficient_reconstruction_losses,
    scale_fsq_likelihood_losses,
    serialization_from_model_configuration,
    spectral_reconstruction_losses,
)

__all__ = [
    "CoefficientBatch",
    "CoefficientDocument",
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
    "ImageCoefficientSerialization",
    "LogUniformTokenRate",
    "OrderedFrameHeaderCodec",
    "UnframedTokenStream",
    "PackedAttentionExecution",
    "PackedTokenPrefixes",
    "PackedSpectralPatches",
    "PreparedEncoderInput",
    "PreparedFramedTokenInput",
    "ScaleCoefficientLosses",
    "ScaleFSQLikelihoodLosses",
    "SpectralAutoencodingDataModule",
    "SpectralAutoencodingTask",
    "SpectralPatchFraming",
    "open_source",
    "open_spectral_autoencoding_data_module",
    "pack_encoder_morton_prefixes",
    "pack_coefficient_morton_prefixes",
    "pack_coefficient_prefix_counts",
    "pack_documents",
    "coefficient_frame_header_tokens",
    "coefficient_geometry",
    "coefficient_geometry_from_frame_headers",
    "encoder_coefficient_execution",
    "encoder_coefficient_training",
    "cast_coefficient_serialization",
    "frame_content_tokens",
    "frame_coefficient_content_tokens",
    "pack_subbands",
    "pack_token_prefixes",
    "plane_order",
    "prepare_batch",
    "prepare_encoder_input",
    "prepare_framed_token_input",
    "prepare_morton_prefix_autoencoding",
    "prepare_spectral_morton_chunks",
    "prepare_spectral_patches",
    "reconstruct_spectral_patches",
    "scale_coefficient_reconstruction_losses",
    "scale_fsq_likelihood_losses",
    "select_coefficient_target_prefix",
    "serialization_from_model_configuration",
    "spectral_reconstruction_losses",
    "unpack_subbands",
    "unframe_content_tokens",
]
