"""Public source of truth for reusable learned DNN algebra."""

from .architecture import (
    APPROVED_RUNTIME_EXPORTS,
    COMPOSITION_ONLY_CODEC_BASENAMES,
    FORBIDDEN_ARCHITECTURE_FRAGMENTS,
    CompositionOnlyPolicy,
    CompositionViolation,
    assert_composition_only,
    assert_composition_only_codec_tree,
    composition_only_violations,
)
from .intercode import (
    FactorizedSliceReadout,
    FactorizedSparseVocabulary,
    FactorizedTokenization,
    IntercodeVAux,
    IntercodeVContext,
    IntercodeVCore,
    IntercodeVEncoding,
    SparseTokenBottleneck,
    VariableSupportTokenizer,
)
from .identity_lift import IdentityGatedOrthogonalFrames
from .finite_scalar import (
    FiniteScalarTokenization,
    TiedOrthogonalFiniteScalarQuantizer,
)
from .logsnrcat_ablation import (
    LogSNRCatAblationConfig,
    LogSNRCatAblationOutput,
    LogSNRCatBitstream,
    LogSNRCatBinaryFSQ,
    LogSNRCatIndependentMortonCausalAutoencoder,
    LogSNRCatIndependentPatchAutoencoder,
    LogSNRCatMortonCausalAutoencoder,
    LogSNRCatNeighborHead,
    LogSNRCatPatchAutoencoder,
    LogSNRCatSubspaceSparsity,
    PackedPatchField,
    coefficient_patches,
    logsnrcat_haar_analysis,
    logsnrcat_haar_synthesis,
    patches_to_coefficients,
)
from .normalization import CausalSourceRelativeRMSGate, RMSPostNorm
from .morton_embedding import (
    PackedFramedEmbeddingOutput,
    PackedFramedTokenEmbedding,
    PackedMortonFourierEmbedding,
    PackedSplitEmbedding,
)
from .mpsae_config import (
    MPSAEConfig,
    MPSAEFiniteScalarConfig,
    MPSAEFrameConfig,
    MPSAESupportHeadConfig,
    MortonFourierConfig,
)
from .mpsae_encoder import (
    CausalTokenLatentReadout,
    MPSAEEncoder,
    MPSAEEncoderOutput,
)
from .mpsae_intercode import MPSAEIntercode
from .mpsae_decoder import (
    MPSAEDecoder,
    MPSAEDecoderOutput,
)
from .mpsae_codec import (
    MPSAECodec,
    MPSAEEncoding,
    MPSAEFramedDecode,
    MPSAETrainingOutput,
    MPSAETrainingProgram,
)
from .mpsae_support import (
    EpsilonConditionalSupportHead,
    EpsilonSupportPrediction,
    MPSAESupportPredictions,
)
from .mpsae_loss import (
    PackedReconstructionLosses,
    PackedSupportInformationLosses,
    coefficient_reconstruction_losses,
    coefficient_mse_reconstruction_losses,
    epsilon_support_information_losses,
    multi_rate_reconstruction_losses,
    multi_rate_reconstruction_loss,
    packed_document_mean,
)
from .packed_radial import (
    IntercodeIV,
    IntercodeIVContext,
    PackedDeltaReadout,
)
from .reversible import (
    AdditiveCouplingBlock,
    ReversibleCouplingOutput,
    ReversibleCouplingStack,
    ReversibleModule,
    UpdateOutput,
)
from .routing import (
    LearnedTopKRouter,
    LearnedVariableSupportRouter,
    TopKRouting,
    VariableSupportRouting,
    topk_straight_through,
    variable_topk_straight_through,
)
from .sparse_attention import (
    LearnedRoutedSparseAttention,
    SparseAttentionAux,
)
from .sparse_ffn import LearnedSparseExpertFFN, SparseFFNAux
from .sparse_vq import (
    CodexIIITokenization,
    CodexIIITokenizer,
    CodexIIIVocabulary,
)
from .sparse_update import RoutedSparseSequenceUpdate
from .straight_through import (
    HardIdentityQuantization,
    hard_identity_quantization,
)
from .streaming_householder import (
    HouseholderMatrixTile,
    HouseholderTilePlan,
    StreamingHouseholder,
    paired_identity_reflectors,
)
from .vector_codec import (
    ReversibleVectorAnalysis,
    ReversibleVectorSynthesis,
    VectorAnalysisOutput,
)
from .vector_io import PrefixZeroUnpack, VectorPack, VectorPrefix
from .spectral_image_tokenizer_config import (
    ContinuousSITConfig,
    ContinuousSITTransformerConfig,
)
from .spectral_image_tokenizer_transformer import (
    ApproximationDetailsTransformer,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
    ContinuousSITEncoding,
)
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
    ContinuousSITDecoding,
)
from .spectral_image_tokenizer import (
    ContinuousSITOutput,
    ContinuousSpectralImageTokenizer,
)


# These concise names describe the semantic boundary used by new codec
# compositions. The implementation names remain public for direct inspection.
RouterOutput = VariableSupportRouting
VariableSupportRouter = LearnedVariableSupportRouter


__all__ = [
    "APPROVED_RUNTIME_EXPORTS",
    "AdditiveCouplingBlock",
    "COMPOSITION_ONLY_CODEC_BASENAMES",
    "CompositionOnlyPolicy",
    "CompositionViolation",
    "CodexIIITokenization",
    "CodexIIITokenizer",
    "CodexIIIVocabulary",
    "ApproximationDetailsTransformer",
    "ContinuousSITConfig",
    "ContinuousSITTransformerConfig",
    "ContinuousSITDecoder",
    "ContinuousSITDecoding",
    "ContinuousSITEncoder",
    "ContinuousSITEncoding",
    "ContinuousSITOutput",
    "ContinuousSpectralImageTokenizer",
    "FORBIDDEN_ARCHITECTURE_FRAGMENTS",
    "FactorizedSliceReadout",
    "FactorizedSparseVocabulary",
    "FactorizedTokenization",
    "FiniteScalarTokenization",
    "EpsilonConditionalSupportHead",
    "EpsilonSupportPrediction",
    "HardIdentityQuantization",
    "HouseholderMatrixTile",
    "HouseholderTilePlan",
    "IntercodeVAux",
    "IntercodeIV",
    "IntercodeIVContext",
    "IntercodeVContext",
    "IntercodeVCore",
    "IntercodeVEncoding",
    "IdentityGatedOrthogonalFrames",
    "LearnedRoutedSparseAttention",
    "LearnedSparseExpertFFN",
    "LearnedTopKRouter",
    "LearnedVariableSupportRouter",
    "LogSNRCatAblationConfig",
    "LogSNRCatAblationOutput",
    "LogSNRCatBitstream",
    "LogSNRCatBinaryFSQ",
    "LogSNRCatIndependentMortonCausalAutoencoder",
    "LogSNRCatIndependentPatchAutoencoder",
    "LogSNRCatMortonCausalAutoencoder",
    "LogSNRCatNeighborHead",
    "LogSNRCatPatchAutoencoder",
    "LogSNRCatSubspaceSparsity",
    "MPSAEConfig",
    "MPSAEFiniteScalarConfig",
    "MPSAEFrameConfig",
    "MPSAECodec",
    "MPSAEDecoder",
    "MPSAEDecoderOutput",
    "MPSAEEncoding",
    "MPSAEFramedDecode",
    "MPSAEEncoder",
    "MPSAEEncoderOutput",
    "MPSAEIntercode",
    "MPSAETrainingOutput",
    "MPSAETrainingProgram",
    "MPSAESupportHeadConfig",
    "MPSAESupportPredictions",
    "MortonFourierConfig",
    "PackedMortonFourierEmbedding",
    "PackedReconstructionLosses",
    "PackedSupportInformationLosses",
    "PackedFramedEmbeddingOutput",
    "PackedFramedTokenEmbedding",
    "PackedPatchField",
    "PackedSplitEmbedding",
    "PrefixZeroUnpack",
    "PackedDeltaReadout",
    "RMSPostNorm",
    "CausalSourceRelativeRMSGate",
    "ReversibleCouplingOutput",
    "ReversibleCouplingStack",
    "ReversibleModule",
    "ReversibleVectorAnalysis",
    "ReversibleVectorSynthesis",
    "RouterOutput",
    "RoutedSparseSequenceUpdate",
    "SparseAttentionAux",
    "SparseFFNAux",
    "SparseTokenBottleneck",
    "StreamingHouseholder",
    "TopKRouting",
    "TiedOrthogonalFiniteScalarQuantizer",
    "UpdateOutput",
    "VariableSupportRouter",
    "VariableSupportRouting",
    "VariableSupportTokenizer",
    "VectorAnalysisOutput",
    "VectorPack",
    "VectorPrefix",
    "CausalTokenLatentReadout",
    "assert_composition_only",
    "assert_composition_only_codec_tree",
    "composition_only_violations",
    "coefficient_patches",
    "coefficient_reconstruction_losses",
    "coefficient_mse_reconstruction_losses",
    "epsilon_support_information_losses",
    "hard_identity_quantization",
    "logsnrcat_haar_analysis",
    "logsnrcat_haar_synthesis",
    "multi_rate_reconstruction_loss",
    "multi_rate_reconstruction_losses",
    "packed_document_mean",
    "paired_identity_reflectors",
    "patches_to_coefficients",
    "topk_straight_through",
    "variable_topk_straight_through",
]
