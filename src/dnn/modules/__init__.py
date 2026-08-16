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
from .epsilon_successor import (
    EpsilonSuccessorConfig,
    EpsilonSuccessorPredictions,
    EpsilonSuccessorPredictor,
    EpsilonSuccessorSequence,
    EpsilonSuccessorSequencePrediction,
)
from .epsilon_ztc_field_types import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldEstimate,
    EpsilonZTCFieldEstimatorConfig,
    EpsilonZTCFieldRVQCode,
    EpsilonZTCFieldRVQEncoding,
    PackedEpsilonZTCSequence,
)
from .epsilon_ztc_field_rvq import EpsilonZTCFieldRVQ
from .epsilon_ztc_field_estimator import EpsilonZTCFieldEstimator
from .epsilon_ztc_field_logits import epsilon_ztc_mask_logits
from .epsilon_ztc_rvq_rate import (
    EpsilonZTCRVQRateConfig,
    EpsilonZTCRVQRateSelector,
    epsilon_ztc_rvq_rate_selector,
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
    PackedCausalTransformer,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
    ContinuousSITEncoderAuxiliaryStates,
    ContinuousSITEncoderForward,
    ContinuousSITEncoding,
)
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
    ContinuousSITDecoding,
)
from .spectral_image_tokenizer import (
    ContinuousSITOutput,
    ReferenceContinuousSpectralImageTokenizer,
)
from .sparse_multilod_model import (
    ContinuousSpectralImageTokenizer,
)
from .sparse_multilod_types import (
    CountedRouteSupervision,
    SparseMultiLODDecode,
    SparseMultiLODDecoding,
    SparseMultiLODEncoderExecutionLayout,
    SparseMultiLODEncoding,
    SparseMultiLODForward,
    SparseMultiLODOnPolicyTargets,
    SparseMultiLODSITConfig,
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
    "PackedCausalTransformer",
    "ContinuousSITConfig",
    "ContinuousSITTransformerConfig",
    "ContinuousSITDecoder",
    "ContinuousSITDecoding",
    "ContinuousSITEncoder",
    "ContinuousSITEncoderAuxiliaryStates",
    "ContinuousSITEncoderForward",
    "ContinuousSITEncoding",
    "ContinuousSITOutput",
    "ContinuousSpectralImageTokenizer",
    "ReferenceContinuousSpectralImageTokenizer",
    "FORBIDDEN_ARCHITECTURE_FRAGMENTS",
    "FactorizedSliceReadout",
    "FactorizedSparseVocabulary",
    "FactorizedTokenization",
    "FiniteScalarTokenization",
    "EpsilonSuccessorConfig",
    "EpsilonSuccessorPredictions",
    "EpsilonSuccessorPredictor",
    "EpsilonSuccessorSequence",
    "EpsilonSuccessorSequencePrediction",
    "ContinuousEpsilonZTCField",
    "EpsilonZTCFieldEstimate",
    "EpsilonZTCFieldEstimator",
    "EpsilonZTCFieldEstimatorConfig",
    "EpsilonZTCFieldRVQ",
    "EpsilonZTCFieldRVQCode",
    "EpsilonZTCFieldRVQEncoding",
    "EpsilonZTCRVQRateConfig",
    "EpsilonZTCRVQRateSelector",
    "PackedEpsilonZTCSequence",
    "epsilon_ztc_mask_logits",
    "epsilon_ztc_rvq_rate_selector",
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
    "PackedPatchField",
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
    "SparseMultiLODDecode",
    "CountedRouteSupervision",
    "SparseMultiLODDecoding",
    "SparseMultiLODEncoderExecutionLayout",
    "SparseMultiLODEncoding",
    "SparseMultiLODForward",
    "SparseMultiLODOnPolicyTargets",
    "SparseMultiLODSITConfig",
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
    "assert_composition_only",
    "assert_composition_only_codec_tree",
    "composition_only_violations",
    "coefficient_patches",
    "hard_identity_quantization",
    "logsnrcat_haar_analysis",
    "logsnrcat_haar_synthesis",
    "paired_identity_reflectors",
    "patches_to_coefficients",
    "topk_straight_through",
    "variable_topk_straight_through",
]
