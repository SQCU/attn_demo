"""Lazy public source of truth for reusable learned DNN algebra.

A caller importing one model or functional loads only its owning module. The
package root contains no alternate implementation and performs no eager model,
backend, or optional-kernel construction.
"""

from importlib import import_module


_MODULE_EXPORTS = {
    "architecture": (
        "APPROVED_RUNTIME_EXPORTS",
        "assert_composition_only",
        "assert_composition_only_codec_tree",
        "COMPOSITION_ONLY_CODEC_BASENAMES",
        "composition_only_violations",
        "CompositionOnlyPolicy",
        "CompositionViolation",
        "FORBIDDEN_ARCHITECTURE_FRAGMENTS",
    ),
    "epsilon_successor": (
        "EpsilonSuccessorConfig",
        "EpsilonSuccessorPredictions",
        "EpsilonSuccessorPredictor",
        "EpsilonSuccessorSequence",
        "EpsilonSuccessorSequencePrediction",
    ),
    "epsilon_ztc_field_estimator": (
        "EpsilonZTCFieldEstimator",
    ),
    "epsilon_ztc_field_logits": (
        "epsilon_ztc_mask_logits",
    ),
    "epsilon_ztc_field_rvq": (
        "EpsilonZTCFieldRVQ",
    ),
    "epsilon_ztc_field_types": (
        "ContinuousEpsilonZTCField",
        "EpsilonZTCFieldEstimate",
        "EpsilonZTCFieldEstimatorConfig",
        "EpsilonZTCFieldRVQCode",
        "EpsilonZTCFieldRVQEncoding",
        "PackedEpsilonZTCSequence",
    ),
    "epsilon_ztc_rvq_rate": (
        "epsilon_ztc_rvq_rate_selector",
        "EpsilonZTCRVQRateConfig",
        "EpsilonZTCRVQRateSelector",
    ),
    "finite_scalar": (
        "FiniteScalarTokenization",
        "TiedOrthogonalFiniteScalarQuantizer",
    ),
    "identity_lift": (
        "IdentityGatedOrthogonalFrames",
    ),
    "intercode": (
        "FactorizedSliceReadout",
        "FactorizedSparseVocabulary",
        "FactorizedTokenization",
        "IntercodeVAux",
        "IntercodeVContext",
        "IntercodeVCore",
        "IntercodeVEncoding",
        "SparseTokenBottleneck",
        "VariableSupportTokenizer",
    ),
    "logsnrcat_ablation": (
        "coefficient_patches",
        "logsnrcat_haar_analysis",
        "logsnrcat_haar_synthesis",
        "LogSNRCatAblationConfig",
        "LogSNRCatAblationOutput",
        "LogSNRCatBinaryFSQ",
        "LogSNRCatBitstream",
        "LogSNRCatIndependentMortonCausalAutoencoder",
        "LogSNRCatIndependentPatchAutoencoder",
        "LogSNRCatMortonCausalAutoencoder",
        "LogSNRCatNeighborHead",
        "LogSNRCatPatchAutoencoder",
        "LogSNRCatSubspaceSparsity",
        "PackedPatchField",
        "patches_to_coefficients",
    ),
    "minimax_h3_sparse_ffn": (
        "AdaLNFreeH3SparseBlock",
        "CompiledH3SparseSwiGLU",
        "H3ConditionExpertRouter",
        "H3ExpertRouting",
        "H3FourierTimestepCarrier",
        "H3SparseBlockOutput",
        "H3SparseFFNOutput",
        "reference_selected_h3_swiglu",
    ),
    "minimax_h3_sparse_attention": (
        "CompiledH3BidirectionalSparseAttention",
        "H3IndexerSelection",
        "H3SparseAttentionOperands",
    ),
    "minimax_h3_sparse_model": (
        "AdaLNFreeSparseH3Denoiser",
        "SparseH3DenoiserOutput",
        "SparseH3TokenRefiner",
        "SparseH3TokenRefinerOutput",
    ),
    "normalization": (
        "CausalSourceRelativeRMSGate",
        "RMSPostNorm",
    ),
    "packed_radial": (
        "IntercodeIV",
        "IntercodeIVContext",
        "PackedDeltaReadout",
    ),
    "reversible": (
        "AdditiveCouplingBlock",
        "ReversibleCouplingOutput",
        "ReversibleCouplingStack",
        "ReversibleModule",
        "UpdateOutput",
    ),
    "routing": (
        "LearnedTopKRouter",
        "LearnedVariableSupportRouter",
        "RouterOutput",
        "topk_straight_through",
        "TopKRouting",
        "variable_topk_straight_through",
        "VariableSupportRouter",
        "VariableSupportRouting",
    ),
    "sparse_attention": (
        "LearnedRoutedSparseAttention",
        "SparseAttentionAux",
    ),
    "sparse_ffn": (
        "LearnedSparseExpertFFN",
        "SparseFFNAux",
    ),
    "sparse_multilod_model": (
        "ContinuousSpectralImageTokenizer",
    ),
    "sparse_multilod_types": (
        "CountedRouteSupervision",
        "SparseMultiLODDecode",
        "SparseMultiLODDecoding",
        "SparseMultiLODEncoderExecutionLayout",
        "SparseMultiLODEncoding",
        "SparseMultiLODForward",
        "SparseMultiLODOnPolicyTargets",
        "SparseMultiLODSITConfig",
    ),
    "sparse_update": (
        "RoutedSparseSequenceUpdate",
    ),
    "sparse_vq": (
        "CodexIIITokenization",
        "CodexIIITokenizer",
        "CodexIIIVocabulary",
    ),
    "spectral_image_tokenizer": (
        "ContinuousSITOutput",
        "ReferenceContinuousSpectralImageTokenizer",
    ),
    "spectral_image_tokenizer_config": (
        "ContinuousSITConfig",
        "ContinuousSITTransformerConfig",
    ),
    "spectral_image_tokenizer_decoder": (
        "ContinuousSITDecoder",
        "ContinuousSITDecoding",
    ),
    "spectral_image_tokenizer_encoder": (
        "ContinuousSITEncoder",
        "ContinuousSITEncoderAuxiliaryStates",
        "ContinuousSITEncoderForward",
        "ContinuousSITEncoding",
    ),
    "spectral_image_tokenizer_transformer": (
        "PackedCausalTransformer",
    ),
    "straight_through": (
        "hard_identity_quantization",
        "HardIdentityQuantization",
    ),
    "streaming_householder": (
        "HouseholderMatrixTile",
        "HouseholderTilePlan",
        "paired_identity_reflectors",
        "StreamingHouseholder",
    ),
    "vector_codec": (
        "ReversibleVectorAnalysis",
        "ReversibleVectorSynthesis",
        "VectorAnalysisOutput",
    ),
    "vector_io": (
        "PrefixZeroUnpack",
        "VectorPack",
        "VectorPrefix",
    ),
}
_ALIASES = {
    "RouterOutput": "VariableSupportRouting",
    "VariableSupportRouter": "LearnedVariableSupportRouter",
}
_EXPORT_MODULES = {
    name: module
    for module, names in _MODULE_EXPORTS.items()
    for name in names
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{module_name}", __name__)
    value = getattr(module, _ALIASES.get(name, name))
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
