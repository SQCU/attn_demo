"""Lazy public source of truth for reusable learned DNN algebra.

A caller importing one model or functional loads only its owning module. The
package root contains no alternate implementation and performs no eager model,
backend, or optional-kernel construction.
"""

from importlib import import_module


_MODULE_EXPORTS = {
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
    "sparse_update": (
        "RoutedSparseSequenceUpdate",
    ),
    "sparse_vq": (
        "CodexIIITokenization",
        "CodexIIITokenizer",
        "CodexIIIVocabulary",
    ),
    "task_basis_decoder": (
        "PreparedTaskBasisDecoding",
        "TaskBasisDecoder",
        "TaskBasisDecoding",
    ),
    "task_basis_encoder": (
        "PreparedTaskBasisEncoding",
        "TaskBasisEncoder",
        "TaskBasisEncoderOutput",
        "TaskBasisEncoding",
    ),
    "task_basis_function_products": (
        "CoefficientRowFunctionProduct",
        "LiteralSequenceFunctionProduct",
        "MetadataFunctionProduct",
        "PreparedLiteralSequence",
        "TaskBasisAutoencoderFunctionProduct",
        "TaskBasisAutoencoding",
        "TaskBasisExecutionWorkspace",
        "TaskBasisFunctionProducts",
        "coefficient_row_function_product",
        "decode_task_basis_prepared",
        "encode_task_basis_prepared",
        "literal_sequence_function_product",
        "metadata_function_product",
        "prepare_task_basis_decoding",
        "prepare_task_basis_encoding",
        "task_basis_autoencoder_function_product",
    ),
    "task_basis_tokenizer": (
        "TaskBasisSpectralTokenizer",
    ),
    "task_basis_tokenizer_config": (
        "TaskBasisSITConfig",
        "TaskBasisTransformerConfig",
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
