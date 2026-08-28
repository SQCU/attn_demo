"""Lazy public source of truth for reusable learned DNN algebra.

A caller importing one model or functional loads only its owning module. The
package root contains no alternate implementation and performs no eager model,
backend, or optional-kernel construction.
"""

from importlib import import_module


_MODULE_EXPORTS = {
    "task_basis_decoder": (
        "TaskBasisDecoder",
        "TaskBasisDecoderSpanOutput",
        "TaskBasisDocumentDecoding",
    ),
    "task_basis_encoder": (
        "PreparedTaskBasisEncoding",
        "TaskBasisEncoder",
        "TaskBasisEncoderOutput",
        "TaskBasisEncoding",
    ),
    "task_basis_operations": (
        "TaskBasisDocumentEncodingOutput",
        "TaskBasisExecutionWorkspace",
        "autoembed_normalized_task_basis_row_span",
        "autoembed_normalized_task_basis_rows",
        "autoembed_task_basis_rows",
        "decode_task_basis_document_span",
        "decode_task_basis_metadata",
        "embed_task_basis_rows",
        "encode_task_basis_metadata",
        "encode_task_basis_content_dependencies",
        "execute_epsilon_ztc_candidate_spans",
        "execute_epsilon_ztc_encoder_logical_receipt",
        "execute_task_basis_encoder_logical_receipt",
        "finalize_task_basis_document_encoding",
        "materialize_task_basis_decoder_span",
        "prepare_task_basis_document_decoding",
        "prepare_task_basis_document_encoding",
        "production_autoembedding_evidence",
        "task_basis_document_execution_workspace",
        "task_basis_decoder_encoder_dependency_spans",
    ),
    "task_basis_tokenizer": (
        "TaskBasisSpectralTokenizer",
    ),
    "task_basis_tokenizer_config": (
        "TaskBasisSITConfig",
        "TaskBasisTransformerConfig",
    ),
}
_ALIASES = {}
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
