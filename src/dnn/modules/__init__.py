"""Lazy public source of truth for reusable learned DNN algebra.

A caller importing one model or functional loads only its owning module. The
package root contains no alternate implementation and performs no eager model,
backend, or optional-kernel construction.
"""

from importlib import import_module


_MODULE_EXPORTS = {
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
    "task_basis_operations": (
        "PreparedLiteralSequence",
        "TaskBasisAutoencoding",
        "TaskBasisExecutionWorkspace",
        "allocate_task_basis_workspace",
        "autoencode_task_basis",
        "autoembed_normalized_task_basis_rows",
        "autoembed_task_basis_rows",
        "decode_task_basis_prepared",
        "decode_task_basis_metadata",
        "embed_task_basis_rows",
        "encode_task_basis_metadata",
        "encode_task_basis_prepared",
        "execute_task_basis_autoencoding",
        "prepare_literal_sequence",
        "prepare_task_basis_decoding",
        "prepare_task_basis_encoding",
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
