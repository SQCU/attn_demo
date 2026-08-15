"""Compatibility imports for the retired dataset-renderer module name.

The implementation lives in :mod:`src.data.sparse_document_renderer`; this
file is not a second rendering path.
"""

from .sparse_document_renderer import (
    SparseDocumentRendererBinding as SparseRendererBinding,
    render_sparse_document_scenes as prepare_sparse_dataset_renderers,
)


__all__ = [
    "SparseRendererBinding",
    "prepare_sparse_dataset_renderers",
]
