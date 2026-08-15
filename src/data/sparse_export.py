"""Compatibility imports for the retired sparse-export module name.

Terminal display synthesis lives in :mod:`src.data.sparse_document_viewer`;
this file is not a second viewer implementation.
"""

from .sparse_document_viewer import (
    compact_rectangular_morton_coordinates,
    export_sparse_haar_prefix_arrays,
)

_compact_rectangular_morton_coordinates = (
    compact_rectangular_morton_coordinates
)

__all__ = ["export_sparse_haar_prefix_arrays"]
