"""Packed boundary between document authorship and coefficient synthesis."""

from typing import NamedTuple

from .analytic_field_program import PackedAnalyticSourceProgram
from .analytic_sparse_haar import PackedAnalyticFieldGeometry


class PackedSparseDocumentScene(NamedTuple):
    """One authored ragged document batch, independent of LOD and viewer."""

    program: PackedAnalyticSourceProgram
    coefficient_functionals: tuple[object, ...]
    text_coefficient_functionals: tuple[tuple[int, object], ...]


class SparseCoefficientSynthesisRequest(NamedTuple):
    """An authored scene paired with one coefficient-space query.

    Scale depth and epsilon belong here rather than in scene authorship. A
    viewer is still absent: the synthesis result is a counted coefficient
    publication, not a raster.
    """

    geometry: PackedAnalyticFieldGeometry
    scene: PackedSparseDocumentScene


__all__ = [
    "PackedSparseDocumentScene",
    "SparseCoefficientSynthesisRequest",
]
