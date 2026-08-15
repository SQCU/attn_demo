"""Packed boundary between document authorship and coefficient synthesis."""

from dataclasses import dataclass

from .analytic_field_program import PackedAnalyticSourceProgram
from .analytic_sparse_haar import PackedAnalyticFieldGeometry


@dataclass(frozen=True, slots=True)
class PackedSparseDocumentScene:
    """One authored ragged document batch, independent of LOD and viewer."""


    program: PackedAnalyticSourceProgram
    contains_text: bool


@dataclass(frozen=True, slots=True)
class SparseCoefficientSynthesisRequest:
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
