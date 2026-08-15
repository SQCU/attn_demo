"""Packed boundary between document authorship and coefficient synthesis."""

from dataclasses import dataclass

from .analytic_field_program import PackedAnalyticSourceProgram
from .analytic_sparse_haar import PackedAnalyticFieldGeometry


@dataclass(frozen=True, slots=True)
class PackedSparseDocumentScene:
    """One authored ragged document batch, independent of a viewer.

    ``program`` contains source-specific analytic operands. ``geometry``
    contains the coefficient query selected for this batch. Keeping them in a
    single carrier prevents a source program from being synthesized against
    geometry authored for a different batch.
    """

    geometry: PackedAnalyticFieldGeometry
    program: PackedAnalyticSourceProgram


__all__ = ["PackedSparseDocumentScene"]
