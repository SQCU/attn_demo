"""Bind retained coefficient-brick work to one sparse AVC demand relation."""

from __future__ import annotations

from typing import NamedTuple

from .sparse_raster_work_relation import RasterWorkRelation
from .video_sparse_demand import AvcSparseDemandRelation


class AvcSparseBrickProgram(NamedTuple):
    work: RasterWorkRelation
    demand: AvcSparseDemandRelation
    document_capacity: int
    cells_per_brick: int


def allocate_avc_sparse_brick_program(
    work: RasterWorkRelation,
    demand: AvcSparseDemandRelation,
    *,
    document_capacity: int,
    cells_per_brick: int,
) -> AvcSparseBrickProgram:
    """Construct the zero-copy relation used by demand and moment passes."""

    return AvcSparseBrickProgram(
        work=work,
        demand=demand,
        document_capacity=document_capacity,
        cells_per_brick=cells_per_brick,
    )


def bind_avc_sparse_brick_program(
    arena: AvcSparseBrickProgram,
    work: RasterWorkRelation,
    demand: AvcSparseDemandRelation,
    *,
    document_capacity: int,
) -> AvcSparseBrickProgram:
    """Bind exact work views to one retained sparse-demand arena."""

    return AvcSparseBrickProgram(
        work=work,
        demand=demand,
        document_capacity=document_capacity,
        cells_per_brick=arena.cells_per_brick,
    )


__all__ = [
    "AvcSparseBrickProgram",
    "allocate_avc_sparse_brick_program",
    "bind_avc_sparse_brick_program",
]
