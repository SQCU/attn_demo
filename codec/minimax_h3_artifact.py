"""Immutable all-projection publication boundary for MiniMax-H3 compilation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_attention_compiler import (
    H3AttentionProjectionRefit,
    H3AttentionSupportHomotopy,
)
from codec.minimax_h3_checkpoint import H3DeployedTeacherProjectionMap
from codec.minimax_h3_output_compiler import H3OutputProjectionRefit
from codec.minimax_h3_sparse_compiler import H3FFNCompilation, H3SparseFFNTopology
from codec.minimax_h3_task import H3TaskProgram
from codec.minimax_h3_teacher import H3AdaLNFamily


class H3AnalyticalCompilation(NamedTuple):
    """Teacher-analysis result from which the executable artifact is packed."""

    task: H3TaskProgram
    ffn_topology: H3SparseFFNTopology
    attention_support: H3AttentionSupportHomotopy
    adaln_families: tuple[H3AdaLNFamily, ...]
    ffn_blocks: tuple[H3FFNCompilation, ...]
    attention_refits: tuple[H3AttentionProjectionRefit, ...]
    refiner_ffn_blocks: tuple[H3FFNCompilation, ...]
    refiner_attention_refits: tuple[H3AttentionProjectionRefit, ...]
    output_refit: H3OutputProjectionRefit


class H3AcceptedCoordinateMap(NamedTuple):
    """One accepted exact gauge/frame map and the roles whose chart it changes."""

    kind: str
    role_indices: torch.Tensor
    operands: tuple[torch.Tensor, ...]


class H3StudentProjectionRole(NamedTuple):
    """Semantic identity and post-chart dimensions of one student GEMM."""

    name: str
    stack: str
    block_index: int
    operation: str
    teacher_role_indices: torch.Tensor
    output_width: int
    input_width: int


class H3StudentProjectionMaster(NamedTuple):
    """One semantic projection role and its sole FP32 update authority."""

    role: H3StudentProjectionRole
    master: torch.Tensor


class H3PackedStudentProjection(NamedTuple):
    """One FP32 master with independently packed forward and transpose operands."""

    role: H3StudentProjectionRole
    master: torch.Tensor
    forward: tuple[torch.Tensor, ...]
    transpose: tuple[torch.Tensor, ...]


class H3ProjectionPackingProgram(NamedTuple):
    """Construction-owned packers for every substantial student GEMM role."""

    forward_packers: tuple[torch.nn.Module, ...]
    transpose_packers: tuple[torch.nn.Module, ...]


class H3SparseExecutionSchedule(NamedTuple):
    """An immutable router or attention-index schedule tied to projection roles."""

    name: str
    role_indices: torch.Tensor
    indices: torch.Tensor
    weights: torch.Tensor


class H3CompilationObjectiveTrace(NamedTuple):
    """Fit/holdout acceptance evidence in the exact packed execution chart."""

    candidate_ids: torch.Tensor
    fit_objective: torch.Tensor
    holdout_objective: torch.Tensor
    forward_error: torch.Tensor
    transpose_error: torch.Tensor
    cell_margin: torch.Tensor
    accepted: torch.Tensor


class H3CompilationArtifact(NamedTuple):
    """Sole immutable owner of the complete executable student birth."""

    analysis: H3AnalyticalCompilation
    teacher: H3DeployedTeacherProjectionMap
    coordinate_maps: tuple[H3AcceptedCoordinateMap, ...]
    projections: tuple[H3PackedStudentProjection, ...]
    route_schedules: tuple[H3SparseExecutionSchedule, ...]
    index_schedules: tuple[H3SparseExecutionSchedule, ...]
    objective_trace: H3CompilationObjectiveTrace


def construct_h3_compilation_artifact(
    analysis: H3AnalyticalCompilation,
    teacher: H3DeployedTeacherProjectionMap,
    coordinate_maps: tuple[H3AcceptedCoordinateMap, ...],
    masters: tuple[H3StudentProjectionMaster, ...],
    packing: H3ProjectionPackingProgram,
    route_schedules: tuple[H3SparseExecutionSchedule, ...],
    index_schedules: tuple[H3SparseExecutionSchedule, ...],
    objective_trace: H3CompilationObjectiveTrace,
) -> H3CompilationArtifact:
    """Pack every student role in both directions and publish one artifact."""

    projections = []
    for master, forward_packer, transpose_packer in zip(
        masters,
        packing.forward_packers,
        packing.transpose_packers,
        strict=True,
    ):
        fp32_master = master.master.float()
        projections.append(
            H3PackedStudentProjection(
                master.role,
                fp32_master,
                forward_packer(fp32_master),
                transpose_packer(fp32_master),
            )
        )
    return construct_h3_compilation_artifact_from_projections(
        analysis,
        teacher,
        coordinate_maps,
        tuple(projections),
        route_schedules,
        index_schedules,
        objective_trace,
    )


def construct_h3_compilation_artifact_from_projections(
    analysis: H3AnalyticalCompilation,
    teacher: H3DeployedTeacherProjectionMap,
    coordinate_maps: tuple[H3AcceptedCoordinateMap, ...],
    projections: tuple[H3PackedStudentProjection, ...],
    route_schedules: tuple[H3SparseExecutionSchedule, ...],
    index_schedules: tuple[H3SparseExecutionSchedule, ...],
    objective_trace: H3CompilationObjectiveTrace,
) -> H3CompilationArtifact:
    """Publish already-packed projections without reconstructing their chart."""

    return H3CompilationArtifact(
        analysis,
        teacher,
        coordinate_maps,
        projections,
        route_schedules,
        index_schedules,
        objective_trace,
    )


__all__ = [
    "H3AcceptedCoordinateMap",
    "H3AnalyticalCompilation",
    "H3CompilationArtifact",
    "H3CompilationObjectiveTrace",
    "H3PackedStudentProjection",
    "H3ProjectionPackingProgram",
    "H3SparseExecutionSchedule",
    "H3StudentProjectionMaster",
    "H3StudentProjectionRole",
    "construct_h3_compilation_artifact",
    "construct_h3_compilation_artifact_from_projections",
]
