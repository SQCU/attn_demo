"""Capacity-backed tensor ABI for open-depth analytic sparse Haar data."""

from dataclasses import dataclass

import torch

from .analytic_field_program import PackedAnalyticSourceProgram


@dataclass(frozen=True, slots=True)
class PackedAnalyticFieldGeometry:
    """Exact logical image geometry and source provenance for one batch."""

    image_sizes: torch.Tensor
    levels: torch.Tensor
    relative_epsilon: torch.Tensor
    log_relative_epsilon: torch.Tensor
    support_document_ids: torch.Tensor
    support_bounds: torch.Tensor
    source_kind_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    maximum_scale_count: int
    maximum_morton_bit_count: int
    maximum_field_depth: int
    maximum_root_row_count: int
    channels: int
    cells_per_brick: int


@dataclass(frozen=True, slots=True)
class PackedSparseHaarCoefficients:
    """One Kcap sparse coefficient publication with a device logical count.

    Row-leading tensors retain stable physical addresses and have capacity Kcap.
    ``logical_row_count`` and the O(D*S) offsets are the only row-presence
    authority; a coefficient-sized validity mask does not exist.
    """

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    logical_row_count: torch.Tensor
    status: torch.Tensor
    required_row_capacity: torch.Tensor
    required_work_capacity: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    scale_capacities: torch.Tensor
    document_scale_counts: torch.Tensor
    field_geometry: torch.Tensor
    document_rms: torch.Tensor
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    log_relative_epsilon: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    source_kind_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    channels: int
    cells_per_brick: int

@dataclass(slots=True)
class PackedAnalyticTraversalWorkspace:
    """Growable high-water arenas for traversal, field work, and publication."""

    row_capacity: int
    work_capacity: int
    document_capacity: int
    maximum_scale_count: int
    cells_per_brick: int
    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    logical_row_count: torch.Tensor
    candidate_values: torch.Tensor
    candidate_document_ids: torch.Tensor
    candidate_scale_ids: torch.Tensor
    candidate_ordinals: torch.Tensor
    candidate_valid_counts: torch.Tensor
    candidate_significant: torch.Tensor
    candidate_successor_masks: torch.Tensor
    candidate_variation_bounds: torch.Tensor
    candidate_parent_indices: torch.Tensor
    candidate_parent_slots: torch.Tensor
    candidate_keep: torch.Tensor
    candidate_count: torch.Tensor
    required_row_capacity: torch.Tensor
    scale_candidate_offsets: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    candidate_scale_document_offsets: torch.Tensor
    scale_document_counts: torch.Tensor
    scale_capacities: torch.Tensor
    document_scale_counts: torch.Tensor
    field_geometry: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    document_rms: torch.Tensor
    document_square_sums: torch.Tensor
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    required_work_capacity: torch.Tensor
    status: torch.Tensor
    work_classes: torch.Tensor
    work_sums: torch.Tensor
    work_square_sums: torch.Tensor
    root_work_indices: torch.Tensor


def allocate_analytic_traversal_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    work_capacity: int,
    document_capacity: int,
    maximum_scale_count: int,
    physical_row_width: int,
    cells_per_brick: int,
) -> PackedAnalyticTraversalWorkspace:
    """Allocate one stable physical arena; capacities are never task limits."""

    device = reference.device
    f32 = reference.dtype
    row_shape = (row_capacity,)
    scale_shape = (maximum_scale_count, document_capacity)

    def rows(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(row_shape, dtype=dtype, device=device)

    return PackedAnalyticTraversalWorkspace(
        row_capacity=row_capacity,
        work_capacity=work_capacity,
        document_capacity=document_capacity,
        maximum_scale_count=maximum_scale_count,
        cells_per_brick=cells_per_brick,
        values=torch.empty(
            row_capacity, physical_row_width, dtype=f32, device=device
        ),
        document_ids=rows(torch.int64),
        scale_ids=rows(torch.int64),
        ordinals=rows(torch.int64),
        valid_counts=rows(torch.int32),
        significant=rows(torch.bool),
        successor_masks=rows(torch.uint8),
        logical_row_count=torch.zeros((), dtype=torch.int64, device=device),
        candidate_values=torch.empty(
            row_capacity, physical_row_width, dtype=f32, device=device
        ),
        candidate_document_ids=rows(torch.int64),
        candidate_scale_ids=rows(torch.int64),
        candidate_ordinals=rows(torch.int64),
        candidate_valid_counts=rows(torch.int32),
        candidate_significant=rows(torch.bool),
        candidate_successor_masks=rows(torch.uint8),
        candidate_variation_bounds=rows(f32),
        candidate_parent_indices=rows(torch.int64),
        candidate_parent_slots=rows(torch.uint8),
        candidate_keep=rows(torch.bool),
        candidate_count=torch.zeros((), dtype=torch.int64, device=device),
        required_row_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        scale_candidate_offsets=torch.zeros(
            maximum_scale_count + 1, dtype=torch.int64, device=device
        ),
        scale_offsets=torch.zeros(
            maximum_scale_count + 1, dtype=torch.int64, device=device
        ),
        scale_document_offsets=torch.zeros(
            maximum_scale_count,
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        candidate_scale_document_offsets=torch.zeros(
            maximum_scale_count,
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        scale_document_counts=torch.zeros(
            scale_shape, dtype=torch.int64, device=device
        ),
        scale_capacities=torch.zeros(
            document_capacity,
            maximum_scale_count,
            dtype=torch.int64,
            device=device,
        ),
        document_scale_counts=torch.zeros(
            document_capacity, dtype=torch.int64, device=device
        ),
        field_geometry=torch.zeros(
            document_capacity, 5, dtype=torch.int64, device=device
        ),
        coefficient_layout_geometry=torch.zeros(
            document_capacity, 5, dtype=torch.int64, device=device
        ),
        document_rms=torch.zeros(
            document_capacity, dtype=f32, device=device
        ),
        document_square_sums=torch.zeros(
            document_capacity, dtype=f32, device=device
        ),
        ground_truth_scale_squared_sums=torch.zeros(
            scale_shape, dtype=torch.float32, device=device
        ),
        ground_truth_scale_valid_counts=torch.zeros(
            scale_shape, dtype=torch.int64, device=device
        ),
        required_work_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        status=torch.zeros((), dtype=torch.int32, device=device),
        work_classes=torch.empty(
            work_capacity, dtype=torch.uint8, device=device
        ),
        work_sums=torch.empty(
            work_capacity, 3, dtype=f32, device=device
        ),
        work_square_sums=torch.empty(
            work_capacity, 3, dtype=f32, device=device
        ),
        root_work_indices=torch.empty(
            row_capacity * cells_per_brick * 4,
            dtype=torch.int64,
            device=device,
        ),
    )


def bind_sparse_haar_publication(
    geometry: PackedAnalyticFieldGeometry,
    workspace: PackedAnalyticTraversalWorkspace,
) -> PackedSparseHaarCoefficients:
    """Bind a non-owning typed view over one source-owned workspace."""

    documents = geometry.image_sizes.shape[0]
    scales = geometry.maximum_scale_count
    return PackedSparseHaarCoefficients(
        values=workspace.values,
        document_ids=workspace.document_ids,
        scale_ids=workspace.scale_ids,
        ordinals=workspace.ordinals,
        valid_counts=workspace.valid_counts,
        significant=workspace.significant,
        successor_masks=workspace.successor_masks,
        logical_row_count=workspace.logical_row_count,
        status=workspace.status,
        required_row_capacity=workspace.required_row_capacity,
        required_work_capacity=workspace.required_work_capacity,
        scale_offsets=workspace.scale_offsets[: scales + 1],
        scale_document_offsets=workspace.scale_document_offsets[
            :scales, : documents + 1
        ],
        scale_capacities=workspace.scale_capacities[:documents, :scales],
        document_scale_counts=workspace.document_scale_counts[:documents],
        field_geometry=workspace.field_geometry[:documents],
        document_rms=workspace.document_rms[:documents],
        ground_truth_scale_squared_sums=(
            workspace.ground_truth_scale_squared_sums[:scales, :documents].T
        ),
        ground_truth_scale_valid_counts=(
            workspace.ground_truth_scale_valid_counts[:scales, :documents].T
        ),
        log_relative_epsilon=geometry.log_relative_epsilon,
        coefficient_layout_geometry=(
            workspace.coefficient_layout_geometry[:documents]
        ),
        source_kind_ids=geometry.source_kind_ids,
        source_parameter_bytes=geometry.source_parameter_bytes,
        source_parameter_offsets=geometry.source_parameter_offsets,
        channels=geometry.channels,
        cells_per_brick=geometry.cells_per_brick,
    )


def analyze_batched_analytic_sparse_haar(
    geometry: PackedAnalyticFieldGeometry,
    source_program: PackedAnalyticSourceProgram,
    workspace: PackedAnalyticTraversalWorkspace,
) -> PackedSparseHaarCoefficients:
    """Compatibility entry point over the explicit borrowed-tensor kernel."""

    from .analytic_sparse_haar_triton import execute_sparse_haar_traversal

    execute_sparse_haar_traversal(
        geometry.image_sizes,
        geometry.levels,
        geometry.relative_epsilon,
        source_program.document_kind_ids,
        source_program.document_artifact_ids,
        source_program.document_parameter_bytes,
        source_program.document_parameter_offsets,
        source_program.document_float_values,
        source_program.document_float_offsets,
        source_program.document_integer_values,
        source_program.document_integer_offsets,
        source_program.artifact_float_values,
        source_program.artifact_integer_values,
        source_program.kind_artifact_descriptors,
        workspace,
        maximum_scale_count=geometry.maximum_scale_count,
        maximum_morton_bit_count=geometry.maximum_morton_bit_count,
        maximum_field_depth=geometry.maximum_field_depth,
        maximum_root_row_count=geometry.maximum_root_row_count,
        channels=geometry.channels,
        cells_per_brick=geometry.cells_per_brick,
    )
    return bind_sparse_haar_publication(geometry, workspace)


__all__ = [
    "PackedAnalyticFieldGeometry",
    "PackedAnalyticTraversalWorkspace",
    "PackedSparseHaarCoefficients",
    "allocate_analytic_traversal_workspace",
    "analyze_batched_analytic_sparse_haar",
    "bind_sparse_haar_publication",
]
