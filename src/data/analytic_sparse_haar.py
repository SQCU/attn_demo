"""Capacity-backed tensor ABI for open-depth analytic sparse Haar data."""

from typing import NamedTuple

import torch

from dc_attention.sparse_keyed_segmented_reduce import (
    sparse_keyed_segmented_reduction_workspace,
)

from .text_point_reduction_workspace import (
    TextPointReductionWorkspace,
    allocate_text_point_reduction_workspace,
)


class PackedSourceMetadataProgram(NamedTuple):
    """Opaque source-owned rows for the learned metadata boundary.

    Source modules choose the tags and payload semantics.  Shared sparse data
    only retains the packed device relation and aligns it to documents; it
    neither names nor injects source axes into coefficient content.
    """

    row_tags: torch.Tensor
    values: torch.Tensor
    document_row_offsets: torch.Tensor
    residual_flags: torch.Tensor


def empty_source_metadata_program(
    document_count: int,
    *,
    device: torch.device,
) -> PackedSourceMetadataProgram:
    """Return the zero-row public program for a source with no opt-in rows."""

    return PackedSourceMetadataProgram(
        row_tags=torch.empty(0, dtype=torch.int64, device=device),
        values=torch.empty(0, 0, dtype=torch.int64, device=device),
        document_row_offsets=torch.zeros(
            document_count + 1, dtype=torch.int64, device=device
        ),
        residual_flags=torch.empty(0, dtype=torch.bool, device=device),
    )


class PackedAnalyticFieldGeometry(NamedTuple):
    """Exact logical image geometry and source provenance for one batch."""

    image_sizes: torch.Tensor
    levels: torch.Tensor
    relative_epsilon: torch.Tensor
    analysis_relative_epsilon: torch.Tensor
    log_relative_epsilon: torch.Tensor
    support_document_ids: torch.Tensor
    support_bounds: torch.Tensor
    source_kind_ids: torch.Tensor
    source_artifact_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    public_metadata_program: PackedSourceMetadataProgram
    maximum_scale_count: int
    maximum_morton_bit_count: int
    maximum_root_row_count: int
    channels: int
    cells_per_brick: int


class PackedSparseHaarCoefficients(NamedTuple):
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
    log_critical_epsilon: torch.Tensor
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
    ground_truth_scale_nonzero_counts: torch.Tensor
    log_relative_epsilon: torch.Tensor
    rejection_w_own: torch.Tensor
    rejection_w_sibling_deviation: torch.Tensor
    rejection_w_concentration: torch.Tensor
    rejection_budget: torch.Tensor
    rejection_tiebreak_seed: torch.Tensor
    rejection_minimum_threshold_scale: int
    rejection_budget_minimum_scale: int
    coefficient_layout_geometry: torch.Tensor
    source_kind_ids: torch.Tensor
    source_artifact_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    public_metadata_program: PackedSourceMetadataProgram
    channel_capacity: int
    cells_per_brick: int
    scale_count: int

class PackedSparseHaarWorkspace(NamedTuple):
    """Growable high-water arenas for regions, reductions, and publication."""

    row_capacity: int
    work_capacity: int
    text_tile_capacity: int
    text_point_capacity: int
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
    log_critical_epsilon: torch.Tensor
    logical_row_count: torch.Tensor
    candidate_values: torch.Tensor
    candidate_document_ids: torch.Tensor
    candidate_scale_ids: torch.Tensor
    candidate_ordinals: torch.Tensor
    candidate_significant: torch.Tensor
    candidate_count: torch.Tensor
    required_row_capacity: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    scale_capacities: torch.Tensor
    document_scale_counts: torch.Tensor
    field_geometry: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    document_rms: torch.Tensor
    document_square_sums: torch.Tensor
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    ground_truth_scale_nonzero_counts: torch.Tensor
    required_work_capacity: torch.Tensor
    text_reduction: TextPointReductionWorkspace
    required_text_tile_capacity: torch.Tensor
    required_text_point_capacity: torch.Tensor
    status: torch.Tensor
    region_document_ids: torch.Tensor
    region_rows: torch.Tensor
    region_columns: torch.Tensor
    region_sizes: torch.Tensor
    region_sums: torch.Tensor
    region_first_children: torch.Tensor
    region_wave_offsets: torch.Tensor
    region_count: torch.Tensor
    text_document_counts: torch.Tensor
    text_document_offsets: torch.Tensor
    text_point_document_ids: torch.Tensor
    text_point_rows: torch.Tensor
    text_point_columns: torch.Tensor
    text_point_values: torch.Tensor
    text_point_corrections: torch.Tensor
    text_point_count: torch.Tensor
    text_spatial_radix_workspace: torch.Tensor
    contribution_document_ids: torch.Tensor
    contribution_scale_ids: torch.Tensor
    contribution_ordinals: torch.Tensor
    contribution_values: torch.Tensor
    contribution_count: torch.Tensor
    route_mask_bits: torch.Tensor
    reduced_route_mask_bits: torch.Tensor
    metadata_counts: torch.Tensor
    metadata_prefix: torch.Tensor
    radix_workspace: torch.Tensor


def allocate_sparse_haar_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    work_capacity: int,
    text_tile_capacity: int,
    text_point_capacity: int,
    document_capacity: int,
    maximum_scale_count: int,
    physical_row_width: int,
    cells_per_brick: int,
) -> PackedSparseHaarWorkspace:
    """Allocate one stable physical arena; capacities are never task limits."""

    device = reference.device
    f32 = reference.dtype
    row_shape = (row_capacity,)
    work_shape = (work_capacity,)
    scale_shape = (maximum_scale_count, document_capacity)

    def rows(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(row_shape, dtype=dtype, device=device)

    def work_rows(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(work_shape, dtype=dtype, device=device)

    contribution_document_ids = work_rows(torch.int64)
    contribution_values = torch.empty(
        work_capacity, physical_row_width, dtype=f32, device=device
    )
    radix_workspace = sparse_keyed_segmented_reduction_workspace(
        contribution_document_ids, contribution_values
    )
    text_point_capacity = max(text_point_capacity, 1)
    text_point_document_ids = torch.empty(
        text_point_capacity, dtype=torch.int64, device=device
    )
    text_point_values = torch.empty(
        text_point_capacity, 3, dtype=f32, device=device
    )
    text_spatial_radix_workspace = sparse_keyed_segmented_reduction_workspace(
        text_point_document_ids,
        text_point_values,
    )
    text_reduction = allocate_text_point_reduction_workspace(
        reference,
        point_capacity=text_point_capacity,
        tile_capacity=text_tile_capacity,
    )
    return PackedSparseHaarWorkspace(
        row_capacity=row_capacity,
        work_capacity=work_capacity,
        text_tile_capacity=text_reduction.tile_capacity,
        text_point_capacity=text_point_capacity,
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
        log_critical_epsilon=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        logical_row_count=torch.zeros((), dtype=torch.int64, device=device),
        candidate_values=torch.empty(
            row_capacity, physical_row_width, dtype=f32, device=device
        ),
        candidate_document_ids=rows(torch.int64),
        candidate_scale_ids=rows(torch.int64),
        candidate_ordinals=rows(torch.int64),
        candidate_significant=rows(torch.bool),
        candidate_count=torch.zeros((), dtype=torch.int64, device=device),
        required_row_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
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
        ground_truth_scale_nonzero_counts=torch.zeros(
            scale_shape, dtype=torch.int64, device=device
        ),
        required_work_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        text_reduction=text_reduction,
        required_text_tile_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        required_text_point_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        status=torch.zeros((), dtype=torch.int32, device=device),
        region_document_ids=torch.empty(
            work_capacity, dtype=torch.int64, device=device
        ),
        region_rows=torch.empty(
            work_capacity, dtype=torch.int64, device=device
        ),
        region_columns=torch.empty(
            work_capacity, dtype=torch.int64, device=device
        ),
        region_sizes=torch.empty(
            work_capacity, dtype=torch.int64, device=device
        ),
        region_sums=torch.empty(
            work_capacity, 3, dtype=f32, device=device
        ),
        region_first_children=torch.empty(
            work_capacity, dtype=torch.int64, device=device
        ),
        region_wave_offsets=torch.zeros(
            maximum_scale_count + 2, dtype=torch.int64, device=device
        ),
        region_count=torch.zeros((), dtype=torch.int64, device=device),
        text_document_counts=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        text_document_offsets=torch.empty(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        text_point_document_ids=text_point_document_ids,
        text_point_rows=torch.empty_like(text_point_document_ids),
        text_point_columns=torch.empty_like(text_point_document_ids),
        text_point_values=text_point_values,
        text_point_corrections=torch.empty(
            text_point_capacity, dtype=f32, device=device
        ),
        text_point_count=torch.zeros((), dtype=torch.int64, device=device),
        text_spatial_radix_workspace=text_spatial_radix_workspace,
        contribution_document_ids=contribution_document_ids,
        contribution_scale_ids=work_rows(torch.int64),
        contribution_ordinals=work_rows(torch.int64),
        contribution_values=contribution_values,
        contribution_count=torch.zeros((), dtype=torch.int64, device=device),
        route_mask_bits=torch.empty(
            work_capacity, 4, dtype=torch.int64, device=device
        ),
        reduced_route_mask_bits=torch.empty(
            row_capacity, 4, dtype=torch.int64, device=device
        ),
        metadata_counts=torch.empty(
            maximum_scale_count * document_capacity,
            dtype=torch.int64,
            device=device,
        ),
        metadata_prefix=torch.empty(
            maximum_scale_count * document_capacity,
            dtype=torch.int64,
            device=device,
        ),
        radix_workspace=radix_workspace,
    )


def bind_sparse_haar_producer_arena(
    geometry: PackedAnalyticFieldGeometry,
    workspace: PackedSparseHaarWorkspace,
    row_count: int | None = None,
    *,
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    rejection_budget: torch.Tensor,
    rejection_tiebreak_seed: torch.Tensor,
    rejection_minimum_threshold_scale: int,
    rejection_budget_minimum_scale: int,
) -> PackedSparseHaarCoefficients:
    """Bind a private non-owning view over one source-owned padded arena.

    The explicit rejection operands retain their native dtypes. In particular,
    row budgets and random streams remain int64 rather than being routed through
    a lossy float metadata side channel.
    """

    documents = geometry.image_sizes.shape[0]
    scales = geometry.maximum_scale_count
    rows = workspace.row_capacity if row_count is None else row_count
    return PackedSparseHaarCoefficients(
        values=workspace.values[:rows],
        document_ids=workspace.document_ids[:rows],
        scale_ids=workspace.scale_ids[:rows],
        ordinals=workspace.ordinals[:rows],
        valid_counts=workspace.valid_counts[:rows],
        significant=workspace.significant[:rows],
        successor_masks=workspace.successor_masks[:rows],
        log_critical_epsilon=workspace.log_critical_epsilon[:rows],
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
        ground_truth_scale_nonzero_counts=(
            workspace.ground_truth_scale_nonzero_counts[
                :scales, :documents
            ].T
        ),
        log_relative_epsilon=geometry.log_relative_epsilon,
        rejection_w_own=rejection_w_own,
        rejection_w_sibling_deviation=rejection_w_sibling_deviation,
        rejection_w_concentration=rejection_w_concentration,
        rejection_budget=rejection_budget,
        rejection_tiebreak_seed=rejection_tiebreak_seed,
        rejection_minimum_threshold_scale=(
            rejection_minimum_threshold_scale
        ),
        rejection_budget_minimum_scale=rejection_budget_minimum_scale,
        coefficient_layout_geometry=(
            workspace.coefficient_layout_geometry[:documents]
        ),
        source_kind_ids=geometry.source_kind_ids,
        source_artifact_ids=geometry.source_artifact_ids,
        source_parameter_bytes=geometry.source_parameter_bytes,
        source_parameter_offsets=geometry.source_parameter_offsets,
        public_metadata_program=geometry.public_metadata_program,
        channel_capacity=workspace.values.shape[1] // (
            3 * geometry.cells_per_brick
        ),
        cells_per_brick=geometry.cells_per_brick,
        scale_count=scales,
    )


__all__ = [
    "PackedAnalyticFieldGeometry",
    "PackedSourceMetadataProgram",
    "PackedSparseHaarWorkspace",
    "PackedSparseHaarCoefficients",
    "allocate_sparse_haar_workspace",
    "bind_sparse_haar_producer_arena",
    "empty_source_metadata_program",
]
