"""Capacity-backed tensor ABI for open-depth analytic sparse Haar data."""

from dataclasses import dataclass

import torch

from dc_attention.sparse_keyed_segmented_reduce import (
    sparse_keyed_segmented_reduction_workspace,
)


# Column order of the per-document ``rejection_parameters`` publication
# tensor ([documents, REJECTION_PARAMETER_WIDTH] float32): the sampled
# rejection-family tuple stamped in-channel at the data boundary.  The
# budget column is the float image of the integer budget with
# REJECTION_PARAMETER_NO_BUDGET (-1.0) as the no-budget sentinel.
REJECTION_PARAMETER_COLUMN_LOG_EPSILON = 0
REJECTION_PARAMETER_COLUMN_W_OWN = 1
REJECTION_PARAMETER_COLUMN_W_SIBLING_DEVIATION = 2
REJECTION_PARAMETER_COLUMN_W_CONCENTRATION = 3
REJECTION_PARAMETER_COLUMN_BUDGET = 4
REJECTION_PARAMETER_WIDTH = 5
REJECTION_PARAMETER_NO_BUDGET = -1.0


@dataclass(frozen=True, slots=True)
class PackedAnalyticFieldGeometry:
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
    maximum_scale_count: int
    maximum_morton_bit_count: int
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
    rejection_parameters: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    source_kind_ids: torch.Tensor
    source_artifact_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    channels: int
    cells_per_brick: int
    scale_count: int

@dataclass(slots=True)
class PackedSparseHaarWorkspace:
    """Growable high-water arenas for regions, reductions, and publication."""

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
    status: torch.Tensor
    region_document_ids: torch.Tensor
    region_rows: torch.Tensor
    region_columns: torch.Tensor
    region_sizes: torch.Tensor
    region_sums: torch.Tensor
    region_count: torch.Tensor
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
    document_capacity: int,
    maximum_scale_count: int,
    physical_row_width: int,
    cells_per_brick: int,
) -> PackedSparseHaarWorkspace:
    """Allocate one stable physical arena; capacities are never task limits."""

    device = reference.device
    f32 = reference.dtype
    row_shape = (row_capacity,)
    scale_shape = (maximum_scale_count, document_capacity)

    def rows(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(row_shape, dtype=dtype, device=device)

    contribution_document_ids = rows(torch.int64)
    contribution_values = torch.empty(
        row_capacity, physical_row_width, dtype=f32, device=device
    )
    radix_workspace = sparse_keyed_segmented_reduction_workspace(
        contribution_document_ids, contribution_values
    )
    return PackedSparseHaarWorkspace(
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
        region_count=torch.zeros((), dtype=torch.int64, device=device),
        contribution_document_ids=contribution_document_ids,
        contribution_scale_ids=rows(torch.int64),
        contribution_ordinals=rows(torch.int64),
        contribution_values=contribution_values,
        contribution_count=torch.zeros((), dtype=torch.int64, device=device),
        route_mask_bits=torch.empty(
            row_capacity, 4, dtype=torch.int64, device=device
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


def bind_sparse_haar_publication(
    geometry: PackedAnalyticFieldGeometry,
    workspace: PackedSparseHaarWorkspace,
    row_count: int | None = None,
    *,
    rejection_parameters: torch.Tensor,
) -> PackedSparseHaarCoefficients:
    """Bind a non-owning typed view over one source-owned workspace.

    ``rejection_parameters`` is the source-owned per-document
    ``[documents, REJECTION_PARAMETER_WIDTH]`` float32 rejection-family
    tuple (column order above), threaded explicitly so the publication
    carries the regime in-channel.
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
        rejection_parameters=rejection_parameters,
        coefficient_layout_geometry=(
            workspace.coefficient_layout_geometry[:documents]
        ),
        source_kind_ids=geometry.source_kind_ids,
        source_artifact_ids=geometry.source_artifact_ids,
        source_parameter_bytes=geometry.source_parameter_bytes,
        source_parameter_offsets=geometry.source_parameter_offsets,
        channels=geometry.channels,
        cells_per_brick=geometry.cells_per_brick,
        scale_count=scales,
    )


__all__ = [
    "PackedAnalyticFieldGeometry",
    "PackedSparseHaarWorkspace",
    "PackedSparseHaarCoefficients",
    "REJECTION_PARAMETER_COLUMN_BUDGET",
    "REJECTION_PARAMETER_COLUMN_LOG_EPSILON",
    "REJECTION_PARAMETER_COLUMN_W_CONCENTRATION",
    "REJECTION_PARAMETER_COLUMN_W_OWN",
    "REJECTION_PARAMETER_COLUMN_W_SIBLING_DEVIATION",
    "REJECTION_PARAMETER_NO_BUDGET",
    "REJECTION_PARAMETER_WIDTH",
    "allocate_sparse_haar_workspace",
    "bind_sparse_haar_publication",
]
