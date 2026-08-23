"""Device-resident retained carrier for prefetched sparse Haar documents."""

import torch

from .analytic_sparse_haar import (
    PackedSourceMetadataProgram,
    PackedSparseHaarCoefficients,
)


def allocate_retained_sparse_haar_coefficients(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    row_width: int,
    document_capacity: int,
    scale_capacity: int,
    source_parameter_byte_capacity: int,
    source_metadata_row_capacity: int,
    source_metadata_payload_width: int,
    channel_capacity: int,
    cells_per_brick: int,
    rejection_minimum_threshold_scale: int,
    rejection_budget_minimum_scale: int,
) -> PackedSparseHaarCoefficients:
    """Allocate only the public coefficient relation and its O(D*S) metadata."""

    device = reference.device
    dtype = reference.dtype

    def rows(row_dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(row_capacity, dtype=row_dtype, device=device)

    scale_shape = (document_capacity, scale_capacity)
    return PackedSparseHaarCoefficients(
        values=torch.empty(
            row_capacity, row_width, dtype=dtype, device=device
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
        status=torch.zeros((), dtype=torch.int32, device=device),
        required_row_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        required_work_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        scale_offsets=torch.empty(
            scale_capacity + 1, dtype=torch.int64, device=device
        ),
        scale_document_offsets=torch.empty(
            scale_capacity,
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        scale_capacities=torch.empty(
            document_capacity,
            scale_capacity,
            dtype=torch.int64,
            device=device,
        ),
        document_scale_counts=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        field_geometry=torch.empty(
            document_capacity, 5, dtype=torch.int64, device=device
        ),
        document_rms=torch.empty(
            document_capacity, dtype=dtype, device=device
        ),
        ground_truth_scale_squared_sums=torch.empty(
            scale_shape, dtype=torch.float32, device=device
        ),
        ground_truth_scale_valid_counts=torch.empty(
            scale_shape, dtype=torch.int64, device=device
        ),
        ground_truth_scale_nonzero_counts=torch.empty(
            scale_shape, dtype=torch.int64, device=device
        ),
        log_relative_epsilon=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        rejection_w_own=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        rejection_w_sibling_deviation=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        rejection_w_concentration=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        rejection_budget=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        rejection_tiebreak_seed=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        rejection_minimum_threshold_scale=rejection_minimum_threshold_scale,
        rejection_budget_minimum_scale=rejection_budget_minimum_scale,
        coefficient_layout_geometry=torch.empty(
            document_capacity, 5, dtype=torch.int64, device=device
        ),
        source_kind_ids=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        source_artifact_ids=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        source_parameter_bytes=torch.empty(
            source_parameter_byte_capacity,
            dtype=torch.uint8,
            device=device,
        ),
        source_parameter_offsets=torch.empty(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        public_metadata_program=PackedSourceMetadataProgram(
            row_tags=torch.empty(
                source_metadata_row_capacity,
                dtype=torch.int64,
                device=device,
            ),
            values=torch.empty(
                source_metadata_row_capacity,
                source_metadata_payload_width,
                dtype=torch.int64,
                device=device,
            ),
            document_row_offsets=torch.empty(
                document_capacity + 1, dtype=torch.int64, device=device
            ),
            residual_flags=torch.empty(
                source_metadata_row_capacity,
                dtype=torch.bool,
                device=device,
            ),
        ),
        channel_capacity=channel_capacity,
        cells_per_brick=cells_per_brick,
        scale_count=scale_capacity,
    )


def retain_sparse_haar_coefficients(
    source: PackedSparseHaarCoefficients,
    destination: PackedSparseHaarCoefficients,
) -> PackedSparseHaarCoefficients:
    """Copy one logical publication and return zero-copy bounded views."""

    rows = source.values.shape[0]
    documents = source.document_scale_counts.shape[0]
    scales = source.scale_count
    destination.values[:rows].copy_(source.values)
    destination.document_ids[:rows].copy_(source.document_ids)
    destination.scale_ids[:rows].copy_(source.scale_ids)
    destination.ordinals[:rows].copy_(source.ordinals)
    destination.valid_counts[:rows].copy_(source.valid_counts)
    destination.significant[:rows].copy_(source.significant)
    destination.successor_masks[:rows].copy_(source.successor_masks)
    destination.log_critical_epsilon[:rows].copy_(
        source.log_critical_epsilon
    )
    destination.logical_row_count.copy_(source.logical_row_count)
    destination.status.copy_(source.status)
    destination.required_row_capacity.copy_(source.required_row_capacity)
    destination.required_work_capacity.copy_(source.required_work_capacity)
    destination.scale_offsets[: scales + 1].copy_(source.scale_offsets)
    destination.scale_document_offsets[:scales, : documents + 1].copy_(
        source.scale_document_offsets
    )
    destination.scale_capacities[:documents, :scales].copy_(
        source.scale_capacities
    )
    destination.document_scale_counts[:documents].copy_(
        source.document_scale_counts
    )
    destination.field_geometry[:documents].copy_(source.field_geometry)
    destination.document_rms[:documents].copy_(source.document_rms)
    destination.ground_truth_scale_squared_sums[:documents, :scales].copy_(
        source.ground_truth_scale_squared_sums
    )
    destination.ground_truth_scale_valid_counts[:documents, :scales].copy_(
        source.ground_truth_scale_valid_counts
    )
    destination.ground_truth_scale_nonzero_counts[:documents, :scales].copy_(
        source.ground_truth_scale_nonzero_counts
    )
    destination.log_relative_epsilon[:documents].copy_(
        source.log_relative_epsilon
    )
    destination.rejection_w_own[:documents].copy_(source.rejection_w_own)
    destination.rejection_w_sibling_deviation[:documents].copy_(
        source.rejection_w_sibling_deviation
    )
    destination.rejection_w_concentration[:documents].copy_(
        source.rejection_w_concentration
    )
    destination.rejection_budget[:documents].copy_(source.rejection_budget)
    destination.rejection_tiebreak_seed[:documents].copy_(
        source.rejection_tiebreak_seed
    )
    destination.coefficient_layout_geometry[:documents].copy_(
        source.coefficient_layout_geometry
    )
    destination.source_kind_ids[:documents].copy_(source.source_kind_ids)
    destination.source_artifact_ids[:documents].copy_(
        source.source_artifact_ids
    )
    source_bytes = source.source_parameter_bytes.shape[0]
    destination.source_parameter_bytes[:source_bytes].copy_(
        source.source_parameter_bytes
    )
    destination.source_parameter_offsets[: documents + 1].copy_(
        source.source_parameter_offsets
    )
    source_program = source.public_metadata_program
    source_program_rows = source_program.row_tags.shape[0]
    destination.public_metadata_program.row_tags[:source_program_rows].copy_(
        source_program.row_tags
    )
    destination.public_metadata_program.values[:source_program_rows].copy_(
        source_program.values
    )
    destination.public_metadata_program.document_row_offsets[
        : documents + 1
    ].copy_(source_program.document_row_offsets)
    destination.public_metadata_program.residual_flags[
        :source_program_rows
    ].copy_(source_program.residual_flags)
    return destination._replace(
        values=destination.values[:rows],
        document_ids=destination.document_ids[:rows],
        scale_ids=destination.scale_ids[:rows],
        ordinals=destination.ordinals[:rows],
        valid_counts=destination.valid_counts[:rows],
        significant=destination.significant[:rows],
        successor_masks=destination.successor_masks[:rows],
        log_critical_epsilon=destination.log_critical_epsilon[:rows],
        scale_offsets=destination.scale_offsets[: scales + 1],
        scale_document_offsets=(
            destination.scale_document_offsets[:scales, : documents + 1]
        ),
        scale_capacities=destination.scale_capacities[:documents, :scales],
        document_scale_counts=destination.document_scale_counts[:documents],
        field_geometry=destination.field_geometry[:documents],
        document_rms=destination.document_rms[:documents],
        ground_truth_scale_squared_sums=(
            destination.ground_truth_scale_squared_sums[:documents, :scales]
        ),
        ground_truth_scale_valid_counts=(
            destination.ground_truth_scale_valid_counts[:documents, :scales]
        ),
        ground_truth_scale_nonzero_counts=(
            destination.ground_truth_scale_nonzero_counts[:documents, :scales]
        ),
        log_relative_epsilon=destination.log_relative_epsilon[:documents],
        rejection_w_own=destination.rejection_w_own[:documents],
        rejection_w_sibling_deviation=(
            destination.rejection_w_sibling_deviation[:documents]
        ),
        rejection_w_concentration=(
            destination.rejection_w_concentration[:documents]
        ),
        rejection_budget=destination.rejection_budget[:documents],
        rejection_tiebreak_seed=(
            destination.rejection_tiebreak_seed[:documents]
        ),
        coefficient_layout_geometry=(
            destination.coefficient_layout_geometry[:documents]
        ),
        source_kind_ids=destination.source_kind_ids[:documents],
        source_artifact_ids=destination.source_artifact_ids[:documents],
        source_parameter_bytes=(
            destination.source_parameter_bytes[:source_bytes]
        ),
        source_parameter_offsets=(
            destination.source_parameter_offsets[: documents + 1]
        ),
        public_metadata_program=PackedSourceMetadataProgram(
            row_tags=(
                destination.public_metadata_program.row_tags[
                    :source_program_rows
                ]
            ),
            values=(
                destination.public_metadata_program.values[:source_program_rows]
            ),
            document_row_offsets=(
                destination.public_metadata_program.document_row_offsets[
                    : documents + 1
                ]
            ),
            residual_flags=(
                destination.public_metadata_program.residual_flags[
                    :source_program_rows
                ]
            ),
        ),
        scale_count=scales,
    )


__all__ = [
    "allocate_retained_sparse_haar_coefficients",
    "retain_sparse_haar_coefficients",
]
