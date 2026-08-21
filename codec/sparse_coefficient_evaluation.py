"""Device relation over counted sparse coefficient publications."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.data.sparse_ordered_lookup import sparse_scale_ordered_lookup


class SparseCoefficientReconstructionRelation(NamedTuple):
    """Cumulative coefficient error and support through every scale."""

    squared_error: torch.Tensor
    scalar_count: torch.Tensor
    mean_squared_error: torch.Tensor


def _row_valid_counts(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    geometry: torch.Tensor,
) -> torch.Tensor:
    selected = geometry.index_select(0, document_ids)
    height, width, levels, cells_per_brick, channels = selected.unbind(1)
    exponent = torch.where(
        scale_ids <= 1,
        levels,
        levels - scale_ids + 1,
    ).clamp_min(0)
    span = torch.bitwise_left_shift(torch.ones_like(exponent), exponent)
    cell_count = torch.div(
        height + span - 1, span, rounding_mode="floor"
    ) * torch.div(width + span - 1, span, rounding_mode="floor")
    live_cells = (cell_count - ordinals * cells_per_brick).clamp_min(0)
    live_cells = torch.minimum(live_cells, cells_per_brick)
    channel_width = torch.where(scale_ids == 0, channels, 3 * channels)
    return live_cells * channel_width


def sparse_coefficient_reconstruction_relation(
    *,
    prediction_values: torch.Tensor,
    prediction_document_ids: torch.Tensor,
    prediction_scale_ids: torch.Tensor,
    prediction_ordinals: torch.Tensor,
    logical_prediction_rows: torch.Tensor,
    prediction_row_count: int,
    target_values: torch.Tensor,
    target_document_ids: torch.Tensor,
    target_scale_ids: torch.Tensor,
    target_ordinals: torch.Tensor,
    target_valid_counts: torch.Tensor,
    logical_target_rows: torch.Tensor,
    target_row_count: int,
    coefficient_layout_geometry: torch.Tensor,
    scale_count: int,
) -> SparseCoefficientReconstructionRelation:
    """Join two counted publications and reduce their union on accelerator."""

    predicted_values = prediction_values[:prediction_row_count].float()
    predicted_documents = prediction_document_ids[:prediction_row_count]
    predicted_scales = prediction_scale_ids[:prediction_row_count]
    predicted_ordinals = prediction_ordinals[:prediction_row_count]
    expected_values = target_values[:target_row_count].float()
    expected_documents = target_document_ids[:target_row_count]
    expected_scales = target_scale_ids[:target_row_count]
    expected_ordinals = target_ordinals[:target_row_count]
    expected_valid_counts = target_valid_counts[:target_row_count]

    prediction_positions = torch.empty(
        target_row_count,
        dtype=torch.int64,
        device=prediction_values.device,
    )
    prediction_present = torch.empty(
        target_row_count,
        dtype=torch.bool,
        device=prediction_values.device,
    )
    sparse_scale_ordered_lookup(
        expected_scales,
        expected_documents,
        expected_ordinals,
        predicted_scales,
        predicted_documents,
        predicted_ordinals,
        logical_query_count=logical_target_rows,
        logical_source_count=logical_prediction_rows,
        source_positions=prediction_positions,
        matched=prediction_present,
    )
    target_positions = torch.empty(
        prediction_row_count,
        dtype=torch.int64,
        device=prediction_values.device,
    )
    target_present = torch.empty(
        prediction_row_count,
        dtype=torch.bool,
        device=prediction_values.device,
    )
    sparse_scale_ordered_lookup(
        predicted_scales,
        predicted_documents,
        predicted_ordinals,
        expected_scales,
        expected_documents,
        expected_ordinals,
        logical_query_count=logical_prediction_rows,
        logical_source_count=logical_target_rows,
        source_positions=target_positions,
        matched=target_present,
    )

    row_width = prediction_values.shape[1]
    columns = torch.arange(
        row_width, dtype=torch.int64, device=prediction_values.device
    )
    target_coordinate_live = columns[None] < expected_valid_counts[:, None]
    prediction_source = torch.cat(
        (predicted_values, predicted_values.new_zeros(1, row_width)), dim=0
    )
    matched_prediction = prediction_source.index_select(
        0,
        torch.where(
            prediction_present,
            prediction_positions,
            torch.full_like(prediction_positions, prediction_row_count),
        ),
    )
    target_square = torch.where(
        target_coordinate_live,
        (matched_prediction - expected_values).square(),
        0.0,
    ).sum(1)

    predicted_valid_counts = _row_valid_counts(
        predicted_documents,
        predicted_scales,
        predicted_ordinals,
        coefficient_layout_geometry,
    )
    prediction_coordinate_live = columns[None] < predicted_valid_counts[:, None]
    excess_square = torch.where(
        prediction_coordinate_live & ~target_present[:, None],
        predicted_values.square(),
        0.0,
    ).sum(1)
    excess_counts = torch.where(
        target_present,
        torch.zeros_like(predicted_valid_counts),
        predicted_valid_counts,
    )

    scale_squared_error = torch.zeros(
        scale_count,
        dtype=torch.float32,
        device=prediction_values.device,
    ).scatter_add_(0, expected_scales, target_square)
    scale_squared_error.scatter_add_(0, predicted_scales, excess_square)
    scale_scalar_count = torch.zeros(
        scale_count,
        dtype=torch.int64,
        device=prediction_values.device,
    ).scatter_add_(0, expected_scales, expected_valid_counts.to(torch.int64))
    scale_scalar_count.scatter_add_(0, predicted_scales, excess_counts.to(torch.int64))
    squared_error = scale_squared_error.cumsum(0)
    scalar_count = scale_scalar_count.cumsum(0)
    return SparseCoefficientReconstructionRelation(
        squared_error=squared_error,
        scalar_count=scalar_count,
        mean_squared_error=(
            squared_error / scalar_count.clamp_min(1).to(torch.float32)
        ),
    )


__all__ = [
    "SparseCoefficientReconstructionRelation",
    "sparse_coefficient_reconstruction_relation",
]
