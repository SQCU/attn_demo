"""Held-out coefficient metrics over counted sparse row publications."""

from __future__ import annotations

import numpy as np
import torch


def _valid_count(
    geometry: np.ndarray,
    scale: int,
    ordinal: int,
) -> int:
    height, width, levels, cells_per_brick, channels = (
        int(value) for value in geometry
    )
    exponent = levels if scale <= 1 else levels - scale + 1
    span = 1 << max(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    live_cells = min(max(cells - ordinal * cells_per_brick, 0), cells_per_brick)
    return live_cells * (channels if scale == 0 else 3 * channels)


def sparse_coefficient_reconstruction_report(
    *,
    prediction_values: torch.Tensor,
    prediction_document_ids: torch.Tensor,
    prediction_scale_ids: torch.Tensor,
    prediction_ordinals: torch.Tensor,
    logical_prediction_rows: torch.Tensor,
    target_values: torch.Tensor,
    target_document_ids: torch.Tensor,
    target_scale_ids: torch.Tensor,
    target_ordinals: torch.Tensor,
    target_valid_counts: torch.Tensor,
    logical_target_rows: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    complete_scale_count: int,
) -> dict[str, float]:
    """Evaluate implicit-zero misses and explicit excess sparse rows exactly."""

    prediction_rows = int(logical_prediction_rows.detach().cpu())
    target_rows = int(logical_target_rows.detach().cpu())
    predicted = prediction_values[:prediction_rows].float().detach().cpu().numpy()
    prediction_documents = (
        prediction_document_ids[:prediction_rows].detach().cpu().numpy()
    )
    prediction_scales = prediction_scale_ids[:prediction_rows].detach().cpu().numpy()
    prediction_morton = prediction_ordinals[:prediction_rows].detach().cpu().numpy()
    expected = target_values[:target_rows].float().detach().cpu().numpy()
    target_documents = target_document_ids[:target_rows].detach().cpu().numpy()
    target_scales = target_scale_ids[:target_rows].detach().cpu().numpy()
    target_morton = target_ordinals[:target_rows].detach().cpu().numpy()
    target_counts = target_valid_counts[:target_rows].detach().cpu().numpy()
    geometries = coefficient_layout_geometry.detach().cpu().numpy()

    prediction_index = {
        (int(document), int(scale), int(ordinal)): row
        for row, (document, scale, ordinal) in enumerate(
            zip(
                prediction_documents,
                prediction_scales,
                prediction_morton,
                strict=True,
            )
        )
        if int(scale) < complete_scale_count
    }
    target_keys = set()
    squared_error = 0.0
    scalar_count = 0
    for row, (document, scale, ordinal, valid) in enumerate(
        zip(
            target_documents,
            target_scales,
            target_morton,
            target_counts,
            strict=True,
        )
    ):
        scale = int(scale)
        if scale >= complete_scale_count:
            continue
        key = (int(document), scale, int(ordinal))
        target_keys.add(key)
        count = int(valid)
        prediction_row = prediction_index.get(key)
        difference = (
            -expected[row, :count]
            if prediction_row is None
            else predicted[prediction_row, :count] - expected[row, :count]
        )
        squared_error += float(np.dot(difference, difference))
        scalar_count += count
    for key, row in prediction_index.items():
        if key in target_keys:
            continue
        document, scale, ordinal = key
        count = _valid_count(geometries[document], scale, ordinal)
        values = predicted[row, :count]
        squared_error += float(np.dot(values, values))
        scalar_count += count
    mse = squared_error / max(scalar_count, 1)
    return {
        "total": mse,
        "coefficient_mse": mse,
        "compared_scalar_count": scalar_count,
    }


__all__ = ["sparse_coefficient_reconstruction_report"]
