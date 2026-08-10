"""Inductive sparse coefficient images whose dense rasters are impractical."""

import torch

from .analytic_sparse_haar import PackedSparseHaarCoefficients


def sparse_ztc_chain_image(
    reference: torch.Tensor,
    *,
    edge_power: int,
    coarsest_power: int = 4,
    channels: int = 3,
    cells_per_brick: int = 16,
) -> PackedSparseHaarCoefficients:
    """Construct one exact Haar/ZTC image with one surviving Morton branch.

    The image edge is ``2**edge_power`` pixels.  Its approximation band keeps
    the complete ``2**coarsest_power`` square of physical cells, while exactly
    one detail brick survives at every finer scale.  Every tensor crossing the
    data boundary is proportional to the retained rows or scale count; the
    implied raster and the absent coefficient address space are never built.
    """

    device = reference.device
    dtype = reference.dtype
    level_count = edge_power - coarsest_power
    scale_count = level_count + 1
    coarsest_cells = 1 << (2 * coarsest_power)
    root_rows = (coarsest_cells + cells_per_brick - 1) // cells_per_brick
    row_count = root_rows + scale_count - 1
    coarse_width = channels * cells_per_brick
    detail_width = 3 * coarse_width

    scale_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=device),
            root_rows
            + torch.arange(
                scale_count,
                dtype=torch.int64,
                device=device,
            ),
        )
    )
    scale_ids = torch.cat(
        (
            torch.zeros(root_rows, dtype=torch.int64, device=device),
            torch.arange(
                1,
                scale_count,
                dtype=torch.int64,
                device=device,
            ),
        )
    )
    scale_capacities = torch.empty(
        1, scale_count, dtype=torch.int64, device=device
    )
    scale_capacities[:, :2] = root_rows
    if scale_count > 2:
        detail_scales = torch.arange(
            1,
            scale_count - 1,
            dtype=torch.int64,
            device=device,
        )
        scale_capacities[:, 2:] = root_rows * torch.bitwise_left_shift(
            torch.ones_like(detail_scales),
            2 * detail_scales,
        )

    dense_valid_counts = torch.empty(
        1, scale_count, dtype=torch.int64, device=device
    )
    dense_valid_counts[:, 0] = coarsest_cells * channels
    if scale_count > 1:
        detail_scales = torch.arange(
            scale_count - 1,
            dtype=torch.int64,
            device=device,
        )
        detail_cells = coarsest_cells * torch.bitwise_left_shift(
            torch.ones_like(detail_scales),
            2 * detail_scales,
        )
        dense_valid_counts[:, 1:] = detail_cells * (3 * channels)

    values = torch.zeros(
        row_count, detail_width, dtype=dtype, device=device
    )
    values[0, 0] = dense_valid_counts[0, 0].to(dtype).sqrt()
    if scale_count > 1:
        values[root_rows:, 0] = dense_valid_counts[0, 1:].to(dtype).sqrt()

    successor_masks = torch.zeros(
        row_count, dtype=torch.uint8, device=device
    )
    if scale_count > 1:
        successor_masks[0] = 1
    if scale_count > 2:
        successor_masks[root_rows : row_count - 1] = 1

    valid_counts = torch.full(
        (row_count,), detail_width, dtype=torch.int32, device=device
    )
    valid_counts[:root_rows] = coarse_width
    significant = torch.ones(row_count, dtype=torch.bool, device=device)
    if root_rows > 1:
        significant[1:root_rows] = False

    edge = 1 << edge_power
    field_geometry = torch.tensor(
        [[edge, edge, level_count, cells_per_brick, scale_count]],
        dtype=torch.int64,
        device=device,
    )
    coefficient_layout_geometry = torch.tensor(
        [[edge, edge, level_count, cells_per_brick, channels]],
        dtype=torch.int64,
        device=device,
    )
    scale_document_offsets = torch.stack(
        (scale_offsets[:-1], scale_offsets[1:]), dim=1
    )
    scale_squared_sums = dense_valid_counts.to(torch.float32)
    provenance = torch.tensor(
        tuple(b"ztc-chain-v1"), dtype=torch.uint8, device=device
    )
    scalar_i64 = lambda value: torch.tensor(
        value, dtype=torch.int64, device=device
    )
    scalar_i32 = lambda value: torch.tensor(
        value, dtype=torch.int32, device=device
    )

    return PackedSparseHaarCoefficients(
        values=values,
        document_ids=torch.zeros(
            row_count, dtype=torch.int64, device=device
        ),
        scale_ids=scale_ids,
        ordinals=torch.zeros(row_count, dtype=torch.int64, device=device),
        valid_counts=valid_counts,
        significant=significant,
        successor_masks=successor_masks,
        logical_row_count=scalar_i64(row_count),
        status=scalar_i32(0),
        required_row_capacity=scalar_i64(row_count),
        required_work_capacity=scalar_i64(0),
        scale_offsets=scale_offsets,
        scale_document_offsets=scale_document_offsets,
        scale_capacities=scale_capacities,
        document_scale_counts=torch.tensor(
            [scale_count], dtype=torch.int64, device=device
        ),
        field_geometry=field_geometry,
        document_rms=torch.ones(1, dtype=dtype, device=device),
        ground_truth_scale_squared_sums=scale_squared_sums,
        ground_truth_scale_valid_counts=dense_valid_counts,
        log_relative_epsilon=torch.zeros(1, dtype=dtype, device=device),
        coefficient_layout_geometry=coefficient_layout_geometry,
        source_kind_ids=torch.zeros(1, dtype=torch.int64, device=device),
        source_parameter_bytes=provenance,
        source_parameter_offsets=torch.tensor(
            [0, provenance.numel()], dtype=torch.int64, device=device
        ),
        channels=channels,
        cells_per_brick=cells_per_brick,
        scale_count=scale_count,
    )


__all__ = ["sparse_ztc_chain_image"]
