"""Inductive sparse coefficient images whose dense rasters are impractical."""

import torch

from .analytic_sparse_haar import (
    PackedSparseHaarCoefficients,
    empty_source_metadata_program,
)


def sparse_ztc_chain_image(
    reference: torch.Tensor,
    *,
    edge_power: int,
    coarsest_power: int = 4,
    document_count: int = 1,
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
    row_count_per_document = root_rows + scale_count - 1
    row_count = document_count * row_count_per_document
    coarse_width = channels * cells_per_brick
    detail_width = 3 * coarse_width

    rows_per_document = torch.cat((
        torch.tensor([root_rows], dtype=torch.int64, device=device),
        torch.ones(scale_count - 1, dtype=torch.int64, device=device),
    ))
    rows_per_scale = rows_per_document * document_count
    scale_offsets = torch.cat((
        torch.zeros(1, dtype=torch.int64, device=device),
        rows_per_scale.cumsum(0),
    ))
    root_row_count = root_rows * document_count
    scale_ids = torch.cat(
        (
            torch.zeros(root_row_count, dtype=torch.int64, device=device),
            torch.arange(
                1,
                scale_count,
                dtype=torch.int64,
                device=device,
            ).repeat_interleave(document_count),
        )
    )
    scale_capacities = torch.empty(
        document_count, scale_count, dtype=torch.int64, device=device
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
        document_count, scale_count, dtype=torch.int64, device=device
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
    root_first_rows = (
        torch.arange(document_count, dtype=torch.int64, device=device)
        * root_rows
    )
    values[root_first_rows, 0] = dense_valid_counts[:, 0].to(dtype).sqrt()
    if scale_count > 1:
        values[root_row_count:, 0] = (
            dense_valid_counts[:, 1:].T.reshape(-1).to(dtype).sqrt()
        )

    successor_masks = torch.zeros(
        row_count, dtype=torch.uint8, device=device
    )
    if scale_count > 1:
        successor_masks[root_first_rows] = 1
    if scale_count > 2:
        detail_scales = scale_ids[root_row_count:]
        successor_masks[root_row_count:] = detail_scales.lt(
            scale_count - 1
        ).to(torch.uint8)

    valid_counts = torch.full(
        (row_count,), detail_width, dtype=torch.int32, device=device
    )
    valid_counts[:root_row_count] = coarse_width
    significant = torch.ones(row_count, dtype=torch.bool, device=device)
    if root_rows > 1:
        root_local_ordinals = torch.arange(
            root_rows, dtype=torch.int64, device=device
        ).repeat(document_count)
        significant[:root_row_count] = root_local_ordinals.eq(0)

    edge = 1 << edge_power
    field_geometry = torch.tensor(
        [[edge, edge, level_count, cells_per_brick, scale_count]],
        dtype=torch.int64,
        device=device,
    ).expand(document_count, -1).clone()
    coefficient_layout_geometry = torch.tensor(
        [[edge, edge, level_count, cells_per_brick, channels]],
        dtype=torch.int64,
        device=device,
    ).expand(document_count, -1).clone()
    scale_document_offsets = (
        scale_offsets[:-1, None]
        + rows_per_document[:, None]
        * torch.arange(
            document_count + 1, dtype=torch.int64, device=device
        )[None, :]
    )
    scale_squared_sums = dense_valid_counts.to(torch.float32)
    provenance_row = torch.tensor(
        tuple(b"ztc-chain-v1"), dtype=torch.uint8, device=device
    )
    provenance = provenance_row.repeat(document_count)
    scalar_i64 = lambda value: torch.tensor(
        value, dtype=torch.int64, device=device
    )
    scalar_i32 = lambda value: torch.tensor(
        value, dtype=torch.int32, device=device
    )
    successor_bits = torch.arange(4, dtype=torch.uint8, device=device)
    log_critical_epsilon = torch.where(
        successor_masks[:, None].bitwise_and(
            (1 << successor_bits)[None]
        ).ne(0),
        torch.zeros((), dtype=torch.float32, device=device),
        torch.full(
            (),
            torch.finfo(torch.float32).tiny,
            dtype=torch.float32,
            device=device,
        ).log(),
    )

    return PackedSparseHaarCoefficients(
        values=values,
        document_ids=torch.cat((
            torch.arange(
                document_count, dtype=torch.int64, device=device
            ).repeat_interleave(root_rows),
            torch.arange(
                document_count, dtype=torch.int64, device=device
            ).repeat(scale_count - 1),
        )),
        scale_ids=scale_ids,
        ordinals=torch.cat((
            torch.arange(root_rows, dtype=torch.int64, device=device).repeat(
                document_count
            ),
            torch.zeros(
                document_count * (scale_count - 1),
                dtype=torch.int64,
                device=device,
            ),
        )),
        valid_counts=valid_counts,
        significant=significant,
        successor_masks=successor_masks,
        log_critical_epsilon=log_critical_epsilon,
        logical_row_count=scalar_i64(row_count),
        status=scalar_i32(0),
        required_row_capacity=scalar_i64(row_count),
        required_work_capacity=scalar_i64(0),
        scale_offsets=scale_offsets,
        scale_document_offsets=scale_document_offsets,
        scale_capacities=scale_capacities,
        document_scale_counts=torch.full(
            (document_count,), scale_count, dtype=torch.int64, device=device
        ),
        field_geometry=field_geometry,
        document_rms=torch.ones(
            document_count, dtype=dtype, device=device
        ),
        ground_truth_scale_squared_sums=scale_squared_sums,
        ground_truth_scale_valid_counts=dense_valid_counts,
        ground_truth_scale_nonzero_counts=torch.ones(
            document_count,
            scale_count,
            dtype=torch.int64,
            device=device,
        ),
        log_relative_epsilon=torch.zeros(
            document_count, dtype=dtype, device=device
        ),
        rejection_w_own=torch.ones(
            document_count, dtype=torch.float32, device=device
        ),
        rejection_w_sibling_deviation=torch.zeros(
            document_count, dtype=torch.float32, device=device
        ),
        rejection_w_concentration=torch.zeros(
            document_count, dtype=torch.float32, device=device
        ),
        rejection_budget=torch.full(
            (document_count,), -1, dtype=torch.int64, device=device
        ),
        rejection_tiebreak_seed=torch.zeros(
            document_count, dtype=torch.int64, device=device
        ),
        rejection_minimum_threshold_scale=1,
        rejection_budget_minimum_scale=1,
        coefficient_layout_geometry=coefficient_layout_geometry,
        source_kind_ids=torch.zeros(
            document_count, dtype=torch.int64, device=device
        ),
        source_artifact_ids=torch.zeros(
            document_count, dtype=torch.int64, device=device
        ),
        source_parameter_bytes=provenance,
        source_parameter_offsets=(
            torch.arange(
                document_count + 1, dtype=torch.int64, device=device
            )
            * provenance_row.numel()
        ),
        public_metadata_program=empty_source_metadata_program(
            document_count, device=device
        ),
        channel_capacity=channels,
        cells_per_brick=cells_per_brick,
        scale_count=scale_count,
    )


__all__ = ["sparse_ztc_chain_image"]
