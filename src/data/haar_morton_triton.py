"""Fused online Haar analysis and Morton publication for packed fields."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from .coefficients import CoefficientLayout
from .morton import complete_4x4_plane_inverse
import wavelets


@triton.jit
def _haar3_morton_kernel(
    field,
    morton_ranks,
    output,
    width: tl.constexpr,
    channels: tl.constexpr,
    cells_per_brick: tl.constexpr,
):
    tile = tl.program_id(0)
    channel = tl.program_id(1)
    tile_columns: tl.constexpr = width // 8
    tile_row = tile // tile_columns
    tile_column = tile - tile_row * tile_columns
    source_row = tile_row * 8
    source_column = tile_column * 8

    fine = tl.arange(0, 16)
    fine_row = (fine // 4) * 2
    fine_column = (fine % 4) * 2
    fine_base = (
        (source_row + fine_row) * width + source_column + fine_column
    ) * channels + channel
    top_left = tl.load(field + fine_base).to(tl.float32)
    top_right = tl.load(field + fine_base + channels).to(tl.float32)
    bottom_left = tl.load(
        field + fine_base + width * channels
    ).to(tl.float32)
    bottom_right = tl.load(
        field + fine_base + width * channels + channels
    ).to(tl.float32)
    fine_lh = (
        top_left - top_right + bottom_left - bottom_right
    ) * 0.5
    fine_hl = (
        top_left + top_right - bottom_left - bottom_right
    ) * 0.5
    fine_hh = (
        top_left - top_right - bottom_left + bottom_right
    ) * 0.5

    middle = tl.arange(0, 4)
    middle_row = (middle // 2) * 4
    middle_column = (middle % 2) * 4
    middle_lh = tl.zeros((4,), tl.float32)
    middle_hl = tl.zeros((4,), tl.float32)
    middle_hh = tl.zeros((4,), tl.float32)
    for row_offset in range(4):
        for column_offset in range(4):
            source = (
                (source_row + middle_row + row_offset) * width
                + source_column
                + middle_column
                + column_offset
            ) * channels + channel
            value = tl.load(field + source).to(tl.float32)
            horizontal_sign: tl.constexpr = (
                1.0 if column_offset < 2 else -1.0
            )
            vertical_sign: tl.constexpr = (
                1.0 if row_offset < 2 else -1.0
            )
            middle_lh += value * horizontal_sign * 0.25
            middle_hl += value * vertical_sign * 0.25
            middle_hh += (
                value * horizontal_sign * vertical_sign * 0.25
            )

    approximation = tl.zeros((1,), tl.float32)
    coarse_lh = tl.zeros((1,), tl.float32)
    coarse_hl = tl.zeros((1,), tl.float32)
    coarse_hh = tl.zeros((1,), tl.float32)
    for row_offset in range(8):
        for column_offset in range(8):
            source = (
                (source_row + row_offset) * width
                + source_column
                + column_offset
            ) * channels + channel
            value = tl.load(field + source).to(tl.float32)
            horizontal_sign: tl.constexpr = (
                1.0 if column_offset < 4 else -1.0
            )
            vertical_sign: tl.constexpr = (
                1.0 if row_offset < 4 else -1.0
            )
            approximation += value * 0.125
            coarse_lh += value * horizontal_sign * 0.125
            coarse_hl += value * vertical_sign * 0.125
            coarse_hh += (
                value * horizontal_sign * vertical_sign * 0.125
            )

    coarse_slots = tl.arange(0, 4)
    coarse_values = tl.where(
        coarse_slots == 0,
        approximation,
        tl.where(
            coarse_slots == 1,
            coarse_lh,
            tl.where(coarse_slots == 2, coarse_hl, coarse_hh),
        ),
    )
    coarse_ranks = tl.load(morton_ranks + tile * 64 + coarse_slots)
    coarse_destinations = (
        (coarse_ranks // cells_per_brick) * channels + channel
    ) * cells_per_brick + coarse_ranks % cells_per_brick
    tl.store(output + coarse_destinations, coarse_values)

    middle_slots = tl.arange(0, 4)
    for band in range(3):
        middle_ranks = tl.load(
            morton_ranks + tile * 64 + 4 + band * 4 + middle_slots
        )
        middle_destinations = (
            (middle_ranks // cells_per_brick) * channels + channel
        ) * cells_per_brick + middle_ranks % cells_per_brick
        middle_values = tl.where(
            band == 0,
            middle_lh,
            tl.where(band == 1, middle_hl, middle_hh),
        )
        tl.store(output + middle_destinations, middle_values)

    fine_slots = tl.arange(0, 16)
    for band in range(3):
        fine_ranks = tl.load(
            morton_ranks + tile * 64 + 16 + band * 16 + fine_slots
        )
        fine_destinations = (
            (fine_ranks // cells_per_brick) * channels + channel
        ) * cells_per_brick + fine_ranks % cells_per_brick
        fine_values = tl.where(
            band == 0,
            fine_lh,
            tl.where(band == 1, fine_hl, fine_hh),
        )
        tl.store(output + fine_destinations, fine_values)


def _band_plane_indices(
    tile_rows: torch.Tensor,
    tile_columns: torch.Tensor,
    *,
    width: int,
    slices: tuple[slice, slice],
    block_side: int,
) -> torch.Tensor:
    local = torch.arange(
        block_side * block_side,
        dtype=torch.int64,
        device=tile_rows.device,
    )
    rows = (
        int(slices[0].start)
        + tile_rows[:, None] * block_side
        + torch.div(local, block_side, rounding_mode="floor")[None, :]
    )
    columns = (
        int(slices[1].start)
        + tile_columns[:, None] * block_side
        + local.remainder(block_side)[None, :]
    )
    return rows * width + columns


@lru_cache(maxsize=64)
def _haar3_morton_rank_plan(
    height: int,
    width: int,
    device_type: str,
    device_index: int | None,
) -> torch.Tensor:
    device = torch.device(device_type, device_index)
    tile_height = height // 8
    tile_width = width // 8
    tiles = torch.arange(
        tile_height * tile_width,
        dtype=torch.int64,
        device=device,
    )
    tile_rows = torch.div(tiles, tile_width, rounding_mode="floor")
    tile_columns = tiles.remainder(tile_width)
    slices = wavelets.band_slices(height, width, 3)
    plane_indices = torch.cat(
        (
            _band_plane_indices(
                tile_rows,
                tile_columns,
                width=width,
                slices=slices["approx"],
                block_side=1,
            ),
            *(
                _band_plane_indices(
                    tile_rows,
                    tile_columns,
                    width=width,
                    slices=slices[(name, level)],
                    block_side=1 << level,
                )
                for level in range(3)
                for name in ("lh", "hl", "hh")
            ),
        ),
        dim=1,
    )
    inverse = complete_4x4_plane_inverse(height, width, device)
    return inverse.index_select(0, plane_indices.reshape(-1)).reshape(
        tile_height * tile_width,
        64,
    ).to(torch.int32)


def haar3_morton_coefficients(
    field_values: torch.Tensor,
    layouts: tuple[CoefficientLayout, ...],
) -> torch.Tensor:
    """Coefficientify packed, unrelated channel-last fields in one pass."""

    device = field_values.device
    output = field_values.new_zeros(
        sum(layout.brick_count * layout.brick_width for layout in layouts)
    )
    flat_field = field_values.reshape(-1)
    field_start = 0
    output_start = 0
    for layout in layouts:
        ranks = _haar3_morton_rank_plan(
            layout.height,
            layout.width,
            device.type,
            device.index,
        )
        tile_count = (layout.height // 8) * (layout.width // 8)
        _haar3_morton_kernel[(tile_count, layout.channels)](
            flat_field[field_start * layout.channels :],
            ranks,
            output[output_start:],
            width=layout.width,
            channels=layout.channels,
            cells_per_brick=layout.cells_per_brick,
            num_warps=4,
        )
        field_start += layout.coefficient_count
        output_start += layout.brick_count * layout.brick_width
    return output.view(-1, layouts[0].brick_width)


__all__ = ["haar3_morton_coefficients"]
