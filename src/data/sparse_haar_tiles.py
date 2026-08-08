"""Bounded-tile visualization directly from sparse Morton Haar rows.

This is intentionally not a dense inverse transform.  A requested output tile
walks its own coarse-to-fine coefficient paths, looks up only named sparse
rows, writes one independently compressed PNG, and releases the tile.  Image
geometry may therefore be far larger than addressable host memory.
"""

from dataclasses import asdict, dataclass
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .coefficients import CoefficientLayout


@dataclass(frozen=True, slots=True)
class SparseHaarTilePyramid:
    name: str
    source_height: int
    source_width: int
    rendered_height: int
    rendered_width: int
    represented_scale_count: int
    available_scale_count: int
    tile_size: int
    tiles: tuple[dict[str, object], ...]


def _rectangular_morton_ranks(
    rows: torch.Tensor,
    columns: torch.Tensor,
    *,
    height: int,
    width: int,
) -> torch.Tensor:
    """Vectorized compact Morton ranks with only tile-sized operands."""

    ranks = torch.zeros_like(rows, dtype=torch.int64)
    bit_count = (max(height, width) - 1).bit_length()
    for bit in reversed(range(bit_count)):
        half = 1 << bit
        parent_shift = bit + 1
        row_bases = rows.bitwise_right_shift(parent_shift).bitwise_left_shift(
            parent_shift
        )
        column_bases = (
            columns.bitwise_right_shift(parent_shift).bitwise_left_shift(
                parent_shift
            )
        )
        upper_rows = (height - row_bases).clamp(min=0, max=half)
        lower_rows = (height - row_bases - half).clamp(min=0, max=half)
        left_columns = (width - column_bases).clamp(min=0, max=half)
        right_columns = (width - column_bases - half).clamp(
            min=0, max=half
        )
        child = (
            rows.bitwise_right_shift(bit).bitwise_and(1).bitwise_left_shift(1)
            | columns.bitwise_right_shift(bit).bitwise_and(1)
        )
        ranks.add_(torch.where(child.gt(0), upper_rows * left_columns, 0))
        ranks.add_(torch.where(child.gt(1), upper_rows * right_columns, 0))
        ranks.add_(torch.where(child.gt(2), lower_rows * left_columns, 0))
    return ranks


def _lookup_cells(
    values: torch.Tensor,
    ordinals: torch.Tensor,
    ranks: torch.Tensor,
    *,
    cells_per_row: int,
    channels: int,
    detail: bool,
) -> torch.Tensor:
    """Gather sparse cells, returning zero for absent row ordinals."""

    shape = (*ranks.shape, 3, channels) if detail else (*ranks.shape, channels)
    result = values.new_zeros(shape, dtype=torch.float32)
    if ordinals.numel() == 0:
        return result
    row_ordinals = torch.div(ranks, cells_per_row, rounding_mode="floor")
    cells = ranks.remainder(cells_per_row)
    positions = torch.searchsorted(ordinals, row_ordinals.reshape(-1))
    present = positions.lt(ordinals.shape[0])
    clamped = positions.clamp(max=ordinals.shape[0] - 1)
    present &= ordinals.index_select(0, clamped).eq(row_ordinals.reshape(-1))
    if not present.any():
        return result
    source = (
        values.float().reshape(-1, 3, channels, cells_per_row)
        if detail
        else values.float().reshape(-1, channels, cells_per_row)
    )
    selected_rows = clamped[present]
    selected_cells = cells.reshape(-1)[present]
    if detail:
        gathered = source[selected_rows, :, :, selected_cells]
    else:
        gathered = source[selected_rows, :, selected_cells]
    result.reshape(-1, *result.shape[-(2 if detail else 1):])[present] = gathered
    return result


def reconstruct_sparse_haar_tile(
    layout: CoefficientLayout,
    scale_values: tuple[torch.Tensor, ...],
    scale_ordinals: tuple[torch.Tensor, ...],
    *,
    represented_scale_count: int,
    top: int,
    left: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Inverse-transform exactly one output tile with O(tile area) storage."""

    if layout.transform != "haar":
        raise ValueError("sparse tile reconstruction requires Haar coefficients")
    if represented_scale_count <= 0:
        raise ValueError("at least the approximation scale is required")
    if represented_scale_count > min(len(scale_values), len(scale_ordinals)):
        raise ValueError("requested preview scale is absent from sparse rows")
    output_height = (layout.height >> layout.levels) << (
        represented_scale_count - 1
    )
    output_width = (layout.width >> layout.levels) << (
        represented_scale_count - 1
    )
    if min(top, left, height, width) < 0 or top + height > output_height or (
        left + width > output_width
    ):
        raise ValueError("tile lies outside represented sparse image geometry")
    if height == 0 or width == 0:
        return scale_values[0].new_empty(height, width, layout.channels).float()

    device = scale_values[0].device
    rows = torch.arange(top, top + height, dtype=torch.int64, device=device)
    columns = torch.arange(left, left + width, dtype=torch.int64, device=device)
    output_rows, output_columns = torch.meshgrid(rows, columns, indexing="ij")
    coarse_shift = represented_scale_count - 1
    coarse_rows = output_rows.bitwise_right_shift(coarse_shift)
    coarse_columns = output_columns.bitwise_right_shift(coarse_shift)
    coarse_height = layout.height >> layout.levels
    coarse_width = layout.width >> layout.levels
    approximation_ranks = _rectangular_morton_ranks(
        coarse_rows,
        coarse_columns,
        height=coarse_height,
        width=coarse_width,
    )
    approximation = _lookup_cells(
        scale_values[0],
        scale_ordinals[0],
        approximation_ranks,
        cells_per_row=layout.cells_per_brick,
        channels=layout.channels,
        detail=False,
    )
    for scale in range(1, represented_scale_count):
        child_shift = represented_scale_count - 1 - scale
        parent_rows = output_rows.bitwise_right_shift(child_shift + 1)
        parent_columns = output_columns.bitwise_right_shift(child_shift + 1)
        grid_height = coarse_height << (scale - 1)
        grid_width = coarse_width << (scale - 1)
        ranks = _rectangular_morton_ranks(
            parent_rows,
            parent_columns,
            height=grid_height,
            width=grid_width,
        )
        details = _lookup_cells(
            scale_values[scale],
            scale_ordinals[scale],
            ranks,
            cells_per_row=layout.cells_per_brick,
            channels=layout.channels,
            detail=True,
        )
        row_bit = output_rows.bitwise_right_shift(child_shift).bitwise_and(1)
        column_bit = (
            output_columns.bitwise_right_shift(child_shift).bitwise_and(1)
        )
        signs = torch.stack((
            1.0 - 2.0 * column_bit,
            1.0 - 2.0 * row_bit,
            1.0 - 2.0 * row_bit.bitwise_xor(column_bit),
        ), dim=-1).to(details.dtype)
        approximation = (
            approximation + (details * signs[..., :, None]).sum(dim=-2)
        ) * 0.5
    return approximation


def _preview_scale_count(
    layout: CoefficientLayout,
    available_scale_count: int,
    tile_size: int,
    maximum_tiles: int,
) -> int:
    represented = available_scale_count
    while represented > 1:
        height = (layout.height >> layout.levels) << (represented - 1)
        width = (layout.width >> layout.levels) << (represented - 1)
        tile_count = ((height + tile_size - 1) // tile_size) * (
            (width + tile_size - 1) // tile_size
        )
        if tile_count <= maximum_tiles:
            break
        represented -= 1
    return represented


def write_sparse_haar_tile_pyramid(
    destination: Path,
    *,
    name: str,
    layout: CoefficientLayout,
    scale_values: tuple[torch.Tensor, ...],
    scale_ordinals: tuple[torch.Tensor, ...],
    available_scale_count: int,
    tile_size: int = 128,
    maximum_tiles: int = 256,
) -> SparseHaarTilePyramid:
    """Write a bounded independently-compressed preview from sparse rows."""

    if tile_size <= 0 or maximum_tiles <= 0:
        raise ValueError("tile size and tile count budget must be positive")
    destination.mkdir(parents=True, exist_ok=True)
    represented = _preview_scale_count(
        layout, available_scale_count, tile_size, maximum_tiles
    )
    height = (layout.height >> layout.levels) << (represented - 1)
    width = (layout.width >> layout.levels) << (represented - 1)
    tiles = []
    for top in range(0, height, tile_size):
        tile_height = min(tile_size, height - top)
        for left in range(0, width, tile_size):
            tile_width = min(tile_size, width - left)
            tile = reconstruct_sparse_haar_tile(
                layout,
                scale_values,
                scale_ordinals,
                represented_scale_count=represented,
                top=top,
                left=left,
                height=tile_height,
                width=tile_width,
            )
            pixels = (
                tile.detach().clamp(0.0, 1.0).mul(255.0).round()
                .to(torch.uint8).cpu().numpy()
            )
            filename = f"tile_{top:012d}_{left:012d}.png"
            Image.fromarray(np.ascontiguousarray(pixels), mode="RGB").save(
                destination / filename,
                optimize=True,
            )
            tiles.append({
                "path": filename,
                "top": top,
                "left": left,
                "height": tile_height,
                "width": tile_width,
            })
    result = SparseHaarTilePyramid(
        name=name,
        source_height=layout.height,
        source_width=layout.width,
        rendered_height=height,
        rendered_width=width,
        represented_scale_count=represented,
        available_scale_count=available_scale_count,
        tile_size=tile_size,
        tiles=tuple(tiles),
    )
    (destination / "manifest.json").write_text(
        json.dumps({
            "format": "attn_demo_sparse_haar_png_tiles_v1",
            **asdict(result),
        }, indent=2, sort_keys=True) + "\n"
    )
    return result


def write_sparse_haar_comparison_page(
    destination: Path,
    *,
    title: str,
    input_pyramid: SparseHaarTilePyramid,
    reconstruction_pyramid: SparseHaarTilePyramid,
) -> Path:
    """Write a lightweight figure page referencing compressed tiles only."""

    def panel(label: str, root: str, pyramid: SparseHaarTilePyramid) -> str:
        images = "".join(
            f'<img src="{root}/{html.escape(str(tile["path"]))}" '
            f'style="position:absolute;left:{tile["left"]}px;'
            f'top:{tile["top"]}px;width:{tile["width"]}px;'
            f'height:{tile["height"]}px" loading="lazy">'
            for tile in pyramid.tiles
        )
        return (
            f"<section><h2>{html.escape(label)}</h2>"
            f"<p>{pyramid.rendered_width}&times;{pyramid.rendered_height}; "
            f"{pyramid.represented_scale_count}/{pyramid.available_scale_count} "
            "available scales</p>"
            f'<div class="raster" style="width:{pyramid.rendered_width}px;'
            f'height:{pyramid.rendered_height}px">{images}</div></section>'
        )

    destination.mkdir(parents=True, exist_ok=True)
    page = destination / "index.html"
    page.write_text(
        "<!doctype html><meta charset=utf-8>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font:14px system-ui;background:#111;color:#eee;margin:20px}"
        "main{display:flex;gap:24px;align-items:flex-start;overflow:auto}"
        ".raster{position:relative;background:#000;image-rendering:auto}"
        "h1,h2,p{margin:.4em 0}</style>"
        f"<h1>{html.escape(title)}</h1><main>"
        + panel("input", "input", input_pyramid)
        + panel("reconstruction", "reconstruction", reconstruction_pyramid)
        + "</main>"
    )
    return page


__all__ = [
    "SparseHaarTilePyramid",
    "reconstruct_sparse_haar_tile",
    "write_sparse_haar_comparison_page",
    "write_sparse_haar_tile_pyramid",
]
