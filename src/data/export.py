"""Explicit coefficient-to-display export boundary.

No function in this module returns a raster-shaped torch tensor. Synthesis
streams one tensor scanline at a time into CPU arrays, after which PNG/JPEG
encoders may consume the result.
"""

from collections.abc import Iterator, Sequence
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.data.coefficients import CoefficientLayout, unpack_subbands
import wavelets


def _level_shapes(
    height: int,
    width: int,
    levels: int,
) -> list[tuple[int, int]]:
    shapes = []
    for _ in range(levels):
        shapes.append((height, width))
        height = (height + 1) // 2
        width = (width + 1) // 2
    return shapes


def coefficient_scanlines(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> Iterator[torch.Tensor]:
    """Yield synthesized ``[batch, channel, width]`` scanlines."""

    bands = unpack_subbands(bricks, layout)
    shapes = _level_shapes(layout.height, layout.width, layout.levels)
    current = bands.approx
    for index, (lh, hl, hh) in enumerate(bands.details[:-1]):
        target = shapes[layout.levels - 1 - index]
        current = wavelets.idwt2(
            current,
            lh,
            hl,
            hh,
            bands.normalized,
            target,
        )

    lh, hl, hh = bands.details[-1]
    horizontal_low = wavelets.idwt1(
        current.transpose(-1, -2),
        hl.transpose(-1, -2),
        bands.normalized,
        layout.height,
    ).transpose(-1, -2)
    horizontal_high = wavelets.idwt1(
        lh.transpose(-1, -2),
        hh.transpose(-1, -2),
        bands.normalized,
        layout.height,
    ).transpose(-1, -2)
    for row in range(layout.height):
        yield wavelets.idwt1(
            horizontal_low[..., row, :],
            horizontal_high[..., row, :],
            bands.normalized,
            layout.width,
        )


def export_array(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> np.ndarray:
    """Return CPU ``[batch,channel,height,width]`` display samples."""

    batch = bricks.shape[0]
    output = np.empty(
        (batch, layout.channels, layout.height, layout.width),
        dtype=np.float32,
    )
    for row, values in enumerate(coefficient_scanlines(bricks, layout)):
        output[:, :, row] = values.float().detach().cpu().numpy()
    return output


def encode_png(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> list[bytes]:
    """Encode each coefficient document as one PNG byte string."""

    encoded = []
    for values in export_array(bricks, layout):
        pixels = np.round(
            np.clip(np.moveaxis(values, 0, -1), 0.0, 1.0) * 255.0
        ).astype(np.uint8)
        buffer = BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        encoded.append(buffer.getvalue())
    return encoded


def write_png(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
    destinations: Sequence[str | Path],
) -> None:
    """Transcode coefficient documents into terminal PNG files."""

    for destination, payload in zip(
        destinations,
        encode_png(bricks, layout),
    ):
        Path(destination).write_bytes(payload)
