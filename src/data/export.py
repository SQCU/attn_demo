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

from src.data.coefficients import (
    CoefficientBatch,
    CoefficientLayout,
    unpack_subbands,
)
from src.data.haar import haar_idwt1, haar_idwt2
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
    """Yield synthesized ``[channel, width]`` scanlines for one document."""

    missing = layout.brick_count - bricks.shape[-2]
    if missing > 0:
        bricks = torch.cat(
            (
                bricks,
                bricks.new_zeros(missing, layout.brick_width),
            ),
            dim=-2,
        )
    bands = unpack_subbands(bricks, layout)
    if not bands.details:
        for row in range(layout.height):
            yield bands.approx[..., row, :]
        return

    shapes = _level_shapes(layout.height, layout.width, layout.levels)
    current = bands.approx
    haar = layout.transform == "haar"
    for index, (lh, hl, hh) in enumerate(bands.details[:-1]):
        target = shapes[layout.levels - 1 - index]
        current = (
            haar_idwt2(current, lh, hl, hh)
            if haar
            else wavelets.idwt2(
                current,
                lh,
                hl,
                hh,
                bands.normalized,
                target,
            )
        )

    lh, hl, hh = bands.details[-1]
    inverse = haar_idwt1 if haar else wavelets.idwt1
    if haar:
        horizontal_low = inverse(
            current.transpose(-1, -2),
            hl.transpose(-1, -2),
        ).transpose(-1, -2)
        horizontal_high = inverse(
            lh.transpose(-1, -2),
            hh.transpose(-1, -2),
        ).transpose(-1, -2)
    else:
        horizontal_low = inverse(
            current.transpose(-1, -2),
            hl.transpose(-1, -2),
            bands.normalized,
            layout.height,
        ).transpose(-1, -2)
        horizontal_high = inverse(
            lh.transpose(-1, -2),
            hh.transpose(-1, -2),
            bands.normalized,
            layout.height,
        ).transpose(-1, -2)
    for row in range(layout.height):
        yield (
            inverse(
                horizontal_low[..., row, :],
                horizontal_high[..., row, :],
            )
            if haar
            else inverse(
                horizontal_low[..., row, :],
                horizontal_high[..., row, :],
                bands.normalized,
                layout.width,
            )
        )


def export_array(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> np.ndarray:
    """Return one terminal CPU ``[channel,height,width]`` display array."""

    output = np.empty(
        (layout.channels, layout.height, layout.width),
        dtype=np.float32,
    )
    for row, values in enumerate(coefficient_scanlines(bricks, layout)):
        output[:, row] = values.float().detach().cpu().numpy()
    return output


def encode_png(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> bytes:
    """Encode one coefficient document as a PNG byte string."""

    values = export_array(bricks, layout)
    pixels = np.round(
        np.clip(np.moveaxis(values, 0, -1), 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def encode_jpeg(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
    *,
    quality: int,
    subsampling: int,
    optimize: bool,
) -> bytes:
    """Encode one terminal coefficient document as a measured JPEG payload."""

    values = export_array(bricks, layout)
    pixels = np.round(
        np.clip(np.moveaxis(values, 0, -1), 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(
        buffer,
        format="JPEG",
        quality=quality,
        subsampling=subsampling,
        optimize=optimize,
    )
    return buffer.getvalue()


def write_png(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
    destination: str | Path,
) -> None:
    """Transcode one coefficient document into a terminal PNG file."""

    Path(destination).write_bytes(encode_png(bricks, layout))


def encode_png_documents(documents: CoefficientBatch) -> tuple[bytes, ...]:
    """Encode a heterogeneous packed collection without rectangular stacking."""

    return tuple(
        encode_png(document.bricks, document.layout)
        for document in (
            documents.document(index)
            for index in range(documents.document_count)
        )
    )


def write_png_documents(
    documents: CoefficientBatch,
    destinations: Sequence[str | Path],
) -> None:
    """Write terminal displays for a heterogeneous coefficient collection."""

    for destination, payload in zip(
        destinations,
        encode_png_documents(documents),
    ):
        Path(destination).write_bytes(payload)
