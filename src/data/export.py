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

from src.terminal_host import terminal_host_array

from src.data.coefficients import (
    CoefficientBatch,
    CoefficientLayout,
    unpack_subbands,
)
from src.data.morton import plane_order
from src.data.spectral_patches import SpectralPatchFraming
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
        output[:, row] = terminal_host_array(values.float())
    return output


def _prefix_unchunk_plane(
    patches: torch.Tensor,
    shape: tuple[int, int],
    channels: int,
    cells_per_patch: int,
) -> torch.Tensor:
    prefix_count, token_count = patches.shape[:2]
    height, width = shape
    cell_count = height * width
    sequence = (
        patches.reshape(
            prefix_count,
            token_count,
            channels,
            cells_per_patch,
        )
        .permute(0, 2, 1, 3)
        .reshape(prefix_count, channels, -1)[..., :cell_count]
    )
    _, inverse = plane_order(height, width, patches.device)
    return sequence.index_select(-1, inverse).reshape(
        prefix_count,
        channels,
        height,
        width,
    )


def export_morton_chunk_prefix_arrays(
    scale_values: tuple[torch.Tensor, ...],
    framing: SpectralPatchFraming,
    budgets: Sequence[int] | None = None,
) -> np.ndarray:
    """Synthesize every causal prefix of one ragged Morton-chunk document.

    Prefix is a leading dimension only at this terminal boundary. The model
    and coefficient data remain packed and ragged; batched lifting amortizes
    display synthesis that would otherwise repeat the same coarse work once
    for every successive OCR budget.
    """

    layout = framing.layouts[0]
    scale_counts = tuple(values.shape[0] for values in scale_values)
    prefix_count = sum(scale_counts) + 1
    prefix_budgets = torch.tensor(
        tuple(range(prefix_count)) if budgets is None else tuple(budgets),
        dtype=torch.int64,
        device=scale_values[0].device,
    )
    slices = wavelets.band_slices(
        layout.height,
        layout.width,
        layout.levels,
    )
    scale_bands = []
    scale_start = 0
    for scale, values in enumerate(scale_values):
        token_ordinals = torch.arange(
            scale_start,
            scale_start + values.shape[0],
            dtype=torch.int64,
            device=values.device,
        )
        prefixes = values.float().unsqueeze(0) * (
            token_ordinals.unsqueeze(0) < prefix_budgets.unsqueeze(1)
        ).unsqueeze(-1)
        cells = framing.cells_per_patch[scale]
        if scale == 0:
            approximation_slices = slices["approx"]
            scale_bands.append(
                (
                    _prefix_unchunk_plane(
                        prefixes,
                        (
                            approximation_slices[0].stop,
                            approximation_slices[1].stop,
                        ),
                        layout.channels,
                        cells,
                    ),
                )
            )
        else:
            level = scale - 1
            orientation_width = layout.channels * cells
            scale_bands.append(
                tuple(
                    _prefix_unchunk_plane(
                        prefixes[
                            ...,
                            orientation * orientation_width
                            : (orientation + 1) * orientation_width,
                        ],
                        (
                            slices[(name, level)][0].stop
                            - slices[(name, level)][0].start,
                            slices[(name, level)][1].stop
                            - slices[(name, level)][1].start,
                        ),
                        layout.channels,
                        cells,
                    )
                    for orientation, name in enumerate(("lh", "hl", "hh"))
                )
            )
        scale_start += values.shape[0]
    bands = wavelets.Subbands(
        levels=layout.levels,
        shape=(layout.height, layout.width),
        approx=scale_bands[0][0],
        details=tuple(scale_bands[1:]),
        normalized=True,
    )
    if layout.transform == "haar":
        fields = bands.approx
        for lh, hl, hh in bands.details:
            fields = haar_idwt2(fields, lh, hl, hh)
    else:
        fields = wavelets.waverec2(bands)
    return terminal_host_array(fields)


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
