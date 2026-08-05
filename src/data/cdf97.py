"""Packed projection of continuous fields into CDF 9/7 coefficients.

Every sampled field and lifting intermediate is a flat concatenation of
independent variable-size planes.  Shapes are host metadata; no document axis
is padded and no sampled field is materialized with height and width tensor
axes.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

import wavelets


@dataclass(frozen=True)
class PackedPlane:
    """Document-major flat values and their unrelated two-dimensional shapes."""

    values: torch.Tensor
    shapes: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class PackedSubbands:
    """A packed ragged multiresolution coefficient hierarchy."""

    levels: int
    shapes: tuple[tuple[int, int], ...]
    approx: PackedPlane
    details: tuple[
        tuple[PackedPlane, PackedPlane, PackedPlane],
        ...,
    ]


def _to_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    return values.to(
        device=device,
        non_blocking=device.type == "cuda",
    )


def _dwt2_sequence_tile(
    values: torch.Tensor,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lift one flat document through ephemeral regular sequence views.

    The public value remains a flat coefficient document.  This execution tile
    gives the stock one-dimensional lifting operator a sequence axis and a
    position axis; it neither constructs a raster-valued data type nor
    materializes a per-coefficient connectivity graph.
    """

    channels = values.shape[-1]
    rows = torch.as_strided(
        values,
        size=(height, channels, width),
        stride=(width * channels, 1, channels),
    )
    horizontal_low, horizontal_high = wavelets.dwt1(rows)
    ll, hl = wavelets.dwt1(horizontal_low.permute(2, 1, 0))
    lh, hh = wavelets.dwt1(horizontal_high.permute(2, 1, 0))

    def flatten_rows(sequences: torch.Tensor) -> torch.Tensor:
        return (
            sequences.permute(2, 0, 1)
            .contiguous()
            .view(-1, channels)
        )

    return tuple(
        flatten_rows(sequences)
        for sequences in (ll, lh, hl, hh)
    )


def _concatenate_documents(
    values: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    return values[0] if len(values) == 1 else torch.cat(values)


def _dwt2_packed(
    plane: PackedPlane,
    analysis_tile: Callable[
        [torch.Tensor, int, int],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = _dwt2_sequence_tile,
) -> tuple[PackedPlane, PackedPlane, PackedPlane, PackedPlane]:
    """Lift unrelated document shapes without per-point routing tensors."""

    document_values = []
    offset = 0
    for height, width in plane.shapes:
        count = height * width
        document_values.append(
            analysis_tile(
                plane.values[offset : offset + count],
                height,
                width,
            )
        )
        offset += count

    low_heights = tuple((height + 1) // 2 for height, _ in plane.shapes)
    high_heights = tuple(height // 2 for height, _ in plane.shapes)
    low_widths = tuple((width + 1) // 2 for _, width in plane.shapes)
    high_widths = tuple(width // 2 for _, width in plane.shapes)
    band_shapes = (
        tuple(zip(low_heights, low_widths)),
        tuple(zip(low_heights, high_widths)),
        tuple(zip(high_heights, low_widths)),
        tuple(zip(high_heights, high_widths)),
    )
    return tuple(
        PackedPlane(
            _concatenate_documents(
                tuple(values[band] for values in document_values)
            ),
            band_shapes[band],
        )
        for band in range(4)
    )


def _packed_coordinates(
    shapes: tuple[tuple[int, int], ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    counts = tuple(height * width for height, width in shapes)
    counts_tensor = torch.tensor(
        counts,
        dtype=torch.int64,
        device=device,
    )
    offsets = torch.cat(
        (counts_tensor.new_zeros(1), counts_tensor.cumsum(0))
    )
    document_ids = (
        torch.zeros(
            sum(counts),
            dtype=torch.int64,
            device=device,
        )
        if len(shapes) == 1
        else torch.bucketize(
            torch.arange(
                sum(counts),
                dtype=torch.int64,
                device=device,
            ),
            offsets[1:-1],
            right=True,
        )
    )
    heights = torch.tensor(
        tuple(height for height, _ in shapes),
        dtype=dtype,
        device=device,
    )
    widths = torch.tensor(
        tuple(width for _, width in shapes),
        dtype=dtype,
        device=device,
    )
    local = (
        torch.arange(sum(counts), device=device, dtype=torch.int64)
        - offsets[:-1].index_select(0, document_ids)
    )
    selected_widths = widths.index_select(0, document_ids)
    selected_heights = heights.index_select(0, document_ids)
    columns = local.remainder(selected_widths.to(torch.int64)).to(dtype)
    rows = torch.div(
        local,
        selected_widths.to(torch.int64),
        rounding_mode="floor",
    ).to(dtype)
    xy = torch.stack(
        (
            -1.0 + 2.0 * columns / (selected_widths - 1.0),
            -1.0 + 2.0 * rows / (selected_heights - 1.0),
        ),
        dim=-1,
    )
    aspect_scale = torch.stack(
        (
            (selected_widths / selected_heights).sqrt(),
            (selected_heights / selected_widths).sqrt(),
        ),
        dim=-1,
    )
    return xy * aspect_scale, document_ids


def sample_packed_lattices(
    sample_points: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    shapes: tuple[tuple[int, int], ...],
    device: torch.device,
    maximum_points_per_call: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample unrelated rectangular field lattices as one flat value stream."""

    xy, document_ids = _packed_coordinates(
        shapes,
        device=device,
        dtype=dtype,
    )
    sampled_spans = []
    for start in range(0, xy.shape[0], maximum_points_per_call):
        stop = min(xy.shape[0], start + maximum_points_per_call)
        sampled_spans.append(
            sample_points(
                xy[start:stop],
                document_ids[start:stop],
            )
        )
    return _concatenate_documents(tuple(sampled_spans))


def analyze_packed_scanlines(
    sample_points: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    shapes: tuple[tuple[int, int], ...],
    levels: int,
    device: torch.device,
    maximum_points_per_call: int,
    dtype: torch.dtype = torch.float32,
    analysis_tile: Callable[
        [torch.Tensor, int, int],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = _dwt2_sequence_tile,
) -> PackedSubbands:
    """Project unrelated fields with batch-wide flat sampling and lifting."""

    current = PackedPlane(
        sample_packed_lattices(
            sample_points,
            shapes=shapes,
            device=device,
            maximum_points_per_call=maximum_points_per_call,
            dtype=dtype,
        ),
        shapes,
    )
    details = []
    for _ in range(levels):
        current, lh, hl, hh = _dwt2_packed(current, analysis_tile)
        details.append((lh, hl, hh))
    details.reverse()
    return PackedSubbands(
        levels=levels,
        shapes=shapes,
        approx=current,
        details=tuple(details),
    )


def analyze_single_scanlines(
    sample_lattice: Callable[[int, int], torch.Tensor],
    *,
    shape: tuple[int, int],
    levels: int,
    maximum_points_per_call: int,
    analysis_tile: Callable[
        [torch.Tensor, int, int],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = _dwt2_sequence_tile,
) -> PackedSubbands:
    """Project one flat lattice without materializing coordinates or owners."""

    point_count = shape[0] * shape[1]
    sampled_spans = tuple(
        sample_lattice(
            start,
            min(point_count, start + maximum_points_per_call),
        )
        for start in range(0, point_count, maximum_points_per_call)
    )
    current = PackedPlane(
        _concatenate_documents(sampled_spans),
        (shape,),
    )
    details = []
    for _ in range(levels):
        current, lh, hl, hh = _dwt2_packed(current, analysis_tile)
        details.append((lh, hl, hh))
    details.reverse()
    return PackedSubbands(
        levels=levels,
        shapes=(shape,),
        approx=current,
        details=tuple(details),
    )
