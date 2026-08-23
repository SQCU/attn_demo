"""Lower scale-major Morton patches to one counted Haar row carrier.

The fixed-depth tokenizer already emits coefficient patches in scale-major
Morton order.  Evaluation does not need to rebuild Mallat planes from those
patches.  This functional only changes the row blocking: patch cells are split
into the coefficient bricks consumed by the shared sparse Haar device view.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .spectral_patches import SpectralDecoderGeometry, SpectralPatchFraming


class CountedSpectralHaarRows(NamedTuple):
    """Device tensors sufficient for counted sparse Haar evaluation."""

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    logical_row_count: torch.Tensor
    scale_document_offsets: torch.Tensor
    document_scale_counts: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    channels: int
    cells_per_brick: int
    scalar_order: str


def _brick_scale_values(
    values: torch.Tensor,
    *,
    orientations: int,
    channels: int,
    cells_per_patch: int,
    cells_per_brick: int,
    scalar_order: str,
) -> tuple[torch.Tensor, int]:
    groups = (cells_per_patch + cells_per_brick - 1) // cells_per_brick
    padded_cells = groups * cells_per_brick
    if scalar_order == "cell_major_component_minor":
        planes = values.reshape(
            values.shape[0], cells_per_patch, orientations, channels
        ).permute(0, 2, 3, 1)
    elif scalar_order == "component_major_cell_minor":
        planes = values.reshape(
            values.shape[0], orientations, channels, cells_per_patch
        )
    else:
        raise ValueError(
            "scalar_order must be component_major_cell_minor or "
            "cell_major_component_minor"
        )
    if padded_cells != cells_per_patch:
        planes = torch.nn.functional.pad(
            planes, (0, padded_cells - cells_per_patch)
        )
    grouped = planes.reshape(
        values.shape[0],
        orientations,
        channels,
        groups,
        cells_per_brick,
    )
    rows = (
        grouped.permute(0, 3, 4, 1, 2)
        if scalar_order == "cell_major_component_minor"
        else grouped.permute(0, 3, 1, 2, 4)
    ).reshape(
        values.shape[0] * groups,
        orientations * channels * cells_per_brick,
    )
    physical_width = 3 * channels * cells_per_brick
    if rows.shape[1] != physical_width:
        rows = torch.nn.functional.pad(
            rows, (0, physical_width - rows.shape[1])
        )
    return rows, groups


def _scale_row_coordinates(
    offsets: torch.Tensor,
    *,
    groups: int,
    scale: int,
    row_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    row_offsets = offsets.to(torch.int64) * groups
    counts = row_offsets.diff()
    documents = torch.arange(
        counts.shape[0], dtype=torch.int64, device=offsets.device
    ).repeat_interleave(counts)
    rows = torch.arange(
        row_count, dtype=torch.int64, device=offsets.device
    )
    ordinals = rows - row_offsets[:-1].repeat_interleave(counts)
    scales = torch.full_like(ordinals, scale)
    return row_offsets, documents, scales, ordinals


def _counted_valid_counts(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    *,
    cells_per_brick: int,
) -> torch.Tensor:
    """Count live scalar prefixes from native document and scale geometry."""

    row_geometry = coefficient_layout_geometry.index_select(
        0,
        document_ids,
    )
    levels = row_geometry[:, 2]
    exponents = torch.where(
        scale_ids <= 1,
        levels,
        levels - scale_ids + 1,
    ).clamp_min(0)
    spans = torch.bitwise_left_shift(
        torch.ones_like(exponents), exponents
    )
    cells = (
        torch.div(
            row_geometry[:, 0] + spans - 1,
            spans,
            rounding_mode="floor",
        )
        * torch.div(
            row_geometry[:, 1] + spans - 1,
            spans,
            rounding_mode="floor",
        )
    )
    return (
        (cells - ordinals * cells_per_brick).clamp(
            min=0,
            max=cells_per_brick,
        )
        * row_geometry[:, 4]
        * torch.where(scale_ids == 0, 1, 3)
    ).to(torch.int32)


def counted_scalar_metric_space(
    *,
    values: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    valid_counts: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    channels: int,
    cells_per_brick: int,
    scalar_order: str,
) -> dict[str, torch.Tensor]:
    """Measure counted-prefix coverage and partial-brick retained energy.

    The returned compact tensors remain device-resident until the existing
    evaluation receipt materializes them.  Energy is reported only for the
    partial final bricks, indexed as `[orientation, channel]`; approximation
    energy occupies orientation zero.
    """

    device = values.device
    live_rows = torch.ones(
        values.shape[0],
        dtype=torch.bool,
        device=device,
    )
    expected_counts = _counted_valid_counts(
        document_ids,
        scale_ids,
        ordinals,
        coefficient_layout_geometry,
        cells_per_brick=cells_per_brick,
    )
    components = torch.where(
        scale_ids == 0,
        1,
        3,
    )
    full_counts = (
        components * channels * cells_per_brick
    ).to(expected_counts.dtype)
    live_cells = torch.div(
        expected_counts,
        components * channels,
        rounding_mode="floor",
    )
    columns = torch.arange(
        values.shape[1],
        dtype=torch.int64,
        device=device,
    )
    if scalar_order == "cell_major_component_minor":
        scalar_channels = columns.remainder(channels)
        scalar_orientations = torch.div(
            columns,
            channels,
            rounding_mode="floor",
        ).remainder(components[:, None])
        scalar_cells = torch.div(
            columns,
            components[:, None] * channels,
            rounding_mode="floor",
        )
        physical_components = columns[None, :].lt(
            full_counts[:, None]
        )
    elif scalar_order == "component_major_cell_minor":
        scalar_channels = torch.div(
            columns,
            cells_per_brick,
            rounding_mode="floor",
        ).remainder(channels)
        scalar_orientations = torch.div(
            columns,
            channels * cells_per_brick,
            rounding_mode="floor",
        ).expand(values.shape[0], -1)
        scalar_cells = columns.remainder(cells_per_brick)
        physical_components = scalar_orientations.lt(components[:, None])
    else:
        raise ValueError(
            "scalar_order must be component_major_cell_minor or "
            "cell_major_component_minor"
        )
    geometry_valid = (
        live_rows[:, None]
        & physical_components
        & scalar_cells.lt(live_cells[:, None])
    )
    prefix_valid = live_rows[:, None] & columns[None, :].lt(
        valid_counts[:, None]
    )
    retained = geometry_valid & prefix_valid
    missing = geometry_valid & ~prefix_valid
    partial_rows = live_rows & expected_counts.lt(full_counts)
    slots = scalar_orientations * channels + scalar_channels

    def summarize(mask: torch.Tensor) -> torch.Tensor:
        counts = torch.zeros(
            3 * channels,
            dtype=torch.int64,
            device=device,
        )
        return counts.index_add_(
            0,
            slots.reshape(-1),
            mask.to(torch.int64).reshape(-1),
        ).reshape(3, channels)

    partial_energy = torch.zeros(
        3 * channels,
        dtype=torch.float32,
        device=device,
    ).index_add_(
        0,
        slots.reshape(-1),
        (
            values.float().square()
            * (retained & partial_rows[:, None])
        ).reshape(-1),
    ).reshape(3, channels)
    expected_by_orientation_channel = summarize(geometry_valid)
    retained_by_orientation_channel = summarize(retained)
    missing_by_orientation_channel = summarize(missing)
    return {
        "live_row_count": live_rows.sum(),
        "partial_row_count": partial_rows.sum(),
        "expected_live_scalar_count": expected_by_orientation_channel.sum(),
        "retained_live_scalar_count": retained_by_orientation_channel.sum(),
        "missing_live_scalar_count": missing_by_orientation_channel.sum(),
        "expected_live_scalars_by_orientation_channel": (
            expected_by_orientation_channel
        ),
        "retained_live_scalars_by_orientation_channel": (
            retained_by_orientation_channel
        ),
        "missing_live_scalars_by_orientation_channel": (
            missing_by_orientation_channel
        ),
        "partial_retained_energy_by_orientation_channel": partial_energy,
        "partial_retained_energy_by_channel": partial_energy.sum(0),
        "partial_retained_energy_by_orientation": partial_energy.sum(1),
    }


def spectral_morton_chunks_to_counted_haar_rows(
    scale_values: tuple[torch.Tensor, ...],
    framing: SpectralPatchFraming | SpectralDecoderGeometry,
    *,
    cells_per_brick: int,
    scalar_order: str,
) -> CountedSpectralHaarRows:
    """Reblock existing device Morton patches without synthesizing an image."""

    channels = framing.layouts[0].channels
    row_values = []
    row_offsets = []
    row_documents = []
    row_scales = []
    row_ordinals = []
    global_row_start = 0
    for scale, (values, offsets, cells_per_patch) in enumerate(
        zip(
            scale_values,
            framing.scale_document_offsets,
            framing.cells_per_patch,
            strict=True,
        )
    ):
        rows, groups = _brick_scale_values(
            values,
            orientations=1 if scale == 0 else 3,
            channels=channels,
            cells_per_patch=int(cells_per_patch),
            cells_per_brick=cells_per_brick,
            scalar_order=scalar_order,
        )
        offsets_rows, documents, scales, ordinals = _scale_row_coordinates(
            offsets,
            groups=groups,
            scale=scale,
            row_count=rows.shape[0],
        )
        row_values.append(rows)
        row_offsets.append(offsets_rows + global_row_start)
        row_documents.append(documents)
        row_scales.append(scales)
        row_ordinals.append(ordinals)
        global_row_start += rows.shape[0]

    values = torch.cat(tuple(row_values))
    document_ids = torch.cat(tuple(row_documents))
    scale_ids = torch.cat(tuple(row_scales))
    ordinals = torch.cat(tuple(row_ordinals))
    geometry = torch.tensor(
        tuple(
            (
                layout.height,
                layout.width,
                layout.levels,
                cells_per_brick,
                layout.channels,
            )
            for layout in framing.layouts
        ),
        dtype=torch.int64,
        device=values.device,
    )
    valid_counts = _counted_valid_counts(
        document_ids,
        scale_ids,
        ordinals,
        geometry,
        cells_per_brick=cells_per_brick,
    )
    return CountedSpectralHaarRows(
        values=values,
        document_ids=document_ids,
        scale_ids=scale_ids,
        ordinals=ordinals,
        valid_counts=valid_counts,
        logical_row_count=torch.tensor(
            values.shape[0], dtype=torch.int64, device=values.device
        ),
        scale_document_offsets=torch.stack(tuple(row_offsets)),
        document_scale_counts=torch.tensor(
            tuple(layout.levels + 1 for layout in framing.layouts),
            dtype=torch.int64,
            device=values.device,
        ),
        coefficient_layout_geometry=geometry,
        channels=channels,
        cells_per_brick=cells_per_brick,
        scalar_order=scalar_order,
    )


__all__ = [
    "CountedSpectralHaarRows",
    "counted_scalar_metric_space",
    "spectral_morton_chunks_to_counted_haar_rows",
]
