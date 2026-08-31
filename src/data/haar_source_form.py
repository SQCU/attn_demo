"""Source-owned orthonormal Haar synthesis from explicit coefficient rows."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_rows import PackedBasisRows
from .coefficients import coefficient_band_slices
from .haar import haar_idwt2
from .sampled_fields import PackedSampledFields
from .source_sampling import exclusive_prefix_offsets


HAAR_SYNTHESIS_LEVEL_COUNT_RECORD = 7100


class HaarSynthesisGeometry(NamedTuple):
    """Decoded-header operands of the two-dimensional Haar functional."""

    heights: torch.Tensor
    widths: torch.Tensor
    levels: torch.Tensor
    channel_counts: torch.Tensor


def haar_synthesis_geometry(
    geometry: PackedIntegerDescriptorRows,
) -> HaarSynthesisGeometry | None:
    """Decode the complete Haar synthesis functional from metadata alone."""

    summaries = geometry_schema.summary_rows(geometry)
    document_count = summaries.shape[0]
    axis_records = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_AXIS_RECORD,
    )
    axis_rows = axis_records.values[
        :,
        geometry_schema.AXIS_LOCAL_ORDINAL_COLUMN:
        geometry_schema.AXIS_RECORD_USED_COLUMN_COUNT,
    ]
    axis_counts = axis_records.document_row_offsets.diff()
    axis_documents = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=axis_rows.device,
        ),
        axis_counts,
        output_size=axis_rows.shape[0],
    )
    axis_ordinals = axis_rows[:, geometry_schema.AXIS_VALUE_LOCAL_ORDINAL]
    admitted_axes = axis_ordinals.ge(0) & axis_ordinals.lt(2)
    admitted_documents = axis_documents[admitted_axes]
    admitted_ordinals = axis_ordinals[admitted_axes]
    axis_positions = admitted_documents * 2 + admitted_ordinals
    axis_extents = axis_rows.new_zeros(document_count * 2).index_add(
        0,
        axis_positions,
        axis_rows[admitted_axes, geometry_schema.AXIS_VALUE_EXTENT],
    ).view(document_count, 2)
    ordinal_counts = torch.zeros(
        document_count * 2,
        dtype=torch.int64,
        device=axis_rows.device,
    ).index_add(
        0,
        axis_positions,
        torch.ones_like(axis_positions),
    ).view(document_count, 2)
    summary_records = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_SUMMARY_RECORD,
    )
    source_records = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD,
    )
    haar_records = source_records.values[
        source_records.values[
            :, geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN
        ].eq(HAAR_SYNTHESIS_LEVEL_COUNT_RECORD)
    ]
    haar_record_documents = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=source_records.values.device,
        ),
        source_records.document_row_offsets.diff(),
        output_size=source_records.values.shape[0],
    )[
        source_records.values[
            :, geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN
        ].eq(HAAR_SYNTHESIS_LEVEL_COUNT_RECORD)
    ]
    haar_record_counts = torch.bincount(
        haar_record_documents,
        minlength=document_count,
    )
    levels = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=source_records.values.device,
    ).index_add(
        0,
        haar_record_documents,
        haar_records[
            :, geometry_schema.SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN
        ],
    )
    domain_is_well_formed = (
        axis_counts.eq(2)
        & ordinal_counts.eq(1).all(1)
        & summary_records.document_row_offsets.diff().eq(1)
        & summaries[:, geometry_schema.SUMMARY_AXIS_RECORD_COUNT_COLUMN].eq(2)
        & haar_record_counts.eq(1)
        & levels.ge(0)
    )
    match bool(domain_is_well_formed.all().to("cpu")):
        case True:
            pass
        case False:
            return None
    return HaarSynthesisGeometry(
        heights=axis_extents[:, 0],
        widths=axis_extents[:, 1],
        levels=levels,
        channel_counts=summaries[
            :, geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN
        ],
    )


def _document_mallat_plane(
    rows: PackedBasisRows,
    document: int,
    geometry: HaarSynthesisGeometry,
    channel_capacity: int,
) -> torch.Tensor:
    """Scatter one explicit row relation into its source Mallat coordinates."""

    height = int(geometry.heights[document])
    width = int(geometry.widths[document])
    level_count = int(geometry.levels[document])
    row_begin = int(rows.document_offsets[document])
    row_end = int(rows.document_offsets[document + 1])
    addresses = rows.addresses[row_begin:row_end]
    values = rows.values[row_begin:row_end, :channel_capacity].to(torch.float32)
    slices = coefficient_band_slices(height, width, level_count)
    plane = values.new_zeros(height * width, channel_capacity)

    for basis_round in range(level_count + 1):
        match basis_round:
            case 0:
                orientations = (0,)
            case _:
                orientations = (1, 2, 3)
        for orientation in orientations:
            match basis_round:
                case 0:
                    band = slices["approx"]
                case _:
                    band = slices[
                        (
                            ("lh", "hl", "hh")[orientation - 1],
                            basis_round - 1,
                        )
                    ]
            active = addresses[:, 0].eq(basis_round) & addresses[:, 3].eq(
                orientation
            )
            positions = torch.nonzero(active).flatten()
            coordinates = addresses.index_select(0, positions)
            destinations = (
                (coordinates[:, 1] + band[0].start) * width
                + coordinates[:, 2]
                + band[1].start
            )
            plane.index_copy_(
                0,
                destinations,
                values.index_select(0, positions),
            )
    return plane.view(height, width, channel_capacity).permute(2, 0, 1)


def _inverse_orthonormal_haar(
    mallat_plane: torch.Tensor,
    *,
    levels: int,
) -> torch.Tensor:
    """Apply the existing source analysis functional's exact inverse."""

    height, width = tuple(int(value) for value in mallat_plane.shape[-2:])
    slices = coefficient_band_slices(height, width, levels)
    approximation_rows, approximation_columns = slices["approx"]
    reconstruction = mallat_plane[
        ...,
        approximation_rows,
        approximation_columns,
    ]
    for level in range(levels):
        lh_rows, lh_columns = slices[("lh", level)]
        hl_rows, hl_columns = slices[("hl", level)]
        hh_rows, hh_columns = slices[("hh", level)]
        lh = mallat_plane[..., lh_rows, lh_columns]
        hl = mallat_plane[..., hl_rows, hl_columns]
        hh = mallat_plane[..., hh_rows, hh_columns]
        reconstruction = haar_idwt2(reconstruction, lh, hl, hh)
    return reconstruction


def synthesize_haar_raster_amplitudes(
    rows: PackedBasisRows,
    geometry: HaarSynthesisGeometry,
) -> PackedSampledFields:
    """Synthesize every ragged document without reopening its source.

    Missing explicit rows remain zero coefficients.  The only coefficient
    address interpretation here is the one authored by the Haar source:
    ``(basis_round, row, column, orientation)`` in a Mallat plane.
    """

    channel_capacity = int(geometry.channel_counts.max())
    document_count = geometry.heights.shape[0]
    documents = []
    for document in range(document_count):
        mallat_plane = _document_mallat_plane(
            rows,
            document,
            geometry,
            channel_capacity,
        )
        raster = _inverse_orthonormal_haar(
            mallat_plane,
            levels=int(geometry.levels[document]),
        )
        documents.append(
            raster.permute(1, 2, 0).reshape(-1, channel_capacity)
        )
    sample_counts = geometry.heights * geometry.widths
    return PackedSampledFields(
        values=torch.cat(tuple(documents)),
        document_offsets=exclusive_prefix_offsets(sample_counts),
        domain_extents=torch.stack(
            (geometry.heights, geometry.widths),
            dim=1,
        ),
        runtime_scalar_counts=geometry.channel_counts,
    )


__all__ = [
    "HaarSynthesisGeometry",
    "haar_synthesis_geometry",
    "synthesize_haar_raster_amplitudes",
]
