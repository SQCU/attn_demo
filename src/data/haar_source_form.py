"""Source-owned orthonormal Haar synthesis from explicit coefficient rows."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_rows import PackedBasisLayout
from .haar import requested_haar_raster_support
from .sampled_fields import PackedSampledFieldGeometry, PackedSampledFields
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


HAAR_SYNTHESIS_LEVEL_COUNT_RECORD = 7100


class HaarSynthesisGeometry(NamedTuple):
    """Decoded-header operands of the two-dimensional Haar functional."""

    sampled_field: PackedSampledFieldGeometry
    levels: torch.Tensor


class HaarRasterSynthesisAccumulator(NamedTuple):
    """Mergeable inverse-Haar state containing only the source-form raster.

    Decoder coefficient spans are expanded through the orthonormal basis
    directly into ``samples.values``.  No Mallat plane or reconstructed
    coefficient population is retained beside this final raster accumulator.
    ``levels`` is the one source-owned synthesis operand not represented by
    the generic sampled-field geometry.
    """

    samples: PackedSampledFields
    levels: torch.Tensor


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
    axis_documents = packed_owner_ids(axis_records.document_row_offsets)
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
    haar_record_documents = packed_owner_ids(
        source_records.document_row_offsets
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
    sample_counts = axis_extents[:, 0] * axis_extents[:, 1]
    return HaarSynthesisGeometry(
        sampled_field=PackedSampledFieldGeometry(
            document_offsets=exclusive_prefix_offsets(sample_counts),
            domain_extents=axis_extents,
            runtime_scalar_counts=summaries[
                :, geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN
            ],
        ),
        levels=levels,
    )


def allocate_haar_raster_synthesis_accumulator(
    geometry: HaarSynthesisGeometry,
) -> HaarRasterSynthesisAccumulator:
    """Allocate the one retained raster state from source geometry alone."""

    field = geometry.sampled_field
    channel_capacity = int(field.runtime_scalar_counts.max())
    return HaarRasterSynthesisAccumulator(
        samples=PackedSampledFields(
            values=torch.zeros(
                int(field.document_offsets[-1]),
                channel_capacity,
                dtype=torch.float32,
                device=field.document_offsets.device,
            ),
            geometry=field,
        ),
        levels=geometry.levels,
    )


def _accumulate_document_haar_rows_(
    accumulator: HaarRasterSynthesisAccumulator,
    document: int,
    addresses: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Add explicit rows by applying their orthonormal raster basis support."""

    field = accumulator.samples.geometry
    height, width = tuple(
        int(value) for value in field.domain_extents[document]
    )
    level_count = int(accumulator.levels[document])
    channel_count = int(field.runtime_scalar_counts[document])
    raster_begin = int(field.document_offsets[document])
    raster_values = accumulator.samples.values[
        raster_begin : int(field.document_offsets[document + 1]),
        :channel_count,
    ]
    coefficient_values = values[:, :channel_count].to(torch.float32)

    for basis_round in range(level_count + 1):
        match basis_round:
            case 0:
                orientations = (0,)
            case _:
                orientations = (1, 2, 3)
        for orientation in orientations:
            active = addresses[:, 0].eq(basis_round) & addresses[:, 3].eq(
                orientation
            )
            positions = torch.nonzero(active).flatten()
            match positions.shape[0]:
                case 0:
                    continue
                case _:
                    pass
            (
                raster_positions,
                support_row_ids,
                support_weights,
                support_offsets,
                requested_row_inverse,
            ) = requested_haar_raster_support(
                addresses.index_select(0, positions),
                raster_height=height,
                raster_width=width,
                levels=level_count,
            )
            unique_values = coefficient_values.new_zeros(
                support_offsets.shape[0] - 1,
                channel_count,
            ).index_add(
                0,
                requested_row_inverse,
                coefficient_values.index_select(0, positions),
            )
            raster_values.index_add_(
                0,
                raster_positions,
                unique_values.index_select(0, support_row_ids)
                * support_weights[:, None],
            )


def accumulate_haar_raster_synthesis_span_(
    accumulator: HaarRasterSynthesisAccumulator,
    values: torch.Tensor,
    layout: PackedBasisLayout,
) -> None:
    """Fold one source-authored coefficient layout into the raster state."""

    document_ids = layout.rows.document_ids
    addresses = layout.rows.addresses
    document_count = accumulator.samples.geometry.domain_extents.shape[0]
    for document in range(document_count):
        row_positions = torch.nonzero(document_ids.eq(document)).flatten()
        match row_positions.shape[0]:
            case 0:
                continue
            case _:
                _accumulate_document_haar_rows_(
                    accumulator,
                    document,
                    addresses.index_select(0, row_positions),
                    values.index_select(0, row_positions),
                )


def merge_haar_raster_synthesis_accumulator_(
    destination: HaarRasterSynthesisAccumulator,
    source: HaarRasterSynthesisAccumulator,
) -> None:
    """Merge disjoint span states by the linear inverse-Haar sum law."""

    destination.samples.values.add_(source.samples.values)


def finalize_haar_raster_synthesis_accumulator(
    accumulator: HaarRasterSynthesisAccumulator,
) -> PackedSampledFields:
    """Expose the already accumulated source form without another transform."""

    return accumulator.samples


__all__ = [
    "HaarRasterSynthesisAccumulator",
    "HaarSynthesisGeometry",
    "accumulate_haar_raster_synthesis_span_",
    "allocate_haar_raster_synthesis_accumulator",
    "finalize_haar_raster_synthesis_accumulator",
    "haar_synthesis_geometry",
    "merge_haar_raster_synthesis_accumulator_",
]
