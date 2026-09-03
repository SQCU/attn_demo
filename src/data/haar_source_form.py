"""Source-owned orthonormal Haar synthesis from explicit coefficient rows."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_rows import PackedBasisRowLayout
from .haar import (
    PackedHaarAnalysisSchedule,
    accumulate_packed_haar_coefficients_,
    packed_haar_analysis_schedule,
    synthesize_packed_haar_coefficients_,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
    packed_sampled_field_geometry,
)
from .source_sampling import packed_owner_ids


HAAR_SYNTHESIS_LEVEL_COUNT_RECORD = 7100


class HaarSynthesisGeometry(NamedTuple):
    """Decoded-header operands, including each document's Haar level count."""

    sampled_field: PackedSampledFieldGeometry
    levels: torch.Tensor


class HaarRasterSynthesisAccumulator(NamedTuple):
    """Mergeable sparse coefficient state for one packed inverse pyramid.

    Decoder spans scatter into one dense address arena without expanding any
    coefficient's raster support.  Finalization unfolds the arena once for the
    whole heterogeneous document pack.  ``schedule`` owns the source-authored
    odd-tail geometry shared with analysis.
    """

    samples: PackedSampledFields
    schedule: PackedHaarAnalysisSchedule
    coefficient_values: torch.Tensor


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
    return HaarSynthesisGeometry(
        sampled_field=packed_sampled_field_geometry(
            axis_extents,
            summaries[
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
    schedule = packed_haar_analysis_schedule(
        field.domain_extents,
        geometry.levels,
        field.document_offsets.device,
    )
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
        schedule=schedule,
        coefficient_values=torch.zeros(
            max(1, schedule.arena_value_count) * 4,
            channel_capacity,
            dtype=torch.float32,
            device=field.document_offsets.device,
        ),
    )


def accumulate_haar_raster_synthesis_span_(
    accumulator: HaarRasterSynthesisAccumulator,
    values: torch.Tensor,
    rows: PackedBasisRowLayout,
) -> None:
    """Fold one source-authored coefficient layout into the raster state."""

    accumulate_packed_haar_coefficients_(
        accumulator.samples,
        accumulator.coefficient_values,
        values,
        rows.addresses,
        rows.document_ids,
        rows.valid_counts,
        accumulator.schedule,
    )


def finalize_haar_raster_synthesis_accumulator(
    accumulator: HaarRasterSynthesisAccumulator,
) -> PackedSampledFields:
    """Unfold the accumulated sparse rows into the source-form raster."""

    synthesize_packed_haar_coefficients_(
        accumulator.samples,
        accumulator.coefficient_values,
        accumulator.schedule,
    )
    return accumulator.samples


__all__ = [
    "HAAR_SYNTHESIS_LEVEL_COUNT_RECORD",
    "HaarRasterSynthesisAccumulator",
    "HaarSynthesisGeometry",
    "accumulate_haar_raster_synthesis_span_",
    "allocate_haar_raster_synthesis_accumulator",
    "finalize_haar_raster_synthesis_accumulator",
    "haar_synthesis_geometry",
]
