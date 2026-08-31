"""Exact spatial Haar rows lowered through the shared declared-document path."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .header import (
    CompleteTaskBasisDocuments,
    ExplicitCoefficientDocuments,
    PackedCausalRootSpans,
    PackedGeometryPayloadRows,
    PackedSubbands,
    complete_task_basis_documents,
    document_coefficient_row_l2_rms,
    dyadic_product_schedule,
    exclusive_prefix_offsets,
    lower_declared_documents,
    plane_morton_order,
    refinement_schedule_event_rows,
    stacked_axis_records,
)
from .coefficients import CoefficientBatch, unpack_subbands
from .haar_coefficient_types import HaarTaskBasisSourceEvidence
from .haar_source_form import HAAR_SYNTHESIS_LEVEL_COUNT_RECORD
from .task_basis_types import AnalyzedTaskBasisSource


# CONSOLIDATION (2026-08-28): root ordering comes from the one header-owned
# declared-schedule order; the deleted fixed-2-D morton module is not a
# permissible source of orderings.


HAAR_SUPPORT_AXIS_COUNT = 2
HAAR_TEMPORAL_AXIS_COUNT = 0


class _HaarDocumentReduction(NamedTuple):
    """One complete source document before shared causal serialization."""

    values: torch.Tensor
    addresses: torch.Tensor
    refinement_coordinates: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    root_span_count: int
    axis_rows: torch.Tensor
    event_rows: torch.Tensor
    stage_count: int
    support_rms: torch.Tensor


def _document_reduction(
    approximation: torch.Tensor,
    details: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
    detail_shapes: tuple[tuple[int, int], ...],
    source_shape: tuple[int, int],
    support_rms_law: str,
) -> _HaarDocumentReduction:
    channels = approximation.shape[1]
    root_height, root_width = (
        (source_shape[0] + (1 << len(details)) - 1) >> len(details),
        (source_shape[1] + (1 << len(details)) - 1) >> len(details),
    )
    root_count = root_height * root_width
    root_order, root_inverse = plane_morton_order(
        root_height,
        root_width,
        approximation.device,
    )
    root_rows = torch.div(root_order, root_width, rounding_mode="floor")
    root_columns = torch.remainder(root_order, root_width)
    root_positions = torch.arange(
        root_count,
        dtype=torch.int64,
        device=root_order.device,
    )
    values = [
        approximation.index_select(0, root_order)
    ]
    addresses = [
        torch.stack(
            (
                torch.zeros_like(root_order),
                root_rows,
                root_columns,
                torch.zeros_like(root_order),
            ),
            dim=1,
        )
    ]
    coefficient_root_spans = [root_positions]
    refinement_coordinates = [root_positions.new_zeros((root_count, 2))]
    refinement_stages = [torch.zeros_like(root_positions)]

    for stage, (detail, detail_shape) in enumerate(zip(details, detail_shapes)):
        height, width = detail_shape
        rows, columns = torch.meshgrid(
            torch.arange(height, dtype=torch.int64, device=approximation.device),
            torch.arange(width, dtype=torch.int64, device=approximation.device),
            indexing="ij",
        )
        flat_rows = rows.reshape(-1)
        flat_columns = columns.reshape(-1)
        root_row = torch.bitwise_right_shift(flat_rows, stage)
        root_column = torch.bitwise_right_shift(flat_columns, stage)
        root_plane = root_row * root_width + root_column
        root_rank = root_inverse.index_select(0, root_plane)
        local_mask = (1 << stage) - 1
        local_coordinates = torch.stack(
            (
                torch.bitwise_and(flat_rows, local_mask),
                torch.bitwise_and(flat_columns, local_mask),
            ),
            dim=1,
        )
        for orientation, tensor in enumerate(detail, 1):
            point_count = flat_rows.shape[0]
            values.append(tensor)
            addresses.append(
                torch.stack(
                    (
                        torch.full_like(flat_rows, stage + 1),
                        flat_rows,
                        flat_columns,
                        torch.full_like(flat_rows, orientation),
                    ),
                    dim=1,
                )
            )
            coefficient_root_spans.append(
                root_count + root_rank * 3 + orientation - 1
            )
            refinement_coordinates.append(local_coordinates)
            refinement_stages.append(torch.full_like(flat_rows, stage))

    match details:
        case ():
            detail_root_count = 0
            refinement_extent = 1
            stage_count = 0
        case details:
            detail_root_count = root_count * 3
            stage_count = len(details) - 1
            refinement_extent = 1 << stage_count
    root_span_count = root_count + detail_root_count
    packed_values = torch.cat(values)
    packed_addresses = torch.cat(addresses)
    packed_roots = torch.cat(coefficient_root_spans)
    packed_stages = torch.cat(refinement_stages)
    match support_rms_law:
        case "document_coefficient_row_l2_rms_v1":
            support_rms = document_coefficient_row_l2_rms(
                packed_values.to(torch.float32).square().sum(1),
                torch.zeros(
                    packed_values.shape[0],
                    dtype=torch.int64,
                    device=packed_values.device,
                ),
                1,
                torch.tensor(
                    (packed_values.shape[0],),
                    device=packed_values.device,
                ),
            )[0]
        case unsupported:
            raise TypeError(
                f"unsupported Haar support RMS law {unsupported!r}"
            )
    axis_ordinals = root_positions.new_tensor((0, 1))
    axis_extents = root_positions.new_tensor(
        source_shape
    )
    return _HaarDocumentReduction(
        values=packed_values,
        addresses=packed_addresses,
        refinement_coordinates=torch.cat(refinement_coordinates),
        root_span_positions=packed_roots,
        refinement_stages=packed_stages,
        root_span_count=root_span_count,
        axis_rows=stacked_axis_records(
            (
                axis_ordinals,
                axis_extents,
                torch.full_like(axis_ordinals, refinement_extent),
                torch.zeros_like(axis_ordinals),
                torch.ones_like(axis_ordinals),
                torch.ones_like(axis_ordinals),
                torch.ones_like(axis_ordinals),
                torch.zeros_like(axis_ordinals),
                torch.full_like(axis_ordinals, stage_count),
            )
        ),
        event_rows=refinement_schedule_event_rows(
            dyadic_product_schedule(
                root_positions.new_tensor(
                    (refinement_extent, refinement_extent)
                ),
                temporal_axis_count=HAAR_TEMPORAL_AXIS_COUNT,
            )
        ),
        stage_count=stage_count,
        support_rms=support_rms,
    )


def _packed_subbands_document_reduction(
    bands: PackedSubbands,
    support_rms_law: str,
) -> _HaarDocumentReduction:
    """Lower one already analyzed procedural document without archive packing."""

    return _document_reduction(
        bands.approx.values,
        tuple(
            tuple(plane.values for plane in detail)
            for detail in bands.details
        ),
        tuple(detail[0].shapes[0] for detail in bands.details),
        bands.shapes[0],
        support_rms_law,
    )


def _archive_document_reduction(
    coefficients: CoefficientBatch,
    document: int,
    support_rms_law: str,
) -> _HaarDocumentReduction:
    """Decode one true packed-brick archive before the shared Haar reduction."""

    source = coefficients.document(document)
    bands = unpack_subbands(source.bricks, source.layout)
    channels = source.layout.channels
    return _document_reduction(
        bands.approx.movedim(-3, -1).reshape(-1, channels),
        tuple(
            tuple(
                tensor.movedim(-3, -1).reshape(-1, channels)
                for tensor in detail
            )
            for detail in bands.details
        ),
        tuple(detail[0].shape[-2:] for detail in bands.details),
        bands.shape,
        support_rms_law,
    )


def _pad_scalar_lanes(values: torch.Tensor, capacity: int) -> torch.Tensor:
    return torch.cat(
        (
            values,
            values.new_zeros(values.shape[0], capacity - values.shape[1]),
        ),
        dim=1,
    )


def _haar_document_reductions_relation(
    documents: tuple[_HaarDocumentReduction, ...],
    sample_ids: Sequence[int] | torch.Tensor,
    source_shapes: tuple[tuple[int, int], ...],
    channel_counts: torch.Tensor,
    level_counts: torch.Tensor,
    *,
    descriptor_width: int,
) -> AnalyzedTaskBasisSource:
    """Publish ``R=2,T=0`` Haar rows through the common source lowerer."""

    document_count = len(documents)
    device = documents[0].values.device
    document_counts = torch.tensor(
        tuple(document.values.shape[0] for document in documents),
        dtype=torch.int64,
        device=device,
    )
    root_counts = torch.tensor(
        tuple(document.root_span_count for document in documents),
        dtype=torch.int64,
        device=device,
    )
    root_offsets = exclusive_prefix_offsets(root_counts)
    root_document_ids = torch.repeat_interleave(
        torch.arange(document_count, device=device),
        root_counts,
    )
    root_span_positions = torch.cat(
        tuple(
            document.root_span_positions + root_offsets[position]
            for position, document in enumerate(documents)
        )
    )
    support_rms = torch.stack(
        tuple(document.support_rms for document in documents)
    )
    channel_capacity = int(channel_counts.max())
    support_rms_log2_q16 = torch.round(
        torch.log2(support_rms) * (1 << 16)
    ).to(torch.int64)
    explicit = ExplicitCoefficientDocuments(
        values=torch.cat(
            tuple(
                _pad_scalar_lanes(document.values, channel_capacity)
                for document in documents
            )
        ),
        addresses=torch.cat(tuple(document.addresses for document in documents)),
        refinement_coordinate_values=torch.cat(
            tuple(document.refinement_coordinates.reshape(-1) for document in documents)
        ),
        refinement_coordinate_offsets=torch.arange(
            0,
            int(document_counts.sum()) * HAAR_SUPPORT_AXIS_COUNT + 1,
            HAAR_SUPPORT_AXIS_COUNT,
            dtype=torch.int64,
            device=device,
        ),
        root_span_positions=root_span_positions,
        refinement_stages=torch.cat(
            tuple(document.refinement_stages for document in documents)
        ),
        document_offsets=exclusive_prefix_offsets(document_counts),
        runtime_scalar_counts=channel_counts,
        address_column_counts=torch.full_like(document_counts, 4),
        support_rms_log2_q16=support_rms_log2_q16,
    )
    prepared = lower_declared_documents(
        explicit,
        PackedCausalRootSpans(
            temporal_precedence_key_values=root_offsets.new_empty(0),
            temporal_precedence_key_offsets=root_offsets.new_zeros(
                int(root_offsets[-1]) + 1
            ),
            source_root_ordinals=torch.cat(
                tuple(
                    torch.arange(
                        document.root_span_count,
                        dtype=torch.int64,
                        device=device,
                    )
                    for document in documents
                )
            ),
            document_ids=root_document_ids,
            document_offsets=root_offsets,
        ),
        torch.full_like(document_counts, HAAR_TEMPORAL_AXIS_COUNT),
        PackedGeometryPayloadRows(
            values=torch.cat(tuple(document.axis_rows for document in documents)),
            document_offsets=torch.arange(
                0,
                document_count * HAAR_SUPPORT_AXIS_COUNT + 1,
                HAAR_SUPPORT_AXIS_COUNT,
                dtype=torch.int64,
                device=device,
            ),
        ),
        torch.tensor(
            tuple(document.stage_count for document in documents),
            dtype=torch.int64,
            device=device,
        ),
        PackedGeometryPayloadRows(
            values=torch.cat(tuple(document.event_rows for document in documents)),
            document_offsets=exclusive_prefix_offsets(
                torch.tensor(
                    tuple(document.event_rows.shape[0] for document in documents),
                    dtype=torch.int64,
                    device=device,
                )
            ),
        ),
        PackedGeometryPayloadRows(
            values=torch.stack(
                (
                    torch.full_like(
                        level_counts,
                        HAAR_SYNTHESIS_LEVEL_COUNT_RECORD,
                    ),
                    level_counts,
                ),
                dim=1,
            ),
            document_offsets=torch.arange(
                document_count + 1,
                dtype=torch.int64,
                device=device,
            ),
        ),
        descriptor_width=descriptor_width,
    )
    return AnalyzedTaskBasisSource(
        complete=complete_task_basis_documents(
            prepared,
            support_rms,
            address_column_counts=explicit.address_column_counts,
            serialized_coefficient_mandatory=(
                prepared.rows.refinement_stages.eq(0)
            ),
        ),
        source_reference=HaarTaskBasisSourceEvidence(
            sample_ids=torch.as_tensor(
                sample_ids,
                dtype=torch.int64,
                device=device,
            ),
            heights=torch.tensor(
                tuple(shape[0] for shape in source_shapes),
                dtype=torch.int64,
                device=device,
            ),
            widths=torch.tensor(
                tuple(shape[1] for shape in source_shapes),
                dtype=torch.int64,
                device=device,
            ),
            channel_counts=channel_counts,
            levels=level_counts,
        ),
    )


def coefficient_batch_haar_relation(
    coefficients: CoefficientBatch,
    sample_ids: Sequence[int] | torch.Tensor,
    *,
    descriptor_width: int,
    support_rms_law: str,
) -> AnalyzedTaskBasisSource:
    """Decode true archive storage and enter the shared Haar relation."""

    return _haar_document_reductions_relation(
        tuple(
            _archive_document_reduction(coefficients, document, support_rms_law)
            for document in range(coefficients.document_count)
        ),
        sample_ids,
        tuple((layout.height, layout.width) for layout in coefficients.layouts),
        torch.tensor(
            tuple(layout.channels for layout in coefficients.layouts),
            dtype=torch.int64,
            device=coefficients.bricks.device,
        ),
        torch.tensor(
            tuple(layout.levels for layout in coefficients.layouts),
            dtype=torch.int64,
            device=coefficients.bricks.device,
        ),
        descriptor_width=descriptor_width,
    )


def packed_subbands_haar_relation(
    documents: tuple[PackedSubbands, ...],
    sample_ids: Sequence[int] | torch.Tensor,
    *,
    descriptor_width: int,
    support_rms_law: str,
) -> AnalyzedTaskBasisSource:
    """Enter shared lowering directly from procedural Haar analysis."""

    device = documents[0].approx.values.device
    return _haar_document_reductions_relation(
        tuple(
            _packed_subbands_document_reduction(document, support_rms_law)
            for document in documents
        ),
        sample_ids,
        tuple(document.shapes[0] for document in documents),
        torch.tensor(
            tuple(document.approx.values.shape[1] for document in documents),
            dtype=torch.int64,
            device=device,
        ),
        torch.tensor(
            tuple(document.levels for document in documents),
            dtype=torch.int64,
            device=device,
        ),
        descriptor_width=descriptor_width,
    )


__all__ = ["coefficient_batch_haar_relation", "packed_subbands_haar_relation"]
