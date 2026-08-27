"""Exact spatial Haar rows lowered through the shared declared-document path."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch

from . import basis_geometry as geometry_schema
from .basis_refinement_graph import refinement_graph
from .basis_rows import BasisRejectionPolicy
from .chirplet_source_documents import (
    ExplicitChirpletCoefficientDocuments,
    PackedGeometryPayloadRows,
    lower_declared_chirplet_documents,
)
from .coefficients import CoefficientBatch, unpack_subbands
from .haar_coefficient_types import HaarCoefficientRelation
from .morton import plane_order
from .product_refinement import (
    PackedCausalRootSpans,
    dyadic_product_schedule,
    refinement_schedule_event_rows,
)
from .source_sampling import exclusive_prefix_offsets


HAAR_SUPPORT_AXIS_COUNT = 2
HAAR_TEMPORAL_AXIS_COUNT = 0
_HAAR_SOURCE_POLICY_RECORD = 1
_HAAR_SOURCE_ROOT_ADDRESS_RECORD = 2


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
    coefficient_energy: torch.Tensor
    coefficient_rms: torch.Tensor
    root_addresses: torch.Tensor


def _document_reduction(
    coefficients: CoefficientBatch,
    document: int,
    normalization: str,
) -> _HaarDocumentReduction:
    source = coefficients.document(document)
    bands = unpack_subbands(source.bricks, source.layout)
    approximation = bands.approx
    channels = source.layout.channels
    root_height, root_width = approximation.shape[-2:]
    root_count = root_height * root_width
    root_order, root_inverse = plane_order(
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
        approximation.movedim(-3, -1).reshape(root_count, channels).index_select(
            0,
            root_order,
        )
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

    for stage, detail in enumerate(bands.details):
        height, width = detail[0].shape[-2:]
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
            values.append(tensor.movedim(-3, -1).reshape(point_count, channels))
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

    match bands.details:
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
    energy = packed_values.to(torch.float32).square().sum()
    match normalization:
        case "coefficient_row_l2_rms_v1":
            rms = torch.sqrt(
                energy / packed_values.shape[0]
            ).clamp_min(torch.finfo(torch.float32).tiny)
        case unsupported:
            raise TypeError(
                f"unsupported Haar coefficient normalization {unsupported!r}"
            )
    stage_zero_rows = torch.nonzero(packed_stages.eq(0)).flatten()
    root_addresses = packed_addresses.new_zeros((root_span_count, 4))
    root_addresses.index_copy_(
        0,
        packed_roots.index_select(0, stage_zero_rows),
        packed_addresses.index_select(0, stage_zero_rows),
    )
    axis_ordinals = root_positions.new_tensor((0, 1))
    axis_extents = root_positions.new_tensor(
        (source.layout.height, source.layout.width)
    )
    return _HaarDocumentReduction(
        values=packed_values,
        addresses=packed_addresses,
        refinement_coordinates=torch.cat(refinement_coordinates),
        root_span_positions=packed_roots,
        refinement_stages=packed_stages,
        root_span_count=root_span_count,
        axis_rows=torch.stack(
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
            ),
            dim=1,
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
        coefficient_energy=energy,
        coefficient_rms=rms,
        root_addresses=root_addresses,
    )


def _source_order_values(
    serialized_values: torch.Tensor,
    serialized_source_positions: torch.Tensor,
) -> torch.Tensor:
    source_values = torch.empty_like(serialized_values)
    source_values.index_copy_(
        0,
        serialized_source_positions,
        serialized_values,
    )
    return source_values


def _pad_scalar_lanes(values: torch.Tensor, capacity: int) -> torch.Tensor:
    return torch.cat(
        (
            values,
            values.new_zeros(values.shape[0], capacity - values.shape[1]),
        ),
        dim=1,
    )


def coefficient_batch_haar_relation(
    coefficients: CoefficientBatch,
    sample_ids: Sequence[int] | torch.Tensor,
    *,
    descriptor_width: int,
    normalization: str,
) -> HaarCoefficientRelation:
    """Publish ``R=2,T=0`` Haar rows through the common source lowerer."""

    documents = tuple(
        _document_reduction(coefficients, document, normalization)
        for document in range(coefficients.document_count)
    )
    device = coefficients.bricks.device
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
        torch.arange(coefficients.document_count, device=device),
        root_counts,
    )
    local_root_positions = (
        torch.arange(int(root_offsets[-1]), dtype=torch.int64, device=device)
        - root_offsets.index_select(0, root_document_ids)
    )
    source_counts = root_counts + 1
    source_document_offsets = exclusive_prefix_offsets(source_counts)
    source_rows = torch.zeros(
        int(source_document_offsets[-1]),
        7,
        dtype=torch.int64,
        device=device,
    )
    source_rows[
        source_document_offsets[:-1],
        0,
    ] = _HAAR_SOURCE_POLICY_RECORD
    root_source_positions = (
        source_document_offsets.index_select(0, root_document_ids)
        + 1
        + local_root_positions
    )
    source_rows[
        root_source_positions,
        0,
    ] = _HAAR_SOURCE_ROOT_ADDRESS_RECORD
    source_rows[
        root_source_positions,
        1,
    ] = local_root_positions
    source_rows[
        root_source_positions,
        2:6,
    ] = torch.cat(tuple(document.root_addresses for document in documents))
    root_span_positions = torch.cat(
        tuple(
            document.root_span_positions + root_offsets[position]
            for position, document in enumerate(documents)
        )
    )
    channel_counts = torch.tensor(
        tuple(layout.channels for layout in coefficients.layouts),
        dtype=torch.int64,
        device=device,
    )
    coefficient_rms = torch.stack(
        tuple(document.coefficient_rms for document in documents)
    )
    channel_capacity = max(layout.channels for layout in coefficients.layouts)
    normalization_log2_q16 = torch.round(
        torch.log2(coefficient_rms) * (1 << 16)
    ).to(torch.int64)
    explicit = ExplicitChirpletCoefficientDocuments(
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
        normalization_log2_q16=normalization_log2_q16,
    )
    prepared = lower_declared_chirplet_documents(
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
                coefficients.document_count * HAAR_SUPPORT_AXIS_COUNT + 1,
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
            values=source_rows,
            document_offsets=source_document_offsets,
        ),
        descriptor_width=descriptor_width,
    )
    rows = prepared.rows
    row_energy = rows.values.to(torch.float32).square().sum(1)
    serialized_log_epsilon = torch.log(
        (
            row_energy.sqrt()
            / coefficient_rms.index_select(0, rows.document_ids)
        ).clamp_min(torch.finfo(torch.float32).tiny)
    )
    graph = refinement_graph(
        index=prepared.refinement_index,
        coefficient_mandatory=_source_order_values(
            rows.refinement_stages.eq(0),
            prepared.refinement_index.coefficient_row_positions,
        ),
        coefficient_own_log_epsilon=_source_order_values(
            serialized_log_epsilon,
            prepared.refinement_index.coefficient_row_positions,
        ),
        coefficient_child_log_priority=_source_order_values(
            serialized_log_epsilon,
            prepared.refinement_index.coefficient_row_positions,
        ),
    )
    return HaarCoefficientRelation(
        rows=rows,
        graph=graph,
        geometry=prepared.geometry,
        address_column_counts=explicit.address_column_counts,
        heights=torch.tensor(
            tuple(layout.height for layout in coefficients.layouts),
            dtype=torch.int64,
            device=device,
        ),
        widths=torch.tensor(
            tuple(layout.width for layout in coefficients.layouts),
            dtype=torch.int64,
            device=device,
        ),
        channel_counts=channel_counts,
        channel_capacity=channel_capacity,
        levels=torch.tensor(
            tuple(layout.levels for layout in coefficients.layouts),
            dtype=torch.int64,
            device=device,
        ),
        coefficient_energy=torch.stack(
            tuple(document.coefficient_energy for document in documents)
        ),
        coefficient_rms=coefficient_rms,
        sample_ids=torch.as_tensor(sample_ids, dtype=torch.int64, device=device),
    )


def haar_geometry_with_policy(geometry, policy: BasisRejectionPolicy):
    """Fill the declared Haar policy operand without rebuilding geometry."""

    values = geometry.values.clone()
    policy_rows = (
        values[:, geometry_schema.BASIS_GEOMETRY_RECORD_TAG_COLUMN].eq(
            geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD
        )
        & values[:, geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN].eq(
            _HAAR_SOURCE_POLICY_RECORD
        )
    )
    values[
        policy_rows,
        geometry_schema.SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN,
    ] = round(math.log2(policy.critical_epsilon) * (1 << 16))
    values[
        policy_rows,
        geometry_schema.SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN + 1,
    ] = round(policy.child_logit_tail_mass * (1 << 16))
    return geometry._replace(values=values)


__all__ = ["coefficient_batch_haar_relation", "haar_geometry_with_policy"]
