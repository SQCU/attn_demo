"""Exact Haar rows over one causal product-refinement relation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .basis_refinement_graph import refinement_graph
from .basis_rows import PackedBasisRows
from .coefficients import CoefficientBatch, unpack_subbands
from .haar_coefficient_types import HaarCoefficientRelation
from .morton import plane_order
from .product_refinement import (
    PackedCausalRootSpans,
    ProductRefinementIndex,
    construct_product_refinement_index,
    dyadic_product_schedule,
    pack_product_refinement_indices,
)
from .source_sampling import exclusive_prefix_offsets


class _HaarDocumentReduction(NamedTuple):
    """One document before document-major product-index packing."""

    values: torch.Tensor
    addresses: torch.Tensor
    mandatory: torch.Tensor
    own_log_epsilon: torch.Tensor
    index: ProductRefinementIndex
    coefficient_energy: torch.Tensor
    coefficient_rms: torch.Tensor


def _document_reduction(
    coefficients: CoefficientBatch,
    document: int,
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
    coefficient_root_span_positions = [root_positions]
    refinement_coordinates = [root_positions.new_zeros((root_count, 2))]
    refinement_stages = [torch.zeros_like(root_positions)]
    mandatory = [torch.ones_like(root_positions, dtype=torch.bool)]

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
        match stage:
            case 0:
                stage_mandatory = torch.ones_like(flat_rows, dtype=torch.bool)
            case _:
                stage_mandatory = torch.zeros_like(flat_rows, dtype=torch.bool)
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
            coefficient_root_span_positions.append(
                root_count + root_rank * 3 + orientation - 1
            )
            refinement_coordinates.append(local_coordinates)
            refinement_stages.append(torch.full_like(flat_rows, stage))
            mandatory.append(stage_mandatory)

    match bands.details:
        case ():
            detail_root_count = 0
            refinement_extent = 1
        case details:
            detail_root_count = root_count * 3
            refinement_extent = 1 << (len(details) - 1)
    root_span_count = root_count + detail_root_count
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=root_positions.new_empty(0),
        temporal_precedence_key_offsets=root_positions.new_zeros(
            root_span_count + 1
        ),
        source_root_ordinals=torch.arange(
            root_span_count,
            dtype=torch.int64,
            device=root_order.device,
        ),
        document_ids=root_positions.new_zeros(root_span_count),
        document_offsets=root_positions.new_tensor((0, root_span_count)),
    )
    packed_values = torch.cat(values)
    energy = packed_values.to(torch.float32).square().sum()
    rms = torch.sqrt(
        energy / (packed_values.shape[0] * channels)
    ).clamp_min(torch.finfo(torch.float32).tiny)
    return _HaarDocumentReduction(
        values=packed_values,
        addresses=torch.cat(addresses),
        mandatory=torch.cat(mandatory),
        own_log_epsilon=torch.log(
            (
                packed_values.to(torch.float32).square().sum(1).sqrt() / rms
            ).clamp_min(torch.finfo(torch.float32).tiny)
        ),
        index=construct_product_refinement_index(
            torch.cat(coefficient_root_span_positions),
            root_spans,
            torch.cat(refinement_coordinates),
            torch.cat(refinement_stages),
            dyadic_product_schedule(
                root_positions.new_tensor(
                    (refinement_extent, refinement_extent)
                ),
                temporal_axis_count=0,
            ),
        ),
        coefficient_energy=energy,
        coefficient_rms=rms,
    )


def coefficient_batch_haar_relation(
    coefficients: CoefficientBatch,
    sample_ids: Sequence[int] | torch.Tensor,
) -> HaarCoefficientRelation:
    """Publish explicit orientations over spatial-only Haar containment."""

    documents = tuple(
        _document_reduction(coefficients, document)
        for document in range(coefficients.document_count)
    )
    raw_values = torch.cat(tuple(document.values for document in documents))
    raw_addresses = torch.cat(
        tuple(document.addresses for document in documents)
    )
    raw_mandatory = torch.cat(
        tuple(document.mandatory for document in documents)
    )
    raw_log_epsilon = torch.cat(
        tuple(document.own_log_epsilon for document in documents)
    )
    packed_index = pack_product_refinement_indices(
        tuple(document.index for document in documents)
    )
    graph = refinement_graph(
        index=packed_index,
        coefficient_mandatory=raw_mandatory,
        coefficient_own_log_epsilon=raw_log_epsilon,
    )
    serialization = graph.index.coefficient_row_positions
    node_positions = graph.index.coefficient_node_positions
    root_span_positions = graph.index.node_root_span_positions.index_select(
        0,
        node_positions,
    )
    document_ids = graph.index.root_spans.document_ids.index_select(
        0,
        root_span_positions,
    )
    device = raw_values.device
    channel_counts = torch.tensor(
        tuple(layout.channels for layout in coefficients.layouts),
        dtype=torch.int64,
        device=device,
    )
    document_counts = torch.bincount(
        document_ids,
        minlength=coefficients.document_count,
    )
    rows = PackedBasisRows(
        values=raw_values.index_select(0, serialization),
        addresses=raw_addresses.index_select(0, serialization),
        root_span_positions=root_span_positions,
        refinement_stages=graph.index.node_stages.index_select(
            0,
            node_positions,
        ),
        refinement_node_positions=node_positions,
        valid_counts=channel_counts.index_select(0, document_ids),
        document_ids=document_ids,
        document_offsets=exclusive_prefix_offsets(document_counts),
    )
    return HaarCoefficientRelation(
        rows=rows,
        graph=graph,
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
        channel_capacity=max(layout.channels for layout in coefficients.layouts),
        levels=torch.tensor(
            tuple(layout.levels for layout in coefficients.layouts),
            dtype=torch.int64,
            device=device,
        ),
        coefficient_energy=torch.stack(
            tuple(document.coefficient_energy for document in documents)
        ),
        coefficient_rms=torch.stack(
            tuple(document.coefficient_rms for document in documents)
        ),
        sample_ids=torch.as_tensor(sample_ids, dtype=torch.int64, device=device),
    )


__all__ = ["coefficient_batch_haar_relation"]
