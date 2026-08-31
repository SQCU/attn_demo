"""Literal source lowering for declared coefficient documents.

A document is (T temporal axes, R total axes) plus declared operands; nothing
in this module selects behavior by document kind. Per-axis basis facts (a
chirp-modulated temporal axis, a wavelet atemporal axis) derive from ``T``
alone and never name a document family.

The selected source supplies its task-basis coefficient address relation, an
explicit ragged refinement-coordinate relation with ``R_d`` values per row in
document ``d``, one ragged causal-root table, ordered support-axis geometry,
and the number of leading temporal axes.
The two coordinate relations are not inferred from one another: task addresses
retain every basis coordinate used by synthesis and metrics, while refinement
coordinates name only the support product used by Morton/causal lowering. No
tensor value, rank, tag, or statistic selects those meanings.

Each document is first canonicalized by its complete address.  One occupied
product-refinement index is then constructed from its explicit root-span
positions and refinement stages.  Packing those indices establishes the sole
causal serialization of coefficient rows and global graph-node positions.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .source_sampling import exclusive_prefix_offsets
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_refinement_graph import refinement_graph
from .basis_rows import (
    CompleteTaskBasisDocuments,
    PackedBasisRows,
    live_row_energy,
)
from .product_refinement import (
    PackedCausalRootSpans,
    ProductRefinementIndex,
    ProductRefinementSchedule,
    construct_product_refinement_index,
    lexicographic_relation_order,
    pack_product_refinement_indices,
    source_order_values,
)


class PackedGeometryPayloadRows(NamedTuple):
    """One ragged payload relation consumed by the geometry record packer."""

    values: torch.Tensor
    document_offsets: torch.Tensor


def empty_geometry_payload_rows(
    document_count: int,
    device: torch.device,
) -> PackedGeometryPayloadRows:
    """Return the ordinary empty ragged product for every document."""

    return PackedGeometryPayloadRows(
        values=torch.empty((0, 1), dtype=torch.int64, device=device),
        document_offsets=torch.zeros(
            document_count + 1,
            dtype=torch.int64,
            device=device,
        ),
    )


def concatenate_geometry_payload_rows(
    relations: tuple[PackedGeometryPayloadRows, ...],
) -> PackedGeometryPayloadRows:
    """Concatenate ragged geometry relations inside every document."""

    document_count = relations[0].document_offsets.shape[0] - 1
    relation_counts = tuple(
        relation.document_offsets.diff() for relation in relations
    )
    total_counts = torch.stack(relation_counts).sum(0)
    document_offsets = torch.cat(
        (total_counts.new_zeros(1), total_counts.cumsum(0))
    )
    width = max(relation.values.shape[1] for relation in relations)
    values = relations[0].values.new_zeros(
        (int(document_offsets[-1]), width)
    )
    preceding = torch.zeros_like(total_counts)
    documents = torch.arange(
        document_count,
        dtype=torch.int64,
        device=document_offsets.device,
    )
    for relation, counts in zip(relations, relation_counts, strict=True):
        row_documents = torch.repeat_interleave(documents, counts)
        local_positions = (
            torch.arange(
                relation.values.shape[0],
                dtype=torch.int64,
                device=document_offsets.device,
            )
            - relation.document_offsets.index_select(0, row_documents)
        )
        destinations = (
            document_offsets.index_select(0, row_documents)
            + preceding.index_select(0, row_documents)
            + local_positions
        )
        values[destinations, : relation.values.shape[1]] = relation.values
        preceding = preceding + counts
    return PackedGeometryPayloadRows(values, document_offsets)


class ExplicitCoefficientDocuments(NamedTuple):
    """Complete source coefficients before causal product serialization.

    ``addresses`` are the exact task-basis coordinates used by synthesis and
    metrics. ``refinement_coordinate_values`` and row offsets form one ragged
    coordinate relation: every row in document ``d`` has exactly the literal
    ``R_d`` coordinates declared by that document's ordered axis records. They
    supply only graph coordinates. ``root_span_positions`` indexes the
    separately supplied causal-root relation, and ``refinement_stages`` names
    the represented schedule prefix. Runtime scalar counts own coefficient
    codomain width; storage capacity is not another support axis.
    ``support_rms_log2_q16`` records the complete-document epsilon/ZTC support
    statistic. It is not an encoder or decoder preconditioning operand.
    """

    values: torch.Tensor
    addresses: torch.Tensor
    refinement_coordinate_values: torch.Tensor
    refinement_coordinate_offsets: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    document_offsets: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    address_column_counts: torch.Tensor
    support_rms_log2_q16: torch.Tensor


class PreparedSourceDocuments(NamedTuple):
    """Serialized rows, geometry, graph, and the literal input-row swizzle."""

    rows: PackedBasisRows
    geometry: PackedIntegerDescriptorRows
    refinement_index: ProductRefinementIndex
    serialized_input_row_positions: torch.Tensor


def complete_task_basis_documents(
    prepared: PreparedSourceDocuments,
    support_rms: torch.Tensor,
    address_column_counts: torch.Tensor,
    serialized_coefficient_mandatory: torch.Tensor,
) -> CompleteTaskBasisDocuments:
    """Construct the shared complete relation from source-authored operands.

    ``serialized_coefficient_mandatory`` aligns with ``prepared.rows``.  The
    refinement graph owns the source-order coefficient namespace, so both the
    mandatory mask and epsilon/ZTC coordinate cross that one explicit swizzle
    before graph construction.  Support RMS and address width remain
    document-aligned operands; neither is inferred from a source kind.
    """

    rows = prepared.rows
    document_count = rows.document_offsets.shape[0] - 1
    coefficient_counts = rows.document_offsets.diff()
    row_energy = live_row_energy(rows.values, rows.valid_counts)
    coefficient_energy = torch.zeros(
        document_count,
        dtype=row_energy.dtype,
        device=row_energy.device,
    ).index_add(0, rows.document_ids, row_energy)
    serialized_log_epsilon = torch.log(
        (
            row_energy.sqrt()
            / support_rms.index_select(0, rows.document_ids)
        ).clamp_min(torch.finfo(row_energy.dtype).tiny)
    )
    source_positions = prepared.refinement_index.coefficient_row_positions
    return CompleteTaskBasisDocuments(
        rows=rows,
        geometry=prepared.geometry,
        intrinsic_graph=refinement_graph(
            index=prepared.refinement_index,
            coefficient_mandatory=source_order_values(
                serialized_coefficient_mandatory,
                source_positions,
            ),
            coefficient_own_log_epsilon=source_order_values(
                serialized_log_epsilon,
                source_positions,
            ),
        ),
        address_column_counts=address_column_counts,
        coefficient_counts=coefficient_counts,
        coefficient_energy=coefficient_energy,
        support_rms=support_rms,
    )




def _declared_schedule(
    axis_rows: torch.Tensor,
    temporal_axis_count: torch.Tensor,
    event_rows: torch.Tensor,
    refinement_stage_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, ProductRefinementSchedule]:
    """Lower one literal source schedule without inventing its stages."""

    canonical_axes = axis_rows.to(torch.int64)
    event_order = lexicographic_relation_order(event_rows[:, :2])
    canonical_events = event_rows.to(torch.int64).index_select(0, event_order)
    stage_count = int(refinement_stage_count.to("cpu"))
    event_counts = torch.bincount(
        canonical_events[:, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_STAGE],
        minlength=stage_count,
    )
    return (
        canonical_axes,
        canonical_events,
        ProductRefinementSchedule(
            axis_extents=canonical_axes[
                :, geometry_schema.AXIS_VALUE_ROOT_EXTENT
            ],
            temporal_axis_count=temporal_axis_count,
            stage_event_axis_ids=canonical_events[
                :, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_AXIS_ORDINAL
            ],
            stage_event_axis_digit_ordinals=canonical_events[
                :,
                geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_AXIS_DIGIT_ORDINAL,
            ],
            stage_event_radices=canonical_events[
                :, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_RADIX
            ],
            stage_event_offsets=exclusive_prefix_offsets(event_counts),
        ),
    )


def _document_root_spans(
    root_spans: PackedCausalRootSpans,
    document: int,
) -> PackedCausalRootSpans:
    root_begin = int(root_spans.document_offsets[document].to("cpu"))
    root_end = int(root_spans.document_offsets[document + 1].to("cpu"))
    key_begin = int(
        root_spans.temporal_precedence_key_offsets[root_begin].to("cpu")
    )
    key_end = int(
        root_spans.temporal_precedence_key_offsets[root_end].to("cpu")
    )
    root_count = root_end - root_begin
    return PackedCausalRootSpans(
        temporal_precedence_key_values=(
            root_spans.temporal_precedence_key_values[key_begin:key_end]
        ),
        temporal_precedence_key_offsets=(
            root_spans.temporal_precedence_key_offsets[
                root_begin : root_end + 1
            ]
            - key_begin
        ),
        source_root_ordinals=root_spans.source_root_ordinals[
            root_begin:root_end
        ],
        document_ids=torch.zeros(
            root_count,
            dtype=torch.int64,
            device=root_spans.document_ids.device,
        ),
        document_offsets=torch.tensor(
            (0, root_count),
            dtype=torch.int64,
            device=root_spans.document_offsets.device,
        ),
    )


def lower_declared_documents(
    coefficients: ExplicitCoefficientDocuments,
    root_spans: PackedCausalRootSpans,
    temporal_axis_counts: torch.Tensor,
    axis_geometry: PackedGeometryPayloadRows,
    refinement_stage_counts: torch.Tensor,
    refinement_schedule: PackedGeometryPayloadRows,
    source_geometry: PackedGeometryPayloadRows,
    *,
    descriptor_width: int,
) -> PreparedSourceDocuments:
    """Lower a complete standardized coefficient relation without pruning.

    The source passes every root key and each document's ``T`` literally.
    Ordered axis rows ``[0,T)`` are temporal and rows ``[T,R)`` are spatial.
    The source supplies the ordered stage/event relation literally; this shared
    lowerer never manufactures a dyadic schedule from extents. The separately
    supplied refinement-coordinate columns follow the axis order; task
    addresses remain unchanged. Packing the per-document indices produces the
    only serialized row order.
    """

    document_count = coefficients.document_offsets.shape[0] - 1
    canonical_value_parts: list[torch.Tensor] = []
    canonical_address_parts: list[torch.Tensor] = []
    canonical_input_position_parts: list[torch.Tensor] = []
    canonical_axis_parts: list[torch.Tensor] = []
    event_parts: list[torch.Tensor] = []
    indices: list[ProductRefinementIndex] = []
    temporal_counts = temporal_axis_counts.to(
        dtype=torch.int64,
        device=coefficients.values.device,
    )
    declared_stage_counts = refinement_stage_counts.to(
        dtype=torch.int64,
        device=coefficients.values.device,
    )

    for document in range(document_count):
        row_begin = int(coefficients.document_offsets[document].to("cpu"))
        row_end = int(coefficients.document_offsets[document + 1].to("cpu"))
        root_begin = int(root_spans.document_offsets[document].to("cpu"))
        axis_begin = int(axis_geometry.document_offsets[document].to("cpu"))
        axis_end = int(axis_geometry.document_offsets[document + 1].to("cpu"))
        event_begin = int(
            refinement_schedule.document_offsets[document].to("cpu")
        )
        event_end = int(
            refinement_schedule.document_offsets[document + 1].to("cpu")
        )
        local_axes, local_events, schedule = _declared_schedule(
            axis_geometry.values[axis_begin:axis_end],
            temporal_counts[document],
            refinement_schedule.values[event_begin:event_end],
            declared_stage_counts[document],
        )
        local_addresses = coefficients.addresses[row_begin:row_end]
        canonical_order = lexicographic_relation_order(local_addresses)
        canonical_addresses = local_addresses.index_select(0, canonical_order)
        coordinate_begin = int(
            coefficients.refinement_coordinate_offsets[row_begin].to("cpu")
        )
        coordinate_end = int(
            coefficients.refinement_coordinate_offsets[row_end].to("cpu")
        )
        local_refinement_coordinates = (
            coefficients.refinement_coordinate_values[
                coordinate_begin:coordinate_end
            ].view(row_end - row_begin, axis_end - axis_begin)
        )
        canonical_refinement_coordinates = (
            local_refinement_coordinates.index_select(0, canonical_order)
        )
        canonical_roots = (
            coefficients.root_span_positions[row_begin:row_end].index_select(
                0,
                canonical_order,
            )
            - root_begin
        )
        canonical_stages = coefficients.refinement_stages[
            row_begin:row_end
        ].index_select(0, canonical_order)
        index = construct_product_refinement_index(
            canonical_roots,
            _document_root_spans(root_spans, document),
            canonical_refinement_coordinates,
            canonical_stages,
            schedule,
        )
        canonical_value_parts.append(
            coefficients.values[row_begin:row_end].index_select(
                0,
                canonical_order,
            )
        )
        canonical_address_parts.append(canonical_addresses)
        canonical_input_position_parts.append(row_begin + canonical_order)
        canonical_axis_parts.append(local_axes)
        event_parts.append(local_events)
        indices.append(index)

    canonical_values = torch.cat(canonical_value_parts)
    canonical_addresses = torch.cat(canonical_address_parts)
    canonical_input_positions = torch.cat(canonical_input_position_parts)
    packed_indices = tuple(indices)
    packed_index = pack_product_refinement_indices(
        packed_indices,
        original_node_namespace_sizes=tuple(
            index.node_stages.shape[0] for index in packed_indices
        ),
        original_coefficient_namespace_sizes=tuple(
            index.coefficient_row_positions.shape[0]
            for index in packed_indices
        ),
    )
    serialized_positions = packed_index.coefficient_row_positions
    serialized_nodes = packed_index.coefficient_node_positions
    serialized_roots = packed_index.node_root_span_positions.index_select(
        0,
        serialized_nodes,
    )
    serialized_documents = packed_index.root_spans.document_ids.index_select(
        0,
        serialized_roots,
    )
    document_counts = torch.bincount(
        serialized_documents,
        minlength=document_count,
    )
    document_offsets = exclusive_prefix_offsets(document_counts)
    rows = PackedBasisRows(
        values=canonical_values.index_select(0, serialized_positions),
        addresses=canonical_addresses.index_select(0, serialized_positions),
        root_span_positions=serialized_roots,
        refinement_stages=packed_index.node_stages.index_select(
            0,
            serialized_nodes,
        ),
        refinement_node_positions=serialized_nodes,
        complete_row_positions=(
            torch.arange(
                serialized_positions.shape[0],
                dtype=torch.int64,
                device=serialized_positions.device,
            )
            - document_offsets.index_select(0, serialized_documents)
        ),
        valid_counts=coefficients.runtime_scalar_counts.index_select(
            0,
            serialized_documents,
        ),
        document_ids=serialized_documents,
        document_offsets=document_offsets,
    )

    root_counts = packed_index.root_spans.document_offsets.diff()
    summary = torch.stack(
        (
            document_counts,
            document_counts,
            coefficients.runtime_scalar_counts,
            root_counts,
            coefficients.support_rms_log2_q16,
            torch.zeros_like(document_counts),
            torch.zeros_like(document_counts),
        ),
        dim=1,
    )
    geometry = geometry_schema.pack_basis_geometry(
        summary,
        coefficients.address_column_counts,
        temporal_counts,
        declared_stage_counts,
        torch.cat(canonical_axis_parts),
        axis_geometry.document_offsets,
        torch.cat(event_parts),
        refinement_schedule.document_offsets,
        source_geometry.values,
        source_geometry.document_offsets,
        descriptor_width=descriptor_width,
    )
    return PreparedSourceDocuments(
        rows=rows,
        geometry=geometry,
        refinement_index=packed_index,
        serialized_input_row_positions=canonical_input_positions.index_select(
            0,
            serialized_positions,
        ),
    )


__all__ = [
    "complete_task_basis_documents",
    "concatenate_geometry_payload_rows",
    "ExplicitCoefficientDocuments",
    "PackedCausalRootSpans",
    "PackedGeometryPayloadRows",
    "PreparedSourceDocuments",
    "lower_declared_documents",
]
