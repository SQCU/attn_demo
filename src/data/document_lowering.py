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

from .source_sampling import exclusive_prefix_offsets, packed_owner_ids
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_refinement_graph import (
    PackedRefinementLogEpsilonRateCoordinates,
    critical_epsilon_field,
    minimum_refinement_coefficient_row_floor,
    refinement_log_epsilon_rate_coordinates,
    refinement_topology,
)
from .basis_rows import (
    PackedBasisRateObservations,
    PackedBasisRowLayout,
    PackedBasisCriticalEpsilonField,
    PackedBasisRefinementTopology,
    PackedBasisRows,
    RealizedTaskBasisSelectionRateReceipt,
    live_row_energy,
)
from .product_refinement import (
    PackedCausalRootSpans,
    ProductRefinementIndex,
    ProductRefinementSchedule,
    concatenate_offsets,
    construct_product_refinement_index,
    leading_bases,
    lexicographic_relation_order,
    pack_product_refinement_indices,
    source_order_values,
)


class PackedGeometryPayloadRows(NamedTuple):
    """One ragged payload relation consumed by the geometry record packer."""

    values: torch.Tensor
    document_offsets: torch.Tensor


def support_rms_log2_q16(support_rms: torch.Tensor) -> torch.Tensor:
    """Encode the shared support-RMS metadata coordinate exactly once."""

    return torch.round(torch.log2(support_rms) * (1 << 16)).to(torch.int64)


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

    relation_counts = tuple(
        relation.document_offsets.diff() for relation in relations
    )
    total_counts = torch.stack(relation_counts).sum(0)
    document_offsets = exclusive_prefix_offsets(total_counts)
    width = max(relation.values.shape[1] for relation in relations)
    values = relations[0].values.new_zeros(
        (int(document_offsets[-1]), width)
    )
    preceding = torch.zeros_like(total_counts)
    for relation, counts in zip(relations, relation_counts, strict=True):
        row_documents = packed_owner_ids(relation.document_offsets)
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


def pack_geometry_payload_row_documents(
    relations: tuple[PackedGeometryPayloadRows, ...],
) -> PackedGeometryPayloadRows:
    """Pack independent document relations without mixing their payload rows."""

    return PackedGeometryPayloadRows(
        values=torch.cat(tuple(relation.values for relation in relations)),
        document_offsets=concatenate_offsets(
            tuple(relation.document_offsets for relation in relations)
        ),
    )


class ExplicitCoefficientDocumentLayout(NamedTuple):
    """Value-free source coefficient relation before causal serialization.

    ``addresses`` are the exact task-basis coordinates used by synthesis and
    metrics. ``refinement_coordinate_values`` and row offsets form one ragged
    coordinate relation: every row in document ``d`` has exactly the literal
    ``R_d`` coordinates declared by that document's ordered axis records. They
    supply only graph coordinates. ``root_span_positions`` indexes the
    separately supplied causal-root relation, and ``refinement_stages`` names
    the represented schedule prefix. Runtime scalar counts own coefficient
    codomain width; storage capacity is not another support axis.
    """

    addresses: torch.Tensor
    refinement_coordinate_values: torch.Tensor
    refinement_coordinate_offsets: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    document_offsets: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    address_column_counts: torch.Tensor


def pack_explicit_coefficient_document_layouts(
    layouts: tuple[ExplicitCoefficientDocumentLayout, ...],
    roots: tuple[PackedCausalRootSpans, ...],
) -> tuple[ExplicitCoefficientDocumentLayout, PackedCausalRootSpans]:
    """Pack independent declared layouts and rebase their root namespaces."""

    root_bases = leading_bases(
        tuple(root.source_root_ordinals.shape[0] for root in roots)
    )
    document_bases = leading_bases(
        tuple(layout.document_offsets.shape[0] - 1 for layout in layouts)
    )
    address_width = max(layout.addresses.shape[1] for layout in layouts)
    return (
        ExplicitCoefficientDocumentLayout(
            addresses=torch.cat(
                tuple(
                    torch.nn.functional.pad(
                        layout.addresses,
                        (0, address_width - layout.addresses.shape[1]),
                    )
                    for layout in layouts
                )
            ),
            refinement_coordinate_values=torch.cat(
                tuple(
                    layout.refinement_coordinate_values for layout in layouts
                )
            ),
            refinement_coordinate_offsets=concatenate_offsets(
                tuple(
                    layout.refinement_coordinate_offsets for layout in layouts
                )
            ),
            root_span_positions=torch.cat(
                tuple(
                    layout.root_span_positions + root_base
                    for layout, root_base in zip(
                        layouts,
                        root_bases,
                        strict=True,
                    )
                )
            ),
            refinement_stages=torch.cat(
                tuple(layout.refinement_stages for layout in layouts)
            ),
            document_offsets=concatenate_offsets(
                tuple(layout.document_offsets for layout in layouts)
            ),
            runtime_scalar_counts=torch.cat(
                tuple(layout.runtime_scalar_counts for layout in layouts)
            ),
            address_column_counts=torch.cat(
                tuple(layout.address_column_counts for layout in layouts)
            ),
        ),
        PackedCausalRootSpans(
            temporal_precedence_key_values=torch.cat(
                tuple(root.temporal_precedence_key_values for root in roots)
            ),
            temporal_precedence_key_offsets=concatenate_offsets(
                tuple(
                    root.temporal_precedence_key_offsets for root in roots
                )
            ),
            source_root_ordinals=torch.cat(
                tuple(root.source_root_ordinals for root in roots)
            ),
            document_ids=torch.cat(
                tuple(
                    root.document_ids + document_base
                    for root, document_base in zip(
                        roots,
                        document_bases,
                        strict=True,
                    )
                )
            ),
            document_offsets=concatenate_offsets(
                tuple(root.document_offsets for root in roots)
            ),
        ),
    )


class TaskBasisGeometryLayout(NamedTuple):
    """Source-declared operands needed to materialize metadata-img geometry."""

    temporal_axis_counts: torch.Tensor
    axis_geometry: PackedGeometryPayloadRows
    refinement_stage_counts: torch.Tensor
    refinement_schedule: PackedGeometryPayloadRows
    source_geometry: PackedGeometryPayloadRows
    descriptor_width: int


def pack_task_basis_geometry_layouts(
    layouts: tuple[TaskBasisGeometryLayout, ...],
) -> TaskBasisGeometryLayout:
    """Pack independent source-declared geometry layout documents."""

    return TaskBasisGeometryLayout(
        temporal_axis_counts=torch.cat(
            tuple(layout.temporal_axis_counts for layout in layouts)
        ),
        axis_geometry=pack_geometry_payload_row_documents(
            tuple(layout.axis_geometry for layout in layouts)
        ),
        refinement_stage_counts=torch.cat(
            tuple(layout.refinement_stage_counts for layout in layouts)
        ),
        refinement_schedule=pack_geometry_payload_row_documents(
            tuple(layout.refinement_schedule for layout in layouts)
        ),
        source_geometry=pack_geometry_payload_row_documents(
            tuple(layout.source_geometry for layout in layouts)
        ),
        descriptor_width=layouts[0].descriptor_width,
    )


class PreparedSourceDocumentLayout(NamedTuple):
    """Serialized value-free rows and their sole input-row swizzle."""

    rows: PackedBasisRowLayout
    geometry: TaskBasisGeometryLayout
    refinement_index: ProductRefinementIndex
    serialized_input_row_positions: torch.Tensor
    address_column_counts: torch.Tensor
    runtime_scalar_counts: torch.Tensor


class CompleteTaskBasisDocumentLayout(NamedTuple):
    """Value-free complete-document relation used by selection and packets."""

    prepared: PreparedSourceDocumentLayout
    topology: PackedBasisRefinementTopology


class CompleteTaskBasisCoefficientStatistics(NamedTuple):
    """Compact value authority shared by every coefficient source.

    ``row_energy`` contains one live-lane squared L2 norm per complete row.
    ``support_rms`` contains the declared row-L2 RMS per document. Geometry
    Q16, document energy, and intrinsic critical epsilon are deterministic
    shared reductions of this product and the complete layout.
    """

    row_energy: torch.Tensor
    support_rms: torch.Tensor


def complete_task_basis_coefficient_statistics(
    row_energy: torch.Tensor,
    layout: CompleteTaskBasisDocumentLayout,
) -> CompleteTaskBasisCoefficientStatistics:
    """Reduce complete live-row energy through the one support-RMS law."""

    rows = layout.prepared.rows
    document_energy = torch.zeros(
        rows.document_offsets.shape[0] - 1,
        dtype=row_energy.dtype,
        device=row_energy.device,
    ).index_add(0, rows.document_ids, row_energy)
    return CompleteTaskBasisCoefficientStatistics(
        row_energy=row_energy,
        support_rms=(
            document_energy
            / rows.document_offsets.diff().to(row_energy.dtype).clamp_min(1.0)
        )
        .sqrt()
        .clamp_min(torch.finfo(row_energy.dtype).tiny),
    )


class CompleteTaskBasisDocuments(NamedTuple):
    """Compact complete-target authority without coefficient value storage."""

    statistics: CompleteTaskBasisCoefficientStatistics
    layout: CompleteTaskBasisDocumentLayout
    geometry: PackedIntegerDescriptorRows
    intrinsic_critical_epsilon: PackedBasisCriticalEpsilonField
    coefficient_energy: torch.Tensor


class SelectedTaskBasisDocumentLayout(NamedTuple):
    """Value-free result of the sole PDF-and-budget selection reduction."""

    complete_row_storage_positions: torch.Tensor
    rows: PackedBasisRowLayout
    realized_topology: PackedBasisRefinementTopology


class SelectedTaskBasisDocuments(NamedTuple):
    """One complete target and its realized conditioning relation."""

    rows: PackedBasisRows
    complete: CompleteTaskBasisDocuments
    geometry: PackedIntegerDescriptorRows
    realized_topology: PackedBasisRefinementTopology
    retained_coefficient_energy: torch.Tensor


def materialize_selected_task_basis_documents(
    complete: CompleteTaskBasisDocuments,
    selected: SelectedTaskBasisDocumentLayout,
    selected_values: torch.Tensor,
    coefficient_row_budgets: torch.Tensor,
) -> tuple[
    SelectedTaskBasisDocuments,
    RealizedTaskBasisSelectionRateReceipt,
]:
    """Attach post-analysis values, geometry, energy, and rate receipt once."""

    match selected:
        case SelectedTaskBasisDocumentLayout(
            complete_row_storage_positions,
            selected_rows,
            realized_topology,
        ):
            pass
    rows = PackedBasisRows(selected_values, selected_rows)
    retained_energy = complete.coefficient_energy.new_zeros(
        selected_rows.document_offsets.shape[0] - 1
    ).index_add(
        0,
        selected_rows.document_ids,
        live_row_energy(rows.values, selected_rows.valid_counts),
    )
    selected_geometry = geometry_schema.basis_geometry_with_body_row_counts(
        complete.geometry,
        selected_rows.document_offsets.diff(),
    )
    target = SelectedTaskBasisDocuments(
        rows,
        complete,
        selected_geometry,
        realized_topology,
        retained_energy,
    )
    rate = refinement_log_epsilon_rate_coordinates(
        complete.layout.topology,
        complete.intrinsic_critical_epsilon,
        coefficient_row_budgets,
    )
    match rate:
        case PackedRefinementLogEpsilonRateCoordinates(
            observed,
            sampled_log_epsilon,
            achieved_intrinsic_rows,
        ):
            rate_observations = PackedBasisRateObservations(
                observed,
                sampled_log_epsilon,
            )
    return target, RealizedTaskBasisSelectionRateReceipt(
        coefficient_row_budgets=coefficient_row_budgets,
        achieved_conditioning_rows=selected_rows.document_offsets.diff(),
        mandatory_row_floor=minimum_refinement_coefficient_row_floor(
            complete.layout.topology
        ),
        rate_observations=rate_observations,
        achieved_intrinsic_rows=achieved_intrinsic_rows,
    )


def complete_task_basis_document_layout(
    prepared: PreparedSourceDocumentLayout,
    serialized_coefficient_mandatory: torch.Tensor,
) -> CompleteTaskBasisDocumentLayout:
    """Attach mandatory structure without reading any coefficient value.

    ``serialized_coefficient_mandatory`` aligns with the prepared row layout.
    The topology owns the source-order coefficient namespace, so the mask
    crosses that one explicit swizzle before node reduction.
    """

    source_positions = prepared.refinement_index.coefficient_row_positions
    return CompleteTaskBasisDocumentLayout(
        prepared,
        refinement_topology(
            index=prepared.refinement_index,
            coefficient_mandatory=source_order_values(
                serialized_coefficient_mandatory,
                source_positions,
            ),
        ),
    )


def complete_task_basis_documents_from_statistics(
    layout: CompleteTaskBasisDocumentLayout,
    statistics: CompleteTaskBasisCoefficientStatistics,
) -> CompleteTaskBasisDocuments:
    """Build metadata and intrinsic fields from compact complete statistics."""

    match layout:
        case CompleteTaskBasisDocumentLayout(
            prepared=prepared_layout,
            topology=topology,
        ):
            pass
    rows = prepared_layout.rows
    coefficient_counts = rows.document_offsets.diff()
    document_count = rows.document_offsets.shape[0] - 1
    row_energy = statistics.row_energy
    coefficient_energy = torch.zeros(
        document_count,
        dtype=row_energy.dtype,
        device=row_energy.device,
    ).index_add(0, rows.document_ids, row_energy)
    serialized_log_epsilon = torch.log(
        (
            row_energy.sqrt()
            / statistics.support_rms.index_select(0, rows.document_ids)
        ).clamp_min(torch.finfo(row_energy.dtype).tiny)
    )
    source_positions = topology.index.coefficient_row_positions
    geometry_layout = prepared_layout.geometry
    root_counts = topology.index.root_spans.document_offsets.diff()
    summary = torch.stack(
        (
            coefficient_counts,
            coefficient_counts,
            prepared_layout.runtime_scalar_counts,
            root_counts,
            support_rms_log2_q16(statistics.support_rms),
            torch.zeros_like(coefficient_counts),
            torch.zeros_like(coefficient_counts),
        ),
        dim=1,
    )
    return CompleteTaskBasisDocuments(
        statistics=statistics,
        layout=layout,
        geometry=geometry_schema.pack_basis_geometry(
            summary,
            prepared_layout.address_column_counts,
            geometry_layout.temporal_axis_counts,
            geometry_layout.refinement_stage_counts,
            geometry_layout.axis_geometry.values,
            geometry_layout.axis_geometry.document_offsets,
            geometry_layout.refinement_schedule.values,
            geometry_layout.refinement_schedule.document_offsets,
            geometry_layout.source_geometry.values,
            geometry_layout.source_geometry.document_offsets,
            descriptor_width=geometry_layout.descriptor_width,
        ),
        intrinsic_critical_epsilon=critical_epsilon_field(
            topology,
            source_order_values(
                serialized_log_epsilon,
                source_positions,
            ),
        ),
        coefficient_energy=coefficient_energy,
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


def lower_declared_document_layout(
    coefficients: ExplicitCoefficientDocumentLayout,
    root_spans: PackedCausalRootSpans,
    geometry: TaskBasisGeometryLayout,
) -> PreparedSourceDocumentLayout:
    """Lower complete declared structure without reading coefficient values.

    The source passes every root key and each document's ``T`` literally.
    Ordered axis rows ``[0,T)`` are temporal and rows ``[T,R)`` are spatial.
    The source supplies the ordered stage/event relation literally; this shared
    lowerer never manufactures a dyadic schedule from extents. The separately
    supplied refinement-coordinate columns follow the axis order; task
    addresses remain unchanged. Packing the per-document indices produces the
    only serialized row order.
    """

    match geometry:
        case TaskBasisGeometryLayout(
            temporal_axis_counts,
            axis_geometry,
            refinement_stage_counts,
            refinement_schedule,
            _,
            _,
        ):
            pass
    document_count = coefficients.document_offsets.shape[0] - 1
    canonical_address_parts: list[torch.Tensor] = []
    canonical_input_position_parts: list[torch.Tensor] = []
    canonical_axis_parts: list[torch.Tensor] = []
    event_parts: list[torch.Tensor] = []
    indices: list[ProductRefinementIndex] = []
    temporal_counts = temporal_axis_counts.to(
        dtype=torch.int64,
        device=coefficients.addresses.device,
    )
    declared_stage_counts = refinement_stage_counts.to(
        dtype=torch.int64,
        device=coefficients.addresses.device,
    )

    for document in range(document_count):
        row_begin = int(coefficients.document_offsets[document].to("cpu"))
        row_end = int(coefficients.document_offsets[document + 1].to("cpu"))
        root_begin = int(root_spans.document_offsets[document].to("cpu"))
        axis_begin = int(
            axis_geometry.document_offsets[document].to("cpu")
        )
        axis_end = int(
            axis_geometry.document_offsets[document + 1].to("cpu")
        )
        event_begin = int(
            refinement_schedule.document_offsets[document].to("cpu")
        )
        event_end = int(
            refinement_schedule.document_offsets[document + 1].to(
                "cpu"
            )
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
        canonical_address_parts.append(canonical_addresses)
        canonical_input_position_parts.append(row_begin + canonical_order)
        canonical_axis_parts.append(local_axes)
        event_parts.append(local_events)
        indices.append(index)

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
    rows = PackedBasisRowLayout(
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
    return PreparedSourceDocumentLayout(
        rows=rows,
        geometry=geometry._replace(
            temporal_axis_counts=temporal_counts,
            axis_geometry=PackedGeometryPayloadRows(
                torch.cat(canonical_axis_parts),
                axis_geometry.document_offsets,
            ),
            refinement_stage_counts=declared_stage_counts,
            refinement_schedule=PackedGeometryPayloadRows(
                torch.cat(event_parts),
                refinement_schedule.document_offsets,
            ),
        ),
        refinement_index=packed_index,
        serialized_input_row_positions=canonical_input_positions.index_select(
            0,
            serialized_positions,
        ),
        address_column_counts=coefficients.address_column_counts,
        runtime_scalar_counts=coefficients.runtime_scalar_counts,
    )


__all__ = [
    "CompleteTaskBasisCoefficientStatistics",
    "CompleteTaskBasisDocumentLayout",
    "CompleteTaskBasisDocuments",
    "ExplicitCoefficientDocumentLayout",
    "PackedCausalRootSpans",
    "PackedGeometryPayloadRows",
    "PreparedSourceDocumentLayout",
    "SelectedTaskBasisDocumentLayout",
    "SelectedTaskBasisDocuments",
    "TaskBasisGeometryLayout",
    "complete_task_basis_document_layout",
    "complete_task_basis_coefficient_statistics",
    "complete_task_basis_documents_from_statistics",
    "concatenate_geometry_payload_rows",
    "lower_declared_document_layout",
    "materialize_selected_task_basis_documents",
    "pack_geometry_payload_row_documents",
    "pack_explicit_coefficient_document_layouts",
    "pack_task_basis_geometry_layouts",
    "support_rms_log2_q16",
]
