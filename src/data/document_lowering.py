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

All documents are canonicalized in one document-primary complete-address
relation. One packed occupied product-refinement index is then constructed
from their explicit root-span positions, ragged refinement coordinates, and
literal schedules. That index establishes the sole causal serialization of
coefficient rows and global graph-node positions.
"""

from __future__ import annotations

from typing import NamedTuple, TypeVar

import torch

from .source_sampling import exclusive_prefix_offsets, packed_owner_ids
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_refinement_graph import (
    critical_epsilon_field,
    refinement_log_epsilon_rate_coordinates,
    refinement_topology,
)
from .basis_rows import (
    PackedBasisRateObservations,
    PackedBasisRowLayout,
    PackedBasisCriticalEpsilonField,
    PackedBasisRefinementTopology,
    PackedBasisRows,
    basis_rows_with_values,
    pack_basis_row_layouts,
)
from .product_refinement import (
    PackedCausalRootSpans,
    PackedProductRefinementSchedules,
    ProductRefinementIndex,
    concatenate_offsets,
    leading_bases,
    pack_product_refinement_indices,
    construct_product_refinement_index,
    lexicographic_relation_order,
    select_ragged_rows,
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
    return relations[0]._replace(
        values=values,
        document_offsets=document_offsets,
    )


def pack_geometry_payload_rows(
    relations: tuple[PackedGeometryPayloadRows, ...],
) -> PackedGeometryPayloadRows:
    """Append independent ragged document relations in caller order."""

    width = max(relation.values.shape[1] for relation in relations)
    values = []
    for relation in relations:
        extended = relation.values.new_zeros(relation.values.shape[0], width)
        extended[:, : relation.values.shape[1]] = relation.values
        values.append(extended)
    return relations[0]._replace(
        values=torch.cat(tuple(values)),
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


class TaskBasisGeometryLayout(NamedTuple):
    """Source-declared operands needed to materialize metadata-img geometry."""

    temporal_axis_counts: torch.Tensor
    axis_geometry: PackedGeometryPayloadRows
    refinement_stage_counts: torch.Tensor
    refinement_schedule: PackedGeometryPayloadRows
    source_geometry: PackedGeometryPayloadRows
    descriptor_width: int


class PreparedSourceDocumentLayout(NamedTuple):
    """Serialized value-free rows and both directions of their row swizzle."""

    rows: PackedBasisRowLayout
    geometry: TaskBasisGeometryLayout
    refinement_index: ProductRefinementIndex
    serialized_input_row_positions: torch.Tensor
    input_serialized_row_positions: torch.Tensor
    address_column_counts: torch.Tensor
    runtime_scalar_counts: torch.Tensor


class CompleteTaskBasisDocumentLayout(NamedTuple):
    """Value-free complete-document relation used by selection and packets."""

    prepared: PreparedSourceDocumentLayout
    topology: PackedBasisRefinementTopology


class TaskBasisDocumentLayoutTemplateKey(NamedTuple):
    """Source-neutral identity of a value-free one-document declaration."""

    geometry: tuple[int, ...]
    refinement: tuple[int, ...]
    boundary: tuple[int, ...]
    device: torch.device


_TaskBasisDocumentLayoutTemplate = TypeVar(
    "_TaskBasisDocumentLayoutTemplate",
    bound=tuple,
)


class TaskBasisDocumentLayoutTemplateCache:
    """Run-owned immutable layouts indexed only by declared structure.

    Source identities and coefficient values never enter either the key or the
    retained template. Reusing a template therefore cannot change document
    sampling or couple batch composition to shape.
    """

    def __init__(self, maximum_template_count: int) -> None:
        if maximum_template_count <= 0:
            raise ValueError("layout template capacity must be positive")
        self._maximum_template_count = maximum_template_count
        self._layouts: dict[TaskBasisDocumentLayoutTemplateKey, tuple] = {}

    def find(
        self,
        key: TaskBasisDocumentLayoutTemplateKey,
        expected_type: type[_TaskBasisDocumentLayoutTemplate],
    ) -> _TaskBasisDocumentLayoutTemplate | None:
        match self._layouts.pop(key, None):
            case None:
                return None
            case layout if isinstance(layout, expected_type):
                self._layouts[key] = layout
                return layout
            case unsupported:
                self._layouts[key] = unsupported
                raise TypeError(
                    "layout template key names a different immutable product: "
                    f"{unsupported!r}"
                )

    def retain(
        self,
        key: TaskBasisDocumentLayoutTemplateKey,
        layout: _TaskBasisDocumentLayoutTemplate,
    ) -> _TaskBasisDocumentLayoutTemplate:
        self._layouts.pop(key, None)
        while len(self._layouts) >= self._maximum_template_count:
            oldest = next(iter(self._layouts))
            del self._layouts[oldest]
        self._layouts[key] = layout
        return layout


def pack_complete_task_basis_document_layouts(
    layouts: tuple[CompleteTaskBasisDocumentLayout, ...],
) -> CompleteTaskBasisDocumentLayout:
    """Pack immutable value-free templates in the caller's document order."""

    match layouts:
        case (layout,):
            return layout
        case (_first, *_rest):
            pass
        case ():
            raise ValueError("at least one complete document layout is required")

    prepared_layouts = tuple(layout.prepared for layout in layouts)
    indices = tuple(prepared.refinement_index for prepared in prepared_layouts)
    root_bases = leading_bases(
        tuple(index.root_spans.source_root_ordinals.shape[0] for index in indices)
    )
    node_bases = leading_bases(
        tuple(index.node_stages.shape[0] for index in indices)
    )
    document_bases = leading_bases(
        tuple(
            prepared.rows.document_offsets.shape[0] - 1
            for prepared in prepared_layouts
        )
    )
    coefficient_sizes = tuple(
        prepared.rows.addresses.shape[0] for prepared in prepared_layouts
    )
    coefficient_bases = leading_bases(coefficient_sizes)
    packed_index = pack_product_refinement_indices(
        indices,
        original_node_namespace_sizes=tuple(
            index.original_node_positions.shape[0] for index in indices
        ),
        original_coefficient_namespace_sizes=coefficient_sizes,
    )
    first = prepared_layouts[0]
    prepared = first._replace(
        rows=pack_basis_row_layouts(
            tuple(layout.rows for layout in prepared_layouts),
            root_bases,
            node_bases,
            document_bases,
        ),
        geometry=first.geometry._replace(
            temporal_axis_counts=torch.cat(
                tuple(
                    layout.geometry.temporal_axis_counts
                    for layout in prepared_layouts
                )
            ),
            axis_geometry=pack_geometry_payload_rows(
                tuple(layout.geometry.axis_geometry for layout in prepared_layouts)
            ),
            refinement_stage_counts=torch.cat(
                tuple(
                    layout.geometry.refinement_stage_counts
                    for layout in prepared_layouts
                )
            ),
            refinement_schedule=pack_geometry_payload_rows(
                tuple(
                    layout.geometry.refinement_schedule
                    for layout in prepared_layouts
                )
            ),
            source_geometry=pack_geometry_payload_rows(
                tuple(
                    layout.geometry.source_geometry
                    for layout in prepared_layouts
                )
            ),
        ),
        refinement_index=packed_index,
        serialized_input_row_positions=torch.cat(
            tuple(
                layout.serialized_input_row_positions + coefficient_base
                for layout, coefficient_base in zip(
                    prepared_layouts,
                    coefficient_bases,
                    strict=True,
                )
            )
        ),
        input_serialized_row_positions=torch.cat(
            tuple(
                layout.input_serialized_row_positions + coefficient_base
                for layout, coefficient_base in zip(
                    prepared_layouts,
                    coefficient_bases,
                    strict=True,
                )
            )
        ),
        address_column_counts=torch.cat(
            tuple(layout.address_column_counts for layout in prepared_layouts)
        ),
        runtime_scalar_counts=torch.cat(
            tuple(layout.runtime_scalar_counts for layout in prepared_layouts)
        ),
    )
    return CompleteTaskBasisDocumentLayout(
        prepared=prepared,
        topology=layouts[0].topology._replace(
            index=packed_index,
            node_mandatory=torch.cat(
                tuple(layout.topology.node_mandatory for layout in layouts)
            ),
        ),
    )


class CompleteTaskBasisCoefficientStatistics(NamedTuple):
    """The compact document reductions retained after intrinsic lowering."""

    support_rms: torch.Tensor
    document_energy: torch.Tensor


class CoefficientSupport(NamedTuple):
    """Document support statistics and their packed geometry records."""

    statistics: CompleteTaskBasisCoefficientStatistics
    geometry: PackedIntegerDescriptorRows


class CompleteTaskBasisDocuments(NamedTuple):
    """Compact complete-target authority without coefficient value storage."""

    statistics: CompleteTaskBasisCoefficientStatistics
    layout: CompleteTaskBasisDocumentLayout
    geometry: PackedIntegerDescriptorRows
    intrinsic_critical_epsilon: PackedBasisCriticalEpsilonField


class SelectedTaskBasisDocumentLayout(NamedTuple):
    """Value-free result of the sole PDF-and-budget selection reduction."""

    complete_row_storage_positions: torch.Tensor
    rows: PackedBasisRowLayout
    realized_topology: PackedBasisRefinementTopology


class SelectedTaskBasisDocuments(NamedTuple):
    """One realized conditioning relation without copied complete authority."""

    rows: PackedBasisRows
    geometry: PackedIntegerDescriptorRows
    realized_topology: PackedBasisRefinementTopology


def materialize_selected_task_basis_documents(
    complete: CompleteTaskBasisDocuments,
    selected: SelectedTaskBasisDocumentLayout,
    selected_values: torch.Tensor,
    coefficient_row_budgets: torch.Tensor,
) -> tuple[
    SelectedTaskBasisDocuments,
    PackedBasisRateObservations,
]:
    """Attach selected values and the encoder's intrinsic-rate observation."""

    rows = basis_rows_with_values(selected.rows, selected_values)
    selected_geometry = geometry_schema.basis_geometry_with_body_row_counts(
        complete.geometry,
        selected.rows.document_offsets.diff(),
    )
    target = SelectedTaskBasisDocuments(
        rows,
        selected_geometry,
        selected.realized_topology,
    )
    rate = refinement_log_epsilon_rate_coordinates(
        complete.layout.topology,
        complete.intrinsic_critical_epsilon,
        coefficient_row_budgets,
    )
    rate_observations = PackedBasisRateObservations(
        rate.observed,
        rate.sampled_log_epsilon,
    )
    return target, rate_observations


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


def coefficient_support(
    rows: PackedBasisRowLayout,
    topology: PackedBasisRefinementTopology,
    geometry: TaskBasisGeometryLayout,
    runtime_scalar_counts: torch.Tensor,
    address_column_counts: torch.Tensor,
    row_energy: torch.Tensor,
) -> CoefficientSupport:
    """Reduce row energy and bind its one source-neutral geometry image."""

    coefficient_counts = rows.document_offsets.diff()
    document_energy = row_energy.new_zeros(
        rows.document_offsets.shape[0] - 1
    ).index_add(0, rows.document_ids, row_energy)
    support_rms = (
        document_energy
        / coefficient_counts.to(row_energy.dtype).clamp_min(1.0)
    ).sqrt().clamp_min(torch.finfo(row_energy.dtype).tiny)
    root_counts = topology.index.root_spans.document_offsets.diff()
    summary = torch.stack(
        (
            coefficient_counts,
            coefficient_counts,
            runtime_scalar_counts,
            root_counts,
            support_rms_log2_q16(support_rms),
            torch.zeros_like(coefficient_counts),
            torch.zeros_like(coefficient_counts),
        ),
        dim=1,
    )
    return CoefficientSupport(
        statistics=CompleteTaskBasisCoefficientStatistics(
            support_rms=support_rms,
            document_energy=document_energy,
        ),
        geometry=geometry_schema.pack_basis_geometry(
            summary,
            address_column_counts,
            geometry.temporal_axis_counts,
            geometry.refinement_stage_counts,
            geometry.axis_geometry.values,
            geometry.axis_geometry.document_offsets,
            geometry.refinement_schedule.values,
            geometry.refinement_schedule.document_offsets,
            geometry.source_geometry.values,
            geometry.source_geometry.document_offsets,
            descriptor_width=geometry.descriptor_width,
        ),
    )


def pack_support_geometry(
    supports: tuple[CoefficientSupport, ...],
) -> PackedIntegerDescriptorRows:
    """Append independently declared geometry images in document order."""

    match supports:
        case (support,):
            return support.geometry
        case (first, *_):
            return PackedIntegerDescriptorRows(
                values=torch.cat(tuple(item.geometry.values for item in supports)),
                document_row_offsets=concatenate_offsets(tuple(
                    item.geometry.document_row_offsets for item in supports
                )),
            )
        case ():
            raise ValueError("at least one coefficient support is required")


def complete_task_basis_documents_from_row_energy(
    layout: CompleteTaskBasisDocumentLayout,
    row_energy: torch.Tensor,
) -> CompleteTaskBasisDocuments:
    """Consume complete row energy into intrinsic and document reductions.

    The row-aligned O(N) operand is deliberately absent from the returned
    product. Callers create it only while folding bounded complete-value
    covers and release it after this lowering.
    """

    prepared_layout = layout.prepared
    topology = layout.topology
    rows = prepared_layout.rows
    support = coefficient_support(
        rows,
        topology,
        prepared_layout.geometry,
        prepared_layout.runtime_scalar_counts,
        prepared_layout.address_column_counts,
        row_energy,
    )
    support_rms = support.statistics.support_rms
    serialized_log_epsilon = torch.log(
        (
            row_energy.sqrt()
            / support_rms.index_select(0, rows.document_ids)
        ).clamp_min(torch.finfo(row_energy.dtype).tiny)
    )
    source_positions = topology.index.coefficient_row_positions
    return CompleteTaskBasisDocuments(
        statistics=support.statistics,
        layout=layout,
        geometry=support.geometry,
        intrinsic_critical_epsilon=critical_epsilon_field(
            topology,
            source_order_values(
                serialized_log_epsilon,
                source_positions,
            ),
        ),
    )




def _packed_declared_schedules(
    event_rows: PackedGeometryPayloadRows,
) -> tuple[torch.Tensor, PackedProductRefinementSchedules]:
    """Canonicalize every document's literal event relation in one order."""

    events = event_rows.values.to(torch.int64)
    event_documents = packed_owner_ids(event_rows.document_offsets)
    event_order = lexicographic_relation_order(
        torch.cat(
            (
                event_documents[:, None],
                events[:, :2],
            ),
            dim=1,
        )
    )
    canonical_events = events.index_select(0, event_order)
    return (
        canonical_events,
        PackedProductRefinementSchedules(
            event_stages=canonical_events[
                :, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_STAGE
            ],
            event_axis_ids=canonical_events[
                :, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_AXIS_ORDINAL
            ],
            event_axis_digit_ordinals=canonical_events[
                :,
                geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_AXIS_DIGIT_ORDINAL,
            ],
            event_radices=canonical_events[
                :, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_RADIX
            ],
            document_event_offsets=event_rows.document_offsets.to(
                dtype=torch.int64,
                device=events.device,
            ),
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
    addresses remain unchanged. One packed product-refinement construction
    produces the only serialized row order without splitting documents into
    local graph namespaces and repacking them afterward.
    """

    document_count = coefficients.document_offsets.shape[0] - 1
    temporal_counts = geometry.temporal_axis_counts.to(
        dtype=torch.int64,
        device=coefficients.addresses.device,
    )
    declared_stage_counts = geometry.refinement_stage_counts.to(
        dtype=torch.int64,
        device=coefficients.addresses.device,
    )
    coefficient_documents = packed_owner_ids(coefficients.document_offsets)
    address_order = lexicographic_relation_order(coefficients.addresses)
    canonical_input_positions = address_order.index_select(
        0,
        torch.argsort(
            coefficient_documents.index_select(0, address_order),
            stable=True,
        ),
    )
    canonical_addresses = coefficients.addresses.index_select(
        0,
        canonical_input_positions,
    )
    (
        canonical_refinement_coordinate_values,
        canonical_refinement_coordinate_offsets,
    ) = select_ragged_rows(
        coefficients.refinement_coordinate_values,
        coefficients.refinement_coordinate_offsets,
        canonical_input_positions,
    )
    canonical_events, packed_schedules = _packed_declared_schedules(
        geometry.refinement_schedule
    )
    packed_index = construct_product_refinement_index(
        coefficients.root_span_positions.index_select(
            0,
            canonical_input_positions,
        ),
        root_spans,
        canonical_refinement_coordinate_values,
        canonical_refinement_coordinate_offsets,
        coefficients.refinement_stages.index_select(
            0,
            canonical_input_positions,
        ),
        packed_schedules,
        geometry.axis_geometry.document_offsets.diff(),
        declared_stage_counts,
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
    serialized_stages = packed_index.node_stages.index_select(
        0,
        serialized_nodes,
    )
    document_maximum_refinement_stages = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=serialized_stages.device,
    ).scatter_reduce(
        0,
        serialized_documents,
        serialized_stages,
        reduce="amax",
        include_self=True,
    )
    rows = PackedBasisRowLayout(
        addresses=canonical_addresses.index_select(0, serialized_positions),
        root_span_positions=serialized_roots,
        refinement_stages=serialized_stages,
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
        document_maximum_refinement_stages=(
            document_maximum_refinement_stages
        ),
    )
    serialized_input_row_positions = canonical_input_positions.index_select(
        0,
        serialized_positions,
    )
    input_serialized_row_positions = torch.empty_like(
        serialized_input_row_positions
    )
    input_serialized_row_positions.scatter_(
        0,
        serialized_input_row_positions,
        torch.arange(
            serialized_input_row_positions.shape[0],
            dtype=torch.int64,
            device=serialized_input_row_positions.device,
        ),
    )
    return PreparedSourceDocumentLayout(
        rows=rows,
        geometry=geometry._replace(
            temporal_axis_counts=temporal_counts,
            axis_geometry=geometry.axis_geometry._replace(
                values=geometry.axis_geometry.values.to(torch.int64),
            ),
            refinement_stage_counts=declared_stage_counts,
            refinement_schedule=geometry.refinement_schedule._replace(
                values=canonical_events,
            ),
        ),
        refinement_index=packed_index,
        serialized_input_row_positions=serialized_input_row_positions,
        input_serialized_row_positions=input_serialized_row_positions,
        address_column_counts=coefficients.address_column_counts,
        runtime_scalar_counts=coefficients.runtime_scalar_counts,
    )


__all__ = [
    "CoefficientSupport",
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
    "TaskBasisDocumentLayoutTemplateCache",
    "TaskBasisDocumentLayoutTemplateKey",
    "complete_task_basis_document_layout",
    "complete_task_basis_documents_from_row_energy",
    "coefficient_support",
    "concatenate_geometry_payload_rows",
    "empty_geometry_payload_rows",
    "lower_declared_document_layout",
    "materialize_selected_task_basis_documents",
    "pack_complete_task_basis_document_layouts",
    "pack_geometry_payload_rows",
    "pack_support_geometry",
    "support_rms_log2_q16",
]
