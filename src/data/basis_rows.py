"""Literal compact coefficient rows shared by every selected task basis."""

from __future__ import annotations

from typing import NamedTuple

import torch

from typing import TYPE_CHECKING

from .product_refinement import concatenate_offsets, ProductRefinementIndex
from .source_sampling import exclusive_prefix_offsets

match TYPE_CHECKING:
    case True:
        # Annotation-only edge (postponed annotations): the runtime import
        # direction is preconditioning -> online -> basis_rows, so this
        # type reference must not create the reverse runtime edge.
        from .coefficient_population_preconditioning import (
            PackedCoefficientPopulationSigma,
        )
    case False:
        pass


COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID = 0
REFINED_BASIS_ROW_PROJECTION_FAMILY_ID = 1


class PackedBasisRowLayout(NamedTuple):
    """Value-free row identity and explicit model-boundary graph projection.

    ``document_maximum_refinement_stages`` is the maximum stage with a present
    coefficient row in each complete document. It remains complete-domain
    metadata when the aligned row fields are selected or sliced.
    """

    addresses: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    refinement_node_positions: torch.Tensor
    complete_row_positions: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    document_maximum_refinement_stages: torch.Tensor


class TaskBasisLayoutSelection(NamedTuple):
    """Selected rows and their immutable complete-source storage route."""

    rows: PackedBasisRowLayout
    complete_row_storage_positions: torch.Tensor


def _right_zero_extend(
    values: torch.Tensor,
    column_count: int,
) -> torch.Tensor:
    extended = values.new_zeros(values.shape[0], column_count)
    extended[:, : values.shape[1]] = values
    return extended


def pack_basis_row_layouts(
    layouts: tuple[PackedBasisRowLayout, ...],
    root_bases: tuple[int, ...],
    node_bases: tuple[int, ...],
    document_bases: tuple[int, ...],
) -> PackedBasisRowLayout:
    """Pack and rebase the one value-free coefficient-row relation."""

    address_width = max(layout.addresses.shape[1] for layout in layouts)
    return layouts[0]._replace(
        addresses=torch.cat(
            tuple(
                _right_zero_extend(layout.addresses, address_width)
                for layout in layouts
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
        refinement_node_positions=torch.cat(
            tuple(
                layout.refinement_node_positions + node_base
                for layout, node_base in zip(
                    layouts,
                    node_bases,
                    strict=True,
                )
            )
        ),
        complete_row_positions=torch.cat(
            tuple(layout.complete_row_positions for layout in layouts)
        ),
        valid_counts=torch.cat(
            tuple(layout.valid_counts for layout in layouts)
        ),
        document_ids=torch.cat(
            tuple(
                layout.document_ids + document_base
                for layout, document_base in zip(
                    layouts,
                    document_bases,
                    strict=True,
                )
            )
        ),
        document_offsets=concatenate_offsets(
            tuple(layout.document_offsets for layout in layouts)
        ),
        document_maximum_refinement_stages=torch.cat(
            tuple(
                layout.document_maximum_refinement_stages
                for layout in layouts
            )
        ),
    )


class PackedBasisRows(NamedTuple):
    """One ragged coefficient value relation at the neural model boundary.

    ``values`` stores only the source coefficient's scalar coordinates.
    ``valid_counts`` names the meaningful prefix when documents have different
    channel counts.  Zero-extension to model rank belongs exclusively to the
    shared coefficient embedding; it is not source storage, a learned type,
    channel table, orientation pack, or task axis.  Addresses remain explicit
    and are never inferred by the model from values or width.
    ``complete_row_positions`` retains each selected row's ordinal in its
    source-authored complete relation. It is alignment storage, not a token,
    task address, refinement coordinate, or neural input.
    """

    values: torch.Tensor
    layout: PackedBasisRowLayout


def coefficient_row_document_scalar_counts(
    valid_counts: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    """Sum explicit coefficient scalar cardinality by document ownership."""

    return torch.zeros(
        document_count,
        dtype=torch.int64,
        device=valid_counts.device,
    ).index_add(
        0,
        document_ids,
        valid_counts.to(torch.int64),
    )


def basis_row_layout_document_runtime_scalar_counts(
    layout: PackedBasisRowLayout,
) -> torch.Tensor:
    """Recover each document's coefficient width from its canonical rows.

    ``valid_counts`` is the row-aligned expansion of the document's declared
    runtime codomain width. Reducing that relation by document recovers the
    semantic width without consulting source kinds or the physical high-water
    value-storage width.
    """

    document_count = layout.document_offsets.shape[0] - 1
    return torch.zeros(
        document_count,
        dtype=torch.int64,
        device=layout.valid_counts.device,
    ).scatter_reduce(
        0,
        layout.document_ids,
        layout.valid_counts.to(torch.int64),
        reduce="amax",
        include_self=True,
    )


def select_basis_row_layout_positions(
    layout: PackedBasisRowLayout,
    row_positions: torch.Tensor,
) -> PackedBasisRowLayout:
    """Select aligned row identity columns and restore ragged owner offsets."""

    document_ids = layout.document_ids.index_select(0, row_positions)
    document_count = layout.document_offsets.shape[0] - 1
    document_counts = torch.bincount(
        document_ids,
        minlength=document_count,
    )
    return layout._replace(
        addresses=layout.addresses.index_select(0, row_positions),
        root_span_positions=layout.root_span_positions.index_select(
            0,
            row_positions,
        ),
        refinement_stages=layout.refinement_stages.index_select(
            0,
            row_positions,
        ),
        refinement_node_positions=layout.refinement_node_positions.index_select(
            0,
            row_positions,
        ),
        complete_row_positions=layout.complete_row_positions.index_select(
            0,
            row_positions,
        ),
        valid_counts=layout.valid_counts.index_select(0, row_positions),
        document_ids=document_ids,
        document_offsets=exclusive_prefix_offsets(document_counts),
        document_maximum_refinement_stages=(
            layout.document_maximum_refinement_stages
        ),
    )


def slice_basis_layout_selection_document_span(
    selection: TaskBasisLayoutSelection,
    document_interval: tuple[int, int],
    row_interval: tuple[int, int],
) -> TaskBasisLayoutSelection:
    """Slice one contiguous document-owned row span without rebuilding it.

    Selected rows retain their group-local document identities.  The full
    offsets relation is clipped to the requested row span so it continues to
    partition those identities without a row scan or a second ownership
    reduction.  Complete-row storage positions remain the source-owned route
    aligned with the sliced rows.
    """

    document_begin, document_limit = document_interval
    row_begin, row_limit = row_interval
    rows = selection.rows
    document_count = rows.document_offsets.shape[0] - 1
    row_fields = {
        field: getattr(rows, field)[row_begin:row_limit]
        for field in rows._fields
        if field not in (
            "document_offsets",
            "document_maximum_refinement_stages",
        )
    }
    return selection._replace(
        rows=rows._replace(
            **row_fields,
            document_offsets=torch.cat((
                rows.document_offsets.new_zeros((document_begin,)),
                (
                    rows.document_offsets[document_begin:document_limit + 1]
                    - row_begin
                ),
                rows.document_offsets.new_full(
                    (document_count - document_limit,),
                    row_limit - row_begin,
                ),
            )),
        ),
        complete_row_storage_positions=(
            selection.complete_row_storage_positions[row_begin:row_limit]
        ),
    )


def live_scalar_mask(
    values: torch.Tensor,
    live_scalar_counts: torch.Tensor,
) -> torch.Tensor:
    """Per-row Boolean lane mask: lane < that row's live scalar count."""

    return (
        torch.arange(
            values.shape[1],
            dtype=torch.int64,
            device=values.device,
        )[None, :]
        < live_scalar_counts[:, None]
    )


def live_row_energy(
    values: torch.Tensor,
    live_scalar_counts: torch.Tensor,
) -> torch.Tensor:
    """Summed squared value mass over each row's live scalar lanes."""

    return (
        values.to(torch.float32).square()
        * live_scalar_mask(values, live_scalar_counts).to(torch.float32)
    ).sum(1)


class PackedBasisGraphField(NamedTuple):
    """One ragged field evaluated on source-authored refinement coordinates.

    ``field_node_positions`` aligns field rows with nodes in ``index``.  For
    epsilon-ZTC fields these are exactly the child nodes in the present CSR
    edge relation.  Missing logical children have no row or target.
    """

    values: torch.Tensor
    index: ProductRefinementIndex
    field_node_positions: torch.Tensor


def basis_graph_field_document_relation(
    field: PackedBasisGraphField,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive field-row document ownership from the sole root authority."""

    roots = field.index.node_root_span_positions.index_select(
        0,
        field.field_node_positions,
    )
    documents = field.index.root_spans.document_ids.index_select(0, roots)
    document_count = field.index.root_spans.document_offsets.shape[0] - 1
    counts = torch.bincount(documents, minlength=document_count)
    return documents, exclusive_prefix_offsets(counts)


class PackedBasisLayout(NamedTuple):
    """Coefficient body relation plus shared model-boundary operands.

    Coefficient coordinates and identities remain source-authored. Projection
    family is derived solely from their graph stage at the shared packet
    boundary, while population-sigma positions bind source-declared statistical
    coordinates. Metadata reconstruction may verify this relation but never
    infer, replace, or reorder it. The shared decoder unembeds into these exact
    rows. ``complete_row_positions`` is the immutable document-local source
    ordinal; ``complete_row_storage_positions`` is the distinct packed physical
    position used only for storage gathers and scatters.
    """

    rows: PackedBasisRowLayout
    complete_row_storage_positions: torch.Tensor
    projection_family_ids: torch.Tensor
    population_sigma_positions: torch.Tensor
    population_sigma: PackedCoefficientPopulationSigma


def select_basis_layout_positions(
    layout: PackedBasisLayout,
    row_positions: torch.Tensor,
) -> PackedBasisLayout:
    """Select every enriched row-layout operand through one row relation."""

    return layout._replace(
        rows=select_basis_row_layout_positions(layout.rows, row_positions),
        complete_row_storage_positions=(
            layout.complete_row_storage_positions.index_select(0, row_positions)
        ),
        projection_family_ids=layout.projection_family_ids.index_select(
            0,
            row_positions,
        ),
        population_sigma_positions=layout.population_sigma_positions.index_select(
            0,
            row_positions,
        ),
    )


def basis_rows_with_values(
    layout: PackedBasisRowLayout,
    values: torch.Tensor,
) -> PackedBasisRows:
    """Attach values directly to their value-free row layout."""

    return PackedBasisRows(values, layout)


def select_basis_layout_rows(
    complete_layout: PackedBasisLayout,
    rows: PackedBasisRows,
) -> PackedBasisLayout:
    """Select row operands through stable complete-row positions.

    Projection family and population-sigma position are explicit columns of
    the already lowered complete relation. Conditioning-row selection
    transports both with coefficient identity and reuses the compact
    population table verbatim. The packet boundary, not this selection, has
    already derived projection family from graph stage and bound population
    coordinates from the source declaration.
    """

    positions = basis_complete_row_storage_positions(
        complete_layout,
        rows.layout.document_ids,
        rows.layout.complete_row_positions,
    )
    return complete_layout._replace(
        rows=rows.layout,
        complete_row_storage_positions=positions,
        projection_family_ids=(
            complete_layout.projection_family_ids.index_select(0, positions)
        ),
        population_sigma_positions=(
            complete_layout.population_sigma_positions.index_select(
                0,
                positions,
            )
        ),
    )


class BasisCompleteRowMembershipIndex(NamedTuple):
    """Stable complete-row storage keys and their original member positions."""

    storage_positions: torch.Tensor
    member_positions: torch.Tensor


class BasisCompleteRowMembership(NamedTuple):
    """Matched request/member positions plus requests absent from the index."""

    request_positions: torch.Tensor
    member_positions: torch.Tensor
    absent_request_positions: torch.Tensor


def index_basis_complete_row_members(
    complete_row_storage_positions: torch.Tensor,
) -> BasisCompleteRowMembershipIndex:
    """Index one member relation by its stable complete-row storage identity."""

    member_positions = torch.argsort(
        complete_row_storage_positions,
        stable=True,
    )
    return BasisCompleteRowMembershipIndex(
        storage_positions=complete_row_storage_positions.index_select(
            0,
            member_positions,
        ),
        member_positions=member_positions,
    )


def basis_complete_row_membership(
    index: BasisCompleteRowMembershipIndex,
    requested_complete_row_storage_positions: torch.Tensor,
) -> BasisCompleteRowMembership:
    """Locate requested stable storage identities in one indexed row relation."""

    insertion = torch.searchsorted(
        index.storage_positions,
        requested_complete_row_storage_positions,
    )
    searchable = torch.cat(
        (
            index.storage_positions,
            index.storage_positions.new_full((1,), -1),
        )
    )
    matched = insertion.lt(index.storage_positions.shape[0]) & (
        searchable.index_select(
            0,
            insertion.clamp_max(index.storage_positions.shape[0]),
        ).eq(requested_complete_row_storage_positions)
    )
    request_positions = torch.nonzero(matched).flatten()
    return BasisCompleteRowMembership(
        request_positions=request_positions,
        member_positions=index.member_positions.index_select(
            0,
            insertion.index_select(0, request_positions),
        ),
        absent_request_positions=torch.nonzero(~matched).flatten(),
    )


class BasisCompleteRowValueOverlay(NamedTuple):
    """Requested values plus the exact request positions absent from selection."""

    values: torch.Tensor
    absent_request_positions: torch.Tensor
    absent_complete_row_storage_positions: torch.Tensor


def prepare_basis_complete_row_value_overlay(
    selected: PackedBasisRows,
    selected_layout: PackedBasisLayout,
    requested_complete_row_storage_positions: torch.Tensor,
) -> BasisCompleteRowValueOverlay:
    """Overlay selected values by packed complete-row identity in request order."""

    membership = basis_complete_row_membership(
        index_basis_complete_row_members(
            selected_layout.complete_row_storage_positions,
        ),
        requested_complete_row_storage_positions,
    )
    values = selected.values.new_zeros(
        requested_complete_row_storage_positions.shape[0],
        selected.values.shape[1],
    )
    values.index_copy_(
        0,
        membership.request_positions,
        selected.values.index_select(
            0,
            membership.member_positions,
        ),
    )
    return BasisCompleteRowValueOverlay(
        values=values,
        absent_request_positions=membership.absent_request_positions,
        absent_complete_row_storage_positions=(
            requested_complete_row_storage_positions.index_select(
                0,
                membership.absent_request_positions,
            )
        ),
    )


def materialize_basis_complete_row_value_overlay_(
    overlay: BasisCompleteRowValueOverlay,
    absent_values: torch.Tensor,
) -> torch.Tensor:
    """Fill only absent request rows and return the overlay-owned values."""

    overlay.values[
        overlay.absent_request_positions,
        : absent_values.shape[1],
    ] = absent_values
    return overlay.values


def basis_complete_row_storage_positions(
    complete_layout: PackedBasisLayout,
    document_ids: torch.Tensor,
    complete_row_positions: torch.Tensor,
) -> torch.Tensor:
    """Resolve local ordinals into the layout's distinct storage namespace."""

    layout_positions = complete_layout.rows.document_offsets.index_select(
        0,
        document_ids,
    ) + complete_row_positions
    return complete_layout.complete_row_storage_positions.index_select(
        0,
        layout_positions,
    )


def align_basis_rows(
    source: PackedBasisRows,
    source_layout: PackedBasisLayout,
    layout: PackedBasisLayout,
) -> PackedBasisRows:
    """Overlay selected rows onto recovered coordinates by stable storage key."""

    overlay = prepare_basis_complete_row_value_overlay(
        source,
        source_layout,
        layout.complete_row_storage_positions,
    )
    return basis_rows_with_values(layout.rows, overlay.values)


class BasisRefinementSelection(NamedTuple):
    """The retained refinement nodes and their coefficient rows."""

    node_positions: torch.Tensor
    coefficient_positions: torch.Tensor


class PackedBasisRefinementTopology(NamedTuple):
    """One value-free explicit prefix-closed forest over coefficient rows.

    ``index`` owns every structural relation.  In particular, coefficient rows
    align through ``index.coefficient_node_positions``; connector-only nodes
    remain possible without inventing a coefficient value for them.  A graph
    contains no scalar packed path, fixed arity, child-slot table, or successor
    bitmask.
    """

    index: ProductRefinementIndex
    node_mandatory: torch.Tensor


class PackedBasisCriticalEpsilonField(NamedTuple):
    """The value-derived critical epsilon field on one separate topology."""

    critical_log_epsilon: torch.Tensor


class PackedBasisRateObservations(NamedTuple):
    """One structural observation slot per packet document.

    ``observed`` selects the document slots containing a swept outcome. The
    aligned dense relation makes duplicate document observations
    unrepresentable and removes document-id search joins from the estimator.
    """

    observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor


__all__ = [
    "BasisCompleteRowMembership",
    "BasisCompleteRowMembershipIndex",
    "BasisCompleteRowValueOverlay",
    "COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID",
    "PackedBasisGraphField",
    "PackedBasisLayout",
    "PackedBasisRowLayout",
    "TaskBasisLayoutSelection",
    "PackedBasisCriticalEpsilonField",
    "PackedBasisRefinementTopology",
    "PackedBasisRows",
    "PackedBasisRateObservations",
    "BasisRefinementSelection",
    "REFINED_BASIS_ROW_PROJECTION_FAMILY_ID",
    "align_basis_rows",
    "live_row_energy",
    "live_scalar_mask",
    "materialize_basis_complete_row_value_overlay_",
    "basis_graph_field_document_relation",
    "basis_complete_row_membership",
    "basis_complete_row_storage_positions",
    "basis_row_layout_document_runtime_scalar_counts",
    "coefficient_row_document_scalar_counts",
    "basis_rows_with_values",
    "index_basis_complete_row_members",
    "prepare_basis_complete_row_value_overlay",
    "pack_basis_row_layouts",
    "select_basis_layout_positions",
    "select_basis_row_layout_positions",
    "slice_basis_layout_selection_document_span",
    "select_basis_layout_rows",
]
