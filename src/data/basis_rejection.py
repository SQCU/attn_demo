"""One coefficient-row PDF and budget realization for every basis."""

from typing import NamedTuple

import torch

from .basis_geometry import basis_geometry_with_body_row_counts
from .basis_refinement_graph import (
    PackedRefinementLogEpsilonRateCoordinates,
    close_refinement_node_mask,
    induced_refinement_graph,
    minimum_refinement_coefficient_row_floor,
    refinement_log_epsilon_rate_coordinates,
    select_refinement_nodes_from_node_mask,
)
from .basis_rows import (
    CompleteTaskBasisDocuments,
    PackedBasisGraphField,
    PackedBasisRateObservations,
    RealizedTaskBasisSelectionRateReceipt,
    SelectedTaskBasisDocuments,
    live_row_energy,
    BasisRefinementSelection,
    PackedBasisRefinementGraph,
    PackedBasisRowLayout,
    PackedBasisRows,
    select_basis_row_layout_positions,
)
from .product_refinement import bounded_maximum_stage
from .source_sampling import (
    exclusive_prefix_offsets,
    mix_uint64,
    packed_owner_ids,
    packed_owner_local_positions,
    unsigned_remainder,
)
from .task_basis_types import UniformIntegerCoefficientRowBudgetDistribution


class RealizedBasisRejection(NamedTuple):
    rows: PackedBasisRows
    graph: PackedBasisRefinementGraph
    retained_coefficient_energy: torch.Tensor
    document_row_counts: torch.Tensor


class CoefficientRowPDFSelection(NamedTuple):
    """One scalar budget per document and one weight per complete row."""

    coefficient_row_budget: torch.Tensor
    complete_coefficient_pdf: torch.Tensor


class PackedDocumentLogEpsilonProbabilityMeasure(NamedTuple):
    """One ragged probability measure over log-epsilon for each document.

    ``document_offsets`` partitions the aligned ``log_epsilon`` and
    ``probability_mass`` rows.  Each document's masses are the pushforward of
    its configured coefficient-row budget distribution through the shared
    intrinsic rate-coordinate law.  This measure produces a PDF; it is not a
    third operand of ``CoefficientRowPDFSelection``.
    """

    document_offsets: torch.Tensor
    log_epsilon: torch.Tensor
    probability_mass: torch.Tensor


def coefficient_row_replay_uniforms(
    complete: PackedBasisRowLayout,
    source_identities: torch.Tensor,
    replay_seed: int,
) -> torch.Tensor:
    """Lower stable document and row identities to row-aligned U(0, 1].

    The replay seed is execution state, not a coordinate of
    ``CoefficientRowPDFSelection``. Source identities are document-aligned;
    complete-row positions remain the source-authored document-local ordinal.
    """

    identities = source_identities.to(
        dtype=torch.int64,
        device=complete.document_ids.device,
    ).index_select(0, complete.document_ids)
    seed = torch.tensor(
        replay_seed,
        dtype=torch.int64,
        device=identities.device,
    )
    mixed = mix_uint64(
        mix_uint64(
            mix_uint64(identities) ^ complete.complete_row_positions
        )
        ^ seed
    )
    mantissa_bits = 53
    mantissa = torch.bitwise_and(
        mixed,
        mixed.new_tensor((1 << mantissa_bits) - 1),
    )
    return (mantissa.to(torch.float64) + 1.0) * (2.0 ** -mantissa_bits)


def document_coefficient_row_budgets(
    source_identities: torch.Tensor,
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
    *,
    replay_seed: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Realize one configured scalar budget for each document identity.

    The returned int64 vector is the packed form of the policy's scalar budget;
    the replay seed remains operational draw state rather than a policy field.
    A literal integer is the point-mass distribution used by existing runs.
    """

    identities = torch.as_tensor(
        source_identities,
        dtype=torch.int64,
        device=device,
    )
    match configured_budget:
        case int() as budget:
            return torch.full_like(identities, budget)
        case UniformIntegerCoefficientRowBudgetDistribution(
            minimum=minimum,
            maximum=maximum,
        ):
            cardinality = maximum - minimum + 1
            mixed = mix_uint64(
                mix_uint64(identities)
                ^ identities.new_tensor(replay_seed)
                ^ identities.new_tensor(0x425544474554)
            )
            return minimum + unsigned_remainder(
                mixed,
                torch.full_like(identities, cardinality),
            )


def _document_normalized_row_pdf(
    complete: PackedBasisRowLayout,
    complete_coefficient_pdf: torch.Tensor,
) -> torch.Tensor:
    """Normalize complete-row weights within each independent document."""

    row_weights = complete_coefficient_pdf.to(
        dtype=torch.float64,
        device=complete.document_ids.device,
    )
    document_count = complete.document_offsets.shape[0] - 1
    document_mass = row_weights.new_zeros(document_count)
    document_mass.index_add_(
        0,
        complete.document_ids,
        row_weights,
    )
    row_document_mass = document_mass.index_select(
        0,
        complete.document_ids,
    )
    return torch.where(
        row_document_mass > 0,
        row_weights
        / row_document_mass.clamp_min(
            torch.finfo(row_weights.dtype).tiny
        ),
        torch.zeros_like(row_weights),
    )


def _weighted_row_race_keys(
    normalized_row_pdf: torch.Tensor,
    replay_uniforms: torch.Tensor,
) -> torch.Tensor:
    """Replayable exponential-race keys for weighted sampling without replacement."""

    tiny = torch.finfo(normalized_row_pdf.dtype).tiny
    uniforms = replay_uniforms.to(
        dtype=normalized_row_pdf.dtype,
        device=normalized_row_pdf.device,
    )
    exponential = -torch.log(uniforms.clamp_min(tiny))
    return torch.where(
        normalized_row_pdf > 0,
        torch.log(exponential) - torch.log(normalized_row_pdf),
        torch.full_like(normalized_row_pdf, torch.inf),
    )


def _document_weighted_row_ranks(
    complete: PackedBasisRowLayout,
    race_keys: torch.Tensor,
    positive_support: torch.Tensor,
) -> torch.Tensor:
    """Return every complete row's document-local weighted race rank."""

    row_positions = torch.arange(
        race_keys.shape[0],
        dtype=torch.int64,
        device=race_keys.device,
    )
    key_order = torch.argsort(race_keys, stable=True)
    keyed_rows = row_positions.index_select(0, key_order)
    document_order = torch.argsort(
        complete.document_ids.index_select(0, keyed_rows),
        stable=True,
    )
    race_order = keyed_rows.index_select(0, document_order)
    race_documents = complete.document_ids.index_select(
        0,
        race_order,
    )
    ordered_ranks = row_positions - complete.document_offsets.index_select(
        0,
        race_documents,
    )
    row_ranks = torch.empty_like(race_order)
    row_ranks.index_copy_(0, race_order, ordered_ranks)
    return torch.where(
        positive_support,
        row_ranks,
        torch.full_like(row_ranks, row_ranks.shape[0]),
    )


def _node_activation_ranks(
    graph: PackedBasisRefinementGraph,
    row_race_ranks: torch.Tensor,
) -> torch.Tensor:
    """Reduce each node to its earliest descendant weighted-race rank."""

    index = graph.index
    unactivated_rank = row_race_ranks.shape[0]
    activation_ranks = torch.full_like(
        index.node_stages,
        unactivated_rank,
    )
    activation_ranks.scatter_reduce_(
        0,
        index.coefficient_node_positions,
        row_race_ranks,
        reduce="amin",
        include_self=True,
    )
    maximum_stage = bounded_maximum_stage(index.node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        stage_nodes = torch.nonzero(index.node_stages.eq(stage)).flatten()
        activation_ranks.scatter_reduce_(
            0,
            index.parent_positions.index_select(0, stage_nodes),
            activation_ranks.index_select(0, stage_nodes),
            reduce="amin",
            include_self=True,
        )
    return activation_ranks


def select_coefficient_row_pdf_budget(
    complete: PackedBasisRowLayout,
    intrinsic_graph: PackedBasisRefinementGraph,
    selection: CoefficientRowPDFSelection,
    *,
    replay_uniforms: torch.Tensor,
) -> BasisRefinementSelection:
    """Select one complete-row PDF under a per-document row budget.

    The PDF has exactly one nonnegative weight per complete coefficient row.
    Each document is normalized and sampled independently by a replayable
    weighted-without-replacement exponential race. All row keys, ranks, node
    activation ranks, and cumulative costs are tensor reductions. Each node's
    activation rank is the minimum rank among rows in its descendant subtree,
    so every node and all rows it owns are charged exactly once. The scalar row
    budget admits one ranked cut; it is not a serial draw or a knapsack fill.
    Roots and the ancestor closure of source-mandatory nodes are the unavoidable
    floor, including when that floor already exceeds the budget. Final rows and
    rejection intervals are gathered by the shared causal graph reduction.

    This operation consumes only complete row identity and topology. Coefficient
    values and energies are attached later by ``realize_basis_selection``.
    """

    index = intrinsic_graph.index
    normalized_pdf = _document_normalized_row_pdf(
        complete,
        selection.complete_coefficient_pdf,
    )
    race_keys = _weighted_row_race_keys(
        normalized_pdf,
        replay_uniforms,
    )
    row_race_ranks = _document_weighted_row_ranks(
        complete,
        race_keys,
        normalized_pdf > 0,
    )
    node_activation_ranks = _node_activation_ranks(
        intrinsic_graph,
        row_race_ranks,
    )
    minimum_retained_nodes = close_refinement_node_mask(
        intrinsic_graph,
        torch.zeros_like(intrinsic_graph.node_mandatory),
    )
    node_row_counts = index.node_coefficient_offsets.diff()
    node_documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    document_count = complete.document_offsets.shape[0] - 1
    floor_row_counts = node_row_counts.new_zeros(document_count)
    floor_row_counts.index_add_(
        0,
        node_documents[minimum_retained_nodes],
        node_row_counts[minimum_retained_nodes],
    )

    row_count = complete.document_ids.shape[0]
    activates_under_budget = (
        ~minimum_retained_nodes & (node_activation_ranks < row_count)
    )
    activation_slots = complete.document_offsets.index_select(
        0,
        node_documents[activates_under_budget],
    ) + node_activation_ranks[activates_under_budget]
    activation_row_costs = node_row_counts.new_zeros(row_count)
    activation_row_costs.index_add_(
        0,
        activation_slots,
        node_row_counts[activates_under_budget],
    )
    cumulative_costs = activation_row_costs.cumsum(0)
    cumulative_with_origin = exclusive_prefix_offsets(activation_row_costs)
    document_cost_origins = cumulative_with_origin.index_select(
        0,
        complete.document_offsets[:-1],
    )
    document_cumulative_costs = cumulative_costs - (
        document_cost_origins.index_select(0, complete.document_ids)
    )
    document_budgets = selection.coefficient_row_budget.to(
        dtype=torch.int64,
        device=floor_row_counts.device,
    )
    effective_row_ceilings = torch.maximum(
        floor_row_counts,
        document_budgets,
    )
    accepted_rank_slots = (
        document_cumulative_costs
        + floor_row_counts.index_select(0, complete.document_ids)
        <= effective_row_ceilings.index_select(
            0,
            complete.document_ids,
        )
    )
    accepted_prefix_lengths = torch.bincount(
        complete.document_ids[accepted_rank_slots],
        minlength=document_count,
    )
    retained_nodes = minimum_retained_nodes | (
        node_activation_ranks
        < accepted_prefix_lengths.index_select(0, node_documents)
    )

    return select_refinement_nodes_from_node_mask(
        intrinsic_graph,
        retained_nodes,
    )


def realize_coefficient_row_pdf_budget(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    complete_coefficient_energy: torch.Tensor,
    selection: CoefficientRowPDFSelection,
    *,
    replay_uniforms: torch.Tensor,
) -> RealizedBasisRejection:
    """Select rows from layout and attach their existing values and energy."""

    return realize_basis_selection(
        complete,
        intrinsic_graph,
        complete_coefficient_energy,
        select_coefficient_row_pdf_budget(
            complete.layout,
            intrinsic_graph,
            selection,
            replay_uniforms=replay_uniforms,
        ),
    )


def uniform_complete_coefficient_row_pdf(
    complete: PackedBasisRowLayout,
) -> torch.Tensor:
    """Return the uniform baseline weight aligned with every complete row."""
    return torch.ones(
        complete.document_ids.shape[0],
        dtype=torch.float32,
        device=complete.document_ids.device,
    )


def epsilon_ztc_complete_coefficient_row_pdf(
    complete: PackedBasisRowLayout,
    complete_edge_field: PackedBasisGraphField,
    rate_measure: PackedDocumentLogEpsilonProbabilityMeasure,
) -> torch.Tensor:
    """Integrate one complete epsilon-ZTC edge field into complete-row weights.

    ``complete_edge_field.values`` has columns ``[log_critical_epsilon,
    positive_precision]`` and one row for every child in the complete graph's
    present CSR edge relation.  For edge ``e`` owned by document ``d``, this
    reduction evaluates

    ``sum_z mass[d, z] * sigmoid(precision[e] * (critical[e] - z))``.

    The resulting conditional transition priority is scattered to the edge's
    child node and gathered through each complete coefficient row's explicit
    refinement-node position.  Every row owned by one node consequently has
    the same edge priority, while connector-only nodes allocate no row.
    Roots have zero weight because the shared selector retains them
    unconditionally.  No path product appears here: the edge field describes
    child survival conditional on its accepted-parent prefix, while
    ``realize_coefficient_row_pdf_budget`` owns the one ancestor-closure and
    exact node-cost reduction.

    Edge/atom pairing is a packed ragged Cartesian product within each
    document.  All field evaluation, integration, scatter, and gather steps
    are tensor reductions independent of source kind, support rank, arity, or
    refinement depth.
    """

    index = complete_edge_field.index
    child_nodes = complete_edge_field.field_node_positions
    edge_root_spans = index.node_root_span_positions.index_select(
        0,
        child_nodes,
    )
    edge_documents = index.root_spans.document_ids.index_select(
        0,
        edge_root_spans,
    )
    rate_document_offsets = rate_measure.document_offsets.to(
        dtype=torch.int64,
        device=child_nodes.device,
    )
    atom_counts = rate_document_offsets.diff().index_select(
        0,
        edge_documents,
    )
    edge_atom_offsets = exclusive_prefix_offsets(atom_counts)
    edge_positions = packed_owner_ids(edge_atom_offsets)
    local_atom_positions = packed_owner_local_positions(edge_atom_offsets)
    paired_documents = edge_documents.index_select(0, edge_positions)
    atom_positions = rate_document_offsets.index_select(
        0,
        paired_documents,
    ) + local_atom_positions

    field_values = complete_edge_field.values.to(torch.float64)
    paired_critical = field_values[:, 0].index_select(0, edge_positions)
    paired_precision = field_values[:, 1].index_select(0, edge_positions)
    paired_log_epsilon = rate_measure.log_epsilon.to(
        dtype=torch.float64,
        device=field_values.device,
    ).index_select(0, atom_positions)
    paired_mass = rate_measure.probability_mass.to(
        dtype=torch.float64,
        device=field_values.device,
    ).index_select(0, atom_positions)
    edge_priority = field_values.new_zeros(child_nodes.shape[0]).index_add(
        0,
        edge_positions,
        paired_mass
        * torch.sigmoid(
            paired_precision * (paired_critical - paired_log_epsilon)
        ),
    )

    node_priority = field_values.new_zeros(index.node_stages.shape[0])
    node_priority.index_copy_(0, child_nodes, edge_priority)
    node_priority = torch.where(
        index.parent_positions < 0,
        torch.zeros_like(node_priority),
        node_priority,
    )
    return node_priority.index_select(
        0,
        complete.refinement_node_positions,
    )


def realize_task_basis_documents(
    complete: CompleteTaskBasisDocuments,
    selection: CoefficientRowPDFSelection,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> tuple[
    SelectedTaskBasisDocuments,
    RealizedTaskBasisSelectionRateReceipt,
]:
    """Realize the one shared selected-document and rate-receipt products."""

    realized = realize_coefficient_row_pdf_budget(
        complete.rows,
        complete.intrinsic_graph,
        complete.coefficient_energy,
        selection,
        replay_uniforms=coefficient_row_replay_uniforms(
            complete.rows.layout,
            source_identities,
            replay_seed,
        ),
    )
    rate = refinement_log_epsilon_rate_coordinates(
        complete.intrinsic_graph,
        selection.coefficient_row_budget,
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
    return (
        SelectedTaskBasisDocuments(
            rows=realized.rows,
            complete=complete,
            geometry=basis_geometry_with_body_row_counts(
                complete.geometry,
                realized.document_row_counts,
            ),
            realized_graph=realized.graph,
            retained_coefficient_energy=realized.retained_coefficient_energy,
        ),
        RealizedTaskBasisSelectionRateReceipt(
            coefficient_row_budgets=selection.coefficient_row_budget,
            achieved_conditioning_rows=realized.document_row_counts,
            mandatory_row_floor=minimum_refinement_coefficient_row_floor(
                complete.intrinsic_graph
            ),
            rate_observations=rate_observations,
            achieved_intrinsic_rows=achieved_intrinsic_rows,
        ),
    )


def realize_basis_selection(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    complete_coefficient_energy: torch.Tensor,
    selected: BasisRefinementSelection,
) -> RealizedBasisRejection:
    """Restrict complete rows by one already-realized graph selection."""

    coefficient_positions = selected.coefficient_positions
    graph = induced_refinement_graph(intrinsic_graph, selected)
    selected_layout = select_basis_row_layout_positions(
        complete.layout,
        coefficient_positions,
    )
    documents = selected_layout.document_ids
    document_count = selected_layout.document_offsets.shape[0] - 1
    document_counts = selected_layout.document_offsets.diff()
    nodes = graph.index.coefficient_node_positions
    selected_layout = selected_layout._replace(
        root_span_positions=graph.index.node_root_span_positions.index_select(
            0,
            nodes,
        ),
        refinement_stages=graph.index.node_stages.index_select(0, nodes),
        refinement_node_positions=nodes,
    )
    rows = PackedBasisRows(
        complete.values.index_select(0, coefficient_positions),
        selected_layout,
    )
    retained_energy = complete_coefficient_energy.new_zeros(document_count)
    retained_energy.index_add_(
        0,
        documents,
        live_row_energy(rows.values, rows.layout.valid_counts),
    )
    return RealizedBasisRejection(
        rows=rows,
        graph=graph,
        retained_coefficient_energy=retained_energy,
        document_row_counts=document_counts,
    )


__all__ = [
    "CoefficientRowPDFSelection",
    "PackedDocumentLogEpsilonProbabilityMeasure",
    "RealizedBasisRejection",
    "coefficient_row_replay_uniforms",
    "document_coefficient_row_budgets",
    "epsilon_ztc_complete_coefficient_row_pdf",
    "realize_coefficient_row_pdf_budget",
    "realize_task_basis_documents",
    "select_coefficient_row_pdf_budget",
    "uniform_complete_coefficient_row_pdf",
]
