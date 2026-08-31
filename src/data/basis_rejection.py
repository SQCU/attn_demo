"""One coefficient-row PDF and budget realization for every basis."""

from typing import NamedTuple

import torch

from .basis_geometry import basis_geometry_with_body_row_counts
from .basis_refinement_graph import (
    close_refinement_node_mask,
    induced_refinement_graph,
    minimum_refinement_coefficient_row_floor,
    refinement_log_epsilon_rate_coordinates,
    select_refinement_nodes_from_node_mask,
)
from .basis_rows import (
    CompleteTaskBasisDocuments,
    PackedBasisRateObservations,
    RealizedTaskBasisSelectionRateReceipt,
    SelectedTaskBasisDocuments,
    live_row_energy,
    BasisRefinementSelection,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)
from .product_refinement import bounded_maximum_stage
from .source_sampling import mix_uint64, unsigned_remainder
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


def coefficient_row_replay_uniforms(
    complete: PackedBasisRows,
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
    complete: PackedBasisRows,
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


def _weighted_row_proposal_keys(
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
    complete: PackedBasisRows,
    proposal_keys: torch.Tensor,
    positive_support: torch.Tensor,
) -> torch.Tensor:
    """Return each complete row's document-local weighted proposal rank."""

    row_positions = torch.arange(
        proposal_keys.shape[0],
        dtype=torch.int64,
        device=proposal_keys.device,
    )
    key_order = torch.argsort(proposal_keys, stable=True)
    keyed_rows = row_positions.index_select(0, key_order)
    document_order = torch.argsort(
        complete.document_ids.index_select(0, keyed_rows),
        stable=True,
    )
    proposal_order = keyed_rows.index_select(0, document_order)
    proposal_documents = complete.document_ids.index_select(
        0,
        proposal_order,
    )
    ordered_ranks = row_positions - complete.document_offsets.index_select(
        0,
        proposal_documents,
    )
    row_ranks = torch.empty_like(proposal_order)
    row_ranks.index_copy_(0, proposal_order, ordered_ranks)
    return torch.where(
        positive_support,
        row_ranks,
        torch.full_like(row_ranks, row_ranks.shape[0]),
    )


def _node_activation_ranks(
    graph: PackedBasisRefinementGraph,
    row_proposal_ranks: torch.Tensor,
) -> torch.Tensor:
    """Propagate each earliest descendant row proposal to its ancestors."""

    index = graph.index
    unactivated_rank = row_proposal_ranks.shape[0]
    activation_ranks = torch.full_like(
        index.node_stages,
        unactivated_rank,
    )
    activation_ranks.scatter_reduce_(
        0,
        index.coefficient_node_positions,
        row_proposal_ranks,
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


def realize_coefficient_row_pdf_budget(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    complete_coefficient_energy: torch.Tensor,
    selection: CoefficientRowPDFSelection,
    *,
    replay_uniforms: torch.Tensor,
) -> RealizedBasisRejection:
    """Realize one complete-row PDF under a per-document row budget.

    The PDF has exactly one nonnegative weight per complete coefficient row.
    Each document is normalized and sampled independently by a replayable
    weighted-without-replacement exponential race. Node activation ranks are
    the earliest proposals among all coefficient rows in their descendant
    subtrees, so every node and all rows it owns are charged exactly once at
    first activation. The first activation group that would exceed the scalar
    row budget terminates the accepted proposal prefix; this is not a knapsack
    fill. Roots and the ancestor closure of source-mandatory nodes are the
    unavoidable floor, including when that floor already exceeds the budget.
    Final rows and rejection intervals are gathered by the shared causal graph
    reduction, not by proposal order.
    """

    index = intrinsic_graph.index
    normalized_pdf = _document_normalized_row_pdf(
        complete,
        selection.complete_coefficient_pdf,
    )
    proposal_keys = _weighted_row_proposal_keys(
        normalized_pdf,
        replay_uniforms,
    )
    row_proposal_ranks = _document_weighted_row_ranks(
        complete,
        proposal_keys,
        normalized_pdf > 0,
    )
    node_activation_ranks = _node_activation_ranks(
        intrinsic_graph,
        row_proposal_ranks,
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

    row_count = complete.values.shape[0]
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
    cumulative_with_origin = torch.cat(
        (cumulative_costs.new_zeros(1), cumulative_costs)
    )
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
        <= effective_row_ceilings.index_select(0, complete.document_ids)
    )
    accepted_prefix_lengths = torch.bincount(
        complete.document_ids[accepted_rank_slots],
        minlength=document_count,
    )
    retained_nodes = minimum_retained_nodes | (
        node_activation_ranks
        < accepted_prefix_lengths.index_select(0, node_documents)
    )

    return realize_basis_selection(
        complete,
        intrinsic_graph,
        complete_coefficient_energy,
        select_refinement_nodes_from_node_mask(
            intrinsic_graph,
            retained_nodes,
        ),
    )


def _realize_uniform_coefficient_row_budget(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    complete_coefficient_energy: torch.Tensor,
    coefficient_row_budget: torch.Tensor,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> RealizedBasisRejection:
    """Realize the immediate uniform-PDF baseline through the sole selector."""

    return realize_coefficient_row_pdf_budget(
        complete,
        intrinsic_graph,
        complete_coefficient_energy,
        CoefficientRowPDFSelection(
            coefficient_row_budget=coefficient_row_budget,
            complete_coefficient_pdf=torch.ones(
                complete.values.shape[0],
                dtype=torch.float32,
                device=complete.values.device,
            ),
        ),
        replay_uniforms=coefficient_row_replay_uniforms(
            complete,
            source_identities,
            replay_seed,
        ),
    )


def realize_uniform_task_basis_documents(
    complete: CompleteTaskBasisDocuments,
    coefficient_row_budgets: torch.Tensor,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> tuple[
    SelectedTaskBasisDocuments,
    RealizedTaskBasisSelectionRateReceipt,
]:
    """Realize the one shared selected-document and rate-receipt products."""

    realized = _realize_uniform_coefficient_row_budget(
        complete.rows,
        complete.intrinsic_graph,
        complete.coefficient_energy,
        coefficient_row_budgets,
        source_identities,
        replay_seed=replay_seed,
    )
    rate = refinement_log_epsilon_rate_coordinates(
        complete.intrinsic_graph,
        coefficient_row_budgets,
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
            coefficient_row_budgets=coefficient_row_budgets,
            achieved_conditioning_rows=realized.document_row_counts,
            mandatory_row_floor=minimum_refinement_coefficient_row_floor(
                complete.intrinsic_graph
            ),
            rate_observations=PackedBasisRateObservations(
                observed=rate.observed,
                sampled_log_epsilon=rate.sampled_log_epsilon,
            ),
            achieved_intrinsic_rows=rate.achieved_coefficient_rows,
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
    documents = complete.document_ids.index_select(0, coefficient_positions)
    document_count = complete.document_offsets.shape[0] - 1
    document_counts = torch.bincount(documents, minlength=document_count)
    nodes = graph.index.coefficient_node_positions
    rows = PackedBasisRows(
        values=complete.values.index_select(0, coefficient_positions),
        addresses=complete.addresses.index_select(0, coefficient_positions),
        root_span_positions=graph.index.node_root_span_positions.index_select(
            0,
            nodes,
        ),
        refinement_stages=graph.index.node_stages.index_select(0, nodes),
        refinement_node_positions=nodes,
        complete_row_positions=complete.complete_row_positions.index_select(
            0,
            coefficient_positions,
        ),
        valid_counts=complete.valid_counts.index_select(
            0,
            coefficient_positions,
        ),
        document_ids=documents,
        document_offsets=torch.cat(
            (document_counts.new_zeros(1), document_counts.cumsum(0))
        ),
    )
    retained_energy = complete_coefficient_energy.new_zeros(document_count)
    retained_energy.index_add_(
        0,
        documents,
        live_row_energy(rows.values, rows.valid_counts),
    )
    return RealizedBasisRejection(
        rows=rows,
        graph=graph,
        retained_coefficient_energy=retained_energy,
        document_row_counts=document_counts,
    )


__all__ = [
    "CoefficientRowPDFSelection",
    "RealizedBasisRejection",
    "coefficient_row_replay_uniforms",
    "document_coefficient_row_budgets",
    "realize_coefficient_row_pdf_budget",
    "realize_uniform_task_basis_documents",
]
