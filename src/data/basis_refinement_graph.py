"""Causal epsilon-ZTC reduction over one occupied product-refinement forest.

The source supplies explicit root spans, product paths, present CSR edges, and
coefficient alignment. This module constructs one target per present edge and
realizes an ancestor-closed retained node/coefficient relation. Selection
consumes the already-analyzed complete coefficient relation; rejected rows do
not enter the selected transfer, embedding, sequence allocation, or attention
relation.

There are no modality cases, scalar path codes, fixed arities, successor
bitmasks, or independent sparsification orderings.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import (
    BasisRefinementSelection,
    PackedBasisGraphField,
    PackedBasisCriticalEpsilonField,
    PackedBasisRefinementTopology,
)
from .product_refinement import (
    bounded_maximum_stage,
    ProductRefinementIndex,
    reindex_product_refinement,
)
from .source_sampling import exclusive_prefix_offsets


class PackedRefinementLogEpsilonRateCoordinates(NamedTuple):
    """One aligned rate-observation slot per source document.

    ``observed`` selects documents with a finite coefficient-bearing
    transition. ``achieved_coefficient_rows`` records the indivisible-node
    floor-side rate represented by each selected log-epsilon coordinate.
    """

    observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor
    achieved_coefficient_rows: torch.Tensor


class _PackedRefinementLogEpsilonRateCurve(NamedTuple):
    """The exact ragged intrinsic budget-to-log-epsilon step function.

    ``document_offsets`` partitions the two level-aligned tensors.  For one
    document, ``achieved_coefficient_rows[j]`` is the inclusive first integer
    budget mapped to ``log_epsilon[j]``.  Budgets below the first achieved
    level map to the document-aligned ``upper_log_epsilon``.  Documents with
    no finite coefficient-bearing transition have ``observed == False`` and
    use zero as their inert coordinate.

    This is the one rate curve consumed both by realized sampled-budget
    coordinates and by probability-measure pushforward.  It is not a
    selection policy or another coefficient selector.
    """

    document_offsets: torch.Tensor
    log_epsilon: torch.Tensor
    achieved_coefficient_rows: torch.Tensor
    upper_log_epsilon: torch.Tensor
    observed: torch.Tensor


def critical_refinement_field(
    own_log_epsilon: torch.Tensor,
    parent_positions: torch.Tensor,
    node_stages: torch.Tensor,
) -> torch.Tensor:
    """Compute every node's maximum descendant transition coordinate."""

    critical = own_log_epsilon.clone()
    maximum_stage = bounded_maximum_stage(node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        children = torch.nonzero(node_stages.eq(stage)).flatten()
        parents = parent_positions.index_select(0, children)
        critical.scatter_reduce_(
            0,
            parents,
            critical.index_select(0, children),
            reduce="amax",
            include_self=True,
        )
    return critical


def refinement_topology(
    *,
    index: ProductRefinementIndex,
    coefficient_mandatory: torch.Tensor,
) -> PackedBasisRefinementTopology:
    """Publish one value-free ordered forest and its mandatory-node closure."""

    mandatory_values = coefficient_mandatory.index_select(
        0,
        index.coefficient_row_positions,
    )
    node_count = index.node_stages.shape[0]
    mandatory_count = torch.zeros(
        node_count,
        dtype=torch.int64,
        device=mandatory_values.device,
    ).index_add(
        0,
        index.coefficient_node_positions,
        mandatory_values.to(torch.int64),
    )
    return PackedBasisRefinementTopology(index, mandatory_count > 0)


def critical_epsilon_field(
    topology: PackedBasisRefinementTopology,
    coefficient_own_log_epsilon: torch.Tensor,
) -> PackedBasisCriticalEpsilonField:
    """Reduce coefficient support values to the critical node field."""

    index = topology.index
    epsilon_values = coefficient_own_log_epsilon.index_select(
        0,
        index.coefficient_row_positions,
    )
    node_count = index.node_stages.shape[0]
    own_log_epsilon = torch.full(
        (node_count,),
        -torch.inf,
        dtype=epsilon_values.dtype,
        device=epsilon_values.device,
    )
    own_log_epsilon.scatter_reduce_(
        0,
        index.coefficient_node_positions,
        epsilon_values,
        reduce="amax",
        include_self=True,
    )
    return PackedBasisCriticalEpsilonField(
        critical_refinement_field(
            own_log_epsilon,
            index.parent_positions,
            index.node_stages,
        )
    )


def _realize_refinement_node_mask(
    topology: PackedBasisRefinementTopology,
    retained: torch.Tensor,
) -> BasisRefinementSelection:
    """Realize one closed node mask over the present CSR frontier."""

    index = topology.index
    node_positions = torch.nonzero(retained).flatten()
    coefficient_positions = torch.nonzero(
        retained.index_select(0, index.coefficient_node_positions)
    ).flatten()
    return BasisRefinementSelection(
        node_positions=node_positions,
        coefficient_positions=coefficient_positions,
    )


def _ancestor_closed_node_mask(
    index: ProductRefinementIndex,
    retained: torch.Tensor,
) -> torch.Tensor:
    """Close one node mask through the canonical parent relation."""

    maximum_stage = bounded_maximum_stage(index.node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        selected = torch.nonzero(
            index.node_stages.eq(stage) & retained
        ).flatten()
        retained[
            index.parent_positions.index_select(0, selected)
        ] = True
    return retained


def _minimum_retained_node_mask(
    topology: PackedBasisRefinementTopology,
) -> torch.Tensor:
    """Return roots plus the ancestor closure of source-mandatory nodes."""

    index = topology.index
    retained = topology.node_mandatory.clone()
    retained[index.parent_positions < 0] = True
    return _ancestor_closed_node_mask(index, retained)


def close_refinement_node_mask(
    topology: PackedBasisRefinementTopology,
    retained_nodes: torch.Tensor,
) -> torch.Tensor:
    """Close one node mask through roots, mandatory rows, and ancestry.

    Idempotent; the complete-row PDF/budget reduction and source-declared
    coefficient-mask comparators reach realization through this one closure.
    """

    index = topology.index
    raw_retained = _minimum_retained_node_mask(topology) | retained_nodes
    return _ancestor_closed_node_mask(index, raw_retained)


def select_refinement_nodes_from_node_mask(
    topology: PackedBasisRefinementTopology,
    retained_nodes: torch.Tensor,
) -> BasisRefinementSelection:
    """Realize one node mask after the shared root/mandatory/ancestor closure."""

    return _realize_refinement_node_mask(
        topology,
        close_refinement_node_mask(topology, retained_nodes),
    )


def minimum_refinement_coefficient_row_floor(
    topology: PackedBasisRefinementTopology,
) -> torch.Tensor:
    """Count unavoidable root/mandatory coefficient rows per document."""

    index = topology.index
    retained = _minimum_retained_node_mask(topology)
    node_documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    document_count = index.root_spans.document_offsets.shape[0] - 1
    floor = index.node_coefficient_offsets.new_zeros(document_count)
    floor.index_add_(
        0,
        node_documents[retained],
        index.node_coefficient_offsets.diff()[retained],
    )
    return floor


def _refinement_log_epsilon_rate_curve(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
) -> _PackedRefinementLogEpsilonRateCurve:
    """Construct the complete intrinsic epsilon-selection rate curve.

    Roots and the ancestor closure of mandatory nodes form the unavoidable
    floor.  Every other graph node is an indivisible transition whose cost is
    its number of coefficient rows; connector-only nodes cost zero.

    Adjacent distinct finite critical values use an overflow-safe midpoint
    raised to at least the next representable value above the excluded lower
    level.  The no-discretionary-row extreme uses ``nextafter(max, +inf)``
    because epsilon selection is inclusive; the all-finite-rows extreme uses
    the minimum finite critical value itself.
    """

    index = topology.index
    minimum_retained = _minimum_retained_node_mask(topology)
    node_counts = index.node_coefficient_offsets.diff()
    node_documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    document_count = index.root_spans.document_offsets.shape[0] - 1
    floor = node_counts.new_zeros(document_count)
    floor.index_add_(
        0,
        node_documents[minimum_retained],
        node_counts[minimum_retained],
    )
    discretionary = ~minimum_retained & torch.isfinite(
        critical_epsilon.critical_log_epsilon
    )
    critical = critical_epsilon.critical_log_epsilon[discretionary]
    costs = node_counts[discretionary]
    documents = node_documents[discretionary]

    critical_order = torch.argsort(critical, descending=True, stable=True)
    critical_ordered_documents = documents.index_select(0, critical_order)
    document_order = torch.argsort(
        critical_ordered_documents,
        stable=True,
    )
    order = critical_order.index_select(0, document_order)
    ordered_critical = critical.index_select(0, order)
    ordered_costs = costs.index_select(0, order)
    ordered_documents = documents.index_select(0, order)
    ordered_positions = torch.arange(
        ordered_critical.shape[0],
        dtype=torch.int64,
        device=ordered_critical.device,
    )
    previous_positions = (ordered_positions - 1).clamp_min(0)
    level_starts = ordered_positions.eq(0) | ordered_documents.ne(
        ordered_documents.index_select(0, previous_positions)
    ) | ordered_critical.ne(
        ordered_critical.index_select(0, previous_positions)
    )
    level_ids = level_starts.to(torch.int64).cumsum(0) - 1
    level_id_positions = level_ids[level_starts]
    level_cost_storage = torch.zeros_like(ordered_costs)
    level_cost_storage.index_add_(0, level_ids, ordered_costs)
    level_costs = level_cost_storage.index_select(0, level_id_positions)
    level_critical = ordered_critical[level_starts]
    level_documents = ordered_documents[level_starts]

    level_counts = torch.bincount(
        level_documents,
        minlength=document_count,
    )
    level_offsets = exclusive_prefix_offsets(level_counts)
    cumulative_level_costs = level_costs.cumsum(0)
    cumulative_with_origin = exclusive_prefix_offsets(level_costs)
    document_cost_origins = cumulative_with_origin.index_select(
        0,
        level_offsets[:-1],
    )
    document_level_costs = cumulative_level_costs - (
        document_cost_origins.index_select(0, level_documents)
    )
    achieved_at_levels = document_level_costs + floor.index_select(
        0,
        level_documents,
    )
    level_count = level_critical.shape[0]
    safe_critical = torch.cat(
        (level_critical, level_critical.new_zeros(1))
    )
    has_levels = level_counts > 0
    first_level_positions = torch.where(
        has_levels,
        level_offsets[:-1],
        level_offsets.new_full((document_count,), level_count),
    )
    first_levels = safe_critical.index_select(0, first_level_positions)
    upper_extremes = torch.nextafter(
        first_levels,
        torch.full_like(first_levels, torch.inf),
    )

    level_positions = torch.arange(
        level_count,
        dtype=torch.int64,
        device=level_critical.device,
    )
    last_document_levels = level_positions + 1 == level_offsets.index_select(
        0,
        level_documents + 1,
    )
    next_levels = safe_critical.index_select(
        0,
        (level_positions + 1).clamp_max(level_count),
    )
    safe_midpoint = level_critical * 0.5 + next_levels * 0.5
    strict_above_next = torch.nextafter(next_levels, level_critical)
    interior_threshold = torch.minimum(
        level_critical,
        torch.maximum(safe_midpoint, strict_above_next),
    )
    threshold_after_level = torch.where(
        last_document_levels,
        level_critical,
        interior_threshold,
    )
    total_discretionary_cost = node_counts.new_zeros(document_count)
    total_discretionary_cost.index_add_(
        0,
        level_documents,
        level_costs,
    )
    observed = total_discretionary_cost > 0
    return _PackedRefinementLogEpsilonRateCurve(
        document_offsets=level_offsets,
        log_epsilon=threshold_after_level,
        achieved_coefficient_rows=achieved_at_levels,
        upper_log_epsilon=torch.where(
            observed,
            upper_extremes,
            torch.zeros_like(upper_extremes),
        ),
        observed=observed,
    )


def refinement_log_epsilon_rate_coordinates(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
    row_budgets: torch.Tensor,
) -> PackedRefinementLogEpsilonRateCoordinates:
    """Evaluate the intrinsic rate curve at one scalar budget per document.

    The selected coordinate represents the largest attainable coefficient-row
    count no greater than the sampled budget, except when the mandatory floor
    itself exceeds that budget.  This is only a same-rate coordinate.  It does
    not replace a codec donor's realized support target.
    """

    curve = _refinement_log_epsilon_rate_curve(topology, critical_epsilon)
    level_documents = torch.repeat_interleave(
        torch.arange(
            row_budgets.shape[0],
            dtype=torch.int64,
            device=row_budgets.device,
        ),
        curve.document_offsets.diff(),
    )
    feasible_levels = curve.achieved_coefficient_rows <= (
        row_budgets.index_select(0, level_documents)
    )
    feasible_level_counts = torch.bincount(
        level_documents[feasible_levels],
        minlength=row_budgets.shape[0],
    )
    level_count = curve.log_epsilon.shape[0]
    selected_level_positions = torch.where(
        feasible_level_counts > 0,
        curve.document_offsets[:-1] + feasible_level_counts - 1,
        curve.document_offsets.new_full((row_budgets.shape[0],), level_count),
    )
    safe_log_epsilon = torch.cat(
        (curve.log_epsilon, curve.log_epsilon.new_zeros(1))
    )
    safe_achieved = torch.cat(
        (
            curve.achieved_coefficient_rows,
            curve.achieved_coefficient_rows.new_zeros(1),
        )
    )
    has_feasible_level = feasible_level_counts > 0
    sampled = torch.where(
        has_feasible_level,
        safe_log_epsilon.index_select(0, selected_level_positions),
        curve.upper_log_epsilon,
    )
    floor = minimum_refinement_coefficient_row_floor(topology)
    achieved = torch.where(
        has_feasible_level,
        safe_achieved.index_select(0, selected_level_positions),
        floor,
    )
    return PackedRefinementLogEpsilonRateCoordinates(
        observed=curve.observed,
        sampled_log_epsilon=torch.where(
            curve.observed,
            sampled,
            torch.zeros_like(sampled),
        ),
        achieved_coefficient_rows=torch.where(
            curve.observed,
            achieved,
            torch.zeros_like(achieved),
        ),
    )


def induced_refinement_topology(
    topology: PackedBasisRefinementTopology,
    selection: BasisRefinementSelection,
) -> PackedBasisRefinementTopology:
    """Restrict the complete forest to the accepted causal frontier."""

    index = reindex_product_refinement(
        topology.index,
        selection.node_positions,
    )
    return topology._replace(
        index=index,
        node_mandatory=topology.node_mandatory.index_select(
            0,
            selection.node_positions,
        ),
    )


def intrinsic_refinement_field(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
) -> PackedBasisGraphField:
    """Expose one transition coordinate for every present CSR edge."""

    child_nodes = topology.index.child_positions
    return PackedBasisGraphField(
        values=critical_epsilon.critical_log_epsilon.index_select(
            0,
            child_nodes,
        )[:, None],
        index=topology.index,
        field_node_positions=child_nodes,
    )


def realized_refinement_field(
    complete: PackedBasisRefinementTopology,
    realized: PackedBasisRefinementTopology,
) -> PackedBasisGraphField:
    """Expose one Boolean ancestor-closure target per present CSR edge."""

    realized_presence_by_original = torch.zeros(
        complete.index.original_node_positions.shape[0],
        dtype=torch.bool,
        device=complete.index.original_node_positions.device,
    )
    realized_presence_by_original.index_fill_(
        0,
        realized.index.original_node_positions,
        True,
    )
    complete_presence = realized_presence_by_original.index_select(
        0,
        complete.index.original_node_positions,
    )
    child_nodes = complete.index.child_positions
    return PackedBasisGraphField(
        values=(
            complete_presence.index_select(0, child_nodes).to(torch.float32)
            * 2.0
            - 1.0
        )[:, None],
        index=complete.index,
        field_node_positions=child_nodes,
    )


__all__ = [
    "PackedRefinementLogEpsilonRateCoordinates",
    "close_refinement_node_mask",
    "critical_refinement_field",
    "induced_refinement_topology",
    "intrinsic_refinement_field",
    "minimum_refinement_coefficient_row_floor",
    "refinement_log_epsilon_rate_coordinates",
    "realized_refinement_field",
    "critical_epsilon_field",
    "refinement_topology",
    "select_refinement_nodes_from_node_mask",
]
