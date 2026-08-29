"""Literal rejection-sampling densities over one refinement forest.

Restores the eps/ZTC Algorithm 3 family (authored in commit ``57978121``
``docs/eps-ztc-field-algorithms.md``, deleted unimplemented in ``9d2b8d55``)
with the ontology stated exactly:

- A density here is a COMPUTED per-node log-density field. Computing one
  changes nothing: no data module output, no selection, no distribution.
  Densities are inert by definition; something must sample from them.
- There is ONE sampler. It consumes one composed log-density and one
  configured seed, and returns a per-node retained mask by the replayable
  test ``u(n) < sigmoid(density(n))`` with ``u(n)`` a stateless hash of the
  node's stable causal identity. A new notion of node preference is a new
  density function entering the composition — never a new sampler — so a
  changed preference deletes or reweights a density, not an implementation.
- The epsilon coordinate appears here as the LOCATION of the own-magnitude
  density, not a gate. The deterministic threshold selection
  (``select_refinement_nodes``) is the limit of this family with only the
  own-magnitude density at large weight.
- Every operand — weights, epsilon, seed, budgets — is a declared
  configuration value carried by the caller. Nothing here reads
  configuration, defaults an operand, or infers a budget.

Sampling different seeds over one signal yields a DISTRIBUTION of
ancestor-closed sparsifications of that signal; the ensemble is a training
distribution, never trained through.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from .product_refinement import bounded_maximum_stage

from .basis_refinement_graph import (
    child_commitment_probability,
    edge_parent_positions,
)
from .basis_rows import PackedBasisRefinementGraph
from .source_sampling import mix_uint64


_UNIFORM_MANTISSA_BITS = 53


def node_subtree_energy(
    graph: PackedBasisRefinementGraph,
    complete_row_energy: torch.Tensor,
) -> torch.Tensor:
    """Accumulate per-node subtree coefficient energy leaf-to-trunk.

    ``complete_row_energy`` is one scalar per complete coefficient row in
    complete-relation order; ``index.coefficient_row_positions`` maps graph
    coefficient slots onto it. Connector-only nodes contribute zero own
    energy; the upward scan adds every child's subtree energy to its parent.
    """

    index = graph.index
    node_count = index.node_stages.shape[0]
    energy = torch.zeros(
        node_count,
        dtype=torch.float64,
        device=index.node_stages.device,
    )
    energy.index_add_(
        0,
        index.coefficient_node_positions,
        complete_row_energy.to(torch.float64).index_select(
            0,
            index.coefficient_row_positions,
        ),
    )
    maximum_stage = bounded_maximum_stage(index.node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        children = torch.nonzero(index.node_stages.eq(stage)).flatten()
        parents = index.parent_positions.index_select(0, children)
        energy.index_add_(0, parents, energy.index_select(0, children))
    return energy


def own_magnitude_log_density(
    graph: PackedBasisRefinementGraph,
    *,
    log_epsilon: float,
) -> torch.Tensor:
    """The epsilon coordinate as a density location: ``tau(n) - log eps``.

    Positive where the node's maximum subtree transition exceeds the
    declared epsilon, negative below it — a margin in nats, not a gate.
    """

    return (graph.critical_log_epsilon - log_epsilon).to(torch.float64)


def sibling_deviation_log_density(
    graph: PackedBasisRefinementGraph,
) -> torch.Tensor:
    """Deviation of a child's transition coordinate from its sibling mean."""

    index = graph.index
    node_count = index.node_stages.shape[0]
    children = index.child_positions
    finite = torch.nan_to_num(
        graph.critical_log_epsilon.to(torch.float64),
        neginf=0.0,
    )
    child_values = finite.index_select(0, children)
    edge_parents = edge_parent_positions(graph.index)
    sibling_sum = torch.zeros(
        node_count,
        dtype=torch.float64,
        device=children.device,
    ).index_add(
        0,
        edge_parents,
        child_values,
    )
    sibling_count = torch.zeros(
        node_count,
        dtype=torch.float64,
        device=children.device,
    ).index_add(
        0,
        edge_parents,
        torch.ones_like(child_values),
    )
    sibling_mean = sibling_sum / sibling_count.clamp_min(1.0)
    density = torch.zeros(
        node_count,
        dtype=torch.float64,
        device=children.device,
    )
    density[children] = child_values - sibling_mean.index_select(
        0,
        edge_parents,
    )
    return density


def subtree_undercommitment_log_density(
    graph: PackedBasisRefinementGraph,
    complete_row_energy: torch.Tensor,
) -> torch.Tensor:
    """``log(subtree energy share) - log(committed sibling share)`` per child.

    Positive where a child's subtree carries more energy than its
    sibling-softmax commitment accounted for — the undercommitment
    heuristic. Roots carry zero.
    """

    index = graph.index
    node_count = index.node_stages.shape[0]
    children = index.child_positions
    edge_parents, commitment = child_commitment_probability(graph)
    energy = node_subtree_energy(graph, complete_row_energy)
    child_energy = energy.index_select(0, children)
    sibling_energy = torch.zeros(
        node_count,
        dtype=torch.float64,
        device=children.device,
    ).index_add(
        0,
        edge_parents,
        child_energy,
    )
    tiny = torch.finfo(torch.float64).tiny
    energy_share = child_energy / sibling_energy.index_select(
        0,
        edge_parents,
    ).clamp_min(tiny)
    density = torch.zeros(
        node_count,
        dtype=torch.float64,
        device=children.device,
    )
    density[children] = torch.log(energy_share.clamp_min(tiny)) - torch.log(
        commitment.to(torch.float64).clamp_min(tiny)
    )
    return density


def composed_refinement_log_density(
    components: tuple[tuple[float, torch.Tensor], ...],
) -> torch.Tensor:
    """Weighted sum of already-computed literal density fields.

    Composition is the only combination operation: a preference change
    reweights or drops a component here and touches no sampler.
    """

    (first_weight, first_field), *rest = components
    density = first_weight * first_field
    for weight, field in rest:
        density = density + weight * field
    return density


def refinement_rejection_uniforms(
    graph: PackedBasisRefinementGraph,
    *,
    sampling_seed: int,
) -> torch.Tensor:
    """One replayable uniform per node from its stable causal identity.

    The identity is ``(document, source root ordinal, stage, morton
    ordinal)`` — source-authored coordinates, invariant under packing and
    device placement — mixed with the declared seed through the repository
    splitmix. Equal seeds reproduce the draw exactly; the draw never reads
    torch RNG state.
    """

    index = graph.index
    documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    mixed = mix_uint64(
        mix_uint64(
            mix_uint64(
                mix_uint64(
                    documents ^ torch.tensor(sampling_seed, dtype=torch.int64)
                )
                ^ index.node_source_root_ordinals
            )
            ^ index.node_stages
        )
        ^ index.node_morton_ordinals
    )
    mantissa = torch.bitwise_and(
        mixed,
        torch.tensor((1 << _UNIFORM_MANTISSA_BITS) - 1, dtype=torch.int64),
    )
    return mantissa.to(torch.float64) * (2.0 ** -_UNIFORM_MANTISSA_BITS)


def sample_refinement_rejection_mask(
    graph: PackedBasisRefinementGraph,
    log_density: torch.Tensor,
    *,
    sampling_seed: int,
) -> torch.Tensor:
    """THE sampler: ``u(n) < sigmoid(density(n))`` per node, in parallel.

    Returns the raw sampled mask. Root, mandatory, and ancestor closure
    belong to ``select_refinement_nodes_from_node_mask``, which every
    selection rule shares.
    """

    uniforms = refinement_rejection_uniforms(
        graph,
        sampling_seed=sampling_seed,
    )
    return uniforms < torch.sigmoid(log_density)


def cap_refinement_mask_to_row_budgets(
    graph: PackedBasisRefinementGraph,
    retained: torch.Tensor,
    log_density: torch.Tensor,
    row_budgets: torch.Tensor,
) -> torch.Tensor:
    """Trim a sampled mask to declared per-document coefficient-row budgets.

    Removal proceeds from the fine end, lowest density first, and only from
    nodes whose retained children are all removed — closure is preserved by
    construction. Mandatory rows and roots are never removed; a budget below
    the unavoidable floor retains exactly that floor. Budgets are declared
    configuration operands supplied by the caller; nothing here invents one.
    """

    index = graph.index
    documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    document_count = index.root_spans.document_offsets.shape[0] - 1
    row_counts = index.node_coefficient_offsets.diff()
    never_removed = graph.node_mandatory | (index.parent_positions < 0)
    edge_parents = edge_parent_positions(graph.index)
    children = index.child_positions
    capped = retained.clone()
    maximum_stage = bounded_maximum_stage(index.node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        totals = torch.zeros(
            document_count,
            dtype=torch.int64,
            device=documents.device,
        ).index_add(
            0,
            documents[capped],
            row_counts[capped],
        )
        excess = (totals - row_budgets).clamp_min(0)
        if not bool(excess.gt(0).any()):
            break
        has_retained_child = torch.zeros_like(capped)
        has_retained_child[
            edge_parents[capped.index_select(0, children)]
        ] = True
        candidates = (
            capped
            & index.node_stages.eq(stage)
            & ~never_removed
            & ~has_retained_child
            & excess.gt(0).index_select(0, documents)
        )
        positions = torch.nonzero(candidates).flatten()
        if positions.shape[0] == 0:
            continue
        order = torch.argsort(
            log_density.index_select(0, positions),
            stable=True,
        )
        order = order.index_select(
            0,
            torch.argsort(
                documents.index_select(0, positions.index_select(0, order)),
                stable=True,
            ),
        )
        ordered = positions.index_select(0, order)
        ordered_documents = documents.index_select(0, ordered)
        ordered_costs = row_counts.index_select(0, ordered)
        cumulative = ordered_costs.cumsum(0)
        document_base = torch.zeros(
            document_count,
            dtype=torch.int64,
            device=documents.device,
        ).scatter_reduce(
            0,
            ordered_documents,
            cumulative - ordered_costs,
            reduce="amin",
            include_self=False,
        )
        within_document = cumulative - ordered_costs - document_base.index_select(
            0,
            ordered_documents,
        )
        remove_ordered = within_document < excess.index_select(
            0,
            ordered_documents,
        )
        capped[ordered[remove_ordered]] = False
    return capped


def refinement_rejection_log_density_from_mapping(
    graph: PackedBasisRefinementGraph,
    complete_row_energy: torch.Tensor,
    values: Mapping[str, object],
) -> torch.Tensor:
    """Compose the declared density literally from one configuration mapping.

    The mapping declares each component by name with its weight and
    operands; declaration is the only place a component enters. Example:

        {"components": [
            {"density": "own_magnitude_v1", "weight": 4.0,
             "critical_epsilon": 1.0},
            {"density": "sibling_deviation_v1", "weight": 1.0},
            {"density": "subtree_undercommitment_v1", "weight": 1.0}]}
    """

    parts: list[tuple[float, torch.Tensor]] = []
    match values:
        case {"components": [*components]} if components:
            for component in components:
                match component:
                    case {
                        "density": "own_magnitude_v1",
                        "weight": (float() | int()) as weight,
                        "critical_epsilon": (float() | int()) as epsilon,
                    }:
                        parts.append(
                            (
                                float(weight),
                                own_magnitude_log_density(
                                    graph,
                                    log_epsilon=math.log(float(epsilon)),
                                ),
                            )
                        )
                    case {
                        "density": "sibling_deviation_v1",
                        "weight": (float() | int()) as weight,
                    }:
                        parts.append(
                            (
                                float(weight),
                                sibling_deviation_log_density(graph),
                            )
                        )
                    case {
                        "density": "subtree_undercommitment_v1",
                        "weight": (float() | int()) as weight,
                    }:
                        parts.append(
                            (
                                float(weight),
                                subtree_undercommitment_log_density(
                                    graph,
                                    complete_row_energy,
                                ),
                            )
                        )
                    case unsupported:
                        raise TypeError(
                            f"unsupported rejection density {unsupported!r}"
                        )
        case unsupported:
            raise TypeError(
                f"unsupported rejection sampling declaration {unsupported!r}"
            )
    return composed_refinement_log_density(tuple(parts))


__all__ = [
    "cap_refinement_mask_to_row_budgets",
    "composed_refinement_log_density",
    "node_subtree_energy",
    "own_magnitude_log_density",
    "refinement_rejection_log_density_from_mapping",
    "refinement_rejection_uniforms",
    "sample_refinement_rejection_mask",
    "sibling_deviation_log_density",
    "subtree_undercommitment_log_density",
]
