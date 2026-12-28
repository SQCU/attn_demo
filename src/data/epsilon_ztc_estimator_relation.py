"""Label-separated ragged operands for the shared epsilon-ZTC estimator.

The graph's packed present-edge relation determines candidate identity and
order.  It never becomes a neural token.  Instead, this reduction constructs
one induced linear causal event ordinal per candidate query and one explicit
K/V boundary ending at the accepted parent.  The estimator receives only
those execution operands.  Exact critical-epsilon values and realized swept
outcomes remain in a separate target product which cannot enter its forward
signature.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisGraphField, PackedBasisRows, PackedBasisRateObservations
from .finite_schedule import exclusive_prefix_offsets
from .source_sampling import packed_owner_ids
from .product_refinement import (
    ProductRefinementIndex,
    concatenate_offsets,
    leading_bases,
)


class PackedLiteralPrefixLayout(NamedTuple):
    """Physical positions for ``[literal prefix][continuous rows]`` documents."""

    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    local_ordinals: torch.Tensor
    literal_positions: torch.Tensor
    continuous_positions: torch.Tensor


def prepare_packed_literal_prefix_layout(
    literal_document_offsets: torch.Tensor,
    continuous_document_offsets: torch.Tensor,
    literal_row_count: int,
    continuous_row_count: int,
) -> PackedLiteralPrefixLayout:
    """Compile one packed interleave from the two caller-owned row layouts."""

    literal_offsets = literal_document_offsets.to(dtype=torch.int64)
    continuous_offsets = continuous_document_offsets.to(
        device=literal_offsets.device,
        dtype=torch.int64,
    )
    literal_lengths = literal_offsets.diff()
    continuous_lengths = continuous_offsets.diff()
    literal_documents = packed_owner_ids(literal_offsets, row_count=literal_row_count)
    continuous_documents = packed_owner_ids(continuous_offsets, row_count=continuous_row_count)
    literal_positions = (
        torch.arange(literal_row_count, device=literal_offsets.device)
        + continuous_offsets[literal_documents]
    )
    continuous_positions = (
        torch.arange(continuous_row_count, device=literal_offsets.device)
        + literal_offsets[continuous_documents + 1]
    )
    document_offsets = exclusive_prefix_offsets(
        literal_lengths + continuous_lengths
    )
    physical_positions = torch.arange(
        literal_row_count + continuous_row_count,
        dtype=torch.int64,
        device=literal_offsets.device,
    )
    document_ids = packed_owner_ids(document_offsets, row_count=literal_row_count + continuous_row_count)
    return PackedLiteralPrefixLayout(
        document_offsets=document_offsets,
        document_ids=document_ids,
        local_ordinals=(
            physical_positions - document_offsets[document_ids]
        ),
        literal_positions=literal_positions,
        continuous_positions=continuous_positions,
    )


class PackedEpsilonZTCCandidateEdges(NamedTuple):
    """Target-free candidate queries in source-declared present-edge order.

    ``query_sequence_positions`` are ordinals in the induced merge

    ``[geometry rows][coefficient rows at node][candidate queries at node]``.

    They are used only as attention/RoPE geometry. ``parent_key_positions``
    index the physically packed, label-censored K/V relation and cap every
    query at its accepted parent. Neither tensor is serialized, embedded as a
    coordinate, passed to the decoder, or interpreted as a Morton integer.
    """

    edge_positions: torch.Tensor
    query_sequence_positions: torch.Tensor
    parent_key_positions: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor


class PackedEpsilonZTCRateTargets(NamedTuple):
    """Swept-rate observations aligned with the candidate-row relation."""

    observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor
    realized_present: torch.Tensor


class PackedEpsilonZTCTargets(NamedTuple):
    """Held-out complete-field and swept-rate observations for candidate rows."""

    log_critical_epsilon: torch.Tensor
    objective_denominators: torch.Tensor
    rate: PackedEpsilonZTCRateTargets


class PackedEpsilonZTCCensoredSequenceLayout(NamedTuple):
    """Physical K/V packing and its induced causal event positions.

    The physical sequence contains geometry literal rows and accepted
    coefficient rows only. Intrinsic and realized sparsity-header tokens are
    deliberately absent because they directly encode the estimator targets.
    """

    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    sequence_positions: torch.Tensor
    geometry_key_positions: torch.Tensor
    coefficient_key_positions: torch.Tensor
    candidates: PackedEpsilonZTCCandidateEdges


class PreparedEpsilonZTCRelation(NamedTuple):
    """Execution layout beside supervision that no estimator module receives."""

    sequence: PackedEpsilonZTCCensoredSequenceLayout
    targets: PackedEpsilonZTCTargets


def _present_node_mask(
    index: ProductRefinementIndex,
    realized: PackedBasisGraphField,
) -> torch.Tensor:
    """Recover only accepted-parent membership from the censored graph view."""

    child_present = realized.values[:, 0] > 0
    node_present = torch.zeros(
        index.node_stages.shape[0],
        dtype=torch.bool,
        device=index.node_stages.device,
    )
    node_present[index.parent_positions < 0] = True
    node_present.index_copy_(0, index.child_positions, child_present)
    return node_present


def _first_offsets_by_document(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    upper = values[-1]
    return upper.expand(document_count).clone().scatter_reduce(
        0,
        document_ids,
        values[:-1],
        reduce="amin",
        include_self=True,
    )


def _censored_sequence_positions(
    layout: PackedLiteralPrefixLayout,
    coefficient_sequence_positions: torch.Tensor,
) -> torch.Tensor:
    """Scatter epsilon's causal event ordinals over a shared interleave."""

    sequence_positions = layout.local_ordinals.new_empty(
        layout.document_ids.shape[0]
    )
    sequence_positions.index_copy_(
        0,
        layout.literal_positions,
        layout.local_ordinals.index_select(0, layout.literal_positions),
    )
    sequence_positions.index_copy_(
        0,
        layout.continuous_positions,
        coefficient_sequence_positions,
    )
    return sequence_positions


def prepare_epsilon_ztc_relation(
    index: ProductRefinementIndex,
    rows: PackedBasisRows,
    intrinsic: PackedBasisGraphField,
    realized: PackedBasisGraphField,
    rate: PackedBasisRateObservations,
) -> PreparedEpsilonZTCRelation:
    """Construct one rank-generic A/B estimator relation in linear storage.

    Candidate membership uses the realized ancestor-closed frontier only to
    establish that a parent has already been accepted. Candidate-child
    outcomes and critical-epsilon targets are split into the returned target
    product and are never inputs to either estimator instance.
    """

    node_present = _present_node_mask(index, realized)
    edge_parents = index.parent_positions.index_select(0, index.child_positions)
    edge_positions = torch.arange(
        edge_parents.shape[0],
        dtype=torch.int64,
        device=edge_parents.device,
    )
    parent_present = node_present.index_select(0, edge_parents)
    candidate_edge_positions = edge_positions[parent_present]
    sequence = prepare_epsilon_ztc_inference_relation(
        index,
        rows.layout.refinement_node_positions,
        rows.layout.document_offsets,
        torch.zeros_like(rows.layout.document_offsets[:-1]),
        candidate_edge_positions,
    )
    candidates = sequence.candidates
    candidate_documents = candidates.document_ids
    observed_candidates = rate.observed.index_select(
        0,
        candidate_documents,
    )
    candidate_counts = candidates.document_offsets.diff()
    objective_denominators = candidate_counts.index_select(
        0,
        candidate_documents,
    ).clamp_min(1).to(torch.float32)
    return PreparedEpsilonZTCRelation(
        sequence=sequence,
        targets=PackedEpsilonZTCTargets(
            log_critical_epsilon=(
                intrinsic.values.index_select(
                    0,
                    candidate_edge_positions,
                )[:, 0]
            ),
            objective_denominators=objective_denominators,
            rate=PackedEpsilonZTCRateTargets(
                observed=observed_candidates,
                sampled_log_epsilon=rate.sampled_log_epsilon.index_select(
                    0,
                    candidate_documents,
                ),
                realized_present=(
                    realized.values.index_select(
                        0,
                        candidate_edge_positions,
                    )[:, 0]
                    > 0
                ),
            ),
        ),
    )


def prepare_epsilon_ztc_inference_relation(
    index: ProductRefinementIndex,
    coefficient_node_positions: torch.Tensor,
    coefficient_document_offsets: torch.Tensor,
    geometry_token_counts: torch.Tensor,
    candidate_edge_positions: torch.Tensor,
) -> PackedEpsilonZTCCensoredSequenceLayout:
    """Construct the target-free ragged causal relation for present edges.

    The coefficient rows may be any source-authored causal prefix. Candidate
    positions index the actual CSR edge relation; neither realized outcomes nor
    intrinsic critical epsilon participate in this construction.
    """

    document_count = coefficient_document_offsets.shape[0] - 1
    child_nodes = index.child_positions.index_select(
        0,
        candidate_edge_positions,
    )
    selected_parents = index.parent_positions.index_select(0, child_nodes)
    selected_sibling_ordinals = (
        candidate_edge_positions
        - index.child_offsets.index_select(0, selected_parents)
    )
    # Zero-event nodes cannot change the induced event prefix. Retain only
    # coefficient owners and candidate parents, in their existing causal order.
    event_nodes = torch.unique(torch.cat((coefficient_node_positions, selected_parents)), sorted=True)
    node_documents = index.root_spans.document_ids.index_select(
        0, index.node_root_span_positions.index_select(0, event_nodes),
    )
    coefficient_node_positions = torch.searchsorted(event_nodes, coefficient_node_positions)
    selected_parents = torch.searchsorted(event_nodes, selected_parents)
    node_count = event_nodes.shape[0]
    coefficient_counts_by_node = torch.bincount(
        coefficient_node_positions,
        minlength=node_count,
    )
    candidate_counts_by_parent = torch.bincount(
        selected_parents,
        minlength=node_count,
    )
    node_event_counts = (
        coefficient_counts_by_node + candidate_counts_by_parent
    )
    node_event_offsets = exclusive_prefix_offsets(node_event_counts)
    document_event_bases = _first_offsets_by_document(
        node_event_offsets,
        node_documents,
        document_count,
    )
    node_sequence_starts = (
        geometry_token_counts.index_select(0, node_documents)
        + node_event_offsets[:-1]
        - document_event_bases.index_select(0, node_documents)
    )

    physical_coefficient_offsets = exclusive_prefix_offsets(
        coefficient_counts_by_node
    )
    coefficient_local_ordinals = (
        torch.arange(
            coefficient_node_positions.shape[0],
            dtype=torch.int64,
            device=coefficient_node_positions.device,
        )
        - physical_coefficient_offsets.index_select(
            0,
            coefficient_node_positions,
        )
    )
    coefficient_sequence_positions = node_sequence_starts.index_select(
        0,
        coefficient_node_positions,
    ) + coefficient_local_ordinals
    censored_layout = prepare_packed_literal_prefix_layout(
        exclusive_prefix_offsets(geometry_token_counts),
        coefficient_document_offsets,
        int(geometry_token_counts.sum()),
        coefficient_node_positions.shape[0],
    )
    censored_sequence_positions = _censored_sequence_positions(
        censored_layout,
        coefficient_sequence_positions,
    )

    coefficient_prefix_limits = physical_coefficient_offsets[1:]
    document_coefficient_bases = _first_offsets_by_document(
        physical_coefficient_offsets,
        node_documents,
        document_count,
    )
    candidate_documents = node_documents.index_select(0, selected_parents)
    parent_local_coefficient_limits = (
        coefficient_prefix_limits.index_select(0, selected_parents)
        - document_coefficient_bases.index_select(0, candidate_documents)
    )
    parent_key_positions = (
        censored_layout.document_offsets.index_select(0, candidate_documents)
        + geometry_token_counts.index_select(0, candidate_documents)
        + parent_local_coefficient_limits
        - 1
    )
    query_sequence_positions = (
        node_sequence_starts.index_select(0, selected_parents)
        + coefficient_counts_by_node.index_select(0, selected_parents)
        + selected_sibling_ordinals
    )
    candidate_offsets = exclusive_prefix_offsets(
        torch.bincount(candidate_documents, minlength=document_count)
    )
    candidates = PackedEpsilonZTCCandidateEdges(
        edge_positions=candidate_edge_positions,
        query_sequence_positions=query_sequence_positions,
        parent_key_positions=parent_key_positions,
        document_ids=candidate_documents,
        document_offsets=candidate_offsets,
    )
    return PackedEpsilonZTCCensoredSequenceLayout(
        document_offsets=censored_layout.document_offsets,
        document_ids=censored_layout.document_ids,
        sequence_positions=censored_sequence_positions,
        geometry_key_positions=censored_layout.literal_positions,
        coefficient_key_positions=censored_layout.continuous_positions,
        candidates=candidates,
    )


def pack_epsilon_ztc_inference_relations(
    relations: tuple[PackedEpsilonZTCCensoredSequenceLayout, ...],
    edge_namespace_sizes: tuple[int, ...],
) -> PackedEpsilonZTCCensoredSequenceLayout:
    """Append independent edge programs into one ragged evaluation."""

    match relations:
        case (relation,):
            return relation
        case (_, *_):
            pass
        case ():
            raise ValueError("at least one epsilon-ZTC relation is required")
    row_bases = leading_bases(tuple(
        relation.sequence_positions.shape[0] for relation in relations
    ))
    document_bases = leading_bases(tuple(
        relation.document_offsets.shape[0] - 1 for relation in relations
    ))
    candidates = tuple(relation.candidates for relation in relations)
    edge_bases = leading_bases(edge_namespace_sizes)
    return PackedEpsilonZTCCensoredSequenceLayout(
        document_offsets=concatenate_offsets(tuple(
            relation.document_offsets for relation in relations
        )),
        document_ids=torch.cat(tuple(
            relation.document_ids + document_base
            for relation, document_base in zip(
                relations, document_bases, strict=True
            )
        )),
        sequence_positions=torch.cat(tuple(
            relation.sequence_positions for relation in relations
        )),
        geometry_key_positions=torch.cat(tuple(
            relation.geometry_key_positions + row_base
            for relation, row_base in zip(relations, row_bases, strict=True)
        )),
        coefficient_key_positions=torch.cat(tuple(
            relation.coefficient_key_positions + row_base
            for relation, row_base in zip(relations, row_bases, strict=True)
        )),
        candidates=PackedEpsilonZTCCandidateEdges(
            edge_positions=torch.cat(tuple(
                candidate.edge_positions + edge_base
                for candidate, edge_base in zip(
                    candidates, edge_bases, strict=True
                )
            )),
            query_sequence_positions=torch.cat(tuple(
                candidate.query_sequence_positions for candidate in candidates
            )),
            parent_key_positions=torch.cat(tuple(
                candidate.parent_key_positions + row_base
                for candidate, row_base in zip(
                    candidates, row_bases, strict=True
                )
            )),
            document_ids=torch.cat(tuple(
                candidate.document_ids + document_base
                for candidate, document_base in zip(
                    candidates, document_bases, strict=True
                )
            )),
            document_offsets=concatenate_offsets(tuple(
                candidate.document_offsets for candidate in candidates
            )),
        ),
    )


def prepend_epsilon_ztc_geometry(
    relation: PreparedEpsilonZTCRelation,
    geometry_token_counts: torch.Tensor,
) -> PreparedEpsilonZTCRelation:
    """Prefix geometry onto already constructed coefficient/candidate events."""

    sequence = relation.sequence
    candidates = sequence.candidates
    layout = prepare_packed_literal_prefix_layout(
        exclusive_prefix_offsets(geometry_token_counts),
        sequence.document_offsets,
        int(geometry_token_counts.sum()),
        sequence.sequence_positions.shape[0],
    )
    coefficient_positions = sequence.sequence_positions + geometry_token_counts.index_select(
        0, sequence.document_ids,
    )
    candidate_geometry = geometry_token_counts.index_select(0, candidates.document_ids)
    prefix_shift = (layout.document_offsets[:-1] - sequence.document_offsets[:-1]).index_select(
        0, candidates.document_ids,
    )
    return relation._replace(sequence=sequence._replace(
        document_offsets=layout.document_offsets,
        document_ids=layout.document_ids,
        sequence_positions=_censored_sequence_positions(layout, coefficient_positions),
        geometry_key_positions=layout.literal_positions,
        coefficient_key_positions=layout.continuous_positions,
        candidates=candidates._replace(
            query_sequence_positions=candidates.query_sequence_positions + candidate_geometry,
            parent_key_positions=candidates.parent_key_positions + prefix_shift + candidate_geometry,
        ),
    ))


def pack_epsilon_ztc_relations(
    relations: tuple[PreparedEpsilonZTCRelation, ...],
    edge_namespace_sizes: tuple[int, ...],
) -> PreparedEpsilonZTCRelation:
    """Pack constructed execution operands and their separately held targets."""

    targets = tuple(relation.targets for relation in relations)
    return relations[0]._replace(
        sequence=pack_epsilon_ztc_inference_relations(
            tuple(relation.sequence for relation in relations), edge_namespace_sizes,
        ),
        targets=targets[0]._replace(
            log_critical_epsilon=torch.cat(tuple(target.log_critical_epsilon for target in targets)),
            objective_denominators=torch.cat(tuple(target.objective_denominators for target in targets)),
            rate=targets[0].rate._replace(**{
                name: torch.cat(tuple(getattr(target.rate, name) for target in targets))
                for name in targets[0].rate._fields
            }),
        ),
    )


__all__ = [
    "PackedEpsilonZTCCandidateEdges",
    "PackedEpsilonZTCCensoredSequenceLayout",
    "PackedEpsilonZTCRateTargets",
    "PackedEpsilonZTCTargets",
    "PackedLiteralPrefixLayout",
    "PreparedEpsilonZTCRelation",
    "prepare_epsilon_ztc_relation",
    "prepend_epsilon_ztc_geometry",
    "pack_epsilon_ztc_relations",
    "prepare_epsilon_ztc_inference_relation",
    "prepare_packed_literal_prefix_layout",
    "pack_epsilon_ztc_inference_relations",
]
