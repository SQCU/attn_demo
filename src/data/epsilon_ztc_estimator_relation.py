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

from .basis_rows import coefficient_row_document_scalar_counts
from .model_tensor_packets import BasisEncoderTensorPacket
from .packed_literal_interleave import (
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids
from .product_refinement import (
    ProductRefinementIndex,
    concatenate_offsets,
    leading_bases,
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
    """Swept-rate observations indexed into the candidate-row relation."""

    candidate_positions: torch.Tensor
    sampled_log_epsilon: torch.Tensor
    realized_present: torch.Tensor


class PackedEpsilonZTCTargets(NamedTuple):
    """Held-out complete-field and swept-rate observations for candidate rows."""

    log_critical_epsilon: torch.Tensor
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
    conditioning_omissions: "PackedEncoderConditioningOmissionCounts"


class PackedEncoderConditioningOmissionCounts(NamedTuple):
    """Rows omitted from coefficient conditioning before H projection.

    Input bytes use the packet value dtype and each row's live scalar count.
    They describe values excluded from the selected encoder-conditioning
    relation, not source-container reads or storage that already supplied the
    complete supervised target.
    """

    rejected_refinement_node_counts: torch.Tensor
    omitted_coefficient_row_counts: torch.Tensor
    omitted_coefficient_scalar_counts: torch.Tensor
    omitted_coefficient_input_bytes: torch.Tensor


def _node_document_ids(index: ProductRefinementIndex) -> torch.Tensor:
    return index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )


def _present_node_mask(
    packet: BasisEncoderTensorPacket,
) -> torch.Tensor:
    """Recover only accepted-parent membership from the censored graph view."""

    index = packet.intrinsic_sparsity.index
    child_present = packet.realized_sparsity.values[:, 0] > 0
    node_present = torch.zeros(
        index.node_stages.shape[0],
        dtype=torch.bool,
        device=index.node_stages.device,
    )
    node_present[index.parent_positions < 0] = True
    node_present.index_copy_(0, index.child_positions, child_present)
    return node_present


def _candidate_edge_parents(packet: BasisEncoderTensorPacket) -> torch.Tensor:
    index = packet.intrinsic_sparsity.index
    return index.parent_positions.index_select(
        0,
        packet.intrinsic_sparsity.field_node_positions,
    )


def encoder_conditioning_omission_counts(
    packet: BasisEncoderTensorPacket,
) -> PackedEncoderConditioningOmissionCounts:
    """Measure coefficient inputs omitted before H projection and attention."""

    document_count = packet.rows.layout.document_offsets.shape[0] - 1
    node_documents = _node_document_ids(packet.intrinsic_sparsity.index)
    node_present = _present_node_mask(packet)
    skipped_node_counts = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=node_documents.device,
    ).index_add(
        0,
        node_documents[~node_present],
        torch.ones_like(node_documents[~node_present]),
    )
    complete_row_counts = packet.complete_layout.rows.document_offsets.diff()
    selected_row_counts = packet.rows.layout.document_offsets.diff()
    skipped_row_counts = complete_row_counts - selected_row_counts
    complete_scalar_counts = coefficient_row_document_scalar_counts(
        packet.complete_layout.rows.valid_counts,
        packet.complete_layout.rows.document_ids,
        document_count,
    )
    selected_scalar_counts = coefficient_row_document_scalar_counts(
        packet.rows.layout.valid_counts,
        packet.rows.layout.document_ids,
        document_count,
    )
    skipped_scalar_counts = complete_scalar_counts - selected_scalar_counts
    return PackedEncoderConditioningOmissionCounts(
        rejected_refinement_node_counts=skipped_node_counts,
        omitted_coefficient_row_counts=skipped_row_counts,
        omitted_coefficient_scalar_counts=skipped_scalar_counts,
        omitted_coefficient_input_bytes=(
            skipped_scalar_counts * packet.rows.values.element_size()
        ),
    )


def _first_offsets_by_document(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    upper = values[-1]
    return torch.full(
        (document_count,),
        upper,
        dtype=values.dtype,
        device=values.device,
    ).scatter_reduce(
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
        layout.document_offsets[-1]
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
    packet: BasisEncoderTensorPacket,
    geometry_token_counts: torch.Tensor,
    rate_observation_present: torch.Tensor,
    sampled_log_epsilon: torch.Tensor,
) -> PreparedEpsilonZTCRelation:
    """Construct one rank-generic A/B estimator relation in linear storage.

    Candidate membership uses the realized ancestor-closed frontier only to
    establish that a parent has already been accepted. Candidate-child
    outcomes and critical-epsilon targets are split into the returned target
    product and are never inputs to either estimator instance.
    """

    index = packet.intrinsic_sparsity.index
    node_present = _present_node_mask(packet)
    edge_parents = _candidate_edge_parents(packet)
    edge_positions = torch.arange(
        edge_parents.shape[0],
        dtype=torch.int64,
        device=edge_parents.device,
    )
    parent_present = node_present.index_select(0, edge_parents)
    candidate_edge_positions = edge_positions[parent_present]
    sequence = prepare_epsilon_ztc_inference_relation(
        index,
        packet.rows.layout.refinement_node_positions,
        packet.rows.layout.document_offsets,
        geometry_token_counts,
        candidate_edge_positions,
    )
    candidates = sequence.candidates
    candidate_documents = candidates.document_ids
    observed_candidates = rate_observation_present.index_select(
        0,
        candidate_documents,
    )
    observed_candidate_positions = torch.nonzero(observed_candidates).flatten()
    observed_edges = candidate_edge_positions.index_select(
        0,
        observed_candidate_positions,
    )
    return PreparedEpsilonZTCRelation(
        sequence=sequence,
        targets=PackedEpsilonZTCTargets(
            log_critical_epsilon=(
                packet.intrinsic_sparsity.values.index_select(
                    0,
                    candidate_edge_positions,
                )[:, 0]
            ),
            rate=PackedEpsilonZTCRateTargets(
                candidate_positions=observed_candidate_positions,
                sampled_log_epsilon=sampled_log_epsilon.index_select(
                    0,
                    candidate_documents.index_select(
                        0,
                        observed_candidate_positions,
                    ),
                ),
                realized_present=(
                    packet.realized_sparsity.values.index_select(
                        0,
                        observed_edges,
                    )[:, 0]
                    > 0
                ),
            ),
        ),
        conditioning_omissions=encoder_conditioning_omission_counts(packet),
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
    node_documents = _node_document_ids(index)
    child_nodes = index.child_positions.index_select(
        0,
        candidate_edge_positions,
    )
    selected_parents = index.parent_positions.index_select(0, child_nodes)
    selected_sibling_ordinals = (
        candidate_edge_positions
        - index.child_offsets.index_select(0, selected_parents)
    )
    node_count = index.node_stages.shape[0]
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
    )
    censored_sequence_positions = _censored_sequence_positions(
        censored_layout,
        coefficient_sequence_positions,
    )

    coefficient_prefix_limits = coefficient_counts_by_node.cumsum(0)
    coefficient_prefix_offsets = exclusive_prefix_offsets(
        coefficient_counts_by_node
    )[:-1]
    document_coefficient_bases = _first_offsets_by_document(
        torch.cat(
            (
                coefficient_prefix_offsets,
                coefficient_prefix_limits[-1:],
            )
        ),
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
    edge_bases = leading_bases(tuple(
        candidate.edge_positions.shape[0] for candidate in candidates
    ))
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


__all__ = [
    "PackedEpsilonZTCCandidateEdges",
    "PackedEpsilonZTCCensoredSequenceLayout",
    "PackedEncoderConditioningOmissionCounts",
    "PackedEpsilonZTCRateTargets",
    "PackedEpsilonZTCTargets",
    "PreparedEpsilonZTCRelation",
    "encoder_conditioning_omission_counts",
    "prepare_epsilon_ztc_relation",
    "prepare_epsilon_ztc_inference_relation",
    "pack_epsilon_ztc_inference_relations",
]
