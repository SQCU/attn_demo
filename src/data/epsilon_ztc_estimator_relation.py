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

from .model_tensor_packets import BasisEncoderTensorPacket
from .source_sampling import exclusive_prefix_offsets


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
    parent_node_positions: torch.Tensor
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


class PackedEpsilonZTCDocumentCounts(NamedTuple):
    """Exact candidate and swept-observation denominators by document."""

    candidate_counts: torch.Tensor
    rate_observation_counts: torch.Tensor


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


def _node_document_ids(packet: BasisEncoderTensorPacket) -> torch.Tensor:
    index = packet.intrinsic_sparsity.index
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

    document_count = packet.rows.document_offsets.shape[0] - 1
    node_documents = _node_document_ids(packet)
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
    complete_row_counts = packet.complete_layout.document_offsets.diff()
    selected_row_counts = packet.rows.document_offsets.diff()
    skipped_row_counts = complete_row_counts - selected_row_counts
    complete_scalar_counts = torch.zeros_like(complete_row_counts).index_add(
        0,
        packet.complete_layout.document_ids,
        packet.complete_layout.valid_counts.to(torch.int64),
    )
    selected_scalar_counts = torch.zeros_like(selected_row_counts).index_add(
        0,
        packet.rows.document_ids,
        packet.rows.valid_counts.to(torch.int64),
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


def epsilon_ztc_document_counts(
    packet: BasisEncoderTensorPacket,
) -> PackedEpsilonZTCDocumentCounts:
    """Count the packet's owned accepted-parent candidates without labels."""

    edge_parents = _candidate_edge_parents(packet)
    parent_present = _present_node_mask(packet).index_select(0, edge_parents)
    candidate_parents = edge_parents[parent_present]
    candidate_documents = _node_document_ids(packet).index_select(
        0,
        candidate_parents,
    )
    document_count = packet.rows.document_offsets.shape[0] - 1
    candidate_counts = torch.bincount(
        candidate_documents,
        minlength=document_count,
    )
    observed = packet.rate_observations.observed.index_select(
        0,
        candidate_documents,
    )
    return PackedEpsilonZTCDocumentCounts(
        candidate_counts=candidate_counts,
        rate_observation_counts=torch.bincount(
            candidate_documents[observed],
            minlength=document_count,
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


def _packed_censored_positions(
    geometry_counts: torch.Tensor,
    coefficient_document_offsets: torch.Tensor,
    coefficient_sequence_positions: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    document_count = geometry_counts.shape[0]
    coefficient_counts = coefficient_document_offsets.diff()
    geometry_offsets = exclusive_prefix_offsets(geometry_counts)
    sequence_offsets = exclusive_prefix_offsets(
        geometry_counts + coefficient_counts
    )
    documents = torch.arange(
        document_count,
        dtype=torch.int64,
        device=geometry_counts.device,
    )
    geometry_documents = torch.repeat_interleave(documents, geometry_counts)
    coefficient_documents = torch.repeat_interleave(
        documents,
        coefficient_counts,
    )
    geometry_key_positions = (
        torch.arange(geometry_offsets[-1], device=geometry_counts.device)
        + coefficient_document_offsets.index_select(0, geometry_documents)
    )
    coefficient_key_positions = (
        torch.arange(
            coefficient_document_offsets[-1],
            device=geometry_counts.device,
        )
        + geometry_offsets.index_select(0, coefficient_documents + 1)
    )
    sequence_positions = geometry_counts.new_empty(sequence_offsets[-1])
    geometry_local_positions = (
        torch.arange(geometry_offsets[-1], device=geometry_counts.device)
        - geometry_offsets.index_select(0, geometry_documents)
    )
    sequence_positions.index_copy_(
        0,
        geometry_key_positions,
        geometry_local_positions,
    )
    sequence_positions.index_copy_(
        0,
        coefficient_key_positions,
        coefficient_sequence_positions,
    )
    document_ids = torch.repeat_interleave(
        documents,
        sequence_offsets.diff(),
    )
    return (
        sequence_offsets,
        document_ids,
        sequence_positions,
        geometry_key_positions,
        coefficient_key_positions,
    )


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
    document_count = packet.rows.document_offsets.shape[0] - 1
    node_documents = _node_document_ids(packet)
    node_present = _present_node_mask(packet)
    edge_parents = _candidate_edge_parents(packet)
    edge_positions = torch.arange(
        edge_parents.shape[0],
        dtype=torch.int64,
        device=edge_parents.device,
    )
    parent_present = node_present.index_select(0, edge_parents)
    selected_field_edges = edge_positions[parent_present]
    selected_complete_edges = selected_field_edges
    selected_parents = edge_parents[parent_present]
    selected_sibling_ordinals = (
        selected_complete_edges
        - index.child_offsets.index_select(0, selected_parents)
    )

    selected_nodes = packet.rows.refinement_node_positions
    node_count = index.node_stages.shape[0]
    coefficient_counts_by_node = torch.bincount(
        selected_nodes,
        minlength=node_count,
    )
    candidate_counts_by_parent = (
        index.child_offsets.diff()
        * node_present.to(
            index.child_offsets.dtype
        )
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
            selected_nodes.shape[0],
            dtype=torch.int64,
            device=selected_nodes.device,
        )
        - physical_coefficient_offsets.index_select(0, selected_nodes)
    )
    coefficient_sequence_positions = node_sequence_starts.index_select(
        0,
        selected_nodes,
    ) + coefficient_local_ordinals
    (
        censored_document_offsets,
        censored_document_ids,
        censored_sequence_positions,
        geometry_key_positions,
        coefficient_key_positions,
    ) = _packed_censored_positions(
        geometry_token_counts,
        packet.rows.document_offsets,
        coefficient_sequence_positions,
    )

    coefficient_prefix_limits = coefficient_counts_by_node.cumsum(0)
    coefficient_prefix_offsets = torch.cat(
        (
            coefficient_prefix_limits.new_zeros(1),
            coefficient_prefix_limits[:-1],
        )
    )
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
        censored_document_offsets.index_select(0, candidate_documents)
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
    observed_candidates = rate_observation_present.index_select(
        0,
        candidate_documents,
    )
    observed_candidate_positions = torch.nonzero(observed_candidates).flatten()
    observed_edges = selected_field_edges.index_select(
        0,
        observed_candidate_positions,
    )
    candidates = PackedEpsilonZTCCandidateEdges(
        edge_positions=selected_complete_edges,
        parent_node_positions=selected_parents,
        query_sequence_positions=query_sequence_positions,
        parent_key_positions=parent_key_positions,
        document_ids=candidate_documents,
        document_offsets=candidate_offsets,
    )
    return PreparedEpsilonZTCRelation(
        sequence=PackedEpsilonZTCCensoredSequenceLayout(
            document_offsets=censored_document_offsets,
            document_ids=censored_document_ids,
            sequence_positions=censored_sequence_positions,
            geometry_key_positions=geometry_key_positions,
            coefficient_key_positions=coefficient_key_positions,
            candidates=candidates,
        ),
        targets=PackedEpsilonZTCTargets(
            log_critical_epsilon=(
                packet.intrinsic_sparsity.values.index_select(
                    0,
                    selected_field_edges,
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


__all__ = [
    "PackedEpsilonZTCCandidateEdges",
    "PackedEpsilonZTCCensoredSequenceLayout",
    "PackedEpsilonZTCDocumentCounts",
    "PackedEncoderConditioningOmissionCounts",
    "PackedEpsilonZTCRateTargets",
    "PackedEpsilonZTCTargets",
    "PreparedEpsilonZTCRelation",
    "epsilon_ztc_document_counts",
    "encoder_conditioning_omission_counts",
    "prepare_epsilon_ztc_relation",
]
