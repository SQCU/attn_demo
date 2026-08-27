"""Literal compact coefficient rows shared by every selected task basis."""

from __future__ import annotations

from typing import NamedTuple

import torch


class PackedBasisRows(NamedTuple):
    """One ragged coefficient relation at the neural model boundary.

    ``values`` stores only the source coefficient's scalar coordinates.
    ``valid_counts`` names the meaningful prefix when documents have different
    channel counts.  Zero-extension to model rank belongs exclusively to the
    shared coefficient embedding; it is not source storage, a learned type,
    channel table, orientation pack, or task axis.  Addresses remain explicit
    and are never inferred by the model from values or width.
    """

    values: torch.Tensor
    addresses: torch.Tensor
    tree_ids: torch.Tensor
    refinement_codes: torch.Tensor
    refinement_depths: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor


class BasisRejectionPolicy(NamedTuple):
    """Two sampled coordinates inside one declared intrinsic graph envelope."""

    name: str
    critical_epsilon: float
    child_logit_tail_mass: float


class PackedBasisGraphField(NamedTuple):
    """One ragged field evaluated on source-authored refinement coordinates.

    A field row is identified by ``(document, tree, depth, path)``.  ``tree``
    distinguishes roots in a refinement forest without inserting orientation,
    channel, basis, or gauge bits into the refinement path.  ``node_arities``
    declares the number of semantic children of the represented node.  The
    learned metadata codecs consume this tensor relation; no tuple field is
    allowed to manufacture parenthood.
    """

    values: torch.Tensor
    node_tree_ids: torch.Tensor
    node_codes: torch.Tensor
    node_depths: torch.Tensor
    node_arities: torch.Tensor
    node_document_ids: torch.Tensor
    node_document_offsets: torch.Tensor


class PackedBasisLayout(NamedTuple):
    """Coefficient rows enumerated solely from recovered metadata tokens."""

    addresses: torch.Tensor
    tree_ids: torch.Tensor
    refinement_codes: torch.Tensor
    refinement_depths: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    normalization_scales: torch.Tensor


def align_basis_rows(
    source: PackedBasisRows,
    layout: PackedBasisLayout,
) -> PackedBasisRows:
    """Join coefficient values to recovered Morton leaves by exact relation."""

    values = source.values.new_zeros(
        layout.refinement_codes.shape[0],
        source.values.shape[1],
    )
    document_count = layout.document_offsets.shape[0] - 1
    for document in range(document_count):
        source_begin = source.document_offsets[document]
        source_end = source.document_offsets[document + 1]
        output_begin = layout.document_offsets[document]
        output_end = layout.document_offsets[document + 1]
        source_addresses = source.addresses[source_begin:source_end]
        output_addresses = layout.addresses[output_begin:output_end]
        combined = torch.cat((source_addresses, output_addresses), dim=0)
        _, groups = torch.unique(
            combined,
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        source_groups = groups[: source_addresses.shape[0]]
        output_groups = groups[source_addresses.shape[0] :]
        group_count = int(
            torch.cat((groups, groups.new_zeros(1))).max().to("cpu")
        ) + 1
        source_positions = torch.full(
            (group_count,),
            -1,
            dtype=torch.int64,
            device=source.values.device,
        )
        source_positions.scatter_(
            0,
            source_groups,
            torch.arange(source_groups.shape[0], device=source.values.device),
        )
        positions = source_positions.index_select(0, output_groups)
        present = positions >= 0
        gathered = source.values[source_begin:source_end].index_select(
            0,
            positions.clamp_min(0),
        )
        values[output_begin:output_end] = torch.where(
            present[:, None],
            gathered,
            torch.zeros_like(gathered),
        )
    return PackedBasisRows(
        values=values,
        addresses=layout.addresses,
        tree_ids=layout.tree_ids,
        refinement_codes=layout.refinement_codes,
        refinement_depths=layout.refinement_depths,
        valid_counts=layout.valid_counts,
        document_ids=layout.document_ids,
        document_offsets=layout.document_offsets,
    )


class PackedBasisRefinementGraph(NamedTuple):
    """One explicit prefix-closed forest over coefficient rows.

    Parenthood and child slots are source-authored tensor operands.  A path
    code is useful for ordering and learned coordinate evaluation, but it does
    not define an edge.  ``coefficient_node_positions`` aligns body rows with
    graph nodes; connector-only nodes remain possible without inventing a
    coefficient value for them.
    """

    node_tree_ids: torch.Tensor
    node_codes: torch.Tensor
    node_depths: torch.Tensor
    node_arities: torch.Tensor
    node_mandatory: torch.Tensor
    node_document_ids: torch.Tensor
    node_document_offsets: torch.Tensor
    parent_positions: torch.Tensor
    child_slots: torch.Tensor
    successor_masks: torch.Tensor
    coefficient_node_positions: torch.Tensor
    critical_log_epsilon: torch.Tensor


__all__ = [
    "PackedBasisGraphField",
    "PackedBasisLayout",
    "PackedBasisRefinementGraph",
    "PackedBasisRows",
    "BasisRejectionPolicy",
    "align_basis_rows",
]
