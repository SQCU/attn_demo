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
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor


class PackedBasisRefinementGraph(NamedTuple):
    """The realized prefix-closed graph of one packed coefficient relation.

    ``node_codes`` are prefix codes at ``node_depths``.  Parenthood is literal:
    every non-root node's parent is ``code >> 1`` at ``depth - 1``.  The graph
    describes coefficient coordinates; it is not an alternate content packet,
    a type tag, or a source program.
    """

    node_codes: torch.Tensor
    node_depths: torch.Tensor
    node_document_ids: torch.Tensor
    node_document_offsets: torch.Tensor
    parent_positions: torch.Tensor
    successor_masks: torch.Tensor
    leaf_node_positions: torch.Tensor
    leaf_codes: torch.Tensor
    leaf_depths: torch.Tensor
    critical_log_epsilon: torch.Tensor


__all__ = ["PackedBasisRefinementGraph", "PackedBasisRows"]
