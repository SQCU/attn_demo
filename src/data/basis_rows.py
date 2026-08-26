"""Literal compact coefficient rows shared by every selected task basis."""

from __future__ import annotations

from collections.abc import Callable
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
    morton_codes: torch.Tensor
    morton_depths: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor


class BasisRejectionPolicy(NamedTuple):
    """Two sampled coordinates inside one declared intrinsic graph envelope."""

    name: str
    intrinsic_critical_epsilon_minimum: float
    critical_epsilon: float
    child_logit_tail_mass: float


class PackedBasisGraphField(NamedTuple):
    """One ragged scalar field evaluated on binary refinement coordinates.

    A field row is identified only by ``(document, depth, Morton-prefix
    code)``.  The learned sparsity codecs consume these tensor relations; they
    do not receive basis tags, source objects, coefficient widths, or literal
    coefficient addresses.
    """

    values: torch.Tensor
    node_codes: torch.Tensor
    node_depths: torch.Tensor
    node_document_ids: torch.Tensor
    node_document_offsets: torch.Tensor


class PackedBasisLayout(NamedTuple):
    """Coefficient rows enumerated solely from recovered metadata tokens."""

    addresses: torch.Tensor
    morton_codes: torch.Tensor
    morton_depths: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    normalization_scales: torch.Tensor


GraphFieldQuery = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]


class BasisLayoutFunctionProduct(NamedTuple):
    """Configured integer lowering from recovered headers and graph fields."""

    recover: Callable[[object, GraphFieldQuery], PackedBasisLayout]


def align_basis_rows(
    source: PackedBasisRows,
    layout: PackedBasisLayout,
) -> PackedBasisRows:
    """Join coefficient values to recovered Morton leaves by exact relation."""

    values = source.values.new_zeros(
        layout.morton_codes.shape[0],
        source.values.shape[1],
    )
    document_count = layout.document_offsets.shape[0] - 1
    for document in range(document_count):
        source_begin = source.document_offsets[document]
        source_end = source.document_offsets[document + 1]
        output_begin = layout.document_offsets[document]
        output_end = layout.document_offsets[document + 1]
        source_codes = source.morton_codes[source_begin:source_end]
        output_codes = layout.morton_codes[output_begin:output_end]
        positions = torch.searchsorted(source_codes, output_codes)
        bounded = positions.clamp_max(max(source_codes.shape[0] - 1, 0))
        present = source_codes.index_select(0, bounded).eq(output_codes)
        gathered = source.values[source_begin:source_end].index_select(0, bounded)
        values[output_begin:output_end] = torch.where(
            present[:, None],
            gathered,
            torch.zeros_like(gathered),
        )
    return PackedBasisRows(
        values=values,
        addresses=layout.addresses,
        morton_codes=layout.morton_codes,
        morton_depths=layout.morton_depths,
        valid_counts=layout.valid_counts,
        document_ids=layout.document_ids,
        document_offsets=layout.document_offsets,
    )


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


__all__ = [
    "PackedBasisGraphField",
    "PackedBasisLayout",
    "PackedBasisRefinementGraph",
    "PackedBasisRows",
    "BasisLayoutFunctionProduct",
    "BasisRejectionPolicy",
    "GraphFieldQuery",
    "align_basis_rows",
]
