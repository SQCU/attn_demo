"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch

from . import basis_geometry as geometry_schema
from .basis_refinement_graph import (
    intrinsic_refinement_field,
    realized_refinement_field,
)
from .basis_rows import (
    PackedBasisGraphField,
    PackedBasisLayout,
    PackedBasisRows,
    basis_graph_field_document_relation,
)
from .product_refinement import pack_product_refinement_indices


def explicit_basis_layout(
    rows: PackedBasisRows,
    normalization_scales: torch.Tensor,
) -> PackedBasisLayout:
    """Retain the source-authored coefficient coordinate relation verbatim."""

    return PackedBasisLayout(
        addresses=rows.addresses,
        root_span_positions=rows.root_span_positions,
        refinement_stages=rows.refinement_stages,
        refinement_node_positions=rows.refinement_node_positions,
        complete_row_positions=rows.complete_row_positions,
        valid_counts=rows.valid_counts,
        document_ids=rows.document_ids,
        document_offsets=rows.document_offsets,
        normalization_scales=normalization_scales,
    )


class BasisPacketCoverOwnership(NamedTuple):
    """Physical-cover ownership retained outside the neural sequence."""

    cover_counts: torch.Tensor
    original_complete_scalar_counts: torch.Tensor
    original_selected_scalar_counts: torch.Tensor
    metadata_owned_row_positions: torch.Tensor
    metadata_owned_document_offsets: torch.Tensor
    complete_candidate_child_counts_by_node: torch.Tensor
    edge_owned_field_positions: torch.Tensor
    edge_owned_complete_positions: torch.Tensor
    edge_owned_complete_sibling_ordinals: torch.Tensor
    edge_owned_parent_node_positions: torch.Tensor
    edge_owned_document_offsets: torch.Tensor
    original_complete_metadata_counts: torch.Tensor
    original_complete_edge_counts: torch.Tensor
    original_complete_intrinsic_field_fit_denominators: torch.Tensor
    original_complete_realized_field_fit_denominators: torch.Tensor
    complete_row_namespace_size: int
    complete_node_namespace_size: int
    complete_edge_namespace_size: int
    requested_row_capacities: torch.Tensor
    achieved_row_high_water: torch.Tensor


class PackedBasisRateObservations(NamedTuple):
    """One structural observation slot per packet document.

    ``observed`` selects the document slots containing a swept outcome.  The
    aligned dense relation makes duplicate document observations
    unrepresentable and removes document-id search joins from the estimator.
    """

    observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor


def empty_basis_rate_observations(
    document_offsets: torch.Tensor,
    critical_log_epsilon: torch.Tensor,
) -> PackedBasisRateObservations:
    """Construct the ordinary empty observation relation without a sentinel."""

    document_count = document_offsets.shape[0] - 1
    return PackedBasisRateObservations(
        observed=torch.zeros(
            document_count,
            dtype=torch.bool,
            device=critical_log_epsilon.device,
        ),
        sampled_log_epsilon=critical_log_epsilon.new_zeros(document_count),
    )


def _document_scalar_counts(rows: PackedBasisRows) -> torch.Tensor:
    document_count = rows.document_offsets.shape[0] - 1
    return rows.valid_counts.new_zeros(document_count).index_add(
        0,
        rows.document_ids,
        rows.valid_counts,
    )


def graph_field_fit_denominators(
    field: PackedBasisGraphField,
) -> torch.Tensor:
    """Return context-invariant full-document RVQ fit denominators."""

    documents, offsets = basis_graph_field_document_relation(field)
    source = field.values.detach().to(torch.float32)
    square_sums = source.new_zeros(offsets.shape[0] - 1).index_add(
        0,
        documents,
        source.square().sum(1),
    )
    scalar_counts = offsets.diff().to(torch.float32) * source.shape[1]
    return torch.maximum(square_sums, scalar_counts).clamp_min(1.0)


def task_basis_encoder_packet(
    documents,
    rate_observations: PackedBasisRateObservations,
) -> "BasisEncoderTensorPacket":
    """Apply the one production header/body packet construction."""

    intrinsic = intrinsic_refinement_field(documents.intrinsic_graph)
    realized = realized_refinement_field(
        documents.intrinsic_graph,
        documents.realized_graph,
    )
    _, edge_document_offsets = basis_graph_field_document_relation(intrinsic)
    document_count = documents.rows.document_offsets.shape[0] - 1
    complete_row_counts = documents.complete_rows.document_offsets.diff()
    edge_positions = torch.arange(
        intrinsic.values.shape[0],
        dtype=torch.int64,
        device=intrinsic.values.device,
    )
    edge_parents = intrinsic.index.parent_positions.index_select(
        0,
        intrinsic.field_node_positions,
    )
    return BasisEncoderTensorPacket(
        rows=documents.rows,
        complete_layout=explicit_basis_layout(
            documents.complete_rows,
            documents.coefficient_rms,
        ),
        metadata_img_values=documents.geometry.values,
        metadata_img_document_row_offsets=(
            documents.geometry.document_row_offsets
        ),
        intrinsic_sparsity=intrinsic,
        realized_sparsity=realized,
        rate_observations=rate_observations,
        cover_ownership=BasisPacketCoverOwnership(
            cover_counts=complete_row_counts.new_ones(document_count),
            original_complete_scalar_counts=_document_scalar_counts(
                documents.complete_rows
            ),
            original_selected_scalar_counts=_document_scalar_counts(
                documents.rows
            ),
            metadata_owned_row_positions=torch.arange(
                documents.geometry.values.shape[0],
                dtype=torch.int64,
                device=documents.geometry.values.device,
            ),
            metadata_owned_document_offsets=(
                documents.geometry.document_row_offsets
            ),
            complete_candidate_child_counts_by_node=(
                intrinsic.index.child_offsets.diff()
            ),
            edge_owned_field_positions=edge_positions,
            edge_owned_complete_positions=edge_positions,
            edge_owned_complete_sibling_ordinals=(
                edge_positions
                - intrinsic.index.child_offsets.index_select(
                    0,
                    edge_parents,
                )
            ),
            edge_owned_parent_node_positions=edge_parents,
            edge_owned_document_offsets=edge_document_offsets,
            original_complete_metadata_counts=(
                documents.geometry.document_row_offsets.diff()
            ),
            original_complete_edge_counts=edge_document_offsets.diff(),
            original_complete_intrinsic_field_fit_denominators=(
                graph_field_fit_denominators(intrinsic)
            ),
            original_complete_realized_field_fit_denominators=(
                graph_field_fit_denominators(realized)
            ),
            complete_row_namespace_size=(
                documents.complete_rows.values.shape[0]
            ),
            complete_node_namespace_size=(
                intrinsic.index.original_node_positions.shape[0]
            ),
            complete_edge_namespace_size=intrinsic.values.shape[0],
            requested_row_capacities=complete_row_counts,
            achieved_row_high_water=complete_row_counts,
        ),
    )


class BasisEncoderTensorPacket(NamedTuple):
    """Literal metadata-img prefix followed by compact coefficient rows.

    The shared encoder zero-extends ``values`` to H immediately before its
    ordinary coefficient projection.  The packet therefore does not make
    source storage scale with model hidden rank. ``complete_layout`` is the
    source-owned decoder-output and synthesis relation; it is never tokenized
    and is not another header span.
    """

    rows: PackedBasisRows
    complete_layout: PackedBasisLayout
    metadata_img_values: torch.Tensor
    metadata_img_document_row_offsets: torch.Tensor
    intrinsic_sparsity: PackedBasisGraphField
    realized_sparsity: PackedBasisGraphField
    rate_observations: PackedBasisRateObservations
    cover_ownership: BasisPacketCoverOwnership


def _leading_bases(sizes: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sum(sizes[:position]) for position in range(len(sizes)))


def _concatenate_offsets(
    offsets: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    counts = torch.cat(tuple(values.diff() for values in offsets))
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def _pad_columns(values: torch.Tensor, width: int) -> torch.Tensor:
    return torch.cat(
        (
            values,
            values.new_zeros(values.shape[0], width - values.shape[1]),
        ),
        dim=1,
    )


def _pack_basis_rows(
    rows: tuple[PackedBasisRows, ...],
    root_bases: tuple[int, ...],
    node_bases: tuple[int, ...],
    document_bases: tuple[int, ...],
    complete_row_bases: tuple[int, ...],
) -> PackedBasisRows:
    value_width = max(item.values.shape[1] for item in rows)
    address_width = max(item.addresses.shape[1] for item in rows)
    return PackedBasisRows(
        values=torch.cat(
            tuple(_pad_columns(item.values, value_width) for item in rows)
        ),
        addresses=torch.cat(
            tuple(
                _pad_columns(item.addresses, address_width) for item in rows
            )
        ),
        root_span_positions=torch.cat(
            tuple(
                item.root_span_positions + root_base
                for item, root_base in zip(rows, root_bases, strict=True)
            )
        ),
        refinement_stages=torch.cat(
            tuple(item.refinement_stages for item in rows)
        ),
        refinement_node_positions=torch.cat(
            tuple(
                item.refinement_node_positions + node_base
                for item, node_base in zip(rows, node_bases, strict=True)
            )
        ),
        complete_row_positions=torch.cat(
            tuple(
                item.complete_row_positions + complete_row_base
                for item, complete_row_base in zip(
                    rows,
                    complete_row_bases,
                    strict=True,
                )
            )
        ),
        valid_counts=torch.cat(tuple(item.valid_counts for item in rows)),
        document_ids=torch.cat(
            tuple(
                item.document_ids + document_base
                for item, document_base in zip(
                    rows,
                    document_bases,
                    strict=True,
                )
            )
        ),
        document_offsets=_concatenate_offsets(
            tuple(item.document_offsets for item in rows)
        ),
    )


def _pack_basis_layouts(
    layouts: tuple[PackedBasisLayout, ...],
    root_bases: tuple[int, ...],
    node_bases: tuple[int, ...],
    document_bases: tuple[int, ...],
    complete_row_bases: tuple[int, ...],
) -> PackedBasisLayout:
    address_width = max(item.addresses.shape[1] for item in layouts)
    return PackedBasisLayout(
        addresses=torch.cat(
            tuple(
                _pad_columns(item.addresses, address_width)
                for item in layouts
            )
        ),
        root_span_positions=torch.cat(
            tuple(
                item.root_span_positions + root_base
                for item, root_base in zip(layouts, root_bases, strict=True)
            )
        ),
        refinement_stages=torch.cat(
            tuple(item.refinement_stages for item in layouts)
        ),
        refinement_node_positions=torch.cat(
            tuple(
                item.refinement_node_positions + node_base
                for item, node_base in zip(layouts, node_bases, strict=True)
            )
        ),
        complete_row_positions=torch.cat(
            tuple(
                item.complete_row_positions + complete_row_base
                for item, complete_row_base in zip(
                    layouts,
                    complete_row_bases,
                    strict=True,
                )
            )
        ),
        valid_counts=torch.cat(tuple(item.valid_counts for item in layouts)),
        document_ids=torch.cat(
            tuple(
                item.document_ids + document_base
                for item, document_base in zip(
                    layouts,
                    document_bases,
                    strict=True,
                )
            )
        ),
        document_offsets=_concatenate_offsets(
            tuple(item.document_offsets for item in layouts)
        ),
        normalization_scales=torch.cat(
            tuple(item.normalization_scales for item in layouts)
        ),
    )


def _pack_graph_fields(
    fields: tuple[PackedBasisGraphField, ...],
    node_bases: tuple[int, ...],
    original_node_namespace_sizes: tuple[int, ...],
) -> PackedBasisGraphField:
    return PackedBasisGraphField(
        values=torch.cat(tuple(field.values for field in fields)),
        index=pack_product_refinement_indices(
            tuple(field.index for field in fields),
            original_node_namespace_sizes=original_node_namespace_sizes,
        ),
        field_node_positions=torch.cat(
            tuple(
                field.field_node_positions + node_base
                for field, node_base in zip(fields, node_bases, strict=True)
            )
        ),
    )


def _pack_cover_ownership(
    packets: tuple[BasisEncoderTensorPacket, ...],
    node_bases: tuple[int, ...],
) -> BasisPacketCoverOwnership:
    ownership = tuple(packet.cover_ownership for packet in packets)
    metadata_bases = _leading_bases(
        tuple(packet.metadata_img_values.shape[0] for packet in packets)
    )
    field_bases = _leading_bases(
        tuple(packet.intrinsic_sparsity.values.shape[0] for packet in packets)
    )
    complete_edge_bases = _leading_bases(
        tuple(item.complete_edge_namespace_size for item in ownership)
    )
    return BasisPacketCoverOwnership(
        cover_counts=torch.cat(tuple(item.cover_counts for item in ownership)),
        original_complete_scalar_counts=torch.cat(
            tuple(item.original_complete_scalar_counts for item in ownership)
        ),
        original_selected_scalar_counts=torch.cat(
            tuple(item.original_selected_scalar_counts for item in ownership)
        ),
        metadata_owned_row_positions=torch.cat(
            tuple(
                item.metadata_owned_row_positions + base
                for item, base in zip(ownership, metadata_bases, strict=True)
            )
        ),
        metadata_owned_document_offsets=_concatenate_offsets(
            tuple(item.metadata_owned_document_offsets for item in ownership)
        ),
        complete_candidate_child_counts_by_node=torch.cat(
            tuple(
                item.complete_candidate_child_counts_by_node
                for item in ownership
            )
        ),
        edge_owned_field_positions=torch.cat(
            tuple(
                item.edge_owned_field_positions + base
                for item, base in zip(ownership, field_bases, strict=True)
            )
        ),
        edge_owned_complete_positions=torch.cat(
            tuple(
                item.edge_owned_complete_positions + base
                for item, base in zip(
                    ownership,
                    complete_edge_bases,
                    strict=True,
                )
            )
        ),
        edge_owned_complete_sibling_ordinals=torch.cat(
            tuple(
                item.edge_owned_complete_sibling_ordinals
                for item in ownership
            )
        ),
        edge_owned_parent_node_positions=torch.cat(
            tuple(
                item.edge_owned_parent_node_positions + base
                for item, base in zip(ownership, node_bases, strict=True)
            )
        ),
        edge_owned_document_offsets=_concatenate_offsets(
            tuple(item.edge_owned_document_offsets for item in ownership)
        ),
        original_complete_metadata_counts=torch.cat(
            tuple(
                item.original_complete_metadata_counts for item in ownership
            )
        ),
        original_complete_edge_counts=torch.cat(
            tuple(item.original_complete_edge_counts for item in ownership)
        ),
        original_complete_intrinsic_field_fit_denominators=torch.cat(
            tuple(
                item.original_complete_intrinsic_field_fit_denominators
                for item in ownership
            )
        ),
        original_complete_realized_field_fit_denominators=torch.cat(
            tuple(
                item.original_complete_realized_field_fit_denominators
                for item in ownership
            )
        ),
        complete_row_namespace_size=sum(
            item.complete_row_namespace_size for item in ownership
        ),
        complete_node_namespace_size=sum(
            item.complete_node_namespace_size for item in ownership
        ),
        complete_edge_namespace_size=sum(
            item.complete_edge_namespace_size for item in ownership
        ),
        requested_row_capacities=torch.cat(
            tuple(item.requested_row_capacities for item in ownership)
        ),
        achieved_row_high_water=torch.cat(
            tuple(item.achieved_row_high_water for item in ownership)
        ),
    )


def _pack_rate_observations(
    packets: tuple[BasisEncoderTensorPacket, ...],
) -> PackedBasisRateObservations:
    return PackedBasisRateObservations(
        observed=torch.cat(
            tuple(packet.rate_observations.observed for packet in packets)
        ),
        sampled_log_epsilon=torch.cat(
            tuple(
                packet.rate_observations.sampled_log_epsilon
                for packet in packets
            )
        ),
    )


def pack_basis_encoder_packets(
    packets: tuple[BasisEncoderTensorPacket, ...],
) -> BasisEncoderTensorPacket:
    """Concatenate independently sampled source documents as one ragged batch."""

    indices = tuple(packet.intrinsic_sparsity.index for packet in packets)
    root_sizes = tuple(
        index.root_spans.source_root_ordinals.shape[0] for index in indices
    )
    node_sizes = tuple(index.node_stages.shape[0] for index in indices)
    document_sizes = tuple(
        packet.rows.document_offsets.shape[0] - 1 for packet in packets
    )
    root_bases = _leading_bases(root_sizes)
    node_bases = _leading_bases(node_sizes)
    original_node_namespace_sizes = tuple(
        packet.cover_ownership.complete_node_namespace_size
        for packet in packets
    )
    document_bases = _leading_bases(document_sizes)
    complete_row_bases = _leading_bases(
        tuple(
            packet.cover_ownership.complete_row_namespace_size
            for packet in packets
        )
    )
    return BasisEncoderTensorPacket(
        rows=_pack_basis_rows(
            tuple(packet.rows for packet in packets),
            root_bases,
            node_bases,
            document_bases,
            complete_row_bases,
        ),
        complete_layout=_pack_basis_layouts(
            tuple(packet.complete_layout for packet in packets),
            root_bases,
            node_bases,
            document_bases,
            complete_row_bases,
        ),
        metadata_img_values=torch.cat(
            tuple(packet.metadata_img_values for packet in packets)
        ),
        metadata_img_document_row_offsets=_concatenate_offsets(
            tuple(
                packet.metadata_img_document_row_offsets for packet in packets
            )
        ),
        intrinsic_sparsity=_pack_graph_fields(
            tuple(packet.intrinsic_sparsity for packet in packets),
            node_bases,
            original_node_namespace_sizes,
        ),
        realized_sparsity=_pack_graph_fields(
            tuple(packet.realized_sparsity for packet in packets),
            node_bases,
            original_node_namespace_sizes,
        ),
        rate_observations=_pack_rate_observations(
            packets,
        ),
        cover_ownership=_pack_cover_ownership(packets, node_bases),
    )


def _slice_packed_basis_rows(
    rows: PackedBasisRows,
    packets: tuple[BasisEncoderTensorPacket, ...],
    layouts: tuple[PackedBasisLayout, ...],
    member_ordinal: int,
) -> PackedBasisRows:
    """Restore values onto one explicitly selected source row authority."""

    packet = packets[member_ordinal]
    layout = layouts[member_ordinal]
    row_sizes = tuple(item.addresses.shape[0] for item in layouts)
    row_begin = _leading_bases(row_sizes)[member_ordinal]
    row_end = row_begin + row_sizes[member_ordinal]
    summary_positions = packet.metadata_img_document_row_offsets[:-1]
    address_column_counts = packet.metadata_img_values[
        summary_positions,
        geometry_schema.SUMMARY_ADDRESS_COLUMN_COUNT_COLUMN,
    ]
    value_width = packet.rows.values.shape[1]
    address_width = int(address_column_counts.max().to("cpu"))
    return PackedBasisRows(
        values=rows.values[row_begin:row_end, :value_width],
        addresses=layout.addresses[:, :address_width],
        root_span_positions=layout.root_span_positions,
        refinement_stages=layout.refinement_stages,
        refinement_node_positions=layout.refinement_node_positions,
        complete_row_positions=layout.complete_row_positions,
        valid_counts=layout.valid_counts,
        document_ids=layout.document_ids,
        document_offsets=layout.document_offsets,
    )


def slice_complete_packed_basis_rows(
    rows: PackedBasisRows,
    packets: tuple[BasisEncoderTensorPacket, ...],
    member_ordinal: int,
) -> PackedBasisRows:
    """Split complete decoder output by each packet's complete layout."""

    return _slice_packed_basis_rows(
        rows,
        packets,
        tuple(packet.complete_layout for packet in packets),
        member_ordinal,
    )


def slice_selected_packed_basis_rows(
    rows: PackedBasisRows,
    packets: tuple[BasisEncoderTensorPacket, ...],
    member_ordinal: int,
) -> PackedBasisRows:
    """Split the selected production-autoembedding diagnostic."""

    return _slice_packed_basis_rows(
        rows,
        packets,
        tuple(
            explicit_basis_layout(
                packet.rows,
                packet.complete_layout.normalization_scales,
            )
            for packet in packets
        ),
        member_ordinal,
    )


__all__ = [
    "BasisEncoderTensorPacket",
    "BasisPacketCoverOwnership",
    "PackedBasisRateObservations",
    "empty_basis_rate_observations",
    "explicit_basis_layout",
    "graph_field_fit_denominators",
    "pack_basis_encoder_packets",
    "slice_complete_packed_basis_rows",
    "slice_selected_packed_basis_rows",
    "task_basis_encoder_packet",
]
