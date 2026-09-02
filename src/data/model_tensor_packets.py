"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from .basis_refinement_graph import (
    intrinsic_refinement_field,
    realized_refinement_field,
)
from .basis_rows import (
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisGraphField,
    PackedBasisLayout,
    PackedBasisRowLayout,
    PackedBasisRateObservations,
    PackedBasisRows,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    select_basis_layout_rows,
)
from .document_lowering import (
    CompleteTaskBasisDocuments,
    SelectedTaskBasisDocuments,
)
from .coefficient_population_preconditioning import (
    PackedCoefficientPopulationSigma,
    PackedCoefficientPreconditioning,
)
from .product_refinement import (
    concatenate_offsets,
    leading_bases,
    pack_product_refinement_indices,
    ProductRefinementIndex,
)


def _right_zero_extend(
    values: torch.Tensor,
    column_count: int,
) -> torch.Tensor:
    extended = values.new_zeros(values.shape[0], column_count)
    extended[:, : values.shape[1]] = values
    return extended


def _pack_basis_row_layouts(
    layouts: tuple[PackedBasisRowLayout, ...],
    root_bases: tuple[int, ...],
    node_bases: tuple[int, ...],
    document_bases: tuple[int, ...],
) -> PackedBasisRowLayout:
    """Pack and rebase the one value-free coefficient-row relation."""

    address_width = max(layout.addresses.shape[1] for layout in layouts)
    return layouts[0]._replace(
        addresses=torch.cat(
            tuple(
                _right_zero_extend(layout.addresses, address_width)
                for layout in layouts
            )
        ),
        root_span_positions=torch.cat(
            tuple(
                layout.root_span_positions + root_base
                for layout, root_base in zip(
                    layouts,
                    root_bases,
                    strict=True,
                )
            )
        ),
        refinement_stages=torch.cat(
            tuple(layout.refinement_stages for layout in layouts)
        ),
        refinement_node_positions=torch.cat(
            tuple(
                layout.refinement_node_positions + node_base
                for layout, node_base in zip(
                    layouts,
                    node_bases,
                    strict=True,
                )
            )
        ),
        complete_row_positions=torch.cat(
            tuple(layout.complete_row_positions for layout in layouts)
        ),
        valid_counts=torch.cat(
            tuple(layout.valid_counts for layout in layouts)
        ),
        document_ids=torch.cat(
            tuple(
                layout.document_ids + document_base
                for layout, document_base in zip(
                    layouts,
                    document_bases,
                    strict=True,
                )
            )
        ),
        document_offsets=concatenate_offsets(
            tuple(layout.document_offsets for layout in layouts)
        ),
    )


def _pack_basis_rows(
    relations: tuple[PackedBasisRows, ...],
    root_bases: tuple[int, ...],
    node_bases: tuple[int, ...],
    document_bases: tuple[int, ...],
) -> PackedBasisRows:
    value_width = max(relation.values.shape[1] for relation in relations)
    return relations[0]._replace(
        values=torch.cat(
            tuple(
                _right_zero_extend(relation.values, value_width)
                for relation in relations
            )
        ),
        layout=_pack_basis_row_layouts(
            tuple(relation.layout for relation in relations),
            root_bases,
            node_bases,
            document_bases,
        ),
    )


def _pack_population_sigma(
    layouts: tuple[PackedBasisLayout, ...],
) -> tuple[PackedCoefficientPopulationSigma, tuple[int, ...]]:
    populations = tuple(layout.population_sigma for layout in layouts)
    population_sizes = tuple(
        population.population_root_mean_squares.shape[0]
        for population in populations
    )
    return (
        populations[0]._replace(
            statistical_class_ids=torch.cat(
                tuple(
                    population.statistical_class_ids
                    for population in populations
                )
            ),
            resolution_band_ids=torch.cat(
                tuple(
                    population.resolution_band_ids
                    for population in populations
                )
            ),
            population_root_mean_squares=torch.cat(
                tuple(
                    population.population_root_mean_squares
                    for population in populations
                )
            ),
        ),
        leading_bases(population_sizes),
    )


def _pack_basis_layouts(
    layouts: tuple[PackedBasisLayout, ...],
    root_bases: tuple[int, ...],
    node_bases: tuple[int, ...],
    complete_row_bases: tuple[int, ...],
    document_bases: tuple[int, ...],
    population: PackedCoefficientPopulationSigma,
    population_bases: tuple[int, ...],
) -> PackedBasisLayout:
    return layouts[0]._replace(
        rows=_pack_basis_row_layouts(
            tuple(layout.rows for layout in layouts),
            root_bases,
            node_bases,
            document_bases,
        ),
        complete_row_storage_positions=torch.cat(
            tuple(
                layout.complete_row_storage_positions + complete_row_base
                for layout, complete_row_base in zip(
                    layouts,
                    complete_row_bases,
                    strict=True,
                )
            )
        ),
        projection_family_ids=torch.cat(
            tuple(layout.projection_family_ids for layout in layouts)
        ),
        population_sigma_positions=torch.cat(
            tuple(
                layout.population_sigma_positions + population_base
                for layout, population_base in zip(
                    layouts,
                    population_bases,
                    strict=True,
                )
            )
        ),
        population_sigma=population,
    )


def _pack_graph_field_values(
    fields: tuple[PackedBasisGraphField, ...],
    packed_index: ProductRefinementIndex,
    node_bases: tuple[int, ...],
) -> PackedBasisGraphField:
    """Pack one scalar column on an already-packed shared graph index."""

    return fields[0]._replace(
        values=torch.cat(tuple(field.values for field in fields)),
        index=packed_index,
        field_node_positions=torch.cat(
            tuple(
                field.field_node_positions + node_base
                for field, node_base in zip(
                    fields,
                    node_bases,
                    strict=True,
                )
            )
        ),
    )


def _complete_basis_layout(
    rows: PackedBasisRowLayout,
    coefficient_preconditioning: PackedCoefficientPreconditioning,
) -> PackedBasisLayout:
    """Bind source rows to shared graph-stage and population operands."""

    return PackedBasisLayout(
        rows=rows,
        complete_row_storage_positions=torch.arange(
            rows.addresses.shape[0],
            dtype=torch.int64,
            device=rows.addresses.device,
        ),
        projection_family_ids=torch.where(
            rows.refinement_stages.eq(0),
            rows.refinement_stages.new_full(
                rows.refinement_stages.shape,
                COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
            ),
            rows.refinement_stages.new_full(
                rows.refinement_stages.shape,
                REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
            ),
        ),
        population_sigma_positions=(
            coefficient_preconditioning.complete_row_sigma_positions
        ),
        population_sigma=coefficient_preconditioning.population,
    )


def task_basis_encoder_packet(
    documents: SelectedTaskBasisDocuments,
    complete: CompleteTaskBasisDocuments,
    rate_observations: PackedBasisRateObservations,
    coefficient_preconditioning: PackedCoefficientPreconditioning,
) -> "BasisEncoderTensorPacket":
    """Apply graph-stage projection scatter in the one packet construction."""

    rows = documents.rows._replace(
        layout=documents.rows.layout._replace(
            refinement_node_positions=(
                documents.realized_topology.index.original_node_positions.index_select(
                    0,
                    documents.rows.layout.refinement_node_positions,
                )
            )
        ),
    )
    complete_topology = complete.layout.topology
    intrinsic = intrinsic_refinement_field(
        complete_topology,
        complete.intrinsic_critical_epsilon,
    )
    realized = realized_refinement_field(
        complete_topology,
        documents.realized_topology,
    )
    complete_layout = _complete_basis_layout(
        complete.layout.prepared.rows,
        coefficient_preconditioning,
    )
    return BasisEncoderTensorPacket(
        rows=rows,
        content_layout=select_basis_layout_rows(
            complete_layout,
            rows,
        ),
        complete_layout=complete_layout,
        metadata_img=documents.geometry,
        intrinsic_sparsity=intrinsic,
        realized_sparsity=realized,
        rate_observations=rate_observations,
    )


class BasisEncoderTensorPacket(NamedTuple):
    """Literal metadata-img prefix followed by compact coefficient rows.

    The shared encoder zero-extends ``values`` to H immediately before its
    ordinary coefficient projection.  The packet therefore does not make
    source storage scale with model hidden rank. ``content_layout`` and
    ``complete_layout`` are selections of one source-owned complete relation:
    the former aligns encoder rows and the latter aligns decoder-output and
    synthesis rows.  Both reuse one compact population-sigma relation.  They
    are never tokenized and are not another header span.
    """

    rows: PackedBasisRows
    content_layout: PackedBasisLayout
    complete_layout: PackedBasisLayout
    metadata_img: PackedIntegerDescriptorRows
    intrinsic_sparsity: PackedBasisGraphField
    realized_sparsity: PackedBasisGraphField
    rate_observations: PackedBasisRateObservations


class BasisAutoembeddingTensorPacket(NamedTuple):
    """Selected coefficient rows sufficient for production affine replay.

    Standalone autoembedding applies the encoder's actual coefficient-row
    embedding and decoder's actual coefficient-row unembedding to the
    realized rows.  It therefore retains their enriched content layout, but
    no complete layout, graph field, metadata image, or lazy source route.
    """

    rows: PackedBasisRows
    content_layout: PackedBasisLayout


class PackedBasisCompleteRowRoute(NamedTuple):
    """Packing-owned map from packed complete rows to source-local rows."""

    source_complete_row_offsets: torch.Tensor


class PackedBasisEncoderPackets(NamedTuple):
    """One packed encoder packet and its complete-row source route."""

    encoder: BasisEncoderTensorPacket
    complete_row_route: PackedBasisCompleteRowRoute


def _selected_namespace_size(positions: torch.Tensor) -> int:
    """Return the compact extent covering one selected foreign-key column."""

    match positions.shape[0]:
        case 0:
            return 0
        case _:
            return int(positions.max().to(device="cpu")) + 1


def pack_basis_autoembedding_packets(
    packets: tuple[BasisAutoembeddingTensorPacket, ...],
) -> BasisAutoembeddingTensorPacket:
    """Pack selected affine-replay operands without complete authorities.

    Root, node, complete-row, document, and population namespaces are rebased
    exactly as for ordinary encoder packets.  Their compact extents derive
    only from the selected foreign keys; this operation neither reconstructs
    nor retains any complete layout, graph field, metadata image, or source
    route.
    """

    match packets:
        case (packet,):
            return packet
        case (_first, *_rest):
            pass
        case ():
            raise ValueError("at least one autoembedding packet is required")

    layouts = tuple(packet.content_layout for packet in packets)
    root_bases = leading_bases(tuple(
        _selected_namespace_size(layout.rows.root_span_positions)
        for layout in layouts
    ))
    node_bases = leading_bases(tuple(
        _selected_namespace_size(layout.rows.refinement_node_positions)
        for layout in layouts
    ))
    complete_row_bases = leading_bases(tuple(
        _selected_namespace_size(layout.complete_row_storage_positions)
        for layout in layouts
    ))
    document_bases = leading_bases(tuple(
        layout.rows.document_offsets.shape[0] - 1 for layout in layouts
    ))
    population, population_bases = _pack_population_sigma(layouts)
    rows = _pack_basis_rows(
        tuple(packet.rows for packet in packets),
        root_bases,
        node_bases,
        document_bases,
    )
    return BasisAutoembeddingTensorPacket(
        rows=rows,
        content_layout=_pack_basis_layouts(
            layouts,
            root_bases,
            node_bases,
            complete_row_bases,
            document_bases,
            population,
            population_bases,
        ),
    )


def task_basis_autoembedding_packet(
    rows: PackedBasisRows,
    coefficient_preconditioning: PackedCoefficientPreconditioning,
) -> BasisAutoembeddingTensorPacket:
    """Bind selected rows directly to the production affine operands."""

    return BasisAutoembeddingTensorPacket(
        rows=rows,
        content_layout=_complete_basis_layout(
            rows.layout,
            coefficient_preconditioning,
        ),
    )


def pack_basis_encoder_packets(
    packets: tuple[BasisEncoderTensorPacket, ...],
) -> PackedBasisEncoderPackets:
    """Compose independently prepared document relations without reanalysis.

    Source-owned preparation may use different runtime coefficient widths and
    address ranks. Physical columns are zero-extended only to the pack high
    water while ``valid_counts`` and geometry retain literal semantics. Root,
    node, population, and document storage keys are rebased with the
    relation they name before the shared model sees the documents. The
    source-authored complete-row ordinal stays unchanged and document-local;
    ``complete_row_storage_positions`` carries the distinct packed namespace.
    """

    match packets:
        case (packet,):
            complete_row_count = packet.complete_layout.rows.addresses.shape[0]
            return PackedBasisEncoderPackets(
                encoder=packet,
                complete_row_route=PackedBasisCompleteRowRoute(
                    source_complete_row_offsets=torch.as_tensor(
                        (0, complete_row_count),
                        dtype=torch.int64,
                        device=packet.complete_layout.rows.addresses.device,
                    ),
                ),
            )
        case _:
            pass

    complete_layouts = tuple(packet.complete_layout for packet in packets)
    intrinsic_fields = tuple(packet.intrinsic_sparsity for packet in packets)
    realized_fields = tuple(packet.realized_sparsity for packet in packets)
    root_sizes = tuple(
        field.index.root_spans.source_root_ordinals.shape[0]
        for field in intrinsic_fields
    )
    original_node_namespace_sizes = tuple(
        field.index.node_stages.shape[0] for field in intrinsic_fields
    )
    complete_row_sizes = tuple(
        layout.rows.addresses.shape[0] for layout in complete_layouts
    )
    document_sizes = tuple(
        layout.rows.document_offsets.shape[0] - 1
        for layout in complete_layouts
    )
    root_bases = leading_bases(root_sizes)
    node_bases = leading_bases(original_node_namespace_sizes)
    complete_row_bases = leading_bases(complete_row_sizes)
    document_bases = leading_bases(document_sizes)
    population, population_bases = _pack_population_sigma(complete_layouts)
    metadata_width = max(
        packet.metadata_img.values.shape[1] for packet in packets
    )
    packed_rows = _pack_basis_rows(
        tuple(packet.rows for packet in packets),
        root_bases,
        node_bases,
        document_bases,
    )
    packed_complete_layout = _pack_basis_layouts(
        complete_layouts,
        root_bases,
        node_bases,
        complete_row_bases,
        document_bases,
        population,
        population_bases,
    )
    packed_refinement_index = pack_product_refinement_indices(
        tuple(field.index for field in intrinsic_fields),
        original_node_namespace_sizes=original_node_namespace_sizes,
        original_coefficient_namespace_sizes=complete_row_sizes,
    )
    encoder = packets[0]._replace(
        rows=packed_rows,
        content_layout=select_basis_layout_rows(
            packed_complete_layout,
            packed_rows,
        ),
        complete_layout=packed_complete_layout,
        metadata_img=packets[0].metadata_img._replace(
            values=torch.cat(
                tuple(
                    _right_zero_extend(
                        packet.metadata_img.values,
                        metadata_width,
                    )
                    for packet in packets
                )
            ),
            document_row_offsets=concatenate_offsets(
                tuple(
                    packet.metadata_img.document_row_offsets
                    for packet in packets
                )
            ),
        ),
        intrinsic_sparsity=_pack_graph_field_values(
            intrinsic_fields,
            packed_refinement_index,
            node_bases,
        ),
        realized_sparsity=_pack_graph_field_values(
            realized_fields,
            packed_refinement_index,
            node_bases,
        ),
        rate_observations=packets[0].rate_observations._replace(
            observed=torch.cat(
                tuple(
                    packet.rate_observations.observed
                    for packet in packets
                )
            ),
            sampled_log_epsilon=torch.cat(
                tuple(
                    packet.rate_observations.sampled_log_epsilon
                    for packet in packets
                )
            ),
        ),
    )
    return PackedBasisEncoderPackets(
        encoder=encoder,
        complete_row_route=PackedBasisCompleteRowRoute(
            source_complete_row_offsets=torch.as_tensor(
                (*complete_row_bases, sum(complete_row_sizes)),
                dtype=torch.int64,
                device=encoder.complete_layout.rows.addresses.device,
            ),
        ),
    )


__all__ = [
    "BasisAutoembeddingTensorPacket",
    "BasisEncoderTensorPacket",
    "PackedBasisCompleteRowRoute",
    "PackedBasisEncoderPackets",
    "PackedBasisRateObservations",
    "pack_basis_autoembedding_packets",
    "pack_basis_encoder_packets",
    "task_basis_autoembedding_packet",
    "task_basis_encoder_packet",
]
