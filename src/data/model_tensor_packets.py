"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch

from .basis_refinement_graph import (
    intrinsic_refinement_field,
    realized_refinement_field,
)
from .basis_rows import (
    PackedBasisGraphField,
    PackedBasisLayout,
    PackedBasisRows,
    coefficient_row_projection_family_ids,
    select_basis_layout_rows,
)
from .coefficient_population_preconditioning import (
    PackedCoefficientPopulationSigma,
    PackedCoefficientPreconditioning,
)
from .product_refinement import pack_product_refinement_indices


def _leading_bases(sizes: tuple[int, ...]) -> tuple[int, ...]:
    bases = []
    total = 0
    for size in sizes:
        bases.append(total)
        total += size
    return tuple(bases)


def _concatenate_offsets(
    relations: tuple[torch.Tensor, ...],
    relation_sizes: tuple[int, ...],
) -> torch.Tensor:
    bases = _leading_bases(relation_sizes)
    return torch.cat(
        (relations[0][:1],)
        + tuple(
            offsets[1:] + base
            for offsets, base in zip(relations, bases, strict=True)
        )
    )


def _right_zero_extend(
    values: torch.Tensor,
    column_count: int,
) -> torch.Tensor:
    extended = values.new_zeros(values.shape[0], column_count)
    extended[:, : values.shape[1]] = values
    return extended


def _pack_basis_rows(
    relations: tuple[PackedBasisRows, ...],
    root_bases: tuple[int, ...],
    node_bases: tuple[int, ...],
    complete_row_bases: tuple[int, ...],
    document_bases: tuple[int, ...],
) -> PackedBasisRows:
    value_width = max(relation.values.shape[1] for relation in relations)
    address_width = max(relation.addresses.shape[1] for relation in relations)
    row_sizes = tuple(relation.values.shape[0] for relation in relations)
    return PackedBasisRows(
        values=torch.cat(
            tuple(
                _right_zero_extend(relation.values, value_width)
                for relation in relations
            )
        ),
        addresses=torch.cat(
            tuple(
                _right_zero_extend(relation.addresses, address_width)
                for relation in relations
            )
        ),
        root_span_positions=torch.cat(
            tuple(
                relation.root_span_positions + root_base
                for relation, root_base in zip(
                    relations,
                    root_bases,
                    strict=True,
                )
            )
        ),
        refinement_stages=torch.cat(
            tuple(relation.refinement_stages for relation in relations)
        ),
        refinement_node_positions=torch.cat(
            tuple(
                relation.refinement_node_positions + node_base
                for relation, node_base in zip(
                    relations,
                    node_bases,
                    strict=True,
                )
            )
        ),
        complete_row_positions=torch.cat(
            tuple(
                relation.complete_row_positions + complete_row_base
                for relation, complete_row_base in zip(
                    relations,
                    complete_row_bases,
                    strict=True,
                )
            )
        ),
        valid_counts=torch.cat(
            tuple(relation.valid_counts for relation in relations)
        ),
        document_ids=torch.cat(
            tuple(
                relation.document_ids + document_base
                for relation, document_base in zip(
                    relations,
                    document_bases,
                    strict=True,
                )
            )
        ),
        document_offsets=_concatenate_offsets(
            tuple(relation.document_offsets for relation in relations),
            row_sizes,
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
        PackedCoefficientPopulationSigma(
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
        _leading_bases(population_sizes),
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
    address_width = max(layout.addresses.shape[1] for layout in layouts)
    row_sizes = tuple(layout.addresses.shape[0] for layout in layouts)
    return PackedBasisLayout(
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
            tuple(
                layout.complete_row_positions + complete_row_base
                for layout, complete_row_base in zip(
                    layouts,
                    complete_row_bases,
                    strict=True,
                )
            )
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
        document_offsets=_concatenate_offsets(
            tuple(layout.document_offsets for layout in layouts),
            row_sizes,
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


def _pack_graph_fields(
    fields: tuple[PackedBasisGraphField, ...],
    original_node_namespace_sizes: tuple[int, ...],
    original_coefficient_namespace_sizes: tuple[int, ...],
) -> PackedBasisGraphField:
    node_bases = _leading_bases(
        tuple(field.index.node_stages.shape[0] for field in fields)
    )
    return PackedBasisGraphField(
        values=torch.cat(tuple(field.values for field in fields)),
        index=pack_product_refinement_indices(
            tuple(field.index for field in fields),
            original_node_namespace_sizes=original_node_namespace_sizes,
            original_coefficient_namespace_sizes=(
                original_coefficient_namespace_sizes
            ),
        ),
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
    rows: PackedBasisRows,
    population_sigma_positions: torch.Tensor,
    population_sigma: PackedCoefficientPopulationSigma,
) -> PackedBasisLayout:
    """Bind source rows to shared graph-stage and population operands."""

    return PackedBasisLayout(
        addresses=rows.addresses,
        root_span_positions=rows.root_span_positions,
        refinement_stages=rows.refinement_stages,
        refinement_node_positions=rows.refinement_node_positions,
        complete_row_positions=rows.complete_row_positions,
        valid_counts=rows.valid_counts,
        document_ids=rows.document_ids,
        document_offsets=rows.document_offsets,
        projection_family_ids=coefficient_row_projection_family_ids(rows),
        population_sigma_positions=population_sigma_positions,
        population_sigma=population_sigma,
    )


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


def task_basis_encoder_packet(
    documents,
    rate_observations: PackedBasisRateObservations,
    coefficient_preconditioning: PackedCoefficientPreconditioning,
) -> "BasisEncoderTensorPacket":
    """Apply graph-stage projection scatter in the one packet construction."""

    rows = documents.rows._replace(
        refinement_node_positions=(
            documents.realized_graph.index.original_node_positions.index_select(
                0,
                documents.rows.refinement_node_positions,
            )
        )
    )
    intrinsic = intrinsic_refinement_field(documents.intrinsic_graph)
    realized = realized_refinement_field(
        documents.intrinsic_graph,
        documents.realized_graph,
    )
    complete_layout = _complete_basis_layout(
        documents.complete_rows,
        coefficient_preconditioning.complete_row_sigma_positions,
        coefficient_preconditioning.population,
    )
    return BasisEncoderTensorPacket(
        rows=rows,
        content_layout=select_basis_layout_rows(
            complete_layout,
            rows,
        ),
        complete_layout=complete_layout,
        metadata_img_values=documents.geometry.values,
        metadata_img_document_row_offsets=(
            documents.geometry.document_row_offsets
        ),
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
    metadata_img_values: torch.Tensor
    metadata_img_document_row_offsets: torch.Tensor
    intrinsic_sparsity: PackedBasisGraphField
    realized_sparsity: PackedBasisGraphField
    rate_observations: PackedBasisRateObservations


class PackedBasisAutoencoding(NamedTuple):
    """One or more ragged documents at the shared autoencoding boundary."""

    complete_rows: PackedBasisRows
    encoder: BasisEncoderTensorPacket


def pack_basis_autoencoding_packets(
    relations: tuple[PackedBasisAutoencoding, ...],
) -> PackedBasisAutoencoding:
    """Compose independently prepared document relations without reanalysis.

    Source-owned preparation may use different runtime coefficient widths and
    address ranks. Physical columns are zero-extended only to the pack high
    water while ``valid_counts`` and geometry retain literal semantics.  Every
    root, node, complete-row, population, and document foreign key is rebased
    with the relation it names before the shared model sees the documents.
    """

    complete_rows = tuple(relation.complete_rows for relation in relations)
    packets = tuple(relation.encoder for relation in relations)
    intrinsic_fields = tuple(packet.intrinsic_sparsity for packet in packets)
    realized_fields = tuple(packet.realized_sparsity for packet in packets)
    root_sizes = tuple(
        field.index.root_spans.source_root_ordinals.shape[0]
        for field in intrinsic_fields
    )
    original_node_namespace_sizes = tuple(
        field.index.node_stages.shape[0] for field in intrinsic_fields
    )
    complete_row_sizes = tuple(rows.values.shape[0] for rows in complete_rows)
    document_sizes = tuple(
        rows.document_offsets.shape[0] - 1 for rows in complete_rows
    )
    root_bases = _leading_bases(root_sizes)
    node_bases = _leading_bases(original_node_namespace_sizes)
    complete_row_bases = _leading_bases(complete_row_sizes)
    document_bases = _leading_bases(document_sizes)
    complete_layouts = tuple(packet.complete_layout for packet in packets)
    population, population_bases = _pack_population_sigma(complete_layouts)
    metadata_width = max(
        packet.metadata_img_values.shape[1] for packet in packets
    )
    metadata_sizes = tuple(
        packet.metadata_img_values.shape[0] for packet in packets
    )
    packed_complete_rows = _pack_basis_rows(
        complete_rows,
        root_bases,
        node_bases,
        complete_row_bases,
        document_bases,
    )
    packed_rows = _pack_basis_rows(
        tuple(packet.rows for packet in packets),
        root_bases,
        node_bases,
        complete_row_bases,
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
    return PackedBasisAutoencoding(
        complete_rows=packed_complete_rows,
        encoder=BasisEncoderTensorPacket(
            rows=packed_rows,
            content_layout=select_basis_layout_rows(
                packed_complete_layout,
                packed_rows,
            ),
            complete_layout=packed_complete_layout,
            metadata_img_values=torch.cat(
                tuple(
                    _right_zero_extend(
                        packet.metadata_img_values,
                        metadata_width,
                    )
                    for packet in packets
                )
            ),
            metadata_img_document_row_offsets=_concatenate_offsets(
                tuple(
                    packet.metadata_img_document_row_offsets
                    for packet in packets
                ),
                metadata_sizes,
            ),
            intrinsic_sparsity=_pack_graph_fields(
                intrinsic_fields,
                original_node_namespace_sizes,
                complete_row_sizes,
            ),
            realized_sparsity=_pack_graph_fields(
                realized_fields,
                original_node_namespace_sizes,
                complete_row_sizes,
            ),
            rate_observations=PackedBasisRateObservations(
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
        ),
    )


__all__ = [
    "BasisEncoderTensorPacket",
    "PackedBasisAutoencoding",
    "PackedBasisRateObservations",
    "empty_basis_rate_observations",
    "pack_basis_autoencoding_packets",
    "task_basis_encoder_packet",
]
