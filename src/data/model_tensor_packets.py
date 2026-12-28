"""Tensor-only public packets crossing the spectral codec boundary."""

from collections.abc import Mapping
from importlib.util import find_spec
from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

_with_triton = find_spec("triton") is not None
if _with_triton:
    import triton
    import triton.language as tl

from .basis_refinement_graph import (
    intrinsic_refinement_field,
    realized_refinement_field,
)
from .basis_rows import (
    BasisCompleteRowMembershipIndex,
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisGraphField,
    PackedBasisLayout,
    PackedBasisRowLayout,
    PackedBasisRateObservations,
    PackedBasisRows,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    coefficient_row_document_scalar_counts,
    grouped_sum,
    index_basis_complete_row_members,
    live_scalar_mask,
    pack_basis_row_layouts,
    right_zero_extend,
    select_basis_layout_rows,
)
from .document_lowering import (
    CompleteTaskBasisDocuments,
    SelectedTaskBasisDocuments,
)
from .coefficient_population_preconditioning import (
    PackedCoefficientPopulationSigma,
    PackedCoefficientPreconditioning,
    coefficient_population_sigmas,
    restore_coefficient_values,
)
from .product_refinement import (
    concatenate_offsets,
    leading_bases,
)
from .epsilon_ztc_estimator_relation import (
    PreparedEpsilonZTCRelation,
    prepare_epsilon_ztc_relation,
    pack_epsilon_ztc_relations,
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
                right_zero_extend(relation.values, value_width)
                for relation in relations
            )
        ),
        layout=pack_basis_row_layouts(
            tuple(relation.layout for relation in relations),
            root_bases,
            node_bases,
            document_bases,
        ),
    )


def _pack_population_sigma(
    populations: tuple[PackedCoefficientPopulationSigma, ...],
) -> tuple[PackedCoefficientPopulationSigma, tuple[int, ...]]:
    if len(populations) == 1:
        return populations[0], (0,)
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
    rows: PackedBasisRowLayout,
    complete_row_bases: tuple[int, ...],
    population: PackedCoefficientPopulationSigma,
    population_bases: tuple[int, ...],
) -> PackedBasisLayout:
    """Attach enriched columns to an already packed row relation once."""

    return layouts[0]._replace(
        rows=rows,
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
) -> PackedBasisGraphField:
    """Pack the causal field sequence without copying its source graph."""

    return fields[0]._replace(
        values=torch.cat(tuple(field.values for field in fields)),
        document_offsets=concatenate_offsets(tuple(field.document_offsets for field in fields)),
    )


def task_basis_coefficient_layout(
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
        projection_family_ids=_basis_stage_projection_family_ids(
            rows.refinement_stages
        ),
        population_sigma_positions=(
            coefficient_preconditioning.complete_row_sigma_positions
        ),
        population_sigma=coefficient_preconditioning.population,
    )


if _with_triton:
    @triton.jit
    def _basis_stage_projection_family_id_tl(stage, COARSE: tl.constexpr, REFINED: tl.constexpr):
        return tl.where(stage == 0, COARSE, REFINED)


    @triton.jit
    def _basis_stage_projection_kernel(stages, output, count, COARSE: tl.constexpr, REFINED: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = row < count
        tl.store(output + row, _basis_stage_projection_family_id_tl(tl.load(stages + row, live, other=0), COARSE, REFINED), live)


def _basis_stage_projection_family_ids(refinement_stages: torch.Tensor) -> torch.Tensor:
    if not _with_triton or refinement_stages.device.type != "cuda":
        return torch.where(
            refinement_stages == 0,
            refinement_stages.new_full((), COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID),
            refinement_stages.new_full((), REFINED_BASIS_ROW_PROJECTION_FAMILY_ID),
        )
    output = torch.empty_like(refinement_stages)
    if output.numel():
        _basis_stage_projection_kernel[(triton.cdiv(output.numel(), 256),)](
            refinement_stages, output, output.numel(),
            COARSE=COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
            REFINED=REFINED_BASIS_ROW_PROJECTION_FAMILY_ID, BLOCK=256,
        )
    return output


def task_basis_encoder_packet(
    documents: SelectedTaskBasisDocuments,
    complete: CompleteTaskBasisDocuments,
    rate_observations: PackedBasisRateObservations,
    coefficient_layout: PackedBasisLayout,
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
        intrinsic.document_offsets,
    )
    epsilon_ztc = prepare_epsilon_ztc_relation(
        complete_topology.index, rows, intrinsic, realized, rate_observations,
    )
    candidates = epsilon_ztc.sequence.candidates
    intrinsic, realized = (
        field._replace(
            values=field.values.index_select(0, candidates.edge_positions),
            document_offsets=candidates.document_offsets,
        )
        for field in (intrinsic, realized)
    )
    return BasisEncoderTensorPacket(
        rows=rows,
        content_layout=select_basis_layout_rows(
            coefficient_layout,
            rows,
        ),
        complete_row_count=coefficient_layout.rows.addresses.shape[0],
        root_count=complete_topology.index.root_spans.source_root_ordinals.shape[0],
        node_count=complete_topology.index.node_stages.shape[0],
        edge_count=complete_topology.index.child_positions.shape[0],
        epsilon_ztc=epsilon_ztc,
        metadata_img=documents.geometry,
        intrinsic_sparsity=intrinsic,
        realized_sparsity=realized,
    )


class BasisEncoderTensorPacket(NamedTuple):
    """Literal metadata-img prefix followed by compact coefficient rows.

    The shared encoder realizes the algebraic right-zero-extension of
    ``values`` only at its ordinary H-rank coefficient projection boundary.
    Standalone autoembedding composes the live rectangle of the configured
    Torch-BF16 production affine parameters, so neither packet makes source
    storage scale with model hidden rank. ``content_layout`` aligns encoder,
    decoder, and loss rows with the source-owned coefficient relation.
    ``complete_row_count`` sizes the source graph coefficient namespace;
    the complete reporting layout remains in the source-side target.
    """

    rows: PackedBasisRows
    content_layout: PackedBasisLayout
    complete_row_count: int
    root_count: int
    node_count: int
    edge_count: int
    epsilon_ztc: PreparedEpsilonZTCRelation
    metadata_img: PackedIntegerDescriptorRows
    intrinsic_sparsity: PackedBasisGraphField
    realized_sparsity: PackedBasisGraphField


class BasisAutoembeddingTensorPacket(NamedTuple):
    """The sole minimal selected-row product for production affine replay.

    Standalone autoembedding applies the encoder's actual coefficient-row
    embedding and decoder's actual coefficient-row unembedding to the
    realized rows. It retains only operands consumed by affine replay and its
    document loss: coefficient values and widths, document ownership, graph-
    stage projection family, and the population-preconditioning foreign key.
    Complete ordinals, roots and stages retain the production patch membership
    and sparse slot correspondence. Addresses, graph and lazy source authorities
    end at packet construction.
    """

    values: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    projection_family_ids: torch.Tensor
    population_sigma_positions: torch.Tensor
    population_sigma: PackedCoefficientPopulationSigma
    complete_row_positions: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor


class TaskBasisNormalizedSpanExecution(NamedTuple):
    """One aligned normalized target/output execution relation.

    The packet retains row ownership, scalar validity, and the population-law
    foreign key. ``normalized_target_values`` is the single realized ``c_in``
    image used by the standalone affine path and its loss; the output remains
    before the matching ``c_out`` transform.
    """

    packet: BasisAutoembeddingTensorPacket
    normalized_target_values: torch.Tensor
    normalized_output_values: torch.Tensor


class BasisAutoembeddingPacketAllocation(NamedTuple):
    """Final packet storage plus temporary full-group value destinations."""

    packet: BasisAutoembeddingTensorPacket
    group_row_offsets: tuple[int, ...]


class PackedBasisCompleteRowRoute(NamedTuple):
    """Packing-owned source intervals and selected-row inverse lookup."""

    source_complete_row_offsets: torch.Tensor
    selected_membership: BasisCompleteRowMembershipIndex


class PackedBasisEncoderPackets(NamedTuple):
    """One packed encoder packet and its complete-row source route."""

    encoder: BasisEncoderTensorPacket
    complete_row_route: PackedBasisCompleteRowRoute


if _with_triton:
    @triton.jit
    def _publish_autoembedding_group_kernel(
        input_documents, input_offsets, input_counts, stages, sigma_positions,
        documents, offsets, counts, families, output_sigma_positions,
        row_count, document_count, row_base, document_base, population_base,
        COARSE: tl.constexpr, REFINED: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = row < row_count
        tl.store(documents + row_base + row, tl.load(input_documents + row, live, other=0) + document_base, live)
        tl.store(counts + row_base + row, tl.load(input_counts + row, live, other=0), live)
        stage = tl.load(stages + row, live, other=0)
        tl.store(families + row_base + row, _basis_stage_projection_family_id_tl(stage, COARSE, REFINED), live)
        tl.store(output_sigma_positions + row_base + row, tl.load(sigma_positions + row, live, other=0) + population_base, live)
        document_live = row < document_count
        tl.store(offsets + document_base + row + 1, tl.load(input_offsets + row + 1, document_live, other=0) + row_base, document_live)
        if document_base == 0:
            tl.store(offsets, 0, tl.program_id(0) == 0)


def allocate_basis_autoembedding_packet(
    group_rows: tuple[PackedBasisRowLayout, ...],
    group_preconditionings: tuple[PackedCoefficientPreconditioning, ...],
    *,
    value_scalar_capacity: int,
    value_dtype: torch.dtype,
) -> BasisAutoembeddingPacketAllocation:
    """Allocate the final minimal packet before bounded value acquisition.

    Full source groups have already been planned, selected, and bound to their
    population laws. This allocation composes their surviving neural operands
    directly into one final relation. ``group_row_offsets`` is temporary
    source-side routing for writing each bounded acquisition into ``values``;
    it is not part of the returned neural packet contract.
    """

    match group_rows, group_preconditionings:
        case (), ():
            raise ValueError(
                "at least one autoembedding source group is required"
            )
        case rows, preconditionings if len(rows) == len(preconditionings):
            pass
        case malformed:
            raise ValueError(
                "autoembedding row and preconditioning group counts differ: "
                f"{tuple(map(len, malformed))!r}"
            )
    if value_scalar_capacity <= 0:
        raise ValueError("autoembedding value scalar capacity must be positive")

    row_sizes = tuple(rows.addresses.shape[0] for rows in group_rows)
    row_bases = leading_bases(row_sizes)
    group_row_offsets = (*row_bases, sum(row_sizes))
    document_counts = tuple(
        rows.document_offsets.shape[0] - 1 for rows in group_rows
    )
    population, population_bases = _pack_population_sigma(tuple(
        preconditioning.population
        for preconditioning in group_preconditionings
    ))
    row_count = group_row_offsets[-1]
    device = group_rows[0].addresses.device
    document_offsets = torch.empty(sum(document_counts) + 1, dtype=torch.int64, device=device)
    values = torch.zeros((row_count, value_scalar_capacity), dtype=value_dtype, device=device)
    valid_counts, document_ids, projection_family_ids, population_sigma_positions = (
        torch.empty(row_count, dtype=torch.int64, device=device) for _ in range(4)
    )
    for rows, conditioning, row_base, document_base, population_base in zip(
        group_rows, group_preconditionings, row_bases,
        leading_bases(document_counts), population_bases, strict=True,
    ):
        documents = rows.document_offsets.shape[0] - 1
        count = rows.addresses.shape[0]
        if _with_triton and device.type == "cuda":
            _publish_autoembedding_group_kernel[(triton.cdiv(max(count, documents, 1), 256),)](
                rows.document_ids, rows.document_offsets, rows.valid_counts,
                rows.refinement_stages, conditioning.complete_row_sigma_positions,
                document_ids, document_offsets, valid_counts, projection_family_ids,
                population_sigma_positions, count, documents, row_base, document_base, population_base,
                COARSE=COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
                REFINED=REFINED_BASIS_ROW_PROJECTION_FAMILY_ID, BLOCK=256,
            )
        else:
            if document_base == 0:
                document_offsets[0] = 0
            if count:
                row_slice = slice(row_base, row_base + count)
                document_ids[row_slice].copy_(rows.document_ids + document_base)
                valid_counts[row_slice].copy_(rows.valid_counts)
                projection_family_ids[row_slice].copy_(
                    _basis_stage_projection_family_ids(rows.refinement_stages)
                )
                population_sigma_positions[row_slice].copy_(
                    conditioning.complete_row_sigma_positions + population_base
                )
            if documents:
                document_offsets[document_base + 1 : document_base + documents + 1].copy_(
                    rows.document_offsets[1:] + row_base
                )
    return BasisAutoembeddingPacketAllocation(
        packet=BasisAutoembeddingTensorPacket(
            values=values,
            valid_counts=valid_counts,
            document_ids=document_ids,
            document_offsets=document_offsets,
            projection_family_ids=projection_family_ids,
            population_sigma_positions=population_sigma_positions,
            population_sigma=population,
            complete_row_positions=torch.cat(tuple(rows.complete_row_positions for rows in group_rows)),
            root_span_positions=torch.cat(tuple(rows.root_span_positions for rows in group_rows)),
            refinement_stages=torch.cat(tuple(rows.refinement_stages for rows in group_rows)),
        ),
        group_row_offsets=group_row_offsets,
    )


def task_basis_autoembedding_packet(
    rows: PackedBasisRows,
    coefficient_preconditioning: PackedCoefficientPreconditioning,
) -> BasisAutoembeddingTensorPacket:
    """Bind selected rows directly to the production affine operands."""

    layout = rows.layout
    return BasisAutoembeddingTensorPacket(
        values=rows.values,
        valid_counts=layout.valid_counts,
        document_ids=layout.document_ids,
        document_offsets=layout.document_offsets,
        projection_family_ids=_basis_stage_projection_family_ids(
            layout.refinement_stages
        ),
        population_sigma_positions=(
            coefficient_preconditioning.complete_row_sigma_positions
        ),
        population_sigma=coefficient_preconditioning.population,
        complete_row_positions=layout.complete_row_positions,
        root_span_positions=layout.root_span_positions,
        refinement_stages=layout.refinement_stages,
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
            complete_row_count = packet.complete_row_count
            return PackedBasisEncoderPackets(
                encoder=packet,
                complete_row_route=PackedBasisCompleteRowRoute(
                    source_complete_row_offsets=torch.as_tensor(
                        (0, complete_row_count),
                        dtype=torch.int64,
                        device=packet.rows.values.device,
                    ),
                    selected_membership=index_basis_complete_row_members(
                        packet.content_layout.complete_row_storage_positions
                    ),
                ),
            )
        case _:
            pass

    content_layouts = tuple(packet.content_layout for packet in packets)
    intrinsic_fields = tuple(packet.intrinsic_sparsity for packet in packets)
    realized_fields = tuple(packet.realized_sparsity for packet in packets)
    root_sizes = tuple(packet.root_count for packet in packets)
    original_node_namespace_sizes = tuple(packet.node_count for packet in packets)
    complete_row_sizes = tuple(
        packet.complete_row_count for packet in packets
    )
    document_sizes = tuple(
        layout.rows.document_offsets.shape[0] - 1
        for layout in content_layouts
    )
    root_bases = leading_bases(root_sizes)
    node_bases = leading_bases(original_node_namespace_sizes)
    complete_row_bases = leading_bases(complete_row_sizes)
    document_bases = leading_bases(document_sizes)
    population, population_bases = _pack_population_sigma(tuple(
        layout.population_sigma for layout in content_layouts
    ))
    metadata_width = max(
        packet.metadata_img.values.shape[1] for packet in packets
    )
    packed_rows = _pack_basis_rows(
        tuple(packet.rows for packet in packets),
        root_bases,
        node_bases,
        document_bases,
    )
    encoder = packets[0]._replace(
        rows=packed_rows,
        content_layout=_pack_basis_layouts(
            content_layouts,
            packed_rows.layout,
            complete_row_bases,
            population,
            population_bases,
        ),
        complete_row_count=sum(complete_row_sizes),
        root_count=sum(root_sizes),
        node_count=sum(original_node_namespace_sizes),
        edge_count=sum(packet.edge_count for packet in packets),
        epsilon_ztc=pack_epsilon_ztc_relations(
            tuple(packet.epsilon_ztc for packet in packets),
            tuple(packet.edge_count for packet in packets),
        ),
        metadata_img=packets[0].metadata_img._replace(
            values=torch.cat(
                tuple(
                    right_zero_extend(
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
        ),
        realized_sparsity=_pack_graph_field_values(
            realized_fields,
        ),

    )
    return PackedBasisEncoderPackets(
        encoder=encoder,
        complete_row_route=PackedBasisCompleteRowRoute(
            source_complete_row_offsets=torch.as_tensor(
                (*complete_row_bases, sum(complete_row_sizes)),
                dtype=torch.int64,
                device=encoder.rows.values.device,
            ),
            selected_membership=index_basis_complete_row_members(
                encoder.content_layout.complete_row_storage_positions
            ),
        ),
    )


class TaskBasisNormalizedRowError(NamedTuple):
    """The exact normalized-coordinate backward operand."""

    differentiable_normalized_mean_squared_error: torch.Tensor


def task_basis_population_normalized_document_error(
    execution: TaskBasisNormalizedSpanExecution,
) -> TaskBasisNormalizedRowError:
    """Measure and normalize the constructed document in its own coordinates."""

    packet = execution.packet
    scalar_capacity = packet.values.shape[1]
    normalized_output = execution.normalized_output_values[:, :scalar_capacity]
    squared_error = (
        execution.normalized_target_values[:, :scalar_capacity]
        - normalized_output
    ).square().masked_fill(~live_scalar_mask(normalized_output, packet.valid_counts), 0).sum(1)
    document_count = packet.document_offsets.shape[0] - 1
    scalar_counts = coefficient_row_document_scalar_counts(
        packet.valid_counts, packet.document_ids, document_count,
    )
    return TaskBasisNormalizedRowError(
        differentiable_normalized_mean_squared_error=grouped_sum(
            squared_error,
            packet.document_ids,
            document_count,
        ) / scalar_counts.clamp_min(1).to(squared_error.dtype),
    )


def task_basis_support_energy_span_objective(
    execution: TaskBasisNormalizedSpanExecution,
    patch_owners: torch.Tensor,
    patch_document_ids: torch.Tensor,
    configuration: Mapping[str, object],
) -> torch.Tensor:
    """Epsilon-relative patch error with the historical prediction-bounded STE."""

    packet = execution.packet
    target = execution.normalized_target_values.detach()
    prediction = execution.normalized_output_values[:, :target.shape[1]]
    valid = live_scalar_mask(target, packet.valid_counts)
    patch_count = patch_document_ids.shape[0]
    delta = float(configuration["denominator_epsilon"])
    patch_scalar_counts = grouped_sum(packet.valid_counts, patch_owners, patch_count)
    raw_target = packet.values.detach().float()
    patch_rms = (
        grouped_sum((raw_target.square() * valid).sum(1), patch_owners, patch_count)
        / patch_scalar_counts.clamp_min(1).to(torch.float32) + delta
    ).sqrt()
    row_rms = patch_rms.index_select(0, patch_owners)[:, None]
    squared_error = (prediction - target).square()
    target_squared = target.square()
    target_magnitude = raw_target.abs()
    patch_objective = target.new_zeros(patch_count)
    relative_epsilons = configuration["relative_epsilons"]
    for relative_epsilon in relative_epsilons:
        epsilon = row_rms * float(relative_epsilon) + delta
        temperature = epsilon * float(configuration["gate_temperature"]) + delta
        live = torch.sigmoid((target_magnitude - epsilon) / temperature) * valid
        target_energy = grouped_sum(
            (live * target_squared).sum(1), patch_owners, patch_count,
        ).detach() + delta
        error_energy = grouped_sum(
            (live * squared_error).sum(1), patch_owners, patch_count,
        )
        relative = error_energy / target_energy
        surrogate = (2.0 ** 0.5) * error_energy / (
            target_energy + error_energy.detach()
        ).sqrt()
        patch_objective = patch_objective + (
            relative.detach() + (surrogate - surrogate.detach())
        )
    document_objective = grouped_sum(
        patch_objective / len(relative_epsilons),
        patch_document_ids, packet.document_offsets.shape[0] - 1,
    )
    document_patch_counts = torch.bincount(
        patch_document_ids, minlength=packet.document_offsets.shape[0] - 1,
    )
    return document_objective / document_patch_counts.clamp_min(1).to(torch.float32)


def task_basis_task_coordinate_span_values(
    execution: TaskBasisNormalizedSpanExecution,
) -> torch.Tensor:
    """Apply the exact matching ``c_out`` to one normalized execution."""

    packet = execution.packet
    population_sigmas = coefficient_population_sigmas(
        packet.population_sigma,
        packet.population_sigma_positions,
        packet.values,
    )
    return restore_coefficient_values(
        execution.normalized_output_values[:, : packet.values.shape[1]],
        population_sigmas,
    )


__all__ = [
    "BasisAutoembeddingPacketAllocation",
    "BasisAutoembeddingTensorPacket",
    "BasisEncoderTensorPacket",
    "PackedBasisCompleteRowRoute",
    "PackedBasisEncoderPackets",
    "PackedBasisRateObservations",
    "TaskBasisNormalizedRowError",
    "TaskBasisNormalizedSpanExecution",
    "allocate_basis_autoembedding_packet",
    "pack_basis_encoder_packets",
    "task_basis_autoembedding_packet",
    "task_basis_coefficient_layout",
    "task_basis_encoder_packet",
    "task_basis_population_normalized_document_error",
    "task_basis_support_energy_span_objective",
    "task_basis_task_coordinate_span_values",
]
