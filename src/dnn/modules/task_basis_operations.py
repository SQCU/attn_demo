"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
    straight_through_integer_atoms,
)

from src.data.header import (
    BasisAutoembeddingTensorPacket,
    BasisEncoderTensorPacket,
    CausalLayout,
    CausalSchedule,
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedEpsilonZTCCandidateEdges,
    PackedEpsilonZTCCensoredSequenceLayout,
    PackedBasisLayout,
    PackedBasisEncoderPackets,
    PackedBasisRows,
    PackedCoefficientPreconditioning,
    PackedCoefficientPatches,
    coefficient_patch_members,
    prepare_coefficient_patches,
    pack_coefficient_patch_values,
    unpack_coefficient_patch_values,
    PackedCoefficientPopulationSigma,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    TaskBasisNormalizedSpanExecution,
    basis_complete_row_membership,
    basis_graph_field_document_relation,
    basis_geometry_with_ordering,
    coefficient_population_sigmas,
    exclusive_prefix_offsets,
    grouped_sum,
    live_scalar_mask,
    packed_owner_ids,
    precondition_coefficient_values,
    prepare_epsilon_ztc_relation,
    prepare_causal_layout,
    prepare_causal_schedule,
    prepare_packed_literal_prefix_layout,
    select_basis_layout_positions,
    task_basis_autoembedding_packet,
)
from .coefficient_projection import autoembed_coefficient_row_live_prefixes, coefficient_projection_input
from .packed_causal_transformer import (
    PackedCausalSpan,
    PackedCausalTransformerWorkspace,
    accumulate_packed_causal_transformer_expert_load_counts_,
    continue_packed_causal_transformer,
    packed_causal_spans,
    reset_packed_causal_transformer_expert_load_counts_,
    install_packed_causal_transformer_optimizer_loads_,
)
from .packed_literal_prefix import (
    packed_literal_prefix_span_positions,
    packed_sorted_relation_intersection,
)
from .epsilon_ztc_estimator import (
    ContinuousEpsilonZTCField,
    build_epsilon_ztc_cross_attention_mask,
    epsilon_ztc_log_field_error,
)
from .task_basis_decoder import (
    TaskBasisDecoderSpanOutput,
    TaskBasisDocumentDecoding,
    TaskBasisEncoderDependency,
)
from .task_basis_encoder import (
    PreparedEpsilonZTCEncoding,
    PreparedTaskBasisEncoding,
    TaskBasisEncoding,
)
from .task_basis_metadata_types import PackedTaskBasisMetadataTokens
from .packed_token_documents import PackedTokenDocuments

match TYPE_CHECKING:
    case True:
        from de_fault_transformer.factorized_projection import ConfiguredProjection

        from .packed_causal_transformer import PackedCausalTransformer
        from .task_basis_tokenizer import TaskBasisSpectralTokenizer
    case False:
        pass


class TaskBasisExecutionWorkspace(NamedTuple):
    encoder: PackedCausalTransformerWorkspace
    epsilon_ztc_encoder: PackedCausalTransformerWorkspace
    decoder: PackedCausalTransformerWorkspace


class TaskBasisOptimizerRouterLoadCounts(NamedTuple):
    """Per-layer routed loads owned by one optimizer update."""

    encoder: tuple[torch.Tensor, ...]
    decoder: tuple[torch.Tensor, ...]


class TaskBasisPackedForwardExecution(NamedTuple):
    """Receipts retained after one packed coefficient forward execution."""

    workspace: TaskBasisExecutionWorkspace
    physical_backbone_call_count: int


class _CapacityOwnedTransformerWorkspace(NamedTuple):
    row_capacity: int
    workspace: PackedCausalTransformerWorkspace


def _task_basis_geometry_target(
    packet: BasisEncoderTensorPacket,
    sparsity_token_counts: torch.Tensor,
    coefficients_per_patch: int,
) -> PackedIntegerDescriptorRows:
    """Form the exact integer header transmitted by this packet."""

    geometry_values = packet.metadata_img.values.clone()
    summary_positions = packet.metadata_img.document_row_offsets[:-1]
    geometry_values[
        summary_positions,
        SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    ] = sparsity_token_counts[:, 0]
    geometry_values[
        summary_positions,
        SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    ] = sparsity_token_counts[:, 1]
    return basis_geometry_with_ordering(
        packet.metadata_img._replace(values=geometry_values), coefficients_per_patch,
        packet.rows.layout.document_ids, packet.rows.layout.complete_row_positions,
    )


def _project_basis_rows(
    values: torch.Tensor,
    projection_family_ids: torch.Tensor,
    coarsest_projection: "ConfiguredProjection",
    refined_projection: "ConfiguredProjection",
    output_lane_count: int,
) -> torch.Tensor:
    row_positions = torch.arange(
        values.shape[0],
        dtype=torch.int64,
        device=values.device,
    )
    coarsest_positions = row_positions[
        projection_family_ids == COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID
    ]
    refined_positions = row_positions[
        projection_family_ids == REFINED_BASIS_ROW_PROJECTION_FAMILY_ID
    ]
    projected = values.new_empty(values.shape[0], output_lane_count)
    projected.index_copy_(
        0,
        coarsest_positions,
        coarsest_projection(values.index_select(0, coarsest_positions), output_lane_count),
    )
    projected.index_copy_(
        0,
        refined_positions,
        refined_projection(values.index_select(0, refined_positions), output_lane_count),
    )
    return projected


def _normalized_task_basis_values(
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    population_sigma_positions: torch.Tensor,
    population_sigma: PackedCoefficientPopulationSigma,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Apply row ``c_in`` and mask nonsemantic carrier lanes once."""

    live = live_scalar_mask(values, valid_counts)
    population_sigmas = coefficient_population_sigmas(
        population_sigma,
        population_sigma_positions,
        values,
    )
    return torch.where(
        live,
        precondition_coefficient_values(values, population_sigmas),
        torch.zeros_like(values),
    ).to(dtype=dtype)


def embed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
    layout: PackedBasisLayout,
    patches: PackedCoefficientPatches,
    patch_positions: torch.Tensor,
) -> torch.Tensor:
    """Project prepared patch membership without rebuilding row identities."""

    positions, owners = coefficient_patch_members(patches, patch_positions)
    counts = layout.rows.valid_counts.index_select(0, positions)
    normalized = _normalized_task_basis_values(
        values.index_select(0, positions), counts,
        layout.population_sigma_positions.index_select(0, positions),
        layout.population_sigma, model.encoder.coarsest_basis_row_embedding.weight.dtype,
    )
    packed = pack_coefficient_patch_values(
        normalized, counts, owners, patches.row_slots.index_select(0, positions),
        patch_positions.shape[0], patches.coefficients_per_patch,
    )
    input_lane_counts = layout.rows.valid_counts.index_select(
        0, patches.row_offsets.index_select(0, patch_positions),
    ) * patches.coefficients_per_patch
    return _project_basis_rows(
        coefficient_projection_input(packed, input_lane_counts,
                                     model.encoder.coarsest_basis_row_embedding.weight.shape[1]),
        patches.projection_family_ids.index_select(0, patch_positions),
        model.encoder.coarsest_basis_row_embedding,
        model.encoder.refined_basis_row_embedding, model.config.hidden_dim,
    )


def _embed_task_basis_row_values(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    projection_family_ids: torch.Tensor,
    population_sigma_positions: torch.Tensor,
    population_sigma: PackedCoefficientPopulationSigma,
    complete_row_positions: torch.Tensor,
) -> torch.Tensor:
    """Embed a censored individual contribution at its production patch slot.

    Epsilon queries can expose different members of the same patch at different
    times. They must never receive a future member through an aggregated key.
    These keys use the same patch matrix columns as the full production input.
    """

    normalized = _normalized_task_basis_values(
        values, valid_counts, population_sigma_positions, population_sigma,
        model.encoder.coarsest_basis_row_embedding.weight.dtype,
    )
    packed = pack_coefficient_patch_values(
        normalized, valid_counts, torch.arange(values.shape[0], device=values.device),
        complete_row_positions % model.config.coefficients_per_patch,
        values.shape[0], model.config.coefficients_per_patch,
    )
    return _project_basis_rows(
        coefficient_projection_input(packed, valid_counts * model.config.coefficients_per_patch,
                                     model.encoder.coarsest_basis_row_embedding.weight.shape[1]),
        projection_family_ids, model.encoder.coarsest_basis_row_embedding,
        model.encoder.refined_basis_row_embedding, model.config.hidden_dim,
    )


def task_basis_decoder_span_execution(
    target_values: torch.Tensor,
    output: TaskBasisDecoderSpanOutput,
) -> TaskBasisNormalizedSpanExecution:
    """Bind one decoder output to its singly realized normalized target."""

    layout = output.layout
    packet = task_basis_autoembedding_packet(
        PackedBasisRows(target_values, layout.rows),
        PackedCoefficientPreconditioning(
            population=layout.population_sigma,
            complete_row_sigma_positions=layout.population_sigma_positions,
        ),
    )
    return TaskBasisNormalizedSpanExecution(
        packet=packet,
        normalized_target_values=_normalized_task_basis_values(
            packet.values,
            packet.valid_counts,
            packet.population_sigma_positions,
            packet.population_sigma,
            torch.float32,
        ),
        normalized_output_values=output.normalized_values,
    )


def execute_task_basis_autoembedding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisAutoembeddingTensorPacket,
) -> TaskBasisNormalizedSpanExecution:
    """Compose production affines and retain their one normalized target."""

    normalized_target_values = _normalized_task_basis_values(
        packet.values,
        packet.valid_counts,
        packet.population_sigma_positions,
        packet.population_sigma,
        torch.float32,
    )
    patches = prepare_coefficient_patches(
        packet.document_ids, packet.document_offsets, packet.complete_row_positions,
        packet.projection_family_ids, packet.root_span_positions, packet.refinement_stages,
        model.config.coefficients_per_patch,
    )
    packed_values = pack_coefficient_patch_values(
        normalized_target_values.to(model.encoder.coarsest_basis_row_embedding.weight.dtype),
        packet.valid_counts, patches.row_patch_positions, patches.row_slots,
        patches.document_ids.shape[0], patches.coefficients_per_patch,
    )
    normalized = autoembed_coefficient_row_live_prefixes(
        packed_values, patches.projection_family_ids,
        packet.valid_counts.index_select(0, patches.row_offsets[:-1]) * patches.coefficients_per_patch,
        model.encoder.coarsest_basis_row_embedding,
        model.encoder.refined_basis_row_embedding,
        model.decoder.coarsest_basis_row_unembedding,
        model.decoder.refined_basis_row_unembedding,
    )
    return TaskBasisNormalizedSpanExecution(
        packet=packet,
        normalized_target_values=normalized_target_values,
        normalized_output_values=unpack_coefficient_patch_values(
            normalized, packet.valid_counts, patches.row_patch_positions,
            patches.row_slots, patches.coefficients_per_patch,
        ).to(torch.float32),
    )


def _concatenate_document_token_sequences(
    sequences: tuple[PackedTokenDocuments, ...],
    namespaces: tuple[int, ...],
) -> PackedTokenDocuments:
    """Concatenate the declared token spans in literal sequence order."""

    document_count = sequences[0].document_offsets.shape[0] - 1
    lengths = torch.stack(
        tuple(sequence.document_offsets.diff() for sequence in sequences)
    )
    total_lengths = lengths.sum(0)
    document_offsets = exclusive_prefix_offsets(total_lengths)
    # RVQ token carriers can retain unused capacity after their logical prefix.
    # Read the three live extents together; carrier shape is not token count.
    row_counts = torch.stack(tuple(
        sequence.document_offsets[-1] for sequence in sequences
    )).tolist()
    token_ids = sequences[0].token_ids.new_empty(sum(row_counts))
    preceding = torch.zeros_like(total_lengths)
    for sequence, namespace, sequence_lengths, row_count in zip(
        sequences, namespaces, lengths, row_counts, strict=True,
    ):
        source_documents = packed_owner_ids(sequence.document_offsets, row_count=row_count)
        source_positions = torch.arange(
            source_documents.shape[0],
            device=token_ids.device,
        )
        local_ordinals = (
            source_positions
            - sequence.document_offsets.index_select(0, source_documents)
        )
        destinations = (
            document_offsets.index_select(0, source_documents)
            + preceding.index_select(0, source_documents)
            + local_ordinals
        )
        token_ids.index_copy_(
            0,
            destinations,
            sequence.token_ids.index_select(0, source_positions) + namespace,
        )
        preceding = preceding + sequence_lengths
    return PackedTokenDocuments(token_ids, document_offsets)


def _geometry_token_documents(
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    *,
    document_end_token: int,
) -> PackedTokenDocuments:
    """Recover the exact first prefix from its fixed RVQ framing token."""

    documents = packed_owner_ids(document_offsets, row_count=token_ids.shape[0])
    local_ordinals = (
        torch.arange(token_ids.shape[0], device=token_ids.device)
        - document_offsets.index_select(0, documents)
    )
    document_count = document_offsets.shape[0] - 1
    terminal_candidates = torch.where(
        token_ids.eq(document_end_token),
        local_ordinals,
        torch.full_like(local_ordinals, token_ids.shape[0]),
    )
    terminals = torch.full(
        (document_count,),
        token_ids.shape[0],
        dtype=torch.int64,
        device=token_ids.device,
    ).scatter_reduce(
        0,
        documents,
        terminal_candidates,
        reduce="amin",
        include_self=True,
    )
    active = local_ordinals <= terminals.index_select(0, documents)
    lengths = torch.bincount(documents[active], minlength=document_count)
    offsets = exclusive_prefix_offsets(lengths)
    return PackedTokenDocuments(token_ids[active], offsets)


def _graph_field_rvq_fit_contribution(
    row_fit_numerators: torch.Tensor,
    field,
) -> torch.Tensor:
    """Reduce one complete graph-field RVQ objective by document."""

    documents, offsets = basis_graph_field_document_relation(field)
    document_count = offsets.shape[0] - 1
    source = field.values.detach().to(torch.float32)
    numerators = grouped_sum(
        row_fit_numerators,
        documents,
        document_count,
    )
    square_sums = grouped_sum(
        source.square().sum(1),
        documents,
        document_count,
    )
    scalar_counts = offsets.diff().to(torch.float32) * source.shape[1]
    denominators = torch.maximum(square_sums, scalar_counts).clamp_min(1.0)
    return (numerators / denominators).sum()


def _geometry_rvq_fit_contribution(
    module,
    rows: PackedIntegerDescriptorRows,
    encoded,
) -> torch.Tensor:
    """Reduce learned-stage fit as one normalized term per document."""

    residual = rows.values.to(torch.int64)
    row_fit_numerator = rows.values.new_zeros(
        rows.values.shape[0],
        dtype=torch.float32,
    )
    row_fit_count = torch.zeros_like(row_fit_numerator)
    for stage_index, codebook in enumerate(module.codebooks):
        residual_before = residual
        selected_ids = encoded.stage_indices[:, stage_index]
        integer_atoms_ste = straight_through_integer_atoms(codebook)
        selected_atom_ste = integer_atoms_ste.index_select(0, selected_ids)
        selected_atom_integer = torch.round(codebook.detach()).to(
            torch.int64
        ).index_select(0, selected_ids)
        active = encoded.stage_counts > stage_index
        residual = torch.where(
            active[:, None],
            residual_before - selected_atom_integer,
            residual_before,
        )
        source = residual_before.detach().to(torch.float32)
        source_scale = source.square().mean(1).clamp_min(1.0)
        row_fit = (
            (selected_atom_ste.to(torch.float32) - source)
            .square()
            .mean(1)
            / source_scale
        )
        active_float = active.to(torch.float32)
        row_fit_numerator = row_fit_numerator + row_fit * active_float
        row_fit_count = row_fit_count + active_float
    document_count = rows.document_row_offsets.shape[0] - 1
    document_ids = packed_owner_ids(rows.document_row_offsets, row_count=rows.values.shape[0])
    document_fit_numerator = grouped_sum(
        row_fit_numerator,
        document_ids,
        document_count,
    )
    document_fit_count = grouped_sum(
        row_fit_count,
        document_ids,
        document_count,
    )
    return torch.where(
        document_fit_count > 0,
        document_fit_numerator / document_fit_count.clamp_min(1.0),
        torch.zeros_like(document_fit_numerator),
    ).sum()


def decode_task_basis_geometry(
    model: "TaskBasisSpectralTokenizer",
    metadata: PackedTaskBasisMetadataTokens,
) -> PackedIntegerDescriptorRows:
    """Decode integer geometry only at an evaluation boundary."""

    geometry_rvq = model.encoder.metadata_rvq
    geometry_tokens = _geometry_token_documents(
        metadata.token_ids,
        metadata.document_token_offsets,
        document_end_token=geometry_rvq.token_layout.document_end,
    )
    decoded_geometry = geometry_rvq.decode(
        geometry_tokens.token_ids,
        geometry_tokens.document_offsets,
    )
    return decoded_geometry._replace(
        values=torch.round(decoded_geometry.values).to(torch.int64),
    )


def encode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PackedTaskBasisMetadataTokens:
    geometry_rvq = model.encoder.metadata_rvq
    intrinsic_rvq = model.encoder.intrinsic_sparsity_rvq
    realized_rvq = model.encoder.realized_sparsity_rvq
    intrinsic_namespace = geometry_rvq.token_layout.vocabulary_limit
    realized_namespace = intrinsic_namespace + intrinsic_rvq.vocabulary_size
    intrinsic = intrinsic_rvq(packet.intrinsic_sparsity)
    realized = realized_rvq(packet.realized_sparsity)
    sparsity_token_counts = torch.stack(
        (
            intrinsic.code.document_offsets.diff(),
            realized.code.document_offsets.diff(),
        ),
        dim=1,
    )
    rows = _task_basis_geometry_target(
        packet,
        sparsity_token_counts,
        model.config.coefficients_per_patch,
    )
    geometry = _encode_task_basis_geometry(model, rows)
    literal = _concatenate_document_token_sequences(
        (
            PackedTokenDocuments(
                geometry.token_ids,
                geometry.document_token_offsets,
            ),
            PackedTokenDocuments(
                intrinsic.code.token_ids,
                intrinsic.code.document_offsets,
            ),
            PackedTokenDocuments(
                realized.code.token_ids,
                realized.code.document_offsets,
            ),
        ),
        (0, intrinsic_namespace, realized_namespace),
    )
    intrinsic_error = epsilon_ztc_log_field_error(
        intrinsic.reconstructed_values, packet.intrinsic_sparsity.values.detach(),
    )
    edge_documents, edge_document_offsets = basis_graph_field_document_relation(
        packet.intrinsic_sparsity
    )
    document_count = edge_document_offsets.shape[0] - 1
    edge_counts = edge_document_offsets.diff()
    graph_field_rvq_fit_contribution = (
        _graph_field_rvq_fit_contribution(
            intrinsic.row_fit_numerators,
            packet.intrinsic_sparsity,
        )
        + _graph_field_rvq_fit_contribution(
            realized.row_fit_numerators,
            packet.realized_sparsity,
        )
    )
    edge_normalization = (
        edge_counts.clamp_min(1).to(torch.float32).reciprocal()
    )
    intrinsic_loss = grouped_sum(
        intrinsic_error.mean(1),
        edge_documents,
        document_count,
    ) * edge_normalization
    realized_targets = (packet.realized_sparsity.values + 1.0) * 0.5
    realized_row_loss = F.binary_cross_entropy_with_logits(
        realized.reconstructed_values,
        realized_targets,
        reduction="none",
    ).mean(1)
    realized_loss = grouped_sum(
        realized_row_loss,
        edge_documents,
        document_count,
    ) * edge_normalization
    return PackedTaskBasisMetadataTokens(
        token_ids=literal.token_ids,
        document_token_offsets=literal.document_offsets,
        geometry_token_counts=geometry.document_token_offsets.diff(),
        geometry_rvq_fit_contribution=_geometry_rvq_fit_contribution(
            geometry_rvq,
            rows,
            geometry,
        ),
        graph_field_rvq_fit_contribution=(
            graph_field_rvq_fit_contribution
        ),
        intrinsic_sparsity_fit_contribution=intrinsic_loss,
        realized_sparsity_fit_contribution=realized_loss,
    )


def _encode_task_basis_geometry(
    model: "TaskBasisSpectralTokenizer",
    rows: PackedIntegerDescriptorRows,
):
    """Run the production geometry RVQ over one packed metadata image."""

    row_count = rows.values.shape[0]
    return model.encoder.metadata_rvq(
        rows,
        torch.full(
            (row_count,),
            model.config.metadata_rvq_stage_count,
            dtype=torch.int64,
            device=rows.values.device,
        ),
        torch.ones(
            (row_count,),
            dtype=torch.bool,
            device=rows.values.device,
        ),
    )


def encode_epsilon_ztc_geometry(
    model: "TaskBasisSpectralTokenizer",
    rows: PackedIntegerDescriptorRows,
) -> PackedTokenDocuments:
    """Encode target-free geometry through the production metadata RVQ."""

    empty = rows.document_row_offsets.new_empty(0)
    encoded = _encode_task_basis_geometry(model, basis_geometry_with_ordering(
        rows, model.config.coefficients_per_patch, empty, empty,
    ))
    return PackedTokenDocuments(
        encoded.token_ids,
        encoded.document_token_offsets,
    )


def _prepare_epsilon_ztc_encoding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    *,
    physical_row_capacity: int,
) -> PreparedEpsilonZTCEncoding:
    """Retain the compact geometry/body relation shared by shallow A and B."""

    rate = packet.rate_observations
    geometry_tokens = encode_epsilon_ztc_geometry(model, packet.metadata_img)
    relation = prepare_epsilon_ztc_relation(
        packet, geometry_tokens.document_offsets.diff(),
        rate.observed, rate.sampled_log_epsilon,
    )
    causal_layout = prepare_causal_layout(
        relation.sequence.document_ids,
        relation.sequence.document_offsets,
        relation.sequence.sequence_positions,
        layer_count=model.encoder.backbone.config.num_layers,
        local_window=model.encoder.backbone.config.attention.context_length,
    )
    return PreparedEpsilonZTCEncoding(
        relation,
        geometry_tokens.token_ids,
        causal_layout,
        _prepare_epsilon_ztc_schedule(
            model,
            relation.sequence,
            causal_layout,
            physical_row_capacity=physical_row_capacity,
        ),
    )


def prepare_task_basis_document_encoding(
    model: "TaskBasisSpectralTokenizer",
    packed: PackedBasisEncoderPackets,
    *,
    physical_row_capacity: int,
) -> TaskBasisEncoding:
    """Prepare one selected document and its releasable edge relation once."""

    packet = packed.encoder
    metadata = encode_task_basis_metadata(model, packet)
    patches = prepare_coefficient_patches(
        packet.content_layout.rows.document_ids, packet.content_layout.rows.document_offsets,
        packet.content_layout.rows.complete_row_positions,
        packet.content_layout.projection_family_ids,
        packet.content_layout.rows.root_span_positions, packet.content_layout.rows.refinement_stages,
        model.config.coefficients_per_patch,
    )
    complete_patches = prepare_coefficient_patches(
        packet.complete_layout.rows.document_ids, packet.complete_layout.rows.document_offsets,
        packet.complete_layout.rows.complete_row_positions,
        packet.complete_layout.projection_family_ids,
        packet.complete_layout.rows.root_span_positions, packet.complete_layout.rows.refinement_stages,
        model.config.coefficients_per_patch,
    )
    selected_complete_patch_positions = complete_patches.row_patch_positions.index_select(
        0, packet.content_layout.complete_row_storage_positions.index_select(
            0, patches.row_offsets[:-1],
        ),
    )
    literal_layout = prepare_packed_literal_prefix_layout(
        metadata.document_token_offsets,
        patches.document_offsets,
        metadata.token_ids.shape[0],
        patches.document_ids.shape[0],
    )
    document = PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        layout=packet.content_layout,
        complete_layout=packet.complete_layout,
        rows=packet.rows,
        patches=patches,
        complete_patches=complete_patches,
        selected_complete_patch_positions=selected_complete_patch_positions,
        complete_row_route=packed.complete_row_route,
        value_scalar_capacity=packet.rows.values.shape[1],
        sequence_layout=literal_layout,
        causal_layout=prepare_causal_layout(
            literal_layout.document_ids,
            literal_layout.document_offsets,
            literal_layout.local_ordinals,
            layer_count=model.encoder.backbone.config.num_layers,
            local_window=model.encoder.backbone.config.attention.context_length,
        ),
    )
    epsilon_ztc = _prepare_epsilon_ztc_encoding(
        model,
        packet,
        physical_row_capacity=physical_row_capacity,
    )
    return TaskBasisEncoding(
        document,
        epsilon_ztc,
        _prepare_task_basis_document_decoding(
            model,
            document,
            physical_row_capacity=physical_row_capacity,
        ),
    )


class EpsilonZTCFieldExecution(NamedTuple):
    """One deep field and execution receipt over the packed edge relation."""

    deep: ContinuousEpsilonZTCField
    backbone_call_count: int


class EpsilonZTCInferencePlan(NamedTuple):
    """Target-free geometry and coefficient operands for one edge field."""

    sequence: PackedEpsilonZTCCensoredSequenceLayout
    geometry_token_ids: torch.Tensor
    causal_layout: CausalLayout
    causal_schedule: CausalSchedule


class EpsilonZTCInferenceInput(NamedTuple):
    """One inference plan bound to coefficient rows for its current cover."""

    plan: EpsilonZTCInferencePlan
    coefficient_key_positions: torch.Tensor
    coefficient_rows: BasisAutoembeddingTensorPacket


class EpsilonZTCCandidateSpan(NamedTuple):
    """One candidate cover and its exact shallow and deep K/V carriers."""

    candidate_positions: torch.Tensor
    deep_span: PackedCausalSpan


class EpsilonZTCSpanEncoding(NamedTuple):
    """One embedding and one visibility relation shared by both field heads."""

    raw_rows: torch.Tensor
    deep_rows: torch.Tensor
    sequence: PackedEpsilonZTCCensoredSequenceLayout
    block_mask: BlockMask


class TaskBasisDecoderEncoderDependencySpan(NamedTuple):
    """Bounded encoder outputs and their decoder-body scatter positions."""

    encoder_span: PackedCausalSpan
    decoder_body_positions: torch.Tensor


def materialize_task_basis_encoder_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: PackedCausalSpan,
) -> torch.Tensor:
    """Embed only the header/body rows in one exact encoder dependency cone."""

    positions = packed_literal_prefix_span_positions(
        prepared.sequence_layout,
        span.input_physical_positions,
    )
    header_rows = model.encoder.metadata_embedding(
        prepared.metadata_tokens.token_ids.index_select(
            0,
            positions.literal_row_positions,
        )
    )
    body_rows = embed_task_basis_rows(
        model, prepared.rows.values, prepared.layout, prepared.patches,
        positions.continuous_row_positions,
    )
    raw_rows = model.encoder.metadata_embedding.weight.new_empty(
        span.input_physical_positions.shape[0],
        model.config.hidden_dim,
    )
    raw_rows.index_copy_(
        0,
        positions.literal_physical_positions,
        header_rows.to(raw_rows.dtype),
    )
    raw_rows.index_copy_(
        0,
        positions.continuous_physical_positions,
        body_rows.to(raw_rows.dtype),
    )
    return raw_rows


def materialize_epsilon_ztc_key_rows(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisEncoding | EpsilonZTCInferenceInput,
    key_physical_positions: torch.Tensor,
) -> torch.Tensor:
    """Embed one bounded censored-stream K/V carrier from compact operands."""

    match prepared:
        case TaskBasisEncoding(
            document=PreparedTaskBasisEncoding(
                rows=rows,
                layout=layout,
            ),
            epsilon_ztc=epsilon,
        ):
            sequence = epsilon.relation.sequence
            geometry_token_ids = epsilon.geometry_token_ids
            coefficient_values = rows.values
            coefficient_key_positions = sequence.coefficient_key_positions
        case EpsilonZTCInferenceInput(
            EpsilonZTCInferencePlan(sequence=sequence, geometry_token_ids=geometry_token_ids),
            coefficient_key_positions,
            coefficient_rows,
        ):
            coefficient_values = coefficient_rows.values
            layout = None
    geometry = packed_sorted_relation_intersection(
        sequence.geometry_key_positions,
        key_physical_positions,
    )
    coefficient = packed_sorted_relation_intersection(
        coefficient_key_positions,
        key_physical_positions,
    )
    geometry_rows = model.encoder.metadata_embedding(
        geometry_token_ids.index_select(
            0,
            geometry.source_positions,
        )
    )
    match layout:
        case PackedBasisLayout() as basis_layout:
            positions = coefficient.source_positions
            coefficient_embedding = _embed_task_basis_row_values(
                model, coefficient_values.index_select(0, positions),
                basis_layout.rows.valid_counts.index_select(0, positions),
                basis_layout.projection_family_ids.index_select(0, positions),
                basis_layout.population_sigma_positions.index_select(0, positions),
                basis_layout.population_sigma,
                basis_layout.rows.complete_row_positions.index_select(0, positions),
            )
        case None:
            positions = coefficient.source_positions
            coefficient_embedding = _embed_task_basis_row_values(
                model,
                coefficient_values.index_select(0, positions),
                coefficient_rows.valid_counts.index_select(0, positions),
                coefficient_rows.projection_family_ids.index_select(
                    0, positions
                ),
                coefficient_rows.population_sigma_positions.index_select(
                    0, positions
                ),
                coefficient_rows.population_sigma,
                coefficient_rows.complete_row_positions.index_select(0, positions),
            )
    raw_rows = model.encoder.metadata_embedding.weight.new_empty(
        key_physical_positions.shape[0],
        model.config.hidden_dim,
    )
    raw_rows.index_copy_(
        0,
        geometry.query_positions,
        geometry_rows.to(raw_rows.dtype),
    )
    raw_rows.index_copy_(
        0,
        coefficient.query_positions,
        coefficient_embedding.to(raw_rows.dtype),
    )
    return raw_rows


def encode_task_basis_content_dependencies(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: PackedCausalSpan,
    workspace: PackedCausalTransformerWorkspace,
    *,
    record_router_loads: bool,
) -> torch.Tensor:
    """Recompute only selected encoder outputs needed by one decoder span."""

    backbone = model.encoder.backbone
    hidden = continue_packed_causal_transformer(
        backbone,
        materialize_task_basis_encoder_span(
            model,
            prepared,
            span,
        ),
        span,
        workspace,
        record_router_loads=record_router_loads,
    )
    return model.encoder.latent_projection(hidden)


def _epsilon_ztc_sequence(
    prepared: TaskBasisEncoding | EpsilonZTCInferencePlan | EpsilonZTCInferenceInput,
) -> PackedEpsilonZTCCensoredSequenceLayout:
    match prepared:
        case TaskBasisEncoding(epsilon_ztc=epsilon):
            return epsilon.relation.sequence
        case EpsilonZTCInferenceInput(plan=EpsilonZTCInferencePlan(sequence=sequence)) | EpsilonZTCInferencePlan(sequence=sequence):
            return sequence


def _prepare_epsilon_ztc_schedule(
    model: "TaskBasisSpectralTokenizer",
    sequence: PackedEpsilonZTCCensoredSequenceLayout,
    causal_layout: CausalLayout,
    *,
    physical_row_capacity: int,
) -> CausalSchedule:
    """Prepare the sole bounded execution relation for one edge sequence."""

    candidates = sequence.candidates
    candidate_count = candidates.parent_key_positions.shape[0]
    sequence_starts = sequence.document_offsets.index_select(
        0,
        candidates.document_ids,
    )
    key_starts = torch.maximum(
        sequence_starts,
        candidates.parent_key_positions
        - model.config.epsilon_ztc_estimator.attention.context_length
        + 1,
    )
    return prepare_causal_schedule(
        causal_layout,
        candidates.parent_key_positions,
        causal_layout.cone_starts.index_select(0, key_starts),
        key_starts,
        candidates.parent_key_positions.new_tensor((0, candidate_count)),
        torch.arange(
            candidate_count + 1,
            dtype=torch.int64,
            device=candidates.parent_key_positions.device,
        ),
        physical_row_capacity=physical_row_capacity,
        maximum_requests_per_span=physical_row_capacity,
    )


def prepare_epsilon_ztc_inference_plan(
    model: "TaskBasisSpectralTokenizer",
    sequence: PackedEpsilonZTCCensoredSequenceLayout,
    geometry_token_ids: torch.Tensor,
    *,
    physical_row_capacity: int,
) -> EpsilonZTCInferencePlan:
    """Prepare target-free operands and their one retained causal schedule."""

    causal_layout = prepare_causal_layout(
        sequence.document_ids,
        sequence.document_offsets,
        sequence.sequence_positions,
        layer_count=model.encoder.backbone.config.num_layers,
        local_window=model.encoder.backbone.config.attention.context_length,
    )
    return EpsilonZTCInferencePlan(
        sequence,
        geometry_token_ids,
        causal_layout,
        _prepare_epsilon_ztc_schedule(
            model,
            sequence,
            causal_layout,
            physical_row_capacity=physical_row_capacity,
        ),
    )


def _epsilon_ztc_causal_schedule(
    prepared: TaskBasisEncoding | EpsilonZTCInferencePlan | EpsilonZTCInferenceInput,
) -> CausalSchedule:
    match prepared:
        case TaskBasisEncoding(epsilon_ztc=epsilon):
            return epsilon.causal_schedule
        case EpsilonZTCInferenceInput(plan=EpsilonZTCInferencePlan(causal_schedule=schedule)) | EpsilonZTCInferencePlan(causal_schedule=schedule):
            return schedule


def epsilon_ztc_candidate_spans(
    prepared: TaskBasisEncoding | EpsilonZTCInferencePlan | EpsilonZTCInferenceInput,
) -> Iterator[EpsilonZTCCandidateSpan]:
    """Yield the retained physical covers of the complete candidate relation."""

    sequence = _epsilon_ztc_sequence(prepared)
    for deep_span in packed_causal_spans(_epsilon_ztc_causal_schedule(prepared)):
        candidate_positions = torch.arange(
            deep_span.request_start,
            deep_span.request_stop,
            dtype=torch.int64,
            device=sequence.sequence_positions.device,
        )
        yield EpsilonZTCCandidateSpan(
            candidate_positions,
            deep_span,
        )


def _epsilon_ztc_span_sequence(
    prepared: TaskBasisEncoding | EpsilonZTCInferenceInput,
    span: EpsilonZTCCandidateSpan,
) -> PackedEpsilonZTCCensoredSequenceLayout:
    """Rebase one physical cover while retaining literal event positions."""

    sequence = _epsilon_ztc_sequence(prepared)
    candidates = sequence.candidates
    key_positions = span.deep_span.output_physical_positions
    candidate_positions = span.candidate_positions
    geometry = packed_sorted_relation_intersection(
        key_positions,
        sequence.geometry_key_positions,
    )
    coefficient = packed_sorted_relation_intersection(
        key_positions,
        sequence.coefficient_key_positions,
    )
    document_count = sequence.document_offsets.shape[0] - 1
    key_document_ids = sequence.document_ids.index_select(0, key_positions)
    candidate_document_ids = candidates.document_ids.index_select(
        0,
        candidate_positions,
    )
    return PackedEpsilonZTCCensoredSequenceLayout(
        document_offsets=torch.searchsorted(
            key_document_ids,
            torch.arange(document_count + 1, device=key_document_ids.device),
        ),
        document_ids=key_document_ids,
        sequence_positions=sequence.sequence_positions.index_select(
            0,
            key_positions,
        ),
        geometry_key_positions=geometry.source_positions,
        coefficient_key_positions=coefficient.source_positions,
        candidates=PackedEpsilonZTCCandidateEdges(
            edge_positions=candidates.edge_positions.index_select(
                0,
                candidate_positions,
            ),
            query_sequence_positions=(
                candidates.query_sequence_positions.index_select(
                    0,
                    candidate_positions,
                )
            ),
            parent_key_positions=torch.searchsorted(
                key_positions,
                candidates.parent_key_positions.index_select(
                    0,
                    candidate_positions,
                ),
            ),
            document_ids=candidate_document_ids,
            document_offsets=torch.searchsorted(
                candidate_document_ids,
                torch.arange(document_count + 1, device=candidate_document_ids.device),
            ),
        ),
    )


@torch.no_grad()
def encode_epsilon_ztc_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisEncoding | EpsilonZTCInferenceInput,
    span: EpsilonZTCCandidateSpan,
    workspace: PackedCausalTransformerWorkspace,
    *,
    record_router_loads: bool,
) -> EpsilonZTCSpanEncoding:
    """Embed the dependency union once and retain both censored head inputs."""

    raw_rows = materialize_epsilon_ztc_key_rows(
        model, prepared, span.deep_span.input_physical_positions,
    )
    deep_rows = continue_packed_causal_transformer(
        model.encoder.backbone, raw_rows, span.deep_span, workspace,
        record_router_loads=record_router_loads,
    )
    sequence = _epsilon_ztc_span_sequence(prepared, span)
    config = model.config.epsilon_ztc_estimator
    original = _epsilon_ztc_sequence(prepared)
    parents = original.candidates.parent_key_positions.index_select(0, span.candidate_positions)
    documents = original.candidates.document_ids.index_select(0, span.candidate_positions)
    # A physical cover can omit gaps between visible intervals. Define the
    # context window in the source stream, then lower BOTH interval endpoints.
    # Subtracting context from a compacted parent would admit older keys.
    first_keys = torch.searchsorted(
        span.deep_span.output_physical_positions,
        torch.maximum(
            original.document_offsets.index_select(0, documents),
            parents - config.attention.context_length + 1,
        ),
    )
    return EpsilonZTCSpanEncoding(
        raw_rows,
        deep_rows,
        sequence,
        build_epsilon_ztc_cross_attention_mask(
            sequence,
            first_key_positions=first_keys,
            query_block_size=config.query_block_size,
            key_block_size=config.key_block_size,
        ),
    )


def execute_shallow_epsilon_ztc_span(
    model: "TaskBasisSpectralTokenizer",
    span: EpsilonZTCCandidateSpan,
    encoded: EpsilonZTCSpanEncoding,
) -> ContinuousEpsilonZTCField:
    """Select the shallow visibility union from the already embedded carrier."""

    positions = torch.searchsorted(
        span.deep_span.input_physical_positions,
        span.deep_span.output_physical_positions,
    )
    return model.encoder.epsilon_ztc_shallow(
        encoded.raw_rows.index_select(0, positions), encoded.sequence, encoded.block_mask,
    )


def execute_epsilon_ztc_field(
    model: "TaskBasisSpectralTokenizer",
    candidate_count: int,
    spans: Iterator[tuple[EpsilonZTCInferenceInput, EpsilonZTCCandidateSpan]],
    workspace: PackedCausalTransformerWorkspace,
) -> EpsilonZTCFieldExecution:
    """Fold bounded physical covers into one complete logical edge field."""

    reference = model.encoder.metadata_embedding.weight
    deep_log_critical = reference.new_empty(
        (candidate_count,),
        dtype=torch.float32,
    )
    deep_precision = reference.new_empty(
        (candidate_count,),
        dtype=torch.float32,
    )
    backbone_call_count = 0
    for prepared, span in spans:
        encoded = encode_epsilon_ztc_span(
            model, prepared, span, workspace, record_router_loads=True,
        )
        deep = model.encoder.epsilon_ztc_deep(
            encoded.deep_rows, encoded.sequence, encoded.block_mask,
        )
        deep_log_critical.index_copy_(
            0, span.candidate_positions, deep.log_critical_epsilon.detach()
        )
        deep_precision.index_copy_(
            0, span.candidate_positions, deep.positive_precision.detach()
        )
        backbone_call_count += 1
        del deep
    return EpsilonZTCFieldExecution(
        deep=ContinuousEpsilonZTCField(
            deep_log_critical,
            deep_precision,
        ),
        backbone_call_count=backbone_call_count,
    )


def _prepare_task_basis_document_decoding(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    *,
    physical_row_capacity: int,
) -> TaskBasisDocumentDecoding:
    """Retain the decoder execution relation."""

    metadata = prepared.metadata_tokens
    sequence_layout = prepare_packed_literal_prefix_layout(
        metadata.document_token_offsets,
        prepared.complete_patches.document_offsets,
        metadata.token_ids.shape[0],
        prepared.complete_patches.document_ids.shape[0],
    )
    causal_layout = prepare_causal_layout(
        sequence_layout.document_ids,
        sequence_layout.document_offsets,
        sequence_layout.local_ordinals,
        layer_count=model.decoder.backbone.config.num_layers,
        local_window=model.decoder.backbone.config.attention.context_length,
    )
    decoder_owned = sequence_layout.continuous_positions
    decoder_owned_count = decoder_owned.shape[0]
    causal_schedule = prepare_causal_schedule(
        causal_layout,
        decoder_owned,
        causal_layout.cone_starts.index_select(0, decoder_owned),
        decoder_owned,
        decoder_owned.new_tensor((0, decoder_owned_count)),
        decoder_owned.new_zeros(decoder_owned_count + 1),
        physical_row_capacity=physical_row_capacity,
        maximum_requests_per_span=max(decoder_owned_count, 1),
    )
    return TaskBasisDocumentDecoding(
        complete_layout=prepared.complete_layout,
        patches=prepared.complete_patches,
        metadata_tokens=metadata,
        sequence_layout=sequence_layout,
        causal_layout=causal_layout,
        causal_schedule=causal_schedule,
        complete_row_route=prepared.complete_row_route,
        value_scalar_capacity=prepared.value_scalar_capacity,
    )


def _prepare_task_basis_encoder_dependency(
    prepared_encoding: PreparedTaskBasisEncoding,
    prepared_decoding: TaskBasisDocumentDecoding,
    decoder_span: PackedCausalSpan,
    *,
    physical_row_capacity: int,
) -> TaskBasisEncoderDependency:
    """Retain selected encoder covers for one decoder cover."""

    decoder_positions = packed_literal_prefix_span_positions(
        prepared_decoding.sequence_layout,
        decoder_span.input_physical_positions,
    )
    body_ordinals = decoder_positions.continuous_row_positions
    membership = packed_sorted_relation_intersection(
        prepared_encoding.selected_complete_patch_positions, body_ordinals,
    )
    decoder_body_positions = membership.query_positions
    encoder_body_positions = membership.source_positions
    encoder_order = torch.argsort(encoder_body_positions, stable=True)
    ordered_encoder_positions = encoder_body_positions.index_select(
        0,
        encoder_order,
    )
    ordered_decoder_positions = decoder_body_positions.index_select(
        0,
        encoder_order,
    )
    encoder_layout = prepared_encoding.sequence_layout
    owned_physical = encoder_layout.continuous_positions.index_select(
        0,
        ordered_encoder_positions,
    )
    owned_count = owned_physical.shape[0]
    schedule = prepare_causal_schedule(
        prepared_encoding.causal_layout,
        owned_physical,
        prepared_encoding.causal_layout.cone_starts.index_select(
            0,
            owned_physical,
        ),
        owned_physical,
        owned_physical.new_tensor((0, owned_count)),
        owned_physical.new_zeros(owned_count + 1),
        physical_row_capacity=physical_row_capacity,
        maximum_requests_per_span=max(owned_count, 1),
    )
    return TaskBasisEncoderDependency(
        causal_schedule=schedule,
        decoder_body_positions=ordered_decoder_positions,
    )


def materialize_task_basis_decoder_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisDocumentDecoding,
    span: PackedCausalSpan,
    selected_content_latents: torch.Tensor,
    selected_decoder_body_positions: torch.Tensor,
) -> torch.Tensor:
    """Materialize bounded raw H rows in one absolute decoder position space."""

    decoder = model.decoder
    positions = packed_literal_prefix_span_positions(
        prepared.sequence_layout,
        span.input_physical_positions,
    )
    header_rows = decoder.metadata_embedding(
        prepared.metadata_tokens.token_ids.index_select(
            0,
            positions.literal_row_positions,
        )
    )
    body_latents = selected_content_latents.new_zeros(
        positions.continuous_row_positions.shape[0],
        model.config.latent_dim,
    )
    body_latents.index_copy_(
        0,
        selected_decoder_body_positions,
        selected_content_latents,
    )
    body_rows = decoder.latent_embedding(body_latents)
    raw_rows = decoder.metadata_embedding.weight.new_empty(
        span.input_physical_positions.shape[0],
        decoder.backbone.config.hidden_dim,
    )
    raw_rows.index_copy_(
        0,
        positions.literal_physical_positions,
        header_rows.to(raw_rows.dtype),
    )
    raw_rows.index_copy_(
        0,
        positions.continuous_physical_positions,
        body_rows.to(raw_rows.dtype),
    )
    return raw_rows


def decode_task_basis_document_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisDocumentDecoding,
    span: PackedCausalSpan,
    workspace: PackedCausalTransformerWorkspace,
    selected_content_latents: torch.Tensor,
    selected_decoder_body_positions: torch.Tensor,
) -> TaskBasisDecoderSpanOutput:
    """Continue one decoder stream and emit newly owned normalized rows."""

    complete_layout = prepared.complete_layout
    raw_rows = materialize_task_basis_decoder_span(
        model,
        prepared,
        span,
        selected_content_latents,
        selected_decoder_body_positions,
    )
    owned_hidden = continue_packed_causal_transformer(
        model.decoder.backbone,
        raw_rows,
        span,
        workspace,
        record_router_loads=True,
    )
    owned_positions = packed_literal_prefix_span_positions(
        prepared.sequence_layout,
        span.output_physical_positions,
    )
    owned_hidden_rows = owned_hidden.index_select(
        0,
        owned_positions.continuous_physical_positions,
    )
    patch_positions = owned_positions.continuous_row_positions
    coefficient_positions, patch_owners = coefficient_patch_members(
        prepared.patches, patch_positions,
    )
    owned_layout = select_basis_layout_positions(complete_layout, coefficient_positions)
    normalized = _project_basis_rows(
        owned_hidden_rows.to(model.decoder.coarsest_basis_row_unembedding.weight.dtype),
        prepared.patches.projection_family_ids.index_select(0, patch_positions),
        model.decoder.coarsest_basis_row_unembedding,
        model.decoder.refined_basis_row_unembedding,
        prepared.value_scalar_capacity * model.config.coefficients_per_patch,
    )
    normalized_values = unpack_coefficient_patch_values(
        normalized, owned_layout.rows.valid_counts, patch_owners,
        prepared.patches.row_slots.index_select(0, coefficient_positions),
        model.config.coefficients_per_patch,
    ).to(torch.float32)
    return TaskBasisDecoderSpanOutput(
        layout=owned_layout,
        normalized_values=normalized_values,
        patch_owners=patch_owners,
        patch_positions=patch_positions,
    )


def _capacity_owned_transformer_workspace(
    cache_by_device: dict[
        torch.device | str,
        _CapacityOwnedTransformerWorkspace,
    ],
    backbone: "PackedCausalTransformer",
    device: torch.device | str,
    required_row_capacity: int,
) -> PackedCausalTransformerWorkspace:
    """Replace only one exhausted route-storage product before reallocating."""

    cached = cache_by_device.pop(device, None)
    match cached:
        case None:
            pass
        case _CapacityOwnedTransformerWorkspace(
            row_capacity=cached_row_capacity,
            workspace=cached_workspace,
        ):
            match required_row_capacity <= cached_row_capacity:
                case True:
                    cache_by_device[device] = cached
                    return cached_workspace
                case False:
                    del cached_workspace
                    del cached
    workspace = backbone.allocate_execution_workspace(
        row_capacity=required_row_capacity,
        device=device,
    )
    cache_by_device[device] = _CapacityOwnedTransformerWorkspace(
        row_capacity=required_row_capacity,
        workspace=workspace,
    )
    return workspace


def task_basis_document_execution_workspace(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    *,
    physical_row_capacity: int,
) -> TaskBasisExecutionWorkspace:
    """Own independent carriers for one header-once document execution."""

    device = prepared.rows.values.device
    return TaskBasisExecutionWorkspace(
        encoder=_capacity_owned_transformer_workspace(
            model._encoder_workspace_by_device,
            model.encoder.backbone,
            device,
            physical_row_capacity,
        ),
        epsilon_ztc_encoder=_capacity_owned_transformer_workspace(
            model._epsilon_ztc_encoder_workspace_by_device,
            model.encoder.backbone,
            device,
            physical_row_capacity,
        ),
        decoder=_capacity_owned_transformer_workspace(
            model._decoder_workspace_by_device,
            model.decoder.backbone,
            device,
            physical_row_capacity,
        ),
    )


def epsilon_ztc_execution_workspace(
    model: "TaskBasisSpectralTokenizer",
    inference: EpsilonZTCInferencePlan,
    *,
    physical_row_capacity: int,
) -> PackedCausalTransformerWorkspace:
    """Acquire the capacity-owned epsilon-ZTC execution carrier."""

    return _capacity_owned_transformer_workspace(
        model._epsilon_ztc_encoder_workspace_by_device,
        model.encoder.backbone,
        inference.sequence.sequence_positions.device,
        physical_row_capacity,
    )


def execute_packed_task_basis_forward(
    model: "TaskBasisSpectralTokenizer",
    encoding: TaskBasisEncoding,
    workspace: TaskBasisExecutionWorkspace,
    terminal_consumer: Callable[[TaskBasisDecoderSpanOutput], None],
    *,
    physical_row_capacity: int,
) -> TaskBasisPackedForwardExecution:
    """Execute the one packed encoder/estimator/decoder forward relation.

    The caller consumes the edge field before this bounded encoder/decoder
    continuation. The terminal consumer owns task loss, metric reduction, and
    backward through the connected encoder/decoder graph.
    """

    prepared = encoding.document
    decoding = encoding.decoding
    physical_backbone_call_count = 0
    for decoder_span in packed_causal_spans(decoding.causal_schedule):
        dependency = _prepare_task_basis_encoder_dependency(
            prepared,
            decoding,
            decoder_span,
            physical_row_capacity=physical_row_capacity,
        )
        dependency_spans = tuple(
            TaskBasisDecoderEncoderDependencySpan(
                encoder_span,
                dependency.decoder_body_positions[
                    encoder_span.request_start:encoder_span.request_stop
                ],
            )
            for encoder_span in packed_causal_spans(
                dependency.causal_schedule
            )
        )
        dependency_latent_parts = []
        dependency_body_position_parts = []
        for dependency_span in dependency_spans:
            dependency_latent_parts.append(encode_task_basis_content_dependencies(
                model, prepared, dependency_span.encoder_span,
                workspace.encoder, record_router_loads=True,
            ))
            dependency_body_position_parts.append(dependency_span.decoder_body_positions)
        match tuple(dependency_latent_parts):
            case ():
                selected_content_latents = (
                    model.decoder.metadata_embedding.weight.new_empty(
                        (0, model.config.latent_dim)
                    )
                )
                selected_decoder_body_positions = (
                    decoder_span.input_logical_positions.new_empty(0)
                )
            case latent_parts:
                selected_content_latents = torch.cat(latent_parts)
                selected_decoder_body_positions = torch.cat(
                    tuple(dependency_body_position_parts)
                )
        output = decode_task_basis_document_span(
            model,
            decoding,
            decoder_span,
            workspace.decoder,
            selected_content_latents,
            selected_decoder_body_positions,
        )
        physical_backbone_call_count += len(dependency_spans) + 1
        terminal_consumer(output)
        del dependency_latent_parts, dependency_body_position_parts
        del selected_content_latents, selected_decoder_body_positions
        del output, decoder_span
        del dependency, dependency_spans
    return TaskBasisPackedForwardExecution(
        workspace,
        physical_backbone_call_count,
    )


def allocate_task_basis_optimizer_router_load_counts(
    model: "TaskBasisSpectralTokenizer",
    device: torch.device | str,
) -> TaskBasisOptimizerRouterLoadCounts:
    """Allocate one exact load-count population for an optimizer update."""

    return TaskBasisOptimizerRouterLoadCounts(
        encoder=model.encoder.backbone.allocate_expert_load_counts(
            device=device,
        ),
        decoder=model.decoder.backbone.allocate_expert_load_counts(
            device=device,
        ),
    )


def reset_task_basis_execution_router_load_counts_(
    workspace: TaskBasisExecutionWorkspace,
) -> None:
    """Clear reused physical carriers before one ragged document."""

    reset_packed_causal_transformer_expert_load_counts_(workspace.encoder)
    reset_packed_causal_transformer_expert_load_counts_(
        workspace.epsilon_ztc_encoder
    )
    reset_packed_causal_transformer_expert_load_counts_(workspace.decoder)


def accumulate_task_basis_optimizer_router_load_counts_(
    optimizer_load_counts: TaskBasisOptimizerRouterLoadCounts,
    workspace: TaskBasisExecutionWorkspace,
) -> None:
    """Fold every physical stream call from one document into its update."""

    accumulate_packed_causal_transformer_expert_load_counts_(
        optimizer_load_counts.encoder,
        workspace.encoder,
    )
    accumulate_packed_causal_transformer_expert_load_counts_(
        optimizer_load_counts.encoder,
        workspace.epsilon_ztc_encoder,
    )
    accumulate_packed_causal_transformer_expert_load_counts_(
        optimizer_load_counts.decoder,
        workspace.decoder,
    )


def install_task_basis_optimizer_router_loads_(
    model: "TaskBasisSpectralTokenizer",
    optimizer_load_counts: TaskBasisOptimizerRouterLoadCounts,
) -> None:
    """Install the complete population for the fused optimizer epilogue."""

    install_packed_causal_transformer_optimizer_loads_(
        model.encoder.backbone,
        optimizer_load_counts.encoder,
    )
    install_packed_causal_transformer_optimizer_loads_(
        model.decoder.backbone,
        optimizer_load_counts.decoder,
    )


__all__ = [
    "EpsilonZTCCandidateSpan",
    "EpsilonZTCInferenceInput",
    "EpsilonZTCInferencePlan",
    "EpsilonZTCFieldExecution",
    "TaskBasisExecutionWorkspace",
    "TaskBasisOptimizerRouterLoadCounts",
    "TaskBasisPackedForwardExecution",
    "accumulate_task_basis_optimizer_router_load_counts_",
    "allocate_task_basis_optimizer_router_load_counts",
    "execute_task_basis_autoembedding",
    "decode_task_basis_document_span",
    "decode_task_basis_geometry",
    "embed_task_basis_rows",
    "encode_epsilon_ztc_geometry",
    "encode_epsilon_ztc_span",
    "encode_task_basis_content_dependencies",
    "execute_epsilon_ztc_field",
    "epsilon_ztc_candidate_spans",
    "epsilon_ztc_execution_workspace",
    "execute_shallow_epsilon_ztc_span",
    "execute_packed_task_basis_forward",
    "prepare_epsilon_ztc_inference_plan",
    "prepare_task_basis_document_encoding",
    "reset_task_basis_execution_router_load_counts_",
    "task_basis_decoder_span_execution",
    "task_basis_document_execution_workspace",
    "install_task_basis_optimizer_router_loads_",
]
