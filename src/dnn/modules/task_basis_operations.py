"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
    straight_through_integer_atoms,
)

from src.data.header import (
    BasisAutoembeddingTensorPacket,
    BasisEncoderTensorPacket,
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedEpsilonZTCCandidateEdges,
    PackedEpsilonZTCCensoredSequenceLayout,
    PackedBasisLayout,
    PackedBasisRows,
    PackedCoefficientPopulationSigma,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    TaskBasisNormalizedSpanExecution,
    align_basis_rows,
    basis_complete_row_membership,
    basis_graph_field_document_relation,
    coefficient_population_sigmas,
    exclusive_prefix_offsets,
    grouped_sum,
    index_basis_complete_row_members,
    live_scalar_mask,
    local_causal_cone_starts,
    maximal_capacity_partition,
    packed_owner_ids,
    precondition_coefficient_values,
    prepare_epsilon_ztc_relation,
    prepare_packed_literal_prefix_layout,
    restore_coefficient_values,
    select_basis_layout_positions,
    task_basis_document_continuation_schedule,
)
from .coefficient_projection import autoembed_coefficient_row_live_prefixes
from .packed_causal_transformer import (
    PackedCausalRecomputeSpan,
    PackedCausalTransformerWorkspace,
    accumulate_packed_causal_transformer_expert_load_counts_,
    continue_packed_causal_transformer,
    packed_causal_recompute_span,
    recompute_packed_causal_transformer_without_load_receipt,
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
)
from .task_basis_decoder import (
    TaskBasisDecoderSpanOutput,
    TaskBasisDocumentDecoding,
)
from .task_basis_encoder import (
    PreparedEpsilonZTCEncoding,
    PreparedTaskBasisEncoding,
)
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)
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


class TaskBasisPackedForwardSpan(NamedTuple):
    """One decoded physical span and its exact encoder dependency relation."""

    prepared_encoding: PreparedTaskBasisEncoding
    workspace: TaskBasisExecutionWorkspace
    dependency_spans: tuple[TaskBasisDecoderEncoderDependencySpan, ...]
    decoder_content_leaf: torch.Tensor
    output: TaskBasisDecoderSpanOutput


class TaskBasisPackedForwardExecution(NamedTuple):
    """Receipts retained after one packed coefficient forward execution."""

    workspace: TaskBasisExecutionWorkspace
    physical_backbone_call_count: int


class _CapacityOwnedTransformerWorkspace(NamedTuple):
    row_capacity: int
    workspace: PackedCausalTransformerWorkspace


def _packed_document_offsets(
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    counts = torch.bincount(document_ids, minlength=document_count)
    return exclusive_prefix_offsets(counts)


def _task_basis_geometry_target(
    packet: BasisEncoderTensorPacket,
    sparsity_token_counts: torch.Tensor,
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
    return packet.metadata_img._replace(
        values=geometry_values,
    )


def _project_basis_rows(
    values: torch.Tensor,
    projection_family_ids: torch.Tensor,
    coarsest_projection: "ConfiguredProjection",
    refined_projection: "ConfiguredProjection",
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
    projected = torch.empty_like(values)
    projected.index_copy_(
        0,
        coarsest_positions,
        coarsest_projection(values.index_select(0, coarsest_positions)),
    )
    projected.index_copy_(
        0,
        refined_positions,
        refined_projection(values.index_select(0, refined_positions)),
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
) -> torch.Tensor:
    """Apply explicit row ``c_in`` and shared graph-stage projection scatter."""

    return _embed_task_basis_row_values(
        model,
        values,
        layout.rows.valid_counts,
        layout.projection_family_ids,
        layout.population_sigma_positions,
        layout.population_sigma,
    )


def _embed_task_basis_row_values(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    projection_family_ids: torch.Tensor,
    population_sigma_positions: torch.Tensor,
    population_sigma: PackedCoefficientPopulationSigma,
) -> torch.Tensor:
    """Own the production coefficient row embedding over aligned operands."""

    coarsest_projection = model.encoder.coarsest_basis_row_embedding
    padded = F.pad(
        _normalized_task_basis_values(
            values,
            valid_counts,
            population_sigma_positions,
            population_sigma,
            coarsest_projection.weight.dtype,
        ),
        (0, model.config.hidden_dim - values.shape[1]),
    )
    return _project_basis_rows(
        padded,
        projection_family_ids,
        coarsest_projection,
        model.encoder.refined_basis_row_embedding,
    )


def _unembed_normalized_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    hidden: torch.Tensor,
    layout: PackedBasisLayout,
) -> torch.Tensor:
    """Emit normalized coefficient rows before the literal ``c_out``."""

    coarsest_projection = model.decoder.coarsest_basis_row_unembedding
    return _project_basis_rows(
        hidden.to(dtype=coarsest_projection.weight.dtype),
        layout.projection_family_ids,
        coarsest_projection,
        model.decoder.refined_basis_row_unembedding,
    )


def _select_task_basis_scalar_lanes(
    normalized: torch.Tensor,
    valid_counts: torch.Tensor,
    lane_positions: torch.Tensor,
) -> torch.Tensor:
    selected = normalized.index_select(1, lane_positions).to(torch.float32)
    live = lane_positions[None, :] < valid_counts[:, None]
    return torch.where(live, selected, torch.zeros_like(selected))


def task_basis_normalized_span_execution(
    packet: BasisAutoembeddingTensorPacket,
    normalized_output_values: torch.Tensor,
) -> TaskBasisNormalizedSpanExecution:
    """Bind one backbone output to its singly realized normalized target."""

    return TaskBasisNormalizedSpanExecution(
        packet=packet,
        normalized_target_values=_normalized_task_basis_values(
            packet.values,
            packet.valid_counts,
            packet.population_sigma_positions,
            packet.population_sigma,
            torch.float32,
        ),
        normalized_output_values=normalized_output_values,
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
    normalized = autoembed_coefficient_row_live_prefixes(
        normalized_target_values.to(
            dtype=model.encoder.coarsest_basis_row_embedding.weight.dtype,
        ),
        packet.projection_family_ids,
        model.encoder.coarsest_basis_row_embedding,
        model.encoder.refined_basis_row_embedding,
        model.decoder.coarsest_basis_row_unembedding,
        model.decoder.refined_basis_row_unembedding,
    )
    return TaskBasisNormalizedSpanExecution(
        packet=packet,
        normalized_target_values=normalized_target_values,
        normalized_output_values=_select_task_basis_scalar_lanes(
            normalized,
            packet.valid_counts,
            torch.arange(packet.values.shape[1], device=normalized.device),
        ),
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
    token_ids = sequences[0].token_ids.new_empty(document_offsets[-1])
    preceding = torch.zeros_like(total_lengths)
    for sequence, namespace, sequence_lengths in zip(
        sequences,
        namespaces,
        lengths,
        strict=True,
    ):
        source_documents = packed_owner_ids(sequence.document_offsets)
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

    documents = packed_owner_ids(document_offsets)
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
    document_ids = packed_owner_ids(rows.document_row_offsets)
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


def decode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    layout: PackedBasisLayout,
    complete_layout: PackedBasisLayout,
) -> DecodedTaskBasisMetadata:
    geometry_rvq = model.encoder.metadata_rvq
    geometry_tokens = _geometry_token_documents(
        token_ids,
        document_offsets,
        document_end_token=geometry_rvq.token_layout.document_end,
    )
    decoded_geometry = geometry_rvq.decode(
        geometry_tokens.token_ids,
        geometry_tokens.document_offsets,
    )
    geometry = decoded_geometry._replace(
        values=torch.round(decoded_geometry.values).to(torch.int64),
    )
    return DecodedTaskBasisMetadata(
        geometry=geometry,
        complete_layout=complete_layout,
        layout=layout,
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
    intrinsic_residual = (
        intrinsic.reconstructed_values - packet.intrinsic_sparsity.values.detach()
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
        intrinsic_residual.square().mean(1),
        edge_documents,
        document_count,
    ) * edge_normalization
    realized_targets = (packet.realized_sparsity.values + 1.0) * 0.5
    realized_row_loss = F.binary_cross_entropy_with_logits(
        realized.reconstructed_values,
        realized_targets,
        reduction="none",
    ).mean(1)
    target_present = realized_targets[:, 0] > 0.5
    decoded_present = realized.reconstructed_values[:, 0] > 0
    target_count = grouped_sum(
        target_present.to(torch.float32),
        edge_documents,
        document_count,
    )
    decoded_count = grouped_sum(
        decoded_present.to(torch.float32),
        edge_documents,
        document_count,
    )
    matched_count = grouped_sum(
        (target_present & decoded_present).to(torch.float32),
        edge_documents,
        document_count,
    )
    edge_count = edge_counts.to(torch.float32)
    correct_count = grouped_sum(
        target_present.eq(decoded_present).to(torch.float32),
        edge_documents,
        document_count,
    )
    realized_loss = grouped_sum(
        realized_row_loss,
        edge_documents,
        document_count,
    ) * edge_normalization
    sparsity_metrics = torch.stack(
        (
            intrinsic_loss,
            realized_loss,
            torch.where(
                edge_count > 0,
                correct_count / edge_count.clamp_min(1),
                torch.ones_like(edge_count),
            ),
            torch.where(
                target_count > 0,
                matched_count / target_count.clamp_min(1),
                decoded_count.eq(0).to(torch.float32),
            ),
            torch.where(
                decoded_count > 0,
                matched_count / decoded_count.clamp_min(1),
                target_count.eq(0).to(torch.float32),
            ),
            torch.where(
                edge_count > 0,
                target_count / edge_count.clamp_min(1),
                torch.zeros_like(edge_count),
            ),
            torch.where(
                edge_count > 0,
                decoded_count / edge_count.clamp_min(1),
                torch.zeros_like(edge_count),
            ),
        ),
        dim=1,
    )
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
        sparsity_metric_columns=sparsity_metrics,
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

    encoded = _encode_task_basis_geometry(model, rows)
    return PackedTokenDocuments(
        encoded.token_ids,
        encoded.document_token_offsets,
    )


def _literal_token_document_prefix(
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    prefix_counts: torch.Tensor,
) -> PackedTokenDocuments:
    documents = packed_owner_ids(document_offsets)
    local_ordinals = (
        torch.arange(token_ids.shape[0], device=token_ids.device)
        - document_offsets.index_select(0, documents)
    )
    retained = local_ordinals < prefix_counts.index_select(0, documents)
    return PackedTokenDocuments(
        token_ids=token_ids[retained],
        document_offsets=exclusive_prefix_offsets(prefix_counts),
    )


def _prepare_epsilon_ztc_encoding(
    packet: BasisEncoderTensorPacket,
    metadata: PackedTaskBasisMetadataTokens,
) -> PreparedEpsilonZTCEncoding:
    """Retain the compact geometry/body relation shared by shallow A and B."""

    rate = packet.rate_observations
    relation = prepare_epsilon_ztc_relation(
        packet,
        metadata.geometry_token_counts,
        rate.observed,
        rate.sampled_log_epsilon,
    )
    geometry_tokens = _literal_token_document_prefix(
        metadata.token_ids,
        metadata.document_token_offsets,
        metadata.geometry_token_counts,
    )
    return PreparedEpsilonZTCEncoding(
        relation=relation,
        geometry_token_ids=geometry_tokens.token_ids,
    )


def prepare_task_basis_document_encoding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PreparedTaskBasisEncoding:
    """Prepare one selected document and its literal header exactly once."""

    metadata = encode_task_basis_metadata(model, packet)
    decoded = decode_task_basis_metadata(
        model,
        metadata.token_ids,
        metadata.document_token_offsets,
        packet.content_layout,
        packet.complete_layout,
    )
    aligned = align_basis_rows(
        packet.rows,
        packet.content_layout,
        decoded.layout,
    )
    literal_layout = prepare_packed_literal_prefix_layout(
        metadata.document_token_offsets,
        aligned.layout.document_offsets,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        decoded_metadata=decoded,
        aligned_rows=aligned,
        sequence_layout=literal_layout,
        epsilon_ztc=_prepare_epsilon_ztc_encoding(
            packet,
            metadata,
        ),
    )


class TaskBasisEncoderLatentSpan(NamedTuple):
    """Bounded selected-content latents and their physical replay cost."""

    content_latents: torch.Tensor
    content_row_positions: torch.Tensor
    physical_input_row_count: int


class EpsilonZTCFieldExecution(NamedTuple):
    """One shallow and deep field over the complete packed edge relation."""

    shallow: ContinuousEpsilonZTCField
    deep: ContinuousEpsilonZTCField
    dependency_physical_row_counts: tuple[int, ...]


class EpsilonZTCInferenceInput(NamedTuple):
    """Target-free geometry and coefficient operands for one edge field."""

    sequence: PackedEpsilonZTCCensoredSequenceLayout
    geometry_token_ids: torch.Tensor
    coefficient_rows: BasisAutoembeddingTensorPacket


class TaskBasisDecoderEncoderDependencySpan(NamedTuple):
    """Bounded encoder outputs and their decoder-body scatter positions."""

    encoder_content_row_positions: torch.Tensor
    decoder_body_positions: torch.Tensor


def materialize_task_basis_encoder_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: PackedCausalRecomputeSpan,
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
    body_layout = select_basis_layout_positions(
        prepared.decoded_metadata.layout,
        positions.continuous_row_positions,
    )
    body_rows = embed_task_basis_rows(
        model,
        prepared.aligned_rows.values.index_select(
            0,
            positions.continuous_row_positions,
        ),
        body_layout,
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
    prepared: PreparedTaskBasisEncoding | EpsilonZTCInferenceInput,
    key_physical_positions: torch.Tensor,
) -> torch.Tensor:
    """Embed one bounded censored-stream K/V carrier from compact operands."""

    match prepared:
        case PreparedTaskBasisEncoding(
            aligned_rows=rows,
            decoded_metadata=DecodedTaskBasisMetadata(layout=layout),
            epsilon_ztc=epsilon,
        ):
            sequence = epsilon.relation.sequence
            geometry_token_ids = epsilon.geometry_token_ids
            coefficient_values = rows.values
        case EpsilonZTCInferenceInput(
            sequence,
            geometry_token_ids,
            coefficient_rows,
        ):
            coefficient_values = coefficient_rows.values
            layout = None
    geometry = packed_sorted_relation_intersection(
        sequence.geometry_key_positions,
        key_physical_positions,
    )
    coefficient = packed_sorted_relation_intersection(
        sequence.coefficient_key_positions,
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
            coefficient_embedding = embed_task_basis_rows(
                model,
                coefficient_values.index_select(
                    0,
                    coefficient.source_positions,
                ),
                select_basis_layout_positions(
                    basis_layout,
                    coefficient.source_positions,
                ),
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


def _execute_backbone_logical_receipt(
    backbone: "PackedCausalTransformer",
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    logical_positions: torch.Tensor,
    owned_physical_positions: torch.Tensor,
    materialize_span: Callable[[PackedCausalRecomputeSpan], torch.Tensor],
    *,
    physical_row_capacity: int,
    workspace: PackedCausalTransformerWorkspace,
) -> tuple[int, ...]:
    """Execute one packed logical relation without retaining H-rank outputs."""

    schedule = task_basis_document_continuation_schedule(
        document_ids,
        logical_positions,
        owned_physical_positions,
        physical_row_capacity=physical_row_capacity,
        layer_count=backbone.config.num_layers,
        local_window=backbone.config.attention.context_length,
    )
    physical_row_counts = []
    for owned_start, owned_stop in (
        torch.stack(schedule, dim=1).detach().to("cpu").tolist()
    ):
        recompute_span = packed_causal_recompute_span(
            document_ids,
            document_offsets,
            logical_positions,
            owned_physical_positions[owned_start:owned_stop],
            layer_count=backbone.config.num_layers,
            local_window=backbone.config.attention.context_length,
        )
        owned_hidden = continue_packed_causal_transformer(
            backbone,
            materialize_span(recompute_span),
            recompute_span,
            workspace,
        )
        physical_row_counts.append(
            recompute_span.input_logical_positions.shape[0]
        )
        del owned_hidden, recompute_span
    return tuple(physical_row_counts)


def encode_task_basis_content_dependencies(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    content_row_positions: torch.Tensor,
    workspace: PackedCausalTransformerWorkspace,
) -> TaskBasisEncoderLatentSpan:
    """Recompute only selected encoder outputs needed by one decoder span."""

    match content_row_positions.shape[0]:
        case 0:
            return TaskBasisEncoderLatentSpan(
                content_latents=(
                    model.encoder.metadata_embedding.weight.new_empty(
                        (0, model.config.latent_dim)
                    )
                ),
                content_row_positions=content_row_positions,
                physical_input_row_count=0,
            )
        case _:
            pass
    layout = prepared.sequence_layout
    owned_physical_positions = layout.continuous_positions.index_select(
        0,
        content_row_positions,
    )
    backbone = model.encoder.backbone
    recompute_span = packed_causal_recompute_span(
        layout.document_ids,
        layout.document_offsets,
        layout.local_ordinals,
        owned_physical_positions,
        layer_count=backbone.config.num_layers,
        local_window=backbone.config.attention.context_length,
    )
    hidden = recompute_packed_causal_transformer_without_load_receipt(
        backbone,
        materialize_task_basis_encoder_span(
            model,
            prepared,
            recompute_span,
        ),
        recompute_span,
        workspace,
    )
    return TaskBasisEncoderLatentSpan(
        content_latents=model.encoder.latent_projection(hidden),
        content_row_positions=content_row_positions,
        physical_input_row_count=(
            recompute_span.input_logical_positions.shape[0]
        ),
    )


def execute_epsilon_ztc_field(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding | EpsilonZTCInferenceInput,
    workspace: PackedCausalTransformerWorkspace,
) -> EpsilonZTCFieldExecution:
    """Evaluate every present edge in one ragged causal-attention call."""

    match prepared:
        case PreparedTaskBasisEncoding(epsilon_ztc=epsilon):
            sequence = epsilon.relation.sequence
        case EpsilonZTCInferenceInput(sequence=sequence):
            pass
    key_positions = torch.arange(
        sequence.sequence_positions.shape[0],
        dtype=torch.int64,
        device=sequence.sequence_positions.device,
    )
    backbone = model.encoder.backbone
    span = packed_causal_recompute_span(
        sequence.document_ids,
        sequence.document_offsets,
        sequence.sequence_positions,
        key_positions,
        layer_count=backbone.config.num_layers,
        local_window=backbone.config.attention.context_length,
    )
    raw_rows = materialize_epsilon_ztc_key_rows(
        model,
        prepared,
        span.input_physical_positions,
    )
    attention_mask = build_epsilon_ztc_cross_attention_mask(
        sequence,
        context_length=(
            model.config.epsilon_ztc_estimator.attention.context_length
        ),
        query_block_size=(
            model.config.epsilon_ztc_estimator.query_block_size
        ),
        key_block_size=(
            model.config.epsilon_ztc_estimator.key_block_size
        ),
    )
    shallow = model.encoder.epsilon_ztc_shallow(
        raw_rows,
        sequence,
        attention_mask,
    )
    deep_states = continue_packed_causal_transformer(
        backbone,
        raw_rows,
        span,
        workspace,
    )
    deep = model.encoder.epsilon_ztc_deep(
        deep_states,
        sequence,
        attention_mask,
    )
    return EpsilonZTCFieldExecution(
        shallow=shallow,
        deep=deep,
        dependency_physical_row_counts=(
            span.input_logical_positions.shape[0],
        ),
    )


def prepare_task_basis_document_decoding(
    prepared: PreparedTaskBasisEncoding,
) -> TaskBasisDocumentDecoding:
    """Reuse the once-decoded header and retain a bounded decoder relation."""

    metadata = prepared.metadata_tokens
    decoded = prepared.decoded_metadata
    selected_order = torch.argsort(
        decoded.layout.complete_row_storage_positions
    )
    return TaskBasisDocumentDecoding(
        metadata=decoded,
        metadata_tokens=metadata,
        sequence_layout=prepare_packed_literal_prefix_layout(
            metadata.document_token_offsets,
            decoded.complete_layout.rows.document_offsets,
        ),
        selected_content_layout=select_basis_layout_positions(
            decoded.layout,
            selected_order,
        ),
        selected_encoder_body_positions=selected_order,
    )


def task_basis_decoder_encoder_dependency_spans(
    model: "TaskBasisSpectralTokenizer",
    prepared_encoding: PreparedTaskBasisEncoding,
    prepared_decoding: TaskBasisDocumentDecoding,
    decoder_span: PackedCausalRecomputeSpan,
    *,
    physical_row_capacity: int,
) -> tuple[TaskBasisDecoderEncoderDependencySpan, ...]:
    """Partition selected decoder inputs by exact encoder raw reachability."""

    decoder_positions = packed_literal_prefix_span_positions(
        prepared_decoding.sequence_layout,
        decoder_span.input_physical_positions,
    )
    body_ordinals = decoder_positions.continuous_row_positions
    complete_storage_positions = (
        prepared_decoding.metadata.complete_layout.complete_row_storage_positions
    )
    target_storage_positions = complete_storage_positions.index_select(
        0,
        body_ordinals,
    )
    selected_storage_positions = (
        prepared_decoding.selected_content_layout.complete_row_storage_positions
    )
    membership = basis_complete_row_membership(
        index_basis_complete_row_members(selected_storage_positions),
        target_storage_positions,
    )
    decoder_body_positions = membership.request_positions
    selected_positions = membership.member_positions
    encoder_body_positions = (
        prepared_decoding.selected_encoder_body_positions.index_select(
            0,
            selected_positions,
        )
    )
    encoder_order = torch.argsort(encoder_body_positions, stable=True)
    ordered_encoder_positions = encoder_body_positions.index_select(
        0,
        encoder_order,
    )
    ordered_decoder_positions = decoder_body_positions.index_select(
        0,
        encoder_order,
    )
    backbone = model.encoder.backbone
    encoder_layout = prepared_encoding.sequence_layout
    owned_physical = encoder_layout.continuous_positions.index_select(
        0,
        ordered_encoder_positions,
    )
    cone_starts = local_causal_cone_starts(
        encoder_layout.document_ids,
        encoder_layout.local_ordinals,
        layer_count=backbone.config.num_layers,
        local_window=backbone.config.attention.context_length,
    )
    span_starts, span_stops = maximal_capacity_partition(
        cone_starts,
        owned_physical,
        physical_row_capacity=physical_row_capacity,
    )
    return tuple(
        TaskBasisDecoderEncoderDependencySpan(
            encoder_content_row_positions=(
                ordered_encoder_positions[start:stop]
            ),
            decoder_body_positions=ordered_decoder_positions[start:stop],
        )
        for start, stop in zip(
            span_starts.tolist(),
            span_stops.tolist(),
            strict=True,
        )
    )


def materialize_task_basis_decoder_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisDocumentDecoding,
    span: PackedCausalRecomputeSpan,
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
    span: PackedCausalRecomputeSpan,
    workspace: PackedCausalTransformerWorkspace,
    selected_content_latents: torch.Tensor,
    selected_decoder_body_positions: torch.Tensor,
) -> TaskBasisDecoderSpanOutput:
    """Continue one decoder stream and restore only newly owned body rows."""

    complete_layout = prepared.metadata.complete_layout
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
    )
    owned_input_physical_positions = span.input_physical_positions.index_select(
        0,
        span.owned_physical_positions,
    )
    owned_positions = packed_literal_prefix_span_positions(
        prepared.sequence_layout,
        owned_input_physical_positions,
    )
    owned_hidden_rows = owned_hidden.index_select(
        0,
        owned_positions.continuous_physical_positions,
    )
    owned_layout = select_basis_layout_positions(
        complete_layout,
        owned_positions.continuous_row_positions,
    )
    normalized = _unembed_normalized_task_basis_rows(
        model,
        owned_hidden_rows,
        owned_layout,
    )
    lane_positions = torch.arange(
        normalized.shape[1],
        device=normalized.device,
    )
    source_lane_positions = lane_positions[
        lane_positions < complete_layout.rows.valid_counts.max()
    ]
    normalized_values = _select_task_basis_scalar_lanes(
        normalized,
        owned_layout.rows.valid_counts,
        source_lane_positions,
    )
    population_sigmas = coefficient_population_sigmas(
        owned_layout.population_sigma,
        owned_layout.population_sigma_positions,
        normalized_values,
    )
    return TaskBasisDecoderSpanOutput(
        layout=owned_layout,
        normalized_values=normalized_values,
        values=restore_coefficient_values(
            normalized_values,
            population_sigmas,
        ),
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

    device = prepared.aligned_rows.values.device
    epsilon_row_capacity = max(
        physical_row_capacity,
        prepared.epsilon_ztc.relation.sequence.sequence_positions.shape[0],
    )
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
            epsilon_row_capacity,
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
    inference: EpsilonZTCInferenceInput,
) -> PackedCausalTransformerWorkspace:
    """Allocate the one complete ragged edge-field execution carrier."""

    return _capacity_owned_transformer_workspace(
        model._epsilon_ztc_encoder_workspace_by_device,
        model.encoder.backbone,
        inference.sequence.sequence_positions.device,
        inference.sequence.sequence_positions.shape[0],
    )


def execute_packed_task_basis_forward(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    workspace: TaskBasisExecutionWorkspace,
    epsilon_ztc: EpsilonZTCFieldExecution,
    terminal_consumer: Callable[[TaskBasisPackedForwardSpan], int],
    *,
    physical_row_capacity: int,
) -> TaskBasisPackedForwardExecution:
    """Execute the one packed encoder/estimator/decoder forward relation.

    The caller consumes the edge field before this bounded encoder/decoder
    continuation. The terminal consumer owns task loss, metric reduction, and
    any backward replay.
    """

    encoder_layout = prepared.sequence_layout
    with torch.no_grad():
        encoder_physical_row_counts = _execute_backbone_logical_receipt(
            model.encoder.backbone,
            encoder_layout.document_ids,
            encoder_layout.document_offsets,
            encoder_layout.local_ordinals,
            encoder_layout.continuous_positions,
            lambda span: materialize_task_basis_encoder_span(
                model,
                prepared,
                span,
            ),
            physical_row_capacity=physical_row_capacity,
            workspace=workspace.encoder,
        )
    decoding = prepare_task_basis_document_decoding(prepared)
    decoder_layout = decoding.sequence_layout
    decoder_backbone = model.decoder.backbone
    schedule = task_basis_document_continuation_schedule(
        decoder_layout.document_ids,
        decoder_layout.local_ordinals,
        decoder_layout.continuous_positions,
        physical_row_capacity=physical_row_capacity,
        layer_count=decoder_backbone.config.num_layers,
        local_window=decoder_backbone.config.attention.context_length,
    )
    physical_backbone_call_count = (
        len(encoder_physical_row_counts)
        + len(epsilon_ztc.dependency_physical_row_counts)
    )
    for owned_body_start, owned_body_stop in torch.stack(
        schedule,
        dim=1,
    ).detach().to("cpu").tolist():
        decoder_span = packed_causal_recompute_span(
            decoder_layout.document_ids,
            decoder_layout.document_offsets,
            decoder_layout.local_ordinals,
            decoder_layout.continuous_positions[
                owned_body_start:owned_body_stop
            ],
            layer_count=decoder_backbone.config.num_layers,
            local_window=decoder_backbone.config.attention.context_length,
        )
        dependency_spans = task_basis_decoder_encoder_dependency_spans(
            model,
            prepared,
            decoding,
            decoder_span,
            physical_row_capacity=physical_row_capacity,
        )
        dependency_latent_parts = []
        dependency_body_position_parts = []
        with torch.no_grad():
            for dependency_span in dependency_spans:
                dependency = encode_task_basis_content_dependencies(
                    model,
                    prepared,
                    dependency_span.encoder_content_row_positions,
                    workspace.encoder,
                )
                dependency_latent_parts.append(
                    dependency.content_latents.detach()
                )
                dependency_body_position_parts.append(
                    dependency_span.decoder_body_positions
                )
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
        decoder_content_leaf = selected_content_latents.detach().requires_grad_(
            torch.is_grad_enabled()
        )
        output = decode_task_basis_document_span(
            model,
            decoding,
            decoder_span,
            workspace.decoder,
            decoder_content_leaf,
            selected_decoder_body_positions,
        )
        physical_backbone_call_count += (
            len(dependency_spans)
            + 1
            + terminal_consumer(
                TaskBasisPackedForwardSpan(
                    prepared,
                    workspace,
                    dependency_spans,
                    decoder_content_leaf,
                    output,
                )
            )
        )
        del dependency_latent_parts, dependency_body_position_parts
        del selected_content_latents, selected_decoder_body_positions
        del decoder_content_leaf, output, decoder_span, dependency_spans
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
    "EpsilonZTCInferenceInput",
    "EpsilonZTCFieldExecution",
    "TaskBasisExecutionWorkspace",
    "TaskBasisOptimizerRouterLoadCounts",
    "TaskBasisPackedForwardExecution",
    "TaskBasisPackedForwardSpan",
    "accumulate_task_basis_optimizer_router_load_counts_",
    "allocate_task_basis_optimizer_router_load_counts",
    "execute_task_basis_autoembedding",
    "decode_task_basis_document_span",
    "embed_task_basis_rows",
    "encode_epsilon_ztc_geometry",
    "encode_task_basis_content_dependencies",
    "execute_epsilon_ztc_field",
    "epsilon_ztc_execution_workspace",
    "execute_packed_task_basis_forward",
    "prepare_task_basis_document_decoding",
    "prepare_task_basis_document_encoding",
    "reset_task_basis_execution_router_load_counts_",
    "task_basis_normalized_span_execution",
    "task_basis_document_execution_workspace",
    "task_basis_decoder_encoder_dependency_spans",
    "install_task_basis_optimizer_router_loads_",
]
