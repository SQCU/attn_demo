"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from collections.abc import Callable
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
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedEpsilonZTCCensoredSequenceLayout,
    PackedBasisLayout,
    PackedBasisEncoderPackets,
    PackedBasisRows,
    PackedCoefficientPreconditioning,
    PackedCoefficientPatches,
    PackedCoefficientPopulationSigma,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    TaskBasisNormalizedSpanExecution,
    basis_geometry_with_ordering,
    basis_graph_field_document_relation,
    coefficient_patch_members,
    coefficient_population_sigmas,
    exclusive_prefix_offsets,
    grouped_sum,
    live_scalar_mask,
    pack_coefficient_patch_values,
    packed_owner_ids,
    precondition_coefficient_values,
    prepare_coefficient_patches,
    prepare_packed_literal_prefix_layout,
    prepend_epsilon_ztc_geometry,
    task_basis_autoembedding_packet,
    unpack_coefficient_patch_values,
)
from .coefficient_projection import autoembed_coefficient_row_live_prefixes, scale_coefficient_projection
from .epsilon_ztc_estimator import (
    ContinuousEpsilonZTCField,
    EpsilonZTCAttentionContext,
    build_epsilon_ztc_cross_attention_mask,
    epsilon_ztc_log_field_error,
)
from .packed_causal_transformer import (
    PackedCausalSpan,
    PackedCausalTransformerWorkspace,
    accumulate_packed_causal_transformer_expert_load_counts_,
    execute_packed_causal_transformer,
    install_packed_causal_transformer_optimizer_loads_,
    packed_causal_document_span,
    reset_packed_causal_transformer_expert_load_counts_,
)
from .packed_literal_prefix import (
    PackedLiteralPrefixSpanPositions,
    packed_literal_prefix_span_positions,
    packed_sorted_relation_intersection,
)
from .task_basis_graph_field_rvq import PackedTokenDocuments
from .task_basis_modules import (
    PackedTaskBasisMetadataTokens,
    PreparedEpsilonZTCEncoding,
    PreparedTaskBasisEncoding,
    TaskBasisDecoderSpanOutput,
    TaskBasisEncoding,
)

if TYPE_CHECKING:
    from de_fault_transformer.factorized_projection import ConfiguredProjection

    from .packed_causal_transformer import PackedCausalTransformer
    from .task_basis_modules import TaskBasisSpectralTokenizer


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


class EpsilonZTCFieldExecution(NamedTuple):
    """One deep field and execution receipt over the packed edge relation."""

    deep: ContinuousEpsilonZTCField
    backbone_call_count: int


class EpsilonZTCInferencePlan(NamedTuple):
    """Target-free geometry and coefficient operands for one edge field."""

    sequence: PackedEpsilonZTCCensoredSequenceLayout
    geometry_token_ids: torch.Tensor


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
    sequence: EpsilonZTCAttentionContext
    block_mask: BlockMask


def _task_basis_geometry_target(
    packet: BasisEncoderTensorPacket,
    sparsity_token_counts: torch.Tensor,
    coefficients_per_patch: int,
) -> PackedIntegerDescriptorRows:
    """Form the exact integer header transmitted by this packet."""

    geometry_values = packet.metadata_img.values.clone()
    summary_positions = packet.metadata_img.document_row_offsets[:-1]
    geometry_values[summary_positions, SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN] = sparsity_token_counts[:, 0]
    geometry_values[summary_positions, SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN] = sparsity_token_counts[:, 1]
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
    row_positions = torch.arange(values.shape[0], dtype=torch.int64, device=values.device)
    projected = values.new_empty(values.shape[0], output_lane_count)
    for family_id, projection in (
        (COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID, coarsest_projection),
        (REFINED_BASIS_ROW_PROJECTION_FAMILY_ID, refined_projection),
    ):
        positions = row_positions[projection_family_ids == family_id]
        projected.index_copy_(0, positions, projection(values.index_select(0, positions), output_lane_count))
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
    sigmas = coefficient_population_sigmas(population_sigma, population_sigma_positions, values)
    return torch.where(live, precondition_coefficient_values(values, sigmas), torch.zeros_like(values)).to(dtype=dtype)


def _embed_packed_values(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    owners: torch.Tensor,
    slots: torch.Tensor,
    patch_count: int,
    coefficients_per_patch: int,
    input_lane_counts: torch.Tensor,
    projection_family_ids: torch.Tensor,
    population_sigma_positions: torch.Tensor,
    population_sigma: PackedCoefficientPopulationSigma,
) -> torch.Tensor:
    coarsest = model.encoder.coarsest_basis_row_embedding
    normalized = _normalized_task_basis_values(
        values, valid_counts, population_sigma_positions, population_sigma, coarsest.weight.dtype,
    )
    packed = pack_coefficient_patch_values(normalized, valid_counts, owners, slots, patch_count, coefficients_per_patch)
    scaled = scale_coefficient_projection(
        packed, input_lane_counts, coarsest.weight.shape[1], model.config.coefficient_projection_gain_exponent,
    )
    return _project_basis_rows(
        scaled, projection_family_ids, coarsest, model.encoder.refined_basis_row_embedding, model.config.hidden_dim,
    )


def _merge_projected_rows(
    weight: torch.Tensor,
    row_count: int,
    hidden_dim: int,
    first_positions: torch.Tensor,
    first_rows: torch.Tensor,
    second_positions: torch.Tensor,
    second_rows: torch.Tensor,
) -> torch.Tensor:
    raw = weight.new_empty(row_count, hidden_dim)
    raw.index_copy_(0, first_positions, first_rows.to(raw.dtype))
    raw.index_copy_(0, second_positions, second_rows.to(raw.dtype))
    return raw


def embed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
    layout: PackedBasisLayout,
    patches: PackedCoefficientPatches,
    patch_positions: torch.Tensor,
) -> torch.Tensor:
    """Project prepared patch membership without rebuilding row identities."""

    positions, owners = coefficient_patch_members(patches, patch_positions)
    cpp = patches.coefficients_per_patch
    return _embed_packed_values(
        model,
        values.index_select(0, positions),
        layout.rows.valid_counts.index_select(0, positions),
        owners,
        patches.row_slots.index_select(0, positions),
        patch_positions.shape[0],
        cpp,
        layout.rows.valid_counts.index_select(0, patches.row_offsets.index_select(0, patch_positions)) * cpp,
        patches.projection_family_ids.index_select(0, patch_positions),
        layout.population_sigma_positions.index_select(0, positions),
        layout.population_sigma,
    )


def task_basis_decoder_span_execution(
    target_values: torch.Tensor,
    output: TaskBasisDecoderSpanOutput,
) -> TaskBasisNormalizedSpanExecution:
    """Bind one decoder output to its singly realized normalized target."""

    layout = output.layout
    packet = task_basis_autoembedding_packet(
        PackedBasisRows(target_values, layout.rows),
        PackedCoefficientPreconditioning(layout.population_sigma, layout.population_sigma_positions),
    )
    return TaskBasisNormalizedSpanExecution(
        packet=packet,
        normalized_target_values=_normalized_task_basis_values(
            packet.values, packet.valid_counts, packet.population_sigma_positions,
            packet.population_sigma, torch.float32,
        ),
        normalized_output_values=output.normalized_values,
    )


def execute_task_basis_autoembedding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisAutoembeddingTensorPacket,
) -> TaskBasisNormalizedSpanExecution:
    """Compose production affines and retain their one normalized target."""

    normalized_target = _normalized_task_basis_values(
        packet.values, packet.valid_counts, packet.population_sigma_positions, packet.population_sigma, torch.float32,
    )
    cpp = model.config.coefficients_per_patch
    patches = prepare_coefficient_patches(
        packet.document_ids, packet.document_offsets, packet.complete_row_positions,
        packet.projection_family_ids, packet.root_span_positions, packet.refinement_stages, cpp,
    )
    packed = pack_coefficient_patch_values(
        normalized_target.to(model.encoder.coarsest_basis_row_embedding.weight.dtype),
        packet.valid_counts, patches.row_patch_positions, patches.row_slots,
        patches.document_ids.shape[0], patches.coefficients_per_patch,
    )
    normalized = autoembed_coefficient_row_live_prefixes(
        packed, patches.projection_family_ids,
        packet.valid_counts.index_select(0, patches.row_offsets[:-1]) * patches.coefficients_per_patch,
        model.encoder.coarsest_basis_row_embedding, model.encoder.refined_basis_row_embedding,
        model.decoder.coarsest_basis_row_unembedding, model.decoder.refined_basis_row_unembedding,
        model.config.coefficient_projection_gain_exponent,
    )
    return TaskBasisNormalizedSpanExecution(
        packet=packet,
        normalized_target_values=normalized_target,
        normalized_output_values=unpack_coefficient_patch_values(
            normalized, packet.valid_counts, patches.row_patch_positions,
            patches.row_slots, patches.coefficients_per_patch,
        ).to(torch.float32),
    )


def unembed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    states: torch.Tensor,
    projection_family_ids: torch.Tensor,
    input_lane_counts: torch.Tensor,
    output_lane_count: int,
) -> torch.Tensor:
    """Apply the shared production unembedding and reciprocal lane gain."""

    projected = _project_basis_rows(
        states, projection_family_ids,
        model.decoder.coarsest_basis_row_unembedding,
        model.decoder.refined_basis_row_unembedding,
        output_lane_count,
    )
    return scale_coefficient_projection(
        projected, input_lane_counts,
        model.encoder.coarsest_basis_row_embedding.weight.shape[1],
        -model.config.coefficient_projection_gain_exponent,
    )


def _concatenate_document_token_sequences(
    sequences: tuple[PackedTokenDocuments, ...],
    namespaces: tuple[int, ...],
) -> PackedTokenDocuments:
    """Concatenate the declared token spans in literal sequence order."""

    lengths = torch.stack(tuple(s.document_offsets.diff() for s in sequences))
    total_lengths = lengths.sum(0)
    document_offsets = exclusive_prefix_offsets(total_lengths)
    # RVQ token carriers can retain unused capacity after their logical prefix.
    # Read the three live extents together; carrier shape is not token count.
    row_counts = torch.stack(tuple(s.document_offsets[-1] for s in sequences)).tolist()
    token_ids = sequences[0].token_ids.new_empty(sum(row_counts))
    preceding = torch.zeros_like(total_lengths)
    for sequence, namespace, sequence_lengths, row_count in zip(sequences, namespaces, lengths, row_counts, strict=True):
        source_documents = packed_owner_ids(sequence.document_offsets, row_count=row_count)
        source_positions = torch.arange(source_documents.shape[0], device=token_ids.device)
        destinations = (
            document_offsets.index_select(0, source_documents)
            + preceding.index_select(0, source_documents)
            + source_positions - sequence.document_offsets.index_select(0, source_documents)
        )
        token_ids.index_copy_(0, destinations, sequence.token_ids.index_select(0, source_positions) + namespace)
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
    local_ordinals = torch.arange(token_ids.shape[0], device=token_ids.device) - document_offsets.index_select(0, documents)
    document_count = document_offsets.shape[0] - 1
    candidates = torch.where(token_ids.eq(document_end_token), local_ordinals, torch.full_like(local_ordinals, token_ids.shape[0]))
    terminals = torch.full((document_count,), token_ids.shape[0], dtype=torch.int64, device=token_ids.device).scatter_reduce(
        0, documents, candidates, reduce="amin", include_self=True,
    )
    active = local_ordinals <= terminals.index_select(0, documents)
    return PackedTokenDocuments(token_ids[active], exclusive_prefix_offsets(torch.bincount(documents[active], minlength=document_count)))


def _graph_field_rvq_fit_contribution(row_fit_numerators: torch.Tensor, field) -> torch.Tensor:
    """Reduce one complete graph-field RVQ objective by document."""

    documents, offsets = basis_graph_field_document_relation(field)
    document_count = offsets.shape[0] - 1
    source = field.values.detach().to(torch.float32)
    numerators = grouped_sum(row_fit_numerators, documents, document_count)
    square_sums = grouped_sum(source.square().sum(1), documents, document_count)
    denominators = torch.maximum(square_sums, offsets.diff().to(torch.float32) * source.shape[1]).clamp_min(1.0)
    return (numerators / denominators).sum()


def _geometry_rvq_fit_contribution(module, rows: PackedIntegerDescriptorRows, encoded) -> torch.Tensor:
    """Reduce learned-stage fit as one normalized term per document."""

    residual = rows.values.to(torch.int64)
    row_fit_numerator = rows.values.new_zeros(rows.values.shape[0], dtype=torch.float32)
    row_fit_count = torch.zeros_like(row_fit_numerator)
    for stage_index, codebook in enumerate(module.codebooks):
        selected_ids = encoded.stage_indices[:, stage_index]
        atom_ste = straight_through_integer_atoms(codebook).index_select(0, selected_ids)
        atom_int = torch.round(codebook.detach()).to(torch.int64).index_select(0, selected_ids)
        active = encoded.stage_counts > stage_index
        source = residual.detach().to(torch.float32)
        residual = torch.where(active[:, None], residual - atom_int, residual)
        row_fit = (atom_ste.to(torch.float32) - source).square().mean(1) / source.square().mean(1).clamp_min(1.0)
        active_float = active.to(torch.float32)
        row_fit_numerator = row_fit_numerator + row_fit * active_float
        row_fit_count = row_fit_count + active_float
    document_count = rows.document_row_offsets.shape[0] - 1
    document_ids = packed_owner_ids(rows.document_row_offsets, row_count=rows.values.shape[0])
    num = grouped_sum(row_fit_numerator, document_ids, document_count)
    den = grouped_sum(row_fit_count, document_ids, document_count)
    return torch.where(den > 0, num / den.clamp_min(1.0), torch.zeros_like(num)).sum()


def decode_task_basis_geometry(
    model: "TaskBasisSpectralTokenizer",
    metadata: PackedTaskBasisMetadataTokens,
) -> PackedIntegerDescriptorRows:
    """Decode integer geometry only at an evaluation boundary."""

    geometry_rvq = model.encoder.metadata_rvq
    tokens = _geometry_token_documents(
        metadata.token_ids, metadata.document_token_offsets, document_end_token=geometry_rvq.token_layout.document_end,
    )
    decoded = geometry_rvq.decode(tokens.token_ids, tokens.document_offsets)
    return decoded._replace(values=torch.round(decoded.values).to(torch.int64))


def _encode_task_basis_geometry(model: "TaskBasisSpectralTokenizer", rows: PackedIntegerDescriptorRows):
    """Run the production geometry RVQ over one packed metadata image."""

    n = rows.values.shape[0]
    dev = rows.values.device
    return model.encoder.metadata_rvq(
        rows,
        torch.full((n,), model.config.metadata_rvq_stage_count, dtype=torch.int64, device=dev),
        torch.ones((n,), dtype=torch.bool, device=dev),
    )


def encode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PackedTaskBasisMetadataTokens:
    geometry_rvq = model.encoder.metadata_rvq
    intrinsic_rvq = model.encoder.intrinsic_sparsity_rvq
    realized_rvq = model.encoder.realized_sparsity_rvq
    intrinsic_ns = geometry_rvq.token_layout.vocabulary_limit
    intrinsic = intrinsic_rvq(packet.intrinsic_sparsity)
    realized = realized_rvq(packet.realized_sparsity)
    sparsity_counts = torch.stack((intrinsic.code.document_offsets.diff(), realized.code.document_offsets.diff()), dim=1)
    rows = _task_basis_geometry_target(packet, sparsity_counts, model.config.coefficients_per_patch)
    geometry = _encode_task_basis_geometry(model, rows)
    literal = _concatenate_document_token_sequences(
        (
            PackedTokenDocuments(geometry.token_ids, geometry.document_token_offsets),
            PackedTokenDocuments(intrinsic.code.token_ids, intrinsic.code.document_offsets),
            PackedTokenDocuments(realized.code.token_ids, realized.code.document_offsets),
        ),
        (0, intrinsic_ns, intrinsic_ns + intrinsic_rvq.vocabulary_size),
    )
    edge_documents, edge_offsets = basis_graph_field_document_relation(packet.intrinsic_sparsity)
    document_count = edge_offsets.shape[0] - 1
    edge_norm = edge_offsets.diff().clamp_min(1).to(torch.float32).reciprocal()
    intrinsic_err = epsilon_ztc_log_field_error(intrinsic.reconstructed_values, packet.intrinsic_sparsity.values.detach())
    realized_row_loss = F.binary_cross_entropy_with_logits(
        realized.reconstructed_values, (packet.realized_sparsity.values + 1.0) * 0.5, reduction="none",
    ).mean(1)
    return PackedTaskBasisMetadataTokens(
        token_ids=literal.token_ids,
        document_token_offsets=literal.document_offsets,
        geometry_token_counts=geometry.document_token_offsets.diff(),
        geometry_rvq_fit_contribution=_geometry_rvq_fit_contribution(geometry_rvq, rows, geometry),
        graph_field_rvq_fit_contribution=(
            _graph_field_rvq_fit_contribution(intrinsic.row_fit_numerators, packet.intrinsic_sparsity)
            + _graph_field_rvq_fit_contribution(realized.row_fit_numerators, packet.realized_sparsity)
        ),
        intrinsic_sparsity_fit_contribution=grouped_sum(intrinsic_err.mean(1), edge_documents, document_count) * edge_norm,
        realized_sparsity_fit_contribution=grouped_sum(realized_row_loss, edge_documents, document_count) * edge_norm,
    )


def encode_epsilon_ztc_geometry(
    model: "TaskBasisSpectralTokenizer",
    rows: PackedIntegerDescriptorRows,
) -> PackedTokenDocuments:
    """Encode target-free geometry through the production metadata RVQ."""

    empty = rows.document_row_offsets.new_empty(0)
    encoded = _encode_task_basis_geometry(
        model, basis_geometry_with_ordering(rows, model.config.coefficients_per_patch, empty, empty),
    )
    return PackedTokenDocuments(encoded.token_ids, encoded.document_token_offsets)


def prepare_task_basis_document_encoding(
    model: "TaskBasisSpectralTokenizer",
    packed: PackedBasisEncoderPackets,
) -> TaskBasisEncoding:
    """Prepare one selected document and its releasable edge relation once."""

    packet = packed.encoder
    layout = packet.content_layout
    metadata = encode_task_basis_metadata(model, packet)
    patches = prepare_coefficient_patches(
        layout.rows.document_ids, layout.rows.document_offsets, layout.rows.complete_row_positions,
        layout.projection_family_ids, layout.rows.root_span_positions, layout.rows.refinement_stages,
        model.config.coefficients_per_patch,
    )
    literal_layout = prepare_packed_literal_prefix_layout(
        metadata.document_token_offsets, patches.document_offsets,
        metadata.token_ids.shape[0], patches.document_ids.shape[0],
    )
    geometry_tokens = encode_epsilon_ztc_geometry(model, packet.metadata_img)
    epsilon_ztc = PreparedEpsilonZTCEncoding(
        prepend_epsilon_ztc_geometry(packet.epsilon_ztc, geometry_tokens.document_offsets.diff()),
        geometry_tokens.token_ids,
    )
    return TaskBasisEncoding(
        PreparedTaskBasisEncoding(metadata, layout, packet.rows, patches, packet.rows.values.shape[1], literal_layout),
        epsilon_ztc,
    )


def materialize_task_basis_encoder_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: PackedCausalSpan,
) -> torch.Tensor:
    """Embed only the header/body rows in one exact encoder dependency cone."""

    positions = packed_literal_prefix_span_positions(prepared.sequence_layout, span.input_physical_positions)
    header_rows = model.encoder.metadata_embedding(prepared.metadata_tokens.token_ids.index_select(0, positions.literal_row_positions))
    body_rows = embed_task_basis_rows(model, prepared.rows.values, prepared.layout, prepared.patches, positions.continuous_row_positions)
    return _merge_projected_rows(
        model.encoder.metadata_embedding.weight, span.input_physical_positions.shape[0], model.config.hidden_dim,
        positions.literal_physical_positions, header_rows, positions.continuous_physical_positions, body_rows,
    )


def materialize_epsilon_ztc_key_rows(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisEncoding | EpsilonZTCInferenceInput,
    key_physical_positions: torch.Tensor,
) -> torch.Tensor:
    """Embed one bounded censored-stream K/V carrier from compact operands."""

    match prepared:
        case TaskBasisEncoding(document=PreparedTaskBasisEncoding(rows=rows, layout=layout), epsilon_ztc=epsilon):
            sequence, geometry_token_ids = epsilon.relation.sequence, epsilon.geometry_token_ids
            values, key_positions, row_src, meta_src = rows.values, sequence.coefficient_key_positions, layout.rows, layout
        case EpsilonZTCInferenceInput(EpsilonZTCInferencePlan(sequence=sequence, geometry_token_ids=geometry_token_ids), key_positions, coeff_rows):
            values, row_src, meta_src = coeff_rows.values, coeff_rows, coeff_rows
    geometry = packed_sorted_relation_intersection(sequence.geometry_key_positions, key_physical_positions)
    coefficient = packed_sorted_relation_intersection(key_positions, key_physical_positions)
    pos = coefficient.source_positions
    cpp = model.config.coefficients_per_patch
    valid_counts = row_src.valid_counts.index_select(0, pos)
    coeff_rows_embedded = _embed_packed_values(
        model, values.index_select(0, pos), valid_counts,
        torch.arange(pos.shape[0], device=pos.device),
        row_src.complete_row_positions.index_select(0, pos) % cpp,
        pos.shape[0], cpp, valid_counts * cpp,
        meta_src.projection_family_ids.index_select(0, pos),
        meta_src.population_sigma_positions.index_select(0, pos),
        meta_src.population_sigma,
    )
    geometry_rows = model.encoder.metadata_embedding(geometry_token_ids.index_select(0, geometry.source_positions))
    return _merge_projected_rows(
        model.encoder.metadata_embedding.weight, key_physical_positions.shape[0], model.config.hidden_dim,
        geometry.query_positions, geometry_rows, coefficient.query_positions, coeff_rows_embedded,
    )


def encode_task_basis_content_dependencies(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: PackedCausalSpan,
    workspace: PackedCausalTransformerWorkspace,
    *,
    record_router_loads: bool,
) -> torch.Tensor:
    """Encode the selected coefficient sequence and emit its content latents."""

    hidden = execute_packed_causal_transformer(
        model.encoder.backbone, materialize_task_basis_encoder_span(model, prepared, span),
        span, workspace, record_router_loads=record_router_loads,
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


def epsilon_ztc_candidate_span(
    prepared: TaskBasisEncoding | EpsilonZTCInferencePlan | EpsilonZTCInferenceInput,
) -> EpsilonZTCCandidateSpan:
    """Present the censored ragged sequence and its candidate queries once."""

    sequence = _epsilon_ztc_sequence(prepared)
    positions = torch.arange(sequence.document_ids.shape[0], device=sequence.document_ids.device)
    candidate_count = sequence.candidates.parent_key_positions.shape[0]
    return EpsilonZTCCandidateSpan(
        torch.arange(candidate_count, device=positions.device),
        PackedCausalSpan(
            positions, positions, sequence.document_ids, sequence.sequence_positions,
            positions, sequence.document_offsets.shape[0] - 1, 0, candidate_count,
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

    raw_rows = materialize_epsilon_ztc_key_rows(model, prepared, span.deep_span.input_physical_positions)
    deep_rows = execute_packed_causal_transformer(
        model.encoder.backbone, raw_rows, span.deep_span, workspace, record_router_loads=record_router_loads,
    )
    original = _epsilon_ztc_sequence(prepared)
    candidates = original.candidates
    sequence = EpsilonZTCAttentionContext(
        sequence_positions=original.sequence_positions,
        query_sequence_positions=candidates.query_sequence_positions,
        parent_key_positions=candidates.parent_key_positions,
    )
    config = model.config.epsilon_ztc_estimator
    first_keys = torch.maximum(
        original.document_offsets.index_select(0, candidates.document_ids),
        candidates.parent_key_positions - config.attention.context_length + 1,
    )
    return EpsilonZTCSpanEncoding(
        raw_rows, deep_rows, sequence,
        build_epsilon_ztc_cross_attention_mask(
            sequence, first_key_positions=first_keys,
            query_block_size=config.query_block_size, key_block_size=config.key_block_size,
        ),
    )


def execute_epsilon_ztc_field(
    model: "TaskBasisSpectralTokenizer",
    prepared: EpsilonZTCInferenceInput,
    span: EpsilonZTCCandidateSpan,
    workspace: PackedCausalTransformerWorkspace,
) -> EpsilonZTCFieldExecution:
    """Evaluate the complete censored edge field with one encoder pass."""

    encoded = encode_epsilon_ztc_span(model, prepared, span, workspace, record_router_loads=True)
    return EpsilonZTCFieldExecution(
        model.encoder.epsilon_ztc_deep(encoded.deep_rows, encoded.sequence, encoded.block_mask), 1,
    )


def materialize_task_basis_decoder_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: PackedCausalSpan,
    positions: PackedLiteralPrefixSpanPositions,
    selected_content_latents: torch.Tensor,
) -> torch.Tensor:
    """Materialize bounded raw H rows in one absolute decoder position space."""

    decoder = model.decoder
    return _merge_projected_rows(
        decoder.metadata_embedding.weight, span.input_physical_positions.shape[0], decoder.backbone.config.hidden_dim,
        positions.literal_physical_positions,
        decoder.metadata_embedding(prepared.metadata_tokens.token_ids.index_select(0, positions.literal_row_positions)),
        positions.continuous_physical_positions,
        decoder.latent_embedding(selected_content_latents),
    )


def decode_task_basis_document(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: PackedCausalSpan,
    input_positions: PackedLiteralPrefixSpanPositions,
    workspace: PackedCausalTransformerWorkspace,
    selected_content_latents: torch.Tensor,
) -> TaskBasisDecoderSpanOutput:
    """Decode the constructed document using its unchanged patch membership."""

    layout = prepared.layout
    patches = prepared.patches
    cpp = model.config.coefficients_per_patch
    owned_hidden = execute_packed_causal_transformer(
        model.decoder.backbone,
        materialize_task_basis_decoder_span(model, prepared, span, input_positions, selected_content_latents),
        span, workspace, record_router_loads=True,
    )
    normalized = unembed_task_basis_rows(
        model,
        owned_hidden.to(model.decoder.coarsest_basis_row_unembedding.weight.dtype),
        patches.projection_family_ids,
        layout.rows.valid_counts.index_select(0, patches.row_offsets[:-1]) * cpp,
        prepared.value_scalar_capacity * cpp,
    )
    return TaskBasisDecoderSpanOutput(
        layout=layout,
        normalized_values=unpack_coefficient_patch_values(
            normalized, layout.rows.valid_counts, patches.row_patch_positions, patches.row_slots, cpp,
        ).to(torch.float32),
        patch_owners=patches.row_patch_positions,
        patch_positions=torch.arange(patches.document_ids.shape[0], device=owned_hidden.device),
    )


def _capacity_owned_transformer_workspace(
    cache_by_device: dict[torch.device | str, _CapacityOwnedTransformerWorkspace],
    backbone: "PackedCausalTransformer",
    device: torch.device | str,
    required_row_capacity: int,
) -> PackedCausalTransformerWorkspace:
    """Replace only one exhausted route-storage product before reallocating."""

    cached = cache_by_device.pop(device, None)
    if cached is not None and required_row_capacity <= cached.row_capacity:
        cache_by_device[device] = cached
        return cached.workspace
    del cached
    workspace = backbone.allocate_execution_workspace(
        row_capacity=required_row_capacity, device=device,
        expert_load_counts=backbone.allocate_expert_load_counts(device=device),
    )
    cache_by_device[device] = _CapacityOwnedTransformerWorkspace(required_row_capacity, workspace)
    return workspace


def task_basis_document_execution_workspace(
    model: "TaskBasisSpectralTokenizer",
    encoding: TaskBasisEncoding,
) -> TaskBasisExecutionWorkspace:
    """Own independent carriers for one header-once document execution."""

    prepared = encoding.document
    device = prepared.rows.values.device
    sequence_rows = prepared.sequence_layout.document_ids.shape[0]
    return TaskBasisExecutionWorkspace(
        encoder=_capacity_owned_transformer_workspace(model._encoder_workspace_by_device, model.encoder.backbone, device, sequence_rows),
        epsilon_ztc_encoder=_capacity_owned_transformer_workspace(
            model._epsilon_ztc_encoder_workspace_by_device, model.encoder.backbone, device,
            encoding.epsilon_ztc.relation.sequence.document_ids.shape[0],
        ),
        decoder=_capacity_owned_transformer_workspace(model._decoder_workspace_by_device, model.decoder.backbone, device, sequence_rows),
    )


def epsilon_ztc_execution_workspace(
    model: "TaskBasisSpectralTokenizer",
    inference: EpsilonZTCInferencePlan,
) -> PackedCausalTransformerWorkspace:
    """Acquire the capacity-owned epsilon-ZTC execution carrier."""

    return _capacity_owned_transformer_workspace(
        model._epsilon_ztc_encoder_workspace_by_device, model.encoder.backbone,
        inference.sequence.sequence_positions.device, inference.sequence.document_ids.shape[0],
    )


def execute_packed_task_basis_forward(
    model: "TaskBasisSpectralTokenizer",
    encoding: TaskBasisEncoding,
    workspace: TaskBasisExecutionWorkspace,
    terminal_consumer: Callable[[TaskBasisDecoderSpanOutput], None],
) -> TaskBasisPackedForwardExecution:
    """Encode and decode the ragged microbatch once under one connected graph."""

    prepared = encoding.document
    span = packed_causal_document_span(prepared.sequence_layout)
    latents = encode_task_basis_content_dependencies(model, prepared, span, workspace.encoder, record_router_loads=True)
    positions = packed_literal_prefix_span_positions(prepared.sequence_layout, span.input_physical_positions)
    terminal_consumer(decode_task_basis_document(model, prepared, span, positions, workspace.decoder, latents))
    return TaskBasisPackedForwardExecution(workspace, 2)


def allocate_task_basis_optimizer_router_load_counts(
    model: "TaskBasisSpectralTokenizer",
    device: torch.device | str,
) -> TaskBasisOptimizerRouterLoadCounts:
    """Allocate one exact load-count population for an optimizer update."""

    return TaskBasisOptimizerRouterLoadCounts(
        encoder=model.encoder.backbone.allocate_expert_load_counts(device=device),
        decoder=model.decoder.backbone.allocate_expert_load_counts(device=device),
    )


def reset_task_basis_execution_router_load_counts_(workspace: TaskBasisExecutionWorkspace) -> None:
    """Clear reused physical carriers before one ragged document."""

    for carrier in workspace:
        reset_packed_causal_transformer_expert_load_counts_(carrier)


def accumulate_task_basis_optimizer_router_load_counts_(
    optimizer_load_counts: TaskBasisOptimizerRouterLoadCounts,
    workspace: TaskBasisExecutionWorkspace,
) -> None:
    """Fold every physical stream call from one document into its update."""

    for target, carrier in (
        (optimizer_load_counts.encoder, workspace.encoder),
        (optimizer_load_counts.encoder, workspace.epsilon_ztc_encoder),
        (optimizer_load_counts.decoder, workspace.decoder),
    ):
        accumulate_packed_causal_transformer_expert_load_counts_(target, carrier)


def install_task_basis_optimizer_router_loads_(
    model: "TaskBasisSpectralTokenizer",
    optimizer_load_counts: TaskBasisOptimizerRouterLoadCounts,
) -> None:
    """Install the complete population for the fused optimizer epilogue."""

    install_packed_causal_transformer_optimizer_loads_(model.encoder.backbone, optimizer_load_counts.encoder)
    install_packed_causal_transformer_optimizer_loads_(model.decoder.backbone, optimizer_load_counts.decoder)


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
    "decode_task_basis_document",
    "decode_task_basis_geometry",
    "embed_task_basis_rows",
    "unembed_task_basis_rows",
    "encode_epsilon_ztc_geometry",
    "encode_epsilon_ztc_span",
    "encode_task_basis_content_dependencies",
    "execute_epsilon_ztc_field",
    "epsilon_ztc_candidate_span",
    "epsilon_ztc_execution_workspace",
    "execute_packed_task_basis_forward",
    "prepare_task_basis_document_encoding",
    "reset_task_basis_execution_router_load_counts_",
    "task_basis_decoder_span_execution",
    "task_basis_document_execution_workspace",
    "install_task_basis_optimizer_router_loads_",
]
