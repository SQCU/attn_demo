"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
    straight_through_integer_atoms,
)

from src.data import basis_geometry as basis_geometry_schema
from src.data.basis_rows import (
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisLayout,
    PackedBasisRows,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    align_basis_rows,
    basis_graph_field_document_relation,
)
from src.data.coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from src.data.model_tensor_packets import (
    BasisEncoderTensorPacket,
)
from src.data.epsilon_ztc_estimator_relation import (
    PackedEpsilonZTCCandidateEdges,
    PackedEpsilonZTCCensoredSequenceLayout,
    prepare_epsilon_ztc_relation,
)
from src.data.task_basis_document_execution import (
    task_basis_document_continuation_schedule,
    task_basis_document_continuation_span,
)

from .counted_document_ids import counted_document_ids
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
    prepare_packed_literal_prefix_layout,
)
from .epsilon_ztc_estimator import (
    ContinuousEpsilonZTCField,
    EpsilonZTCEstimatorPair,
    build_epsilon_ztc_cross_attention_mask,
    epsilon_ztc_training_relation,
)
from .task_basis_decoder import (
    TaskBasisDecoderSpanOutput,
    TaskBasisDocumentDecoding,
)
from .task_basis_encoder import (
    PreparedEpsilonZTCEncoding,
    PreparedTaskBasisEncoding,
    TaskBasisEncoderOutput,
    TaskBasisEncoding,
)
from .task_basis_graph_field_rvq import GraphFieldRVQCode
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)

match TYPE_CHECKING:
    case True:
        from de_fault_transformer.factorized_projection import ConfiguredProjection

        from .packed_causal_transformer import PackedCausalTransformer
        from .task_basis_encoder import TaskBasisEncoder
        from .task_basis_tokenizer import TaskBasisSpectralTokenizer
    case False:
        pass


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class TaskBasisExecutionWorkspace(NamedTuple):
    encoder: PackedCausalTransformerWorkspace
    epsilon_ztc_encoder: PackedCausalTransformerWorkspace
    decoder: PackedCausalTransformerWorkspace


class TaskBasisOptimizerRouterLoadCounts(NamedTuple):
    """Per-layer routed loads owned by one optimizer update."""

    encoder: tuple[torch.Tensor, ...]
    decoder: tuple[torch.Tensor, ...]


class TaskBasisDocumentEncodingOutput(NamedTuple):
    """One encoded document and exact physical backbone receipts."""

    encoder: TaskBasisEncoderOutput
    encoder_physical_row_counts: tuple[int, ...]
    epsilon_ztc_encoder_physical_row_counts: tuple[int, ...]


class _CapacityOwnedTransformerWorkspace(NamedTuple):
    row_capacity: int
    workspace: PackedCausalTransformerWorkspace


def _document_sum(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    return values.new_zeros((document_count,) + values.shape[1:]).index_add(
        0,
        document_ids,
        values,
    )


def _packed_document_offsets(
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    counts = torch.bincount(document_ids, minlength=document_count)
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def _document_mean(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    counts = document_offsets.diff()
    sums = _document_sum(values, document_ids, counts.shape[0])
    denominator = counts.clamp_min(1).to(values.dtype)
    return sums / denominator.reshape((-1,) + (1,) * (values.ndim - 1))


def _activation_projection_flop_factor(activation: str) -> int:
    """Return multiply-add FLOPs per H-by-intermediate projection pair."""

    match activation:
        case "gelu":
            return 4
        case "swiglu" | "gelu_mul" | "gelu_pytorch_tanh":
            return 6
        case unsupported:
            raise KeyError(f"unsupported FFN activation {unsupported!r}")


def _ffn_projection_flops_per_row(encoder: "TaskBasisEncoder") -> int:
    """Count configured FFN/router matrix multiplies for one trunk row."""

    ffn = encoder.config.encoder_backbone.ffn
    hidden = int(ffn.hidden_dim)
    dense = (
        _activation_projection_flop_factor(ffn.activation)
        * hidden
        * int(ffn.ffn_dim)
    )
    match int(ffn.num_experts):
        case 1:
            return dense
        case expert_count:
            expert = (
                _activation_projection_flop_factor(ffn.moe_activation)
                * hidden
                * int(ffn.moe_intermediate_size)
            )
            router = 2 * hidden * expert_count
            routed = expert * int(ffn.top_k)
            shared = expert * int(ffn.num_shared_experts)
            parallel_dense = dense * int(bool(ffn.parallel_dense_moe))
            residual_dense = (
                4
                * hidden
                * int(ffn.ffn_dim)
                * int(bool(ffn.residual_dense_gelu))
            )
            return (
                router
                + routed
                + shared
                + parallel_dense
                + residual_dense
            )


def _geometry_integer_metric_columns(
    target: PackedIntegerDescriptorRows,
    recovered: PackedIntegerDescriptorRows,
) -> torch.Tensor:
    """Measure the decoded header in its declared integer representation."""

    document_count = target.document_row_offsets.shape[0] - 1
    target_counts = target.document_row_offsets.diff()
    recovered_counts = recovered.document_row_offsets.diff()
    target_document_ids = counted_document_ids(
        target.document_row_offsets,
        target.values.shape[0],
    )
    recovered_document_ids = counted_document_ids(
        recovered.document_row_offsets,
        recovered.values.shape[0],
    )
    recovered_local_rows = (
        torch.arange(recovered.values.shape[0], device=recovered.values.device)
        - recovered.document_row_offsets.index_select(0, recovered_document_ids)
    )
    recovered_in_target = recovered_local_rows < target_counts.index_select(
        0,
        recovered_document_ids,
    )
    recovered_positions = torch.nonzero(recovered_in_target).flatten()
    recovered_destinations = (
        target.document_row_offsets.index_select(
            0,
            recovered_document_ids.index_select(0, recovered_positions),
        )
        + recovered_local_rows.index_select(0, recovered_positions)
    )
    recovered_values = torch.zeros(
        target.values.shape,
        dtype=torch.int64,
        device=target.values.device,
    )
    recovered_values.index_copy_(
        0,
        recovered_destinations,
        torch.round(
            recovered.values.index_select(0, recovered_positions)
        ).to(torch.int64),
    )
    recovered_present = torch.zeros(
        target.values.shape[0],
        dtype=torch.bool,
        device=target.values.device,
    )
    recovered_present.index_fill_(0, recovered_destinations, True)
    integer_error = torch.where(
        recovered_present[:, None],
        target.values.to(torch.int64) - recovered_values,
        torch.ones_like(recovered_values),
    )
    aligned_mismatch_counts = _document_sum(
        (
            target.values.to(torch.int64).ne(recovered_values)
            | ~recovered_present[:, None]
        ).to(torch.float32).sum(1),
        target_document_ids,
        document_count,
    )
    aligned_squared_error = _document_sum(
        integer_error.to(torch.float64).square().sum(1),
        target_document_ids,
        document_count,
    )
    extra_scalar_counts = (
        recovered_counts - target_counts
    ).clamp_min(0) * target.values.shape[1]
    mismatch_counts = aligned_mismatch_counts + extra_scalar_counts
    squared_error = aligned_squared_error + extra_scalar_counts
    scalar_counts = (
        torch.maximum(target_counts, recovered_counts) * target.values.shape[1]
    ).clamp_min(1).to(torch.float64)
    return torch.stack(
        (
            mismatch_counts.to(torch.float64) / scalar_counts,
            squared_error / scalar_counts,
        ),
        dim=1,
    ).to(torch.float32)


def _task_basis_geometry_target(
    packet: BasisEncoderTensorPacket,
    sparsity_token_counts: torch.Tensor,
) -> PackedIntegerDescriptorRows:
    """Form the exact integer header transmitted by this packet."""

    geometry_values = packet.metadata_img_values.clone()
    summary_positions = packet.metadata_img_document_row_offsets[:-1]
    geometry_values[
        summary_positions,
        basis_geometry_schema.SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    ] = sparsity_token_counts[:, 0]
    geometry_values[
        summary_positions,
        basis_geometry_schema.SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    ] = sparsity_token_counts[:, 1]
    return PackedIntegerDescriptorRows(
        values=geometry_values,
        document_row_offsets=packet.metadata_img_document_row_offsets,
    )


def task_basis_decoded_geometry_metric_columns(
    packet: BasisEncoderTensorPacket,
    metadata: PackedTaskBasisMetadataTokens,
    decoded_geometry: PackedIntegerDescriptorRows,
) -> torch.Tensor:
    """Measure the final framed-and-decoded metadata relation per document."""

    return _geometry_integer_metric_columns(
        _task_basis_geometry_target(packet, metadata.sparsity_token_counts),
        decoded_geometry,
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


def embed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
    layout: PackedBasisLayout,
) -> torch.Tensor:
    """Apply explicit row ``c_in`` and shared graph-stage projection scatter."""

    coarsest_projection = model.encoder.coarsest_basis_row_embedding
    lane_positions = torch.arange(values.shape[1], device=values.device)
    live = lane_positions[None, :] < layout.valid_counts[:, None]
    population_sigmas = coefficient_population_sigmas(
        layout.population_sigma,
        layout.population_sigma_positions,
        values,
    )
    normalized_values = precondition_coefficient_values(
        values,
        population_sigmas,
    )
    padded = F.pad(
        torch.where(
            live,
            normalized_values,
            torch.zeros_like(normalized_values),
        ).to(
            dtype=coarsest_projection.weight.dtype
        ),
        (0, model.config.hidden_dim - values.shape[1]),
    )
    return _project_basis_rows(
        padded,
        layout.projection_family_ids,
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


def _task_basis_rows_with_values(
    layout: PackedBasisLayout,
    values: torch.Tensor,
) -> PackedBasisRows:
    """Pair values with the exact source-authored decoder row relation."""

    return PackedBasisRows(
        values=values,
        addresses=layout.addresses,
        root_span_positions=layout.root_span_positions,
        refinement_stages=layout.refinement_stages,
        refinement_node_positions=layout.refinement_node_positions,
        complete_row_positions=layout.complete_row_positions,
        valid_counts=layout.valid_counts,
        document_ids=layout.document_ids,
        document_offsets=layout.document_offsets,
    )


def autoembed_normalized_task_basis_row_span(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    row_positions: torch.Tensor,
) -> PackedBasisRows:
    """Apply production ingress/egress to one bounded coefficient row span."""

    layout = _select_task_basis_layout_positions(
        packet.content_layout,
        row_positions,
    )
    values = packet.rows.values.index_select(0, row_positions)
    normalized = _unembed_normalized_task_basis_rows(
        model,
        embed_task_basis_rows(model, values, layout),
        layout,
    )
    return _task_basis_rows_with_values(
        layout,
        _select_task_basis_scalar_lanes(
            normalized,
            layout.valid_counts,
            torch.arange(values.shape[1], device=normalized.device),
        ),
    )


def autoembed_normalized_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    *,
    row_capacity: int,
) -> PackedBasisRows:
    """Fold bounded production affine spans into one C-lane row relation."""

    normalized_values = packet.rows.values.new_empty(
        packet.rows.values.shape,
        dtype=torch.float32,
    )
    row_count = packet.rows.values.shape[0]
    for row_start in range(0, row_count, row_capacity):
        row_stop = min(row_count, row_start + row_capacity)
        row_positions = torch.arange(
            row_start,
            row_stop,
            dtype=torch.int64,
            device=packet.rows.values.device,
        )
        normalized_span = autoembed_normalized_task_basis_row_span(
            model,
            packet,
            row_positions,
        )
        normalized_values.index_copy_(
            0,
            row_positions,
            normalized_span.values.detach(),
        )
    return _task_basis_rows_with_values(
        packet.content_layout,
        normalized_values,
    )


def autoembed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    *,
    row_capacity: int,
) -> PackedBasisRows:
    """Apply the production affine pair without either transformer trunk."""

    normalized = autoembed_normalized_task_basis_rows(
        model,
        packet,
        row_capacity=row_capacity,
    )
    layout = packet.content_layout
    population_sigmas = coefficient_population_sigmas(
        layout.population_sigma,
        layout.population_sigma_positions,
        normalized.values,
    )
    return normalized._replace(
        values=restore_coefficient_values(
            normalized.values,
            population_sigmas,
        )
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
    document_offsets = torch.cat(
        (
            total_lengths.new_zeros(1),
            total_lengths.cumsum(0),
        )
    )
    token_ids = sequences[0].token_ids.new_empty(document_offsets[-1])
    documents = torch.arange(
        document_count,
        dtype=torch.int64,
        device=token_ids.device,
    )
    preceding = torch.zeros_like(total_lengths)
    for sequence, namespace, sequence_lengths in zip(
        sequences,
        namespaces,
        lengths,
        strict=True,
    ):
        source_documents = torch.repeat_interleave(documents, sequence_lengths)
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

    documents = counted_document_ids(document_offsets, token_ids.shape[0])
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
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    return PackedTokenDocuments(token_ids[active], offsets)


def _metadata_field_token_documents(
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    geometry_lengths: torch.Tensor,
    preceding_counts: torch.Tensor,
    counts: torch.Tensor,
    namespace: int,
) -> PackedTokenDocuments:
    documents = counted_document_ids(document_offsets, token_ids.shape[0])
    local_ordinals = (
        torch.arange(token_ids.shape[0], device=token_ids.device)
        - document_offsets.index_select(0, documents)
    )
    begins = geometry_lengths + preceding_counts
    relative = local_ordinals - begins.index_select(0, documents)
    active = (relative >= 0) & (relative < counts.index_select(0, documents))
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return PackedTokenDocuments(token_ids[active] - namespace, offsets)


def _graph_field_rvq_fit_contribution(
    row_fit_numerators: torch.Tensor,
    field,
) -> torch.Tensor:
    """Reduce one complete graph-field RVQ objective by document."""

    documents, offsets = basis_graph_field_document_relation(field)
    document_count = offsets.shape[0] - 1
    source = field.values.detach().to(torch.float32)
    numerators = _document_sum(
        row_fit_numerators,
        documents,
        document_count,
    )
    square_sums = _document_sum(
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
    document_ids = counted_document_ids(
        rows.document_row_offsets,
        rows.values.shape[0],
    )
    document_fit_numerator = _document_sum(
        row_fit_numerator,
        document_ids,
        document_count,
    )
    document_fit_count = _document_sum(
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
    intrinsic_namespace = geometry_rvq.token_layout.vocabulary_limit
    realized_namespace = (
        intrinsic_namespace + model.encoder.intrinsic_sparsity_rvq.vocabulary_size
    )
    geometry_tokens = _geometry_token_documents(
        token_ids,
        document_offsets,
        document_end_token=geometry_rvq.token_layout.document_end,
    )
    decoded_geometry = geometry_rvq.decode(
        geometry_tokens.token_ids,
        geometry_tokens.document_offsets,
    )
    geometry = PackedIntegerDescriptorRows(
        values=torch.round(decoded_geometry.values).to(torch.int64),
        document_row_offsets=decoded_geometry.document_row_offsets,
    )
    geometry_lengths = geometry_tokens.document_offsets.diff()
    summary_positions = geometry.document_row_offsets[:-1]
    intrinsic_counts = geometry.values[
        summary_positions,
        basis_geometry_schema.SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    ]
    realized_counts = geometry.values[
        summary_positions,
        basis_geometry_schema.SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    ]
    intrinsic_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        torch.zeros_like(intrinsic_counts),
        intrinsic_counts,
        intrinsic_namespace,
    )
    realized_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        intrinsic_counts,
        realized_counts,
        realized_namespace,
    )
    intrinsic_code = GraphFieldRVQCode(
        intrinsic_tokens.token_ids,
        intrinsic_tokens.document_offsets,
    )
    realized_code = GraphFieldRVQCode(
        realized_tokens.token_ids,
        realized_tokens.document_offsets,
    )
    return DecodedTaskBasisMetadata(
        geometry=geometry,
        intrinsic_code=intrinsic_code,
        realized_code=realized_code,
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
            intrinsic.code.document_token_offsets.diff(),
            realized.code.document_token_offsets.diff(),
        ),
        dim=1,
    )
    rows = _task_basis_geometry_target(
        packet,
        sparsity_token_counts,
    )
    row_count = rows.values.shape[0]
    geometry = geometry_rvq(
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
    literal = _concatenate_document_token_sequences(
        (
            PackedTokenDocuments(
                geometry.token_ids,
                geometry.document_token_offsets,
            ),
            PackedTokenDocuments(
                intrinsic.code.token_ids,
                intrinsic.code.document_token_offsets,
            ),
            PackedTokenDocuments(
                realized.code.token_ids,
                realized.code.document_token_offsets,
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
    intrinsic_loss = _document_sum(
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
    target_count = _document_sum(
        target_present.to(torch.float32),
        edge_documents,
        document_count,
    )
    decoded_count = _document_sum(
        decoded_present.to(torch.float32),
        edge_documents,
        document_count,
    )
    matched_count = _document_sum(
        (target_present & decoded_present).to(torch.float32),
        edge_documents,
        document_count,
    )
    edge_count = edge_counts.to(torch.float32)
    correct_count = _document_sum(
        target_present.eq(decoded_present).to(torch.float32),
        edge_documents,
        document_count,
    )
    realized_loss = _document_sum(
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
        sparsity_token_counts=sparsity_token_counts,
    )


def _literal_token_document_prefix(
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    prefix_counts: torch.Tensor,
) -> PackedTokenDocuments:
    documents = counted_document_ids(document_offsets, token_ids.shape[0])
    local_ordinals = (
        torch.arange(token_ids.shape[0], device=token_ids.device)
        - document_offsets.index_select(0, documents)
    )
    retained = local_ordinals < prefix_counts.index_select(0, documents)
    return PackedTokenDocuments(
        token_ids=token_ids[retained],
        document_offsets=torch.cat(
            (prefix_counts.new_zeros(1), prefix_counts.cumsum(0))
        ),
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
    aligned = align_basis_rows(packet.rows, decoded.layout)
    literal_layout = prepare_packed_literal_prefix_layout(
        metadata.document_token_offsets,
        aligned.document_offsets,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        decoded_metadata=decoded,
        aligned_rows=aligned,
        sequence_layout=literal_layout,
        content_layout=decoded.layout,
        complete_layout=packet.complete_layout,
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


class EpsilonZTCCandidateExecutionSpan(NamedTuple):
    """One candidate cover and the exact K/V and deep raw-input carriers."""

    candidate_positions: torch.Tensor
    key_physical_positions: torch.Tensor
    deep_input_key_physical_positions: torch.Tensor
    deep_recompute_span: PackedCausalRecomputeSpan


class EpsilonZTCFieldExecution(NamedTuple):
    """Detached full candidate fields plus actual deep dependency calls."""

    shallow: ContinuousEpsilonZTCField
    deep: ContinuousEpsilonZTCField
    dependency_physical_row_counts: tuple[int, ...]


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
    header_rows = model.encoder.metadata_embedding.embedding(
        prepared.metadata_tokens.token_ids.index_select(
            0,
            positions.literal_row_positions,
        )
    )
    body_layout = _select_task_basis_layout_positions(
        prepared.content_layout,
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
    raw_rows = model.encoder.metadata_embedding.embedding.weight.new_empty(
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
    prepared: PreparedTaskBasisEncoding,
    key_physical_positions: torch.Tensor,
) -> torch.Tensor:
    """Embed one bounded censored-stream K/V carrier from compact operands."""

    epsilon = prepared.epsilon_ztc
    sequence = epsilon.relation.sequence
    geometry_insertions = torch.searchsorted(
        sequence.geometry_key_positions,
        key_physical_positions,
    )
    geometry_searchable = torch.cat(
        (
            sequence.geometry_key_positions,
            sequence.geometry_key_positions.new_full((1,), -1),
        )
    )
    geometry_present = geometry_searchable.index_select(
        0,
        geometry_insertions.clamp_max(
            sequence.geometry_key_positions.shape[0]
        ),
    ).eq(key_physical_positions)
    geometry_physical_positions = torch.nonzero(geometry_present).flatten()
    geometry_token_positions = geometry_insertions.index_select(
        0,
        geometry_physical_positions,
    )

    coefficient_insertions = torch.searchsorted(
        sequence.coefficient_key_positions,
        key_physical_positions,
    )
    coefficient_searchable = torch.cat(
        (
            sequence.coefficient_key_positions,
            sequence.coefficient_key_positions.new_full((1,), -1),
        )
    )
    coefficient_present = coefficient_searchable.index_select(
        0,
        coefficient_insertions.clamp_max(
            sequence.coefficient_key_positions.shape[0]
        ),
    ).eq(key_physical_positions)
    coefficient_physical_positions = torch.nonzero(
        coefficient_present
    ).flatten()
    coefficient_row_positions = coefficient_insertions.index_select(
        0,
        coefficient_physical_positions,
    )

    geometry_rows = model.encoder.metadata_embedding.embedding(
        epsilon.geometry_token_ids.index_select(
            0,
            geometry_token_positions,
        )
    )
    coefficient_layout = _select_task_basis_layout_positions(
        prepared.content_layout,
        coefficient_row_positions,
    )
    coefficient_rows = embed_task_basis_rows(
        model,
        prepared.aligned_rows.values.index_select(
            0,
            coefficient_row_positions,
        ),
        coefficient_layout,
    )
    raw_rows = model.encoder.metadata_embedding.embedding.weight.new_empty(
        key_physical_positions.shape[0],
        model.config.hidden_dim,
    )
    raw_rows.index_copy_(
        0,
        geometry_physical_positions,
        geometry_rows.to(raw_rows.dtype),
    )
    raw_rows.index_copy_(
        0,
        coefficient_physical_positions,
        coefficient_rows.to(raw_rows.dtype),
    )
    return raw_rows


def execute_task_basis_encoder_logical_receipt(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    *,
    physical_row_capacity: int,
    workspace: PackedCausalTransformerWorkspace,
) -> tuple[int, ...]:
    """Execute the selected encoder once while retaining no H-rank outputs."""

    backbone = model.encoder.backbone
    layout = prepared.sequence_layout
    schedule = task_basis_document_continuation_schedule(
        layout.document_ids,
        layout.document_offsets,
        layout.local_ordinals,
        layout.continuous_positions,
        physical_row_capacity=physical_row_capacity,
        layer_count=backbone.config.num_layers,
        local_window=backbone.config.context_length,
    )
    physical_row_counts = []
    span_count = schedule.owned_body_starts.shape[0]
    for span_ordinal in range(span_count):
        document_span = task_basis_document_continuation_span(
            layout.document_ids,
            layout.document_offsets,
            layout.local_ordinals,
            layout.continuous_positions,
            schedule,
            span_ordinal,
        )
        recompute_span = packed_causal_recompute_span(
            document_span.available_document_ids,
            document_span.available_document_offsets,
            document_span.available_logical_positions,
            document_span.owned_physical_positions,
            layer_count=backbone.config.num_layers,
            local_window=backbone.config.context_length,
        )
        owned_hidden = continue_packed_causal_transformer(
            backbone,
            materialize_task_basis_encoder_span(
                model,
                prepared,
                recompute_span,
            ),
            recompute_span,
            workspace,
        )
        physical_row_counts.append(
            recompute_span.input_logical_positions.shape[0]
        )
        del owned_hidden, document_span, recompute_span
    return tuple(physical_row_counts)


def execute_epsilon_ztc_encoder_logical_receipt(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    *,
    physical_row_capacity: int,
    workspace: PackedCausalTransformerWorkspace,
) -> tuple[int, ...]:
    """Execute the censored encoder once while retaining no H-rank outputs."""

    backbone = model.encoder.backbone
    sequence = prepared.epsilon_ztc.relation.sequence
    logical_positions = sequence.sequence_positions
    body_physical_positions = torch.arange(
        logical_positions.shape[0],
        dtype=torch.int64,
        device=logical_positions.device,
    )
    schedule = task_basis_document_continuation_schedule(
        sequence.document_ids,
        sequence.document_offsets,
        logical_positions,
        body_physical_positions,
        physical_row_capacity=physical_row_capacity,
        layer_count=backbone.config.num_layers,
        local_window=backbone.config.context_length,
    )
    physical_row_counts = []
    span_count = schedule.owned_body_starts.shape[0]
    for span_ordinal in range(span_count):
        document_span = task_basis_document_continuation_span(
            sequence.document_ids,
            sequence.document_offsets,
            logical_positions,
            body_physical_positions,
            schedule,
            span_ordinal,
        )
        recompute_span = packed_causal_recompute_span(
            document_span.available_document_ids,
            document_span.available_document_offsets,
            document_span.available_logical_positions,
            document_span.owned_physical_positions,
            layer_count=backbone.config.num_layers,
            local_window=backbone.config.context_length,
        )
        owned_hidden = continue_packed_causal_transformer(
            backbone,
            materialize_epsilon_ztc_key_rows(
                model,
                prepared,
                recompute_span.input_physical_positions,
            ),
            recompute_span,
            workspace,
        )
        physical_row_counts.append(
            recompute_span.input_logical_positions.shape[0]
        )
        del owned_hidden, document_span, recompute_span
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
                    model.encoder.metadata_embedding.embedding.weight.new_empty(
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
        local_window=backbone.config.context_length,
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


def epsilon_ztc_candidate_execution_spans(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    *,
    physical_row_capacity: int,
) -> tuple[EpsilonZTCCandidateExecutionSpan, ...]:
    """Partition candidates by exact deep reach plus bounded query ownership."""

    sequence = prepared.epsilon_ztc.relation.sequence
    candidates = sequence.candidates
    estimator_context = model.config.epsilon_ztc_estimator.context_length
    backbone = model.encoder.backbone
    spans = []
    document_count = sequence.document_offsets.shape[0] - 1
    for document_ordinal in range(document_count):
        sequence_start = int(
            sequence.document_offsets[document_ordinal].detach().to("cpu")
        )
        candidate_start = int(
            candidates.document_offsets[document_ordinal]
            .detach()
            .to("cpu")
        )
        candidate_limit = int(
            candidates.document_offsets[document_ordinal + 1]
            .detach()
            .to("cpu")
        )
        while candidate_start < candidate_limit:
            search_start = candidate_start + 1
            search_stop = min(
                candidate_limit,
                candidate_start + physical_row_capacity,
            )
            accepted_stop = candidate_start
            while search_start <= search_stop:
                candidate_stop = (search_start + search_stop) // 2
                first_parent = int(
                    candidates.parent_key_positions[candidate_start]
                    .detach()
                    .to("cpu")
                )
                last_parent = int(
                    candidates.parent_key_positions[candidate_stop - 1]
                    .detach()
                    .to("cpu")
                )
                key_start = max(
                    sequence_start,
                    first_parent - estimator_context + 1,
                )
                key_stop = last_parent + 1
                deep_span = packed_causal_recompute_span(
                    sequence.document_ids,
                    sequence.document_offsets,
                    sequence.sequence_positions,
                    torch.arange(
                        key_start,
                        key_stop,
                        dtype=torch.int64,
                        device=sequence.sequence_positions.device,
                    ),
                    layer_count=backbone.config.num_layers,
                    local_window=backbone.config.context_length,
                )
                physical_cost = (
                    deep_span.input_logical_positions.shape[0]
                    + candidate_stop
                    - candidate_start
                )
                match physical_cost <= physical_row_capacity:
                    case True:
                        accepted_stop = candidate_stop
                        search_start = candidate_stop + 1
                    case False:
                        search_stop = candidate_stop - 1
            match accepted_stop > candidate_start:
                case True:
                    pass
                case False:
                    raise ValueError(
                        "epsilon-ZTC candidate and exact deep dependency "
                        "cannot fit the declared physical carrier"
                    )
            first_parent = int(
                candidates.parent_key_positions[candidate_start]
                .detach()
                .to("cpu")
            )
            last_parent = int(
                candidates.parent_key_positions[accepted_stop - 1]
                .detach()
                .to("cpu")
            )
            key_start = max(
                sequence_start,
                first_parent - estimator_context + 1,
            )
            key_stop = last_parent + 1
            key_physical_positions = torch.arange(
                key_start,
                key_stop,
                dtype=torch.int64,
                device=sequence.sequence_positions.device,
            )
            deep_span = packed_causal_recompute_span(
                sequence.document_ids,
                sequence.document_offsets,
                sequence.sequence_positions,
                key_physical_positions,
                layer_count=backbone.config.num_layers,
                local_window=backbone.config.context_length,
            )
            spans.append(
                EpsilonZTCCandidateExecutionSpan(
                    candidate_positions=torch.arange(
                        candidate_start,
                        accepted_stop,
                        dtype=torch.int64,
                        device=sequence.sequence_positions.device,
                    ),
                    key_physical_positions=key_physical_positions,
                    deep_input_key_physical_positions=(
                        deep_span.input_physical_positions
                    ),
                    deep_recompute_span=deep_span,
                )
            )
            candidate_start = accepted_stop
    return tuple(spans)


def _epsilon_ztc_candidate_span_sequence(
    prepared: PreparedTaskBasisEncoding,
    span: EpsilonZTCCandidateExecutionSpan,
) -> PackedEpsilonZTCCensoredSequenceLayout:
    """Remap one bounded candidate/KV carrier without changing positions."""

    sequence = prepared.epsilon_ztc.relation.sequence
    candidates = sequence.candidates
    key_positions = span.key_physical_positions
    candidate_positions = span.candidate_positions
    key_searchable = torch.cat(
        (key_positions, key_positions.new_full((1,), -1))
    )
    geometry_positions = sequence.geometry_key_positions
    geometry_insertions = torch.searchsorted(
        key_positions,
        geometry_positions,
    )
    geometry_live = key_searchable.index_select(
        0,
        geometry_insertions.clamp_max(key_positions.shape[0]),
    ).eq(geometry_positions)
    geometry_span_positions = torch.nonzero(geometry_live).flatten()
    coefficient_positions = sequence.coefficient_key_positions
    coefficient_insertions = torch.searchsorted(
        key_positions,
        coefficient_positions,
    )
    coefficient_live = key_searchable.index_select(
        0,
        coefficient_insertions.clamp_max(key_positions.shape[0]),
    ).eq(coefficient_positions)
    coefficient_span_positions = torch.nonzero(coefficient_live).flatten()
    document_count = sequence.document_offsets.shape[0] - 1
    key_document_ids = sequence.document_ids.index_select(0, key_positions)
    candidate_document_ids = candidates.document_ids.index_select(
        0,
        candidate_positions,
    )
    return PackedEpsilonZTCCensoredSequenceLayout(
        document_offsets=_packed_document_offsets(
            key_document_ids,
            document_count,
        ),
        document_ids=key_document_ids,
        sequence_positions=sequence.sequence_positions.index_select(
            0,
            key_positions,
        ),
        geometry_key_positions=geometry_insertions.index_select(
            0,
            geometry_span_positions,
        ),
        coefficient_key_positions=coefficient_insertions.index_select(
            0,
            coefficient_span_positions,
        ),
        candidates=PackedEpsilonZTCCandidateEdges(
            edge_positions=candidates.edge_positions.index_select(
                0,
                candidate_positions,
            ),
            parent_node_positions=(
                candidates.parent_node_positions.index_select(
                    0,
                    candidate_positions,
                )
            ),
            query_sequence_positions=(
                candidates.query_sequence_positions.index_select(
                    0,
                    candidate_positions,
                )
            ),
            parent_key_positions=(
                torch.searchsorted(
                    key_positions,
                    candidates.parent_key_positions.index_select(
                        0,
                        candidate_positions,
                    ),
                )
            ),
            document_ids=candidate_document_ids,
            document_offsets=_packed_document_offsets(
                candidate_document_ids,
                document_count,
            ),
        ),
    )


def encode_deep_epsilon_ztc_candidate_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: EpsilonZTCCandidateExecutionSpan,
    workspace: PackedCausalTransformerWorkspace,
) -> torch.Tensor:
    """Recompute one bounded set of deep censored-stream K/V states."""

    return recompute_packed_causal_transformer_without_load_receipt(
        model.encoder.backbone,
        materialize_epsilon_ztc_key_rows(
            model,
            prepared,
            span.deep_input_key_physical_positions,
        ),
        span.deep_recompute_span,
        workspace,
    )


def estimate_deep_epsilon_ztc_candidate_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: EpsilonZTCCandidateExecutionSpan,
    states: torch.Tensor,
) -> ContinuousEpsilonZTCField:
    """Estimate deep epsilon-ZTC from one bounded K/V state carrier."""

    sequence = _epsilon_ztc_candidate_span_sequence(prepared, span)
    return model.encoder.epsilon_ztc_deep(
        states,
        sequence,
        build_epsilon_ztc_cross_attention_mask(
            sequence,
            context_length=model.config.epsilon_ztc_estimator.context_length,
            query_block_size=(
                model.config.epsilon_ztc_estimator.query_block_size
            ),
            key_block_size=(
                model.config.epsilon_ztc_estimator.key_block_size
            ),
        ),
    )


def execute_deep_epsilon_ztc_candidate_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: EpsilonZTCCandidateExecutionSpan,
    workspace: PackedCausalTransformerWorkspace,
) -> ContinuousEpsilonZTCField:
    """Run deep epsilon-ZTC for one bounded candidate/KV carrier."""

    return estimate_deep_epsilon_ztc_candidate_span(
        model,
        prepared,
        span,
        encode_deep_epsilon_ztc_candidate_span(
            model,
            prepared,
            span,
            workspace,
        ),
    )


def execute_shallow_epsilon_ztc_candidate_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    span: EpsilonZTCCandidateExecutionSpan,
) -> ContinuousEpsilonZTCField:
    """Run shallow epsilon-ZTC for one bounded candidate/KV carrier."""

    sequence = _epsilon_ztc_candidate_span_sequence(prepared, span)
    return model.encoder.epsilon_ztc_shallow(
        materialize_epsilon_ztc_key_rows(
            model,
            prepared,
            span.key_physical_positions,
        ),
        sequence,
        build_epsilon_ztc_cross_attention_mask(
            sequence,
            context_length=model.config.epsilon_ztc_estimator.context_length,
            query_block_size=(
                model.config.epsilon_ztc_estimator.query_block_size
            ),
            key_block_size=(
                model.config.epsilon_ztc_estimator.key_block_size
            ),
        ),
    )


def execute_epsilon_ztc_candidate_spans(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    workspace: PackedCausalTransformerWorkspace,
    *,
    physical_row_capacity: int,
) -> EpsilonZTCFieldExecution:
    """Fold bounded shallow/deep fields in original candidate order."""

    relation = prepared.epsilon_ztc.relation
    candidate_count = relation.sequence.candidates.edge_positions.shape[0]
    reference = relation.targets.log_critical_epsilon
    shallow_log_critical = reference.new_empty(candidate_count)
    shallow_precision = reference.new_empty(candidate_count)
    deep_log_critical = reference.new_empty(candidate_count)
    deep_precision = reference.new_empty(candidate_count)
    dependency_physical_row_counts = []
    spans = epsilon_ztc_candidate_execution_spans(
        model,
        prepared,
        physical_row_capacity=physical_row_capacity,
    )
    for span in spans:
        deep = execute_deep_epsilon_ztc_candidate_span(
            model,
            prepared,
            span,
            workspace,
        )
        dependency_physical_row_counts.append(
            span.deep_recompute_span.input_logical_positions.shape[0]
        )
        shallow = execute_shallow_epsilon_ztc_candidate_span(
            model,
            prepared,
            span,
        )
        shallow_log_critical.index_copy_(
            0,
            span.candidate_positions,
            shallow.log_critical_epsilon.detach(),
        )
        shallow_precision.index_copy_(
            0,
            span.candidate_positions,
            shallow.positive_precision.detach(),
        )
        deep_log_critical.index_copy_(
            0,
            span.candidate_positions,
            deep.log_critical_epsilon.detach(),
        )
        deep_precision.index_copy_(
            0,
            span.candidate_positions,
            deep.positive_precision.detach(),
        )
        del shallow, deep
    return EpsilonZTCFieldExecution(
        shallow=ContinuousEpsilonZTCField(
            shallow_log_critical,
            shallow_precision,
        ),
        deep=ContinuousEpsilonZTCField(
            deep_log_critical,
            deep_precision,
        ),
        dependency_physical_row_counts=tuple(
            dependency_physical_row_counts
        ),
    )


def finalize_task_basis_document_encoding(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    shallow: ContinuousEpsilonZTCField,
    deep: ContinuousEpsilonZTCField,
    *,
    encoder_physical_row_counts: tuple[int, ...],
    epsilon_ztc_encoder_physical_row_counts: tuple[int, ...],
) -> TaskBasisDocumentEncodingOutput:
    """Finalize compact document evidence after bounded span execution."""

    encoder = model.encoder
    estimator = prepared.epsilon_ztc
    encoder_output = TaskBasisEncoderOutput(
        encoding=TaskBasisEncoding(
            metadata_token_ids=prepared.metadata_tokens.token_ids,
            metadata_document_offsets=(
                prepared.metadata_tokens.document_token_offsets
            ),
            content_layout=prepared.content_layout,
            complete_layout=prepared.complete_layout,
            latent_scalar_width=model.config.latent_dim,
        ),
        metadata_tokens=prepared.metadata_tokens,
        decoded_metadata=prepared.decoded_metadata,
        epsilon_ztc=EpsilonZTCEstimatorPair(
            shallow=shallow,
            deep=deep,
            training=epsilon_ztc_training_relation(
                shallow,
                deep,
                estimator.relation,
                hidden_dim=encoder.config.hidden_dim,
                encoder_layer_count=(
                    encoder.config.encoder_backbone.num_layers
                ),
                encoder_context_length=(
                    encoder.config.encoder_backbone.context_length
                ),
                encoder_ffn_projection_flops_per_row=(
                    _ffn_projection_flops_per_row(encoder)
                ),
                estimator_context_length=(
                    encoder.config.epsilon_ztc_estimator.context_length
                ),
            ),
        ),
    )
    return TaskBasisDocumentEncodingOutput(
        encoder=encoder_output,
        encoder_physical_row_counts=encoder_physical_row_counts,
        epsilon_ztc_encoder_physical_row_counts=(
            epsilon_ztc_encoder_physical_row_counts
        ),
    )


def prepare_task_basis_document_decoding(
    encoder_output: TaskBasisEncoderOutput,
) -> TaskBasisDocumentDecoding:
    """Reuse the once-decoded header and retain a bounded decoder relation."""

    encoding = encoder_output.encoding
    decoded = encoder_output.decoded_metadata
    selected_order = torch.argsort(
        encoding.content_layout.complete_row_positions
    )
    return TaskBasisDocumentDecoding(
        metadata=decoded,
        complete_layout=decoded.complete_layout,
        header_token_ids=encoding.metadata_token_ids,
        header_document_offsets=encoding.metadata_document_offsets,
        sequence_layout=prepare_packed_literal_prefix_layout(
            encoding.metadata_document_offsets,
            decoded.complete_layout.document_offsets,
        ),
        selected_content_layout=_select_task_basis_layout_positions(
            encoding.content_layout,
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
    target_identities = (
        prepared_decoding.complete_layout.complete_row_positions.index_select(
            0,
            body_ordinals,
        )
    )
    selected_identities = (
        prepared_decoding.selected_content_layout.complete_row_positions
    )
    insertion = torch.searchsorted(selected_identities, target_identities)
    searchable = torch.cat(
        (
            selected_identities,
            selected_identities.new_full((1,), -1),
        )
    )
    matched = searchable.index_select(
        0,
        insertion.clamp_max(selected_identities.shape[0]),
    ).eq(target_identities)
    decoder_body_positions = torch.nonzero(matched).flatten()
    selected_positions = insertion.index_select(
        0,
        decoder_body_positions,
    )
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
    spans = []
    dependency_start = 0
    dependency_limit = ordered_encoder_positions.shape[0]
    backbone = model.encoder.backbone
    encoder_layout = prepared_encoding.sequence_layout
    while dependency_start < dependency_limit:
        search_start = dependency_start + 1
        search_stop = min(
            dependency_limit,
            dependency_start + physical_row_capacity,
        )
        accepted_stop = dependency_start
        while search_start <= search_stop:
            dependency_stop = (search_start + search_stop) // 2
            owned_physical_positions = (
                encoder_layout.continuous_positions.index_select(
                    0,
                    ordered_encoder_positions[
                        dependency_start:dependency_stop
                    ],
                )
            )
            encoder_recompute = packed_causal_recompute_span(
                encoder_layout.document_ids,
                encoder_layout.document_offsets,
                encoder_layout.local_ordinals,
                owned_physical_positions,
                layer_count=backbone.config.num_layers,
                local_window=backbone.config.context_length,
            )
            match (
                encoder_recompute.input_logical_positions.shape[0]
                <= physical_row_capacity
            ):
                case True:
                    accepted_stop = dependency_stop
                    search_start = dependency_stop + 1
                case False:
                    search_stop = dependency_stop - 1
        match accepted_stop > dependency_start:
            case True:
                pass
            case False:
                raise ValueError(
                    "one selected encoder dependency cannot fit the declared "
                    "physical carrier"
                )
        spans.append(
            TaskBasisDecoderEncoderDependencySpan(
                encoder_content_row_positions=(
                    ordered_encoder_positions[
                        dependency_start:accepted_stop
                    ]
                ),
                decoder_body_positions=ordered_decoder_positions[
                    dependency_start:accepted_stop
                ],
            )
        )
        dependency_start = accepted_stop
    return tuple(spans)


def materialize_task_basis_decoder_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisDocumentDecoding,
    span: PackedCausalRecomputeSpan,
    selected_content_latents: torch.Tensor,
    selected_decoder_body_positions: torch.Tensor,
) -> torch.Tensor:
    """Materialize bounded raw H rows in one absolute decoder position space."""

    match prepared, span:
        case (
            TaskBasisDocumentDecoding(
                metadata=_,
                complete_layout=_,
                header_token_ids=header_token_ids,
                header_document_offsets=_,
                sequence_layout=sequence_layout,
                selected_content_layout=_,
                selected_encoder_body_positions=_,
            ),
            PackedCausalRecomputeSpan(
                input_physical_positions=input_physical_positions,
                document_ids=_,
                document_offsets=_,
                input_logical_positions=_,
                owned_physical_positions=_,
            ),
        ):
            decoder = model.decoder
            positions = packed_literal_prefix_span_positions(
                sequence_layout,
                input_physical_positions,
            )
            header_rows = decoder.metadata_embedding.embedding(
                header_token_ids.index_select(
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
            raw_rows = decoder.metadata_embedding.embedding.weight.new_empty(
                input_physical_positions.shape[0],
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


def _select_task_basis_layout_positions(
    layout: PackedBasisLayout,
    row_positions: torch.Tensor,
) -> PackedBasisLayout:
    """Select newly owned rows without changing complete-row identity."""

    document_ids = layout.document_ids.index_select(0, row_positions)
    document_counts = torch.bincount(
        document_ids,
        minlength=layout.document_offsets.shape[0] - 1,
    )
    document_offsets = torch.cat(
        (document_counts.new_zeros(1), document_counts.cumsum(0))
    )
    return PackedBasisLayout(
        addresses=layout.addresses.index_select(0, row_positions),
        root_span_positions=layout.root_span_positions.index_select(
            0,
            row_positions,
        ),
        refinement_stages=layout.refinement_stages.index_select(
            0,
            row_positions,
        ),
        refinement_node_positions=(
            layout.refinement_node_positions.index_select(0, row_positions)
        ),
        complete_row_positions=layout.complete_row_positions.index_select(
            0,
            row_positions,
        ),
        valid_counts=layout.valid_counts.index_select(0, row_positions),
        document_ids=document_ids,
        document_offsets=document_offsets,
        projection_family_ids=layout.projection_family_ids.index_select(
            0,
            row_positions,
        ),
        population_sigma_positions=(
            layout.population_sigma_positions.index_select(0, row_positions)
        ),
        population_sigma=layout.population_sigma,
    )


def decode_task_basis_document_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisDocumentDecoding,
    span: PackedCausalRecomputeSpan,
    workspace: PackedCausalTransformerWorkspace,
    selected_content_latents: torch.Tensor,
    selected_decoder_body_positions: torch.Tensor,
) -> TaskBasisDecoderSpanOutput:
    """Continue one decoder stream and restore only newly owned body rows."""

    match prepared, span:
        case (
            TaskBasisDocumentDecoding(
                metadata=_,
                complete_layout=complete_layout,
                header_token_ids=_,
                header_document_offsets=_,
                sequence_layout=sequence_layout,
                selected_content_layout=_,
                selected_encoder_body_positions=_,
            ),
            PackedCausalRecomputeSpan(
                input_physical_positions=input_physical_positions,
                document_ids=_,
                document_offsets=_,
                input_logical_positions=_,
                owned_physical_positions=owned_physical_positions,
            ),
        ):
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
            owned_input_physical_positions = (
                input_physical_positions.index_select(
                    0,
                    owned_physical_positions,
                )
            )
            owned_positions = packed_literal_prefix_span_positions(
                sequence_layout,
                owned_input_physical_positions,
            )
            owned_hidden_rows = owned_hidden.index_select(
                0,
                owned_positions.continuous_physical_positions,
            )
            owned_layout = _select_task_basis_layout_positions(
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
                lane_positions
                < complete_layout.valid_counts.max()
            ]
            normalized_values = _select_task_basis_scalar_lanes(
                normalized,
                owned_layout.valid_counts,
                source_lane_positions,
            )
            population_sigmas = coefficient_population_sigmas(
                owned_layout.population_sigma,
                owned_layout.population_sigma_positions,
                normalized_values,
            )
            normalized_rows = _task_basis_rows_with_values(
                owned_layout,
                normalized_values,
            )
            return TaskBasisDecoderSpanOutput(
                normalized_rows=normalized_rows,
                rows=normalized_rows._replace(
                    values=restore_coefficient_values(
                        normalized_values,
                        population_sigmas,
                    )
                ),
                owned_hidden_rows=owned_hidden_rows,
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
    "PackedTokenDocuments",
    "TaskBasisExecutionWorkspace",
    "TaskBasisDocumentEncodingOutput",
    "TaskBasisOptimizerRouterLoadCounts",
    "accumulate_task_basis_optimizer_router_load_counts_",
    "allocate_task_basis_optimizer_router_load_counts",
    "autoembed_normalized_task_basis_row_span",
    "autoembed_normalized_task_basis_rows",
    "autoembed_task_basis_rows",
    "decode_task_basis_document_span",
    "decode_task_basis_metadata",
    "embed_task_basis_rows",
    "encode_deep_epsilon_ztc_candidate_span",
    "encode_task_basis_content_dependencies",
    "encode_task_basis_metadata",
    "epsilon_ztc_candidate_execution_spans",
    "estimate_deep_epsilon_ztc_candidate_span",
    "execute_deep_epsilon_ztc_candidate_span",
    "execute_epsilon_ztc_candidate_spans",
    "execute_epsilon_ztc_encoder_logical_receipt",
    "execute_shallow_epsilon_ztc_candidate_span",
    "execute_task_basis_encoder_logical_receipt",
    "finalize_task_basis_document_encoding",
    "materialize_task_basis_decoder_span",
    "prepare_task_basis_document_decoding",
    "prepare_task_basis_document_encoding",
    "reset_task_basis_execution_router_load_counts_",
    "task_basis_document_execution_workspace",
    "task_basis_decoder_encoder_dependency_spans",
    "task_basis_decoded_geometry_metric_columns",
    "install_task_basis_optimizer_router_loads_",
]
