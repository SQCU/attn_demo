"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows
from torch.nn.attention.flex_attention import BlockMask

from src.data.basis_rows import (
    PackedBasisRows,
    align_basis_rows,
)
from src.data.audio_chirplet_metadata import audio_chirplet_layout_from_codes
from src.data.audio_chirplet_types import AudioChirpletConfig
from src.data.haar_task_basis import HaarTaskBasisConfig, haar_layout_from_codes
from src.data.model_tensor_packets import BasisEncoderTensorPacket

from .counted_document_ids import counted_document_ids
from .packed_causal_transformer import PackedCausalTransformerWorkspace
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingResult,
    prepare_packed_literal_prefix_layout,
)
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .task_basis_decoder import PreparedTaskBasisDecoding, TaskBasisDecoding
from .task_basis_encoder import (
    PreparedTaskBasisEncoding,
    TaskBasisEncoderOutput,
    TaskBasisEncoding,
)
from .task_basis_header_rvq import (
    HeaderRVQCode,
    decode_header_document,
)
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)

if TYPE_CHECKING:
    from .task_basis_encoder import TaskBasisEncoder
    from .task_basis_tokenizer import TaskBasisSpectralTokenizer


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class PackedHeaderRows(NamedTuple):
    rows: torch.Tensor
    document_offsets: torch.Tensor


class PreparedLiteralSequence(NamedTuple):
    packed: PackedLiteralPrefixEmbeddingResult
    block_mask: BlockMask


class TaskBasisExecutionWorkspace(NamedTuple):
    encoder: PackedCausalTransformerWorkspace
    decoder: PackedCausalTransformerWorkspace


class TaskBasisAutoencoding(NamedTuple):
    encoder: TaskBasisEncoderOutput
    decoder: TaskBasisDecoding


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


def _document_mean(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    counts = document_offsets.diff()
    sums = _document_sum(values, document_ids, counts.shape[0])
    denominator = counts.clamp_min(1).to(values.dtype)
    return sums / denominator.reshape((-1,) + (1,) * (values.ndim - 1))


def embed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
) -> torch.Tensor:
    projection = model.encoder.basis_row_embedding
    return projection(
        F.pad(
            values.to(dtype=projection.weight.dtype),
            (0, model.config.hidden_dim - values.shape[1]),
        )
    )


def autoembed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PackedBasisRows:
    """Apply the production affine pair without either transformer trunk."""

    rows = packet.rows
    document_scales = torch.exp2(
        packet.metadata_img_values[:, 7].to(torch.float32) / float(1 << 16)
    )
    scales = document_scales.index_select(0, rows.document_ids)
    normalized = model.decoder.basis_row_unembedding(
        embed_task_basis_rows(model, rows.values / scales[:, None])
    )
    live = (
        torch.arange(normalized.shape[1], device=normalized.device)[None, :]
        < rows.valid_counts[:, None]
    )
    return rows._replace(
        values=torch.where(
            live,
            normalized.to(torch.float32) * scales[:, None],
            torch.zeros_like(normalized, dtype=torch.float32),
        )
    )


def _concatenate_document_token_sequences(
    sequences: tuple[PackedTokenDocuments, ...],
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
    for sequence, sequence_lengths in zip(
        sequences,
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
            sequence.token_ids.index_select(0, source_positions),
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
    return PackedTokenDocuments(token_ids[active], offsets)


def _basis_root_nodes(
    model: "TaskBasisSpectralTokenizer",
    geometry: PackedIntegerDescriptorRows,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    values = geometry.values
    trees_by_document = []
    arities_by_document = []
    mandatory_by_document = []
    for document in range(values.shape[0]):
        maximum_depth = int(values[document, 5].to("cpu"))
        match model.basis:
            case AudioChirpletConfig():
                approximation_count = int(values[document, 10].to("cpu"))
                span_count = int(values[document, 9].to("cpu"))
                trees_per_span = 2 * approximation_count
                trees = torch.arange(
                    span_count * trees_per_span,
                    dtype=torch.int64,
                    device=values.device,
                )
                within_span = torch.remainder(trees, trees_per_span)
                arities = torch.where(
                    (within_span >= approximation_count) & (maximum_depth > 0),
                    torch.full_like(trees, 2),
                    torch.zeros_like(trees),
                )
                mandatory = within_span < approximation_count
            case HaarTaskBasisConfig():
                approximation_count = int(values[document, 10].to("cpu"))
                trees = torch.arange(
                    4 * approximation_count,
                    dtype=torch.int64,
                    device=values.device,
                )
                arities = torch.where(
                    (trees >= approximation_count) & (maximum_depth > 0),
                    torch.full_like(trees, 4),
                    torch.zeros_like(trees),
                )
                mandatory = trees < approximation_count
        trees_by_document.append(trees)
        arities_by_document.append(arities)
        mandatory_by_document.append(mandatory)
    counts = torch.tensor(
        tuple(trees.shape[0] for trees in trees_by_document),
        dtype=torch.int64,
        device=values.device,
    )
    document_ids = torch.repeat_interleave(
        torch.arange(values.shape[0], dtype=torch.int64, device=values.device),
        counts,
    )
    tree_ids = torch.cat(trees_by_document)
    return (
        tree_ids,
        torch.zeros_like(tree_ids),
        torch.zeros_like(tree_ids),
        torch.cat(arities_by_document),
        torch.cat(mandatory_by_document),
        document_ids,
    )


def _complete_basis_nodes(
    model: "TaskBasisSpectralTokenizer",
    geometry: PackedIntegerDescriptorRows,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    (
        root_tree_ids,
        root_codes,
        root_depths,
        root_arities,
        _,
        root_documents,
    ) = _basis_root_nodes(model, geometry)
    trees_by_document: list[torch.Tensor] = []
    codes_by_document: list[torch.Tensor] = []
    depths_by_document: list[torch.Tensor] = []
    arities_by_document: list[torch.Tensor] = []
    for document in range(geometry.values.shape[0]):
        maximum_depth = int(geometry.values[document, 5].to("cpu"))
        roots = torch.nonzero(root_documents.eq(document)).flatten()
        node_trees = [root_tree_ids.index_select(0, roots)]
        node_codes = [root_codes.index_select(0, roots)]
        node_depths = [root_depths.index_select(0, roots)]
        node_arities = [root_arities.index_select(0, roots)]
        branching = node_arities[0] > 0
        frontier_trees = node_trees[0][branching]
        frontier_codes = node_codes[0][branching]
        frontier_arities = node_arities[0][branching]
        for depth in range(maximum_depth):
            match frontier_trees.shape[0]:
                case 0:
                    break
                case _:
                    pass
            maximum_arity = int(frontier_arities.max().to("cpu"))
            slots = torch.arange(
                maximum_arity,
                dtype=torch.int64,
                device=geometry.values.device,
            )
            live = slots[None, :] < frontier_arities[:, None]
            parent_trees = frontier_trees[:, None].expand(
                -1,
                maximum_arity,
            )[live]
            parent_codes = frontier_codes[:, None].expand(
                -1,
                maximum_arity,
            )[live]
            parent_arities = frontier_arities[:, None].expand(
                -1,
                maximum_arity,
            )[live]
            child_slots = slots[None, :].expand(
                frontier_trees.shape[0],
                -1,
            )[live]
            child_codes = parent_codes * parent_arities + child_slots
            child_depths = torch.full_like(child_codes, depth + 1)
            child_arities = torch.where(
                child_depths < maximum_depth,
                parent_arities,
                torch.zeros_like(parent_arities),
            )
            node_trees.append(parent_trees)
            node_codes.append(child_codes)
            node_depths.append(child_depths)
            node_arities.append(child_arities)
            branching = child_arities > 0
            frontier_trees = parent_trees[branching]
            frontier_codes = child_codes[branching]
            frontier_arities = child_arities[branching]
        trees_by_document.append(torch.cat(node_trees))
        codes_by_document.append(torch.cat(node_codes))
        depths_by_document.append(torch.cat(node_depths))
        arities_by_document.append(torch.cat(node_arities))
    counts = torch.tensor(
        tuple(item.shape[0] for item in codes_by_document),
        dtype=torch.int64,
        device=geometry.values.device,
    )
    document_ids = torch.repeat_interleave(
        torch.arange(
            geometry.values.shape[0],
            dtype=torch.int64,
            device=geometry.values.device,
        ),
        counts,
    )
    return (
        torch.cat(trees_by_document),
        torch.cat(codes_by_document),
        torch.cat(depths_by_document),
        torch.cat(arities_by_document),
        document_ids,
    )


def _recover_basis_nodes(
    model: "TaskBasisSpectralTokenizer",
    geometry: PackedIntegerDescriptorRows,
    realized_code: HeaderRVQCode,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    values = geometry.values
    roots = _basis_root_nodes(model, geometry)
    (
        root_tree_ids,
        root_codes,
        root_depths,
        root_arities,
        root_mandatory,
        root_documents,
    ) = roots
    trees_by_document: list[torch.Tensor] = []
    codes_by_document: list[torch.Tensor] = []
    depths_by_document: list[torch.Tensor] = []
    arities_by_document: list[torch.Tensor] = []
    for document in range(values.shape[0]):
        body_count = int(values[document, 4].to("cpu"))
        maximum_depth = int(values[document, 5].to("cpu"))
        root_positions = torch.nonzero(root_documents.eq(document)).flatten()
        candidate_tree_ids = root_tree_ids.index_select(0, root_positions)
        candidate_codes = root_codes.index_select(0, root_positions)
        candidate_depths = root_depths.index_select(0, root_positions)
        candidate_arities = root_arities.index_select(0, root_positions)
        candidate_mandatory = root_mandatory.index_select(0, root_positions)
        root_scores = decode_header_document(
            model.encoder.realized_sparsity_rvq,
            realized_code,
            document,
            candidate_tree_ids,
            candidate_codes,
            candidate_depths,
            candidate_arities,
        )[:, 0]
        mandatory_positions = torch.nonzero(candidate_mandatory).flatten()
        optional_positions = torch.nonzero(
            ~candidate_mandatory & root_scores.gt(0)
        ).flatten()
        optional_count = min(
            max(body_count - mandatory_positions.shape[0], 0),
            optional_positions.shape[0],
        )
        match optional_count:
            case 0:
                selected_roots = mandatory_positions
            case _:
                selected_optional = optional_positions.index_select(
                    0,
                    torch.topk(
                        root_scores.index_select(0, optional_positions),
                        optional_count,
                        sorted=False,
                    ).indices,
                )
                selected_roots = torch.cat(
                    (mandatory_positions, selected_optional)
                )
        selected_roots = selected_roots.index_select(
            0,
            torch.argsort(
                candidate_tree_ids.index_select(0, selected_roots),
                stable=True,
            ),
        )
        node_trees = [candidate_tree_ids.index_select(0, selected_roots)]
        node_codes = [candidate_codes.index_select(0, selected_roots)]
        node_depths = [candidate_depths.index_select(0, selected_roots)]
        node_arities = [candidate_arities.index_select(0, selected_roots)]
        branching = node_arities[0] > 0
        frontier_trees = node_trees[0][branching]
        frontier_codes = node_codes[0][branching]
        frontier_arities = node_arities[0][branching]
        retained_total = node_trees[0].shape[0]
        for depth in range(maximum_depth):
            match frontier_trees.shape[0]:
                case 0:
                    break
                case _:
                    pass
            maximum_arity = int(frontier_arities.max().to("cpu"))
            slots = torch.arange(
                maximum_arity,
                dtype=torch.int64,
                device=values.device,
            )
            live = slots[None, :] < frontier_arities[:, None]
            candidate_trees = frontier_trees[:, None].expand(
                -1,
                maximum_arity,
            )[live]
            candidate_parent_codes = frontier_codes[:, None].expand(
                -1,
                maximum_arity,
            )[live]
            candidate_parent_arities = frontier_arities[:, None].expand(
                -1,
                maximum_arity,
            )[live]
            candidate_slots = slots[None, :].expand(
                frontier_trees.shape[0],
                -1,
            )[live]
            candidates = (
                candidate_parent_codes * candidate_parent_arities
                + candidate_slots
            )
            candidate_depths = torch.full_like(candidates, depth + 1)
            scores = decode_header_document(
                model.encoder.realized_sparsity_rvq,
                realized_code,
                document,
                candidate_trees,
                candidates,
                candidate_depths,
                candidate_parent_arities,
            )[:, 0]
            present = scores > 0
            present_positions = torch.nonzero(present).flatten()
            present_scores = scores[present]
            retained_count = min(
                max(body_count - retained_total, 0),
                present_positions.shape[0],
            )
            match retained_count:
                case 0:
                    break
                case _:
                    chosen = present_positions.index_select(
                        0,
                        torch.topk(
                            present_scores,
                            retained_count,
                            sorted=False,
                        ).indices,
                    )
                    order = torch.argsort(
                        candidates.index_select(0, chosen),
                        stable=True,
                    )
                    order = order[
                        torch.argsort(
                            candidate_trees.index_select(0, chosen).index_select(
                                0,
                                order,
                            ),
                            stable=True,
                        )
                    ]
                    chosen = chosen.index_select(0, order)
                    selected_trees = candidate_trees.index_select(0, chosen)
                    selected_codes = candidates.index_select(0, chosen)
                    selected_depths = candidate_depths.index_select(0, chosen)
                    selected_arities = torch.where(
                        selected_depths < maximum_depth,
                        candidate_parent_arities.index_select(0, chosen),
                        torch.zeros_like(selected_depths),
                    )
                    node_trees.append(selected_trees)
                    node_codes.append(selected_codes)
                    node_depths.append(selected_depths)
                    node_arities.append(selected_arities)
                    retained_total += retained_count
                    branching = selected_arities > 0
                    frontier_trees = selected_trees[branching]
                    frontier_codes = selected_codes[branching]
                    frontier_arities = selected_arities[branching]
        trees_by_document.append(torch.cat(node_trees))
        codes_by_document.append(torch.cat(node_codes))
        depths_by_document.append(torch.cat(node_depths))
        arities_by_document.append(torch.cat(node_arities))
    counts = torch.tensor(
        tuple(item.shape[0] for item in codes_by_document),
        dtype=torch.int64,
        device=values.device,
    )
    document_ids = torch.repeat_interleave(
        torch.arange(values.shape[0], dtype=torch.int64, device=values.device),
        counts,
    )
    return (
        torch.cat(trees_by_document),
        torch.cat(codes_by_document),
        torch.cat(depths_by_document),
        torch.cat(arities_by_document),
        document_ids,
    )


def decode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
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
    geometry = PackedIntegerDescriptorRows(
        values=torch.round(decoded_geometry.values).to(torch.int64),
        document_row_offsets=decoded_geometry.document_row_offsets,
    )
    geometry_lengths = geometry_tokens.document_offsets.diff()
    coordinate_counts = geometry.values[:, 11]
    intrinsic_counts = geometry.values[:, 12]
    realized_counts = geometry.values[:, 13]
    coordinate_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        torch.zeros_like(coordinate_counts),
        coordinate_counts,
    )
    intrinsic_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        coordinate_counts,
        intrinsic_counts,
    )
    realized_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        coordinate_counts + intrinsic_counts,
        realized_counts,
    )
    coordinate_code = HeaderRVQCode(
        coordinate_tokens.token_ids,
        coordinate_tokens.document_offsets,
    )
    intrinsic_code = HeaderRVQCode(
        intrinsic_tokens.token_ids,
        intrinsic_tokens.document_offsets,
    )
    realized_code = HeaderRVQCode(
        realized_tokens.token_ids,
        realized_tokens.document_offsets,
    )
    tree_ids, codes, depths, arities, document_ids = _recover_basis_nodes(
        model,
        geometry,
        realized_code,
    )
    basis_coordinates = model.encoder.basis_coordinates_rvq.decode(
        coordinate_code,
        tree_ids,
        codes,
        depths,
        arities,
        document_ids,
    )
    (
        complete_tree_ids,
        complete_codes,
        complete_depths,
        complete_arities,
        complete_document_ids,
    ) = _complete_basis_nodes(model, geometry)
    complete_basis_coordinates = model.encoder.basis_coordinates_rvq.decode(
        coordinate_code,
        complete_tree_ids,
        complete_codes,
        complete_depths,
        complete_arities,
        complete_document_ids,
    )
    match model.basis:
        case AudioChirpletConfig():
            layout = audio_chirplet_layout_from_codes(
                model.basis,
                geometry,
                tree_ids,
                codes,
                depths,
                document_ids,
                basis_coordinates,
            )
            complete_layout = audio_chirplet_layout_from_codes(
                model.basis,
                geometry,
                complete_tree_ids,
                complete_codes,
                complete_depths,
                complete_document_ids,
                complete_basis_coordinates,
            )
        case HaarTaskBasisConfig():
            layout = haar_layout_from_codes(
                model.basis,
                geometry,
                tree_ids,
                codes,
                depths,
                document_ids,
            )
            complete_layout = haar_layout_from_codes(
                model.basis,
                geometry,
                complete_tree_ids,
                complete_codes,
                complete_depths,
                complete_document_ids,
            )
    return DecodedTaskBasisMetadata(
        geometry=geometry,
        basis_coordinate_code=coordinate_code,
        intrinsic_code=intrinsic_code,
        realized_code=realized_code,
        complete_layout=complete_layout,
        layout=layout,
    )


def encode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    intrinsic_active_stage_counts: torch.Tensor | None = None,
    realized_active_stage_counts: torch.Tensor | None = None,
) -> PackedTaskBasisMetadataTokens:
    geometry_rvq = model.encoder.metadata_rvq
    coordinate_rvq = model.encoder.basis_coordinates_rvq
    intrinsic_rvq = model.encoder.intrinsic_sparsity_rvq
    realized_rvq = model.encoder.realized_sparsity_rvq
    coordinates = coordinate_rvq(packet.basis_coordinates)
    intrinsic = intrinsic_rvq(
        packet.intrinsic_sparsity,
        intrinsic_active_stage_counts,
    )
    realized = realized_rvq(
        packet.realized_sparsity,
        realized_active_stage_counts,
    )
    basis_coordinate_token_counts = (
        coordinates.code.document_token_offsets.diff()
    )
    sparsity_token_counts = torch.stack(
        (
            intrinsic.code.document_token_offsets.diff(),
            realized.code.document_token_offsets.diff(),
        ),
        dim=1,
    )
    geometry_values = packet.metadata_img_values.clone()
    geometry_values[:, 11] = basis_coordinate_token_counts
    geometry_values[:, 12:14] = sparsity_token_counts
    rows = PackedIntegerDescriptorRows(
        values=geometry_values,
        document_row_offsets=packet.metadata_img_document_row_offsets,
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
        torch.full(
            (row_count,),
            model.config.metadata_rvq_emit_exact_residual,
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
                coordinates.code.token_ids,
                coordinates.code.document_token_offsets,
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
    )
    intrinsic_residual = (
        intrinsic.reconstructed_values - packet.intrinsic_sparsity.values.detach()
    )
    intrinsic_loss = _document_mean(
        intrinsic_residual.square().mean(1),
        packet.intrinsic_sparsity.node_document_ids,
        packet.intrinsic_sparsity.node_document_offsets,
    )
    realized_targets = (packet.realized_sparsity.values + 1.0) * 0.5
    realized_row_loss = F.binary_cross_entropy_with_logits(
        realized.reconstructed_values,
        realized_targets,
        reduction="none",
    ).mean(1)
    realized_documents = packet.realized_sparsity.node_document_ids
    realized_offsets = packet.realized_sparsity.node_document_offsets
    document_count = realized_offsets.shape[0] - 1
    target_present = realized_targets[:, 0] > 0.5
    decoded_present = realized.reconstructed_values[:, 0] > 0
    target_count = _document_sum(
        target_present.to(torch.float32),
        realized_documents,
        document_count,
    )
    decoded_count = _document_sum(
        decoded_present.to(torch.float32),
        realized_documents,
        document_count,
    )
    matched_count = _document_sum(
        (target_present & decoded_present).to(torch.float32),
        realized_documents,
        document_count,
    )
    edge_count = realized_offsets.diff().to(torch.float32)
    correct_count = _document_sum(
        target_present.eq(decoded_present).to(torch.float32),
        realized_documents,
        document_count,
    )
    realized_loss = _document_mean(
        realized_row_loss,
        realized_documents,
        realized_offsets,
    )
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
        geometry_rvq_fit_loss=geometry.codebook_fit_loss,
        basis_coordinate_rvq_fit_loss=coordinates.fit_loss,
        sparsity_rvq_fit_loss=intrinsic.fit_loss + realized.fit_loss,
        sparsity_metric_columns=sparsity_metrics,
        sparsity_rvq_metric_columns=torch.stack(
            (
                coordinates.field_fit_loss,
                coordinates.latent_fit_loss,
                coordinates.entropy_bits_per_document,
                intrinsic.field_fit_loss,
                intrinsic.latent_fit_loss,
                intrinsic.entropy_bits_per_document,
                realized.field_fit_loss,
                realized.latent_fit_loss,
                realized.entropy_bits_per_document,
            )
        ),
        basis_coordinate_token_counts=basis_coordinate_token_counts,
        sparsity_token_counts=sparsity_token_counts,
    )


def initialize_task_basis_metadata_(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> None:
    """Calibrate the three field RVQs from one source-selected field pack."""

    match model.encoder.basis_coordinates_rvq.config.data_supported_initialization:
        case True:
            model.encoder.basis_coordinates_rvq.initialize_from_field_(
                packet.basis_coordinates
            )
        case False:
            pass

    match model.encoder.intrinsic_sparsity_rvq.config.data_supported_initialization:
        case True:
            model.encoder.intrinsic_sparsity_rvq.initialize_from_field_(
                packet.intrinsic_sparsity
            )
        case False:
            pass
    match model.encoder.realized_sparsity_rvq.config.data_supported_initialization:
        case True:
            model.encoder.realized_sparsity_rvq.initialize_from_field_(
                packet.realized_sparsity
            )
        case False:
            pass


def _header_rvq_rows(
    model: "TaskBasisSpectralTokenizer",
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    geometry_embedding: PackedLiteralPrefixEmbedding,
) -> PackedHeaderRows:
    geometry_rvq = model.encoder.metadata_rvq
    geometry_tokens = _geometry_token_documents(
        token_ids,
        document_offsets,
        document_end_token=geometry_rvq.token_layout.document_end,
    )
    geometry = geometry_rvq.decode(
        geometry_tokens.token_ids,
        geometry_tokens.document_offsets,
    )
    geometry_lengths = geometry_tokens.document_offsets.diff()
    field_token_counts = torch.round(geometry.values[:, 11:14]).to(torch.int64)
    coordinate_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        torch.zeros_like(field_token_counts[:, 0]),
        field_token_counts[:, 0],
    )
    intrinsic_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        field_token_counts[:, 0],
        field_token_counts[:, 1],
    )
    realized_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        field_token_counts[:, 0] + field_token_counts[:, 1],
        field_token_counts[:, 2],
    )
    rows = (
        PackedHeaderRows(
            geometry_embedding.embedding(geometry_tokens.token_ids),
            geometry_tokens.document_offsets,
        ),
        PackedHeaderRows(
            model.encoder.basis_coordinates_rvq.token_rows(
                HeaderRVQCode(
                    coordinate_tokens.token_ids,
                    coordinate_tokens.document_offsets,
                )
            ),
            coordinate_tokens.document_offsets,
        ),
        PackedHeaderRows(
            model.encoder.intrinsic_sparsity_rvq.token_rows(
                HeaderRVQCode(
                    intrinsic_tokens.token_ids,
                    intrinsic_tokens.document_offsets,
                )
            ),
            intrinsic_tokens.document_offsets,
        ),
        PackedHeaderRows(
            model.encoder.realized_sparsity_rvq.token_rows(
                HeaderRVQCode(
                    realized_tokens.token_ids,
                    realized_tokens.document_offsets,
                )
            ),
            realized_tokens.document_offsets,
        ),
    )
    lengths = torch.stack(tuple(item.document_offsets.diff() for item in rows))
    total_lengths = lengths.sum(0)
    output_offsets = torch.cat(
        (total_lengths.new_zeros(1), total_lengths.cumsum(0))
    )
    output = rows[0].rows.new_empty(output_offsets[-1], rows[0].rows.shape[1])
    documents = torch.arange(
        total_lengths.shape[0],
        dtype=torch.int64,
        device=output.device,
    )
    preceding = torch.zeros_like(total_lengths)
    for item, item_lengths in zip(rows, lengths, strict=True):
        source_documents = torch.repeat_interleave(documents, item_lengths)
        source_positions = torch.arange(
            source_documents.shape[0],
            device=output.device,
        )
        local = source_positions - item.document_offsets.index_select(
            0,
            source_documents,
        )
        destinations = (
            output_offsets.index_select(0, source_documents)
            + preceding.index_select(0, source_documents)
            + local
        )
        output.index_copy_(0, destinations, item.rows)
        preceding = preceding + item_lengths
    return PackedHeaderRows(output, output_offsets)


def prepare_literal_sequence(
    header_rows: torch.Tensor,
    header_document_offsets: torch.Tensor,
    continuous_rows: torch.Tensor,
    continuous_document_offsets: torch.Tensor,
    local_window: int,
) -> PreparedLiteralSequence:
    packed_layout = prepare_packed_literal_prefix_layout(
        header_document_offsets,
        continuous_document_offsets,
    )
    values = continuous_rows.new_empty(
        header_rows.shape[0] + continuous_rows.shape[0],
        continuous_rows.shape[1],
    )
    values.index_copy_(
        0,
        packed_layout.literal_positions,
        header_rows.to(continuous_rows.dtype),
    )
    values.index_copy_(
        0,
        packed_layout.continuous_positions,
        continuous_rows,
    )
    packed = PackedLiteralPrefixEmbeddingResult(
        values=values,
        document_offsets=packed_layout.document_offsets,
        local_ordinals=packed_layout.local_ordinals,
        literal_positions=packed_layout.literal_positions,
        continuous_positions=packed_layout.continuous_positions,
    )
    document_ids = counted_document_ids(
        packed.document_offsets,
        packed.values.shape[0],
    )
    return PreparedLiteralSequence(
        packed=packed,
        block_mask=build_sparse_packed_local_causal_block_mask(
            document_offsets=packed.document_offsets,
            document_ids=document_ids,
            positions=packed.local_ordinals,
            local_window=local_window,
        ),
    )


def prepare_task_basis_encoding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    intrinsic_active_stage_counts: torch.Tensor | None = None,
    realized_active_stage_counts: torch.Tensor | None = None,
) -> PreparedTaskBasisEncoding:
    metadata = encode_task_basis_metadata(
        model,
        packet,
        intrinsic_active_stage_counts,
        realized_active_stage_counts,
    )
    decoded = decode_task_basis_metadata(
        model,
        metadata.token_ids,
        metadata.document_token_offsets,
    )
    aligned = align_basis_rows(packet.rows, decoded.layout)
    scales = decoded.layout.normalization_scales.index_select(
        0,
        aligned.document_ids,
    )
    normalized = aligned.values / scales[:, None]
    header = _header_rvq_rows(
        model,
        metadata.token_ids,
        metadata.document_token_offsets,
        model.encoder.metadata_embedding,
    )
    literal = prepare_literal_sequence(
        header.rows,
        header.document_offsets,
        embed_task_basis_rows(model, normalized),
        aligned.document_offsets,
        model.encoder.backbone.config.context_length,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        packed=literal.packed,
        content_document_offsets=aligned.document_offsets,
        block_mask=literal.block_mask,
    )


def encode_task_basis_prepared(
    encoder: TaskBasisEncoder,
    prepared: PreparedTaskBasisEncoding,
    workspace: PackedCausalTransformerWorkspace,
) -> TaskBasisEncoderOutput:
    hidden = encoder.backbone(
        prepared.packed.values,
        prepared.packed.local_ordinals,
        prepared.block_mask,
        prepared.packed.document_offsets[-1].to(torch.int32),
        workspace,
    )
    content_states = hidden.index_select(0, prepared.packed.continuous_positions)
    return TaskBasisEncoderOutput(
        encoding=TaskBasisEncoding(
            metadata_token_ids=prepared.metadata_tokens.token_ids,
            metadata_document_offsets=(
                prepared.metadata_tokens.document_token_offsets
            ),
            content_latents=encoder.latent_projection(content_states),
        ),
        metadata_tokens=prepared.metadata_tokens,
        states=hidden,
        block_mask=prepared.block_mask,
    )


def prepare_task_basis_decoding(
    model: "TaskBasisSpectralTokenizer",
    encoding: TaskBasisEncoding,
) -> PreparedTaskBasisDecoding:
    decoder = model.decoder
    decoded = decode_task_basis_metadata(
        model,
        encoding.metadata_token_ids,
        encoding.metadata_document_offsets,
    )
    header = _header_rvq_rows(
        model,
        encoding.metadata_token_ids,
        encoding.metadata_document_offsets,
        decoder.metadata_embedding,
    )
    literal = prepare_literal_sequence(
        header.rows,
        header.document_offsets,
        decoder.latent_embedding(encoding.content_latents),
        decoded.layout.document_offsets,
        decoder.backbone.config.context_length,
    )
    return PreparedTaskBasisDecoding(
        metadata=decoded,
        layout=decoded.layout,
        packed=literal.packed,
        block_mask=literal.block_mask,
    )


def decode_task_basis_prepared(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisDecoding,
    workspace: PackedCausalTransformerWorkspace,
) -> TaskBasisDecoding:
    decoder = model.decoder
    hidden = decoder.backbone(
        prepared.packed.values,
        prepared.packed.local_ordinals,
        prepared.block_mask,
        prepared.packed.document_offsets[-1].to(torch.int32),
        workspace,
    )
    normalized = decoder.basis_row_unembedding(
        hidden.index_select(0, prepared.packed.continuous_positions)
    )
    layout = prepared.layout
    scales = layout.normalization_scales.index_select(0, layout.document_ids)
    live = (
        torch.arange(normalized.shape[1], device=normalized.device)[None, :]
        < layout.valid_counts[:, None]
    )
    values = torch.where(
        live,
        normalized.to(torch.float32) * scales[:, None],
        torch.zeros_like(normalized, dtype=torch.float32),
    )
    return TaskBasisDecoding(
        rows=PackedBasisRows(
            values=values,
            addresses=layout.addresses,
            tree_ids=layout.tree_ids,
            refinement_codes=layout.refinement_codes,
            refinement_depths=layout.refinement_depths,
            valid_counts=layout.valid_counts,
            document_ids=layout.document_ids,
            document_offsets=layout.document_offsets,
        ),
        metadata=prepared.metadata,
        states=hidden,
        block_mask=prepared.block_mask,
    )


def allocate_task_basis_workspace(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    device: torch.device | str,
) -> TaskBasisExecutionWorkspace:
    row_capacity = prepared.packed.values.shape[0]
    return TaskBasisExecutionWorkspace(
        encoder=model.encoder.backbone.allocate_execution_workspace(
            row_capacity=row_capacity,
            device=device,
        ),
        decoder=model.decoder.backbone.allocate_execution_workspace(
            row_capacity=row_capacity,
            device=device,
        ),
    )


def execute_task_basis_autoencoding(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    workspace: TaskBasisExecutionWorkspace,
) -> TaskBasisAutoencoding:
    encoded = encode_task_basis_prepared(
        model.encoder,
        prepared,
        workspace.encoder,
    )
    decoding = prepare_task_basis_decoding(model, encoded.encoding)
    return TaskBasisAutoencoding(
        encoder=encoded,
        decoder=decode_task_basis_prepared(
            model,
            decoding,
            workspace.decoder,
        ),
    )


def autoencode_task_basis(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    intrinsic_active_stage_counts: torch.Tensor | None = None,
    realized_active_stage_counts: torch.Tensor | None = None,
) -> TaskBasisAutoencoding:
    prepared = prepare_task_basis_encoding(
        model,
        packet,
        intrinsic_active_stage_counts,
        realized_active_stage_counts,
    )
    device = packet.rows.values.device
    required_capacity = prepared.packed.values.shape[0]
    cached = model._workspace_by_device.get(device)
    if cached is None or required_capacity > cached[0]:
        workspace = allocate_task_basis_workspace(model, prepared, device)
        model._workspace_by_device[device] = (required_capacity, workspace)
    else:
        workspace = cached[1]
    return execute_task_basis_autoencoding(model, prepared, workspace)


__all__ = [
    "PackedHeaderRows",
    "PackedTokenDocuments",
    "PreparedLiteralSequence",
    "TaskBasisAutoencoding",
    "TaskBasisExecutionWorkspace",
    "allocate_task_basis_workspace",
    "autoencode_task_basis",
    "autoembed_task_basis_rows",
    "decode_task_basis_metadata",
    "decode_task_basis_prepared",
    "embed_task_basis_rows",
    "encode_task_basis_metadata",
    "initialize_task_basis_metadata_",
    "encode_task_basis_prepared",
    "execute_task_basis_autoencoding",
    "prepare_literal_sequence",
    "prepare_task_basis_decoding",
    "prepare_task_basis_encoding",
]
