"""Configuration products, tensor relations, RVQ, literal prefix, and fabric."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from importlib.util import find_spec
from typing import NamedTuple

import torch
from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import (
    ConfiguredLatentEmbedding,
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQ,
    IntegerMetadataRVQConfig,
    IntegerMetadataRVQTokenLayout,
)
from de_fault_transformer.model_execution import bind_model_execution_
from torch import nn

from src.data.header import (
    PackedBasisGraphField,
    PackedBasisLayout,
    PackedBasisRows,
    PackedCoefficientPatches,
    PackedLiteralPrefixLayout,
    PreparedEpsilonZTCRelation,
    basis_graph_field_document_relation,
    exclusive_prefix_offsets,
    live_scalar_mask,
)

from .coefficient_projection import (
    CoefficientPatchProjection,
    initialize_coefficient_projection_biases_,
)
from .epsilon_ztc_estimator import EpsilonZTCEstimator, EpsilonZTCEstimatorConfig
from .packed_causal_transformer import PackedCausalTransformer
from .sparse_packed_attention import ProjectedAttentionConfig

_with_triton = find_spec("triton") is not None
if _with_triton:
    import triton
    import triton.language as tl

    from src.data.ragged_search_triton import find_lower_bound


class PackedLiteralPrefixSpanPositions(NamedTuple):
    """Literal/body source positions aligned to one physical row selection."""

    literal_physical_positions: torch.Tensor
    literal_row_positions: torch.Tensor
    continuous_physical_positions: torch.Tensor
    continuous_row_positions: torch.Tensor


class PackedSortedRelationIntersection(NamedTuple):
    """Query and source rows for one sorted relation intersection."""

    query_positions: torch.Tensor
    source_positions: torch.Tensor


if _with_triton:
    @triton.jit
    def _sorted_relation_intersection_kernel(
        probes, table, insertions, present, count, table_count, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = row < count
        value = tl.load(probes + row, live, other=0)
        low = find_lower_bound(table, 0, table_count, value, live)
        found = live & (low < table_count)
        found = found & (tl.load(table + low, found, other=0) == value)
        tl.store(insertions + row, low, live)
        tl.store(present + row, found, live)


def packed_sorted_relation_intersection(
    source_positions: torch.Tensor,
    query_positions: torch.Tensor,
) -> PackedSortedRelationIntersection:
    """Join sorted unique position relations by streaming the smaller operand."""

    source_is_probe = source_positions.shape[0] <= query_positions.shape[0]
    probes, table = (
        (source_positions, query_positions)
        if source_is_probe
        else (query_positions, source_positions)
    )
    insertions = torch.empty_like(probes)
    present = torch.empty(probes.shape[0], dtype=torch.bool, device=probes.device)
    if probes.numel():
        _sorted_relation_intersection_kernel[(triton.cdiv(probes.numel(), 256),)](
            probes, table, insertions, present, probes.numel(), table.numel(), BLOCK=256,
        )
    probe_positions = torch.nonzero(present).flatten()
    table_positions = insertions.index_select(0, probe_positions)
    return PackedSortedRelationIntersection(
        *(
            (table_positions, probe_positions)
            if source_is_probe
            else (probe_positions, table_positions)
        )
    )


def packed_literal_prefix_span_positions(
    layout: PackedLiteralPrefixLayout,
    physical_positions: torch.Tensor,
) -> PackedLiteralPrefixSpanPositions:
    """Resolve packed sequence rows to their literal or continuous operands."""

    literal = packed_sorted_relation_intersection(
        layout.literal_positions,
        physical_positions,
    )
    continuous = packed_sorted_relation_intersection(
        layout.continuous_positions,
        physical_positions,
    )
    return PackedLiteralPrefixSpanPositions(
        literal_physical_positions=literal.query_positions,
        literal_row_positions=literal.source_positions,
        continuous_physical_positions=continuous.query_positions,
        continuous_row_positions=continuous.source_positions,
    )


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class GraphFieldRVQConfig(NamedTuple):
    field_width: int
    block_width: int
    stage_count: int
    codebook_size: int

    @property
    def vocabulary_size(self) -> int:
        return self.stage_count * self.codebook_size


class GraphFieldRVQEncoding(NamedTuple):
    """Codes plus one unreduced fit numerator per source field row."""

    code: PackedTokenDocuments
    reconstructed_values: torch.Tensor
    row_fit_numerators: torch.Tensor


class _GraphFieldBlocks(NamedTuple):
    values: torch.Tensor
    document_offsets: torch.Tensor
    row_block_ids: torch.Tensor
    row_block_ordinals: torch.Tensor
    valid_counts: torch.Tensor


def _graph_field_blocks(
    field: PackedBasisGraphField,
    block_width: int,
) -> _GraphFieldBlocks:
    """Split the already ordered field rows into document-local float blocks."""

    row_document_ids, row_document_offsets = basis_graph_field_document_relation(
        field
    )
    document_lengths = row_document_offsets.diff()
    document_block_counts = torch.div(
        document_lengths + block_width - 1,
        block_width,
        rounding_mode="floor",
    )
    document_block_offsets = exclusive_prefix_offsets(document_block_counts)
    row_ordinals = torch.arange(
        field.values.shape[0],
        dtype=torch.int64,
        device=field.values.device,
    ) - row_document_offsets.index_select(0, row_document_ids)
    block_ids = document_block_offsets.index_select(
        0,
        row_document_ids,
    ) + torch.div(row_ordinals, block_width, rounding_mode="floor")
    block_ordinals = torch.remainder(row_ordinals, block_width)
    block_count = int(document_block_offsets[-1].to("cpu"))
    blocks = field.values.new_zeros(
        block_count,
        block_width,
        field.values.shape[1],
    )
    blocks.flatten(0, 1).index_copy_(
        0,
        block_ids * block_width + block_ordinals,
        field.values,
    )
    block_valid_counts = torch.zeros(
        block_count,
        dtype=torch.int64,
        device=field.values.device,
    ).scatter_reduce(
        0,
        block_ids,
        block_ordinals + 1,
        reduce="amax",
        include_self=True,
    )
    return _GraphFieldBlocks(
        values=blocks,
        document_offsets=document_block_offsets,
        row_block_ids=block_ids,
        row_block_ordinals=block_ordinals,
        valid_counts=block_valid_counts,
    )


class GraphFieldResidualVQ(nn.Module):
    """Quantize causal graph-field rows without embedding graph coordinates."""

    def __init__(
        self,
        config: GraphFieldRVQConfig,
        *,
        device: torch.device | str,
    ) -> None:
        super().__init__()
        self.codebook = nn.Parameter(
            torch.randn(
                config.stage_count,
                config.codebook_size,
                config.block_width,
                config.field_width,
                device=device,
                dtype=torch.float32,
            )
            * (config.block_width * config.field_width) ** -0.5
        )
        self.base_field = nn.Parameter(
            torch.zeros(
                config.field_width,
                device=device,
                dtype=torch.float32,
            )
        )
        self.config = config

    @property
    def vocabulary_size(self) -> int:
        return self.config.vocabulary_size

    def forward(
        self,
        field: PackedBasisGraphField,
    ) -> GraphFieldRVQEncoding:
        source = field.values.to(torch.float32)
        blocks = _graph_field_blocks(field, self.config.block_width)
        match blocks.values.shape[0]:
            case 0:
                return GraphFieldRVQEncoding(
                    code=PackedTokenDocuments(
                        token_ids=field.document_offsets.new_empty(0),
                        document_offsets=blocks.document_offsets,
                    ),
                    reconstructed_values=source.new_empty(source.shape),
                    row_fit_numerators=source.new_empty(0),
                )
            case _:
                pass
        live = live_scalar_mask(blocks.values, blocks.valid_counts)
        live = live[..., None].expand_as(blocks.values).to(torch.float32)
        reconstructed = self.base_field.expand_as(blocks.values)
        selected_by_stage: list[torch.Tensor] = []
        for stage in range(self.config.stage_count):
            residual = (blocks.values - reconstructed).detach()
            flattened_residual = (residual * live).flatten(1)
            flattened_codebook = self.codebook[stage].flatten(1)
            errors = (
                flattened_residual.square().sum(1, keepdim=True)
                + live.flatten(1)
                @ flattened_codebook.square().transpose(0, 1)
                - 2.0
                * flattened_residual
                @ flattened_codebook.transpose(0, 1)
            ) / (
                blocks.valid_counts.clamp_min(1).to(torch.float32)[:, None]
                * self.config.field_width
            )
            selected = torch.argmin(errors, dim=1)
            selected_by_stage.append(selected)
            reconstructed = reconstructed + self.codebook[stage].index_select(
                0,
                selected,
            )
        selected = torch.stack(selected_by_stage, dim=1)
        stage_offsets = self.config.codebook_size * torch.arange(
            self.config.stage_count,
            dtype=torch.int64,
            device=source.device,
        )
        token_ids = (selected + stage_offsets[None, :]).reshape(-1)
        token_offsets = blocks.document_offsets * self.config.stage_count
        reconstructed_values = reconstructed[
            blocks.row_block_ids,
            blocks.row_block_ordinals,
        ]
        row_fit_numerators = (
            (reconstructed_values - source.detach()).square()
            + 0.25 * (reconstructed_values.detach() - source).square()
        ).sum(1)
        return GraphFieldRVQEncoding(
            code=PackedTokenDocuments(token_ids, token_offsets),
            reconstructed_values=reconstructed_values,
            row_fit_numerators=row_fit_numerators,
        )


def reduction_plan(adjacency, rank, peers, teams):
    """One shortest-path tree per reduction interval.

    Minimize current maximum depth-local cable load among parents at equal
    distance. Both ends derive the same stream order without a control socket.
    """
    usage = Counter()
    plan = []
    stages = 0
    for root in sorted(adjacency):
        pending = deque([root])
        depth = {root: 0}
        while pending:
            node = pending.popleft()
            for other in sorted(adjacency[node]):
                if other not in depth:
                    depth[other] = depth[node] + 1
                    pending.append(other)
        needed = set(teams[root])
        for node, d in sorted(depth.items(), key=lambda v: (-v[1], v[0])):
            if d and node in needed:
                stages = max(stages, d)
                choices = (p for p in adjacency[node] if depth[p] == d - 1)
                parent = min(choices, key=lambda p: (usage[d, node, p], usage[node, p], p))
                needed.add(parent)
                usage[d, node, parent] += 1
                usage[node, parent] += 1
                if node == rank:
                    plan.append([d, peers.index(parent), 1, root])
                if parent == rank:
                    plan.append([d, peers.index(node), 0, root])
    return [*plan, [stages, -1, 0, 0]]


class Fabric:
    """MLX tensor parallelism over direct, scoped Thunderbolt links."""

    def __init__(self, path, port, rank, nodes=None, columns=None):
        import _tensor_group
        import mlx.core as mx
        from mlx.nn.layers.distributed import sum_gradients

        self._mx = mx
        self._tensor_group = _tensor_group
        adjacency = defaultdict(dict)
        for line in path.read_text().splitlines():
            i, j, local, remote = line.split()
            adjacency[int(i)][int(j)] = local, remote
        if nodes is not None:
            idx = {v: i for i, v in enumerate(nodes)}
            adjacency = {
                idx[u]: {idx[v]: links for v, links in adjacency[u].items() if v in idx}
                for u in nodes
            }
            rank = idx[rank]
        self.rank = rank
        self.size = len(adjacency)
        self.peers = sorted(adjacency[rank])
        local, remote = zip(*(adjacency[rank][p] for p in self.peers))
        if columns is None:
            columns = [tuple(sorted(adjacency))]
        teams = {n: team for team in columns for n in team}
        slots = [
            (1 + teams[n].index(n)) * (1 if rank in teams[n] else -1)
            for n in sorted(adjacency)
        ]
        plan = reduction_plan(adjacency, rank, self.peers, teams)
        self.group = _tensor_group.open(rank, self.size, port, self.peers, local, remote, plan, slots)
        self.fan_out = sum_gradients(self.group)

    def combine(self, x):
        # The collective's VJP is identity. Its dual, fan_out, sums adjoints.
        mx = self._mx
        return mx.distributed.all_sum(mx.contiguous(x.astype(mx.float32)), group=self.group)

    def scatter(self, x):
        mx = self._mx
        return mx.distributed.sum_scatter(mx.contiguous(x.astype(mx.float32)), group=self.group)

    def gather(self, x):
        mx = self._mx
        return mx.distributed.all_gather(mx.contiguous(x.astype(mx.float32)), group=self.group)

    def distribute(self, data, width):
        frame = memoryview(self._tensor_group.distribute(self.group, data, width))
        return (frame[i * width : (i + 1) * width] for i in range(self.size))

    def counters(self):
        calls, total, ns, workspace, *channels = self._tensor_group.counters(self.group)
        return dict(
            calls=calls,
            reduced=total,
            ns=ns,
            scratch=workspace,
            sent=channels[::2],
            received=channels[1::2],
            peers=self.peers,
        )


class PackedTaskBasisMetadataTokens(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor
    geometry_token_counts: torch.Tensor
    geometry_rvq_fit_contribution: torch.Tensor
    graph_field_rvq_fit_contribution: torch.Tensor
    intrinsic_sparsity_fit_contribution: torch.Tensor
    realized_sparsity_fit_contribution: torch.Tensor


class TaskBasisTransformerConfig(NamedTuple):
    num_layers: int
    hidden_dim: int
    normalization_eps: float
    ffn_native_kernel_target: str | None
    projection: IndependentProjectionConfig
    ffn: FFNConfig
    attention: ProjectedAttentionConfig


class TaskBasisSITConfig(NamedTuple):
    hidden_dim: int
    latent_dim: int
    coefficients_per_patch: int
    coefficient_projection_gain_exponent: float
    basis_row_embedding: IndependentProjectionConfig
    basis_row_unembedding: IndependentProjectionConfig
    metadata_rvq: IntegerMetadataRVQConfig
    metadata_rvq_dtype: torch.dtype
    metadata_rvq_stage_count: int
    intrinsic_sparsity_rvq: GraphFieldRVQConfig
    realized_sparsity_rvq: GraphFieldRVQConfig
    epsilon_ztc_estimator: EpsilonZTCEstimatorConfig
    encoder_backbone: TaskBasisTransformerConfig
    decoder_backbone: TaskBasisTransformerConfig

    @property
    def metadata_vocabulary_size(self) -> int:
        return (
            IntegerMetadataRVQTokenLayout.from_config(
                self.metadata_rvq
            ).vocabulary_limit
            + self.intrinsic_sparsity_rvq.vocabulary_size
            + self.realized_sparsity_rvq.vocabulary_size
        )


class PreparedTaskBasisEncoding(NamedTuple):
    """Once-prepared literal IDs and C-lane source-authored body relations."""

    metadata_tokens: PackedTaskBasisMetadataTokens
    layout: PackedBasisLayout
    rows: PackedBasisRows
    patches: PackedCoefficientPatches
    value_scalar_capacity: int
    sequence_layout: PackedLiteralPrefixLayout


class PreparedEpsilonZTCEncoding(NamedTuple):
    """Compact label-censored relation and its literal geometry IDs."""

    relation: PreparedEpsilonZTCRelation
    geometry_token_ids: torch.Tensor


class TaskBasisEncoding(NamedTuple):
    """Prepared document encoding and its independently releasable edge relation."""

    document: PreparedTaskBasisEncoding
    epsilon_ztc: PreparedEpsilonZTCEncoding


class TaskBasisDecoderSpanOutput(NamedTuple):
    """Normalized coefficient rows from one exact continuation span."""

    layout: PackedBasisLayout
    normalized_values: torch.Tensor
    patch_owners: torch.Tensor
    patch_positions: torch.Tensor


class TaskBasisEncoder(nn.Module):
    """Map literal metadata and compact basis rows into one H-rank sequence."""

    def __init__(
        self,
        config: TaskBasisSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.metadata_rvq = IntegerMetadataRVQ(
            config.metadata_rvq,
            device=device,
            dtype=config.metadata_rvq_dtype,
        )
        self.intrinsic_sparsity_rvq = GraphFieldResidualVQ(
            config.intrinsic_sparsity_rvq,
            device=device,
        )
        self.realized_sparsity_rvq = GraphFieldResidualVQ(
            config.realized_sparsity_rvq,
            device=device,
        )
        self.metadata_embedding = nn.Embedding(
            config.metadata_vocabulary_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.coarsest_basis_row_embedding = CoefficientPatchProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_embedding,
            seed_offset=0,
            device=device,
            dtype=dtype,
        )
        self.refined_basis_row_embedding = CoefficientPatchProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_embedding,
            seed_offset=1,
            device=device,
            dtype=dtype,
        )
        initialize_coefficient_projection_biases_(
            self.coarsest_basis_row_embedding,
            self.refined_basis_row_embedding,
        )
        self.backbone = PackedCausalTransformer(
            config.encoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.epsilon_ztc_shallow = EpsilonZTCEstimator(
            config.epsilon_ztc_estimator,
            hidden_dim=config.hidden_dim,
            seed_offset=30000,
            device=device,
            dtype=dtype,
        )
        self.epsilon_ztc_deep = EpsilonZTCEstimator(
            config.epsilon_ztc_estimator,
            hidden_dim=config.hidden_dim,
            seed_offset=40000,
            device=device,
            dtype=dtype,
        )
        self.latent_projection = ConfiguredProjection(
            config.hidden_dim,
            config.latent_dim,
            config.encoder_backbone.projection,
            seed_offset=10000,
            device=device,
            dtype=dtype,
        )
        self.config = config


class TaskBasisDecoder(nn.Module):
    """Recover the constructed coefficient rows from their H-rank latents."""

    def __init__(
        self,
        config: TaskBasisSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.latent_embedding = ConfiguredLatentEmbedding(
            config.latent_dim,
            config.hidden_dim,
            config.decoder_backbone.projection,
            seed_offset=10000,
            device=device,
            dtype=dtype,
        )
        self.metadata_embedding = nn.Embedding(
            config.metadata_vocabulary_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.backbone = PackedCausalTransformer(
            config.decoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.coarsest_basis_row_unembedding = CoefficientPatchProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_unembedding,
            seed_offset=0,
            device=device,
            dtype=dtype,
        )
        self.refined_basis_row_unembedding = CoefficientPatchProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_unembedding,
            seed_offset=1,
            device=device,
            dtype=dtype,
        )
        initialize_coefficient_projection_biases_(
            self.coarsest_basis_row_unembedding,
            self.refined_basis_row_unembedding,
        )


class TaskBasisSpectralTokenizer(nn.Module):
    """Own one standard H-rank embedding/unembedding and one SiT trunk pair.

    Source selection remains outside the model. The model consumes only the
    declared geometry records and packed coefficient rows.
    """

    def __init__(
        self,
        config: TaskBasisSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = TaskBasisEncoder(config, device=device, dtype=dtype)
        self.decoder = TaskBasisDecoder(config, device=device, dtype=dtype)
        self._encoder_workspace_by_device = {}
        self._epsilon_ztc_encoder_workspace_by_device = {}
        self._decoder_workspace_by_device = {}
        self.config = config
        bind_model_execution_(self)


__all__ = [
    "Fabric",
    "GraphFieldRVQConfig",
    "GraphFieldRVQEncoding",
    "GraphFieldResidualVQ",
    "PackedLiteralPrefixSpanPositions",
    "PackedSortedRelationIntersection",
    "PackedTaskBasisMetadataTokens",
    "PackedTokenDocuments",
    "PreparedEpsilonZTCEncoding",
    "PreparedTaskBasisEncoding",
    "TaskBasisDecoder",
    "TaskBasisDecoderSpanOutput",
    "TaskBasisEncoder",
    "TaskBasisEncoding",
    "TaskBasisSITConfig",
    "TaskBasisSpectralTokenizer",
    "TaskBasisTransformerConfig",
    "packed_literal_prefix_span_positions",
    "packed_sorted_relation_intersection",
    "reduction_plan",
]
