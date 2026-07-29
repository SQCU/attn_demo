"""Learned routed sparse dot-product attention.

This module never forms a token-by-token ``N x N`` score matrix.  Tokens are
grouped only by their existing sequence order.  A learned source router assigns
each source block to one route, and a learned variable-support query router
selects zero to ``selected_routes`` route memories for each query block.
Within every selected route, attention is ordinary scaled QK dot-product
attention and an exact softmax over at most
``source_capacity * block_size`` gathered source tokens.

The query route buffer always has ``selected_routes`` slots, but its learned
categorical support count is in ``0..selected_routes``.  Inactive slots have
exactly zero forward contribution.  Their straight-through gates still see the
candidate sparse-attention result, so a zero-support block can learn to turn a
route on.  Source blocks use learned top-1 routing; the selected source gate is
also straight-through and multiplies gathered values.

Every query block can gather only complete preceding blocks, and its route
decision uses its earliest valid token. This avoids leaking later tokens
through a block summary or through capacity eviction. The mechanism is
strictly block-causal and has no bidirectional execution mode; within-block
context is left to the residual/coupling stream rather than hidden dense local
attention.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .normalization import RMSPostNorm
from .routing import (
    LearnedTopKRouter,
    LearnedVariableSupportRouter,
    TopKRouting,
    VariableSupportRouting,
)


class SparseAttentionAux(NamedTuple):
    """Routing, support, and capacity diagnostics for the training objective."""

    balance_loss: torch.Tensor
    router_z_loss: torch.Tensor
    support_entropy: torch.Tensor
    mean_support: torch.Tensor
    expected_support: torch.Tensor
    active_slot_fraction: torch.Tensor
    source_slot_fraction: torch.Tensor
    query_importance: torch.Tensor
    query_load: torch.Tensor
    source_importance: torch.Tensor
    source_load: torch.Tensor
    support_histogram: torch.Tensor


class _PreparedInput(NamedTuple):
    normalized: torch.Tensor
    token_mask: torch.Tensor
    block_mask: torch.Tensor
    source_summary: torch.Tensor
    query_summary: torch.Tensor
    sequence: int
    padded_sequence: int
    blocks: int


class _RouteLayout(NamedTuple):
    query: VariableSupportRouting
    source: TopKRouting
    source_block_indices: torch.Tensor
    source_block_valid: torch.Tensor
    source_gates: torch.Tensor


class LearnedRoutedSparseAttention(torch.nn.Module):
    """Content-routed, fixed-capacity sparse dot-product attention.

    Inputs and outputs have shape ``[..., sequence, model]``.  An optional
    boolean ``attention_mask`` has shape ``[..., sequence]``.

    ``selected_routes`` is a capacity ceiling, not a mandatory support size.
    The query router learns a categorical support count from zero through that
    ceiling.  ``source_capacity`` counts source *blocks* per selected route;
    each sparse softmax therefore sees at most
    ``source_capacity * block_size`` source tokens.
    """

    def __init__(
        self,
        *,
        model: int,
        heads: int,
        head_width: int,
        block_size: int,
        routes: int,
        selected_routes: int,
        source_capacity: int,
        eps: float = 1e-6,
        router_temperature: float = 1.0,
        support_temperature: float = 1.0,
        router_bias: bool = True,
    ) -> None:
        super().__init__()
        for name, value in (
            ("model", model),
            ("heads", heads),
            ("head_width", head_width),
            ("block_size", block_size),
            ("routes", routes),
            ("selected_routes", selected_routes),
            ("source_capacity", source_capacity),
        ):
            if value <= 0:
                raise ValueError(f"sparse attention {name} must be positive")
        if selected_routes > routes:
            raise ValueError("selected routes cannot exceed the route count")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("sparse attention epsilon must be finite and positive")
        if (
            not math.isfinite(router_temperature)
            or router_temperature <= 0.0
            or not math.isfinite(support_temperature)
            or support_temperature <= 0.0
        ):
            raise ValueError("sparse attention temperatures must be positive")

        self.model = int(model)
        self.heads = int(heads)
        self.head_width = int(head_width)
        self.inner = self.heads * self.head_width
        self.block_size = int(block_size)
        self.routes = int(routes)
        self.selected_routes = int(selected_routes)
        self.source_capacity = int(source_capacity)
        self.eps = float(eps)

        self.input_norm = RMSPostNorm(
            self.model,
            eps=self.eps,
            elementwise_affine=True,
        )
        self.query_router = LearnedVariableSupportRouter(
            self.model,
            self.routes,
            top_k=self.selected_routes,
            temperature=router_temperature,
            support_temperature=support_temperature,
            bias=router_bias,
        )
        self.source_router = LearnedTopKRouter(
            self.model,
            self.routes,
            top_k=1,
            temperature=router_temperature,
            bias=router_bias,
        )
        self.qkv = torch.nn.Linear(
            self.model,
            3 * self.inner,
            bias=False,
        )
        self.output = torch.nn.Linear(
            self.inner,
            self.model,
            bias=False,
        )

    def _prepare(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> _PreparedInput:
        if hidden.ndim < 2 or hidden.shape[-1] != self.model:
            raise ValueError(
                "sparse attention input must have shape "
                f"[..., sequence, {self.model}]"
            )
        sequence = hidden.shape[-2]
        if sequence <= 0:
            raise ValueError("sparse attention sequence must be nonempty")
        flat = hidden.reshape(-1, sequence, self.model)
        batch = flat.shape[0]

        if attention_mask is None:
            flat_mask = torch.ones(
                batch,
                sequence,
                dtype=torch.bool,
                device=hidden.device,
            )
        else:
            if attention_mask.shape != hidden.shape[:-1]:
                raise ValueError(
                    "attention mask must match every input dimension "
                    "except model width"
                )
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention mask must be boolean")
            flat_mask = attention_mask.reshape(batch, sequence)

        padding = (-sequence) % self.block_size
        normalized = self.input_norm(flat)
        normalized = torch.nn.functional.pad(
            normalized,
            (0, 0, 0, padding),
        )
        token_mask = torch.nn.functional.pad(
            flat_mask,
            (0, padding),
            value=False,
        )
        padded_sequence = normalized.shape[1]
        blocks = padded_sequence // self.block_size
        blocked = normalized.reshape(
            batch,
            blocks,
            self.block_size,
            self.model,
        )
        block_mask = token_mask.reshape(
            batch,
            blocks,
            self.block_size,
        )
        block_valid = block_mask.any(dim=-1)
        weights = block_mask.to(normalized.dtype).unsqueeze(-1)
        source_summary = (blocked * weights).sum(dim=2)
        source_summary = source_summary / weights.sum(dim=2).clamp_min(1.0)

        first_valid = block_mask.to(torch.int64).argmax(dim=-1)
        query_summary = blocked.gather(
            2,
            first_valid[..., None, None].expand(
                batch,
                blocks,
                1,
                self.model,
            ),
        ).squeeze(2)
        query_summary = query_summary * block_valid.to(
            query_summary.dtype
        ).unsqueeze(-1)
        return _PreparedInput(
            normalized=normalized,
            token_mask=token_mask,
            block_mask=block_mask,
            source_summary=source_summary,
            query_summary=query_summary,
            sequence=sequence,
            padded_sequence=padded_sequence,
            blocks=blocks,
        )

    def _route_layout(self, prepared: _PreparedInput) -> _RouteLayout:
        batch = prepared.normalized.shape[0]
        blocks = prepared.blocks
        block_valid = prepared.block_mask.any(dim=-1)
        query = self.query_router(prepared.query_summary)
        source = self.source_router(prepared.source_summary)
        source_routes = source.indices[..., 0]
        batch_names = torch.arange(
            batch,
            dtype=torch.int64,
            device=prepared.normalized.device,
        ).unsqueeze(1)
        bucket_names = batch_names * self.routes + source_routes
        source_names = torch.arange(
            batch * blocks,
            dtype=torch.int64,
            device=prepared.normalized.device,
        ).reshape(batch, blocks)
        sentinel = batch * blocks

        # A per-route occurrence timeline lets every query gather the most
        # recent fixed-capacity prefix without consulting future blocks.
        assignments = torch.nn.functional.one_hot(
            source_routes,
            num_classes=self.routes,
        ).to(torch.int64)
        assignments = (
            assignments * block_valid.to(torch.int64).unsqueeze(-1)
        )
        prefix_counts = assignments.cumsum(dim=1)
        source_occurrences = prefix_counts.gather(
            -1,
            source_routes.unsqueeze(-1),
        ).squeeze(-1) - 1
        timeline_stride = blocks + 1
        destinations = (
            bucket_names * timeline_stride
            + torch.where(
                block_valid,
                source_occurrences,
                torch.full_like(source_occurrences, blocks),
            )
        )
        timeline = torch.full(
            (batch * self.routes * timeline_stride,),
            sentinel,
            dtype=torch.int64,
            device=prepared.normalized.device,
        ).scatter(
            0,
            destinations.reshape(-1),
            torch.where(
                block_valid,
                source_names,
                torch.full_like(source_names, sentinel),
            ).reshape(-1),
        ).reshape(batch, self.routes, timeline_stride)
        available_counts = torch.cat(
            (
                torch.zeros_like(prefix_counts[:, :1]),
                prefix_counts[:, :-1],
            ),
            dim=1,
        )
        selected_counts = available_counts.gather(-1, query.indices)
        offsets = torch.arange(
            self.source_capacity,
            dtype=selected_counts.dtype,
            device=prepared.normalized.device,
        )
        occurrences = selected_counts.unsqueeze(-1) - 1 - offsets
        source_block_valid = occurrences >= 0
        safe_occurrences = occurrences.clamp(min=0, max=blocks - 1)
        batch_index = torch.arange(
            batch,
            dtype=torch.int64,
            device=prepared.normalized.device,
        ).reshape(batch, 1, 1, 1).expand_as(safe_occurrences)
        route_index = query.indices.unsqueeze(-1).expand_as(
            safe_occurrences
        )
        source_block_indices = timeline[
            batch_index,
            route_index,
            safe_occurrences,
        ]
        source_block_valid = (
            source_block_valid
            & (source_block_indices != sentinel)
            & block_valid.unsqueeze(-1).unsqueeze(-1)
        )

        source_gate_by_block = source.selected_weights[..., 0].reshape(-1)
        padded_source_gates = torch.cat(
            (
                source_gate_by_block,
                torch.zeros_like(source_gate_by_block[:1]),
            )
        )
        source_gates = padded_source_gates.index_select(
            0,
            source_block_indices.reshape(-1),
        ).reshape_as(source_block_indices)
        return _RouteLayout(
            query=query,
            source=source,
            source_block_indices=source_block_indices,
            source_block_valid=source_block_valid,
            source_gates=source_gates,
        )

    def _attend(
        self,
        prepared: _PreparedInput,
        layout: _RouteLayout,
    ) -> torch.Tensor:
        batch = prepared.normalized.shape[0]
        blocks = prepared.blocks
        projected = self.qkv(prepared.normalized)
        query, key, value = projected.chunk(3, dim=-1)
        query = query.reshape(
            batch,
            blocks,
            self.block_size,
            self.heads,
            self.head_width,
        ).permute(0, 1, 3, 2, 4)
        key_blocks = key.reshape(
            batch * blocks,
            self.block_size,
            self.heads,
            self.head_width,
        )
        value_blocks = value.reshape_as(key_blocks)
        padded_keys = torch.cat((key_blocks, torch.zeros_like(key_blocks[:1])))
        padded_values = torch.cat(
            (value_blocks, torch.zeros_like(value_blocks[:1]))
        )

        source_shape = (
            batch,
            blocks,
            self.selected_routes,
            self.source_capacity,
            self.block_size,
            self.heads,
            self.head_width,
        )
        gathered_keys = padded_keys.index_select(
            0,
            layout.source_block_indices.reshape(-1),
        ).reshape(source_shape)
        gathered_values = padded_values.index_select(
            0,
            layout.source_block_indices.reshape(-1),
        ).reshape(source_shape)

        block_masks = prepared.block_mask.reshape(
            batch * blocks,
            self.block_size,
        )
        padded_masks = torch.cat(
            (
                block_masks,
                torch.zeros_like(block_masks[:1]),
            )
        )
        gathered_masks = padded_masks.index_select(
            0,
            layout.source_block_indices.reshape(-1),
        ).reshape(
            batch,
            blocks,
            self.selected_routes,
            self.source_capacity,
            self.block_size,
        )
        gathered_masks = (
            gathered_masks
            & layout.source_block_valid.unsqueeze(-1)
        )

        source_tokens = self.source_capacity * self.block_size
        gathered_keys = gathered_keys.permute(
            0,
            1,
            2,
            5,
            3,
            4,
            6,
        ).reshape(
            batch,
            blocks,
            self.selected_routes,
            self.heads,
            source_tokens,
            self.head_width,
        )
        gathered_values = gathered_values.permute(
            0,
            1,
            2,
            5,
            3,
            4,
            6,
        ).reshape_as(gathered_keys)
        source_gates = layout.source_gates.unsqueeze(-1).expand(
            batch,
            blocks,
            self.selected_routes,
            self.source_capacity,
            self.block_size,
        ).reshape(
            batch,
            blocks,
            self.selected_routes,
            source_tokens,
        )
        gathered_values = gathered_values * source_gates.to(
            gathered_values.dtype
        ).unsqueeze(3).unsqueeze(-1)

        scores = torch.matmul(
            query.unsqueeze(2),
            gathered_keys.transpose(-1, -2),
        )
        scores = scores * (1.0 / math.sqrt(self.head_width))
        source_mask = gathered_masks.reshape(
            batch,
            blocks,
            self.selected_routes,
            source_tokens,
        ).unsqueeze(3).unsqueeze(3)
        query_mask = prepared.block_mask.unsqueeze(2).unsqueeze(2).unsqueeze(-1)
        score_mask = source_mask & query_mask
        masked_scores = scores.masked_fill(~score_mask, -torch.inf)
        has_source = score_mask.any(dim=-1, keepdim=True)
        safe_scores = torch.where(
            has_source,
            masked_scores,
            torch.zeros_like(masked_scores),
        )
        weights = torch.softmax(safe_scores.float(), dim=-1)
        weights = weights * score_mask.to(weights.dtype)
        slot_output = torch.matmul(
            weights.to(gathered_values.dtype),
            gathered_values,
        )
        attended = (
            slot_output
            * layout.query.selected_weights.to(slot_output.dtype)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .unsqueeze(-1)
        ).sum(dim=2)
        attended = attended.permute(0, 1, 3, 2, 4).reshape(
            batch,
            prepared.padded_sequence,
            self.inner,
        )
        attended = self.output(attended)
        attended = attended * prepared.token_mask.to(
            attended.dtype
        ).unsqueeze(-1)
        return attended[:, : prepared.sequence]

    @staticmethod
    def _masked_mean(
        values: torch.Tensor,
        mask: torch.Tensor,
        *,
        dimensions: tuple[int, ...],
    ) -> torch.Tensor:
        weights = mask.to(values.dtype)
        while weights.ndim < values.ndim:
            weights = weights.unsqueeze(-1)
        numerator = (values * weights).sum(dim=dimensions)
        denominator = weights.sum(dim=dimensions).clamp_min(1.0)
        return numerator / denominator

    def _auxiliary(
        self,
        prepared: _PreparedInput,
        layout: _RouteLayout,
    ) -> SparseAttentionAux:
        block_valid = prepared.block_mask.any(dim=-1)
        valid_weight = block_valid.to(layout.query.probabilities.dtype)
        valid_count = valid_weight.sum().clamp_min(1.0)
        query_importance = (
            layout.query.probabilities * valid_weight.unsqueeze(-1)
        ).sum(dim=(0, 1)) / valid_count
        query_assignments = torch.nn.functional.one_hot(
            layout.query.indices,
            num_classes=self.routes,
        ).to(query_importance.dtype)
        query_assignments = (
            query_assignments
            * layout.query.active_mask.to(query_importance.dtype).unsqueeze(-1)
            * valid_weight.unsqueeze(-1).unsqueeze(-1)
        )
        query_load = query_assignments.sum(dim=(0, 1, 2)) / (
            valid_count * self.selected_routes
        )

        source_importance = (
            layout.source.probabilities * valid_weight.unsqueeze(-1)
        ).sum(dim=(0, 1)) / valid_count
        source_assignments = torch.nn.functional.one_hot(
            layout.source.indices[..., 0],
            num_classes=self.routes,
        ).to(source_importance.dtype)
        source_load = (
            source_assignments * valid_weight.unsqueeze(-1)
        ).sum(dim=(0, 1)) / valid_count
        balance_loss = 0.5 * self.routes * (
            (query_importance * query_load.detach()).sum()
            + (source_importance * source_load.detach()).sum()
        )

        query_z = layout.query.logits.logsumexp(dim=-1).square()
        source_z = layout.source.logits.logsumexp(dim=-1).square()
        router_z_loss = (
            ((query_z + source_z) * valid_weight).sum()
            / (2.0 * valid_count)
        )
        support_probabilities = layout.query.support_probabilities
        support_entropy_per_block = -(
            support_probabilities
            * support_probabilities.clamp_min(self.eps).log()
        ).sum(dim=-1)
        support_entropy = (
            support_entropy_per_block * valid_weight
        ).sum() / valid_count
        support_histogram = (
            support_probabilities * valid_weight.unsqueeze(-1)
        ).sum(dim=(0, 1)) / valid_count
        mean_support = (
            layout.query.support_count.to(valid_weight.dtype) * valid_weight
        ).sum() / valid_count
        expected_support = (
            layout.query.expected_support * valid_weight
        ).sum() / valid_count
        active_slot_fraction = (
            layout.query.active_mask.to(valid_weight.dtype)
            * valid_weight.unsqueeze(-1)
        ).sum() / (valid_count * self.selected_routes)
        source_slot_fraction = (
            layout.source_block_valid.to(valid_weight.dtype)
            * valid_weight.unsqueeze(-1).unsqueeze(-1)
        ).sum() / (
            valid_count
            * self.selected_routes
            * self.source_capacity
        )
        return SparseAttentionAux(
            balance_loss=balance_loss,
            router_z_loss=router_z_loss,
            support_entropy=support_entropy,
            mean_support=mean_support,
            expected_support=expected_support,
            active_slot_fraction=active_slot_fraction,
            source_slot_fraction=source_slot_fraction,
            query_importance=query_importance,
            query_load=query_load,
            source_importance=source_importance,
            source_load=source_load,
            support_histogram=support_histogram,
        )

    def _forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
        *,
        with_aux: bool,
    ) -> tuple[torch.Tensor, SparseAttentionAux | None]:
        prepared = self._prepare(hidden, attention_mask)
        layout = self._route_layout(prepared)
        output = self._attend(prepared, layout).reshape(hidden.shape)
        if not with_aux:
            return output, None
        return output, self._auxiliary(prepared, layout)

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output, _ = self._forward(
            hidden,
            attention_mask,
            with_aux=False,
        )
        return output

    def forward_with_aux(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, SparseAttentionAux]:
        output, aux = self._forward(
            hidden,
            attention_mask,
            with_aux=True,
        )
        assert aux is not None
        return output, aux

    def cost_report(
        self,
        *,
        batch: int,
        sequence: int,
    ) -> dict[str, int | float]:
        """Report learned MACs and score/gather memory against dense attention."""
        if batch <= 0 or sequence <= 0:
            raise ValueError("attention cost batch and sequence must be positive")
        blocks = math.ceil(sequence / self.block_size)
        padded_sequence = blocks * self.block_size
        source_tokens = self.source_capacity * self.block_size
        sparse_scores = (
            batch
            * blocks
            * self.selected_routes
            * self.heads
            * self.block_size
            * source_tokens
        )
        dense_scores = batch * self.heads * sequence * sequence
        projection_macs = (
            batch
            * padded_sequence
            * 4
            * self.model
            * self.inner
        )
        router_macs = (
            batch
            * blocks
            * self.model
            * (2 * self.routes + self.selected_routes + 1)
        )
        sparse_attention_macs = (
            2 * sparse_scores * self.head_width
        )
        dense_attention_macs = (
            2 * dense_scores * self.head_width
        )
        gathered_kv_elements = (
            2
            * batch
            * blocks
            * self.selected_routes
            * self.source_capacity
            * self.block_size
            * self.heads
            * self.head_width
        )
        parameters = sum(parameter.numel() for parameter in self.parameters())
        dense_parameters = 4 * self.model * self.inner
        return {
            "batch": batch,
            "sequence": sequence,
            "padded_sequence": padded_sequence,
            "blocks": blocks,
            "block_size": self.block_size,
            "routes": self.routes,
            "selected_route_capacity": self.selected_routes,
            "source_block_capacity": self.source_capacity,
            "source_token_capacity_per_route": source_tokens,
            "parameters": parameters,
            "dense_attention_parameters": dense_parameters,
            "parameter_ratio": parameters / dense_parameters,
            "projection_macs": projection_macs,
            "router_macs": router_macs,
            "sparse_attention_macs": sparse_attention_macs,
            "dense_attention_macs": dense_attention_macs,
            "attention_mac_ratio": (
                sparse_attention_macs / dense_attention_macs
            ),
            "total_sparse_macs": (
                projection_macs + router_macs + sparse_attention_macs
            ),
            "total_dense_macs": (
                projection_macs + dense_attention_macs
            ),
            "sparse_score_elements": sparse_scores,
            "dense_score_elements": dense_scores,
            "score_memory_ratio": sparse_scores / dense_scores,
            "gathered_kv_elements": gathered_kv_elements,
            "timeline_index_elements": (
                batch * self.routes * (blocks + 1)
            ),
        }
