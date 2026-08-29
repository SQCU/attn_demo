"""Packed causal transformer used by the literal task-basis tokenizer.

Every packed H-rank row traverses the same normalization, attention
projections, and routed sparse-MoE FFN.  Source-selected operations fix the
literal row order before this module runs; the transformer never infers a
basis, channel count, orientation, refinement stage, or modality.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.activation_recomputation import transformer_block
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.ffn import make_ffn
from de_fault_transformer.counted_terminal import (
    counted_add,
    counted_add_layer_norm,
    counted_layer_norm,
)
from dc_attention import ProjectedAttention

from src.data.task_basis_document_execution import (
    present_local_causal_reachability,
)

from .capacity_execution import (
    capacity_padded_span_operands,
    padded_row_capacity,
)
from .sparse_packed_attention import (
    build_capacity_padded_local_causal_block_mask,
)
from .task_basis_tokenizer_config import TaskBasisTransformerConfig


class PackedCausalTransformerWorkspace(NamedTuple):
    """Caller-owned MoE route and exact load carriers for every layer.

    ``row_capacity`` is the declared physical capacity these carriers were
    allocated for; every span executes inside a carrier of exactly this
    (block-rounded) size, so kernel shapes are fixed per configuration.
    """

    route_storages: tuple[object, ...]
    expert_load_counts: tuple[torch.Tensor, ...]
    row_capacity: int


class PackedCausalRecomputeSpan(NamedTuple):
    """Exact packed raw-input carrier with literal document ownership."""

    input_physical_positions: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    input_logical_positions: torch.Tensor
    owned_physical_positions: torch.Tensor


def packed_causal_recompute_span(
    available_document_ids: torch.Tensor,
    available_document_offsets: torch.Tensor,
    available_logical_positions: torch.Tensor,
    owned_physical_positions: torch.Tensor,
    *,
    layer_count: int,
    local_window: int,
) -> PackedCausalRecomputeSpan:
    """Select exact same-document raw rows for packed owned outputs."""

    input_physical_positions = present_local_causal_reachability(
        available_document_ids,
        available_document_offsets,
        available_logical_positions,
        owned_physical_positions,
        layer_count=layer_count,
        local_window=local_window,
    )
    input_document_ids = available_document_ids.index_select(
        0,
        input_physical_positions,
    )
    document_counts = torch.bincount(
        input_document_ids,
        minlength=available_document_offsets.shape[0] - 1,
    )
    input_document_offsets = torch.cat(
        (document_counts.new_zeros(1), document_counts.cumsum(0))
    )
    owned_input_physical_positions = torch.searchsorted(
        input_physical_positions,
        owned_physical_positions,
    )
    return PackedCausalRecomputeSpan(
        input_physical_positions=input_physical_positions,
        document_ids=input_document_ids,
        document_offsets=input_document_offsets,
        input_logical_positions=available_logical_positions.index_select(
            0,
            input_physical_positions,
        ),
        owned_physical_positions=owned_input_physical_positions,
    )


class _PackedSequenceMLP(nn.Module):
    """One shared FFN over every row in the packed causal sequence."""

    def __init__(
        self,
        config: TaskBasisTransformerConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if config.ffn is None:
            raise ValueError("packed SIT transformer requires sparse MoE FFN")
        self.network = make_ffn(
            config.ffn,
            native_kernel_target=config.ffn_native_kernel_target,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        values: torch.Tensor,
        terminal: torch.Tensor,
        route_storage: object,
    ) -> torch.Tensor:
        return self.network.forward_with_terminal_offset(
            values,
            terminal,
            route_storage=route_storage,
        )


class _PackedCausalBlock(nn.Module):
    """One shared pre-normalized layer over a packed causal sequence."""

    def __init__(
        self,
        config: TaskBasisTransformerConfig,
        *,
        layer_index: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.attention_norm = nn.LayerNorm(
            config.hidden_dim,
            eps=config.normalization_eps,
            **factory,
        )
        self.qkv = ConfiguredProjection(
            config.hidden_dim,
            3 * config.hidden_dim,
            config.projection,
            seed_offset=layer_index * 2,
            device=device,
            dtype=dtype,
        )
        self.attention = ProjectedAttention(
            head_dim=config.hidden_dim // config.num_heads,
            num_heads=config.num_heads,
            rope_dims=config.rope_dims,
            context_length=config.context_length,
            attention_backend=config.attention_backend,
            native_kernel_target=config.attention_native_kernel_target,
            rope_native_kernel_target=config.rope_native_kernel_target,
            rope_kind=config.rope_kind,
            rope_theta=config.rope_theta,
            rotary_dims=config.rotary_dims,
        ).to(device=device, dtype=dtype)
        self.attention_output = ConfiguredProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.projection,
            seed_offset=layer_index * 2 + 1,
            device=device,
            dtype=dtype,
        )
        self.mlp_norm = nn.LayerNorm(
            config.hidden_dim,
            eps=config.normalization_eps,
            **factory,
        )
        self.mlp = _PackedSequenceMLP(
            config,
            device=device,
            dtype=dtype,
        )
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_dim // config.num_heads

    def _attention_residual(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        position_basis: tuple[torch.Tensor, torch.Tensor] | None,
        block_mask: BlockMask,
        terminal: torch.Tensor,
        route_storage: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = counted_layer_norm(
            states,
            self.attention_norm.weight,
            self.attention_norm.bias,
            self.attention_norm.eps,
            terminal,
        )
        qkv = self.qkv.forward_with_terminal_offset(
            normalized,
            terminal,
        )
        if positions.ndim == 2:
            batch, tokens = positions.shape
            qkv = qkv.view(
                batch,
                tokens,
                3,
                self.num_heads,
                self.head_dim,
            )
            query, key, value = tuple(
                component.permute(0, 2, 1, 3)
                for component in qkv.unbind(2)
            )
        else:
            qkv = qkv.view(
                states.shape[0],
                3,
                self.num_heads,
                self.head_dim,
            )
            query, key, value = tuple(
                component.permute(1, 0, 2).unsqueeze(0)
                for component in qkv.unbind(1)
            )
        attended = self.attention(
            q=query,
            k=key,
            v=value,
            block_mask=block_mask,
            positions=[positions],
            position_basis=position_basis,
            preprojected_output_layout="token_major",
        )
        projected = self.attention_output.forward_with_terminal_offset(
            attended[0],
            terminal,
        )
        return counted_add_layer_norm(
            states,
            projected,
            self.mlp_norm.weight,
            self.mlp_norm.bias,
            self.mlp_norm.eps,
            terminal,
        )

    def forward(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        position_basis: tuple[torch.Tensor, torch.Tensor] | None,
        block_mask: BlockMask,
        terminal: torch.Tensor,
        route_storage: object,
    ) -> torch.Tensor:
        states, normalized = self._attention_residual(
            states,
            positions,
            position_basis,
            block_mask,
            terminal,
            route_storage,
        )
        return counted_add(
            states,
            self.mlp(normalized, terminal, route_storage),
            terminal,
        )


class PackedCausalTransformer(nn.Module):
    """Shared-parameter transformer over Morton-causal packed rows."""

    def __init__(
        self,
        config: TaskBasisTransformerConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            tuple(
                _PackedCausalBlock(
                    config,
                    layer_index=layer_index,
                    device=device,
                    dtype=dtype,
                )
                for layer_index in range(config.num_layers)
            )
        )
        self.output_norm = nn.LayerNorm(
            config.hidden_dim,
            eps=config.normalization_eps,
            device=device,
            dtype=dtype,
        )
        self.config = config
        self.recompute_layers = False

    def enable_layer_recomputation_(self) -> None:
        """Retain one O(KH) input per layer, never wide intermediates."""

        self.recompute_layers = True

    def allocate_execution_workspace(
        self,
        *,
        row_capacity: int,
        device: torch.device | str,
    ) -> PackedCausalTransformerWorkspace:
        """Allocate the complete stable native FFN carrier outside forward."""

        padded_capacity = padded_row_capacity(row_capacity)
        return PackedCausalTransformerWorkspace(
            route_storages=tuple(
                layer.mlp.network.allocate_counted_route_storage(
                    padded_capacity,
                    device,
                )
                for layer in self.layers
            ),
            expert_load_counts=self.allocate_expert_load_counts(
                device=device,
            ),
            row_capacity=row_capacity,
        )

    def allocate_expert_load_counts(
        self,
        *,
        device: torch.device | str,
    ) -> tuple[torch.Tensor, ...]:
        """Allocate exact per-layer counts for one optimizer-update owner."""

        return tuple(
            torch.zeros(
                (int(layer.mlp.network.num_experts),),
                dtype=torch.int64,
                device=device,
            )
            for layer in self.layers
        )

    def forward(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        block_mask: BlockMask,
        terminal: torch.Tensor,
        workspace: PackedCausalTransformerWorkspace,
    ) -> torch.Tensor:
        """Run one fixed-capacity carrier under its device row terminal."""

        match (
            len(workspace.route_storages) == len(self.layers),
            len(workspace.expert_load_counts) == len(self.layers),
        ):
            case (True, True):
                pass
            case malformed:
                raise ValueError(
                    "transformer workspace has the wrong route/load layer "
                    f"counts: {malformed!r}"
                )
        position_basis = self.layers[0].attention.build_position_basis(
            [positions]
        )
        for layer, route_storage, expert_load_count in zip(
            self.layers,
            workspace.route_storages,
            workspace.expert_load_counts,
            strict=True,
        ):
            states = transformer_block(
                layer,
                states,
                positions,
                position_basis,
                block_mask,
                terminal,
                route_storage,
                recompute=self.recompute_layers,
                preserve_rng_state=False,
            )
            # This fold is outside the checkpointed block operation: backward
            # recomputation may overwrite the module's scratch receipt but
            # cannot count the same physical forward a second time.
            match self.training:
                case True:
                    expert_load_count.add_(
                        layer.mlp.network._last_loads.detach().to(
                            dtype=torch.int64
                        )
                    )
                case False:
                    pass
        return counted_layer_norm(
            states,
            self.output_norm.weight,
            self.output_norm.bias,
            self.output_norm.eps,
            terminal,
        )


def reset_packed_causal_transformer_expert_load_counts_(
    workspace: PackedCausalTransformerWorkspace,
) -> None:
    """Start one document with empty per-continuation load counts."""

    for expert_load_count in workspace.expert_load_counts:
        expert_load_count.zero_()


def accumulate_packed_causal_transformer_expert_load_counts_(
    optimizer_expert_load_counts: tuple[torch.Tensor, ...],
    workspace: PackedCausalTransformerWorkspace,
) -> None:
    """Add one document stream into its optimizer-update load population."""

    match len(optimizer_expert_load_counts) == len(
        workspace.expert_load_counts
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "optimizer and execution expert-load layer counts differ"
            )
    for optimizer_count, document_count in zip(
        optimizer_expert_load_counts,
        workspace.expert_load_counts,
        strict=True,
    ):
        optimizer_count.add_(document_count)


def install_packed_causal_transformer_optimizer_loads_(
    backbone: PackedCausalTransformer,
    optimizer_expert_load_counts: tuple[torch.Tensor, ...],
) -> None:
    """Install complete load counts for the optimizer-owned router epilogue."""

    match len(optimizer_expert_load_counts) == len(backbone.layers):
        case True:
            pass
        case False:
            raise ValueError(
                "optimizer expert-load counts have the wrong layer count"
            )
    for layer, expert_load_count in zip(
        backbone.layers,
        optimizer_expert_load_counts,
        strict=True,
    ):
        network = layer.mlp.network
        network._last_loads.copy_(
            expert_load_count.to(dtype=network._last_loads.dtype)
        )


def continue_packed_causal_transformer(
    backbone: PackedCausalTransformer,
    raw_states: torch.Tensor,
    span: PackedCausalRecomputeSpan,
    workspace: PackedCausalTransformerWorkspace,
) -> torch.Tensor:
    """Recompute one exact suffix from bounded raw inputs.

    ``raw_states`` is aligned with ``span.input_physical_positions``.  The span
    must have been constructed with this backbone's layer count and local
    window.  Document-local logical positions are passed unchanged to attention;
    no hidden state, KV state, or span-local position reset crosses calls.
    """

    match span:
        case PackedCausalRecomputeSpan(
            input_physical_positions=_,
            document_ids=document_ids,
            document_offsets=document_offsets,
            input_logical_positions=input_logical_positions,
            owned_physical_positions=owned_physical_positions,
        ):
            operands = capacity_padded_span_operands(
                raw_states,
                document_ids,
                input_logical_positions,
                document_offsets.shape[0] - 1,
                physical_row_capacity=workspace.row_capacity,
            )
            block_mask = build_capacity_padded_local_causal_block_mask(
                document_offsets=operands.document_offsets,
                document_ids=operands.document_ids,
                positions=operands.logical_positions,
                local_window=backbone.config.context_length,
                row_terminal=operands.terminal,
            )
            states = backbone(
                operands.states,
                operands.logical_positions,
                block_mask,
                operands.terminal,
                workspace,
            )
            return states.index_select(0, owned_physical_positions)


def recompute_packed_causal_transformer_without_load_receipt(
    backbone: PackedCausalTransformer,
    raw_states: torch.Tensor,
    span: PackedCausalRecomputeSpan,
    workspace: PackedCausalTransformerWorkspace,
) -> torch.Tensor:
    """Replay one bounded dependency cone without a second router receipt."""

    retained_loads = tuple(
        counts.clone() for counts in workspace.expert_load_counts
    )
    states = continue_packed_causal_transformer(
        backbone,
        raw_states,
        span,
        workspace,
    )
    for counts, retained in zip(
        workspace.expert_load_counts,
        retained_loads,
        strict=True,
    ):
        counts.copy_(retained)
    return states


__all__ = [
    "accumulate_packed_causal_transformer_expert_load_counts_",
    "PackedCausalRecomputeSpan",
    "PackedCausalTransformer",
    "PackedCausalTransformerWorkspace",
    "continue_packed_causal_transformer",
    "packed_causal_recompute_span",
    "recompute_packed_causal_transformer_without_load_receipt",
    "reset_packed_causal_transformer_expert_load_counts_",
    "install_packed_causal_transformer_optimizer_loads_",
]
