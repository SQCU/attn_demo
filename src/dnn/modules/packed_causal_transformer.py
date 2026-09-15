"""Packed causal transformer used by the literal task-basis tokenizer.

Every packed H-rank row traverses the same normalization, attention
projections, and routed sparse-MoE FFN.  Source-selected operations fix the
literal row order before this module runs; the transformer never infers a
basis, channel count, orientation, refinement stage, or modality.
"""

from collections.abc import Iterator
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

from src.data.header import CausalSchedule, PackedLiteralPrefixLayout

from .capacity_execution import padded_row_capacity
from .projected_attention_config import configured_projected_attention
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
    states: torch.Tensor
    logical_positions: torch.Tensor
    document_ids: torch.Tensor
    terminal: torch.Tensor


class PackedCausalSpan(NamedTuple):
    """One prepared schedule slice aligned to the fixed carrier."""

    input_physical_positions: torch.Tensor
    output_physical_positions: torch.Tensor
    document_ids: torch.Tensor
    input_logical_positions: torch.Tensor
    output_input_positions: torch.Tensor
    document_count: int
    request_start: int
    request_stop: int


def packed_causal_document_span(layout: PackedLiteralPrefixLayout) -> PackedCausalSpan:
    """Present the complete ragged pack once, retaining independent causal domains."""

    return PackedCausalSpan(
        torch.arange(layout.document_ids.shape[0], device=layout.document_ids.device),
        layout.continuous_positions,
        layout.document_ids,
        layout.local_ordinals,
        layout.continuous_positions,
        layout.document_offsets.shape[0] - 1,
        0,
        layout.continuous_positions.shape[0],
    )


def packed_causal_spans(
    schedule: CausalSchedule,
) -> Iterator[PackedCausalSpan]:
    """Yield the already-compiled CSR slices without rebuilding reachability."""

    layout = schedule.layout
    document_count = layout.document_offsets.shape[0] - 1
    for (
        request_start,
        request_stop,
        input_start,
        input_stop,
        output_start,
        output_stop,
    ) in schedule.span_bounds:
        input_ordinals = torch.arange(input_stop - input_start, device=layout.document_ids.device)
        input_offsets = schedule.input_offsets[request_start:request_stop + 1] - input_start
        input_owners = torch.searchsorted(input_offsets[1:], input_ordinals, right=True)
        input_positions = (
            schedule.input_starts[request_start:request_stop].index_select(0, input_owners)
            + input_ordinals - input_offsets.index_select(0, input_owners)
        )
        output_ordinals = torch.arange(output_stop - output_start, device=layout.document_ids.device)
        output_offsets = schedule.output_offsets[request_start:request_stop + 1] - output_start
        output_owners = torch.searchsorted(output_offsets[1:], output_ordinals, right=True)
        output_positions = (
            schedule.output_starts[request_start:request_stop].index_select(0, output_owners)
            + output_ordinals - output_offsets.index_select(0, output_owners)
        )
        yield PackedCausalSpan(
            input_positions,
            output_positions,
            layout.document_ids.index_select(0, input_positions),
            layout.logical_positions.index_select(0, input_positions),
            torch.searchsorted(input_positions, output_positions),
            document_count,
            request_start,
            request_stop,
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
        self.attention = configured_projected_attention(
            config.attention,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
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
        self.num_heads = config.attention.num_heads
        self.head_dim = config.hidden_dim // config.attention.num_heads

    def _attention_residual(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        position_basis: tuple[torch.Tensor, torch.Tensor] | None,
        block_mask: BlockMask,
        terminal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = counted_layer_norm(
            states,
            self.attention_norm.weight,
            self.attention_norm.bias,
            self.attention_norm.eps,
            terminal,
        )
        # Continuations already expose their block-rounded live extent (at
        # most one attention block of padding), not the workspace capacity.
        # Use the configured matrix kernel; the attention mask removes pad
        # queries/keys and the residual epilogue removes pad output gradients.
        qkv = self.qkv(normalized)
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
        projected = self.attention_output(attended[0])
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
        self.register_buffer("attention_window", torch.tensor(
            config.attention.context_length, dtype=torch.int64, device=device,
        ), persistent=False)
        self.recompute_layers = False

    def enable_layer_recomputation_(self) -> None:
        """Retain one O(KH) input per layer, never wide intermediates."""

        self.recompute_layers = True

    def allocate_execution_workspace(
        self,
        *,
        row_capacity: int,
        device: torch.device | str,
        expert_load_counts: tuple[torch.Tensor, ...],
    ) -> PackedCausalTransformerWorkspace:
        """Allocate the complete stable native FFN carrier outside forward."""

        padded_capacity = padded_row_capacity(row_capacity)
        carrier = self.output_norm.weight
        return PackedCausalTransformerWorkspace(
            route_storages=tuple(
                layer.mlp.network.allocate_counted_route_storage(
                    padded_capacity,
                    device,
                )
                for layer in self.layers
            ),
            expert_load_counts=expert_load_counts,
            row_capacity=row_capacity,
            states=carrier.new_empty((padded_capacity, self.config.hidden_dim)),
            logical_positions=torch.empty(
                padded_capacity,
                dtype=torch.int64,
                device=device,
            ),
            document_ids=torch.empty(
                padded_capacity,
                dtype=torch.int64,
                device=device,
            ),
            terminal=torch.empty((), dtype=torch.int32, device=device),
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
        *,
        record_router_loads: bool,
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
            match self.training and record_router_loads:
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
    span: PackedCausalSpan,
    workspace: PackedCausalTransformerWorkspace,
    *,
    record_router_loads: bool,
) -> torch.Tensor:
    """Recompute one exact suffix from bounded raw inputs.

    ``raw_states`` is aligned with ``span.input_physical_positions``.  The span
    must have been constructed with this backbone's layer count and local
    window.  Document-local logical positions are passed unchanged to attention;
    no hidden state, KV state, or span-local position reset crosses calls.
    """

    row_count = raw_states.shape[0]
    match row_count <= workspace.row_capacity:
        case True:
            pass
        case False:
            raise ValueError(
                "prepared causal span exceeds the configured row capacity: "
                f"rows={row_count}, capacity={workspace.row_capacity}"
            )
    carrier_capacity = padded_row_capacity(row_count)
    # Encoder and decoder each run once before their joint backward. Their
    # independent owned carriers therefore remain live through backward and
    # can be reused by the next microbatch without allocating duplicate routes.
    carrier_positions = workspace.logical_positions[:carrier_capacity]
    carrier_documents = workspace.document_ids[:carrier_capacity]
    workspace.states.detach_()
    workspace.states[row_count:carrier_capacity].zero_()
    workspace.states[:row_count].copy_(raw_states)
    carrier_states = workspace.states[:carrier_capacity]
    torch.arange(carrier_capacity, out=carrier_positions)
    workspace.logical_positions[:row_count].copy_(
        span.input_logical_positions
    )
    carrier_documents.fill_(span.document_count)
    workspace.document_ids[:row_count].copy_(span.document_ids)
    workspace.terminal.fill_(row_count)
    block_mask = build_capacity_padded_local_causal_block_mask(
        document_count=span.document_count + 1,
        document_ids=carrier_documents,
        positions=carrier_positions,
        local_window=backbone.config.attention.context_length,
        window_operand=backbone.attention_window,
        row_terminal=workspace.terminal,
    )
    states = backbone(
        carrier_states,
        carrier_positions,
        block_mask,
        workspace.terminal,
        workspace,
        record_router_loads=record_router_loads,
    )
    return states.index_select(0, span.output_input_positions)


__all__ = [
    "accumulate_packed_causal_transformer_expert_load_counts_",
    "PackedCausalSpan",
    "PackedCausalTransformer",
    "PackedCausalTransformerWorkspace",
    "continue_packed_causal_transformer",
    "packed_causal_spans",
    "reset_packed_causal_transformer_expert_load_counts_",
    "install_packed_causal_transformer_optimizer_loads_",
]
