"""Shared causal transformer used by the Spectral Image Tokenizer.

Coefficient statistics are handled at the embedding and unembedding boundary.
Every packed row then traverses the same normalization, attention projections,
and routed sparse-MoE FFN. The scale-major sequence is strictly causal, and
positions inside every scale are Morton ordered by the data module.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import checkpoint
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.ffn import make_ffn
from de_fault_transformer.human_sand_execution import (
    HumanSandExecutionWorkspace,
)
from de_fault_transformer.counted_terminal import (
    counted_add,
    counted_attention_merge,
    counted_layer_norm,
)
from dc_attention import (
    DCAttentionConfig,
    DCAttentionLayer,
)

from .spectral_image_tokenizer_config import (
    ContinuousSITTransformerConfig,
)


@dataclass(slots=True)
class PackedCausalTransformerWorkspace:
    """One caller-owned native MoE route carrier per transformer layer."""

    route_storages: tuple[object, ...]


class _PackedSequenceMLP(nn.Module):
    """One shared FFN over every row in the packed causal sequence."""

    def __init__(
        self,
        config: ContinuousSITTransformerConfig,
        *,
        human_sand_workspace: HumanSandExecutionWorkspace,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if config.ffn is None:
            raise ValueError("packed SIT transformer requires sparse MoE FFN")
        self.network = make_ffn(
            config.ffn,
            human_sand_workspace=human_sand_workspace,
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
        config: ContinuousSITTransformerConfig,
        *,
        layer_index: int,
        human_sand_workspace: HumanSandExecutionWorkspace,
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
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.attention = DCAttentionLayer(
            DCAttentionConfig(
                head_dim=config.hidden_dim // config.num_heads,
                num_heads=config.num_heads,
                rope_dims=list(config.rope_dims),
                mask_types=[],
                local_window=config.context_length,
                hidden_dim=None,
                output_projection=False,
                ctx_len=config.context_length,
                attention_backend=config.attention_backend,
                native_kernel_target=config.attention_native_kernel_target,
                rope_kind=config.rope_kind,
                rope_theta=config.rope_theta,
                rotary_dims=config.rotary_dims,
            )
        ).to(device=device, dtype=dtype)
        self.attention_output = ConfiguredProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.projection,
            seed_offset=layer_index * 2 + 1,
            human_sand_workspace=human_sand_workspace,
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
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_dim // config.num_heads

    def _attention_residual(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        block_mask: BlockMask,
        terminal: torch.Tensor,
        route_storage: object,
    ) -> torch.Tensor:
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
        )
        attended = counted_attention_merge(attended, terminal)
        projected = self.attention_output.forward_with_terminal_offset(
            attended,
            terminal,
        )
        return counted_add(states, projected, terminal)

    def forward(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        block_mask: BlockMask,
        terminal: torch.Tensor,
        route_storage: object,
    ) -> torch.Tensor:
        states = self._attention_residual(
            states,
            positions,
            block_mask,
            terminal,
            route_storage,
        )
        normalized = counted_layer_norm(
            states,
            self.mlp_norm.weight,
            self.mlp_norm.bias,
            self.mlp_norm.eps,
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
        config: ContinuousSITTransformerConfig,
        *,
        human_sand_workspace: HumanSandExecutionWorkspace,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            tuple(
                _PackedCausalBlock(
                    config,
                    layer_index=layer_index,
                    human_sand_workspace=human_sand_workspace,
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

        return PackedCausalTransformerWorkspace(
            route_storages=tuple(
                layer.mlp.network.allocate_counted_route_storage(
                    row_capacity,
                    device,
                )
                for layer in self.layers
            )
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

        if len(workspace.route_storages) != len(self.layers):
            raise ValueError("transformer workspace has the wrong layer count")
        for layer, route_storage in zip(
            self.layers,
            workspace.route_storages,
            strict=True,
        ):
            operands = (
                states,
                positions,
                block_mask,
                terminal,
                route_storage,
            )
            states = (
                checkpoint(
                    layer,
                    *operands,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                if self.recompute_layers and torch.is_grad_enabled()
                else layer(*operands)
            )
        return counted_layer_norm(
            states,
            self.output_norm.weight,
            self.output_norm.bias,
            self.output_norm.eps,
            terminal,
        )


__all__ = [
    "PackedCausalTransformer",
    "PackedCausalTransformerWorkspace",
]
