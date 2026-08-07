"""Shared causal transformer used by the Spectral Image Tokenizer.

Coefficient statistics are handled at the embedding and unembedding boundary.
Every packed row then traverses the same normalization, attention projections,
and routed sparse-MoE FFN. The scale-major sequence is strictly causal, and
positions inside every scale are Morton ordered by the data module.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from de_fault_transformer.ffn import (
    GroupedGemmMoEFFN,
    make_ffn,
    prepare_sm120_grouped_training_state,
    prepare_sm120_quack_expert_providers_,
    refresh_sm120_scaled_fp8_training_weight_shadows,
)
from dc_attention import (
    DCAttentionConfig,
    DCAttentionLayer,
)

from .spectral_image_tokenizer_config import (
    ContinuousSITTransformerConfig,
)
from .sparse_packed_attention import (
    build_sparse_packed_local_causal_block_mask,
)


class _PackedSequenceMLP(nn.Module):
    """One shared FFN over every row in the packed causal sequence."""

    def __init__(
        self,
        config: ContinuousSITTransformerConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if config.ffn is None:
            raise ValueError("packed SIT transformer requires sparse MoE FFN")
        self.network = make_ffn(config.ffn).to(device=device, dtype=dtype)
        if not isinstance(self.network, GroupedGemmMoEFFN):
            raise TypeError(
                "packed SIT transformer admits grouped sparse MoE FFN only"
            )
        self.router_bias_update_rate = config.router_bias_update_rate

    def prepare_compiled_execution_(self) -> None:
        self.network.prepare_compiled_execution_()

    def update_sparse_router_bias_(self) -> None:
        self.network.update_expert_bias(self.router_bias_update_rate)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class _PackedCausalBlock(nn.Module):
    """One shared pre-normalized layer over a packed causal sequence."""

    def __init__(
        self,
        config: ContinuousSITTransformerConfig,
        *,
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
        self.qkv = nn.Linear(
            config.hidden_dim,
            3 * config.hidden_dim,
            bias=config.projection_bias,
            **factory,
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
                rope_kind=config.rope_kind,
                rope_theta=config.rope_theta,
                rotary_dims=config.rotary_dims,
            )
        ).to(device=device, dtype=dtype)
        self.attention_output = nn.Linear(
            config.hidden_dim,
            config.hidden_dim,
            bias=config.projection_bias,
            **factory,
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

    def prepare_compiled_execution_(self) -> None:
        self.attention.prepare_compiled_execution_()
        self.mlp.prepare_compiled_execution_()

    def update_sparse_router_bias_(self) -> None:
        self.mlp.update_sparse_router_bias_()

    def _attention_residual(
        self,
        states: torch.Tensor,
        block_mask: object,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv(self.attention_norm(states)).reshape(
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
        attended = (
            attended.squeeze(0)
            .permute(1, 0, 2)
            .reshape(states.shape[0], -1)
        )
        return states + self.attention_output(attended)

    def forward(
        self,
        states: torch.Tensor,
        block_mask: object,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        states = self._attention_residual(
            states,
            block_mask,
            positions,
        )
        return states + self.mlp(self.mlp_norm(states))


class PackedCausalTransformer(nn.Module):
    """Shared-parameter transformer over Morton-causal packed rows."""

    def __init__(
        self,
        config: ContinuousSITTransformerConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            tuple(
                _PackedCausalBlock(
                    config,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(config.num_layers)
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

    def prepare_compiled_execution_(
        self,
        *,
        maximum_routed_rows: int | None,
    ) -> "PackedCausalTransformer":
        prepare_sm120_quack_expert_providers_(
            self,
            dynamic_scheduler=self.config.quack_dynamic_scheduler,
            maximum_routed_rows=maximum_routed_rows,
        )
        prepare_sm120_grouped_training_state(self)
        for layer in self.layers:
            layer.prepare_compiled_execution_()
        return self

    def refresh_low_precision_training_state_(self) -> None:
        refresh_sm120_scaled_fp8_training_weight_shadows(self)

    def update_sparse_router_bias_(self) -> None:
        for layer in self.layers:
            layer.update_sparse_router_bias_()

    def enable_layer_recomputation_(self) -> None:
        """Retain one O(KH) input per layer, never wide intermediates."""

        self.recompute_layers = True

    def forward(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        execution_layout = self.prepare_execution_layout(
            document_offsets=document_offsets,
            positions=positions,
        )
        return self.forward_prepared(
            states,
            positions,
            execution_layout,
        )

    def prepare_execution_layout(
        self,
        *,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
    ) -> "PackedCausalExecutionLayout":
        """Prepare packed causal geometry outside repeated DNN execution."""

        document_ids = torch.repeat_interleave(
            torch.arange(
                document_offsets.shape[0] - 1,
                dtype=torch.int64,
                device=positions.device,
            ),
            document_offsets.diff().to(torch.int64),
            output_size=positions.shape[0],
        )
        block_mask = build_sparse_packed_local_causal_block_mask(
            document_offsets=document_offsets,
            document_ids=document_ids,
            positions=positions,
            local_window=self.config.context_length,
        )
        return PackedCausalExecutionLayout(
            block_mask=block_mask,
        )

    def forward_prepared(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        execution_layout: "PackedCausalExecutionLayout",
    ) -> torch.Tensor:
        """Run learned transformer layers against prepared causal geometry."""

        for layer in self.layers:
            operands = (
                states,
                execution_layout.block_mask,
                positions,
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
        return self.output_norm(states)


class PackedCausalExecutionLayout(NamedTuple):
    """Static packed attention geometry shared by all transformer layers."""

    block_mask: object


__all__ = [
    "PackedCausalExecutionLayout",
    "PackedCausalTransformer",
]
