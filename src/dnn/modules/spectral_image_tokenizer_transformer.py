"""Shared causal transformer used by the Spectral Image Tokenizer.

Coefficient statistics are handled at the embedding and unembedding boundary.
Every packed row then traverses the same normalization, attention projections,
and routed sparse-MoE FFN. The scale-major sequence is strictly causal, and
positions inside every scale are Morton ordered by the data module.
"""

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import checkpoint
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.ffn import (
    GroupedGemmMoEFFN,
    make_ffn,
)
from de_fault_transformer.human_sand_execution import (
    HumanSandExecutionWorkspace,
)
from dc_attention import (
    DCAttentionConfig,
    DCAttentionLayer,
)

from .spectral_image_tokenizer_config import (
    ContinuousSITTransformerConfig,
)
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
        ).to(device=device, dtype=dtype)
        if not isinstance(self.network, GroupedGemmMoEFFN):
            raise TypeError(
                "packed SIT transformer admits grouped sparse MoE FFN only"
            )
        if config.ffn.training_precision not in (
            "bf16",
            "four_over_six_nvfp4",
        ):
            raise ValueError(
                "unsupported SIT FFN training precision "
                f"{config.ffn.training_precision!r}"
            )
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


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
    ) -> torch.Tensor:
        qkv = self.qkv(self.attention_norm(states)).reshape(
            states.shape[0],
            3,
            self.num_heads,
            self.head_dim,
        )
        query, key, value = tuple(
            component.permute(1, 0, 2).unsqueeze(0).contiguous()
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
        positions: torch.Tensor,
        block_mask: BlockMask,
    ) -> torch.Tensor:
        states = self._attention_residual(
            states,
            positions,
            block_mask,
        )
        return states + self.mlp(self.mlp_norm(states))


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

    def forward(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        block_mask: BlockMask,
    ) -> torch.Tensor:
        for layer in self.layers:
            operands = (
                states,
                positions,
                block_mask,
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


__all__ = [
    "PackedCausalTransformer",
]
