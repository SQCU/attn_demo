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
    allocate_quack_expert_workspace,
    make_ffn,
    prepare_sm120_grouped_training_state,
    refresh_sm120_scaled_fp8_training_weight_shadows,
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
from .configured_projection import ConfiguredProjection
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
        if config.ffn_training_precision not in (
            "bf16",
            "four_over_six_nvfp4",
        ):
            raise ValueError(
                "unsupported SIT FFN training precision "
                f"{config.ffn_training_precision!r}"
            )
        self.router_bias_update_rate = config.router_bias_update_rate

    def prepare_compiled_execution_(self) -> None:
        self.network.prepare_compiled_execution_()

    def update_sparse_router_bias_(self) -> None:
        self.network.update_expert_bias(self.router_bias_update_rate)

    def refresh_low_precision_training_state_(self) -> None:
        self.network.refresh_four_over_six_training_state_()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class _PackedCausalBlock(nn.Module):
    """One shared pre-normalized layer over a packed causal sequence."""

    def __init__(
        self,
        config: ContinuousSITTransformerConfig,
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

    def prepare_compiled_execution_(
        self,
        maximum_sequence_rows: int,
        *,
        human_sand_workspace: HumanSandExecutionWorkspace | None,
    ) -> None:
        self.qkv.preflight(
            maximum_sequence_rows,
            human_sand_workspace=human_sand_workspace,
        )
        self.attention_output.preflight(
            maximum_sequence_rows,
            human_sand_workspace=human_sand_workspace,
        )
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

    def prepare_compiled_execution_(
        self,
        *,
        maximum_routed_rows: int | None,
        maximum_sequence_rows: int | None,
        prepare_expert_providers: bool = True,
        human_sand_workspace: HumanSandExecutionWorkspace | None = None,
    ) -> "PackedCausalTransformer":
        if prepare_expert_providers:
            raise RuntimeError(
                "provider preparation is owned by the enclosing codec so its "
                "serialized workspace has one explicit lifetime"
            )
        grouped_experts = tuple(
            layer.mlp.network for layer in self.layers
        )
        if self.config.ffn_training_precision == "four_over_six_nvfp4":
            for grouped_expert in grouped_experts:
                grouped_expert.enable_four_over_six_native_training_(
                    maximum_routed_rows=maximum_routed_rows,
                    human_sand_workspace=human_sand_workspace,
                )
        prepare_sm120_grouped_training_state(grouped_experts)
        if maximum_sequence_rows is None:
            raise ValueError("low-precision projections require a row capacity")
        for layer in self.layers:
            layer.prepare_compiled_execution_(
                maximum_sequence_rows,
                human_sand_workspace=human_sand_workspace,
            )
        return self

    def refresh_low_precision_training_state_(self) -> None:
        refresh_sm120_scaled_fp8_training_weight_shadows(tuple(
            layer.mlp.network for layer in self.layers
        ))
        for layer in self.layers:
            layer.qkv.refresh_low_precision_training_state_()
            layer.attention_output.refresh_low_precision_training_state_()
            layer.mlp.refresh_low_precision_training_state_()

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


def prepare_shared_quack_training_workspace_(
    model: nn.Module,
    *,
    maximum_routed_rows: int,
    dynamic_scheduler: bool,
) -> object | None:
    """Give serial transformer layers one full-capacity QuACK scratch lane.

    Provider construction historically retained a maximum-sized activation and
    output slab in every transformer layer. Those slabs are scratch storage, not
    model state, and serial layers never need them concurrently. Bind providers
    one at a time, release each private preparation slab immediately, and then
    allocate the library's shared serialized-lane workspace once.
    """

    modules = tuple(
        module
        for module in model.modules()
        if (
            isinstance(module, GroupedGemmMoEFFN)
            and module.portable_expert_kernel == "sm120_quack_bf16"
            and module._four_over_six_training_program is None
        )
    )
    if not modules:
        return None
    for module in modules:
        module.prepare_sm120_quack_expert_provider_(
            dynamic_scheduler=dynamic_scheduler,
            maximum_routed_rows=maximum_routed_rows,
        )
        module._sm120_quack_expert_cu_seqlens = None
        module._sm120_quack_activation_workspace = None
        module._sm120_quack_output_workspace = None
    return allocate_quack_expert_workspace(
        model,
        portable_expert_kernel="sm120_quack_bf16",
        maximum_routed_rows=maximum_routed_rows,
    )


class PackedCausalExecutionLayout(NamedTuple):
    """Static packed attention geometry shared by all transformer layers."""

    block_mask: object


__all__ = [
    "PackedCausalExecutionLayout",
    "PackedCausalTransformer",
    "prepare_shared_quack_training_workspace_",
]
