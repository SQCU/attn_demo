"""Approximation/details transformer used by the Spectral Image Tokenizer.

The paper assigns independent Q/K/V/output projections, layer norms, and MLPs
to approximation and detail coefficients while retaining one interacting
sequence. The only project-specific change is the attention relation: the
scale-major sequence is strictly causal, and positions inside every scale are
Morton ordered by the data module.
"""

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as functional
from torch.utils.checkpoint import checkpoint
from de_fault_transformer.ffn import (
    GroupedGemmMoEFFN,
    ResidualDenseGELUMoEFFN,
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


class _RecomputeDenseGELUMLP(torch.autograd.Function):
    """Exact dense MLP whose saved activation width is H rather than 8H."""

    chunk_rows = 8192

    @staticmethod
    def forward(ctx, values, up_weight, up_bias, down_weight, down_bias):
        ctx.chunk_rows = _RecomputeDenseGELUMLP.chunk_rows
        ctx.has_up_bias = up_bias is not None
        ctx.has_down_bias = down_bias is not None
        ctx.save_for_backward(
            values,
            up_weight,
            down_weight,
            *((up_bias,) if up_bias is not None else ()),
        )
        if values.shape[0] == 0:
            return values.new_empty((0, down_weight.shape[0]))
        return torch.cat(
            tuple(
                functional.linear(
                    functional.gelu(
                        functional.linear(
                            values[start : start + ctx.chunk_rows],
                            up_weight,
                            up_bias,
                        )
                    ),
                    down_weight,
                    down_bias,
                )
                for start in range(0, values.shape[0], ctx.chunk_rows)
            ),
            dim=0,
        )

    @staticmethod
    def backward(ctx, output_gradient):
        values, up_weight, down_weight, *saved_bias = ctx.saved_tensors
        up_bias = saved_bias[0] if ctx.has_up_bias else None
        values_gradient = torch.empty_like(values)
        up_weight_gradient = torch.zeros_like(
            up_weight,
            dtype=torch.float32,
        )
        down_weight_gradient = torch.zeros_like(
            down_weight,
            dtype=torch.float32,
        )
        up_bias_gradient = (
            torch.zeros_like(up_bias, dtype=torch.float32)
            if ctx.has_up_bias
            else None
        )
        down_bias_gradient = (
            torch.zeros(
                down_weight.shape[0],
                dtype=torch.float32,
                device=down_weight.device,
            )
            if ctx.has_down_bias
            else None
        )
        for start in range(0, values.shape[0], ctx.chunk_rows):
            stop = min(start + ctx.chunk_rows, values.shape[0])
            chunk = values[start:stop]
            chunk_output_gradient = output_gradient[start:stop]
            hidden = functional.linear(chunk, up_weight, up_bias)
            activated = functional.gelu(hidden)
            activated_gradient = chunk_output_gradient.matmul(down_weight)
            hidden_gradient = torch.ops.aten.gelu_backward(
                activated_gradient,
                hidden,
                approximate="none",
            )
            values_gradient[start:stop] = hidden_gradient.matmul(up_weight)
            up_weight_gradient.add_(
                hidden_gradient.transpose(0, 1).matmul(chunk).float()
            )
            down_weight_gradient.add_(
                chunk_output_gradient.transpose(0, 1)
                .matmul(activated)
                .float()
            )
            if up_bias_gradient is not None:
                up_bias_gradient.add_(hidden_gradient.sum(dim=0).float())
            if down_bias_gradient is not None:
                down_bias_gradient.add_(
                    chunk_output_gradient.sum(dim=0).float()
                )
        return (
            values_gradient,
            up_weight_gradient.to(up_weight.dtype),
            (
                None
                if up_bias_gradient is None
                else up_bias_gradient.to(up_weight.dtype)
            ),
            down_weight_gradient.to(down_weight.dtype),
            (
                None
                if down_bias_gradient is None
                else down_bias_gradient.to(down_weight.dtype)
            ),
        )


class _DenseGELUMLP(nn.Sequential):
    """Checkpoint-compatible dense MLP with unchanged state-dict names."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        up = self[0]
        down = self[2]
        return _RecomputeDenseGELUMLP.apply(
            values,
            up.weight,
            up.bias,
            down.weight,
            down.bias,
        )


class _CoefficientTypeLinear(nn.Module):
    """Two independent linear maps over one packed sequence."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        bias: bool,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.approximation = nn.Linear(
            input_dim,
            output_dim,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.details = nn.Linear(
            input_dim,
            output_dim,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        approximation_values: torch.Tensor,
        detail_values: torch.Tensor,
        coefficient_indices: torch.Tensor,
        row_count: int,
    ) -> torch.Tensor:
        projected = torch.cat(
            (
                self.approximation(approximation_values),
                self.details(detail_values),
            )
        )
        output = projected.new_empty(
            row_count,
            self.approximation.out_features,
        )
        return output.index_copy(
            0,
            coefficient_indices,
            projected,
        )


class _SharedAttentionOutput(nn.Linear):
    """Historical shared output projection with the typed-call interface."""

    def forward(
        self,
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> torch.Tensor:
        return super().forward(values)


class _ClonedCoefficientTypeLinear(_CoefficientTypeLinear):
    """Independent typed parameters with the shared function at step zero."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        bias: bool,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        nn.Module.__init__(self)
        self.approximation = nn.Linear(
            input_dim,
            output_dim,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.details = deepcopy(self.approximation)


class _CoefficientTypeLayerNorm(nn.Module):
    """Independent approximation/detail layer normalization."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        eps: float,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.approximation = nn.LayerNorm(
            hidden_dim,
            eps=eps,
            device=device,
            dtype=dtype,
        )
        self.details = nn.LayerNorm(
            hidden_dim,
            eps=eps,
            device=device,
            dtype=dtype,
        )

    def forward_branches(
        self,
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return typed rows directly; the next typed operator consumes them."""

        return (
            self.approximation(values.index_select(0, approximation_indices)),
            self.details(values.index_select(0, detail_indices)),
        )

    def forward(
        self,
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> torch.Tensor:
        approximation, details = self.forward_branches(
            values,
            approximation_indices,
            detail_indices,
        )
        indices = torch.cat((approximation_indices, detail_indices))
        return torch.empty_like(values).index_copy(
            0,
            indices,
            torch.cat((approximation, details)),
        )


class _CoefficientTypeMLP(nn.Module):
    """Independent two-layer GELU MLPs for approximation and details."""

    def __init__(
        self,
        config: ContinuousSITTransformerConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}

        def make_mlp(intermediate_dim: int) -> nn.Sequential:
            return _DenseGELUMLP(
                nn.Linear(
                    config.hidden_dim,
                    intermediate_dim,
                    bias=config.projection_bias,
                    **factory,
                ),
                nn.GELU(),
                nn.Linear(
                    intermediate_dim,
                    config.hidden_dim,
                    bias=config.projection_bias,
                    **factory,
                ),
            )

        if config.approximation_ffn is None:
            self.approximation = make_mlp(
                config.approximation_intermediate_dim
            )
        else:
            self.approximation = make_ffn(config.approximation_ffn).to(
                device=device,
                dtype=dtype,
            )
        if config.detail_ffn is None:
            self.details = make_mlp(config.detail_intermediate_dim)
        else:
            self.details = make_ffn(config.detail_ffn).to(
                device=device,
                dtype=dtype,
            )
        self.router_bias_update_rate = config.router_bias_update_rate

    def prepare_compiled_execution_(self) -> None:
        for branch in (self.approximation, self.details):
            if isinstance(
                branch,
                (GroupedGemmMoEFFN, ResidualDenseGELUMoEFFN),
            ):
                branch.prepare_compiled_execution_()

    def update_sparse_router_bias_(self) -> None:
        for branch in (self.approximation, self.details):
            if isinstance(
                branch,
                (GroupedGemmMoEFFN, ResidualDenseGELUMoEFFN),
            ):
                branch.update_expert_bias(self.router_bias_update_rate)

    def forward(
        self,
        approximation_values: torch.Tensor,
        detail_values: torch.Tensor,
        coefficient_indices: torch.Tensor,
        row_count: int,
    ) -> torch.Tensor:
        transformed = torch.cat(
            (
                self.approximation(approximation_values),
                self.details(detail_values),
            )
        )
        output = transformed.new_empty(row_count, transformed.shape[-1])
        return output.index_copy(
            0,
            coefficient_indices,
            transformed,
        )


class _ApproximationDetailsBlock(nn.Module):
    """One pre-normalized ADTransformer layer with causal self-attention."""

    def __init__(
        self,
        config: ContinuousSITTransformerConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.attention_norm = _CoefficientTypeLayerNorm(
            config.hidden_dim,
            eps=config.normalization_eps,
            device=device,
            dtype=dtype,
        )
        self.qkv = _CoefficientTypeLinear(
            config.hidden_dim,
            3 * config.hidden_dim,
            bias=config.projection_bias,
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
        output_type = (
            _ClonedCoefficientTypeLinear
            if config.typed_attention_output
            else _SharedAttentionOutput
        )
        self.attention_output = output_type(
            config.hidden_dim,
            config.hidden_dim,
            bias=config.projection_bias,
            device=device,
            dtype=dtype,
        )
        self.mlp_norm = _CoefficientTypeLayerNorm(
            config.hidden_dim,
            eps=config.normalization_eps,
            device=device,
            dtype=dtype,
        )
        self.mlp = _CoefficientTypeMLP(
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
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
        coefficient_indices: torch.Tensor,
        block_mask: object,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        approximation_normalized, detail_normalized = (
            self.attention_norm.forward_branches(
                states,
                approximation_indices,
                detail_indices,
            )
        )
        qkv = self.qkv(
            approximation_normalized,
            detail_normalized,
            coefficient_indices,
            states.shape[0],
        ).reshape(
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
        return states + self.attention_output(
            attended,
            approximation_indices,
            detail_indices,
        )

    def forward(
        self,
        states: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
        coefficient_indices: torch.Tensor,
        block_mask: object,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        states = self._attention_residual(
            states,
            approximation_indices,
            detail_indices,
            coefficient_indices,
            block_mask,
            positions,
        )
        approximation_normalized, detail_normalized = (
            self.mlp_norm.forward_branches(
                states,
                approximation_indices,
                detail_indices,
            )
        )
        return states + self.mlp(
            approximation_normalized,
            detail_normalized,
            coefficient_indices,
            states.shape[0],
        )


class ApproximationDetailsTransformer(nn.Module):
    """SIT transformer with typed parameters and Morton-causal interaction."""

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
                _ApproximationDetailsBlock(
                    config,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(config.num_layers)
            )
        )
        self.output_norm = _CoefficientTypeLayerNorm(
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
    ) -> "ApproximationDetailsTransformer":
        if (
            self.config.approximation_ffn is not None
            or self.config.detail_ffn is not None
        ):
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
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        execution_layout = self.prepare_execution_layout(
            document_offsets=document_offsets,
            positions=positions,
        )
        return self.forward_prepared(
            states,
            approximation_indices,
            detail_indices,
            positions,
            execution_layout,
        )

    def prepare_execution_layout(
        self,
        *,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
    ) -> "ApproximationDetailsExecutionLayout":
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
        return ApproximationDetailsExecutionLayout(
            block_mask=block_mask,
        )

    def forward_prepared(
        self,
        states: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
        positions: torch.Tensor,
        execution_layout: "ApproximationDetailsExecutionLayout",
    ) -> torch.Tensor:
        """Run learned transformer layers against prepared causal geometry."""

        coefficient_indices = torch.cat(
            (approximation_indices, detail_indices)
        )
        for layer in self.layers:
            operands = (
                states,
                approximation_indices,
                detail_indices,
                coefficient_indices,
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
        return self.output_norm(
            states,
            approximation_indices,
            detail_indices,
        )


class ApproximationDetailsExecutionLayout(NamedTuple):
    """Static packed attention geometry shared by all transformer layers."""

    block_mask: object


__all__ = [
    "ApproximationDetailsExecutionLayout",
    "ApproximationDetailsTransformer",
]
