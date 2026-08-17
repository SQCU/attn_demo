"""Approximation/details transformer used by the Spectral Image Tokenizer.

The paper assigns independent Q/K/V/output projections, layer norms, and MLPs
to approximation and detail coefficients while retaining one interacting
sequence. The only project-specific change is the attention relation: the
scale-major sequence is strictly causal, and positions inside every scale are
Morton ordered by the data module.
"""

from copy import deepcopy

import torch
from torch import nn
from dc_attention import (
    DCAttentionConfig,
    DCAttentionLayer,
    ScaleFrameGradientPlan,
    build_scale_frame_gradient_plan,
    scale_frame_gradient_isolated_attention,
)

from .causal_mask import packed_causal_block_mask
from .config import ReferenceSITTransformerConfig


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
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> torch.Tensor:
        output = values.new_zeros(
            values.shape[0],
            self.approximation.out_features,
        )
        output = output.index_add(
            0,
            approximation_indices,
            self.approximation(
                values.index_select(0, approximation_indices)
            ),
        )
        return output.index_add(
            0,
            detail_indices,
            self.details(values.index_select(0, detail_indices)),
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

    def forward(
        self,
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(values)
        output = output.index_add(
            0,
            approximation_indices,
            self.approximation(
                values.index_select(0, approximation_indices)
            ),
        )
        return output.index_add(
            0,
            detail_indices,
            self.details(values.index_select(0, detail_indices)),
        )


class _CoefficientTypeMLP(nn.Module):
    """Independent two-layer GELU MLPs for approximation and details."""

    def __init__(
        self,
        config: ReferenceSITTransformerConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}

        def make_mlp(intermediate_dim: int) -> nn.Sequential:
            return nn.Sequential(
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

        self.approximation = make_mlp(
            config.approximation_intermediate_dim
        )
        self.details = make_mlp(config.detail_intermediate_dim)

    def forward(
        self,
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(values)
        output = output.index_add(
            0,
            approximation_indices,
            self.approximation(
                values.index_select(0, approximation_indices)
            ),
        )
        return output.index_add(
            0,
            detail_indices,
            self.details(values.index_select(0, detail_indices)),
        )


class _ApproximationDetailsBlock(nn.Module):
    """One pre-normalized ADTransformer layer with causal self-attention."""

    def __init__(
        self,
        config: ReferenceSITTransformerConfig,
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

    def forward(
        self,
        states: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
        block_mask: object,
        positions: torch.Tensor,
        scale_frame_gradient_plan: ScaleFrameGradientPlan | None,
    ) -> torch.Tensor:
        normalized = self.attention_norm(
            states,
            approximation_indices,
            detail_indices,
        )
        qkv = self.qkv(
            normalized,
            approximation_indices,
            detail_indices,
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
        attended = (
            self.attention(
                q=query,
                k=key,
                v=value,
                block_mask=block_mask,
                positions=[positions],
            )
            if scale_frame_gradient_plan is None
            else scale_frame_gradient_isolated_attention(
                self.attention,
                query,
                key,
                value,
                plan=scale_frame_gradient_plan,
            )
        )
        attended = (
            attended.squeeze(0)
            .permute(1, 0, 2)
            .reshape(states.shape[0], -1)
        )
        states = states + self.attention_output(
            attended,
            approximation_indices,
            detail_indices,
        )
        return states + self.mlp(
            self.mlp_norm(
                states,
                approximation_indices,
                detail_indices,
            ),
            approximation_indices,
            detail_indices,
        )


class ApproximationDetailsTransformer(nn.Module):
    """SIT transformer with typed parameters and Morton-causal interaction."""

    def __init__(
        self,
        config: ReferenceSITTransformerConfig,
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

    def forward(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
        positions: torch.Tensor,
        persistent_indices: torch.Tensor,
        scale_frame_indices: tuple[torch.Tensor, ...] | None,
    ) -> torch.Tensor:
        physical_rows = torch.arange(
            states.shape[0],
            device=states.device,
            dtype=document_offsets.dtype,
        )
        document_ids = torch.bucketize(
            physical_rows,
            document_offsets[1:].to(states.device),
            right=True,
        )
        block_mask = packed_causal_block_mask(document_ids)
        scale_frame_gradient_plan = (
            None
            if scale_frame_indices is None
            else build_scale_frame_gradient_plan(
                persistent_indices=persistent_indices,
                frame_indices=scale_frame_indices,
                document_ids=document_ids,
                positions=positions,
                local_window=self.config.context_length,
            )
        )
        for layer in self.layers:
            states = layer(
                states,
                approximation_indices,
                detail_indices,
                block_mask,
                positions,
                scale_frame_gradient_plan,
            )
        return self.output_norm(
            states,
            approximation_indices,
            detail_indices,
        )


__all__ = ["ApproximationDetailsTransformer"]
