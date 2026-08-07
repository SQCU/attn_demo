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
    ScaleFrameGradientPlan,
    scale_frame_gradient_isolated_attention,
)

from .spectral_image_tokenizer_config import (
    ContinuousSITTransformerConfig,
)
from .sparse_packed_attention import (
    build_sparse_packed_local_causal_block_mask,
    build_sparse_packed_local_causal_cross_block_mask,
)


def _build_sparse_scale_frame_gradient_plan(
    *,
    persistent_indices: torch.Tensor,
    frame_indices: tuple[torch.Tensor, ...],
    document_ids: torch.Tensor,
    positions: torch.Tensor,
    local_window: int,
) -> ScaleFrameGradientPlan:
    """Prepare scale isolation with linear-storage rectangular masks."""

    queries = []
    sources = []
    live_rows = []
    query_positions = []
    key_positions = []
    block_masks = []
    prior_frames = persistent_indices.new_empty((0,))
    for frame_number, current_frame in enumerate(frame_indices):
        query_indices = torch.sort(
            torch.cat(
                (
                    persistent_indices
                    if frame_number == 0
                    else persistent_indices.new_empty((0,)),
                    current_frame,
                )
            )
        ).values
        source_indices = torch.sort(
            torch.cat((persistent_indices, prior_frames, current_frame))
        ).values
        live_source_indices = torch.cat(
            (persistent_indices, current_frame)
        )
        live_sources = torch.zeros(
            source_indices.shape[0],
            dtype=torch.bool,
            device=document_ids.device,
        )
        live_positions = torch.searchsorted(
            source_indices,
            live_source_indices,
        )
        live_sources.index_fill_(0, live_positions, True)
        query_position = positions.index_select(0, query_indices)
        key_position = positions.index_select(0, source_indices)
        query_documents = document_ids.index_select(0, query_indices)
        key_documents = document_ids.index_select(0, source_indices)
        block_mask = build_sparse_packed_local_causal_cross_block_mask(
            query_document_ids=query_documents,
            key_document_ids=key_documents,
            query_positions=query_position,
            key_positions=key_position,
            local_window=local_window,
        )
        queries.append(query_indices)
        sources.append(source_indices)
        live_rows.append(live_sources)
        query_positions.append(query_position)
        key_positions.append(key_position)
        block_masks.append(block_mask)
        prior_frames = torch.cat((prior_frames, current_frame))
    return ScaleFrameGradientPlan(
        query_indices=tuple(queries),
        source_indices=tuple(sources),
        live_sources=tuple(live_rows),
        query_positions=tuple(query_positions),
        key_positions=tuple(key_positions),
        block_masks=tuple(block_masks),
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
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> torch.Tensor:
        indices = torch.cat((approximation_indices, detail_indices))
        projected = torch.cat(
            (
                self.approximation(
                    values.index_select(0, approximation_indices)
                ),
                self.details(values.index_select(0, detail_indices)),
            )
        )
        output = projected.new_empty(
            values.shape[0],
            self.approximation.out_features,
        )
        return output.index_copy(
            0,
            indices,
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

    def forward(
        self,
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> torch.Tensor:
        indices = torch.cat((approximation_indices, detail_indices))
        normalized = torch.cat(
            (
                self.approximation(
                    values.index_select(0, approximation_indices)
                ),
                self.details(values.index_select(0, detail_indices)),
            )
        )
        output = torch.empty_like(values)
        return output.index_copy(
            0,
            indices,
            normalized,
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
        values: torch.Tensor,
        approximation_indices: torch.Tensor,
        detail_indices: torch.Tensor,
    ) -> torch.Tensor:
        indices = torch.cat((approximation_indices, detail_indices))
        transformed = torch.cat(
            (
                self.approximation(
                    values.index_select(0, approximation_indices)
                ),
                self.details(values.index_select(0, detail_indices)),
            )
        )
        output = torch.empty_like(values)
        return output.index_copy(
            0,
            indices,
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
        execution_layout = self.prepare_execution_layout(
            document_offsets=document_offsets,
            positions=positions,
            persistent_indices=persistent_indices,
            scale_frame_indices=scale_frame_indices,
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
        persistent_indices: torch.Tensor,
        scale_frame_indices: tuple[torch.Tensor, ...] | None,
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
            document_ids=document_ids,
            positions=positions,
            local_window=self.config.context_length,
        )
        scale_frame_gradient_plan = (
            None
            if scale_frame_indices is None
            else _build_sparse_scale_frame_gradient_plan(
                persistent_indices=persistent_indices,
                frame_indices=scale_frame_indices,
                document_ids=document_ids,
                positions=positions,
                local_window=self.config.context_length,
            )
        )
        return ApproximationDetailsExecutionLayout(
            block_mask=block_mask,
            scale_frame_gradient_plan=scale_frame_gradient_plan,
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

        for layer in self.layers:
            states = layer(
                states,
                approximation_indices,
                detail_indices,
                execution_layout.block_mask,
                positions,
                execution_layout.scale_frame_gradient_plan,
            )
        return self.output_norm(
            states,
            approximation_indices,
            detail_indices,
        )


class ApproximationDetailsExecutionLayout(NamedTuple):
    """Static packed attention geometry shared by all transformer layers."""

    block_mask: object
    scale_frame_gradient_plan: ScaleFrameGradientPlan | None


__all__ = [
    "ApproximationDetailsExecutionLayout",
    "ApproximationDetailsTransformer",
]
