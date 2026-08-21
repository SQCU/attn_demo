"""AdaLN-free, condition-prior-routed fine-grained H3 SwiGLU modules."""

from __future__ import annotations

from typing import NamedTuple

import torch


class H3ExpertRouting(NamedTuple):
    """One fixed-width shared-plus-routed expert selection."""

    selected_experts: torch.Tensor
    amplitudes: torch.Tensor


class H3SparseFFNOutput(NamedTuple):
    """Sparse residual and the exact route operands that produced it."""

    hidden: torch.Tensor
    routing: H3ExpertRouting


class H3SparseBlockOutput(NamedTuple):
    """AdaLN-free block output with explicit FFN routing evidence."""

    hidden: torch.Tensor
    ffn: H3SparseFFNOutput


def reference_selected_h3_swiglu(
    hidden: torch.Tensor,
    selected_experts: torch.Tensor,
    amplitudes: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    up_bias: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """Correctness-reference selected SwiGLU; native HumanSand replaces it."""

    selected_gate = gate_weight.index_select(
        0,
        selected_experts.reshape(-1),
    ).reshape(
        *selected_experts.shape,
        gate_weight.shape[1],
        gate_weight.shape[2],
    )
    selected_up = up_weight.index_select(
        0,
        selected_experts.reshape(-1),
    ).reshape_as(selected_gate)
    selected_down = down_weight.index_select(
        0,
        selected_experts.reshape(-1),
    ).reshape(
        *selected_experts.shape,
        down_weight.shape[1],
        down_weight.shape[2],
    )
    selected_gate_bias = gate_bias.index_select(
        0,
        selected_experts.reshape(-1),
    ).reshape(*selected_experts.shape, gate_weight.shape[1])
    selected_up_bias = up_bias.index_select(
        0,
        selected_experts.reshape(-1),
    ).reshape_as(selected_gate_bias)
    gate = torch.einsum("nh,nkwh->nkw", hidden, selected_gate) + selected_gate_bias
    up = torch.einsum("nh,nkwh->nkw", hidden, selected_up) + selected_up_bias
    features = torch.nn.functional.silu(gate) * up
    expert_outputs = torch.einsum("nkw,nkhw->nkh", features, selected_down)
    return (expert_outputs * amplitudes[:, :, None]).sum(dim=1)


class ReferenceSelectedH3SwiGLU(torch.nn.Module):
    """Resident correctness backend with the native expert ABI."""

    def forward(
        self,
        hidden: torch.Tensor,
        selected_experts: torch.Tensor,
        amplitudes: torch.Tensor,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        up_bias: torch.Tensor,
        down_weight: torch.Tensor,
    ) -> torch.Tensor:
        return reference_selected_h3_swiglu(
            hidden, selected_experts, amplitudes, gate_weight, up_weight,
            gate_bias, up_bias, down_weight,
        )


class H3ConditionExpertRouter(torch.nn.Module):
    """Condition-table prior plus zero-born low-rank token correction."""

    def __init__(
        self,
        hidden_width: int,
        expert_count: int,
        shared_experts: torch.Tensor,
        routed_experts: torch.Tensor,
        routed_count: int,
        token_rank: int,
    ) -> None:
        super().__init__()
        self.hidden_width = int(hidden_width)
        self.expert_count = int(expert_count)
        self.routed_count = int(routed_count)
        self.register_buffer("shared_experts", shared_experts.to(torch.int64))
        self.register_buffer("routed_experts", routed_experts.to(torch.int64))
        self.token_left = torch.nn.Parameter(torch.empty(hidden_width, token_rank))
        self.token_route = torch.nn.Parameter(torch.zeros(token_rank, expert_count))
        self.token_amplitude = torch.nn.Parameter(torch.zeros(token_rank, expert_count))
        torch.nn.init.normal_(self.token_left, std=hidden_width ** -0.5)

    def route_logits(
        self,
        hidden: torch.Tensor,
        condition_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Produce dense scores only for an explicitly scheduled router update."""

        return condition_logits.float() + (
            hidden.float() @ self.token_left
        ) @ self.token_route

    def forward(
        self,
        hidden: torch.Tensor,
        condition_logits: torch.Tensor,
        condition_amplitudes: torch.Tensor,
    ) -> H3ExpertRouting:
        token_coordinates = hidden.float() @ self.token_left
        logits = condition_logits.float() + token_coordinates @ self.token_route
        candidate_logits = logits.index_select(1, self.routed_experts)
        candidate_order = torch.argsort(
            candidate_logits,
            dim=1,
            descending=True,
            stable=True,
        )[:, : self.routed_count]
        routed = self.routed_experts.index_select(0, candidate_order.reshape(-1)).reshape_as(
            candidate_order
        )
        shared = self.shared_experts[None, :].expand(hidden.shape[0], -1)
        selected = torch.cat((shared, routed), dim=1)
        amplitude_log_correction = (
            token_coordinates @ self.token_amplitude
        ).gather(1, selected)
        amplitudes = condition_amplitudes.gather(1, selected) * torch.exp(
            amplitude_log_correction.clamp(-4.0, 4.0)
        )
        return H3ExpertRouting(selected, amplitudes)


class CompiledH3SparseSwiGLU(torch.nn.Module):
    """Trainable fine-grained expert weights with one construction-selected ABI."""

    def __init__(
        self,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        up_bias: torch.Tensor,
        down_weight: torch.Tensor,
        router: H3ConditionExpertRouter,
        expert_backend: torch.nn.Module,
    ) -> None:
        super().__init__()
        self.gate_weight = torch.nn.Parameter(gate_weight)
        self.up_weight = torch.nn.Parameter(up_weight)
        self.gate_bias = torch.nn.Parameter(gate_bias)
        self.up_bias = torch.nn.Parameter(up_bias)
        self.down_weight = torch.nn.Parameter(down_weight)
        self.router = router
        self.expert_backend = expert_backend

    def forward(
        self,
        hidden: torch.Tensor,
        condition_logits: torch.Tensor,
        condition_amplitudes: torch.Tensor,
    ) -> H3SparseFFNOutput:
        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-1])
        routing = self.router(
            flat,
            condition_logits.reshape(flat.shape[0], -1),
            condition_amplitudes.reshape(flat.shape[0], -1),
        )
        output = self.expert_backend(
            flat,
            routing.selected_experts,
            routing.amplitudes,
            self.gate_weight,
            self.up_weight,
            self.gate_bias,
            self.up_bias,
            self.down_weight,
        )
        return H3SparseFFNOutput(output.reshape(shape), routing)


class H3FourierTimestepCarrier(torch.nn.Module):
    """The student's single embedding-boundary time carrier."""

    def __init__(
        self,
        feature_width: int,
        hidden_width: int,
        initial_output_scale: float,
    ) -> None:
        super().__init__()
        self.input = torch.nn.Linear(feature_width, hidden_width, bias=True)
        self.output = torch.nn.Linear(hidden_width, hidden_width, bias=True)
        torch.nn.init.normal_(
            self.output.weight,
            std=float(initial_output_scale) * hidden_width ** -0.5,
        )
        torch.nn.init.zeros_(self.output.bias)

    def forward(self, timestep_features: torch.Tensor) -> torch.Tensor:
        return self.output(torch.nn.functional.silu(self.input(timestep_features)))


class AdaLNFreeH3SparseBlock(torch.nn.Module):
    """One pre-norm attention-plus-sparse-FFN block with no midconditioning."""

    def __init__(
        self,
        hidden_width: int,
        norm_eps: float,
        attention: torch.nn.Module,
        ffn: CompiledH3SparseSwiGLU,
    ) -> None:
        super().__init__()
        self.norm_attention = torch.nn.RMSNorm(hidden_width, eps=norm_eps)
        self.attention = attention
        self.norm_ffn = torch.nn.RMSNorm(hidden_width, eps=norm_eps)
        self.ffn = ffn

    def forward(
        self,
        hidden: torch.Tensor,
        attention_operands,
        condition_logits: torch.Tensor,
        condition_amplitudes: torch.Tensor,
    ) -> H3SparseBlockOutput:
        hidden = hidden + self.attention(self.norm_attention(hidden), attention_operands)
        ffn = self.ffn(
            self.norm_ffn(hidden),
            condition_logits,
            condition_amplitudes,
        )
        return H3SparseBlockOutput(hidden + ffn.hidden, ffn)


__all__ = [
    "AdaLNFreeH3SparseBlock",
    "CompiledH3SparseSwiGLU",
    "H3ConditionExpertRouter",
    "H3ExpertRouting",
    "H3FourierTimestepCarrier",
    "H3SparseBlockOutput",
    "H3SparseFFNOutput",
    "ReferenceSelectedH3SwiGLU",
    "reference_selected_h3_swiglu",
]
