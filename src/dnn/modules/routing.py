"""Learned discrete support routing with an explicit straight-through map."""

from __future__ import annotations

from typing import NamedTuple

import torch


class TopKRouting(NamedTuple):
    """One hard routing decision and its differentiable surrogate."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    indices: torch.Tensor
    hard_mask: torch.Tensor
    hard_weights: torch.Tensor
    straight_through_weights: torch.Tensor
    selected_weights: torch.Tensor


class VariableSupportRouting(NamedTuple):
    """A fixed-width route buffer containing zero to ``top_k`` live routes."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    indices: torch.Tensor
    hard_mask: torch.Tensor
    hard_weights: torch.Tensor
    straight_through_weights: torch.Tensor
    selected_weights: torch.Tensor
    active_mask: torch.Tensor
    active_gates: torch.Tensor
    support_logits: torch.Tensor
    support_probabilities: torch.Tensor
    support_count: torch.Tensor
    expected_support: torch.Tensor


def topk_straight_through(
    logits: torch.Tensor,
    *,
    top_k: int,
    temperature: float = 1.0,
) -> TopKRouting:
    """Select exactly ``top_k`` routes while differentiating a dense softmax.

    Forward values are normalized hard top-k weights. The backward surrogate
    is the full softmax, so non-selected logits still receive routing pressure.
    Indices themselves are discrete and intentionally have no derivative.
    """

    if not torch.is_floating_point(logits):
        raise TypeError("top-k routing logits must be floating point")
    if logits.ndim == 0:
        raise ValueError("top-k routing needs a route dimension")
    routes = logits.shape[-1]
    if top_k <= 0 or top_k > routes:
        raise ValueError("top_k must lie within the route dimension")
    if temperature <= 0.0:
        raise ValueError("top-k routing temperature must be positive")

    probabilities = torch.softmax(logits / temperature, dim=-1)
    indices = torch.argsort(
        logits,
        dim=-1,
        descending=True,
        stable=True,
    )[..., :top_k]
    selected = probabilities.gather(-1, indices)
    selected = selected / selected.sum(dim=-1, keepdim=True)
    hard_weights = torch.zeros_like(probabilities).scatter(
        -1,
        indices,
        selected,
    )
    hard_mask = torch.zeros_like(
        probabilities,
        dtype=torch.bool,
    ).scatter(-1, indices, True)
    straight_through_weights = (
        hard_weights.detach()
        + probabilities
        - probabilities.detach()
    )
    selected_weights = straight_through_weights.gather(-1, indices)
    return TopKRouting(
        logits=logits,
        probabilities=probabilities,
        indices=indices,
        hard_mask=hard_mask,
        hard_weights=hard_weights,
        straight_through_weights=straight_through_weights,
        selected_weights=selected_weights,
    )


def variable_topk_straight_through(
    logits: torch.Tensor,
    support_logits: torch.Tensor,
    *,
    top_k: int,
    temperature: float = 1.0,
    support_temperature: float = 1.0,
) -> VariableSupportRouting:
    """Select zero to ``top_k`` live routes in a fixed ``top_k``-wide buffer.

    ``support_logits`` is a categorical distribution over the support counts
    ``0..top_k``.  The hard count masks the tail of a stable top-k route
    ranking.  Each slot's backward gate is the differentiable probability
    ``P(support_count > slot)``, while selected route weights differentiate
    the dense live-route softmax.  Thus exact zero support and top-1 support
    both retain useful router gradients without changing their hard forward
    values.
    """

    if not torch.is_floating_point(logits):
        raise TypeError("variable routing logits must be floating point")
    if not torch.is_floating_point(support_logits):
        raise TypeError("support logits must be floating point")
    if logits.ndim == 0:
        raise ValueError("variable routing needs a route dimension")
    if support_logits.shape[:-1] != logits.shape[:-1]:
        raise ValueError("route and support logits must share leading dimensions")
    routes = logits.shape[-1]
    if top_k <= 0 or top_k > routes:
        raise ValueError("top_k must lie within the route dimension")
    if support_logits.shape[-1] != top_k + 1:
        raise ValueError("support logits must name support counts 0..top_k")
    if temperature <= 0.0 or support_temperature <= 0.0:
        raise ValueError("routing temperatures must be positive")

    probabilities = torch.softmax(logits / temperature, dim=-1)
    # Stable sorting defines exact route-score ties by increasing route index.
    indices = torch.argsort(
        logits,
        dim=-1,
        descending=True,
        stable=True,
    )[..., :top_k]
    selected_probabilities = probabilities.gather(-1, indices)

    support_probabilities = torch.softmax(
        support_logits / support_temperature,
        dim=-1,
    )
    support_count = torch.argsort(
        support_logits,
        dim=-1,
        descending=True,
        stable=True,
    )[..., 0]
    slots = torch.arange(
        top_k,
        device=logits.device,
        dtype=support_count.dtype,
    )
    active_mask = slots < support_count.unsqueeze(-1)

    counts = torch.arange(
        top_k + 1,
        device=logits.device,
        dtype=support_count.dtype,
    )
    is_active_at_count = (
        counts.unsqueeze(-2) > slots.unsqueeze(-1)
    ).to(support_probabilities.dtype)
    soft_active = (
        support_probabilities.unsqueeze(-2) * is_active_at_count
    ).sum(dim=-1)
    active_gates = (
        active_mask.to(soft_active.dtype).detach()
        + soft_active
        - soft_active.detach()
    )

    forward_selected = (
        selected_probabilities
        * active_mask.to(selected_probabilities.dtype)
    )
    forward_total = forward_selected.sum(dim=-1, keepdim=True)
    forward_selected = torch.where(
        forward_total > 0,
        forward_selected / forward_total.clamp_min(
            torch.finfo(forward_selected.dtype).tiny
        ),
        torch.zeros_like(forward_selected),
    )
    surrogate_selected = selected_probabilities * active_gates
    selected_weights = (
        forward_selected.detach()
        + surrogate_selected
        - surrogate_selected.detach()
    )
    hard_weights = torch.zeros_like(probabilities).scatter(
        -1,
        indices,
        forward_selected,
    )
    hard_mask = torch.zeros_like(
        probabilities,
        dtype=torch.bool,
    ).scatter(-1, indices, active_mask)
    straight_through_weights = torch.zeros_like(probabilities).scatter(
        -1,
        indices,
        selected_weights,
    )
    expected_support = (
        support_probabilities
        * counts.to(support_probabilities.dtype)
    ).sum(dim=-1)
    return VariableSupportRouting(
        logits=logits,
        probabilities=probabilities,
        indices=indices,
        hard_mask=hard_mask,
        hard_weights=hard_weights,
        straight_through_weights=straight_through_weights,
        selected_weights=selected_weights,
        active_mask=active_mask,
        active_gates=active_gates,
        support_logits=support_logits,
        support_probabilities=support_probabilities,
        support_count=support_count,
        expected_support=expected_support,
    )


class LearnedTopKRouter(torch.nn.Module):
    """A learned affine score map followed by hard top-k routing."""

    def __init__(
        self,
        input_width: int,
        routes: int,
        *,
        top_k: int,
        temperature: float = 1.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if input_width <= 0:
            raise ValueError("router input width must be positive")
        if routes <= 0:
            raise ValueError("router route count must be positive")
        if top_k <= 0 or top_k > routes:
            raise ValueError("router top_k must lie within its route count")
        if temperature <= 0.0:
            raise ValueError("router temperature must be positive")
        self.input_width = int(input_width)
        self.routes = int(routes)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.projection = torch.nn.Linear(
            self.input_width,
            self.routes,
            bias=bias,
        )

    def forward(self, values: torch.Tensor) -> TopKRouting:
        if values.ndim == 0 or values.shape[-1] != self.input_width:
            raise ValueError(
                f"learned router expects final width {self.input_width}"
            )
        return topk_straight_through(
            self.projection(values),
            top_k=self.top_k,
            temperature=self.temperature,
        )


class LearnedVariableSupportRouter(torch.nn.Module):
    """Learned live-route scores plus a learned categorical support count."""

    def __init__(
        self,
        input_width: int,
        routes: int,
        *,
        top_k: int,
        temperature: float = 1.0,
        support_temperature: float = 1.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if input_width <= 0:
            raise ValueError("router input width must be positive")
        if routes <= 0:
            raise ValueError("router route count must be positive")
        if top_k <= 0 or top_k > routes:
            raise ValueError("router top_k must lie within its route count")
        if temperature <= 0.0 or support_temperature <= 0.0:
            raise ValueError("router temperatures must be positive")
        self.input_width = int(input_width)
        self.routes = int(routes)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.support_temperature = float(support_temperature)
        self.projection = torch.nn.Linear(
            self.input_width,
            self.routes,
            bias=bias,
        )
        self.support_projection = torch.nn.Linear(
            self.input_width,
            self.top_k + 1,
            bias=bias,
        )

    def forward(self, values: torch.Tensor) -> VariableSupportRouting:
        if values.ndim == 0 or values.shape[-1] != self.input_width:
            raise ValueError(
                f"learned router expects final width {self.input_width}"
            )
        return variable_topk_straight_through(
            self.projection(values),
            self.support_projection(values),
            top_k=self.top_k,
            temperature=self.temperature,
            support_temperature=self.support_temperature,
        )
