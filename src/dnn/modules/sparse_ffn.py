"""Learned sparse expert FFN without token-wise weight materialization.

For a flattened token ``x_i`` the module computes

    p_i = softmax(R x_i)
    y_i = sum_{e in top_k(p_i)} g_ie V_e silu(U_e x_i)

where ``U_e`` and ``V_e`` are learned expert matrices.  Routing has no
image-, position-, or coefficient-specific meaning: support is selected only
from the current token vector.

The selected support is discrete.  Its straight-through gate is

    g = stop_gradient(normalize(p_selected)) + p_selected
        - stop_gradient(p_selected).

Consequently the forward pass uses normalized hard top-k support while the
backward pass follows the selected dense-softmax probabilities.  In
particular, top-1 routing still gives the router a reconstruction gradient;
the derivative of a literal normalized top-1 gate would otherwise be zero.
The top-k *indices* do not receive a derivative.  ``forward_with_aux`` exposes
the usual importance/load loss when explicit anti-collapse pressure is wanted.

Experts are evaluated as two batched GEMMs over a statically shaped
``[experts, capacity, ...]`` buffer.  There is no
``[tokens, top_k, model, rank]`` expansion of expert weights.  Stable sorting
keeps the highest-confidence routes when capacity is exceeded and makes eval
routing deterministic, including exact router-score ties.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .routing import LearnedTopKRouter


class SparseFFNAux(NamedTuple):
    """Tensor-only routing diagnostics suitable for compiled training code."""

    balance_loss: torch.Tensor
    router_z_loss: torch.Tensor
    kept_route_fraction: torch.Tensor
    routed_token_fraction: torch.Tensor
    expert_importance: torch.Tensor
    expert_load: torch.Tensor


class _RoutePlan(NamedTuple):
    probabilities: torch.Tensor
    logits: torch.Tensor
    experts: torch.Tensor
    slots: torch.Tensor
    gates: torch.Tensor
    kept: torch.Tensor


class LearnedSparseExpertFFN(torch.nn.Module):
    """A capacity-limited, learned top-k mixture of low-rank FFN experts.

    Args:
        model: Input and output width.
        experts: Number of independently learned experts.
        rank: Hidden width of each expert.
        top_k: Experts executed per token before capacity dropping.
        capacity: Optional hard route capacity per expert and forward call.
            A fixed value gives a fixed dispatch shape to ``torch.compile``.
        capacity_factor: If ``capacity`` is ``None``, dynamically use
            ``ceil(tokens * top_k * capacity_factor / experts)`` slots per
            expert.  Repeated input shapes still compile to repeated GEMMs.
        router_bias: Whether the learned router has a bias.

    ``rank`` is an expert bottleneck, not a fixed semantic subspace.  Every
    expert learns both maps over the complete model vector.
    """

    def __init__(
        self,
        *,
        model: int,
        experts: int,
        rank: int,
        top_k: int,
        capacity: int | None = None,
        capacity_factor: float = 1.25,
        router_bias: bool = False,
    ):
        super().__init__()
        if model <= 0:
            raise ValueError("sparse FFN model width must be positive")
        if experts <= 0:
            raise ValueError("sparse FFN expert count must be positive")
        if rank <= 0:
            raise ValueError("sparse FFN expert rank must be positive")
        if top_k <= 0 or top_k > experts:
            raise ValueError("sparse FFN top-k must lie within the expert count")
        if capacity is not None and capacity <= 0:
            raise ValueError("sparse FFN capacity must be positive")
        if not math.isfinite(capacity_factor) or capacity_factor <= 0.0:
            raise ValueError("sparse FFN capacity factor must be finite and positive")

        self.model = model
        self.expert_count = experts
        self.rank = rank
        self.top_k = top_k
        self.capacity = capacity
        self.capacity_factor = capacity_factor

        self.router = LearnedTopKRouter(
            model,
            experts,
            top_k=top_k,
            bias=router_bias,
        )
        # U is [E,D,R] and V is [E,R,D], exactly the layouts consumed by
        # bmm.  No transpose or per-token expert-weight gather is needed.
        self.up_weight = torch.nn.Parameter(torch.empty(experts, model, rank))
        self.down_weight = torch.nn.Parameter(torch.empty(experts, rank, model))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.router.projection.reset_parameters()
        torch.nn.init.uniform_(
            self.up_weight,
            -1.0 / math.sqrt(self.model),
            1.0 / math.sqrt(self.model),
        )
        torch.nn.init.uniform_(
            self.down_weight,
            -1.0 / math.sqrt(self.rank),
            1.0 / math.sqrt(self.rank),
        )

    def _route_capacity(self, tokens: int) -> int:
        if self.capacity is not None:
            return self.capacity
        routes = tokens * self.top_k
        return max(
            1,
            math.ceil(
                routes * self.capacity_factor / self.expert_count
            ),
        )

    def _route(
        self,
        flat: torch.Tensor,
        capacity: int,
    ) -> _RoutePlan:
        tokens = flat.shape[0]
        routing = self.router(flat)
        logits = routing.logits
        probabilities = routing.probabilities
        selected_experts = routing.indices
        selected_probabilities = probabilities.gather(
            -1,
            selected_experts,
        )

        # One lexicographic key groups by expert and orders each group by
        # descending confidence.  Since probabilities are in [0, 1], expert
        # intervals spaced by two cannot overlap.  This replaces two global
        # route sorts with one.
        route_experts = selected_experts.reshape(-1)
        route_probabilities = selected_probabilities.reshape(-1)
        routing_key = (
            2.0 * route_experts.to(route_probabilities.dtype)
            - route_probabilities.detach()
        )
        order = torch.argsort(
            routing_key,
            stable=True,
        )
        sorted_experts = route_experts.index_select(0, order)

        positions = torch.arange(
            sorted_experts.numel(),
            device=flat.device,
            dtype=torch.int64,
        )
        # searchsorted finds each expert's group start in O(E log routes)
        # without an O(routes * experts) one-hot buffer.  It is also available
        # on MPS, unlike integer cummax.
        expert_names = torch.arange(
            self.expert_count,
            device=flat.device,
            dtype=sorted_experts.dtype,
        )
        group_starts = torch.searchsorted(
            sorted_experts,
            expert_names,
            right=False,
        )
        sorted_slots = positions - group_starts.index_select(
            0,
            sorted_experts,
        )
        slots = torch.empty_like(sorted_slots).scatter(0, order, sorted_slots)
        kept = slots < capacity

        kept_matrix = kept.reshape(tokens, self.top_k)
        retained_probabilities = (
            selected_probabilities * kept_matrix.to(selected_probabilities.dtype)
        )
        retained_total = retained_probabilities.sum(dim=-1, keepdim=True)
        forward_gates = torch.where(
            retained_total > 0,
            retained_probabilities / retained_total.clamp_min(
                torch.finfo(retained_probabilities.dtype).tiny
            ),
            torch.zeros_like(retained_probabilities),
        )

        # The hard support and capacity decision stay discrete.  The gate's
        # surrogate derivative is the dense-softmax selected probability,
        # which remains nonzero for top-1 routing.
        surrogate = (
            routing.selected_weights
            * kept_matrix.to(routing.selected_weights.dtype)
        )
        gates = (
            forward_gates.detach()
            + surrogate
            - surrogate.detach()
        ).reshape(-1)
        return _RoutePlan(
            probabilities=probabilities,
            logits=logits,
            experts=route_experts,
            slots=slots,
            gates=gates,
            kept=kept,
        )

    def _dispatch(
        self,
        flat: torch.Tensor,
        plan: _RoutePlan,
        capacity: int,
    ) -> torch.Tensor:
        tokens = flat.shape[0]
        route_tokens = torch.arange(
            tokens,
            device=flat.device,
            dtype=torch.int64,
        ).unsqueeze(1).expand(tokens, self.top_k).reshape(-1)

        # The extra slot per expert is padding.  Every overflow route writes
        # the same sentinel token there, so duplicate scatter destinations
        # cannot perturb any live route.
        stride = capacity + 1
        destinations = (
            plan.experts * stride
            + torch.where(
                plan.kept,
                plan.slots,
                torch.full_like(plan.slots, capacity),
            )
        )
        sentinel = torch.full_like(route_tokens, tokens)
        sources = torch.where(plan.kept, route_tokens, sentinel)
        dispatch_indices = torch.full(
            (self.expert_count * stride,),
            tokens,
            dtype=torch.int64,
            device=flat.device,
        ).scatter(0, destinations, sources)

        padded = torch.cat((flat, torch.zeros_like(flat[:1])), dim=0)
        expert_input = padded.index_select(0, dispatch_indices).reshape(
            self.expert_count,
            stride,
            self.model,
        )[:, :capacity]

        hidden = torch.bmm(expert_input, self.up_weight)
        expert_output = torch.bmm(
            torch.nn.functional.silu(hidden),
            self.down_weight,
        )

        safe_slots = plan.slots.clamp(max=capacity - 1)
        routed = expert_output[plan.experts, safe_slots]
        route_weights = (
            plan.gates
            * plan.kept.to(plan.gates.dtype)
        ).to(routed.dtype)
        output = (
            routed * route_weights.unsqueeze(-1)
        ).reshape(tokens, self.top_k, self.model).sum(dim=1)
        return output

    def _forward(
        self,
        hidden: torch.Tensor,
        *,
        with_aux: bool,
    ) -> tuple[torch.Tensor, SparseFFNAux | None]:
        if hidden.ndim < 2 or hidden.shape[-1] != self.model:
            raise ValueError(
                "sparse FFN input must have at least two dimensions and "
                f"last dimension {self.model}"
            )
        flat = hidden.reshape(-1, self.model)
        if flat.shape[0] == 0:
            raise ValueError("sparse FFN input must contain at least one token")
        capacity = self._route_capacity(flat.shape[0])
        plan = self._route(flat, capacity)
        output = self._dispatch(flat, plan, capacity).reshape(hidden.shape)

        if not with_aux:
            return output, None

        selected = plan.experts.reshape(flat.shape[0], self.top_k)
        expert_load = torch.nn.functional.one_hot(
            selected,
            num_classes=self.expert_count,
        ).float().mean(dim=(0, 1))
        importance = plan.probabilities.mean(dim=0)
        balance_loss = self.expert_count * (
            importance * expert_load.detach()
        ).sum()
        router_z_loss = plan.logits.logsumexp(dim=-1).square().mean()
        kept = plan.kept.reshape(flat.shape[0], self.top_k)
        aux = SparseFFNAux(
            balance_loss=balance_loss,
            router_z_loss=router_z_loss,
            kept_route_fraction=kept.float().mean(),
            routed_token_fraction=kept.any(dim=-1).float().mean(),
            expert_importance=importance,
            expert_load=expert_load,
        )
        return output, aux

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Return the sparse FFN update with the same shape as ``hidden``."""
        output, _ = self._forward(hidden, with_aux=False)
        return output

    def forward_with_aux(
        self,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, SparseFFNAux]:
        """Return the update and differentiable routing diagnostics."""
        output, aux = self._forward(hidden, with_aux=True)
        assert aux is not None
        return output, aux

    def active_macs_per_token(self) -> int:
        """Algorithmic learned MACs per token, before capacity padding."""
        router = self.model * self.expert_count
        selected_experts = (
            2 * self.top_k * self.model * self.rank
        )
        return router + selected_experts

    def executed_macs(self, tokens: int) -> int:
        """Learned MACs actually issued by router and padded expert GEMMs."""
        if tokens <= 0:
            raise ValueError("token count must be positive")
        capacity = self._route_capacity(tokens)
        router = tokens * self.model * self.expert_count
        experts = (
            self.expert_count
            * capacity
            * 2
            * self.model
            * self.rank
        )
        return router + experts

    def cost_report(
        self,
        *,
        tokens: int,
        dense_hidden: int,
    ) -> dict[str, int | float]:
        """Compare capacity, learned parameters, MACs, and FFN expansion bytes.

        Expansion elements deliberately count the large nonlinear activation,
        not input/output residual storage shared by both implementations.
        """
        if tokens <= 0 or dense_hidden <= 0:
            raise ValueError("tokens and dense hidden width must be positive")
        capacity = self._route_capacity(tokens)
        total_parameters = sum(p.numel() for p in self.parameters())
        expert_parameters = self.up_weight.numel() + self.down_weight.numel()
        dense_parameters = 2 * self.model * dense_hidden
        dense_macs_per_token = dense_parameters
        executed_macs = self.executed_macs(tokens)
        sparse_expansion_elements = (
            self.expert_count * capacity * self.rank
        )
        dense_expansion_elements = tokens * dense_hidden
        return {
            "tokens": tokens,
            "experts": self.expert_count,
            "rank": self.rank,
            "top_k": self.top_k,
            "capacity_per_expert": capacity,
            "parameters": total_parameters,
            "expert_parameters": expert_parameters,
            "dense_parameters": dense_parameters,
            "parameter_ratio": total_parameters / dense_parameters,
            "active_macs_per_token": self.active_macs_per_token(),
            "dense_macs_per_token": dense_macs_per_token,
            "active_mac_ratio": (
                self.active_macs_per_token() / dense_macs_per_token
            ),
            "executed_macs": executed_macs,
            "dense_executed_macs": tokens * dense_macs_per_token,
            "executed_mac_ratio": (
                executed_macs / (tokens * dense_macs_per_token)
            ),
            "sparse_expansion_elements": sparse_expansion_elements,
            "dense_expansion_elements": dense_expansion_elements,
            "expansion_activation_ratio": (
                sparse_expansion_elements / dense_expansion_elements
            ),
        }
