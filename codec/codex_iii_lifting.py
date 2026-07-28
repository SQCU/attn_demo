"""Resolution-independent reversible lifting used only by Codex III."""

import torch

from .linear_attention import LinearAttentionLayer
from .query import OrdinalQuery


class _AttentionUpdate(torch.nn.Module):
    """A bounded global update used inside an additive coupling."""

    def __init__(
        self,
        spec,
        k: int,
        feature: int,
        *,
        gate_initialization: float,
    ):
        super().__init__()
        model = int(spec.width.model)
        if model % int(spec.width.heads):
            raise ValueError("model width must divide evenly into attention heads")
        self.feature = int(feature)
        self.embed = torch.nn.Linear(self.feature, model, bias=False)
        self.names = OrdinalQuery(spec, k)
        # Noncausal linear attention lets every code coordinate be a learned
        # whole-field measurement without assigning code positions a scale.
        self.update = LinearAttentionLayer(spec, causal=False)
        self.to_feature = torch.nn.Linear(model, self.feature, bias=False)
        self.gate = torch.nn.Parameter(
            torch.tensor(float(gate_initialization))
        )
        self.eps = float(spec.norm.eps)
        torch.nn.init.normal_(
            self.to_feature.weight,
            std=float(spec.init.std),
        )

    def forward(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if coefficients.ndim != 3 or coefficients.shape[-1] != self.feature:
            raise ValueError(
                "lifting input must have shape "
                f"[batch, coefficient, {self.feature}]"
            )
        if ordinals.ndim != 1 or ordinals.numel() != coefficients.shape[1]:
            raise ValueError("Morton ordinals must match the coefficient axis")

        hidden = self.embed(coefficients)
        hidden = hidden * (
            1.0 + torch.tanh(self.names(ordinals)).unsqueeze(0)
        )
        update = self.to_feature(self.update(hidden))

        # The quotient removes an otherwise unconstrained expand/contract
        # gauge. tanh bounds every lifting step while retaining an exact inverse.
        squared_epsilon = self.eps * self.eps
        source_rms = coefficients.float().square().mean(
            dim=(1, 2),
            keepdim=True,
        ).add(squared_epsilon).sqrt().to(coefficients.dtype)
        update_rms = update.float().square().mean(
            dim=(1, 2),
            keepdim=True,
        ).add(squared_epsilon).sqrt().to(update.dtype)
        return torch.tanh(self.gate) * update * source_rms / update_rms


class _ReversibleBlock(torch.nn.Module):
    def __init__(
        self,
        spec,
        k: int,
        *,
        gate_initialization: float,
    ):
        super().__init__()
        feature = int(spec.width.brick)
        if feature % 2:
            raise ValueError(
                "Codex III additive coupling requires an even brick width"
            )
        half = feature // 2
        self.f = _AttentionUpdate(
            spec,
            k,
            half,
            gate_initialization=gate_initialization,
        )
        self.g = _AttentionUpdate(
            spec,
            k,
            half,
            gate_initialization=gate_initialization,
        )

    def forward(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        left, right = coefficients.chunk(2, dim=-1)
        lifted_left = left + self.f(right, ordinals)
        lifted_right = right + self.g(lifted_left, ordinals)
        return torch.cat((lifted_left, lifted_right), dim=-1)

    def inverse(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        lifted_left, lifted_right = coefficients.chunk(2, dim=-1)
        right = lifted_right - self.g(lifted_left, ordinals)
        left = lifted_left - self.f(right, ordinals)
        return torch.cat((left, right), dim=-1)


class ReversibleCoefficientTransform(torch.nn.Module):
    """A learned bijection with an architectural, parallel inverse."""

    def __init__(
        self,
        spec,
        k: int,
        *,
        depth: int,
        gate_initialization: float,
    ):
        super().__init__()
        if depth < 0:
            raise ValueError("reversible transform depth cannot be negative")
        if not 0.0 <= abs(gate_initialization) < 1.0:
            raise ValueError(
                "reversible gate initialization must have magnitude below one"
            )
        self.feature = int(spec.width.brick)
        self.blocks = torch.nn.ModuleList(
            [
                _ReversibleBlock(
                    spec,
                    k,
                    gate_initialization=gate_initialization,
                )
                for _ in range(depth)
            ]
        )

    def forward(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        result = coefficients
        for block in self.blocks:
            result = block(result, ordinals)
        return result

    def inverse(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        result = coefficients
        for block in reversed(self.blocks):
            result = block.inverse(result, ordinals)
        return result
