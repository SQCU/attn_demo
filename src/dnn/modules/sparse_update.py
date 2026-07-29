"""A generic sparse sequence update for reversible coupling layers.

The update is an ordinary Torch composition:

    input projection
    -> routed sparse dot-product attention -> residual -> RMS post-norm
    -> routed sparse expert FFN            -> residual -> RMS post-norm
    -> output projection -> bounded source-relative RMS gate

It contains no field-layout or serialization features.  Used inside an
additive coupling, the same update is evaluated by analysis and synthesis, so
its complexity does not weaken the exact algebraic inverse.  The final gate
also keeps that inverse near identity in the physical units of its source.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from .normalization import CausalSourceRelativeRMSGate, RMSPostNorm
from .reversible import UpdateOutput
from .sparse_attention import LearnedRoutedSparseAttention
from .sparse_ffn import LearnedSparseExpertFFN


def _named_scalar_losses(
    prefix: str,
    auxiliary: Any,
) -> dict[str, torch.Tensor]:
    if not hasattr(auxiliary, "_asdict"):
        raise TypeError("sparse updater diagnostics must be a NamedTuple")
    losses: dict[str, torch.Tensor] = {}
    for name, value in auxiliary._asdict().items():
        if not name.endswith("_loss"):
            continue
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise TypeError(
                f"sparse updater diagnostic {name!r} must be a scalar tensor"
            )
        losses[f"{prefix}.{name}"] = value
    return losses


class RoutedSparseSequenceUpdate(torch.nn.Module):
    """Project, mix with learned sparse modules, and project back.

    Attention applies RMS pre-normalization to its QKV and routing inputs.  A
    completed-residual RMS post-normalization after attention and after the
    FFN keeps the routed hidden computation in controlled units.  These
    internal normalizers do not define the coefficient update magnitude.

    The projected update is instead normalized once, relative to the source
    field, and multiplied by a bounded scalar gate.  A zero gate is literal
    identity; a small nonzero gate preserves gradients into every sparse
    module while making "small" mean a fraction of source RMS rather than an
    absolute activation scale.
    """

    def __init__(
        self,
        input_width: int,
        model_width: int,
        attention: LearnedRoutedSparseAttention,
        feed_forward: LearnedSparseExpertFFN,
        *,
        norm_eps: float,
        projection_bias: bool,
        input_initialization_std: float,
        output_initialization_std: float,
        gate_initialization: float,
        maximum_update_fraction: float,
    ) -> None:
        super().__init__()
        if input_width <= 0 or model_width <= 0:
            raise ValueError("sparse update widths must be positive")
        if not isinstance(attention, LearnedRoutedSparseAttention):
            raise TypeError(
                "sparse update attention must be LearnedRoutedSparseAttention"
            )
        if not isinstance(feed_forward, LearnedSparseExpertFFN):
            raise TypeError(
                "sparse update feed-forward must be LearnedSparseExpertFFN"
            )
        if attention.model != model_width:
            raise ValueError("attention width does not match sparse update model")
        if feed_forward.model != model_width:
            raise ValueError("FFN width does not match sparse update model")
        if not math.isfinite(norm_eps) or norm_eps <= 0.0:
            raise ValueError("sparse update norm epsilon must be positive")
        for name, value in (
            ("input_initialization_std", input_initialization_std),
            ("output_initialization_std", output_initialization_std),
            ("gate_initialization", gate_initialization),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if input_initialization_std <= 0.0 or output_initialization_std <= 0.0:
            raise ValueError(
                "sparse update projection initialization scales "
                "must be positive"
            )

        self.input_projection = torch.nn.Linear(
            int(input_width),
            int(model_width),
            bias=projection_bias,
        )
        self.attention = attention
        self.attention_postnorm = RMSPostNorm(
            int(model_width),
            eps=float(norm_eps),
        )
        self.feed_forward = feed_forward
        self.feed_forward_postnorm = RMSPostNorm(
            int(model_width),
            eps=float(norm_eps),
        )
        self.output_projection = torch.nn.Linear(
            int(model_width),
            int(input_width),
            bias=projection_bias,
        )
        self.relative_output = CausalSourceRelativeRMSGate(
            gate_initialization=float(gate_initialization),
            maximum_update_fraction=float(maximum_update_fraction),
            eps=float(norm_eps),
        )
        self.input_width = int(input_width)
        self.model_width = int(model_width)
        self.reset_projection_parameters(
            input_initialization_std=float(input_initialization_std),
            output_initialization_std=float(output_initialization_std),
        )

    def reset_projection_parameters(
        self,
        *,
        input_initialization_std: float,
        output_initialization_std: float,
    ) -> None:
        torch.nn.init.normal_(
            self.input_projection.weight,
            std=input_initialization_std,
        )
        torch.nn.init.normal_(
            self.output_projection.weight,
            std=output_initialization_std,
        )
        if self.input_projection.bias is not None:
            torch.nn.init.zeros_(self.input_projection.bias)
        if self.output_projection.bias is not None:
            torch.nn.init.zeros_(self.output_projection.bias)

    def _forward(
        self,
        values: torch.Tensor,
        *,
        collect_auxiliary_losses: bool,
    ) -> UpdateOutput:
        if values.ndim < 2 or values.shape[-1] != self.input_width:
            raise ValueError(
                "sparse update input must have a sequence axis and final "
                f"width {self.input_width}"
            )
        hidden = self.input_projection(values)
        losses: dict[str, torch.Tensor] = {}

        if collect_auxiliary_losses:
            attention_update, attention_aux = self.attention.forward_with_aux(
                hidden
            )
            losses.update(
                _named_scalar_losses("attention", attention_aux)
            )
        else:
            attention_update = self.attention(hidden)
        hidden = self.attention_postnorm(hidden + attention_update)

        if collect_auxiliary_losses:
            feed_forward_update, feed_forward_aux = (
                self.feed_forward.forward_with_aux(hidden)
            )
            losses.update(
                _named_scalar_losses("feed_forward", feed_forward_aux)
            )
        else:
            feed_forward_update = self.feed_forward(hidden)
        hidden = self.feed_forward_postnorm(
            hidden + feed_forward_update
        )
        raw_update = self.output_projection(hidden).to(
            dtype=values.dtype
        )
        update = self.relative_output(values, raw_update)
        return UpdateOutput(update, losses)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self._forward(
            values,
            collect_auxiliary_losses=False,
        ).values

    def forward_with_aux(self, values: torch.Tensor) -> UpdateOutput:
        return self._forward(
            values,
            collect_auxiliary_losses=True,
        )
