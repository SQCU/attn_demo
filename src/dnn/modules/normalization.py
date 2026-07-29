"""Normalization primitives without modality or layout assumptions."""

from __future__ import annotations

import math

import torch


class RMSPostNorm(torch.nn.Module):
    """RMS-normalize a completed update along its final vector dimension.

    The module is intentionally ignorant of residual layout and sequence
    meaning. Callers compose the update they want and apply this module after
    that composition. Moments use fp32 for low-precision inputs and retain
    fp64 when the input is fp64.
    """

    def __init__(
        self,
        width: int,
        *,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if width <= 0:
            raise ValueError("RMS post-normalization width must be positive")
        if eps <= 0.0:
            raise ValueError("RMS post-normalization epsilon must be positive")
        self.width = int(width)
        self.eps = float(eps)
        if elementwise_affine:
            self.weight = torch.nn.Parameter(torch.ones(self.width))
        else:
            self.register_parameter("weight", None)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(values):
            raise TypeError("RMS post-normalization requires floating values")
        if values.ndim == 0 or values.shape[-1] != self.width:
            raise ValueError(
                f"RMS post-normalization expects final width {self.width}"
            )
        moment_dtype = (
            torch.float64
            if values.dtype == torch.float64
            else torch.float32
        )
        working = values.to(dtype=moment_dtype)
        inverse_rms = torch.rsqrt(
            working.square().mean(dim=-1, keepdim=True) + self.eps
        )
        normalized = values * inverse_rms.to(dtype=values.dtype)
        if self.weight is not None:
            normalized = normalized * self.weight.to(dtype=values.dtype)
        return normalized


class CausalSourceRelativeRMSGate(torch.nn.Module):
    """Bound one causal learned update in the prefix-RMS units of its source.

    A small output-projection initialization does not make a residual update
    small when an upstream normalization has already removed the source
    magnitude.  This operator instead gives the update an explicit relative
    scale:

    ``tanh(gate) * update_i * prefix_rms(source)_i / prefix_rms(update)_i``.

    The quotient removes the update network's otherwise unconstrained global
    scale gauge.  The scalar gate retains isotropic coefficient units and can
    initialize an additive coupling at exact identity (zero) or at a
    source-relative near-identity (small nonzero).

    Prefix moments are the causal analogue of the successful reference's
    whole-sequence RMS quotient.  The last position is numerically the same
    sequence-and-feature RMS statistic, while every earlier position uses only
    itself and preceding positions.  This preserves strict serialization
    causality and still lets a nonempty prefix drive learned completion into a
    zero-filled suffix.
    """

    def __init__(
        self,
        *,
        gate_initialization: float,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not math.isfinite(gate_initialization):
            raise ValueError(
                "source-relative RMS gate initialization must be finite"
            )
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("source-relative RMS epsilon must be positive")
        self.gate = torch.nn.Parameter(
            torch.tensor(float(gate_initialization))
        )
        self.gate_initialization = float(gate_initialization)
        self.eps = float(eps)

    def _prefix_rms(self, values: torch.Tensor) -> torch.Tensor:
        moment_dtype = (
            torch.float64
            if values.dtype == torch.float64
            else torch.float32
        )
        working = values.to(dtype=moment_dtype)
        per_position_square = working.square().mean(
            dim=-1,
            keepdim=True,
        )
        sequence = values.shape[-2]
        counts = torch.arange(
            1,
            sequence + 1,
            dtype=moment_dtype,
            device=values.device,
        ).reshape((1,) * (values.ndim - 2) + (sequence, 1))
        return (
            per_position_square.cumsum(dim=-2)
            .div(counts)
            .add(self.eps * self.eps)
            .sqrt()
        )

    def forward(
        self,
        source: torch.Tensor,
        update: torch.Tensor,
    ) -> torch.Tensor:
        if source.shape != update.shape:
            raise ValueError(
                "source-relative RMS gate requires equal source/update shapes"
            )
        if source.ndim < 2:
            raise ValueError(
                "source-relative RMS gate requires sequence and feature axes"
            )
        if not torch.is_floating_point(source) or not torch.is_floating_point(
            update
        ):
            raise TypeError(
                "source-relative RMS gate requires floating source and update"
            )
        if source.dtype != update.dtype:
            raise TypeError(
                "source-relative RMS gate requires matching source/update dtypes"
            )
        source_rms = self._prefix_rms(source)
        update_rms = self._prefix_rms(update)
        scale = (
            torch.tanh(self.gate.to(dtype=source_rms.dtype))
            * source_rms
            / update_rms
        )
        return (
            update.to(dtype=scale.dtype) * scale
        ).to(dtype=update.dtype)

    def extra_repr(self) -> str:
        return (
            f"gate_initialization={self.gate_initialization:g}, "
            f"eps={self.eps:g}, reduction=causal_prefix_sequence_and_feature"
        )
