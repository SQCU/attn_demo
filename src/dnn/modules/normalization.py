"""Normalization primitives without modality or layout assumptions."""

from __future__ import annotations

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
