"""Identity-exact learned changes of vector coordinates.

The successful Morton codec begins with an axis-aligned additive vocabulary.
Learning a dense matrix directly from that point gives the optimizer an
immediate scale/shear gauge and changes both code selection and decoder
readout on the first update.  This module instead parameterizes one shared
orthogonal map per private embedding slice:

    A_s = 1/2 tanh(g_s) (D_s - D_s^T)
    Q_s = (I - A_s)^-1 (I + A_s)

``Q_s`` is exactly identity when ``g_s`` is zero and remains orthogonal for
every finite parameter value.  The nonzero direction ``D_s`` gives each gate
a live gradient at initialization; gradients reach the directions after a
gate opens.  The construction is modality-free and carries no field-order,
image, frequency, or patch semantics.
"""

from __future__ import annotations

import math

import torch


class IdentityGatedOrthogonalFrames(torch.nn.Module):
    """A bank of learned orthogonal matrices initialized at exact identity."""

    def __init__(
        self,
        count: int,
        width: int,
        *,
        learnable: bool,
        initialization_seed: int,
    ) -> None:
        super().__init__()
        if count <= 0 or width <= 0:
            raise ValueError("orthogonal frame count and width must be positive")
        if initialization_seed < 0:
            raise ValueError("orthogonal frame initialization seed cannot be negative")

        self.count = int(count)
        self.width = int(width)
        self.learnable = bool(learnable)
        self.initialization_seed = int(initialization_seed)

        if self.learnable:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.initialization_seed)
            directions = torch.empty(
                self.count,
                self.width,
                self.width,
                dtype=torch.get_default_dtype(),
            )
            torch.nn.init.normal_(
                directions,
                mean=0.0,
                std=1.0 / math.sqrt(self.width),
                generator=generator,
            )
            self.directions = torch.nn.Parameter(directions)
            self.gates = torch.nn.Parameter(
                torch.zeros(self.count, dtype=directions.dtype)
            )
        else:
            self.register_parameter("directions", None)
            self.register_parameter("gates", None)

    def matrices(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Return ``[count, width, width]`` exactly orthogonal row maps."""
        if self.directions is None:
            resolved_dtype = (
                torch.get_default_dtype() if dtype is None else dtype
            )
            return torch.eye(
                self.width,
                dtype=resolved_dtype,
                device=device,
            ).expand(self.count, -1, -1)

        working = self.directions.float()
        gate = torch.tanh(self.gates.float()).reshape(self.count, 1, 1)
        skew = 0.5 * gate * (
            working - working.transpose(-1, -2)
        )
        identity = torch.eye(
            self.width,
            dtype=working.dtype,
            device=working.device,
        ).expand(self.count, -1, -1)
        frames = torch.linalg.solve(identity - skew, identity + skew)
        return frames.to(
            dtype=self.directions.dtype if dtype is None else dtype,
            device=self.directions.device if device is None else device,
        )

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        """Apply every frame to one shared ``[..., width]`` vector table."""
        if vectors.shape[-1] != self.width:
            raise ValueError(
                f"orthogonal frame input must end in width {self.width}"
            )
        frames = self.matrices(
            dtype=vectors.dtype,
            device=vectors.device,
        )
        return torch.einsum("...d,sde->s...e", vectors, frames)

    def extra_repr(self) -> str:
        return (
            f"count={self.count}, width={self.width}, "
            f"learnable={self.learnable}, identity_initialized=True"
        )
