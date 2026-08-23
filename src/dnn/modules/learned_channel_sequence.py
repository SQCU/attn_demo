"""C-independent learned codes for compact cell-major channel lanes."""

import torch
from torch import nn
from torch.nn import functional as F


class LearnedChannelSequence(nn.Module):
    """Unroll one learned coarse/detail lane code sequence without C-shaped state."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.seeds = nn.Parameter(
            torch.randn(2, hidden_dim, device=device, dtype=dtype)
            * hidden_dim**-0.5
        )
        self.transition = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, lane_capacity: int) -> torch.Tensor:
        """Generate shared recurrent codes for a high-water lane arena."""

        state = self.seeds
        codes = []
        for _ in range(lane_capacity):
            codes.append(state)
            state = F.gelu(self.transition(state))
        return torch.stack(codes, dim=1)

    def interact(
        self,
        projected: torch.Tensor,
        codes: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the learned non-linear lane interaction before reduction/output."""

        return F.gelu(projected + codes)


__all__ = ["LearnedChannelSequence"]
