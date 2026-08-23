"""C-independent learned codes for compact cell-major channel lanes."""

import torch
from torch import nn
from torch.nn import functional as F


class LearnedChannelSequence(nn.Module):
    """Generate coarse/detail lane codes with one C-independent recurrence."""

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
        self.transition = nn.GRU(
            hidden_dim,
            hidden_dim,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, channel_capacity: int) -> torch.Tensor:
        """Generate shared recurrent codes for physical channel capacity."""

        inputs = self.seeds.new_zeros(channel_capacity, 2, self.seeds.shape[1])
        codes, _ = self.transition(inputs, self.seeds.unsqueeze(0))
        return codes.transpose(0, 1)

    def interact(
        self,
        projected: torch.Tensor,
        codes: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the learned non-linear lane interaction before reduction/output."""

        return F.gelu(projected + codes)


__all__ = ["LearnedChannelSequence"]
