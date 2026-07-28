import torch

from .encoder_codex_i_scan import Encoder


class Decoder(torch.nn.Module):
    """Exact synthesis partner for parallel-scan Codex I."""

    def __init__(self, analysis: Encoder):
        super().__init__()
        if not isinstance(analysis, Encoder):
            raise TypeError("analysis must be a parallel-scan Codex I encoder")
        # Both views share the same temporal lifting and pointwise mixer.
        self.temporal = analysis.temporal
        self.mixer = analysis.mixer
        self.feature = analysis.feature

    def forward(
        self,
        innovations: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if innovations.ndim != 3:
            raise ValueError("innovations must have shape [batch, sequence, feature]")
        if innovations.shape[1] == 0:
            raise ValueError("the causal sequence cannot be empty")
        if innovations.shape[-1] != self.feature:
            raise ValueError(
                f"expected innovation width {self.feature}, "
                f"got {innovations.shape[-1]}"
            )
        if ordinals.ndim != 1 or ordinals.numel() != innovations.shape[1]:
            raise ValueError("ordinals must be one-dimensional and match the sequence")

        unmixed = self.mixer.inverse(innovations)
        return self.temporal.synthesis(unmixed, ordinals)
