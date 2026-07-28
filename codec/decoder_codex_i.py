import torch

from .encoder_codex_i import Encoder, _CausalPredictor


class Decoder(torch.nn.Module):
    """Exact synthesis partner for Codex coding scheme I."""

    def __init__(self, analysis: Encoder):
        super().__init__()
        if not isinstance(analysis.predictor, _CausalPredictor):
            raise TypeError("analysis must be a Codex scheme I encoder")

        # FORCED: analysis and synthesis reference the same predictor. Separate
        # learned predictors would turn invertibility into a training objective
        # instead of an architectural identity.
        self.predictor = analysis.predictor
        self.feature = analysis.feature

    def _check(
        self, innovations: torch.Tensor, ordinals: torch.Tensor
    ) -> None:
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

    def forward(
        self, innovations: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        self._check(innovations, ordinals)
        decoded = []
        cache = None
        shifted = torch.zeros_like(innovations[:, :1])

        for index in range(innovations.shape[1]):
            prediction, cache = self.predictor.step(
                shifted,
                ordinals[index : index + 1],
                cache,
            )
            reconstruction = prediction + innovations[:, index : index + 1]
            decoded.append(reconstruction)
            shifted = reconstruction

        return torch.cat(decoded, dim=1)

    def from_symbols(
        self,
        symbols: torch.Tensor,
        ordinals: torch.Tensor,
        step,
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if dtype is None:
            dtype = next(self.predictor.parameters()).dtype
        reference = symbols.to(dtype=dtype)
        delta = torch.as_tensor(step, dtype=dtype, device=symbols.device)
        # FORCED: a scalar quantization interval must be strictly positive.
        if torch.any(delta <= 0):
            raise ValueError("every scalar quantization step must be positive")
        return self(reference * delta, ordinals)
