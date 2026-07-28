import torch

from .encoder_token_ae import Encoder
from .rectangular_field import RectangularField


class Decoder(torch.nn.Module):
    """The exact adjoint of token AE field analysis."""

    def __init__(self, analysis: Encoder, spec):
        super().__init__()
        del spec
        if not isinstance(analysis, Encoder):
            raise TypeError("analysis must be the matching token AE encoder")
        self.basis = analysis.basis
        self.quantizer = analysis.quantizer

    def from_vectors(
        self,
        vectors: torch.Tensor,
        layout: RectangularField,
    ) -> torch.Tensor:
        return self.basis.synthesis(vectors, layout)

    def forward(
        self,
        token_ids: torch.Tensor,
        layout: RectangularField,
    ) -> torch.Tensor:
        return self.from_vectors(self.quantizer.synthesis(token_ids), layout)
