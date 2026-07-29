import torch

from src.dnn.modules import TiedCoordinateBasis

from .encoder_codex_ii import SparseEncoding, token_quantizer_from_spec
from .rectangular_field import RectangularField


class Encoder(torch.nn.Module):
    """Tied field analysis -> continuous vectors -> scalar VQ tokens."""

    def __init__(
        self,
        spec,
        amplitudes: torch.Tensor,
        *,
        trainable_amplitudes: bool,
    ):
        super().__init__()
        self.tokens = int(spec.codebook.tokens)
        self.basis = TiedCoordinateBasis(spec)
        self.quantizer = token_quantizer_from_spec(
            spec,
            amplitudes,
            trainable_amplitudes=trainable_amplitudes,
        )

    def vectors(
        self,
        field: torch.Tensor,
        layout: RectangularField,
        *,
        budget: int,
    ) -> torch.Tensor:
        return self.basis.analysis(field, layout, budget=budget)

    def forward(
        self,
        field: torch.Tensor,
        layout: RectangularField,
        *,
        budget: int,
    ) -> SparseEncoding:
        vectors = self.vectors(field, layout, budget=budget)
        tokenization = self.quantizer(vectors)
        return SparseEncoding(
            ids=tokenization.ids,
            quantized=tokenization.quantized,
            passthrough=tokenization.passthrough,
            residual=tokenization.commitment_residual,
            codebook_residual=tokenization.codebook_residual,
            coefficients=vectors,
            total_groups=self.tokens,
            # The tied synthesis consumes the single summed embedding vector.
            # Private vocabulary slices are an implementation factorization,
            # not a second decoder interface or public token axis.
            quantized_slices=None,
            passthrough_slices=None,
            active_components=getattr(
                tokenization,
                "active_components",
                None,
            ),
        )
