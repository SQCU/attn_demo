import torch

from .encoder_codex_ii import SparseEncoding, token_quantizer_from_spec
from .rectangular_field import RectangularField
from .tied_field_basis import TiedCoordinateBasis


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
            quantized_slices=tokenization.quantized_slices,
            passthrough_slices=tokenization.passthrough_slices,
        )
