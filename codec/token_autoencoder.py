from typing import NamedTuple

import torch

from .decoder_token_ae import Decoder
from .encoder_codex_ii import SparseEncoding
from .encoder_token_ae import Encoder
from .rectangular_field import RectangularField


class CodecResult(NamedTuple):
    encoding: SparseEncoding
    reconstruction: torch.Tensor


class TokenAutoencoderCodec(torch.nn.Module):
    """A conventional VQ autoencoder over ragged rectangular fields."""

    def __init__(self, spec, amplitudes: torch.Tensor):
        super().__init__()
        self.analysis = Encoder(
            spec,
            amplitudes,
            trainable_amplitudes=True,
        )
        self.synthesis = Decoder(self.analysis, spec)

    @property
    def quantizer(self):
        return self.analysis.quantizer

    def encode(
        self,
        field: torch.Tensor,
        layout: RectangularField,
        *,
        budget: int,
    ) -> SparseEncoding:
        return self.analysis(field, layout, budget=budget)

    def decode_groups(
        self,
        vectors: torch.Tensor,
        layout: RectangularField,
    ) -> torch.Tensor:
        return self.synthesis.from_vectors(vectors, layout)

    def decode_ids(
        self,
        token_ids: torch.Tensor,
        layout: RectangularField,
    ) -> torch.Tensor:
        return self.synthesis(token_ids, layout)

    def decode_prefixes(
        self,
        vectors: torch.Tensor,
        layout: RectangularField,
        budgets: tuple[int, ...],
    ) -> torch.Tensor:
        return torch.stack(
            [
                self.decode_groups(vectors[:, :budget], layout)
                for budget in budgets
            ]
        )

    def forward(
        self,
        field: torch.Tensor,
        layout: RectangularField,
        *,
        budget: int,
    ) -> CodecResult:
        encoding = self.encode(field, layout, budget=budget)
        return CodecResult(
            encoding=encoding,
            reconstruction=self.decode_groups(
                encoding.passthrough,
                layout,
            ),
        )
