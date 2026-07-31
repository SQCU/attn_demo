"""One-token tied finite-scalar boundary for MPSAE."""

import torch
from torch import nn

from .finite_scalar import (
    FiniteScalarTokenization,
    TiedOrthogonalFiniteScalarQuantizer,
)
from .mpsae_config import MPSAEFiniteScalarConfig


class MPSAEIntercode(nn.Module):
    """Expose packed FSQ through the codec's categorical boundary."""

    def __init__(
        self,
        config: MPSAEFiniteScalarConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.quantizer = TiedOrthogonalFiniteScalarQuantizer(
            config.factors,
            config.levels,
            config.initial_scale,
            device=device,
            dtype=dtype,
        )

    @property
    def vocabulary(self) -> TiedOrthogonalFiniteScalarQuantizer:
        return self.quantizer

    @property
    def vocabulary_size(self) -> int:
        return self.quantizer.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.quantizer.bits_per_token

    def quantize(
        self,
        code_latents: torch.Tensor,
    ) -> FiniteScalarTokenization:
        return self.quantizer(code_latents)

    def quantize_ids(self, code_latents: torch.Tensor) -> torch.Tensor:
        return self.quantizer.quantize_ids(code_latents)

    def quantize_validated_latents_to_ids(
        self,
        code_latents: torch.Tensor,
    ) -> torch.Tensor:
        return self.quantizer.quantize_ids(code_latents)

    def prepare_frozen_serving_factors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.quantizer.prepare_frozen_serving_factors()

    def quantize_validated_latents_to_ids_with_frozen_factors(
        self,
        code_latents: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        return self.quantizer.quantize_ids_with_frozen_factors(
            code_latents,
            factors,
        )

    def validate_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        return token_ids.to(torch.int64)

    def read_tokenization(
        self,
        tokenization: FiniteScalarTokenization,
    ) -> torch.Tensor:
        return tokenization.passthrough

    def lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.quantizer.lookup(token_ids)

    def lookup_validated_ids(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.quantizer.lookup(token_ids)

    def lookup_validated_ids_with_frozen_factors(
        self,
        token_ids: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        return self.quantizer.lookup_with_frozen_factors(
            token_ids,
            factors,
        )

    def forward(
        self,
        code_latents: torch.Tensor,
    ) -> FiniteScalarTokenization:
        return self.quantize(code_latents)


__all__ = ["MPSAEIntercode"]
