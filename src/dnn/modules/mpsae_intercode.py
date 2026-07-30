"""One-token categorical VQ boundary for MPSAE."""

import torch
from torch import nn

from .mpsae_config import MPSAEVocabularyConfig
from .sparse_vq import (
    CodexIIITokenization,
    CodexIIITokenizer,
    CodexIIIVocabulary,
)


class MPSAEIntercode(nn.Module):
    """The accepted hard-identity sparse vocabulary without a field conditioner."""

    def __init__(
        self,
        code_dim: int,
        config: MPSAEVocabularyConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        vocabulary = CodexIIIVocabulary(
            dimension=code_dim,
            max_components=config.max_components,
            amplitudes=torch.tensor(
                config.amplitudes,
                dtype=dtype,
            ),
            trainable_amplitudes=True,
            maximum_amplitude=config.maximum_amplitude,
        )
        self.tokenizer = CodexIIITokenizer(
            vocabulary,
            temperature=config.temperature,
            router_strength=config.router_strength,
            eps=config.eps,
        )
        self.to(device=device, dtype=dtype)

    @property
    def vocabulary(self) -> CodexIIIVocabulary:
        return self.tokenizer.vocabulary

    @property
    def vocabulary_size(self) -> int:
        return self.vocabulary.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.vocabulary.bits_per_token

    def quantize(self, code_latents: torch.Tensor) -> CodexIIITokenization:
        return self.tokenizer(code_latents)

    def quantize_ids(self, code_latents: torch.Tensor) -> torch.Tensor:
        """Return only categorical IDs from externally supplied code latents."""

        return self.tokenizer.inference_ids(code_latents)

    def quantize_validated_latents_to_ids(
        self,
        code_latents: torch.Tensor,
    ) -> torch.Tensor:
        """Select IDs from construction-owned encoder latents."""

        return self.tokenizer.inference_ids_from_validated_vectors(
            code_latents
        )

    def prepare_frozen_serving_factors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare exact graph operands after serving weights are final."""

        return self.vocabulary.prepare_frozen_serving_factors()

    def quantize_validated_latents_to_ids_with_frozen_factors(
        self,
        code_latents: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Select IDs without entering the eager factor cache."""

        return self.tokenizer.inference_ids_from_validated_vectors_and_factors(
            code_latents,
            factors,
        )

    def validate_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Validate one external categorical stream before serving lookup."""

        return self.vocabulary.validate_ids(token_ids)

    def lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.vocabulary.embedding(token_ids)

    def lookup_validated_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Lookup a stream that already passed categorical ingress validation."""

        return self.vocabulary.embedding_from_validated_ids(token_ids)

    def lookup_validated_ids_with_frozen_factors(
        self,
        token_ids: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Lookup validated IDs without entering the eager factor cache."""

        return self.vocabulary.embedding_from_validated_ids_and_frozen_factors(
            token_ids,
            factors,
        )

    def forward(
        self,
        code_latents: torch.Tensor,
    ) -> CodexIIITokenization:
        return self.quantize(code_latents)


__all__ = ["MPSAEIntercode"]
