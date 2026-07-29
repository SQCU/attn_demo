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

    def lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.vocabulary.embedding(token_ids)

    def forward(
        self,
        code_latents: torch.Tensor,
    ) -> CodexIIITokenization:
        return self.quantize(code_latents)


__all__ = ["MPSAEIntercode"]
