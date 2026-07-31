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
        self.slice_readouts = nn.Parameter(
            torch.eye(
                code_dim,
                device=device,
                dtype=dtype,
            ).expand(
                config.max_components,
                -1,
                -1,
            ).clone()
        )
        self.to(device=device, dtype=dtype)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Lift legacy summed-readout checkpoints into the identity subcase."""

        readouts = prefix + "slice_readouts"
        if readouts not in state_dict:
            state_dict[readouts] = self.slice_readouts.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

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

    def read_private_slices(self, slices: torch.Tensor) -> torch.Tensor:
        r"""Apply the decoder's independent readout to every private VQ slice.

        One public categorical token retains its private factorization through
        the decoder embedding boundary:

            t
            -> (q_{t,1}, q_{t,2}, q_{t,3}, q_{t,4})
            -> sum_s R_s q_{t,s}
            -> decoder

        The q slices are not additional public tokens. Summing them before the
        learned R_s maps would erase their slot identity and reduce the
        factorized vocabulary to the legacy shared-readout subcase.
        """

        return torch.einsum(
            "...sd,sde->...se",
            slices,
            self.slice_readouts,
        ).sum(dim=-2)

    def read_tokenization(
        self,
        tokenization: CodexIIITokenization,
    ) -> torch.Tensor:
        """Read the differentiable hard slices selected during encoding."""

        return self.read_private_slices(
            tokenization.passthrough_slices
        )

    def lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.read_private_slices(
            self.vocabulary.embedding_slices(token_ids)
        )

    def lookup_validated_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Lookup a stream that already passed categorical ingress validation."""

        return self.read_private_slices(
            self.vocabulary.embedding_slices_from_validated_ids(token_ids)
        )

    def lookup_validated_ids_with_frozen_factors(
        self,
        token_ids: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Lookup validated IDs without entering the eager factor cache."""

        return self.read_private_slices(
            self.vocabulary.embedding_slices_from_validated_ids_and_tables(
                token_ids,
                factors[0],
            )
        )

    def forward(
        self,
        code_latents: torch.Tensor,
    ) -> CodexIIITokenization:
        return self.quantize(code_latents)


__all__ = ["MPSAEIntercode"]
