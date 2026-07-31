"""Configured token-rate tasks for packed coefficient documents."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True, slots=True)
class LogUniformTokenRate:
    """A reproducible variable-rate document task in payload-byte units."""

    minimum_tokens_per_document: int
    maximum_payload_bytes_per_document: float
    seed: int

    def maximum_tokens(self, bits_per_token: float) -> int:
        """Convert the configured payload ceiling to public token count."""

        return math.ceil(
            self.maximum_payload_bytes_per_document
            * 8.0
            / bits_per_token
        )

    def sample(
        self,
        maximum_tokens_per_document: int,
        *,
        optimizer_step: int,
        microbatch_index: int,
        data_rank: int,
        documents: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Sample document rates independently on a logarithmic scale."""

        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            self.seed
            + optimizer_step * 1_000_003
            + microbatch_index * 10_007
            + data_rank * 101
        )
        unit_draws = torch.rand(
            documents,
            dtype=torch.float64,
            generator=generator,
        )
        log_minimum = math.log(self.minimum_tokens_per_document)
        log_upper_edge = math.log(maximum_tokens_per_document + 1)
        return torch.floor(
            torch.exp(
                log_minimum
                + unit_draws * (log_upper_edge - log_minimum)
            )
        ).clamp(
            min=self.minimum_tokens_per_document,
            max=maximum_tokens_per_document,
        ).to(
            dtype=torch.int32,
            device=device,
        )


__all__ = ["LogUniformTokenRate"]
