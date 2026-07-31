"""Rate-conditioned coefficient-support probability for MPSAE."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


class EpsilonSupportPrediction(NamedTuple):
    """One monotone survival field over packed coefficient rows."""

    logits: torch.Tensor
    log_epsilon: torch.Tensor
    log_magnitude_location: torch.Tensor
    log_magnitude_precision: torch.Tensor


class MPSAESupportPredictions(NamedTuple):
    """Encoder-oracle and token-conditioned decoder support fields."""

    encoder: EpsilonSupportPrediction
    decoder: EpsilonSupportPrediction


class EpsilonConditionalSupportHead(nn.Module):
    """Predict a monotone coefficient-magnitude survival distribution.

    Every packed state predicts a logistic distribution over the logarithm of
    its coefficient brick's document-RMS-normalized maximum magnitude. Token
    rate and coefficient-document length are observed conditioning variables.
    Evaluating the same distribution at configured epsilon values guarantees
    a nonincreasing live probability as epsilon increases.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        epsilon_values: tuple[float, ...],
        *,
        minimum_precision: float,
        bias: bool,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.state_projection = nn.Linear(
            input_dim,
            hidden_dim,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.rate_projection = nn.Linear(
            2,
            hidden_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.distribution_projection = nn.Linear(
            hidden_dim,
            2,
            bias=True,
            device=device,
            dtype=dtype,
        )
        self.register_buffer(
            "log_epsilon",
            torch.tensor(
                epsilon_values,
                dtype=torch.float32,
                device=device,
            ).log(),
            persistent=False,
        )
        self.minimum_precision = float(minimum_precision)

    @staticmethod
    def _row_rate_features(
        document_offsets: torch.Tensor,
        content_token_counts: torch.Tensor,
        output_size: int,
    ) -> torch.Tensor:
        coefficient_counts = document_offsets.diff()
        document_ids = torch.repeat_interleave(
            torch.arange(
                coefficient_counts.shape[0],
                dtype=torch.int64,
                device=document_offsets.device,
            ),
            coefficient_counts,
            output_size=output_size,
        )
        document_features = torch.stack(
            (
                content_token_counts.to(torch.float32).add(1).log2(),
                coefficient_counts.to(torch.float32).add(1).log2(),
            ),
            dim=-1,
        )
        return document_features.index_select(0, document_ids)

    def forward(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        content_token_counts: torch.Tensor,
    ) -> EpsilonSupportPrediction:
        rate_features = self._row_rate_features(
            document_offsets,
            content_token_counts,
            states.shape[0],
        )
        hidden = F.silu(
            self.state_projection(states)
            + self.rate_projection(
                rate_features.to(dtype=states.dtype)
            )
        )
        parameters = self.distribution_projection(hidden).float()
        location = parameters[:, 0]
        precision = (
            F.softplus(parameters[:, 1])
            + self.minimum_precision
        )
        logits = (
            location[:, None]
            - self.log_epsilon[None, :]
        ) * precision[:, None]
        return EpsilonSupportPrediction(
            logits=logits,
            log_epsilon=self.log_epsilon,
            log_magnitude_location=location,
            log_magnitude_precision=precision,
        )


__all__ = [
    "EpsilonConditionalSupportHead",
    "EpsilonSupportPrediction",
    "MPSAESupportPredictions",
]
