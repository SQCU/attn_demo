"""Optional document-conditional rate selection for epsilon-ZTC RVQ programs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class EpsilonZTCRVQRateConfig:
    """Configuration for one independently ablatable RVQ rate operation."""

    kind: str
    minimum_stage_count: int
    maximum_relative_residual: float
    normalization_floor: float


class EpsilonZTCRVQRateSelector(nn.Module):
    """Select a prefix length from RVQ content, never from image geometry.

    ``document_latents`` and ``selected_codes`` are the ordinary operands of
    the learned residual quantizer.  No scale count, field-row count, Morton
    coordinate, or image extent enters this operation.  A shallow irregular
    field may consequently receive a long program while a deep regular field
    receives a short one.

    Prefix dropout, not this selector, trains early RVQ codes to carry useful
    coarse programs.  This operation only selects the shortest learned prefix
    meeting a configured residual tolerance at inference.

    The ``fixed`` selection is intentionally the identity operation on the
    caller's configured maximum.  It allows insertion of this module to be
    compared directly with the trusted RVQ path before enabling adaptive rate.
    """

    def __init__(self, config: EpsilonZTCRVQRateConfig) -> None:
        super().__init__()
        self.config = config

    def forward(
        self,
        document_latents: torch.Tensor,
        selected_codes: torch.Tensor,
        maximum_stage_counts: torch.Tensor,
    ) -> torch.Tensor:
        maximum = maximum_stage_counts.to(torch.int32)
        if self.config.kind == "fixed":
            return maximum
        if self.config.kind != "residual_threshold":
            raise ValueError(
                f"unknown epsilon-ZTC RVQ rate selector {self.config.kind!r}"
            )

        prefix_reconstruction = selected_codes.cumsum(dim=1)
        residual_energy = (
            document_latents[:, None] - prefix_reconstruction
        ).square().mean(dim=-1)
        source_energy = document_latents.square().mean(dim=-1).clamp_min(
            self.config.normalization_floor
        )
        relative_residual = residual_energy / source_energy[:, None]
        stage_numbers = torch.arange(
            1,
            selected_codes.shape[1] + 1,
            dtype=torch.int32,
            device=selected_codes.device,
        )[None]
        eligible = (
            relative_residual.le(self.config.maximum_relative_residual)
            & stage_numbers.ge(self.config.minimum_stage_count)
            & stage_numbers.le(maximum[:, None])
        )
        sentinel = maximum[:, None] + 1
        selected = torch.where(eligible, stage_numbers, sentinel).amin(dim=1)
        minimum = torch.minimum(
            maximum,
            maximum.new_full(maximum.shape, self.config.minimum_stage_count),
        )
        return torch.minimum(selected, maximum).maximum(minimum)


def epsilon_ztc_rvq_rate_selector(
    config: EpsilonZTCRVQRateConfig | None,
) -> EpsilonZTCRVQRateSelector | None:
    """Construct the selected ablation without changing the base RVQ path."""

    return None if config is None else EpsilonZTCRVQRateSelector(config)


__all__ = [
    "EpsilonZTCRVQRateConfig",
    "EpsilonZTCRVQRateSelector",
    "epsilon_ztc_rvq_rate_selector",
]
