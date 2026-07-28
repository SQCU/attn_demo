import torch

from .encoder_codex_ii_householder import Encoder


class Decoder(torch.nn.Module):
    """Exact inverse of the learned Codex II Householder analysis basis."""

    def __init__(self, analysis: Encoder):
        super().__init__()
        if not isinstance(analysis, Encoder):
            raise TypeError("analysis must be a Householder Codex II encoder")
        self.basis = analysis.basis
        self.quantizer = analysis.quantizer
        self.feature = analysis.feature
        self.group = analysis.group
        self.sequence = analysis.sequence
        self.groups_per_brick = analysis.groups_per_brick

    def from_coefficients(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if coefficients.ndim != 3 or coefficients.shape[1:] != (
            self.sequence,
            self.feature,
        ):
            raise ValueError(
                "coefficients must match the configured field shape"
            )
        if ordinals.ndim != 1 or ordinals.numel() != self.sequence:
            raise ValueError("ordinals must name every field brick")
        decoded = self.basis.inverse(coefficients.flatten(1))
        return decoded.reshape_as(coefficients)

    def from_groups(
        self,
        coded_groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if coded_groups.ndim != 3 or coded_groups.shape[-1] != self.group:
            raise ValueError(
                "coded groups must have shape [batch, budget, group]"
            )
        total_groups = self.sequence * self.groups_per_brick
        budget = coded_groups.shape[1]
        if budget > total_groups:
            raise ValueError("coded prefix exceeds the coefficient field")
        tail = coded_groups.new_zeros(
            coded_groups.shape[0],
            total_groups - budget,
            self.group,
        )
        coefficients = torch.cat((coded_groups, tail), dim=1).reshape(
            coded_groups.shape[0],
            self.sequence,
            self.feature,
        )
        return self.from_coefficients(coefficients, ordinals)

    def forward(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.from_groups(self.quantizer.synthesis(ids), ordinals)
