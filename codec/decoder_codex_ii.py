import torch

from .encoder_codex_ii import Encoder, ReversibleTransform


class Decoder(torch.nn.Module):
    """Exact lifting inverse and sparse-token synthesis for scheme II."""

    def __init__(self, analysis: Encoder):
        super().__init__()
        if not isinstance(analysis.transform, ReversibleTransform):
            raise TypeError("analysis must be a Codex scheme II encoder")

        # FORCED: both views share one transform and one amplitude geometry.
        # Copying either would make invertibility depend on parameter agreement.
        self.transform = analysis.transform
        self.quantizer = analysis.quantizer
        self.feature = analysis.feature
        self.group = analysis.group
        self.groups_per_brick = analysis.groups_per_brick

    def from_coefficients(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if coefficients.ndim != 3 or coefficients.shape[-1] != self.feature:
            raise ValueError(
                "coefficients must have shape "
                f"[batch, sequence, {self.feature}]"
            )
        if ordinals.ndim != 1 or ordinals.numel() != coefficients.shape[1]:
            raise ValueError("ordinals must be one-dimensional and match the sequence")
        return self.transform.inverse(coefficients, ordinals)

    def from_groups(
        self,
        coded_groups: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if coded_groups.ndim != 3 or coded_groups.shape[-1] != self.group:
            raise ValueError(
                "coded groups must have shape "
                f"[batch, budget, {self.group}]"
            )
        if ordinals.ndim != 1 or ordinals.numel() == 0:
            raise ValueError("ordinals must name a non-empty coefficient sequence")

        total_groups = ordinals.numel() * self.groups_per_brick
        budget = coded_groups.shape[1]
        if budget > total_groups:
            raise ValueError(
                f"coded group count {budget} exceeds capacity {total_groups}"
            )

        tail = coded_groups.new_zeros(
            coded_groups.shape[0],
            total_groups - budget,
            self.group,
        )
        groups = torch.cat((coded_groups, tail), dim=1)
        coefficients = groups.reshape(
            coded_groups.shape[0],
            ordinals.numel(),
            self.groups_per_brick,
            self.group,
        ).reshape(coded_groups.shape[0], ordinals.numel(), self.feature)
        return self.from_coefficients(coefficients, ordinals)

    def forward(
        self,
        ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        return self.from_groups(self.quantizer.synthesis(ids), ordinals)
