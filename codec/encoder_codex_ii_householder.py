import torch

from .householder_basis import HouseholderBasis, progressive_coordinates
from .encoder_codex_ii import (
    FactorizedTokenQuantizer,
    SparseEncoding,
    token_quantizer_from_spec,
)


class Encoder(torch.nn.Module):
    """Codex II with a learned, globally orthogonal coefficient geometry."""

    def __init__(
        self,
        spec,
        amplitudes: torch.Tensor,
        *,
        basis_vectors: torch.Tensor | None,
        basis_scales: torch.Tensor | None,
        trainable_amplitudes: bool,
    ):
        super().__init__()
        self.feature = spec.width.brick
        self.group = spec.codebook.dim
        if self.feature % self.group:
            raise ValueError("code dimension must divide brick width exactly")
        self.groups_per_brick = self.feature // self.group
        self.sequence = spec.field.bricks
        self.dimension = self.sequence * self.feature
        self.rank = min(
            spec.codebook.dim,
            spec.experiment.calibration_views,
        )
        groups = max(int(value) for value in spec.experiment.train_budgets)
        priorities = progressive_coordinates(
            rank=self.rank,
            group=self.group,
            groups=groups,
            dimension=self.dimension,
        )
        if basis_vectors is None:
            basis_vectors = torch.eye(
                self.rank,
                self.dimension,
                dtype=torch.get_default_dtype(),
            )
        if basis_vectors.shape != (self.rank, self.dimension):
            raise ValueError(
                "basis initialization does not match the configured field"
            )

        self.basis = HouseholderBasis(
            self.dimension,
            basis_vectors,
            priorities,
            basis_scales,
            eps=spec.norm.eps,
        )
        self.quantizer = token_quantizer_from_spec(
            spec,
            amplitudes,
            trainable_amplitudes=trainable_amplitudes,
        )

    def coefficients(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        if bricks.ndim != 3 or bricks.shape[1:] != (
            self.sequence,
            self.feature,
        ):
            raise ValueError(
                "bricks must match the configured field sequence and width"
            )
        if ordinals.ndim != 1 or ordinals.numel() != self.sequence:
            raise ValueError("ordinals must name every field brick")
        transformed = self.basis(bricks.flatten(1))
        return transformed.reshape_as(bricks)

    def forward(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> SparseEncoding:
        coefficients = self.coefficients(bricks, ordinals)
        groups = coefficients.reshape(
            coefficients.shape[0],
            self.sequence,
            self.groups_per_brick,
            self.group,
        ).reshape(
            coefficients.shape[0],
            self.sequence * self.groups_per_brick,
            self.group,
        )
        total_groups = groups.shape[1]
        if budget <= 0 or budget > total_groups:
            raise ValueError(f"budget must be between 1 and {total_groups}")

        coded = groups[:, :budget]
        tokenization = self.quantizer(coded)
        return SparseEncoding(
            ids=tokenization.ids,
            quantized=tokenization.quantized,
            passthrough=tokenization.passthrough,
            residual=tokenization.commitment_residual,
            codebook_residual=tokenization.codebook_residual,
            coefficients=coefficients,
            total_groups=total_groups,
            quantized_slices=tokenization.quantized_slices,
            passthrough_slices=tokenization.passthrough_slices,
        )
