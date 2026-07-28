"""Codex III synthesis: VQ vectors -> Morton-ordered coefficients'.

The decoder embedding is exactly the vector named by each scalar VQ token.
This module pads an omitted code suffix with the neutral zero vector, restores
the coefficient tensor shape, and applies the algebraic inverse of the
encoder's shared reversible transform.
"""

import torch

from .encoder_codex_iii import Encoder


class Decoder(torch.nn.Module):
    """Exact continuous synthesis partner for the Codex III encoder."""

    def __init__(self, analysis: Encoder):
        super().__init__()
        if not isinstance(analysis, Encoder):
            raise TypeError("Codex III decoder requires its paired encoder")
        # This reference is intentional parameter tying. There is one learned
        # coordinate map, not separately drifting analysis/synthesis copies.
        self.transform = analysis.transform
        self.feature = analysis.feature
        self.dimension = analysis.dimension
        self.vectors_per_coefficient = analysis.vectors_per_coefficient
        self.maximum_codes = analysis.maximum_codes

    @staticmethod
    def _validate_ordinals(
        ordinals: torch.Tensor,
        sequence: int,
    ) -> None:
        Encoder._validate_ordinals(ordinals, sequence)

    def total_codes(self, coefficient_count: int) -> int:
        if coefficient_count <= 0:
            raise ValueError("coefficient count must be positive")
        return coefficient_count * self.vectors_per_coefficient

    def _validate_vectors(
        self,
        vectors: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> int:
        if vectors.ndim != 3 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "decoder vectors must have shape "
                f"[documents, codes, {self.dimension}]"
            )
        sequence = int(ordinals.numel())
        self._validate_ordinals(ordinals, sequence)
        capacity = self.total_codes(sequence)
        if vectors.shape[1] <= 0 or vectors.shape[1] > capacity:
            raise ValueError(
                "supplied code prefix lies outside this coefficient field"
            )
        if vectors.shape[1] > self.maximum_codes:
            raise ValueError("supplied code prefix exceeds configured capacity")
        return capacity

    def from_full_vectors(
        self,
        vectors: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        """Invert an untruncated continuous vector serialization exactly."""
        if vectors.ndim != 3 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "full decoder vectors must have shape "
                f"[documents, codes, {self.dimension}]"
            )
        sequence = int(ordinals.numel())
        self._validate_ordinals(ordinals, sequence)
        expected = self.total_codes(sequence)
        if vectors.shape[1] != expected:
            raise ValueError(
                f"exact synthesis requires all {expected} continuous vectors"
            )
        analyzed = vectors.reshape(
            vectors.shape[0],
            sequence,
            self.feature,
        )
        return self.transform.inverse(analyzed, ordinals)

    def forward(
        self,
        vectors: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        """Decode one supplied code prefix to Morton-ordered coefficients'."""
        capacity = self._validate_vectors(vectors, ordinals)
        tail = vectors.new_zeros(
            vectors.shape[0],
            capacity - vectors.shape[1],
            self.dimension,
        )
        return self.from_full_vectors(
            torch.cat((vectors, tail), dim=1),
            ordinals,
        )

    def prefixes(
        self,
        vectors: torch.Tensor,
        ordinals: torch.Tensor,
        budgets: tuple[int, ...],
    ) -> torch.Tensor:
        """Decode selected prefixes in one batched inverse pass.

        Returns ``[prefix, document, Morton coefficient, feature]``.
        """
        capacity = self._validate_vectors(vectors, ordinals)
        if not budgets:
            raise ValueError("at least one decode budget is required")
        if tuple(sorted(set(budgets))) != budgets:
            raise ValueError("decode budgets must be unique and increasing")
        if any(budget <= 0 or budget > vectors.shape[1] for budget in budgets):
            raise ValueError("a decode budget lies outside the supplied prefix")

        tail = vectors.new_zeros(
            vectors.shape[0],
            capacity - vectors.shape[1],
            self.dimension,
        )
        complete = torch.cat((vectors, tail), dim=1)
        positions = torch.arange(capacity, device=vectors.device)
        prefix_mask = positions.unsqueeze(0) < torch.tensor(
            budgets,
            dtype=positions.dtype,
            device=positions.device,
        ).unsqueeze(1)
        selected = (
            complete.unsqueeze(0)
            * prefix_mask[:, None, :, None].to(complete.dtype)
        )
        prefix_count, documents = selected.shape[:2]
        decoded = self.from_full_vectors(
            selected.reshape(
                prefix_count * documents,
                capacity,
                self.dimension,
            ),
            ordinals,
        )
        return decoded.reshape(
            prefix_count,
            documents,
            ordinals.numel(),
            self.feature,
        )
