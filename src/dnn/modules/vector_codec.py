"""Modality-free composition of a reversible map and a vector bottleneck.

These classes contain only the data flow shared by any progressively
serialized field:

    ordered field vectors -> reversible coordinates -> vector prefix
    vector prefix -> zero suffix -> reversible coordinates' -> field vectors'

The ordering itself is supplied by the caller.  No image layout, patching,
frequency basis, or token-ID semantics are introduced here.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .reversible import ReversibleCouplingOutput, ReversibleModule
from .vector_io import PrefixZeroUnpack, VectorPack, VectorPrefix


class VectorAnalysisOutput(NamedTuple):
    """A selected vector prefix and optional learned-routing losses."""

    vectors: torch.Tensor
    auxiliary_losses: dict[str, torch.Tensor]


class ReversibleVectorAnalysis(torch.nn.Module):
    """Apply one reversible coordinate map and serialize ordinary vectors."""

    def __init__(
        self,
        transform: ReversibleModule,
        *,
        field_width: int,
        vector_width: int,
    ) -> None:
        super().__init__()
        if not isinstance(transform, ReversibleModule):
            raise TypeError("vector analysis requires a reversible transform")
        self.transform = transform
        self.pack = VectorPack(field_width, vector_width)
        self.prefix = VectorPrefix()
        self.field_width = int(field_width)
        self.vector_width = int(vector_width)
        self.vectors_per_position = self.pack.vectors_per_position

    def all_vectors(self, values: torch.Tensor) -> torch.Tensor:
        """Return the complete continuous reversible serialization."""
        return self.pack(self.transform(values))

    def forward(
        self,
        values: torch.Tensor,
        vector_count: int,
    ) -> torch.Tensor:
        return self.prefix(self.all_vectors(values), vector_count)

    def forward_with_aux(
        self,
        values: torch.Tensor,
        vector_count: int,
    ) -> VectorAnalysisOutput:
        """Return a prefix and explicit sparse-router auxiliary losses."""
        method = getattr(self.transform, "forward_with_aux", None)
        if method is None:
            transformed = self.transform(values)
            losses: dict[str, torch.Tensor] = {}
        else:
            output = method(values)
            if not isinstance(output, ReversibleCouplingOutput):
                raise TypeError(
                    "reversible forward_with_aux must return "
                    "ReversibleCouplingOutput"
                )
            transformed = output.values
            losses = output.auxiliary_losses
        return VectorAnalysisOutput(
            self.prefix(self.pack(transformed), vector_count),
            losses,
        )


class ReversibleVectorSynthesis(torch.nn.Module):
    """Zero-fill a vector suffix and apply the analysis map's exact inverse."""

    def __init__(self, analysis: ReversibleVectorAnalysis) -> None:
        super().__init__()
        if not isinstance(analysis, ReversibleVectorAnalysis):
            raise TypeError(
                "vector synthesis requires its paired reversible analysis"
            )
        # Register the identical module object.  There is one parameterization,
        # not separately drifting encoder and decoder transforms.
        self.transform = analysis.transform
        self.unpack = PrefixZeroUnpack(
            analysis.field_width,
            analysis.vector_width,
        )
        self.field_width = analysis.field_width
        self.vector_width = analysis.vector_width
        self.vectors_per_position = analysis.vectors_per_position

    def forward(
        self,
        vectors: torch.Tensor,
        output_positions: int,
    ) -> torch.Tensor:
        coordinates = self.unpack(vectors, output_positions)
        return self.transform.inverse(coordinates)

    def from_full_vectors(
        self,
        vectors: torch.Tensor,
        output_positions: int,
    ) -> torch.Tensor:
        if isinstance(output_positions, torch.Tensor):
            raise TypeError(
                "output position count must be a host-static integer"
            )
        expected = int(output_positions) * self.vectors_per_position
        if vectors.shape[-2] != expected:
            raise ValueError(
                "continuous exact synthesis requires the complete vector stream"
            )
        return self.forward(vectors, output_positions)

    def prefixes(
        self,
        vectors: torch.Tensor,
        output_positions: int,
        budgets: tuple[int, ...],
    ) -> torch.Tensor:
        """Decode several vector prefixes in one enlarged inverse batch.

        The returned leading axis follows ``budgets``.  Every prefix is formed
        by masking the supplied continuous vector stream and letting
        :class:`PrefixZeroUnpack` fill its remaining field suffix.  No
        encoder-derived state is required.
        """
        if isinstance(output_positions, torch.Tensor):
            raise TypeError(
                "output position count must be a host-static integer"
            )
        if not budgets:
            raise ValueError("at least one vector decode budget is required")
        selected = tuple(int(budget) for budget in budgets)
        if tuple(sorted(set(selected))) != selected:
            raise ValueError(
                "vector decode budgets must be unique and increasing"
            )
        supplied = vectors.shape[-2]
        if any(budget <= 0 or budget > supplied for budget in selected):
            raise ValueError(
                "a vector decode budget lies outside the supplied prefix"
            )

        positions = torch.arange(
            supplied,
            dtype=torch.int64,
            device=vectors.device,
        )
        budget_values = torch.tensor(
            selected,
            dtype=positions.dtype,
            device=positions.device,
        )
        prefix_mask = (
            positions.unsqueeze(0)
            < budget_values.unsqueeze(1)
        )
        leading = (1,) * (vectors.ndim - 2)
        masked = (
            vectors.unsqueeze(0)
            * prefix_mask.reshape(
                len(selected),
                *leading,
                supplied,
                1,
            ).to(vectors.dtype)
        )
        coordinates = self.unpack(masked, int(output_positions))
        return self.transform.inverse(coordinates)
