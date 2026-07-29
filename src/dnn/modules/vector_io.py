"""Modality-free vector packing at a discrete bottleneck boundary."""

from __future__ import annotations

import torch


class VectorPrefix(torch.nn.Module):
    """Select a non-empty prefix from an already serialized vector stream.

    The module deliberately knows nothing about why the vector axis has its
    order.  In particular it does not attach scale labels or code semantics to
    positions; it only exposes the prefix selected by the external rate
    policy.
    """

    def forward(
        self,
        vectors: torch.Tensor,
        count: int,
    ) -> torch.Tensor:
        if vectors.ndim < 2:
            raise ValueError("a vector stream needs a sequence dimension")
        if isinstance(count, torch.Tensor):
            raise TypeError(
                "vector prefix count must be a host-static integer"
            )
        selected = int(count)
        if selected <= 0 or selected > vectors.shape[-2]:
            raise ValueError(
                "the selected vector prefix must lie within stream capacity"
            )
        return vectors[..., :selected, :]


class VectorPack(torch.nn.Module):
    """Serialize the final feature axis into ordinary fixed-width vectors.

    The operation assigns no meaning to vector positions or IDs.  It is only
    the canonical reshape

    ``[..., positions, input_width] -> [..., vectors, vector_width]``.
    """

    def __init__(self, input_width: int, vector_width: int) -> None:
        super().__init__()
        if input_width <= 0 or vector_width <= 0:
            raise ValueError("vector packing widths must be positive")
        if input_width % vector_width:
            raise ValueError("vector_width must divide input_width")
        self.input_width = int(input_width)
        self.vector_width = int(vector_width)
        self.vectors_per_position = self.input_width // self.vector_width

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim < 2 or values.shape[-1] != self.input_width:
            raise ValueError(
                f"vector packing expects final width {self.input_width}"
            )
        return values.reshape(
            *values.shape[:-2],
            values.shape[-2] * self.vectors_per_position,
            self.vector_width,
        )


class PrefixZeroUnpack(torch.nn.Module):
    """Restore packed vectors, filling an omitted suffix with exact zeros."""

    def __init__(self, output_width: int, vector_width: int) -> None:
        super().__init__()
        if output_width <= 0 or vector_width <= 0:
            raise ValueError("vector unpacking widths must be positive")
        if output_width % vector_width:
            raise ValueError("vector_width must divide output_width")
        self.output_width = int(output_width)
        self.vector_width = int(vector_width)
        self.vectors_per_position = self.output_width // self.vector_width

    def forward(
        self,
        vectors: torch.Tensor,
        output_positions: int,
    ) -> torch.Tensor:
        if vectors.ndim < 2 or vectors.shape[-1] != self.vector_width:
            raise ValueError(
                f"vector unpacking expects final width {self.vector_width}"
            )
        if isinstance(output_positions, torch.Tensor):
            raise TypeError(
                "output position count must be a host-static integer"
            )
        positions = int(output_positions)
        if positions <= 0:
            raise ValueError("output_positions must be positive")
        capacity = positions * self.vectors_per_position
        supplied = vectors.shape[-2]
        if supplied <= 0 or supplied > capacity:
            raise ValueError(
                "the supplied vector prefix must lie within output capacity"
            )
        if supplied < capacity:
            suffix = vectors.new_zeros(
                *vectors.shape[:-2],
                capacity - supplied,
                self.vector_width,
            )
            vectors = torch.cat((vectors, suffix), dim=-2)
        return vectors.reshape(
            *vectors.shape[:-2],
            positions,
            self.output_width,
        )
