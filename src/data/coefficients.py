"""Typed storage for coarse-to-fine Morton coefficient documents."""

from dataclasses import dataclass

import torch

from src.data.morton import plane_order
import wavelets


@dataclass(frozen=True)
class CoefficientLayout:
    """Public geometry required to interpret one coefficient document.

    ``height`` and ``width`` describe the sampled continuous field and the
    critically sampled coefficient count. They do not type ``bricks`` as a
    raster: the physical axis is Morton rank in a packed Mallat plane.
    """

    height: int
    width: int
    channels: int
    levels: int
    cells_per_brick: int

    @property
    def coefficient_count(self) -> int:
        return self.height * self.width

    @property
    def brick_count(self) -> int:
        return -(-self.coefficient_count // self.cells_per_brick)

    @property
    def brick_width(self) -> int:
        return self.channels * self.cells_per_brick


@dataclass(frozen=True)
class CoefficientBatch:
    """A batch of model-ready coefficient documents and their public names."""

    bricks: torch.Tensor
    ordinals: torch.Tensor
    layout: CoefficientLayout
    source_parameters: torch.Tensor

    def slice(self, start: int, stop: int) -> "CoefficientBatch":
        return CoefficientBatch(
            bricks=self.bricks[start:stop],
            ordinals=self.ordinals,
            layout=self.layout,
            source_parameters=self.source_parameters[start:stop],
        )


def pack_subbands(
    bands: wavelets.Subbands,
    layout: CoefficientLayout,
) -> torch.Tensor:
    """Pack CDF 9/7 subbands into Morton-ranked coefficient bricks."""

    plane = wavelets.to_mallat(bands)
    lead = plane.shape[:-3]
    order, _ = plane_order(
        layout.height,
        layout.width,
        plane.device,
    )
    sequence = plane.reshape(
        *lead,
        layout.channels,
        layout.coefficient_count,
    )[..., order]
    padded_count = layout.brick_count * layout.cells_per_brick
    padding = padded_count - layout.coefficient_count
    if padding:
        sequence = torch.cat(
            (
                sequence,
                sequence.new_zeros(*lead, layout.channels, padding),
            ),
            dim=-1,
        )
    return sequence.reshape(
        *lead,
        layout.channels,
        layout.brick_count,
        layout.cells_per_brick,
    ).movedim(-2, -3).reshape(
        *lead,
        layout.brick_count,
        layout.brick_width,
    )


def unpack_subbands(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> wavelets.Subbands:
    """Recover the CDF 9/7 subband view without synthesizing a sample grid."""

    lead = bricks.shape[:-2]
    _, inverse = plane_order(
        layout.height,
        layout.width,
        bricks.device,
    )
    sequence = bricks.reshape(
        *lead,
        layout.brick_count,
        layout.channels,
        layout.cells_per_brick,
    ).movedim(-3, -2).reshape(
        *lead,
        layout.channels,
        layout.brick_count * layout.cells_per_brick,
    )
    plane = sequence[..., : layout.coefficient_count][..., inverse].reshape(
        *lead,
        layout.channels,
        layout.height,
        layout.width,
    )
    return wavelets.from_mallat(
        plane,
        layout.levels,
        shape=(layout.height, layout.width),
    )
