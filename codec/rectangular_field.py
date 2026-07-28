from dataclasses import dataclass

import torch

import serializer


@dataclass(frozen=True)
class RectangularField:
    """Runtime geometry for one rectangular raster batch.

    Height, width, and the coordinate tensor are activations.  No learned
    parameter is indexed by a particular raster size.
    """

    height: int
    width: int
    channels: int
    coordinates: torch.Tensor

    @property
    def samples(self) -> int:
        return self.height * self.width


def field_layout(
    *,
    height: int,
    width: int,
    channels: int,
    device,
    dtype,
) -> RectangularField:
    if height <= 0 or width <= 0 or channels <= 0:
        raise ValueError("field height, width, and channel count must be positive")
    order, _ = serializer.plane_walk(height, width, device)
    row = torch.div(order, width, rounding_mode="floor").to(dtype)
    column = (order % width).to(dtype)
    # Pixel-center coordinates remain well-defined for singleton axes.
    y = (row + 0.5) * (2.0 / height) - 1.0
    x = (column + 0.5) * (2.0 / width) - 1.0
    log_height = torch.full_like(x, float(height)).log2()
    log_width = torch.full_like(x, float(width)).log2()
    coordinates = torch.stack((x, y, log_width, log_height), dim=-1)
    return RectangularField(
        height=int(height),
        width=int(width),
        channels=int(channels),
        coordinates=coordinates,
    )


def raster_to_field(images: torch.Tensor) -> tuple[torch.Tensor, RectangularField]:
    if images.ndim != 4:
        raise ValueError("raster batches must have shape [batch, channels, H, W]")
    _, channels, height, width = images.shape
    order, _ = serializer.plane_walk(height, width, images.device)
    values = images.flatten(2).index_select(-1, order).transpose(1, 2)
    layout = field_layout(
        height=height,
        width=width,
        channels=channels,
        device=images.device,
        dtype=images.dtype,
    )
    return values, layout


def field_to_raster(
    values: torch.Tensor,
    layout: RectangularField,
) -> torch.Tensor:
    if values.ndim < 2 or values.shape[-2:] != (
        layout.samples,
        layout.channels,
    ):
        raise ValueError(
            "field values must end in "
            f"[{layout.samples}, {layout.channels}]"
        )
    _, inverse = serializer.plane_walk(
        layout.height,
        layout.width,
        values.device,
    )
    raster = values.movedim(-1, -2).index_select(-1, inverse)
    return raster.reshape(
        *values.shape[:-2],
        layout.channels,
        layout.height,
        layout.width,
    )
