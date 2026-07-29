"""Coefficient-native source for the continuous dragon-view field."""

from dataclasses import dataclass

import torch

import dragonviews
from src.data.cdf97 import analyze_scanlines
from src.data.coefficients import (
    CoefficientBatch,
    CoefficientLayout,
    pack_subbands,
)
from src.data.source import CoefficientRequest


@dataclass(frozen=True)
class DragonSource:
    sheets: dragonviews.DragonSheetPool


def open_source(
    *,
    device: torch.device,
    seed: int,
    pool_size: int,
) -> DragonSource:
    return DragonSource(
        sheets=dragonviews.sheet_pool(pool_size, seed, device),
    )


def prepare(
    source: DragonSource,
    request: CoefficientRequest,
) -> CoefficientBatch:
    """Sample the analytic definition directly into Morton coefficients."""

    parameters = dragonviews.draw_phased_params(
        request.batch,
        len(source.sheets),
        request.seed,
        request.phases,
    ).to(request.device, non_blocking=request.device.type == "cuda")

    def sample_scanline(xy: torch.Tensor) -> torch.Tensor:
        points = xy.unsqueeze(0).expand(request.batch, -1, -1)
        return dragonviews.sample_at(
            source.sheets,
            parameters,
            points,
            request.device,
        )

    layout = CoefficientLayout(
        height=request.height,
        width=request.width,
        channels=request.channels,
        levels=request.levels,
        cells_per_brick=request.cells_per_brick,
    )
    bands = analyze_scanlines(
        sample_scanline,
        batch=request.batch,
        channels=request.channels,
        height=request.height,
        width=request.width,
        levels=request.levels,
        device=request.device,
    )
    bricks = pack_subbands(bands, layout)
    ordinals = torch.arange(
        layout.brick_count,
        dtype=torch.int64,
        device=request.device,
    )
    return CoefficientBatch(
        bricks=bricks,
        ordinals=ordinals,
        layout=layout,
        source_parameters=parameters,
    )
