"""Explicit loader for the checked-in-source Dragon RNG AOT artifact."""

from pathlib import Path
import sysconfig

import torch


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    ROOT
    / "native"
    / "artifacts"
    / f"dragon_draw_params{sysconfig.get_config_var('EXT_SUFFIX')}"
)


def load_dragon_draw_params_artifact() -> None:
    """Register the explicitly built artifact; never compile during loading."""

    torch.ops.load_library(str(ARTIFACT))


def draw_dragon_params(
    sample_ids: torch.Tensor,
    *,
    sheet_count: int,
    sampling_seed: int,
) -> torch.Tensor:
    """Execute the established per-identity generator consumption sequence."""

    return torch.ops.attn_demo_dragon.draw_params(
        sample_ids,
        sheet_count,
        sampling_seed,
    )


__all__ = [
    "ARTIFACT",
    "draw_dragon_params",
    "load_dragon_draw_params_artifact",
]
