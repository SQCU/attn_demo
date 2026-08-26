"""Checked-in-source Dragon RNG AOT operations."""

from pathlib import Path

import torch

from src.native_artifact import (
    register_torch_library,
    resolve_manifest_artifact,
    torch_abi_key,
)


def load_dragon_draw_params_artifact(manifest_path: str | Path) -> Path:
    """Register the explicitly built artifact; never compile during loading."""

    return register_torch_library(
        resolve_manifest_artifact(manifest_path, torch_abi_key())
    )


def draw_dragon_params_out(
    sample_ids: torch.Tensor,
    kind_ids: torch.Tensor,
    output: torch.Tensor,
    *,
    dragon_kind: int,
    sheet_count: int,
    sampling_seed: int,
) -> None:
    """Fill the caller-owned arena with the established RNG sequence."""

    torch.ops.attn_demo_dragon.draw_params_out(
        sample_ids,
        kind_ids,
        dragon_kind,
        sheet_count,
        sampling_seed,
        output,
    )


__all__ = [
    "draw_dragon_params_out",
    "load_dragon_draw_params_artifact",
]
