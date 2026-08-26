"""Exact source-neutral identity sampling operations."""

from pathlib import Path

import torch

from src.native_artifact import (
    register_torch_library,
    resolve_manifest_artifact,
    torch_abi_key,
)


def load_source_sampling_artifact(manifest_path: str | Path) -> Path:
    """Register the explicitly built artifact; never compile during loading."""

    return register_torch_library(
        resolve_manifest_artifact(manifest_path, torch_abi_key())
    )


def draw_open_dyadic_geometry_by_kind_out(
    sample_ids: torch.Tensor,
    kind_ids: torch.Tensor,
    integer_parameters: torch.Tensor,
    float_parameters: torch.Tensor,
    sizes: torch.Tensor,
    levels: torch.Tensor,
    *,
    maximum_scale_count: int,
) -> None:
    """Fill caller-owned geometry arenas without an allocated return."""

    torch.ops.attn_demo_source_sampling.open_dyadic_geometry_by_kind_out(
        sample_ids,
        kind_ids,
        integer_parameters,
        float_parameters,
        maximum_scale_count,
        sizes,
        levels,
    )


def assign_source_identities_out(
    sample_ids: torch.Tensor,
    member_kind_ids: torch.Tensor,
    member_weights: torch.Tensor,
    output_kind_ids: torch.Tensor,
    member_local_ids: torch.Tensor,
    *,
    assignment_seed: int,
    mixture: bool,
) -> None:
    """Fill exact direct or weighted member-local source identities."""

    torch.ops.attn_demo_source_sampling.assign_source_identities_out(
        sample_ids,
        member_kind_ids,
        member_weights,
        assignment_seed,
        mixture,
        output_kind_ids,
        member_local_ids,
    )


__all__ = [
    "draw_open_dyadic_geometry_by_kind_out",
    "assign_source_identities_out",
    "load_source_sampling_artifact",
]
