"""Explicit loader for exact source-neutral identity sampling operations."""

import hashlib
import json
from pathlib import Path
import platform
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIRECTORY = ROOT / "native" / "artifacts"
MANIFEST = ARTIFACT_DIRECTORY / "source_sampling_manifest.json"


def artifact_key() -> str:
    torch_abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    cuda = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda}"
    return "-".join((
        sys.platform,
        platform.machine().lower(),
        f"torch{torch.__version__.split('+', 1)[0]}",
        cuda,
        f"cxx11abi{torch_abi}",
    )).replace("/", "_")


def load_source_sampling_artifact() -> Path:
    """Register the explicitly built artifact; never compile during loading."""

    manifest = json.loads(MANIFEST.read_text())
    entry = manifest["artifacts"][artifact_key()]
    artifact = ARTIFACT_DIRECTORY / str(entry["path"])
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if digest != str(entry["sha256"]):
        raise RuntimeError("source sampling artifact digest disagrees")
    torch.ops.load_library(str(artifact))
    return artifact


def draw_open_dyadic_geometry(
    sample_ids: torch.Tensor,
    *,
    sampling_seed: int,
    maximum_scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    minimum_aspect_ratio: float,
    maximum_aspect_ratio: float,
    depth_step_probability: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute the common exact open-dyadic identity mapping."""

    return torch.ops.attn_demo_source_sampling.open_dyadic_geometry(
        sample_ids,
        sampling_seed,
        maximum_scale_count,
        target_coarsest_dimension,
        minimum_levels,
        minimum_aspect_ratio,
        maximum_aspect_ratio,
        depth_step_probability,
    )


def assign_weighted_mixture(
    sample_ids: torch.Tensor,
    member_kind_ids: torch.Tensor,
    member_weights: torch.Tensor,
    *,
    assignment_seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the exact bijective weighted member-local identity mapping."""

    return torch.ops.attn_demo_source_sampling.assign_weighted_mixture(
        sample_ids,
        member_kind_ids,
        member_weights,
        assignment_seed,
    )


__all__ = [
    "draw_open_dyadic_geometry",
    "assign_weighted_mixture",
    "artifact_key",
    "load_source_sampling_artifact",
]
