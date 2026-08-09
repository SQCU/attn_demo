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
    "artifact_key",
    "load_source_sampling_artifact",
]
