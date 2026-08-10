"""Explicit loader for the checked-in-source Dragon RNG AOT artifact."""

import hashlib
import json
from pathlib import Path
import platform
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIRECTORY = ROOT / "native" / "artifacts"
MANIFEST = ARTIFACT_DIRECTORY / "dragon_draw_params_manifest.json"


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


def load_dragon_draw_params_artifact() -> Path:
    """Register the explicitly built artifact; never compile during loading."""

    manifest = json.loads(MANIFEST.read_text())
    entry = manifest["artifacts"][artifact_key()]
    artifact = ARTIFACT_DIRECTORY / str(entry["path"])
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if digest != str(entry["sha256"]):
        raise RuntimeError("Dragon draw artifact digest disagrees with manifest")
    torch.ops.load_library(str(artifact))
    return artifact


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
    "ARTIFACT_DIRECTORY",
    "MANIFEST",
    "artifact_key",
    "draw_dragon_params_out",
    "load_dragon_draw_params_artifact",
]
