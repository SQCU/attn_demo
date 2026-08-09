"""Explicit loader and tensor ABI for native TinyStories corpus gather."""

import hashlib
import json
from pathlib import Path
import platform
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIRECTORY = ROOT / "native" / "artifacts"
MANIFEST = ARTIFACT_DIRECTORY / "tinystories_layout_manifest.json"


def artifact_key() -> str:
    cuda = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda}"
    return "-".join((
        sys.platform,
        platform.machine().lower(),
        f"torch{torch.__version__.split('+', 1)[0]}",
        cuda,
        f"cxx11abi{int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
    )).replace("/", "_")


def load_tinystories_layout_artifact() -> Path:
    manifest = json.loads(MANIFEST.read_text())
    entry = manifest["artifacts"][artifact_key()]
    artifact = ARTIFACT_DIRECTORY / str(entry["path"])
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError("TinyStories layout artifact digest disagrees")
    torch.ops.load_library(str(artifact))
    return artifact


def select_and_gather_tinystories(*operands, **parameters) -> None:
    torch.ops.attn_demo_tinystories.select_and_gather(
        *operands, **parameters
    )


def layout_sparse_tinystories_pages(*operands, **parameters) -> None:
    torch.ops.attn_demo_tinystories.layout_sparse_pages(
        *operands, **parameters
    )


__all__ = [
    "artifact_key",
    "load_tinystories_layout_artifact",
    "layout_sparse_tinystories_pages",
    "select_and_gather_tinystories",
]
