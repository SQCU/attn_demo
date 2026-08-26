"""Explicit resolution and registration of prebuilt Torch artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys

import torch


def torch_abi_key() -> str:
    """Name the installed Torch ABI without selecting an accelerator."""

    cuda = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda}"
    return "-".join(
        (
            sys.platform,
            platform.machine().lower(),
            f"torch{torch.__version__.split('+', 1)[0]}",
            cuda,
            f"cxx11abi{int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        )
    ).replace("/", "_")


def cuda_torch_abi_key(device: torch.device) -> str:
    """Name the installed Torch ABI and the explicitly selected CUDA device."""

    major, minor = torch.cuda.get_device_capability(device)
    prefix, abi = torch_abi_key().rsplit("-cxx11abi", 1)
    return f"{prefix}-sm{major}{minor}-cxx11abi{abi}"


def resolve_manifest_artifact(
    manifest_path: str | Path,
    artifact_key: str,
) -> Path:
    """Resolve and authenticate one artifact named by an explicit manifest."""

    manifest = Path(manifest_path).expanduser().resolve()
    entry = json.loads(manifest.read_text())["artifacts"][artifact_key]
    artifact = manifest.parent / str(entry["path"])
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != str(entry["sha256"]):
        raise RuntimeError(f"artifact digest disagrees for {artifact}")
    return artifact


def register_torch_library(artifact: str | Path) -> Path:
    """Register an already resolved Torch library and return its exact path."""

    path = Path(artifact)
    torch.ops.load_library(str(path))
    return path


__all__ = [
    "cuda_torch_abi_key",
    "register_torch_library",
    "resolve_manifest_artifact",
    "torch_abi_key",
]
