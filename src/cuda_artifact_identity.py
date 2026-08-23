"""One architecture-aware identity for source-built CUDA artifacts."""

from __future__ import annotations

import platform
import sys

import torch


def cuda_artifact_key() -> str:
    torch_abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    cuda = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda}"
    architecture = "cpu"
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        architecture = f"sm{major}{minor}"
    return "-".join((
        sys.platform,
        platform.machine().lower(),
        f"torch{torch.__version__.split('+', 1)[0]}",
        cuda,
        architecture,
        f"cxx11abi{torch_abi}",
    )).replace("/", "_")


__all__ = ["cuda_artifact_key"]
