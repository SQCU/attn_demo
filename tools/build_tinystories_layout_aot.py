"""Build the explicit packed TinyStories decode/layout artifact."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys

import torch
from torch.utils.cpp_extension import load


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    ROOT / "native" / "tinystories_packed_layout.cpp",
    ROOT / "native" / "tinystories_sparse_layout.cpp",
)
ARTIFACTS = ROOT / "native" / "artifacts"
MANIFEST = ARTIFACTS / "tinystories_layout_manifest.json"


def artifact_key() -> str:
    cuda = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda}"
    return "-".join((
        sys.platform,
        platform.machine().lower(),
        f"torch{torch.__version__.split('+', 1)[0]}",
        cuda,
        f"cxx11abi{int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
    )).replace("/", "_")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--build-directory", type=Path, required=True)
    arguments = parser.parse_args()
    build = arguments.build_directory.expanduser().resolve()
    build.mkdir(parents=True, exist_ok=True)
    module = load(
        name="attn_demo_tinystories_layout",
        sources=tuple(str(source) for source in SOURCES),
        build_directory=str(build),
        is_python_module=False,
        verbose=True,
    )
    key = artifact_key()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    destination = ARTIFACTS / f"tinystories_layout-{key}.so"
    shutil.copy2(Path(module), destination)
    values = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {
        "artifacts": {}
    }
    values["artifacts"][key] = {
        "path": destination.name,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }
    MANIFEST.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
