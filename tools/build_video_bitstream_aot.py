"""Build the explicit Matroska and codec-syntax bitstream artifact."""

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
    ROOT / "native" / "video" / "avc_block_program.cpp",
    ROOT / "native" / "video" / "avc_macroblock_syntax.cpp",
    ROOT / "native" / "video" / "avc_parameter_sets.cpp",
    ROOT / "native" / "video" / "avc_residual_syntax.cpp",
    ROOT / "native" / "video" / "avc_slice_headers.cpp",
    ROOT / "native" / "video" / "matroska_index.cpp",
    ROOT / "native" / "video" / "length_prefixed_nal.cpp",
    ROOT / "native" / "video" / "video_bitstream_library.cpp",
    ROOT / "native" / "video" / "video_packet_submission_cuda.cu",
)
ARTIFACT_DIRECTORY = ROOT / "native" / "artifacts"
MANIFEST = ARTIFACT_DIRECTORY / "video_bitstream_manifest.json"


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


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--build-directory", type=Path, required=True)
    arguments = parser.parse_args()
    build_directory = arguments.build_directory.expanduser().resolve()
    build_directory.mkdir(parents=True, exist_ok=True)
    module = load(
        name="attn_demo_video_bitstream",
        sources=tuple(str(source) for source in SOURCES),
        extra_cflags=("-O3",),
        build_directory=str(build_directory),
        is_python_module=False,
        verbose=True,
    )
    key = artifact_key()
    destination = ARTIFACT_DIRECTORY / f"video-bitstream-{key}.so"
    ARTIFACT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(module), destination)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest = {"format": "video_bitstream_aot_v1", "artifacts": {}}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
    manifest["artifacts"][key] = {
        "path": destination.name,
        "sha256": digest,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
