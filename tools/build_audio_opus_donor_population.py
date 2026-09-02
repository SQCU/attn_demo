"""Build a content-addressed Opus donor from a served PCM population."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.audio_media import load_audio_media_population
from src.data.audio_opus_donor_export import (
    AudioOpusDonorBuildConfig,
    build_audio_opus_donor_population,
)
from tools.audio_rate_authority_configuration import (
    load_audio_rate_authority_configurations,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--source-member", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--dataset-identity", required=True)
    parser.add_argument(
        "--source-intervals-per-duration",
        type=int,
        required=True,
        help=(
            "deterministic stratum-midpoint source intervals selected for "
            "each duration class"
        ),
    )
    parser.add_argument("--application", required=True)
    parser.add_argument("--vbr-mode", required=True)
    parser.add_argument(
        "--frame-duration-milliseconds",
        type=int,
        required=True,
    )
    parser.add_argument("--compression-level", type=int, required=True)
    parser.add_argument("--ffmpeg-timeout-seconds", type=float, required=True)
    parser.add_argument("--maximum-pcm-bytes", type=int, required=True)
    parser.add_argument("--maximum-packet-bytes", type=int, required=True)
    arguments = parser.parse_args()
    authority = load_audio_rate_authority_configurations(
        arguments.configuration,
        arguments.source_member,
    )
    population = load_audio_media_population(*authority)
    match authority:
        case _, source:
            pass
    match source:
        case {
            "rate_authority": {
                "duration_classes_seconds": list() as duration_classes,
                "configured_bitrates_bits_per_second": list() as bitrates,
            }
        }:
            pass
        case unsupported:
            raise TypeError(
                "Opus donor build requires configured duration and bitrate "
                f"ladders, got {unsupported!r}"
            )
    build_values = vars(arguments).copy()
    for name in ("configuration", "source_member", "output_directory"):
        build_values.pop(name)
    build_values.update(
        duration_classes_seconds=tuple(int(value) for value in duration_classes),
        configured_bitrates_bits_per_second=tuple(
            int(value) for value in bitrates
        ),
    )
    built = build_audio_opus_donor_population(
        population,
        arguments.output_directory,
        AudioOpusDonorBuildConfig(**build_values),
    )
    print(
        " ".join(
            (
                f"dataset={built.descriptor.identity}",
                f"digest={built.descriptor.digest}",
                f"descriptor={built.descriptor_path}",
                f"replica={built.directory}",
            )
        )
    )


match __name__:
    case "__main__":
        main()
    case _:
        pass
