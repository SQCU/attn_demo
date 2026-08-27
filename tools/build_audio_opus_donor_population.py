"""Build a content-addressed Opus donor from a served PCM population."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from src.data.audio_media import load_audio_media_population
from src.data.audio_opus_donor_export import (
    AudioOpusDonorBuildConfig,
    build_audio_opus_donor_population,
)
from src.data.task_basis_source_case import (
    task_basis_source_member_by_name,
    task_basis_source_members_from_mapping,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--source-member", default="audio_chirplet")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--dataset-identity", required=True)
    parser.add_argument(
        "--duration-classes-seconds",
        type=int,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--bitrates-bits-per-second",
        type=int,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--source-intervals-per-duration",
        type=int,
        required=True,
        help=(
            "deterministic stratum-midpoint source intervals selected for "
            "each duration class"
        ),
    )
    parser.add_argument("--application", default="audio")
    parser.add_argument("--vbr-mode", default="on")
    parser.add_argument("--frame-duration-milliseconds", type=int, default=20)
    parser.add_argument("--compression-level", type=int, default=10)
    parser.add_argument("--ffmpeg-timeout-seconds", type=float, required=True)
    parser.add_argument("--maximum-pcm-bytes", type=int, required=True)
    parser.add_argument("--maximum-packet-bytes", type=int, required=True)
    arguments = parser.parse_args()
    configuration = load_configuration(arguments.configuration)
    member = task_basis_source_member_by_name(
        task_basis_source_members_from_mapping(configuration),
        arguments.source_member,
    )
    match (member.dataset_configuration, member.source_configuration):
        case (
            {
                "case": "audio_chirplet_rate_authority_datasets_v1",
                "media": Mapping() as media_dataset_configuration,
                "donor": Mapping(),
            },
            {
                "case": "audio_chirplet_codec_rate_authority_v1",
                "manifest_blob": str(),
                "discovery": Mapping(),
            } as source_configuration,
        ):
            population = load_audio_media_population(
                media_dataset_configuration,
                source_configuration,
            )
        case unsupported:
            raise TypeError(
                f"Opus donor builder requires served PCM audio, got "
                f"{unsupported!r}"
            )
    built = build_audio_opus_donor_population(
        population,
        arguments.output_directory,
        AudioOpusDonorBuildConfig(
            dataset_identity=arguments.dataset_identity,
            duration_classes_seconds=tuple(
                arguments.duration_classes_seconds
            ),
            source_intervals_per_duration=(
                arguments.source_intervals_per_duration
            ),
            configured_bitrates_bits_per_second=tuple(
                arguments.bitrates_bits_per_second
            ),
            application=arguments.application,
            vbr_mode=arguments.vbr_mode,
            frame_duration_milliseconds=(
                arguments.frame_duration_milliseconds
            ),
            compression_level=arguments.compression_level,
            ffmpeg_timeout_seconds=arguments.ffmpeg_timeout_seconds,
            maximum_pcm_bytes=arguments.maximum_pcm_bytes,
            maximum_packet_bytes=arguments.maximum_packet_bytes,
        ),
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
