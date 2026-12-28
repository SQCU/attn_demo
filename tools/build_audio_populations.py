"""Build audio media/Opus-donor populations and inspect rate-authority members."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.experiment import load_configuration


def load_audio_rate_authority_configurations(
    configuration_path: str | Path,
    member_name: str,
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    loaded = load_configuration(Path(configuration_path))
    match loaded.values:
        case {"task_basis_source_members": Mapping() as members}:
            try:
                member = members[member_name]
            except KeyError as error:
                raise KeyError(
                    f"unknown task-basis source member {member_name!r}"
                ) from error
        case unsupported:
            raise TypeError(
                f"configuration has no task-basis members: {unsupported!r}"
            )
    match member:
        case {
            "dataset": {
                "case": "audio_chirplet_rate_authority_datasets_v1",
                "media": Mapping() as media_dataset_configuration,
                "donor": Mapping(),
            },
            "source": {
                "case": "audio_chirplet_codec_rate_authority_v1",
                "manifest_blob": str(),
                "discovery": Mapping(),
            } as source_configuration,
            "task_basis_source": Mapping(),
            "coefficient_preconditioning": Mapping(),
            **remaining,
        } if not remaining:
            return (
                media_dataset_configuration,
                source_configuration,
            )
        case unsupported:
            raise TypeError(
                "audio rate-authority tooling requires served PCM audio, "
                f"got {unsupported!r}"
            )


def extract_build_arguments(
    arguments: object,
    *excluded: str,
) -> dict[str, object]:
    """Copy parsed CLI arguments while dropping wrapper-only flags."""

    values = vars(arguments).copy()
    for name in excluded:
        values.pop(name)
    return values


def format_built_population(built: object) -> str:
    """Format the shared CLI publication summary line for audio populations."""

    return " ".join(
        (
            f"dataset={built.descriptor.identity}",
            f"digest={built.descriptor.digest}",
            f"descriptor={built.descriptor_path}",
            f"replica={built.directory}",
        )
    )


def _add_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--dataset-identity", required=True)


def _add_member_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--source-member", required=True)


def _build_media(arguments: argparse.Namespace) -> str:
    from src.data.audio_media import extract_normalized_audio_population

    pattern = re.compile(arguments.include)
    sources = tuple(
        path
        for path in sorted(arguments.source_root.rglob("*"))
        if path.is_file() and pattern.search(path.name)
    )
    build_values = extract_build_arguments(
        arguments, "mode", "source_root", "include", "output_directory"
    )
    built = extract_normalized_audio_population(
        sources,
        arguments.output_directory,
        **build_values,
    )
    return format_built_population(built)


def _build_opus_donor(arguments: argparse.Namespace) -> str:
    from src.data.audio_media import load_audio_media_population
    from src.data.audio_opus_donor import (
        AudioOpusDonorBuildConfig,
        build_audio_opus_donor_population,
    )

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
    build_values = extract_build_arguments(
        arguments, "mode", "configuration", "source_member", "output_directory"
    )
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
    return format_built_population(built)


def _print_rate_authority(arguments: argparse.Namespace) -> str:
    from src.artifact_publication import canonical_json_dumps

    media, source = load_audio_rate_authority_configurations(
        arguments.configuration,
        arguments.source_member,
    )
    return canonical_json_dumps({"media": media, "source": source})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    media_parser = subparsers.add_parser(
        "media",
        help="Build one normalized audio population through the shared media boundary.",
    )
    media_parser.add_argument("--source-root", type=Path, required=True)
    media_parser.add_argument("--include", required=True)
    _add_output_arguments(media_parser)
    media_parser.add_argument("--sample-rate", type=int, required=True)
    media_parser.add_argument("--channel-count", type=int, required=True)
    media_parser.add_argument("--stream-index", type=int, required=True)

    donor_parser = subparsers.add_parser(
        "opus-donor",
        help="Build a content-addressed Opus donor from a served PCM population.",
    )
    _add_member_arguments(donor_parser)
    _add_output_arguments(donor_parser)
    donor_parser.add_argument(
        "--source-intervals-per-duration",
        type=int,
        required=True,
        help=(
            "deterministic stratum-midpoint source intervals selected for "
            "each duration class"
        ),
    )
    donor_parser.add_argument("--application", required=True)
    donor_parser.add_argument("--vbr-mode", required=True)
    donor_parser.add_argument(
        "--frame-duration-milliseconds",
        type=int,
        required=True,
    )
    donor_parser.add_argument("--compression-level", type=int, required=True)
    donor_parser.add_argument("--ffmpeg-timeout-seconds", type=float, required=True)
    donor_parser.add_argument("--maximum-pcm-bytes", type=int, required=True)
    donor_parser.add_argument("--maximum-packet-bytes", type=int, required=True)

    authority_parser = subparsers.add_parser(
        "rate-authority",
        help="Resolve and print the media and source configs for one audio member.",
    )
    _add_member_arguments(authority_parser)

    arguments = parser.parse_args()
    match arguments.mode:
        case "media":
            print(_build_media(arguments))
        case "opus-donor":
            print(_build_opus_donor(arguments))
        case "rate-authority":
            print(_print_rate_authority(arguments))


__all__ = [
    "extract_build_arguments",
    "format_built_population",
    "load_audio_rate_authority_configurations",
]


match __name__:
    case "__main__":
        main()
    case _:
        pass
