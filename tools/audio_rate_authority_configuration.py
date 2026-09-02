"""One tool-side loader for an audio rate-authority source member."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from codec.sit_configuration_io import load_configuration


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


__all__ = [
    "load_audio_rate_authority_configurations",
]
