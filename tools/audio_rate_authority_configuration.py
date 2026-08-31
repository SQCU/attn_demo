"""One tool-side interpretation of an audio rate-authority source member."""

from __future__ import annotations

from collections.abc import Mapping

from src.data.task_basis_source_case import (
    task_basis_source_member_by_name,
    task_basis_source_members_from_mapping,
)


def audio_rate_authority_configurations(
    configuration: Mapping[str, object],
    member_name: str,
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    member = task_basis_source_member_by_name(
        task_basis_source_members_from_mapping(configuration),
        member_name,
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
            return media_dataset_configuration, source_configuration
        case unsupported:
            raise TypeError(
                "audio rate-authority tooling requires served PCM audio, "
                f"got {unsupported!r}"
            )


__all__ = ["audio_rate_authority_configurations"]
