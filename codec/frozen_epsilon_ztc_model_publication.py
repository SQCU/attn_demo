"""Publish one immutable frozen epsilon-ZTC estimator model artifact.

This callable is local artifact authority only.  It is not a remote workload
entry point and remote publication is unauthorized until the operation owns a
controller-issued retention contract and closes the Mac-side artifact receipt.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from typing import NamedTuple

import torch

from codec.artifact_publication import publish_file_atomic, write_bytes_atomic
from codec.task_basis_checkpoint_state import (
    bind_task_basis_checkpoint_envelope,
)
from src.data.dataset_service import (
    DatasetBlobDescriptor,
    DatasetDescriptor,
    dataset_descriptor_mapping,
    make_dataset_descriptor,
)
from src.data.header import (
    FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB,
    FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB,
    MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES,
    MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BYTES,
    FrozenEpsilonZTCModelAuthority,
    FrozenEpsilonZTCModelArtifactManifest,
    frozen_epsilon_ztc_model_artifact_manifest_mapping,
)


FROZEN_EPSILON_ZTC_MODEL_DESCRIPTOR_FILE = "dataset_descriptor.json"
_CHECKPOINT_COPY_BYTES = 8 * 1024 * 1024
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class PublishedFrozenEpsilonZTCModelArtifact(NamedTuple):
    directory: Path
    descriptor_path: Path
    descriptor: DatasetDescriptor
    manifest: FrozenEpsilonZTCModelArtifactManifest


def _copy_checkpoint_blob(
    source_path: Path,
    destination_path: Path,
) -> tuple[str, int, Mapping[str, object]]:
    """Copy, digest, and load the exact bytes through one retained file handle."""

    def copy_checkpoint(target):
        digest = hashlib.sha256()
        byte_length = 0
        with source_path.open("rb") as source:
            source_stat = os.fstat(source.fileno())
            if not stat.S_ISREG(source_stat.st_mode):
                raise ValueError(
                    f"frozen epsilon-ZTC checkpoint is not a file: {source_path}"
                )
            if not 0 < source_stat.st_size <= (
                MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES
            ):
                raise ValueError(
                    f"frozen epsilon-ZTC checkpoint size {source_stat.st_size} "
                    "is outside the bounded artifact range"
                )
            while payload := source.read(_CHECKPOINT_COPY_BYTES):
                target.write(payload)
                digest.update(payload)
                byte_length += len(payload)
                if byte_length > MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES:
                    raise ValueError(
                        "frozen epsilon-ZTC checkpoint grew beyond the bounded "
                        "artifact range while being copied"
                    )
            if byte_length != source_stat.st_size:
                raise ValueError(
                    "frozen epsilon-ZTC checkpoint changed length while being "
                    f"copied: {source_stat.st_size} != {byte_length}"
                )
            target.seek(0)
            envelope = torch.load(
                target,
                map_location="cpu",
                weights_only=True,
            )
        match envelope:
            case Mapping():
                return digest.hexdigest(), byte_length, envelope
            case malformed:
                raise TypeError(
                    "frozen epsilon-ZTC checkpoint envelope is not a mapping: "
                    f"{malformed!r}"
                )

    return publish_file_atomic(destination_path, copy_checkpoint)


def _model_authority_from_checkpoint_envelope(
    envelope: Mapping[str, object],
    checkpoint_sha256: str,
    producer_revision: str,
) -> FrozenEpsilonZTCModelAuthority:
    """Derive authority from the exact immutable bytes being published."""

    bound = bind_task_basis_checkpoint_envelope(envelope)
    return FrozenEpsilonZTCModelAuthority(
        producer_revision=producer_revision,
        checkpoint_sha256=checkpoint_sha256,
        training_contract_sha256=bound.training_contract_sha256,
        model_configuration_sha256=bound.model_configuration_sha256,
    )


def _clean_committed_repository_revision(
    expected_revision: str | None = None,
) -> str:
    """Return HEAD only for the exact clean checkout executing publication."""

    revision = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=_REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--porcelain=v1", "--untracked-files=all"),
        cwd=_REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    match expected_revision:
        case None:
            pass
        case str() as expected if revision == expected:
            pass
        case malformed:
            raise ValueError(
                "frozen epsilon-ZTC publisher revision changed during "
                f"publication: {malformed!r} != {revision!r}"
            )
    if status:
        raise ValueError(
            "frozen epsilon-ZTC artifacts require a clean committed checkout"
        )
    return revision


def publish_checkpoint_frozen_epsilon_ztc_model_artifact(
    checkpoint_path: str | Path,
    destination: str | Path,
    *,
    dataset_identity: str,
) -> PublishedFrozenEpsilonZTCModelArtifact:
    """Copy exact checkpoint bytes under the executing clean revision."""

    producer_revision = _clean_committed_repository_revision()
    source = Path(checkpoint_path).expanduser().resolve()
    directory = Path(destination).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint_destination = (
        directory / FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB
    )
    (
        checkpoint_sha256,
        checkpoint_byte_length,
        checkpoint_envelope,
    ) = _copy_checkpoint_blob(source, checkpoint_destination)
    model = _model_authority_from_checkpoint_envelope(
        checkpoint_envelope,
        checkpoint_sha256,
        producer_revision,
    )
    manifest = FrozenEpsilonZTCModelArtifactManifest(
        model=model,
        checkpoint_blob=FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB,
        checkpoint_byte_length=checkpoint_byte_length,
    )
    manifest_bytes = (
        json.dumps(
            frozen_epsilon_ztc_model_artifact_manifest_mapping(manifest),
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    if len(manifest_bytes) > MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BYTES:
        raise ValueError(
            "frozen epsilon-ZTC model manifest exceeds its bounded size"
        )
    manifest_path = directory / FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB
    write_bytes_atomic(manifest_path, manifest_bytes)
    descriptor = make_dataset_descriptor(
        dataset_identity,
        (
            DatasetBlobDescriptor(
                FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB,
                hashlib.sha256(manifest_bytes).hexdigest(),
                len(manifest_bytes),
            ),
            DatasetBlobDescriptor(
                FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB,
                checkpoint_sha256,
                checkpoint_byte_length,
            ),
        ),
    )
    descriptor_path = directory / FROZEN_EPSILON_ZTC_MODEL_DESCRIPTOR_FILE
    descriptor_bytes = (
        json.dumps(dataset_descriptor_mapping(descriptor), indent=2) + "\n"
    ).encode("utf-8")
    _clean_committed_repository_revision(producer_revision)
    write_bytes_atomic(descriptor_path, descriptor_bytes)
    return PublishedFrozenEpsilonZTCModelArtifact(
        directory,
        descriptor_path,
        descriptor,
        manifest,
    )


__all__ = [
    "FROZEN_EPSILON_ZTC_MODEL_DESCRIPTOR_FILE",
    "PublishedFrozenEpsilonZTCModelArtifact",
    "publish_checkpoint_frozen_epsilon_ztc_model_artifact",
]
