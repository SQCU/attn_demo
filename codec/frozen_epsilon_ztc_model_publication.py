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

from codec.task_basis_checkpoint_state import (
    finite_checkpoint_model_state,
)
from codec.task_basis_formats import TASK_BASIS_CHECKPOINT_FORMAT
from codec.task_basis_training_contract import (
    task_basis_training_contract_sha256,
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
    canonical_json_sha256,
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

    digest = hashlib.sha256()
    byte_length = 0
    with source_path.open("rb") as source, destination_path.open("x+b") as target:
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
        target.flush()
        os.fsync(target.fileno())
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


def _model_authority_from_checkpoint_envelope(
    envelope: Mapping[str, object],
    checkpoint_sha256: str,
    producer_revision: str,
) -> FrozenEpsilonZTCModelAuthority:
    """Derive authority from the exact immutable bytes being published."""

    match envelope:
        case {
            "format": str() as checkpoint_format,
            "model_state": Mapping() as model_state,
            "training_contract": Mapping() as training_contract,
            "training_contract_sha256": str() as retained_contract_sha256,
        }:
            model_configuration = training_contract.get("model")
        case malformed:
            raise TypeError(
                "frozen epsilon-ZTC checkpoint lacks its model state and "
                f"retained training contract: {malformed!r}"
            )
    match model_configuration:
        case Mapping() as model:
            computed_contract_sha256 = task_basis_training_contract_sha256(
                training_contract
            )
            finite_checkpoint_model_state(model_state)
        case unsupported:
            raise TypeError(
                "frozen epsilon-ZTC checkpoint training contract has no model "
                f"mapping: {unsupported!r}"
            )
    match (
        checkpoint_format == TASK_BASIS_CHECKPOINT_FORMAT,
        retained_contract_sha256 == computed_contract_sha256,
    ):
        case True, True:
            return FrozenEpsilonZTCModelAuthority(
                producer_revision=producer_revision,
                checkpoint_sha256=checkpoint_sha256,
                training_contract_sha256=computed_contract_sha256,
                model_configuration_sha256=canonical_json_sha256(model),
            )
        case _:
            raise ValueError(
                "frozen epsilon-ZTC checkpoint format or retained training "
                "contract digest is invalid"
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
    with manifest_path.open("xb") as manifest_stream:
        manifest_stream.write(manifest_bytes)
        manifest_stream.flush()
        os.fsync(manifest_stream.fileno())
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
    pending_descriptor_path = descriptor_path.with_suffix(".json.pending")
    with pending_descriptor_path.open("x") as descriptor_stream:
        json.dump(
            dataset_descriptor_mapping(descriptor),
            descriptor_stream,
            indent=2,
        )
        descriptor_stream.write("\n")
        descriptor_stream.flush()
        os.fsync(descriptor_stream.fileno())
    _clean_committed_repository_revision(producer_revision)
    os.replace(pending_descriptor_path, descriptor_path)
    directory_descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)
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
