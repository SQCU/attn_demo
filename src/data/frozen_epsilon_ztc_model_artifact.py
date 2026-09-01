"""Content-addressed frozen epsilon-ZTC model artifacts.

The artifact retains one checkpoint envelope together with the exact producer,
training-contract, and resolved-model identities required to interpret it.  It
is model authority, not a document-field cache: arbitrary source identities may
be evaluated after the artifact is resolved.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from tempfile import TemporaryFile
from typing import NamedTuple

import torch

from .dataset_service import (
    DatasetBlobDescriptor,
    DatasetByteRange,
    DatasetClient,
    DatasetDescriptor,
    DatasetDiscoveryConfig,
    cpu_tensor_byte_view,
    dataset_descriptor_from_mapping,
    dataset_descriptor_mapping,
    open_dataset_client,
    read_dataset_blob,
    read_dataset_ranges,
)
from .immutable_artifact_identity import (
    FrozenEpsilonZTCModelAuthority,
    frozen_epsilon_ztc_model_authority_from_mapping,
    strict_immutable_artifact_json_loads,
)


FROZEN_EPSILON_ZTC_MODEL_MANIFEST_FORMAT = (
    "frozen_epsilon_ztc_model_artifact_v1"
)
FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB = (
    "frozen_epsilon_ztc_model_manifest.json"
)
FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB = (
    "frozen_epsilon_ztc_model_checkpoint.pt"
)
_CHECKPOINT_RANGE_BYTES = 8 * 1024 * 1024
MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BYTES = 1024 * 1024
MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES = 8 * 1024 * 1024 * 1024


class FrozenEpsilonZTCModelArtifactManifest(NamedTuple):
    """Exact checkpoint location and producer authority within one dataset."""

    model: FrozenEpsilonZTCModelAuthority
    checkpoint_blob: str
    checkpoint_byte_length: int


class FrozenEpsilonZTCModelArtifactReference(NamedTuple):
    """Pure-data configuration identity resolved independently of a replica."""

    dataset: DatasetDescriptor
    expected_model: FrozenEpsilonZTCModelAuthority


class FrozenEpsilonZTCModelArtifactCatalog(NamedTuple):
    """Verified immutable metadata paired with its ordinary dataset client."""

    dataset: DatasetClient
    manifest: FrozenEpsilonZTCModelArtifactManifest
    checkpoint: DatasetBlobDescriptor


def frozen_epsilon_ztc_model_artifact_reference_from_mapping(
    values: Mapping[str, object],
) -> FrozenEpsilonZTCModelArtifactReference:
    """Parse one content-addressed frozen-model reference without opening it."""

    match values:
        case {
            "case": "content_addressed_blobs_v1",
            "descriptor": Mapping() as descriptor,
            "expected_model": Mapping() as expected_model,
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    retained_descriptor = dataset_descriptor_from_mapping(
                        descriptor
                    )
                    match dict(descriptor) == dataset_descriptor_mapping(
                        retained_descriptor
                    ):
                        case True:
                            pass
                        case False:
                            raise TypeError(
                                "frozen epsilon-ZTC model descriptor has "
                                f"undeclared fields: {descriptor!r}"
                            )
                    return FrozenEpsilonZTCModelArtifactReference(
                        retained_descriptor,
                        frozen_epsilon_ztc_model_authority_from_mapping(
                            expected_model
                        ),
                    )
    raise TypeError(f"unsupported frozen epsilon-ZTC model artifact {values!r}")


def frozen_epsilon_ztc_model_artifact_reference_mapping(
    reference: FrozenEpsilonZTCModelArtifactReference,
) -> dict[str, object]:
    """Serialize the exact content-addressed model reference."""

    authority = frozen_epsilon_ztc_model_authority_from_mapping(
        reference.expected_model._asdict()
    )
    return {
        "case": "content_addressed_blobs_v1",
        "descriptor": dataset_descriptor_mapping(reference.dataset),
        "expected_model": dict(authority._asdict()),
    }


def _frozen_epsilon_ztc_model_artifact_manifest_from_mapping(
    values: Mapping[str, object],
) -> FrozenEpsilonZTCModelArtifactManifest:
    """Parse the strict immutable model-artifact manifest schema."""

    match values:
        case {
            "format": "frozen_epsilon_ztc_model_artifact_v1",
            "model": Mapping() as model,
            "checkpoint": {
                "blob": "frozen_epsilon_ztc_model_checkpoint.pt" as checkpoint_blob,
                "byte_length": int() as checkpoint_byte_length,
                **checkpoint_remaining,
            },
            **remaining,
        }:
            match tuple(remaining), tuple(checkpoint_remaining):
                case (), () if (
                    type(checkpoint_byte_length) is int
                    and 0 < checkpoint_byte_length
                    <= MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES
                ):
                    return FrozenEpsilonZTCModelArtifactManifest(
                        frozen_epsilon_ztc_model_authority_from_mapping(
                            model
                        ),
                        checkpoint_blob,
                        checkpoint_byte_length,
                    )
    raise TypeError(
        f"unsupported frozen epsilon-ZTC model manifest {values!r}"
    )


def frozen_epsilon_ztc_model_artifact_manifest_mapping(
    manifest: FrozenEpsilonZTCModelArtifactManifest,
) -> dict[str, object]:
    """Serialize the sole model-artifact manifest schema."""

    authority = frozen_epsilon_ztc_model_authority_from_mapping(
        manifest.model._asdict()
    )
    if (
        manifest.checkpoint_blob != FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB
        or type(manifest.checkpoint_byte_length) is not int
        or not 0 < manifest.checkpoint_byte_length
        <= MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES
    ):
        raise ValueError(
            f"invalid frozen epsilon-ZTC checkpoint declaration {manifest!r}"
        )
    return {
        "format": FROZEN_EPSILON_ZTC_MODEL_MANIFEST_FORMAT,
        "model": dict(authority._asdict()),
        "checkpoint": {
            "blob": manifest.checkpoint_blob,
            "byte_length": manifest.checkpoint_byte_length,
        },
    }


def _unique_blob(
    descriptor: DatasetDescriptor,
    name: str,
) -> DatasetBlobDescriptor:
    match tuple(blob for blob in descriptor.blobs if blob.name == name):
        case (blob,):
            return blob
        case ():
            raise ValueError(
                f"dataset {descriptor.identity!r} has no blob {name!r}"
            )
        case duplicates:
            raise ValueError(
                f"dataset {descriptor.identity!r} repeats blob {name!r}: "
                f"{duplicates!r}"
            )


def open_frozen_epsilon_ztc_model_artifact_catalog(
    reference: FrozenEpsilonZTCModelArtifactReference,
    discovery_configuration: DatasetDiscoveryConfig,
) -> FrozenEpsilonZTCModelArtifactCatalog:
    """Resolve and verify model metadata through the dataset service once."""

    frozen_epsilon_ztc_model_authority_from_mapping(
        reference.expected_model._asdict()
    )
    descriptor_blob_names = tuple(
        blob.name for blob in reference.dataset.blobs
    )
    if descriptor_blob_names != (
        FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB,
        FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB,
    ):
        raise ValueError(
            "frozen epsilon-ZTC model descriptor must contain exactly its "
            f"manifest and checkpoint blobs: {descriptor_blob_names!r}"
        )
    dataset = open_dataset_client(reference.dataset, discovery_configuration)
    manifest_descriptor = _unique_blob(
        reference.dataset,
        FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB,
    )
    manifest_bytes = read_dataset_blob(
        dataset,
        FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB,
        maximum_byte_length=(
            MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BYTES
        ),
    )
    match (
        len(manifest_bytes) == manifest_descriptor.byte_length,
        hashlib.sha256(manifest_bytes).hexdigest()
        == manifest_descriptor.sha256,
    ):
        case True, True:
            manifest = _frozen_epsilon_ztc_model_artifact_manifest_from_mapping(
                strict_immutable_artifact_json_loads(manifest_bytes)
            )
        case _:
            raise ValueError(
                "frozen epsilon-ZTC model manifest bytes failed verification"
            )
    checkpoint = _unique_blob(reference.dataset, manifest.checkpoint_blob)
    match (
        manifest.model == reference.expected_model,
        manifest.checkpoint_blob == FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB,
        manifest.checkpoint_byte_length == checkpoint.byte_length,
        checkpoint.byte_length
        <= MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES,
        manifest.model.checkpoint_sha256 == checkpoint.sha256,
    ):
        case True, True, True, True, True:
            return FrozenEpsilonZTCModelArtifactCatalog(
                dataset,
                manifest,
                checkpoint,
            )
        case _:
            raise ValueError(
                "frozen epsilon-ZTC model artifact differs from its configured "
                "authority or content-addressed checkpoint descriptor"
            )


def load_verified_frozen_epsilon_ztc_checkpoint_envelope(
    catalog: FrozenEpsilonZTCModelArtifactCatalog,
    *,
    pin_memory: bool,
) -> Mapping[str, object]:
    """Acquire exact checkpoint bytes into a bounded, seekable local stream."""

    if not 0 < catalog.checkpoint.byte_length <= (
        MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES
    ):
        raise ValueError(
            "frozen epsilon-ZTC checkpoint is outside its bounded size"
        )
    digest = hashlib.sha256()
    with TemporaryFile(mode="w+b") as checkpoint_stream:
        offset = 0
        while offset < catalog.checkpoint.byte_length:
            byte_length = min(
                _CHECKPOINT_RANGE_BYTES,
                catalog.checkpoint.byte_length - offset,
            )
            destination = torch.empty(
                byte_length,
                dtype=torch.uint8,
                pin_memory=pin_memory,
            )
            read_dataset_ranges(
                catalog.dataset,
                (
                    DatasetByteRange(
                        catalog.checkpoint.name,
                        offset,
                        byte_length,
                    ),
                ),
                (destination,),
            )
            payload = cpu_tensor_byte_view(destination).view
            digest.update(payload)
            if checkpoint_stream.write(payload) != byte_length:
                raise OSError(
                    "frozen epsilon-ZTC checkpoint stream write was partial"
                )
            offset += byte_length
        match (
            offset == catalog.checkpoint.byte_length,
            digest.hexdigest() == catalog.checkpoint.sha256,
        ):
            case True, True:
                checkpoint_stream.seek(0)
            case _:
                raise ValueError(
                    "frozen epsilon-ZTC checkpoint bytes failed verification"
                )
        envelope = torch.load(
            checkpoint_stream,
            map_location="cpu",
            weights_only=True,
        )
    match envelope:
        case Mapping():
            return envelope
        case unsupported:
            raise TypeError(
                "frozen epsilon-ZTC checkpoint envelope is not a mapping: "
                f"{unsupported!r}"
            )


__all__ = [
    "FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BLOB",
    "FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BLOB",
    "FROZEN_EPSILON_ZTC_MODEL_MANIFEST_FORMAT",
    "MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_CHECKPOINT_BYTES",
    "MAXIMUM_FROZEN_EPSILON_ZTC_MODEL_MANIFEST_BYTES",
    "FrozenEpsilonZTCModelArtifactCatalog",
    "FrozenEpsilonZTCModelArtifactManifest",
    "FrozenEpsilonZTCModelArtifactReference",
    "frozen_epsilon_ztc_model_artifact_manifest_mapping",
    "frozen_epsilon_ztc_model_artifact_reference_from_mapping",
    "frozen_epsilon_ztc_model_artifact_reference_mapping",
    "load_verified_frozen_epsilon_ztc_checkpoint_envelope",
    "open_frozen_epsilon_ztc_model_artifact_catalog",
]
