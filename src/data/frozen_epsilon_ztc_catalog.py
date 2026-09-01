"""Content-addressed frozen epsilon-ZTC edge-field artifacts.

The existing dataset descriptor/service is the only catalog and transport.
One artifact contains a strict JSON manifest and one contiguous little-endian
float32 payload.  Every manifest member names one immutable source document
and one complete-layout/topology digest; payload rows follow that document's
present ``child_positions`` order exactly.

This module owns artifact publication, lookup, bounded range acquisition,
digest verification, and binding to caller-owned topology.  It owns no budget,
PDF, selector, source case, graph copy, or estimator implementation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
import os
from pathlib import Path
import sys
from types import MappingProxyType
from typing import NamedTuple

import torch

from .basis_rows import PackedBasisGraphField
from .dataset_service import (
    DatasetBlobDescriptor,
    DatasetByteRange,
    DatasetClient,
    DatasetDescriptor,
    DatasetDiscoveryConfig,
    cpu_tensor_byte_view,
    dataset_descriptor_from_mapping,
    dataset_descriptor_mapping,
    make_dataset_descriptor,
    open_dataset_client,
    read_dataset_blob,
    read_dataset_ranges,
    valid_sha256_identity,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    split_complete_task_basis_document_layouts,
)
from .immutable_artifact_identity import (
    FrozenEpsilonZTCModelAuthority,
    canonical_immutable_tensor_product_sha256,
    frozen_epsilon_ztc_model_authority_from_mapping,
    strict_immutable_artifact_json_loads,
)


FROZEN_EPSILON_ZTC_CATALOG_MANIFEST_FORMAT = (
    "frozen_epsilon_ztc_edge_field_catalog_v2"
)
FROZEN_EPSILON_ZTC_FIELD_PAYLOAD_FORMAT = (
    "float32_le_log_critical_epsilon_positive_precision_e2_v1"
)
FROZEN_EPSILON_ZTC_MANIFEST_BLOB = "frozen_epsilon_ztc_manifest.json"
FROZEN_EPSILON_ZTC_FIELD_BLOB = "frozen_epsilon_ztc_fields.f32le"
FROZEN_EPSILON_ZTC_DESCRIPTOR_FILE = "dataset_descriptor.json"
_MAXIMUM_DOCUMENT_FIELD_BYTES = 512 * 1024 * 1024
_MAXIMUM_MANIFEST_BYTES = 64 * 1024 * 1024
_MAXIMUM_DOCUMENT_COUNT = 65536
_FIELD_TRANSFER_COVER_BYTES = 8 * 1024 * 1024


def _unique_descriptor_blob(
    descriptor: DatasetDescriptor,
    name: str,
) -> DatasetBlobDescriptor:
    match tuple(blob for blob in descriptor.blobs if blob.name == name):
        case (blob,):
            return blob
        case ():
            raise ValueError(
                f"frozen epsilon-ZTC dataset has no blob {name!r}"
            )
        case duplicates:
            raise ValueError(
                "frozen epsilon-ZTC dataset repeats blob "
                f"{name!r}: {duplicates!r}"
            )


def _strict_catalog_descriptor(
    values: Mapping[str, object],
) -> DatasetDescriptor:
    match values:
        case {
            "format": str(),
            "identity": str() as identity,
            "digest": str() as digest,
            "blobs": list() as blob_values,
            **remaining,
        } if not remaining and bool(identity) and valid_sha256_identity(digest):
            pass
        case _:
            raise TypeError(
                "frozen epsilon-ZTC dataset descriptor has an invalid outer "
                f"schema: {values!r}"
            )
    for blob in blob_values:
        match blob:
            case {
                "name": str() as name,
                "sha256": str() as sha256,
                "byte_length": int() as byte_length,
                **remaining,
            } if (
                not remaining
                and bool(name)
                and valid_sha256_identity(sha256)
                and type(byte_length) is int
                and byte_length >= 0
            ):
                pass
            case _:
                raise TypeError(
                    "frozen epsilon-ZTC dataset descriptor has an invalid blob "
                    f"schema: {blob!r}"
                )
    descriptor = dataset_descriptor_from_mapping(values)
    match (
        dict(values) == dataset_descriptor_mapping(descriptor),
        bool(descriptor.identity),
        len(descriptor.blobs) == 2,
        all(
            blob.byte_length >= 0 and valid_sha256_identity(blob.sha256)
            for blob in descriptor.blobs
        ),
    ):
        case True, True, True, True:
            pass
        case _:
            raise TypeError(
                "frozen epsilon-ZTC dataset descriptor is not the exact "
                f"two-blob schema: {values!r}"
            )
    _unique_descriptor_blob(descriptor, FROZEN_EPSILON_ZTC_MANIFEST_BLOB)
    _unique_descriptor_blob(descriptor, FROZEN_EPSILON_ZTC_FIELD_BLOB)
    return descriptor


class FrozenEpsilonZTCSourceDocumentIdentity(NamedTuple):
    """All immutable operands identifying one document field."""

    source_member_name: str
    source_identity: int
    source_member_authority_sha256: str
    complete_layout_topology_sha256: str


class FrozenEpsilonZTCDocumentEntry(NamedTuple):
    """One document slice in the catalog payload."""

    identity: FrozenEpsilonZTCSourceDocumentIdentity
    edge_count: int
    byte_offset: int
    byte_length: int
    sha256: str


class FrozenEpsilonZTCCatalogManifest(NamedTuple):
    """Strict source-neutral manifest for one frozen model authority."""

    model: FrozenEpsilonZTCModelAuthority
    payload_blob: str
    payload_format: str
    payload_sha256: str
    payload_byte_length: int
    documents: tuple[FrozenEpsilonZTCDocumentEntry, ...]


class FrozenEpsilonZTCCatalogReference(NamedTuple):
    """Pure-data field-catalog identity resolved independently of replicas."""

    dataset: DatasetDescriptor
    expected_model: FrozenEpsilonZTCModelAuthority


class FrozenEpsilonZTCCatalog(NamedTuple):
    """Verified catalog metadata paired with its dataset client."""

    dataset: DatasetClient
    manifest: FrozenEpsilonZTCCatalogManifest
    document_entries_by_identity: Mapping[
        FrozenEpsilonZTCSourceDocumentIdentity,
        FrozenEpsilonZTCDocumentEntry,
    ]


class FrozenEpsilonZTCDocumentField(NamedTuple):
    """One field ready for immutable catalog publication."""

    identity: FrozenEpsilonZTCSourceDocumentIdentity
    values: torch.Tensor


class PublishedFrozenEpsilonZTCCatalog(NamedTuple):
    directory: Path
    descriptor_path: Path
    descriptor: DatasetDescriptor
    manifest: FrozenEpsilonZTCCatalogManifest


def _frozen_epsilon_ztc_source_document_identities_from_local_layouts(
    *,
    source_member_name: str,
    source_identities: tuple[int, ...],
    source_member_authority_sha256: str,
    local_layouts: tuple[CompleteTaskBasisDocumentLayout, ...],
) -> tuple[FrozenEpsilonZTCSourceDocumentIdentity, ...]:
    match (
        type(source_member_name) is str and bool(source_member_name),
        all(type(source_identity) is int for source_identity in source_identities),
        valid_sha256_identity(source_member_authority_sha256),
        len(source_identities) == len(local_layouts),
    ):
        case True, True, True, True:
            pass
        case relation:
            raise ValueError(
                "frozen epsilon-ZTC packed identities require one literal "
                "source identity per document and one canonical source-member "
                f"authority digest; got {relation!r}"
            )
    return tuple(
        FrozenEpsilonZTCSourceDocumentIdentity(
            source_member_name,
            source_identity,
            source_member_authority_sha256,
            canonical_immutable_tensor_product_sha256(local_layout),
        )
        for source_identity, local_layout in zip(
            source_identities,
            local_layouts,
            strict=True,
        )
    )


def frozen_epsilon_ztc_source_document_identities(
    *,
    source_member_name: str,
    source_identities: tuple[int, ...],
    source_member_authority_sha256: str,
    complete_layout: CompleteTaskBasisDocumentLayout,
) -> tuple[FrozenEpsilonZTCSourceDocumentIdentity, ...]:
    """Bind every packed document through one shared local-layout split."""

    return _frozen_epsilon_ztc_source_document_identities_from_local_layouts(
        source_member_name=source_member_name,
        source_identities=source_identities,
        source_member_authority_sha256=source_member_authority_sha256,
        local_layouts=split_complete_task_basis_document_layouts(
            complete_layout
        ),
    )


def frozen_epsilon_ztc_catalog_reference_from_mapping(
    values: Mapping[str, object],
) -> FrozenEpsilonZTCCatalogReference:
    """Parse one exact content-addressed field-catalog reference."""

    match values:
        case {
            "case": "content_addressed_blobs_v1",
            "descriptor": Mapping() as descriptor,
            "expected_model": Mapping() as expected_model,
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    return FrozenEpsilonZTCCatalogReference(
                        _strict_catalog_descriptor(descriptor),
                        frozen_epsilon_ztc_model_authority_from_mapping(
                            expected_model
                        ),
                    )
    raise TypeError(f"unsupported frozen epsilon-ZTC field catalog {values!r}")


def frozen_epsilon_ztc_catalog_reference_mapping(
    reference: FrozenEpsilonZTCCatalogReference,
) -> dict[str, object]:
    """Serialize one exact content-addressed field-catalog reference."""

    descriptor = _strict_catalog_descriptor(
        dataset_descriptor_mapping(reference.dataset)
    )
    model = frozen_epsilon_ztc_model_authority_from_mapping(
        reference.expected_model._asdict()
    )
    return {
        "case": "content_addressed_blobs_v1",
        "descriptor": dataset_descriptor_mapping(descriptor),
        "expected_model": dict(model._asdict()),
    }


def _document_identity_from_mapping(
    values: Mapping[str, object],
) -> FrozenEpsilonZTCSourceDocumentIdentity:
    match values:
        case {
            "source_member_name": str() as source_member_name,
            "source_identity": int() as source_identity,
            "source_member_authority_sha256": str() as source_member_digest,
            "complete_layout_topology_sha256": str() as topology_digest,
            **remaining,
        }:
            match tuple(remaining):
                case () if (
                    bool(source_member_name)
                    and type(source_identity) is int
                    and valid_sha256_identity(source_member_digest)
                    and valid_sha256_identity(topology_digest)
                ):
                    return FrozenEpsilonZTCSourceDocumentIdentity(
                        source_member_name,
                        source_identity,
                        source_member_digest,
                        topology_digest,
                    )
    raise TypeError(f"unsupported frozen epsilon-ZTC document identity {values!r}")


def _document_entry_from_mapping(
    values: Mapping[str, object],
) -> FrozenEpsilonZTCDocumentEntry:
    match values:
        case {
            "identity": Mapping() as identity,
            "edge_count": int() as edge_count,
            "byte_offset": int() as byte_offset,
            "byte_length": int() as byte_length,
            "sha256": str() as sha256,
            **remaining,
        }:
            match tuple(remaining):
                case () if (
                    type(edge_count) is int
                    and type(byte_offset) is int
                    and type(byte_length) is int
                    and valid_sha256_identity(sha256)
                ):
                    return FrozenEpsilonZTCDocumentEntry(
                        _document_identity_from_mapping(identity),
                        edge_count,
                        byte_offset,
                        byte_length,
                        sha256,
                    )
    raise TypeError(f"unsupported frozen epsilon-ZTC document entry {values!r}")


def frozen_epsilon_ztc_catalog_manifest_from_mapping(
    values: Mapping[str, object],
) -> FrozenEpsilonZTCCatalogManifest:
    """Parse the exact catalog schema and reject every undeclared field."""

    match values:
        case {
            "format": "frozen_epsilon_ztc_edge_field_catalog_v2",
            "model": Mapping() as model,
            "payload": {
                "blob": str() as payload_blob,
                "format": (
                    "float32_le_log_critical_epsilon_positive_precision_e2_v1"
                ),
                "sha256": str() as payload_sha256,
                "byte_length": int() as payload_byte_length,
                **payload_remaining,
            },
            "documents": list() as documents,
            **remaining,
        }:
            match tuple(remaining), tuple(payload_remaining):
                case (), ():
                    manifest = FrozenEpsilonZTCCatalogManifest(
                        model=frozen_epsilon_ztc_model_authority_from_mapping(
                            model
                        ),
                        payload_blob=payload_blob,
                        payload_format=FROZEN_EPSILON_ZTC_FIELD_PAYLOAD_FORMAT,
                        payload_sha256=payload_sha256,
                        payload_byte_length=payload_byte_length,
                        documents=tuple(
                            _document_entry_from_mapping(document)
                            for document in documents
                        ),
                    )
                    _validate_frozen_epsilon_ztc_manifest(manifest)
                    return manifest
    raise TypeError(f"unsupported frozen epsilon-ZTC catalog manifest {values!r}")


def frozen_epsilon_ztc_catalog_manifest_mapping(
    manifest: FrozenEpsilonZTCCatalogManifest,
) -> dict[str, object]:
    """Publish the sole JSON schema accepted by the catalog loader."""

    return {
        "format": FROZEN_EPSILON_ZTC_CATALOG_MANIFEST_FORMAT,
        "model": dict(manifest.model._asdict()),
        "payload": {
            "blob": manifest.payload_blob,
            "format": manifest.payload_format,
            "sha256": manifest.payload_sha256,
            "byte_length": manifest.payload_byte_length,
        },
        "documents": [
            {
                "identity": dict(document.identity._asdict()),
                **{
                    name: value
                    for name, value in document._asdict().items()
                    if name != "identity"
                },
            }
            for document in manifest.documents
        ],
    }


def _validate_frozen_epsilon_ztc_manifest(
    manifest: FrozenEpsilonZTCCatalogManifest,
) -> None:
    frozen_epsilon_ztc_model_authority_from_mapping(manifest.model._asdict())
    match manifest.documents:
        case ():
            raise ValueError("frozen epsilon-ZTC catalog contains no documents")
        case documents if len(documents) > _MAXIMUM_DOCUMENT_COUNT:
            raise ValueError(
                "frozen epsilon-ZTC catalog exceeds its document-count bound: "
                f"{len(documents)}"
            )
        case _:
            pass
    match (
        valid_sha256_identity(manifest.payload_sha256),
        type(manifest.payload_byte_length) is int,
        manifest.payload_byte_length >= 0,
    ):
        case True, True, True:
            pass
        case _:
            raise ValueError("frozen epsilon-ZTC catalog payload identity is invalid")
    expected_offset = 0
    identities = set()
    for document in manifest.documents:
        match _document_identity_from_mapping(document.identity._asdict()):
            case identity if identity == document.identity:
                pass
            case _:
                raise ValueError(
                    "frozen epsilon-ZTC catalog contains an invalid document "
                    f"identity: {document.identity!r}"
                )
        match document.identity in identities:
            case True:
                raise ValueError(
                    "frozen epsilon-ZTC catalog contains duplicate document "
                    f"identity {document.identity!r}"
                )
            case False:
                identities.add(document.identity)
        expected_length = document.edge_count * 2 * 4
        match (
            document.edge_count >= 0,
            document.byte_offset == expected_offset,
            document.byte_length == expected_length,
            document.byte_length <= _MAXIMUM_DOCUMENT_FIELD_BYTES,
        ):
            case True, True, True, True:
                expected_offset += document.byte_length
            case _:
                raise ValueError(
                    "frozen epsilon-ZTC document payload relation is not one "
                    f"contiguous E x 2 float32 slice: {document!r}"
                )
    match (
        manifest.payload_blob == FROZEN_EPSILON_ZTC_FIELD_BLOB,
        manifest.payload_format == FROZEN_EPSILON_ZTC_FIELD_PAYLOAD_FORMAT,
        manifest.payload_byte_length == expected_offset,
    ):
        case True, True, True:
            pass
        case _:
            raise ValueError(
                "frozen epsilon-ZTC manifest payload does not match its "
                "document slices"
            )


def publish_frozen_epsilon_ztc_catalog(
    directory: str | Path,
    *,
    dataset_identity: str,
    model: FrozenEpsilonZTCModelAuthority,
    documents: Iterable[FrozenEpsilonZTCDocumentField],
    maximum_document_field_bytes: int = (
        _MAXIMUM_DOCUMENT_FIELD_BYTES
    ),
) -> PublishedFrozenEpsilonZTCCatalog:
    """Write one Mac-local catalog, atomically publishing its descriptor last."""

    match (
        sys.platform,
        sys.byteorder,
        type(maximum_document_field_bytes) is int
        and 0 < maximum_document_field_bytes <= _MAXIMUM_DOCUMENT_FIELD_BYTES,
        type(dataset_identity) is str and bool(dataset_identity),
    ):
        case "darwin", "little", True, True:
            pass
        case platform, byte_order, bounded, identified:
            raise RuntimeError(
                "frozen epsilon-ZTC catalog publication requires Mac-local "
                "little-endian artifact authority, an in-format field bound, "
                f"and a nonempty identity; got {(platform, byte_order, bounded, identified)!r}"
            )
    parsed_model = frozen_epsilon_ztc_model_authority_from_mapping(
        model._asdict()
    )
    match parsed_model == model:
        case True:
            pass
        case False:
            raise ValueError(
                "frozen epsilon-ZTC publication model authority is not "
                f"canonical: {model!r}"
            )
    destination = Path(directory).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    payload_path = destination / FROZEN_EPSILON_ZTC_FIELD_BLOB
    entries = []
    payload_digest = hashlib.sha256()
    byte_offset = 0
    with payload_path.open("xb") as payload_stream:
        for document in documents:
            match len(entries) < _MAXIMUM_DOCUMENT_COUNT:
                case True:
                    pass
                case False:
                    raise ValueError(
                        "frozen epsilon-ZTC publication exceeds its "
                        "document-count bound"
                    )
            match _document_identity_from_mapping(document.identity._asdict()):
                case identity if identity == document.identity:
                    pass
                case _:
                    raise ValueError(
                        "frozen epsilon-ZTC publication received an invalid "
                        f"document identity: {document.identity!r}"
                    )
            match tuple(document.values.shape):
                case (edge_count, 2):
                    pass
                case shape:
                    raise ValueError(
                        "frozen epsilon-ZTC field payload must have shape E x 2, "
                        f"got {shape!r}"
                    )
            field_byte_count = edge_count * 2 * 4
            match field_byte_count <= maximum_document_field_bytes:
                case True:
                    pass
                case False:
                    raise ValueError(
                        "frozen epsilon-ZTC document field exceeds its explicit "
                        f"byte bound: {field_byte_count} > "
                        f"{maximum_document_field_bytes}"
                    )
            cover_rows = max(1, _FIELD_TRANSFER_COVER_BYTES // (2 * 4))
            host_cover = torch.empty(
                (min(edge_count, cover_rows), 2),
                dtype=torch.float32,
                device="cpu",
                pin_memory=(
                    edge_count > 0 and document.values.device.type == "cuda"
                ),
            )
            slice_digest = hashlib.sha256()
            for row_begin in range(0, edge_count, cover_rows):
                row_end = min(row_begin + cover_rows, edge_count)
                retained = host_cover[: row_end - row_begin]
                source_cover = document.values[
                    row_begin:row_end
                ].detach().to(dtype=torch.float32)
                retained.copy_(
                    source_cover,
                    non_blocking=source_cover.device.type == "cuda",
                )
                match source_cover.device.type:
                    case "cuda":
                        torch.cuda.current_stream(
                            source_cover.device
                        ).synchronize()
                    case _:
                        pass
                match (
                    bool(torch.isfinite(retained).all()),
                    bool((retained[:, 1] > 0).all()),
                ):
                    case True, True:
                        pass
                    case _:
                        raise ValueError(
                            "frozen epsilon-ZTC publication received a "
                            "nonfinite field value or nonpositive precision: "
                            f"{document.identity!r}"
                        )
                payload = cpu_tensor_byte_view(
                    retained.view(torch.uint8)
                ).view
                slice_digest.update(payload)
                payload_digest.update(payload)
                payload_stream.write(payload)
                del source_cover, retained, payload
            entries.append(
                FrozenEpsilonZTCDocumentEntry(
                    identity=document.identity,
                    edge_count=edge_count,
                    byte_offset=byte_offset,
                    byte_length=field_byte_count,
                    sha256=slice_digest.hexdigest(),
                )
            )
            byte_offset += field_byte_count
            del host_cover, document
        payload_stream.flush()
        os.fsync(payload_stream.fileno())
    manifest = FrozenEpsilonZTCCatalogManifest(
        model=model,
        payload_blob=FROZEN_EPSILON_ZTC_FIELD_BLOB,
        payload_format=FROZEN_EPSILON_ZTC_FIELD_PAYLOAD_FORMAT,
        payload_sha256=payload_digest.hexdigest(),
        payload_byte_length=byte_offset,
        documents=tuple(entries),
    )
    _validate_frozen_epsilon_ztc_manifest(manifest)
    manifest_bytes = (
        json.dumps(
            frozen_epsilon_ztc_catalog_manifest_mapping(manifest),
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    match len(manifest_bytes) <= _MAXIMUM_MANIFEST_BYTES:
        case True:
            pass
        case False:
            raise ValueError(
                "frozen epsilon-ZTC manifest exceeds its format byte bound: "
                f"{len(manifest_bytes)}"
            )
    manifest_path = destination / FROZEN_EPSILON_ZTC_MANIFEST_BLOB
    with manifest_path.open("xb") as manifest_stream:
        manifest_stream.write(manifest_bytes)
        manifest_stream.flush()
        os.fsync(manifest_stream.fileno())
    descriptor = make_dataset_descriptor(
        dataset_identity,
        (
            DatasetBlobDescriptor(
                FROZEN_EPSILON_ZTC_MANIFEST_BLOB,
                hashlib.sha256(manifest_bytes).hexdigest(),
                len(manifest_bytes),
            ),
            DatasetBlobDescriptor(
                FROZEN_EPSILON_ZTC_FIELD_BLOB,
                manifest.payload_sha256,
                manifest.payload_byte_length,
            ),
        ),
    )
    descriptor_path = destination / FROZEN_EPSILON_ZTC_DESCRIPTOR_FILE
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
    os.replace(pending_descriptor_path, descriptor_path)
    directory_descriptor = os.open(destination, os.O_RDONLY)
    try:
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)
    return PublishedFrozenEpsilonZTCCatalog(
        destination,
        descriptor_path,
        descriptor,
        manifest,
    )


def open_frozen_epsilon_ztc_catalog(
    reference: FrozenEpsilonZTCCatalogReference,
    discovery_configuration: DatasetDiscoveryConfig,
) -> FrozenEpsilonZTCCatalog:
    """Resolve and verify one catalog through the ordinary dataset service."""

    retained_reference = frozen_epsilon_ztc_catalog_reference_from_mapping(
        frozen_epsilon_ztc_catalog_reference_mapping(reference)
    )
    descriptor = retained_reference.dataset
    expected_model = retained_reference.expected_model
    dataset = open_dataset_client(descriptor, discovery_configuration)
    manifest_descriptor = _unique_descriptor_blob(
        descriptor,
        FROZEN_EPSILON_ZTC_MANIFEST_BLOB,
    )
    match manifest_descriptor.byte_length <= _MAXIMUM_MANIFEST_BYTES:
        case True:
            pass
        case False:
            raise ValueError(
                "frozen epsilon-ZTC manifest exceeds its format byte bound: "
                f"{manifest_descriptor.byte_length}"
            )
    manifest_bytes = read_dataset_blob(
        dataset,
        FROZEN_EPSILON_ZTC_MANIFEST_BLOB,
        maximum_byte_length=_MAXIMUM_MANIFEST_BYTES,
    )
    match (
        len(manifest_bytes) == manifest_descriptor.byte_length,
        hashlib.sha256(manifest_bytes).hexdigest() == manifest_descriptor.sha256,
    ):
        case True, True:
            pass
        case _:
            raise ValueError("frozen epsilon-ZTC manifest bytes failed verification")
    manifest = frozen_epsilon_ztc_catalog_manifest_from_mapping(
        strict_immutable_artifact_json_loads(manifest_bytes)
    )
    match manifest.model == expected_model:
        case True:
            pass
        case False:
            raise ValueError(
                "frozen epsilon-ZTC catalog model authority differs from the "
                f"configured authority: {manifest.model!r} != {expected_model!r}"
            )
    payload_descriptor = _unique_descriptor_blob(
        descriptor,
        FROZEN_EPSILON_ZTC_FIELD_BLOB,
    )
    match (
        payload_descriptor.sha256 == manifest.payload_sha256,
        payload_descriptor.byte_length == manifest.payload_byte_length,
    ):
        case True, True:
            return FrozenEpsilonZTCCatalog(
                dataset,
                manifest,
                MappingProxyType(
                    {
                        document.identity: document
                        for document in manifest.documents
                    }
                ),
            )
        case _:
            raise ValueError(
                "frozen epsilon-ZTC payload descriptor differs from manifest"
            )


def bind_frozen_epsilon_ztc_edge_fields(
    catalog: FrozenEpsilonZTCCatalog,
    *,
    source_member_name: str,
    source_identities: tuple[int, ...],
    source_member_authority_sha256: str,
    complete_layout: CompleteTaskBasisDocumentLayout,
    device: torch.device | str,
    maximum_document_field_bytes: int = (
        _MAXIMUM_DOCUMENT_FIELD_BYTES
    ),
    transfer_cover_bytes: int = _FIELD_TRANSFER_COVER_BYTES,
) -> PackedBasisGraphField:
    """Bind semantic identities and load their exact packed CSR edge field."""

    match sys.byteorder:
        case "little":
            pass
        case byte_order:
            raise RuntimeError(
                "frozen epsilon-ZTC payload decoding requires little endian, "
                f"got {byte_order!r}"
            )
    document_count = complete_layout.prepared.rows.document_offsets.shape[0] - 1
    match (
        len(source_identities) == document_count,
        type(maximum_document_field_bytes) is int
        and 0 < maximum_document_field_bytes <= _MAXIMUM_DOCUMENT_FIELD_BYTES,
        type(transfer_cover_bytes) is int
        and 2 * 4 <= transfer_cover_bytes <= _FIELD_TRANSFER_COVER_BYTES,
    ):
        case True, True, True:
            pass
        case relation:
            raise ValueError(
                "frozen epsilon-ZTC packed binding requires one identity per "
                "document and in-format field/cover byte bounds: "
                f"{relation!r}"
            )
    index = complete_layout.topology.index
    child_nodes = index.child_positions
    local_layouts = split_complete_task_basis_document_layouts(complete_layout)
    identities = _frozen_epsilon_ztc_source_document_identities_from_local_layouts(
        source_member_name=source_member_name,
        source_identities=source_identities,
        source_member_authority_sha256=source_member_authority_sha256,
        local_layouts=local_layouts,
    )
    entries = []
    for identity, local_layout in zip(
        identities,
        local_layouts,
        strict=True,
    ):
        match catalog.document_entries_by_identity.get(identity):
            case FrozenEpsilonZTCDocumentEntry() as entry:
                pass
            case None:
                raise KeyError(
                    "frozen epsilon-ZTC catalog has no exact document identity "
                    f"{identity!r}"
                )
        match entry.byte_length <= maximum_document_field_bytes:
            case True:
                pass
            case False:
                raise ValueError(
                    "frozen epsilon-ZTC document field exceeds its explicit "
                    f"byte bound: {entry.byte_length} > "
                    f"{maximum_document_field_bytes}"
                )
        local_edge_count = local_layout.topology.index.child_positions.shape[0]
        match entry.edge_count == local_edge_count:
            case True:
                entries.append(entry)
            case False:
                raise ValueError(
                    "frozen epsilon-ZTC catalog edge count differs from its "
                    "digest-bound document topology"
                )
    match sum(entry.edge_count for entry in entries) == child_nodes.shape[0]:
        case True:
            pass
        case False:
            raise ValueError(
                "frozen epsilon-ZTC document fields do not cover the packed "
                "complete topology"
            )
    target_device = torch.device(device)
    packed = torch.empty(
        (child_nodes.shape[0], 2),
        dtype=torch.float32,
        device=target_device,
    )
    cover_rows = max(1, transfer_cover_bytes // (2 * 4))
    host_cover = torch.empty(
        (min(child_nodes.shape[0], cover_rows), 2),
        dtype=torch.float32,
        device="cpu",
        pin_memory=(child_nodes.numel() > 0 and target_device.type == "cuda"),
    )
    output_begin = 0
    for entry in entries:
        slice_digest = hashlib.sha256()
        for row_begin in range(0, entry.edge_count, cover_rows):
            row_end = min(row_begin + cover_rows, entry.edge_count)
            retained = host_cover[: row_end - row_begin]
            byte_destination = retained.view(torch.uint8)
            read_dataset_ranges(
                catalog.dataset,
                (
                    DatasetByteRange(
                        catalog.manifest.payload_blob,
                        entry.byte_offset + row_begin * 2 * 4,
                        (row_end - row_begin) * 2 * 4,
                    ),
                ),
                (byte_destination,),
            )
            payload = cpu_tensor_byte_view(byte_destination).view
            slice_digest.update(payload)
            match (
                bool(torch.isfinite(retained).all()),
                bool((retained[:, 1] > 0).all()),
            ):
                case True, True:
                    pass
                case _:
                    raise ValueError(
                        "frozen epsilon-ZTC payload contains a nonfinite field "
                        "value or nonpositive precision: "
                        f"{entry.identity!r}"
                    )
            packed[
                output_begin + row_begin : output_begin + row_end
            ].copy_(
                retained,
                non_blocking=target_device.type == "cuda",
            )
            match target_device.type:
                case "cuda":
                    torch.cuda.current_stream(target_device).synchronize()
                case _:
                    pass
        match slice_digest.hexdigest() == entry.sha256:
            case True:
                output_begin += entry.edge_count
            case False:
                raise ValueError(
                    "frozen epsilon-ZTC document payload failed digest "
                    f"verification: {entry.identity!r}"
                )
    return PackedBasisGraphField(packed, index, child_nodes)


__all__ = [
    "FROZEN_EPSILON_ZTC_CATALOG_MANIFEST_FORMAT",
    "FROZEN_EPSILON_ZTC_DESCRIPTOR_FILE",
    "FROZEN_EPSILON_ZTC_FIELD_BLOB",
    "FROZEN_EPSILON_ZTC_FIELD_PAYLOAD_FORMAT",
    "FROZEN_EPSILON_ZTC_MANIFEST_BLOB",
    "FrozenEpsilonZTCCatalog",
    "FrozenEpsilonZTCCatalogManifest",
    "FrozenEpsilonZTCCatalogReference",
    "FrozenEpsilonZTCDocumentEntry",
    "FrozenEpsilonZTCDocumentField",
    "FrozenEpsilonZTCSourceDocumentIdentity",
    "PublishedFrozenEpsilonZTCCatalog",
    "bind_frozen_epsilon_ztc_edge_fields",
    "frozen_epsilon_ztc_catalog_manifest_from_mapping",
    "frozen_epsilon_ztc_catalog_manifest_mapping",
    "frozen_epsilon_ztc_catalog_reference_from_mapping",
    "frozen_epsilon_ztc_catalog_reference_mapping",
    "frozen_epsilon_ztc_source_document_identities",
    "open_frozen_epsilon_ztc_catalog",
    "publish_frozen_epsilon_ztc_catalog",
]
