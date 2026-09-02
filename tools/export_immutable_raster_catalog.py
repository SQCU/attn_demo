#!/usr/bin/env python3
"""Publish an explicit native-raster manifest as one immutable v3 catalog."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
from pathlib import Path
import sys
from typing import NamedTuple, TypeVar

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifact_publication import (  # noqa: E402
    atomic_binary_publication,
    file_sha256,
    write_json_atomic,
)
from src.data.dataset_service import (  # noqa: E402
    DatasetBlobDescriptor,
    make_dataset_descriptor,
    publish_dataset_descriptor,
)
from src.data.immutable_artifact_identity import (  # noqa: E402
    valid_sha256_identity,
)
from src.data.raster_catalog_source import (  # noqa: E402
    RASTER_CATALOG_FORMAT,
    RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW,
    RASTER_CATALOG_MEMBER_ENCODING,
    RASTER_CATALOG_PAYLOAD_BLOB,
    RASTER_CATALOG_RGB_PRESENTATION,
    RASTER_CATALOG_SAMPLE_MAPPING,
    RasterCatalogMemberEncoding,
)
from src.literal_json import literal_json_loads  # noqa: E402


CATALOG_BLOB = "raster_catalog.json"
SOURCE_MANIFEST_FORMAT = "attn_demo_immutable_raster_source_manifest_v1"
_T = TypeVar("_T")


class RasterSourceRGBPresentation(NamedTuple):
    """One explicit source-authored scalar-lane to RGB functional."""

    scalar_lane_positions: tuple[int, int, int]


class RasterSourceMember(NamedTuple):
    """One immutable native raster named by an external source manifest."""

    ordinal: int
    path: Path
    sha256: str
    byte_length: int
    height: int
    width: int
    encoding: RasterCatalogMemberEncoding
    rgb_presentation: RasterSourceRGBPresentation
    provenance: Mapping[str, object]


class RasterSourceManifest(NamedTuple):
    """Location-bearing publication input; its path field is not published."""

    title: str
    provenance: Mapping[str, object]
    members: tuple[RasterSourceMember, ...]


def _positive_integer(value: object, scope: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{scope} must be a positive integer")
    return value


def _nonnegative_integer(value: object, scope: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{scope} must be a nonnegative integer")
    return value


def _source_member(
    manifest_directory: Path,
    expected_ordinal: int,
    values: object,
) -> RasterSourceMember:
    match values:
        case {
            "ordinal": ordinal_value,
            "path": str() as path_value,
            "sha256": str() as sha256,
            "byte_length": byte_length_value,
            "height": height_value,
            "width": width_value,
            "encoding": {
                "case": "pillow_interleaved_uint8_v1",
                "image_format": str() as image_format,
                "image_mode": str() as image_mode,
                "amplitude_law": "interleaved_uint8_divide_255_v1",
                "runtime_scalar_count": runtime_scalar_count_value,
                **encoding_remaining,
            },
            "rgb_presentation": {
                "case": "scalar_lane_positions_to_rgb_v1",
                "scalar_lane_positions": [
                    red_lane_value,
                    green_lane_value,
                    blue_lane_value,
                ],
                **presentation_remaining,
            },
            "provenance": Mapping() as provenance,
            **remaining,
        } if not remaining and not encoding_remaining and not presentation_remaining:
            pass
        case malformed:
            raise TypeError(
                f"unsupported raster source member {expected_ordinal}: {malformed!r}"
            )
    ordinal = _nonnegative_integer(ordinal_value, "raster source member ordinal")
    byte_length = _positive_integer(
        byte_length_value,
        "raster source member byte length",
    )
    height = _positive_integer(height_value, "raster source member height")
    width = _positive_integer(width_value, "raster source member width")
    runtime_scalar_count = _positive_integer(
        runtime_scalar_count_value,
        "raster source member scalar count",
    )
    lane_positions = tuple(
        _nonnegative_integer(value, "raster source RGB presentation lane")
        for value in (red_lane_value, green_lane_value, blue_lane_value)
    )
    if (
        ordinal != expected_ordinal
        or not path_value
        or not valid_sha256_identity(sha256)
        or not image_format
        or not image_mode
        or not provenance
        or any(lane >= runtime_scalar_count for lane in lane_positions)
    ):
        raise ValueError(
            f"raster source member {expected_ordinal} authority is invalid"
        )
    unresolved_path = Path(path_value).expanduser()
    path = (
        unresolved_path
        if unresolved_path.is_absolute()
        else manifest_directory / unresolved_path
    ).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"raster source member is not a file: {path}")
    return RasterSourceMember(
        ordinal,
        path,
        sha256,
        byte_length,
        height,
        width,
        RasterCatalogMemberEncoding(
            image_format,
            image_mode,
            RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW,
            runtime_scalar_count,
        ),
        RasterSourceRGBPresentation(lane_positions),
        provenance,
    )


def _source_manifest(path: Path, payload: bytes) -> RasterSourceManifest:
    match literal_json_loads(payload):
        case {
            "format": "attn_demo_immutable_raster_source_manifest_v1",
            "title": str() as title,
            "provenance": Mapping() as provenance,
            "member_count": member_count_value,
            "members": list() as member_values,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported raster source manifest {malformed!r}")
    member_count = _positive_integer(
        member_count_value,
        "raster source manifest member count",
    )
    if not title or not provenance or member_count != len(member_values):
        raise ValueError("raster source manifest authority is invalid")
    return RasterSourceManifest(
        title,
        provenance,
        tuple(
            _source_member(path.parent, ordinal, values)
            for ordinal, values in enumerate(member_values)
        ),
    )


def _verify_native_member(member: RasterSourceMember) -> None:
    if member.path.stat().st_size != member.byte_length:
        raise ValueError(
            f"raster source member {member.ordinal} transport identity differs"
        )
    with Image.open(member.path) as image:
        image.load()
        encoding = member.encoding
        if (
            image.format != encoding.image_format
            or image.mode != encoding.image_mode
            or image.height != member.height
            or image.width != member.width
            or len(image.tobytes())
            != member.height * member.width * encoding.runtime_scalar_count
        ):
            raise ValueError(
                f"raster source member {member.ordinal} differs from its "
                "declared native interleaved-uint8 encoding"
            )


def _compact_foreign_key(value: _T, table: list[_T]) -> int:
    try:
        return table.index(value)
    except ValueError:
        table.append(value)
        return len(table) - 1


def _publish(
    manifest_path: Path,
    destination: Path,
    dataset_identity: str,
) -> Path:
    manifest_payload = manifest_path.read_bytes()
    manifest = _source_manifest(manifest_path, manifest_payload)
    destination.mkdir(parents=True, exist_ok=False)
    encodings: list[RasterCatalogMemberEncoding] = []
    presentations: list[RasterSourceRGBPresentation] = []
    members = []
    payload_path = destination / RASTER_CATALOG_PAYLOAD_BLOB
    payload_digest = hashlib.sha256()
    payload_byte_offset = 0
    with atomic_binary_publication(payload_path) as payload:
        for member in manifest.members:
            _verify_native_member(member)
            encoding_ordinal = _compact_foreign_key(member.encoding, encodings)
            presentation_ordinal = _compact_foreign_key(
                member.rgb_presentation,
                presentations,
            )
            member_digest = hashlib.sha256()
            streamed_byte_length = 0
            with member.path.open("rb") as source_payload:
                while chunk := source_payload.read(1024 * 1024):
                    payload.write(chunk)
                    payload_digest.update(chunk)
                    member_digest.update(chunk)
                    streamed_byte_length += len(chunk)
            if (
                streamed_byte_length != member.byte_length
                or member_digest.hexdigest() != member.sha256
            ):
                raise ValueError(
                    f"raster source member {member.ordinal} transport identity "
                    "differs"
                )
            members.append(
                {
                    "ordinal": member.ordinal,
                    "byte_offset": payload_byte_offset,
                    "byte_length": member.byte_length,
                    "sha256": member.sha256,
                    "height": member.height,
                    "width": member.width,
                    "encoding_ordinal": encoding_ordinal,
                    "rgb_presentation_ordinal": presentation_ordinal,
                    "provenance": dict(member.provenance),
                }
            )
            payload_byte_offset += member.byte_length
    payload_sha256 = payload_digest.hexdigest()
    if (
        payload_path.stat().st_size != payload_byte_offset
        or file_sha256(payload_path) != payload_sha256
    ):
        raise OSError("published raster payload differs from streamed bytes")
    catalog_path = destination / CATALOG_BLOB
    write_json_atomic(
        catalog_path,
        {
            "format": RASTER_CATALOG_FORMAT,
            "dataset_identity": dataset_identity,
            "source_manifest": {
                "format": SOURCE_MANIFEST_FORMAT,
                "sha256": hashlib.sha256(manifest_payload).hexdigest(),
                "title": manifest.title,
                "provenance": dict(manifest.provenance),
                "member_count": len(manifest.members),
            },
            "sample_mapping": RASTER_CATALOG_SAMPLE_MAPPING,
            "payload_blob": {
                "name": RASTER_CATALOG_PAYLOAD_BLOB,
                "sha256": payload_sha256,
                "byte_length": payload_byte_offset,
            },
            "encodings": [
                {
                    "ordinal": ordinal,
                    "case": RASTER_CATALOG_MEMBER_ENCODING,
                    "image_format": encoding.image_format,
                    "image_mode": encoding.image_mode,
                    "amplitude_law": encoding.amplitude_law,
                    "runtime_scalar_count": encoding.runtime_scalar_count,
                }
                for ordinal, encoding in enumerate(encodings)
            ],
            "rgb_presentations": [
                {
                    "ordinal": ordinal,
                    "case": RASTER_CATALOG_RGB_PRESENTATION,
                    "scalar_lane_positions": list(
                        presentation.scalar_lane_positions
                    ),
                }
                for ordinal, presentation in enumerate(presentations)
            ],
            "members": members,
        },
        indent=2,
    )
    catalog_blob = DatasetBlobDescriptor(
        CATALOG_BLOB,
        file_sha256(catalog_path),
        catalog_path.stat().st_size,
    )
    published = publish_dataset_descriptor(
        destination,
        make_dataset_descriptor(
            dataset_identity,
            (
                catalog_blob,
                DatasetBlobDescriptor(
                    RASTER_CATALOG_PAYLOAD_BLOB,
                    payload_sha256,
                    payload_byte_offset,
                ),
            ),
        ),
    )
    return published.descriptor_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--dataset-identity", required=True)
    arguments = parser.parse_args()
    manifest = arguments.manifest.expanduser().resolve(strict=True)
    destination = arguments.destination.expanduser().resolve()
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError("raster replicas must remain outside the source checkout")
    if not arguments.dataset_identity:
        raise ValueError("raster dataset identity must be nonempty")
    print(_publish(manifest, destination, arguments.dataset_identity))


match __name__:
    case "__main__":
        main()
    case _:
        pass
