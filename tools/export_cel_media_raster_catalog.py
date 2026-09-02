#!/usr/bin/env python3
"""Publish every successful cel-media PNG as one immutable raster catalog."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
import sys
from typing import NamedTuple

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
from src.data.raster_catalog_source import (  # noqa: E402
    RASTER_CATALOG_FORMAT,
    RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW,
    RASTER_CATALOG_MEMBER_ENCODING,
    RASTER_CATALOG_PAYLOAD_BLOB,
    RASTER_CATALOG_RGB_PRESENTATION,
    RASTER_CATALOG_SAMPLE_MAPPING,
)
from src.data.immutable_artifact_identity import (  # noqa: E402
    valid_sha256_identity,
)
from src.literal_json import literal_json_loads  # noqa: E402


CATALOG_BLOB = "raster_catalog.json"


class _CelMediaFrame(NamedTuple):
    """Location-free media provenance plus one manifest frame location."""

    media_ordinal: int
    media_sha256: str
    media_byte_length: int
    media_duration_seconds: float
    video_stream_index: int
    video_stream_width: int
    video_stream_height: int
    video_stream_pixel_format: str
    source_name: str
    requested_timestamp_seconds: float
    sample_index: int


def _manifest(values: bytes) -> Mapping[str, object]:
    match literal_json_loads(values):
        case {
            "format": "cel_media_frame_manifest_v1",
            "title": str() as title,
            "sampling": {
                "kind": "uniform_midpoint_per_media_file",
                "samples_per_file": int() as samples_per_file,
                **sampling_remaining,
            },
            "media_count": media_count,
            "frame_count": frame_count,
            "entries": list() as entries,
            **remaining,
        } if not remaining and not sampling_remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported cel-media frame manifest {malformed!r}")
    if (
        not title
        or type(samples_per_file) is not int
        or samples_per_file <= 0
        or type(media_count) is not int
        or media_count != len(entries)
        or type(frame_count) is not int
        or frame_count < 1
    ):
        raise ValueError("cel-media frame manifest authority is invalid")
    return {
        "title": title,
        "sampling": {
            "kind": "uniform_midpoint_per_media_file",
            "samples_per_file": samples_per_file,
        },
        "media_count": media_count,
        "frame_count": frame_count,
        "entries": entries,
    }


def _successful_frames(
    manifest: Mapping[str, object],
) -> tuple[_CelMediaFrame, ...]:
    selected = []
    declared_frame_count = 0
    for media_ordinal, values in enumerate(manifest["entries"]):
        match values:
            case {
                "status": "ok",
                "title": str() as entry_title,
                "media_path": str(),
                "media_sha256": str() as media_sha256,
                "media_bytes": int() as media_bytes,
                "duration_seconds": duration_seconds,
                "video_stream": {
                    "index": stream_index,
                    "width": stream_width,
                    "height": stream_height,
                    "pix_fmt": str() as stream_pixel_format,
                    **stream_remaining,
                },
                "frames": list() as frames,
                **remaining,
            } if not remaining and not stream_remaining:
                if (
                    entry_title != manifest["title"]
                    or not valid_sha256_identity(media_sha256)
                    or type(media_bytes) is not int
                    or media_bytes <= 0
                    or type(duration_seconds) not in (int, float)
                    or not math.isfinite(duration_seconds)
                    or duration_seconds <= 0.0
                    or type(stream_index) is not int
                    or stream_index < 0
                    or type(stream_width) is not int
                    or stream_width <= 0
                    or type(stream_height) is not int
                    or stream_height <= 0
                    or not stream_pixel_format
                ):
                    raise ValueError(
                        f"successful media entry {media_ordinal} is invalid"
                    )
                declared_frame_count += len(frames)
            case {"status": str() as status, **_failed} if status != "ok":
                continue
            case malformed:
                raise TypeError(
                    f"unsupported cel-media entry {media_ordinal}: {malformed!r}"
                )
        for frame in frames:
            match frame:
                case {
                    "path": str() as path,
                    "requested_timestamp_seconds": timestamp,
                    "sample_index": int() as sample_index,
                    **frame_remaining,
                } if not frame_remaining:
                    pass
                case malformed:
                    raise TypeError(
                        f"unsupported cel-media frame record {malformed!r}"
                    )
            if (
                not path
                or type(timestamp) not in (int, float)
                or not math.isfinite(timestamp)
                or timestamp < 0.0
                or type(sample_index) is not int
                or sample_index < 0
            ):
                raise ValueError("cel-media frame record is invalid")
            selected.append(
                _CelMediaFrame(
                    media_ordinal=media_ordinal,
                    media_sha256=media_sha256,
                    media_byte_length=media_bytes,
                    media_duration_seconds=float(duration_seconds),
                    video_stream_index=stream_index,
                    video_stream_width=stream_width,
                    video_stream_height=stream_height,
                    video_stream_pixel_format=stream_pixel_format,
                    source_name=path,
                    requested_timestamp_seconds=float(timestamp),
                    sample_index=sample_index,
                )
            )
    if declared_frame_count != manifest["frame_count"] or not selected:
        raise ValueError(
            "successful cel-media frames differ from the declared frame count"
        )
    return tuple(selected)


def _source_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve(strict=True)


def _publish(
    manifest_path: Path,
    destination: Path,
    dataset_identity: str,
) -> Path:
    manifest_payload = manifest_path.read_bytes()
    manifest = _manifest(manifest_payload)
    source_frames = _successful_frames(manifest)
    destination.mkdir(parents=True, exist_ok=False)
    members = []
    payload_path = destination / RASTER_CATALOG_PAYLOAD_BLOB
    payload_digest = hashlib.sha256()
    payload_byte_offset = 0
    with atomic_binary_publication(payload_path) as payload:
        for ordinal, frame in enumerate(source_frames):
            source = _source_path(frame.source_name)
            if source.suffix.lower() != ".png":
                raise ValueError(f"cel-media frame is not PNG: {source}")
            with Image.open(source) as image:
                image.load()
                if image.format != "PNG" or image.mode != "RGB":
                    raise ValueError(
                        f"cel-media frame is not native RGB PNG: {source}"
                    )
                width, height = image.size
            member_digest = hashlib.sha256()
            member_byte_length = 0
            with source.open("rb") as source_payload:
                while chunk := source_payload.read(1024 * 1024):
                    payload.write(chunk)
                    payload_digest.update(chunk)
                    member_digest.update(chunk)
                    member_byte_length += len(chunk)
            members.append(
                {
                    "ordinal": ordinal,
                    "byte_offset": payload_byte_offset,
                    "byte_length": member_byte_length,
                    "sha256": member_digest.hexdigest(),
                    "height": height,
                    "width": width,
                    "encoding_ordinal": 0,
                    "rgb_presentation_ordinal": 0,
                    "provenance": {
                        "media_ordinal": frame.media_ordinal,
                        "media_sha256": frame.media_sha256,
                        "media_byte_length": frame.media_byte_length,
                        "media_duration_seconds": frame.media_duration_seconds,
                        "video_stream": {
                            "index": frame.video_stream_index,
                            "width": frame.video_stream_width,
                            "height": frame.video_stream_height,
                            "pixel_format": frame.video_stream_pixel_format,
                        },
                        "requested_timestamp_seconds": (
                            frame.requested_timestamp_seconds
                        ),
                        "sample_index": frame.sample_index,
                    },
                }
            )
            payload_byte_offset += member_byte_length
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
                "format": "cel_media_frame_manifest_v1",
                "sha256": hashlib.sha256(manifest_payload).hexdigest(),
                "title": manifest["title"],
                "sampling": manifest["sampling"],
                "media_count": manifest["media_count"],
            },
            "sample_mapping": RASTER_CATALOG_SAMPLE_MAPPING,
            "payload_blob": {
                "name": RASTER_CATALOG_PAYLOAD_BLOB,
                "sha256": payload_sha256,
                "byte_length": payload_byte_offset,
            },
            "encodings": [
                {
                    "ordinal": 0,
                    "case": RASTER_CATALOG_MEMBER_ENCODING,
                    "image_format": "PNG",
                    "image_mode": "RGB",
                    "amplitude_law": (
                        RASTER_CATALOG_INTERLEAVED_UINT8_AMPLITUDE_LAW
                    ),
                    "runtime_scalar_count": 3,
                }
            ],
            "rgb_presentations": [
                {
                    "ordinal": 0,
                    "case": RASTER_CATALOG_RGB_PRESENTATION,
                    "scalar_lane_positions": [0, 1, 2],
                }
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
    print(
        _publish(
            manifest,
            destination,
            arguments.dataset_identity,
        )
    )


match __name__:
    case "__main__":
        main()
    case _:
        pass
