#!/usr/bin/env python3
"""Export the proven TinyStories blobs into one flat external replica."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifact_publication import (  # noqa: E402
    atomic_binary_publication,
    file_sha256,
)
from src.data.dataset_service import (  # noqa: E402
    DatasetBlobDescriptor,
    make_dataset_descriptor,
    publish_dataset_descriptor,
)
from src.data.tinystories_corpus import (  # noqa: E402
    TINYSTORIES_CORPUS_MANIFEST_BLOB,
    TINYSTORIES_CORPUS_MANIFEST_IDENTITY,
    TINYSTORIES_MIRROR_BLOB,
    TINYSTORIES_REWRITE_BLOB,
)
from src.data.tinystories_glyph_coverage import (  # noqa: E402
    TINYSTORIES_GLYPH_MANIFEST_BLOB,
    TINYSTORIES_GLYPH_MANIFEST_IDENTITY,
)
from src.literal_json import literal_json_loads  # noqa: E402


def _verified_manifest(path: Path, expected_sha256: str) -> Mapping[str, object]:
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"historical TinyStories manifest identity differs: {path}")
    match literal_json_loads(path.read_bytes()):
        case Mapping() as values:
            return values
        case malformed:
            raise TypeError(f"historical TinyStories manifest is malformed: {malformed!r}")


def _copy_verified(
    source: Path,
    destination: Path,
    descriptor: DatasetBlobDescriptor,
) -> None:
    if source.stat().st_size != descriptor.byte_length:
        raise ValueError(f"historical TinyStories blob identity differs: {source}")
    digest = hashlib.sha256()
    copied = 0
    with source.open("rb") as reader, atomic_binary_publication(
        destination / descriptor.name
    ) as writer:
        while block := reader.read(8 * 1024 * 1024):
            digest.update(block)
            writer.write(block)
            copied += len(block)
        if copied != descriptor.byte_length or digest.hexdigest() != descriptor.sha256:
            raise ValueError(
                f"historical TinyStories blob identity differs: {source}"
            )


def _described_file(
    name: str,
    source: Path,
    sha256: str,
    byte_length: int | None = None,
) -> tuple[DatasetBlobDescriptor, Path]:
    return (
        DatasetBlobDescriptor(
            name,
            sha256,
            source.stat().st_size if byte_length is None else byte_length,
        ),
        source,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--vine-review", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    arguments = parser.parse_args()
    destination = arguments.destination.expanduser().resolve()
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError("TinyStories replicas must remain outside the source checkout")
    destination.mkdir(parents=True, exist_ok=False)
    vine = arguments.vine_review.expanduser().resolve(strict=True)
    mirror = arguments.mirror.expanduser().resolve(strict=True)
    corpus_root = vine / "data/indexes/tinystories_train_byte_spans_v4"
    glyph_root = vine / "data/indexes/tinystories_glyph_coverage_pillow_basic_v1"
    rewrite = vine / "data/splits/scheherazade.jsonl"
    corpus_manifest_path = corpus_root / "manifest.json"
    glyph_manifest_path = glyph_root / "manifest.json"
    corpus_manifest = _verified_manifest(
        corpus_manifest_path, TINYSTORIES_CORPUS_MANIFEST_IDENTITY
    )
    glyph_manifest = _verified_manifest(
        glyph_manifest_path, TINYSTORIES_GLYPH_MANIFEST_IDENTITY
    )
    declared: list[tuple[DatasetBlobDescriptor, Path]] = [
        _described_file(
            TINYSTORIES_CORPUS_MANIFEST_BLOB,
            corpus_manifest_path,
            TINYSTORIES_CORPUS_MANIFEST_IDENTITY,
        ),
        _described_file(
            TINYSTORIES_GLYPH_MANIFEST_BLOB,
            glyph_manifest_path,
            TINYSTORIES_GLYPH_MANIFEST_IDENTITY,
        ),
    ]
    match corpus_manifest:
        case {
            "mirror": Mapping() as mirror_values,
            "rewrite": Mapping() as rewrite_values,
        }:
            families = (
                (mirror_values, mirror, TINYSTORIES_MIRROR_BLOB),
                (rewrite_values, rewrite, TINYSTORIES_REWRITE_BLOB),
            )
        case malformed:
            raise TypeError(
                "historical TinyStories corpus manifest is malformed: "
                f"{malformed!r}"
            )
    for values, source, name in families:
        declared.append(
            _described_file(
                name,
                source,
                str(values["source_sha256"]),
                int(values["source_byte_size"]),
            )
        )
        for field in ("spans", "identities", "variants", "depths"):
            blob_name = str(values[f"{field}_file"])
            declared.append(
                _described_file(
                    blob_name,
                    corpus_root / blob_name,
                    str(values[f"{field}_sha256"]),
                    int(values[f"{field}_byte_size"]),
                )
            )
    match glyph_manifest:
        case {"arrays": Mapping() as arrays}:
            pass
        case malformed:
            raise TypeError(
                "historical TinyStories glyph manifest is malformed: "
                f"{malformed!r}"
            )
    for values in arrays.values():
        if not isinstance(values, Mapping):
            raise TypeError(
                f"historical TinyStories glyph slab is malformed: {values!r}"
            )
        blob_name = str(values["file"])
        declared.append(
            _described_file(
                blob_name,
                glyph_root / blob_name,
                str(values["sha256"]),
                int(values["byte_size"]),
            )
        )
    names = tuple(descriptor.name for descriptor, _ in declared)
    if len(names) != len(set(names)):
        raise ValueError(f"TinyStories replica blob names are not unique: {names!r}")
    for descriptor, source in declared:
        _copy_verified(source, destination, descriptor)
    published = publish_dataset_descriptor(
        destination,
        make_dataset_descriptor(
            "attn_demo_tinystories_text_source_v1",
            tuple(descriptor for descriptor, _ in declared),
        ),
    )
    print(published.descriptor_path)


match __name__:
    case "__main__":
        main()
    case _:
        pass
