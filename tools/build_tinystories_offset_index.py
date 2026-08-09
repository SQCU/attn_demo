#!/usr/bin/env python3
"""Explicitly build offsets and identities for authoritative TinyStories bytes."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.tinystories_corpus_index import (  # noqa: E402
    TINYSTORIES_CORPUS_INDEX_FORMAT,
    sanitize_tinystories_text,
)


STORY_SEPARATOR = b"<|endoftext|>"
MINIMUM_STORY_BYTES = 20


def _write_array(path: Path, values: object, dtype: str) -> None:
    np.asarray(values, dtype=dtype).tofile(path)


def _canonical_identity(raw_text: bytes) -> bytes | None:
    canonical = sanitize_tinystories_text(
        raw_text.decode("utf-8", errors="replace")
    ).encode("utf-8")
    if len(canonical) < MINIMUM_STORY_BYTES:
        return None
    return hashlib.sha256(canonical).digest()


def _build_mirror(source: Path) -> tuple[list[tuple[int, int]], list[bytes], int, str]:
    spans: list[tuple[int, int]] = []
    identities: list[bytes] = []
    digest = hashlib.sha256()
    pending = bytearray()
    pending_start = 0
    with source.open("rb", buffering=0) as stream:
        while chunk := stream.read(1 << 24):
            digest.update(chunk)
            pending.extend(chunk)
            while (boundary := pending.find(STORY_SEPARATOR)) >= 0:
                identity = _canonical_identity(bytes(pending[:boundary]))
                if identity is not None:
                    spans.append((pending_start, pending_start + boundary))
                    identities.append(identity)
                consumed = boundary + len(STORY_SEPARATOR)
                del pending[:consumed]
                pending_start += consumed
        if pending:
            identity = _canonical_identity(bytes(pending))
            if identity is not None:
                spans.append((pending_start, pending_start + len(pending)))
                identities.append(identity)
    return spans, identities, source.stat().st_size, digest.hexdigest()


def _build_rewrites(
    source: Path,
) -> tuple[
    list[tuple[int, int]], list[bytes], list[int], list[int], int, str
]:
    spans: list[tuple[int, int]] = []
    identities: list[bytes] = []
    variants: list[int] = []
    depths: list[int] = []
    digest = hashlib.sha256()
    line_start = 0
    with source.open("rb", buffering=0) as stream:
        for line in stream:
            digest.update(line)
            line_stop = line_start + len(line)
            if line.strip():
                record = json.loads(line)
                for variant, level in enumerate(record["levels"]):
                    identity = _canonical_identity(
                        str(level["text"]).encode("utf-8")
                    )
                    if identity is not None:
                        spans.append((line_start, line_stop))
                        identities.append(identity)
                        variants.append(variant)
                        depths.append(int(level["depth"]))
            line_start = line_stop
    return (
        spans,
        identities,
        variants,
        depths,
        source.stat().st_size,
        digest.hexdigest(),
    )


def _write_family(
    destination: Path,
    name: str,
    spans: list[tuple[int, int]],
    identities: list[bytes],
    variants: list[int],
    depths: list[int],
) -> dict[str, object]:
    filenames = {
        "spans_file": f"{name}.spans.i64",
        "identities_file": f"{name}.identities.u8",
        "variants_file": f"{name}.variants.i32",
        "depths_file": f"{name}.depths.i32",
    }
    _write_array(destination / filenames["spans_file"], spans, "<i8")
    _write_array(
        destination / filenames["identities_file"],
        [tuple(identity) for identity in identities],
        "u1",
    )
    _write_array(destination / filenames["variants_file"], variants, "<i4")
    _write_array(destination / filenames["depths_file"], depths, "<i4")
    return {"entry_count": len(spans), **filenames}


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("mirror", type=Path)
    parser.add_argument("rewrites", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    mirror = arguments.mirror.expanduser().resolve(strict=True)
    rewrites = arguments.rewrites.expanduser().resolve(strict=True)
    destination = arguments.destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)

    mirror_spans, mirror_ids, mirror_size, mirror_sha = _build_mirror(mirror)
    (
        rewrite_spans,
        rewrite_ids,
        rewrite_variants,
        rewrite_depths,
        rewrite_size,
        rewrite_sha,
    ) = _build_rewrites(rewrites)
    if not mirror_spans or not rewrite_spans:
        raise ValueError("TinyStories index requires nonempty mirror and rewrite families")

    mirror_manifest = _write_family(
        destination,
        "mirror",
        mirror_spans,
        mirror_ids,
        [-1] * len(mirror_spans),
        [-1] * len(mirror_spans),
    )
    rewrite_manifest = _write_family(
        destination,
        "rewrite",
        rewrite_spans,
        rewrite_ids,
        rewrite_variants,
        rewrite_depths,
    )
    manifest = {
        "format": TINYSTORIES_CORPUS_INDEX_FORMAT,
        "family_sampling": "uniform_then_uniform_within_family",
        "mirror": {
            **mirror_manifest,
            "source_byte_size": mirror_size,
            "source_sha256": mirror_sha,
            "content_identity": "sha256_canonical_text",
        },
        "rewrite": {
            **rewrite_manifest,
            "source_byte_size": rewrite_size,
            "source_sha256": rewrite_sha,
            "content_identity": "sha256_canonical_selected_level_text",
            "span_semantics": "full_jsonl_record_plus_rewrite_variant",
        },
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
