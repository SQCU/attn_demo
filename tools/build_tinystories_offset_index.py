#!/usr/bin/env python3
"""Stream an offsets-only index over authoritative TinyStories bytes."""

from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import BinaryIO


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.tinystories_corpus_index import (  # noqa: E402
    TINYSTORIES_CORPUS_INDEX_FORMAT,
    sanitize_tinystories_text,
)


STORY_SEPARATOR = b"<|endoftext|>"
MINIMUM_STORY_BYTES = 20
I64_PAIR = struct.Struct("<qq")
I32 = struct.Struct("<i")


class _FamilyWriter:
    """Four fixed-width streams; memory is independent of entry count."""

    def __init__(self, destination: Path, name: str, stack: ExitStack) -> None:
        self.name = name
        self._filenames = {
            "spans": f"{name}.spans.i64",
            "identities": f"{name}.identities.u8",
            "variants": f"{name}.variants.i32",
            "depths": f"{name}.depths.i32",
        }
        self._streams: dict[str, BinaryIO] = {
            field: stack.enter_context((destination / filename).open("xb"))
            for field, filename in self._filenames.items()
        }
        self._digests = {
            field: hashlib.sha256() for field in self._filenames
        }
        self._byte_sizes = {field: 0 for field in self._filenames}
        self.entry_count = 0

    def _write(self, field: str, payload: bytes) -> None:
        self._streams[field].write(payload)
        self._digests[field].update(payload)
        self._byte_sizes[field] += len(payload)

    def write(
        self,
        start: int,
        stop: int,
        identity: bytes,
        variant: int,
        depth: int,
    ) -> None:
        self._write("spans", I64_PAIR.pack(start, stop))
        self._write("identities", identity)
        self._write("variants", I32.pack(variant))
        self._write("depths", I32.pack(depth))
        self.entry_count += 1

    def manifest(self) -> dict[str, object]:
        artifacts: dict[str, object] = {"entry_count": self.entry_count}
        for field, filename in self._filenames.items():
            artifacts[f"{field}_file"] = filename
            artifacts[f"{field}_byte_size"] = self._byte_sizes[field]
            artifacts[f"{field}_sha256"] = self._digests[field].hexdigest()
        return artifacts


def _canonical_identity(raw_text: bytes) -> bytes | None:
    canonical = sanitize_tinystories_text(
        raw_text.decode("utf-8", errors="replace")
    ).encode("utf-8")
    if len(canonical) < MINIMUM_STORY_BYTES:
        return None
    return hashlib.sha256(canonical).digest()


def _build_mirror(source: Path, output: _FamilyWriter) -> tuple[int, str]:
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
                    output.write(
                        pending_start,
                        pending_start + boundary,
                        identity,
                        -1,
                        -1,
                    )
                consumed = boundary + len(STORY_SEPARATOR)
                del pending[:consumed]
                pending_start += consumed
        if pending:
            identity = _canonical_identity(bytes(pending))
            if identity is not None:
                output.write(
                    pending_start,
                    pending_start + len(pending),
                    identity,
                    -1,
                    -1,
                )
    return source.stat().st_size, digest.hexdigest()


def _build_rewrites(source: Path, output: _FamilyWriter) -> tuple[int, str]:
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
                        output.write(
                            line_start,
                            line_stop,
                            identity,
                            variant,
                            int(level["depth"]),
                        )
            line_start = line_stop
    return source.stat().st_size, digest.hexdigest()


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

    with ExitStack() as stack:
        mirror_output = _FamilyWriter(destination, "mirror", stack)
        rewrite_output = _FamilyWriter(destination, "rewrite", stack)
        mirror_size, mirror_sha = _build_mirror(mirror, mirror_output)
        rewrite_size, rewrite_sha = _build_rewrites(rewrites, rewrite_output)
        if mirror_output.entry_count == 0 or rewrite_output.entry_count == 0:
            raise ValueError(
                "TinyStories index requires nonempty mirror and rewrite families"
            )
        manifest = {
            "format": TINYSTORIES_CORPUS_INDEX_FORMAT,
            "family_sampling": "uniform_then_uniform_within_family",
            "mirror": {
                **mirror_output.manifest(),
                "source_byte_size": mirror_size,
                "source_sha256": mirror_sha,
                "content_identity": "sha256_canonical_text",
            },
            "rewrite": {
                **rewrite_output.manifest(),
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
