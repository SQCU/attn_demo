"""The one durable publication transaction for local artifact files."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import BinaryIO, TypeVar


Publication = TypeVar("Publication")


def bytes_sha256(payload: bytes | bytearray | memoryview) -> str:
    """Return the lowercase SHA-256 hex digest of an in-memory byte buffer."""

    return hashlib.sha256(payload).hexdigest()


def canonical_json_dumps(values: object) -> str:
    """Serialize one exact JSON product with mapping order removed."""

    return json.dumps(
        values,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 identity of one file through bounded reads."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def flush_file_durable(handle) -> None:
    """Flush one open stream through its underlying file descriptor."""

    handle.flush()
    os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def atomic_binary_publication(path: str | Path) -> Iterator[BinaryIO]:
    """Yield one pending stream and atomically publish its durable bytes."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, pending_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".pending",
    )
    pending = Path(pending_name)
    try:
        with os.fdopen(descriptor, "w+b") as handle:
            yield handle
            flush_file_durable(handle)
        os.replace(pending, output)
        _fsync_directory(output.parent)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


@contextmanager
def atomic_path_publication(path: str | Path) -> Iterator[Path]:
    """Yield one suffix-preserving path for an external artifact producer."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, pending_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.stem}.",
        suffix=f".pending{output.suffix}",
    )
    os.close(descriptor)
    pending = Path(pending_name)
    try:
        yield pending
        with pending.open("rb") as handle:
            flush_file_durable(handle)
        os.replace(pending, output)
        _fsync_directory(output.parent)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


def publish_file_atomic(
    path: str | Path,
    writer: Callable[[BinaryIO], Publication],
) -> Publication:
    """Durably publish bytes produced by ``writer`` as one atomic file."""

    with atomic_binary_publication(path) as handle:
        return writer(handle)


def write_bytes_atomic(path: str | Path, value: bytes) -> None:
    publish_file_atomic(path, lambda handle: handle.write(value))


def write_text_atomic(path: str | Path, value: str) -> None:
    write_bytes_atomic(path, value.encode("utf-8"))


def write_json_atomic(path: str | Path, value, indent: int = 1) -> None:
    write_text_atomic(
        path,
        json.dumps(value, indent=indent, allow_nan=False) + "\n",
    )


__all__ = [
    "atomic_binary_publication",
    "atomic_path_publication",
    "bytes_sha256",
    "canonical_json_dumps",
    "flush_file_durable",
    "file_sha256",
    "publish_file_atomic",
    "write_bytes_atomic",
    "write_json_atomic",
    "write_text_atomic",
]
