"""The one durable publication transaction for local artifact files."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import tempfile
from typing import BinaryIO, TypeVar


Publication = TypeVar("Publication")


def flush_file_durable(handle) -> None:
    """Flush one open stream through its underlying file descriptor."""

    handle.flush()
    os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_file_atomic(
    path: str | Path,
    writer: Callable[[BinaryIO], Publication],
) -> Publication:
    """Durably replace one file with bytes produced by ``writer``.

    The writer receives a unique binary sibling. Publication flushes and
    fsyncs those bytes, atomically replaces the destination, then fsyncs the
    parent directory which records the replacement.
    """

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
            result = writer(handle)
            flush_file_durable(handle)
        os.replace(pending, output)
        _fsync_directory(output.parent)
        return result
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


def write_bytes_atomic(path: str | Path, value: bytes) -> None:
    publish_file_atomic(path, lambda handle: handle.write(value))


def write_text_atomic(path: str | Path, value: str) -> None:
    write_bytes_atomic(path, value.encode("utf-8"))


def write_json_atomic(path: str | Path, value, indent: int = 1) -> None:
    write_text_atomic(path, json.dumps(value, indent=indent) + "\n")


__all__ = [
    "flush_file_durable",
    "publish_file_atomic",
    "write_bytes_atomic",
    "write_json_atomic",
    "write_text_atomic",
]
