"""Shared atomic publication and explicit error-return operations."""

from __future__ import annotations

from pathlib import Path

import json
import os


def write_text_atomic(path, value: str) -> None:
    """Publish text through one flushed sibling and an atomic replace."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(f".{output.name}.pending")
    with pending.open("w") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, output)


def write_json_atomic(path, value, indent: int = 1) -> None:
    """Publish a JSON artifact atomically: sibling pending file + os.replace.

    The one write mechanism for ledgered artifacts (the publish step of
    sample_benchmark_callgraphs.ledger_append, factored out): a crash
    mid-write leaves the previous artifact intact, never a truncated one.
    The pending file is a sibling of ``path`` so the replace stays on one
    filesystem.
    """

    write_text_atomic(path, json.dumps(value, indent=indent) + "\n")


def _error_string(error: BaseException, limit: int = 300) -> str:
    """The error formatter: one shape, one truncation, every ledger row."""

    return f"{type(error).__name__}: {error}"[:limit]


def attempt(step, *args, **kwargs):
    """Run ``step``, returning ``(value, None)`` or ``(None, error_string)``.

    The error channel is part of the return value: callers bind it —
    ``value, error = attempt(...)`` — and decide in their own line of
    code where it lands. Nothing is swallowed and nothing mutates at a
    distance; the except clause below is the channel, not a silencer.
    """

    try:
        return step(*args, **kwargs), None
    except Exception as error:
        return None, _error_string(error)
