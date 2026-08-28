"""Direct-style mechanisms, written once, imported by every driver.

House style: functions receive values and RETURN values — results,
errors, and reports travel in return values, never by mutating a dict
behind the caller's back, never bolted onto a function object as an
attribute, never threaded through an ad-hoc callback. Where a framework
imposes a callback boundary (torch.compile backends, forward hooks),
the adapter at that boundary stays thin and everything inside it is a
pure function of its arguments, so the mechanism — error formatting,
stage composition, provenance — is written once here and applied along
any composition of function-consuming or function-returning functions.

Why this module exists: the architecture review found the alternative
growing in our own files — the error channel re-invented with drifting
truncations, reports smuggled out of closures via attributes, record
dicts mutated at a distance. Any file composing our functions imports
its mechanisms from here, so a reader of any two of our files sees
direct style as the house pattern, not accidental continuation passing.
"""

from __future__ import annotations

from pathlib import Path

import json
import os
import resource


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


def admit_open_file_capacity(requested: int) -> int:
    """Raise this process's soft descriptor limit and return the admitted value."""

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    bounded = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
    admitted = max(soft, bounded)
    resource.setrlimit(resource.RLIMIT_NOFILE, (admitted, hard))
    return admitted


def write_json_atomic(path, value, indent: int = 1) -> None:
    """Publish a JSON artifact atomically: sibling pending file + os.replace.

    The one write mechanism for ledgered artifacts (the publish step of
    sample_benchmark_callgraphs.ledger_append, factored out): a crash
    mid-write leaves the previous artifact intact, never a truncated one.
    The pending file is a sibling of ``path`` so the replace stays on one
    filesystem.
    """

    write_text_atomic(path, json.dumps(value, indent=indent) + "\n")


def error_string(error: BaseException, limit: int = 300) -> str:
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
        return None, error_string(error)


def staged(record: dict, *stages):
    """Thread a record through ``(label, step)`` stages, direct style.

    Each step takes the record-so-far and returns a dict of new fields;
    ``staged`` merges them into a NEW record (the input is never
    mutated). The first failing stage stops the chain and lands its
    labeled error in ``record["error"]``. One mechanism for every
    driver body: composition, error channel, and failure provenance
    (which stage) written once instead of per-driver try/except blocks.
    """

    for label, step in stages:
        fields, error = attempt(step, record)
        if error is not None:
            return {**record, "error": f"{label}: {error}"}
        record = {**record, **(fields or {})}
    return record
