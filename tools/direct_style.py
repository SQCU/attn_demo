"""Explicit error-return operations for orchestration steps."""

from __future__ import annotations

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
