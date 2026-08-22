"""Immutable adapter identity and batch/cache isolation primitives.

The hot path carries an integer adapter slot.  The full root/version identity
is resolved once at admission and remains part of the prefix/KV-cache key.
Publication and retirement are infrequent control-plane operations; token
execution never constructs strings or takes the slot-table lock.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Iterable, NamedTuple


_SEPARATOR = ":"


class AdapterIdentity(NamedTuple):
    root_id: str
    version: str
    full_id: str
    cache_id: str


class AdapterBatchGroups(NamedTuple):
    unique_ids: tuple[str, ...]
    inverse: tuple[int, ...]


def make_adapter_identity(root_id: str, version: str) -> AdapterIdentity:
    """Create the immutable identity used by admission, batching, and cache."""
    root = str(root_id).strip()
    revision = str(version).strip()
    if not root or not revision or _SEPARATOR in root:
        raise ValueError("adapter root_id/version must be non-empty and unambiguous")
    full = f"{root}{_SEPARATOR}{revision}"
    digest = sha256(full.encode("utf-8")).hexdigest()
    return AdapterIdentity(root, revision, full, digest)


def adapter_cache_key(
    model_identity: str,
    tokenizer_identity: str,
    adapter: AdapterIdentity,
) -> tuple[str, str, str]:
    """Return the complete prefix/KV cache namespace.

    The full adapter ID is intentionally retained in addition to the digest;
    the digest is only an index component and never the semantic authority.
    """
    return (str(model_identity), str(tokenizer_identity), adapter.full_id)


def group_adapter_ids(ids: Iterable[str]) -> AdapterBatchGroups:
    """Group a batch by full adapter ID with stable first-seen ordering."""
    positions: dict[str, int] = {}
    unique: list[str] = []
    inverse: list[int] = []
    for value in ids:
        key = str(value)
        position = positions.get(key)
        if position is None:
            position = len(unique)
            positions[key] = position
            unique.append(key)
        inverse.append(position)
    return AdapterBatchGroups(tuple(unique), tuple(inverse))


__all__ = [
    "AdapterBatchGroups",
    "AdapterIdentity",
    "adapter_cache_key",
    "group_adapter_ids",
    "make_adapter_identity",
]
