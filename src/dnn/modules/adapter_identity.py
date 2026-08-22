"""Immutable adapter identity and batch/cache isolation primitives.

The hot path carries an integer adapter slot.  The full root/version identity
is resolved once at admission and remains part of the prefix/KV-cache key.
Publication and retirement are infrequent control-plane operations; token
execution never constructs strings or takes the slot-table lock.
"""

from __future__ import annotations

from hashlib import sha256
from threading import Lock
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


class AdapterSlotTable:
    """Copy-on-write adapter slots with refcounted retirement.

    This lock is only used while publishing, retaining, or retiring adapters;
    the model hot path receives the integer slot from admission and does not
    call this object.
    """

    def __init__(self, capacity: int):
        if int(capacity) < 1:
            raise ValueError("adapter slot capacity must be positive")
        self._capacity = int(capacity)
        self._lock = Lock()
        self._slots: dict[str, int] = {}
        self._references: dict[str, int] = {}
        self._free = list(range(self._capacity - 1, -1, -1))

    def publish(self, adapter: AdapterIdentity) -> int:
        """Publish an immutable adapter and return its stable integer slot."""
        with self._lock:
            current = self._slots.get(adapter.full_id)
            if current is not None:
                return current
            if not self._free:
                raise RuntimeError("no retired adapter slot is available")
            slot = self._free.pop()
            self._slots[adapter.full_id] = slot
            self._references[adapter.full_id] = 0
            return slot

    def retain(self, adapter_id: str) -> int:
        with self._lock:
            if adapter_id not in self._slots:
                raise KeyError(adapter_id)
            self._references[adapter_id] += 1
            return self._slots[adapter_id]

    def release(self, adapter_id: str) -> None:
        with self._lock:
            count = self._references.get(adapter_id)
            if count is None or count < 1:
                raise KeyError(adapter_id)
            self._references[adapter_id] = count - 1

    def retire(self, adapter_id: str) -> int | None:
        with self._lock:
            slot = self._slots.get(adapter_id)
            if slot is None:
                return None
            if self._references[adapter_id] != 0:
                raise RuntimeError("cannot retire an adapter with active sequences")
            del self._slots[adapter_id]
            del self._references[adapter_id]
            self._free.append(slot)
            return slot


__all__ = [
    "AdapterBatchGroups",
    "AdapterIdentity",
    "AdapterSlotTable",
    "adapter_cache_key",
    "group_adapter_ids",
    "make_adapter_identity",
]
