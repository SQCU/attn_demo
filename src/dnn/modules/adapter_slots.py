"""Control-plane adapter slot publication and refcounted retirement."""

from __future__ import annotations

from threading import Lock

from .adapter_identity import AdapterIdentity


class AdapterSlotTable:
    """Copy-on-write adapter slots; token execution uses only integer slots."""

    def __init__(self, capacity: int):
        if int(capacity) < 1:
            raise ValueError("adapter slot capacity must be positive")
        self._lock = Lock()
        self._slots: dict[str, int] = {}
        self._references: dict[str, int] = {}
        self._free = list(range(int(capacity) - 1, -1, -1))

    def publish(self, adapter: AdapterIdentity) -> int:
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


__all__ = ["AdapterSlotTable"]
