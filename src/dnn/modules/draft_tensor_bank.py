"""Asynchronous copy-on-write tensor publication for online draft policies."""

from __future__ import annotations

from threading import Lock
from typing import Any, Iterable, NamedTuple

from .adapter_identity import AdapterIdentity
from .draft_precision import DraftPrecisionPlan


class DraftPolicyHandle(NamedTuple):
    policy_id: str
    adapter_id: str
    precision_plan_id: str
    tensor_slot: int


class DraftTensorPayload(NamedTuple):
    names: tuple[str, ...]
    tensors: tuple[Any, ...]


class StagedDraftPolicy(NamedTuple):
    handle: DraftPolicyHandle
    ready_event: Any | None


def _copy_payload(
    tensors: Iterable[tuple[str, Any]],
    stream: Any | None,
) -> tuple[DraftTensorPayload, Any | None]:
    """Copy one immutable policy payload, optionally on a CUDA stream."""
    import torch

    ordered = tuple(sorted(tensors, key=lambda item: item[0]))
    names = tuple(name for name, _ in ordered)
    if len(set(names)) != len(names):
        raise ValueError("draft policy tensor names must be unique")
    if stream is None:
        return DraftTensorPayload(names, tuple(tensor.detach().clone() for _, tensor in ordered)), None
    with torch.cuda.stream(stream):
        copied = tuple(tensor.detach().clone() for _, tensor in ordered)
        event = torch.cuda.Event()
        event.record(stream)
    return DraftTensorPayload(names, copied), event


class DraftTensorBank:
    """Double-buffer-compatible policy publication outside the token hot path."""

    def __init__(self, capacity: int):
        if int(capacity) < 2:
            raise ValueError("online draft publication requires at least two slots")
        self._lock = Lock()
        self._free = list(range(int(capacity) - 1, -1, -1))
        self._payloads: list[DraftTensorPayload | None] = [None] * int(capacity)
        self._staged: dict[str, StagedDraftPolicy] = {}
        self._handles: dict[str, DraftPolicyHandle] = {}
        self._references: dict[str, int] = {}
        self._active_by_root: dict[str, str] = {}

    def stage(
        self,
        adapter: AdapterIdentity,
        plan: DraftPrecisionPlan,
        tensors: Iterable[tuple[str, Any]],
        stream: Any | None = None,
    ) -> StagedDraftPolicy:
        payload, event = _copy_payload(tensors, stream)
        policy_id = f"{adapter.full_id}@{plan.full_id}"
        with self._lock:
            if policy_id in self._handles or policy_id in self._staged:
                raise RuntimeError(f"draft policy already exists: {policy_id}")
            if not self._free:
                raise RuntimeError("no retired draft tensor slot is available")
            slot = self._free.pop()
            self._payloads[slot] = payload
            staged = StagedDraftPolicy(
                DraftPolicyHandle(policy_id, adapter.full_id, plan.full_id, slot),
                event,
            )
            self._staged[policy_id] = staged
            return staged

    def activate(self, root_id: str, policy_id: str) -> DraftPolicyHandle:
        with self._lock:
            staged = self._staged.get(policy_id)
            if staged is None:
                raise KeyError(policy_id)
            if staged.ready_event is not None and not staged.ready_event.query():
                raise RuntimeError("draft policy tensor copy is not complete")
            del self._staged[policy_id]
            self._handles[policy_id] = staged.handle
            self._references[policy_id] = 0
            self._active_by_root[str(root_id)] = policy_id
            return staged.handle

    def retain_active(self, root_id: str) -> DraftPolicyHandle:
        with self._lock:
            policy_id = self._active_by_root[str(root_id)]
            self._references[policy_id] += 1
            return self._handles[policy_id]

    def release(self, policy_id: str) -> None:
        with self._lock:
            count = self._references.get(policy_id)
            if count is None or count < 1:
                raise KeyError(policy_id)
            self._references[policy_id] = count - 1

    def payload(self, handle: DraftPolicyHandle) -> DraftTensorPayload:
        payload = self._payloads[handle.tensor_slot]
        if payload is None:
            raise KeyError(handle.policy_id)
        return payload

    def retire(self, policy_id: str) -> int | None:
        with self._lock:
            handle = self._handles.get(policy_id)
            if handle is None:
                return None
            if policy_id in self._active_by_root.values():
                raise RuntimeError("cannot retire the active policy for a root")
            if self._references[policy_id] != 0:
                raise RuntimeError("cannot retire a policy with active sequences")
            del self._handles[policy_id]
            del self._references[policy_id]
            self._payloads[handle.tensor_slot] = None
            self._free.append(handle.tensor_slot)
            return handle.tensor_slot


__all__ = [
    "DraftPolicyHandle",
    "DraftTensorBank",
    "DraftTensorPayload",
    "StagedDraftPolicy",
]
