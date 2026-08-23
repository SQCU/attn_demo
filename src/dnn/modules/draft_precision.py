"""Immutable mixed-precision policy identity for online draft serving."""

from __future__ import annotations

from hashlib import sha256
from typing import Iterable, NamedTuple

from .adapter_identity import AdapterIdentity


_BASE_FORMATS = frozenset(("bf16", "nvfp4"))


class ParameterGroupPrecision(NamedTuple):
    group_id: str
    base_format: str


class DraftPrecisionPlan(NamedTuple):
    root_id: str
    version: str
    full_id: str
    cache_id: str
    groups: tuple[ParameterGroupPrecision, ...]


class DraftPolicyBatchGroups(NamedTuple):
    unique_policies: tuple[tuple[str, str], ...]
    inverse: tuple[int, ...]


def make_precision_plan(
    root_id: str,
    version: str,
    groups: Iterable[ParameterGroupPrecision],
) -> DraftPrecisionPlan:
    """Create an immutable per-parameter-group BF16/NVFP4 plan."""
    root = str(root_id).strip()
    revision = str(version).strip()
    ordered = tuple(sorted(groups, key=lambda group: group.group_id))
    if not root or not revision or not ordered:
        raise ValueError("precision plan identity and groups must be non-empty")
    if len({group.group_id for group in ordered}) != len(ordered):
        raise ValueError("precision plan group IDs must be unique")
    if any(group.base_format not in _BASE_FORMATS for group in ordered):
        raise ValueError("precision plan base formats are bf16 or nvfp4")
    body = "\n".join(f"{group.group_id}={group.base_format}" for group in ordered)
    digest = sha256(f"{root}:{revision}\n{body}".encode("utf-8")).hexdigest()
    return DraftPrecisionPlan(root, revision, f"{root}:{revision}", digest, ordered)


def replace_group_format(
    plan: DraftPrecisionPlan,
    group_id: str,
    base_format: str,
    version: str,
) -> DraftPrecisionPlan:
    """Return a new plan after converting one base parameter group."""
    replacement = str(base_format)
    groups = tuple(
        ParameterGroupPrecision(group.group_id, replacement)
        if group.group_id == group_id
        else group
        for group in plan.groups
    )
    if groups == plan.groups:
        raise KeyError(group_id)
    return make_precision_plan(plan.root_id, version, groups)


def draft_policy_cache_key(
    model_identity: str,
    tokenizer_identity: str,
    adapter: AdapterIdentity,
    plan: DraftPrecisionPlan,
) -> tuple[str, str, str, str]:
    """Namespace cached prefixes by both adapter and precision semantics."""
    return (
        str(model_identity),
        str(tokenizer_identity),
        adapter.full_id,
        plan.full_id,
    )


def group_draft_policies(
    adapter_ids: Iterable[str],
    precision_plan_ids: Iterable[str],
) -> DraftPolicyBatchGroups:
    """Group ragged batch rows by adapter × precision-plan identity."""
    positions: dict[tuple[str, str], int] = {}
    unique: list[tuple[str, str]] = []
    inverse: list[int] = []
    for adapter_id, plan_id in zip(adapter_ids, precision_plan_ids, strict=True):
        key = (str(adapter_id), str(plan_id))
        position = positions.get(key)
        if position is None:
            position = len(unique)
            positions[key] = position
            unique.append(key)
        inverse.append(position)
    return DraftPolicyBatchGroups(tuple(unique), tuple(inverse))


__all__ = [
    "DraftPolicyBatchGroups",
    "DraftPrecisionPlan",
    "ParameterGroupPrecision",
    "draft_policy_cache_key",
    "group_draft_policies",
    "make_precision_plan",
    "replace_group_format",
]
