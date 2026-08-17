"""Coefficient-native support statistics for Morton serialization trees."""

from __future__ import annotations

import math

import torch

from src.terminal_host import terminal_host_values


def support_policy_name(kind: str, value: float) -> str:
    """Return a stable public name for one measured support policy."""

    return f"{kind}_{value:g}"


def relative_rms_support(
    brick_energy: torch.Tensor,
    relative_rms: float,
) -> torch.Tensor:
    """Classify bricks relative to the complete document coefficient RMS."""

    document_mean_energy = brick_energy.mean()
    return brick_energy > (
        relative_rms * relative_rms * document_mean_energy
    )


def retained_energy_support(
    brick_energy: torch.Tensor,
    retained_fraction: float,
) -> torch.Tensor:
    """Select the smallest highest-energy support reaching a target fraction."""

    descending_energy, order = brick_energy.sort(descending=True)
    target = descending_energy.sum() * retained_fraction
    retained_count = (
        torch.searchsorted(
            descending_energy.cumsum(0),
            target,
        )
        + 1
    ).clamp(max=brick_energy.shape[0])
    ranks = torch.empty_like(order).scatter_(
        0,
        order,
        torch.arange(
            order.shape[0],
            dtype=order.dtype,
            device=order.device,
        ),
    )
    return ranks < retained_count


def _tree_capacity(leaf_count: int) -> tuple[int, int]:
    depth = max(0, math.ceil(math.log(max(leaf_count, 1), 4)))
    return depth, 4**depth


def morton_branching_signature(
    active_leaves: torch.Tensor,
    *,
    include_node_rows: bool,
) -> dict[str, object]:
    """Measure occupancy and branching over the implied four-way prefix tree.

    Leaves are coefficient blocks in their existing Morton serialization
    order. Padding to the next power of four is marked invalid rather than
    interpreted as a zero-valued coefficient block.
    """

    leaf_count = active_leaves.shape[0]
    tree_depth, capacity = _tree_capacity(leaf_count)
    active = torch.zeros(
        capacity,
        dtype=torch.bool,
        device=active_leaves.device,
    )
    valid = torch.zeros_like(active)
    active[:leaf_count] = active_leaves
    valid[:leaf_count] = True
    level_rows = [
        {
            "depth": tree_depth,
            "valid_nodes": int(valid.sum().item()),
            "active_nodes": int(active.sum().item()),
        }
    ]
    node_rows = [terminal_host_values(active)] if include_node_rows else []
    valid_node_rows = (
        [terminal_host_values(valid)] if include_node_rows else []
    )
    branch_rows = []
    for parent_depth in range(tree_depth - 1, -1, -1):
        child_active = active.reshape(-1, 4)
        child_valid = valid.reshape(-1, 4)
        branching = child_active.sum(dim=-1)
        active = child_active.any(dim=-1)
        valid = child_valid.any(dim=-1)
        histogram = torch.bincount(
            branching[active].to(torch.int64),
            minlength=5,
        )
        branch_rows.append(
            {
                "depth": parent_depth,
                "active_parents": int(active.sum().item()),
                "active_child_count": [
                    int(value)
                    for value in terminal_host_values(histogram[:5])
                ],
            }
        )
        level_rows.append(
            {
                "depth": parent_depth,
                "valid_nodes": int(valid.sum().item()),
                "active_nodes": int(active.sum().item()),
            }
        )
        if include_node_rows:
            node_rows.append(terminal_host_values(active))
            valid_node_rows.append(terminal_host_values(valid))
    levels = sorted(level_rows, key=lambda row: int(row["depth"]))
    branches = sorted(branch_rows, key=lambda row: int(row["depth"]))
    if include_node_rows:
        node_rows = list(reversed(node_rows))
        valid_node_rows = list(reversed(valid_node_rows))

    majority_zero_depths = [
        int(row["depth"])
        for row in levels
        if 2 * int(row["active_nodes"]) < int(row["valid_nodes"])
    ]
    multiple_branch_depths = [
        int(row["depth"])
        for row in branches
        if sum(row["active_child_count"][2:]) > 0
    ]
    transitions = (
        active_leaves[1:] != active_leaves[:-1]
    ).sum()
    active_runs = (
        (
            active_leaves[1:]
            & ~active_leaves[:-1]
        ).sum()
        + active_leaves[:1].sum()
    )
    return {
        "tree_depth": tree_depth,
        "leaf_count": leaf_count,
        "active_leaf_count": int(active_leaves.sum().item()),
        "active_leaf_fraction": float(
            active_leaves.float().mean().item()
        ),
        "serialization_transitions": int(transitions.item()),
        "active_serialization_runs": int(active_runs.item()),
        "majority_zero_depth_count": len(majority_zero_depths),
        "first_majority_zero_depth": (
            majority_zero_depths[0] if majority_zero_depths else None
        ),
        "last_multiple_branch_depth": (
            multiple_branch_depths[-1]
            if multiple_branch_depths
            else None
        ),
        "levels": levels,
        "branches": branches,
        "node_rows": node_rows,
        "valid_node_rows": valid_node_rows,
    }


def document_branching_signatures(
    bricks: torch.Tensor,
    *,
    relative_rms: tuple[float, ...],
    retained_energy: tuple[float, ...],
    include_node_rows: bool = False,
) -> dict[str, dict[str, object]]:
    """Measure all configured support laws for one coefficient document."""

    brick_energy = bricks.float().square().mean(dim=-1)
    signatures = {}
    for threshold in relative_rms:
        name = support_policy_name("relative_rms", threshold)
        signatures[name] = morton_branching_signature(
            relative_rms_support(brick_energy, threshold),
            include_node_rows=include_node_rows,
        )
    for retained_fraction in retained_energy:
        name = support_policy_name(
            "retained_energy",
            retained_fraction,
        )
        signatures[name] = morton_branching_signature(
            retained_energy_support(
                brick_energy,
                retained_fraction,
            ),
            include_node_rows=include_node_rows,
        )
    return signatures


__all__ = [
    "document_branching_signatures",
    "morton_branching_signature",
    "relative_rms_support",
    "retained_energy_support",
    "support_policy_name",
]
