"""Optional lossy epsilon-ZTC void-pruning pass over closure hierarchies.

Explicitly optional and composable (NEVER baked into lossless CCA2 byte
tokenization). Implements the exact repository support law
`document_coefficient_row_l2_rms_v1` (strictly for support significance,
never altering population c_in / c_out preconditioning):

  1. ||v_r||_2    = sqrt(sum_{c < valid_counts[r]} v[r, c]^2)   (live lanes only)
  2. sigma_doc    = sqrt((1 / N_rows) * sum_r ||v_r||_2^2)      (per-row L2 RMS)
  3. own_node[v]  = max_{r at node v} (||v_r||_2 / max(sigma_doc, 1e-12))
  4. A_v          = max(own_node[v], max_{u in children(v)} A_u)  (O(N) bottom-up)
  5. Collapse every non-root node with A_v < eps to exact void (0 pyramid
     child words, 0 values, 0 descendant metadata in CCA2).

Because A_parent >= A_child everywhere, kept sets K(eps) = {v : A_v >= eps} U roots
are automatically downward ancestor-closed and satisfy exact Blackwell nesting:
  eps0 >= eps1  ==>  K(eps0) <= K(eps1) with identical values on K(eps0).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .refinement_bridge import RefinementHierarchy


class EpsilonZTCResult(NamedTuple):
    pruned_stages: tuple[np.ndarray, ...]
    epsilon: float
    sigma_doc: float
    total_nodes: int
    kept_nodes: int
    void_nodes: int
    void_fraction: float
    critical_eps: np.ndarray


def _as_f64_2d(values) -> np.ndarray:
    arr = values.detach().cpu().numpy() if hasattr(values, "detach") else np.asarray(values)
    arr = np.asarray(arr, dtype=np.float64)
    return arr[:, None] if arr.ndim == 1 else arr


def document_row_l2_rms(
    row_values,
    valid_counts=None,
) -> tuple[np.ndarray, float]:
    """Exact `document_coefficient_row_l2_rms_v1`: per-row L2 norm and document RMS over live lanes."""
    v = _as_f64_2d(row_values)
    n_rows, width = v.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.float64), 0.0
    if valid_counts is not None:
        vc = valid_counts.detach().cpu().numpy() if hasattr(valid_counts, "detach") else np.asarray(valid_counts)
        vc = np.asarray(vc, dtype=np.int64).reshape(-1)
        mask = np.arange(width, dtype=np.int64)[None, :] < vc[:, None]
        energy = np.sum((v * v) * mask, axis=1, dtype=np.float64)
    else:
        energy = np.sum(v * v, axis=1, dtype=np.float64)
    sigma_doc = float(np.sqrt(np.mean(energy)))
    return np.sqrt(energy), sigma_doc


def compute_critical_epsilon_rows(
    row_values,
    row_node_positions,
    parent_positions,
    valid_counts=None,
    *,
    tiny: float = 1e-30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact row-level critical epsilon field matching `basis_refinement_graph.critical_epsilon_field`.

    Returns `(critical_node_eps, row_log_epsilon, sigma_doc)`.
    """
    rnodes = row_node_positions.detach().cpu().numpy() if hasattr(row_node_positions, "detach") else np.asarray(row_node_positions)
    rnodes = np.asarray(rnodes, dtype=np.int64).reshape(-1)
    parents = parent_positions.detach().cpu().numpy() if hasattr(parent_positions, "detach") else np.asarray(parent_positions)
    parents = np.asarray(parents, dtype=np.int64).reshape(-1)
    n_nodes = int(parents.size)

    row_norms, sigma_doc = document_row_l2_rms(row_values, valid_counts=valid_counts)
    denom = max(sigma_doc, 1e-12)
    row_eps = row_norms / denom
    row_log_eps = np.log(np.maximum(row_eps, tiny))

    crit = np.zeros(n_nodes, dtype=np.float64)
    if rnodes.size:
        np.maximum.at(crit, rnodes, row_eps)
    # Exact O(N) reverse bottom-up subtree-maximum (stage order guarantees parent < child).
    for idx in range(n_nodes - 1, -1, -1):
        p = int(parents[idx])
        if p >= 0 and crit[idx] > crit[p]:
            crit[p] = crit[idx]
    return crit, row_log_eps, sigma_doc


def compute_critical_epsilon(hier: RefinementHierarchy) -> tuple[np.ndarray, float]:
    """Compute document-local per-row L2 RMS sigma_doc and O(N) bottom-up subtree-maximum A_v."""
    row_parts: list[np.ndarray] = []
    node_parts: list[np.ndarray] = []
    c = hier.channels
    for s_idx, (st, sh) in enumerate(zip(hier.stages, hier.stage_shapes)):
        lo, hi = hier.stage_node_offsets[s_idx], hier.stage_node_offsets[s_idx + 1]
        n_nodes = hi - lo
        rows = st.reshape(-1, c)
        subbands = rows.shape[0] // max(1, n_nodes)
        row_parts.append(rows)
        node_parts.append(np.repeat(np.arange(lo, hi, dtype=np.int64), subbands))
    all_rows = np.concatenate(row_parts, axis=0) if row_parts else np.empty((0, c), dtype=np.int64)
    all_rnodes = np.concatenate(node_parts, axis=0) if node_parts else np.empty(0, dtype=np.int64)
    crit, _log_eps, sigma_doc = compute_critical_epsilon_rows(all_rows, all_rnodes, hier.node_parents)
    return crit, sigma_doc


def apply_epsilon_ztc(hier: RefinementHierarchy, epsilon: float) -> EpsilonZTCResult:
    """Prune subtrees with subtree-max critical_eps < epsilon to exact void (0)."""
    crit, sigma_doc = compute_critical_epsilon(hier)
    total_nodes = int(crit.size)
    # Coarsest root stage (stage 0) is mandatory; detail stages retain iff A_v >= epsilon.
    root_end = hier.stage_node_offsets[1]
    keep = crit >= float(epsilon)
    keep[:root_end] = True

    pruned: list[np.ndarray] = []
    for s_idx, (st, _sh) in enumerate(zip(hier.stages, hier.stage_shapes)):
        lo, hi = hier.stage_node_offsets[s_idx], hier.stage_node_offsets[s_idx + 1]
        n_nodes = hi - lo
        mask = keep[lo:hi]
        if bool(mask.all()):
            pruned.append(st.copy())
        else:
            arr = st.reshape(n_nodes, -1).copy()
            arr[~mask] = 0
            pruned.append(arr.reshape(-1))

    kept = int(keep.sum())
    void = total_nodes - kept
    return EpsilonZTCResult(
        pruned_stages=tuple(pruned),
        epsilon=float(epsilon),
        sigma_doc=sigma_doc,
        total_nodes=total_nodes,
        kept_nodes=kept,
        void_nodes=void,
        void_fraction=void / max(1, total_nodes),
        critical_eps=crit,
    )


def verify_blackwell_nesting(hier: RefinementHierarchy, eps_coarse: float, eps_fine: float) -> bool:
    """Verify eps_coarse >= eps_fine => support K(eps_coarse) <= K(eps_fine) with identical values."""
    if eps_coarse < eps_fine:
        raise ValueError("Blackwell nesting requires eps_coarse >= eps_fine")
    direct = apply_epsilon_ztc(hier, eps_coarse)
    fine = apply_epsilon_ztc(hier, eps_fine)
    for s_direct, s_fine in zip(direct.pruned_stages, fine.pruned_stages):
        nz_d = s_direct != 0
        nz_f = s_fine != 0
        if not bool(np.all(nz_f[nz_d])) or not bool(np.array_equal(s_direct[nz_d], s_fine[nz_d])):
            return False
    return True


__all__ = [
    "EpsilonZTCResult", "apply_epsilon_ztc", "compute_critical_epsilon",
    "compute_critical_epsilon_rows", "document_row_l2_rms", "verify_blackwell_nesting",
]
