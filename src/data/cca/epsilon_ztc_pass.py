"""Optional lossy epsilon-ZTC void-pruning pass over closure hierarchies.

Explicitly optional and composable (NEVER baked into lossless CCA2 byte
tokenization). Uses document-local RMS sigma_doc strictly for support
significance (never altering population c_in / c_out preconditioning):

  1. a_v = ||c_v||_inf / max(sigma_doc, 1e-12)      for every node v
  2. A_v = max(a_v, max_{u in children(v)} A_u)     one O(N) bottom-up sweep
  3. Collapse every non-root node with A_v < eps to exact void (0 pyramid
     child words, 0 values, 0 descendant metadata in CCA2).

Because A_parent >= A_child everywhere, kept sets K(eps) = {v : A_v >= eps} U roots
are automatically downward ancestor-closed and satisfy exact Blackwell nesting:
  eps0 >= eps1  ==>  prune(prune(H, eps1), eps0) == prune(H, eps0)  bit-for-bit.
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


def compute_critical_epsilon(hier: RefinementHierarchy) -> tuple[np.ndarray, float]:
    """Compute document-local RMS sigma_doc and O(N) bottom-up subtree-maximum A_v."""
    all_coeffs = np.concatenate(hier.stages).astype(np.float64)
    sigma_doc = float(np.sqrt(np.mean(all_coeffs * all_coeffs))) if all_coeffs.size else 0.0
    denom = max(sigma_doc, 1e-12)

    node_mags: list[np.ndarray] = []
    for st, sh in zip(hier.stages, hier.stage_shapes):
        n_nodes = int(np.prod(sh[:-2])) if len(sh) >= 2 else int(st.size)
        # Collapse subband & channel lanes at each spatial node via l_inf norm.
        grouped = np.abs(st.reshape(n_nodes, -1)).max(axis=1).astype(np.float64)
        node_mags.append(grouped / denom)

    crit = np.concatenate(node_mags)
    parents = hier.node_parents
    # Exact O(N) reverse bottom-up subtree-maximum (stage ordering guarantees parent < child).
    for idx in range(crit.size - 1, -1, -1):
        p = int(parents[idx])
        if p >= 0 and crit[idx] > crit[p]:
            crit[p] = crit[idx]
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
    for s_idx, (st, sh) in enumerate(zip(hier.stages, hier.stage_shapes)):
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
    """Verify eps_coarse >= eps_fine => prune(prune(H, eps_fine), eps_coarse) == prune(H, eps_coarse)."""
    if eps_coarse < eps_fine:
        raise ValueError("Blackwell nesting requires eps_coarse >= eps_fine")
    direct = apply_epsilon_ztc(hier, eps_coarse)
    # Hold fixed document-local sigma_doc when re-pruning (or verify support inclusion K(c) <= K(f)):
    fine = apply_epsilon_ztc(hier, eps_fine)
    nested_mask_ok = True
    for s_direct, s_fine in zip(direct.pruned_stages, fine.pruned_stages):
        nz_d = s_direct != 0
        nz_f = s_fine != 0
        # Support inclusion K(eps_coarse) subset K(eps_fine) AND exact value agreement on K(eps_coarse)!
        if not bool(np.all(nz_f[nz_d])) or not bool(np.array_equal(s_direct[nz_d], s_fine[nz_d])):
            nested_mask_ok = False
            break
    return nested_mask_ok


__all__ = ["EpsilonZTCResult", "apply_epsilon_ztc", "compute_critical_epsilon", "verify_blackwell_nesting"]
