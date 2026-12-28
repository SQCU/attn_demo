"""Optional lossy epsilon-ZTC void-pruning pass over closure hierarchies.

Explicitly optional and composable (NEVER baked into lossless CCA2/CCA3 byte
tokenization). Implements BOTH:
  - `document_coefficient_row_l2_rms_v1` (document-local support significance)
  - `causal_window_rms` (strictly causal per-arrival-window RMS over B_j,
    zero future-window leakage into past windows)

Strictly for support significance (never altering population c_in / c_out
preconditioning):

  1. ||v_r||_2    = sqrt(sum_{c < valid_counts[r]} v[r, c]^2)   (live lanes only;
                    padded lanes >= valid_counts[r] masked via np.where before
                    squaring -> exact 0.0 immunity even to NaN/Inf garbage)
  2. sigma        = sqrt((1 / |W|) * sum_{r in W} ||v_r||_2^2)  (doc or window B_j)
  3. own_node[v]  = max_{r at node v} (||v_r||_2 / max(sigma, 1e-12))
  4. A_v          = max(own_node[v], max_{u in children(v)} A_u)  (O(N) bottom-up)
  5. Collapse every non-root node with A_v < eps to exact void (0 pyramid
     child words, 0 values, 0 descendant metadata in CCA3).

Because A_parent >= A_child everywhere, kept sets K(eps) = {v : A_v >= eps} U roots
are automatically downward ancestor-closed and satisfy exact Blackwell nesting:
  eps0 >= eps1  ==>  K(eps0) <= K(eps1) with identical values on K(eps0).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from ..header import RefinementHierarchy

RMS_MODE_DOCUMENT = "document_coefficient_row_l2_rms_v1"
RMS_MODE_CAUSAL_WINDOW = "causal_window_rms"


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


def _as_i64_1d(values) -> np.ndarray:
    arr = values.detach().cpu().numpy() if hasattr(values, "detach") else np.asarray(values)
    return np.asarray(arr, dtype=np.int64).reshape(-1)


def _live_row_energy(v: np.ndarray, valid_counts=None) -> np.ndarray:
    """Compute per-row squared L2 energy over live lanes `< valid_counts[r]` only.

    Masks padded lanes via `np.where` BEFORE squaring so NaN/Inf/huge garbage in
    lanes `>= valid_counts[r]` has exact 0.0 (< 1e-12) effect.
    """
    n_rows, width = v.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)
    if valid_counts is not None:
        vc = _as_i64_1d(valid_counts)
        if vc.size != n_rows:
            raise ValueError(f"valid_counts length {vc.size} != n_rows {n_rows}")
        vc = np.clip(vc, 0, width)
        mask = np.arange(width, dtype=np.int64)[None, :] < vc[:, None]
        live = np.where(mask, v, 0.0)
        return np.sum(live * live, axis=1, dtype=np.float64)
    return np.sum(v * v, axis=1, dtype=np.float64)


def document_row_l2_rms(
    row_values,
    valid_counts=None,
) -> tuple[np.ndarray, float]:
    """Exact `document_coefficient_row_l2_rms_v1`: per-row L2 norm and document RMS over live lanes."""
    v = _as_f64_2d(row_values)
    if v.shape[0] == 0:
        return np.empty(0, dtype=np.float64), 0.0
    energy = _live_row_energy(v, valid_counts=valid_counts)
    sigma_doc = float(np.sqrt(np.mean(energy, dtype=np.float64)))
    return np.sqrt(energy), sigma_doc


def causal_window_rms(
    row_values,
    window_ids,
    valid_counts=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal per-arrival-window RMS over each window B_j independently.

    Returns `(row_norms, row_sigmas)` where every row r in window B_j receives
    `sigma_{B_j} = sqrt((1 / |B_j|) * sum_{q in B_j} ||v_q||_2^2)` computed strictly
    over live lanes `< valid_counts[q]` inside window B_j alone (zero future leakage
    from windows B_{j'} with j' > j, and exact 0.0 immunity to padded-lane garbage).
    """
    v = _as_f64_2d(row_values)
    n_rows = v.shape[0]
    if n_rows == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    wids = _as_i64_1d(window_ids)
    if wids.size != n_rows:
        raise ValueError(f"window_ids length {wids.size} != n_rows {n_rows}")
    energy = _live_row_energy(v, valid_counts=valid_counts)
    row_norms = np.sqrt(energy)

    _uniq, inv, counts = np.unique(wids, return_inverse=True, return_counts=True)
    win_energy_sum = np.bincount(inv, weights=energy, minlength=counts.size).astype(np.float64, copy=False)
    win_sigmas = np.sqrt(win_energy_sum / counts.astype(np.float64))
    return row_norms, win_sigmas[inv]


def compute_critical_epsilon_rows(
    row_values,
    row_node_positions,
    parent_positions,
    valid_counts=None,
    *,
    tiny: float = 1e-30,
    rms_mode: str = RMS_MODE_DOCUMENT,
    window_ids=None,
    node_window_ids=None,
) -> tuple[np.ndarray, np.ndarray, float | np.ndarray]:
    """Exact row-level critical epsilon field matching `basis_refinement_graph.critical_epsilon_field`.

    Supports `rms_mode="document_coefficient_row_l2_rms_v1"` (default) and
    `rms_mode="causal_window_rms"` (per-window causal RMS strictly over each window B_j).
    Returns `(critical_node_eps, row_log_epsilon, sigma_or_window_sigmas)`.
    """
    rnodes = _as_i64_1d(row_node_positions)
    parents = _as_i64_1d(parent_positions)
    n_nodes = int(parents.size)

    node_win: np.ndarray | None = None
    match rms_mode:
        case "document_coefficient_row_l2_rms_v1":
            row_norms, sigma_out = document_row_l2_rms(row_values, valid_counts=valid_counts)
            denom = max(sigma_out, 1e-12)
            row_eps = row_norms / denom
        case "causal_window_rms":
            if window_ids is None:
                raise ValueError("causal_window_rms requires explicit arrival identities")
            wids = _as_i64_1d(window_ids)
            row_norms, row_sigmas = causal_window_rms(row_values, wids, valid_counts=valid_counts)
            denom = np.maximum(row_sigmas, 1e-12)
            row_eps = row_norms / denom
            sigma_out = row_sigmas
            if node_window_ids is not None:
                # Source-owned windows include connector nodes with no rows.
                node_win = _as_i64_1d(node_window_ids)
            elif n_nodes > 0 and rnodes.size > 0:
                node_win = np.full(n_nodes, -1, dtype=np.int64)
                valid_r = (rnodes >= 0) & (rnodes < n_nodes)
                node_win[rnodes[valid_r]] = wids[valid_r]
        case _:
            raise ValueError(f"unsupported rms_mode: {rms_mode!r}")

    row_log_eps = np.log(np.maximum(row_eps, tiny))

    crit = np.zeros(n_nodes, dtype=np.float64)
    if rnodes.size and n_nodes > 0:
        valid_r = (rnodes >= 0) & (rnodes < n_nodes)
        if bool(valid_r.all()):
            np.maximum.at(crit, rnodes, row_eps)
        else:
            np.maximum.at(crit, rnodes[valid_r], row_eps[valid_r])

    # Exact O(depth) vectorized level-by-level subtree-maximum (zero Python per-node loop).
    if n_nodes > 0:
        valid_p = (parents >= 0) & (parents < n_nodes)
        safe_p = np.where(valid_p, parents, 0)
        dist = valid_p.astype(np.int64)
        anc = np.where(valid_p, parents, -1)
        # Parallel pointer-jumping depth computation in O(log depth) steps.
        for _ in range(n_nodes.bit_length() + 1):
            live = anc >= 0
            if not bool(live.any()):
                break
            idx = np.nonzero(live)[0]
            pa = anc[idx]
            dist[idx] += dist[pa]
            nxt = anc[pa]
            anc[idx] = np.where(nxt == pa, -1, nxt)
        for lvl in range(int(dist.max()), 0, -1):
            idx = np.nonzero(dist == lvl)[0]
            p_idx = safe_p[idx]
            if node_win is not None:
                cw = node_win[idx]
                pw = node_win[p_idx]
                adopt = (pw < 0) & (cw >= 0)
                if bool(adopt.any()):
                    node_win[p_idx[adopt]] = cw[adopt]
                    pw = node_win[p_idx]
                allow = (cw < 0) | (pw < 0) | (cw == pw)
                idx = idx[allow]
                p_idx = p_idx[allow]
            if idx.size:
                np.maximum.at(crit, p_idx, crit[idx])
    return crit, row_log_eps, sigma_out


def compute_causal_window_critical_epsilon_rows(
    row_values,
    row_node_positions,
    parent_positions,
    window_ids,
    valid_counts=None,
    *,
    tiny: float = 1e-30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal per-window critical epsilon field (strictly isolated per arrival window B_j)."""
    crit, row_log_eps, row_sigmas = compute_critical_epsilon_rows(
        row_values,
        row_node_positions,
        parent_positions,
        valid_counts=valid_counts,
        tiny=tiny,
        rms_mode=RMS_MODE_CAUSAL_WINDOW,
        window_ids=window_ids,
    )
    return crit, row_log_eps, np.asarray(row_sigmas, dtype=np.float64)


def compute_critical_epsilon(hier: RefinementHierarchy) -> tuple[np.ndarray, float]:
    """Compute document-local per-row L2 RMS sigma_doc and O(N) bottom-up subtree-maximum A_v."""
    row_parts: list[np.ndarray] = []
    node_parts: list[np.ndarray] = []
    c = hier.channels
    for s_idx, (st, _sh) in enumerate(zip(hier.stages, hier.stage_shapes, strict=True)):
        lo, hi = hier.stage_node_offsets[s_idx], hier.stage_node_offsets[s_idx + 1]
        n_nodes = hi - lo
        rows = st.reshape(-1, c)
        subbands = rows.shape[0] // max(1, n_nodes)
        row_parts.append(rows)
        node_parts.append(np.repeat(np.arange(lo, hi, dtype=np.int64), subbands))
    all_rows = np.concatenate(row_parts, axis=0) if row_parts else np.empty((0, c), dtype=np.int64)
    all_rnodes = np.concatenate(node_parts, axis=0) if node_parts else np.empty(0, dtype=np.int64)
    crit, _log_eps, sigma_doc = compute_critical_epsilon_rows(all_rows, all_rnodes, hier.node_parents)
    return crit, float(sigma_doc)


def apply_epsilon_ztc(hier: RefinementHierarchy, epsilon: float) -> EpsilonZTCResult:
    """Prune subtrees with subtree-max critical_eps < epsilon to exact void (0)."""
    crit, sigma_doc = compute_critical_epsilon(hier)
    total_nodes = int(crit.size)
    # Coarsest root stage (stage 0) is mandatory; detail stages retain iff A_v >= epsilon.
    root_end = hier.stage_node_offsets[1] if len(hier.stage_node_offsets) > 1 else total_nodes
    keep = crit >= float(epsilon)
    keep[:root_end] = True

    pruned: list[np.ndarray] = []
    for s_idx, (st, _sh) in enumerate(zip(hier.stages, hier.stage_shapes, strict=True)):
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
    for s_direct, s_fine in zip(direct.pruned_stages, fine.pruned_stages, strict=True):
        nz_d = s_direct != 0
        nz_f = s_fine != 0
        if not bool(np.all(nz_f[nz_d])) or not bool(np.array_equal(s_direct[nz_d], s_fine[nz_d])):
            return False
    return True


def verify_blackwell_nesting_rows(
    row_values,
    row_node_positions,
    parent_positions,
    eps_coarse: float,
    eps_fine: float,
    valid_counts=None,
    *,
    node_stages=None,
    rms_mode: str = RMS_MODE_DOCUMENT,
    window_ids=None,
) -> bool:
    """Verify row-level Blackwell nesting K(eps_coarse) <= K(eps_fine) for either RMS mode."""
    if eps_coarse < eps_fine:
        raise ValueError("Blackwell nesting requires eps_coarse >= eps_fine")
    crit, _log_eps, _sigma = compute_critical_epsilon_rows(
        row_values,
        row_node_positions,
        parent_positions,
        valid_counts=valid_counts,
        rms_mode=rms_mode,
        window_ids=window_ids,
    )
    parents = _as_i64_1d(parent_positions)
    is_root = (_as_i64_1d(node_stages) == 0) if node_stages is not None else (parents < 0)
    keep_coarse = (crit >= float(eps_coarse)) | is_root
    keep_fine = (crit >= float(eps_fine)) | is_root
    if not bool(np.all(keep_fine[keep_coarse])):
        return False
    # Verify downward ancestor closure of both kept sets in vectorized form.
    valid = (parents >= 0) & (parents < parents.size)
    vp = parents[valid]
    for keep in (keep_coarse, keep_fine):
        if not bool(np.all(keep[vp] | ~keep[valid])):
            return False
    return True


__all__ = [
    "EpsilonZTCResult",
    "RMS_MODE_CAUSAL_WINDOW",
    "RMS_MODE_DOCUMENT",
    "apply_epsilon_ztc",
    "causal_window_rms",
    "compute_causal_window_critical_epsilon_rows",
    "compute_critical_epsilon",
    "compute_critical_epsilon_rows",
    "document_row_l2_rms",
    "verify_blackwell_nesting",
    "verify_blackwell_nesting_rows",
]
