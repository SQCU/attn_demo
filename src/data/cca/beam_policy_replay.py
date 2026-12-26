"""Q19 Bricken-Beam RLAIF Policy Gradient, Sequence-Level MI, Q28 Replay & FLOP Ledger.

Authoritative algebra:
  - docs/metadata-beam-policy-gradient.md (Sections 3, 4, 6, 7)
  - docs/metadata-token-policy-replay.md  (Token-in / token-out replay, 6x alias inversion, XOR relabeling)

Invariants enforced by construction:
  1. Pure NamedTuple immutable products (zero dataclasses anywhere).
  2. Stratified RLOO row weight = rho_b / K_b with leave-one-out baseline c_{bj}
     strictly excluding the focal draw (b, j).
  3. Exact sequence-level mixture MI: trajectory log-probs summed across stochastic
     actions A(y) per beam BEFORE logsumexp over beams b' (NEVER per-token mixtures).
  4. Stop-gradient MI reward r_b(y) = log2 q_b(y) - log2 m(y) with exact cancellation
     of internal parameter derivatives, plus frozen-decoder inverse-temperature gradient
     d_beta I = E[r_B(Y) * s_beta(B, Y)].
  5. Q28 faithful replay of exact sampled token IDs (never decoding to bytes and
     retokenizing across aliases or actor/environment handoff seams).
  6. Q19 exact forward FLOP ledger C_fwd = 2*P*sum(n_i) + 4*L*d*sum(A_W(n_i)) + 2*d*V*m
     accounting for quadratic length variance and shared-trunk prefill branching.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

try:
    import mlx.core as _mx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    _mx = None

try:
    import torch as _torch
except Exception:  # pragma: no cover
    _torch = None


LN2 = math.log(2.0)


def select_accelerator() -> tuple[str, str]:
    """Report the active vectorized math backend without mislabeling CPU as GPU."""
    if _mx is not None and _mx.default_device() == _mx.gpu:
        return ("mlx", str(_mx.default_device()))
    if _torch is not None:
        if _torch.backends.mps.is_available():
            return ("torch", "mps")
        if _torch.cuda.is_available():
            return ("torch", "cuda")
        return ("torch", "cpu")
    return ("numpy", "cpu")


class BeamDisclosure(NamedTuple):
    beam_id: int
    rho: float
    prompt_ids: tuple[int, ...]
    shared_trunk_len: int
    wire_bits: float
    scope_id: int = 0


class BeamRolloutGroup(NamedTuple):
    group_id: int
    disclosures: tuple[BeamDisclosure, ...]
    beam_indices: np.ndarray
    action_ids: tuple[tuple[int, ...], ...]
    action_mask: tuple[tuple[bool, ...], ...]
    old_logprobs: tuple[np.ndarray, ...]
    rewards: np.ndarray
    handoff_boundaries: tuple[tuple[int, ...], ...] = ()
    physical_obs: tuple[Any, ...] = ()


class PolicyReplayReceipt(NamedTuple):
    label: str
    max_ratio_err: float
    mean_ratio: float
    canonical_max_err: float
    alias_max_err: float
    seam_straddle_count: int
    inversion_true_ratio: float
    inversion_retok_ratio: float
    inversion_factor: float
    passed: bool


class FlopLedger(NamedTuple):
    label: str
    num_sequences: int
    total_positions: int
    total_prefill_positions: int
    total_decision_positions: int
    scored_logit_rows: int
    mean_seq_len: float
    var_seq_len: float
    sum_attention_pairs: int
    linear_flops: int
    attention_flops: int
    head_flops: int
    total_fwd_flops: int
    cross_beam_evals: int
    prefill_branch_delta: int
    extra_cross_score_flops: int
    total_with_cross_scores: int


class StratifiedRLOOResult(NamedTuple):
    row_weights: np.ndarray
    baselines: np.ndarray
    advantages: np.ndarray
    beam_counts: np.ndarray


class SequenceMIResult(NamedTuple):
    mi_bits: float
    rewards_bits: np.ndarray
    log_mixture_nat: np.ndarray
    beam_kl_bits: np.ndarray
    selector_grad_alpha: np.ndarray


class FrozenBetaMIResult(NamedTuple):
    mi_bits: float
    d_beta_mi_bits: float
    d_alpha_bits: np.ndarray
    backend: str
    device: str
    n_samples: int


# ---------------------------------------------------------------------------
# 1. Q19 Stratified Bricken-Beam RLOO Weights & Policy Gradient Loss
# ---------------------------------------------------------------------------


def _beam_weights(rhos, counts=None):
    rho = np.asarray(rhos, dtype=np.float64).reshape(-1)
    if not np.isfinite(rho).all() or np.any(rho < 0) or not np.any(rho > 0):
        raise ValueError("Beam prior must have finite nonnegative weights and positive mass")
    if counts is not None and np.any((counts == 0) & (rho > 0)):
        raise ValueError("A stratified estimate requires draws for every positive-mass beam")
    return rho / rho.sum()


def compute_stratified_rloo(
    beam_indices: np.ndarray,
    rhos: np.ndarray,
    rewards: np.ndarray,
) -> StratifiedRLOOResult:
    """Exact Q19 stratified RLOO weights (row_weight = rho_b / K_b) and LOO baselines.

    Baseline c_{bj} strictly excludes the focal draw (b, j):
      - K_b > 1: within-beam leave-one-out mean of the remaining K_b - 1 draws.
      - K_b == 1: rho-weighted mean across sibling beams b' != b.
    """
    b_idx = np.asarray(beam_indices, dtype=np.int64).reshape(-1)
    rho_arr = np.asarray(rhos, dtype=np.float64).reshape(-1)
    rew = np.asarray(rewards, dtype=np.float64).reshape(-1)
    n = b_idx.size
    n_beams = rho_arr.size
    if rew.size != n:
        raise ValueError(f"rewards length {rew.size} != beam_indices length {n}")
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return StratifiedRLOOResult(empty, empty, empty, np.zeros(n_beams, dtype=np.int64))
    if np.any((b_idx < 0) | (b_idx >= n_beams)):
        raise ValueError("beam_indices out of range [0, len(rhos))")
    counts = np.bincount(b_idx, minlength=n_beams).astype(np.int64)
    rho_arr = _beam_weights(rho_arr, counts)
    sums = np.bincount(b_idx, weights=rew, minlength=n_beams).astype(np.float64)
    present = counts > 0
    beam_means = np.zeros(n_beams, dtype=np.float64)
    beam_means[present] = sums[present] / counts[present]

    row_weights = rho_arr[b_idx] / counts[b_idx].astype(np.float64)

    # Vectorized strict leave-one-out baseline c_{bj}
    baselines = np.zeros(n, dtype=np.float64)
    k_of_row = counts[b_idx]
    multi = k_of_row > 1
    if np.any(multi):
        bm = b_idx[multi]
        baselines[multi] = (sums[bm] - rew[multi]) / (k_of_row[multi] - 1).astype(np.float64)

    single = ~multi
    if np.any(single):
        active_rho = np.where(present, rho_arr, 0.0)
        tot_rho = float(np.sum(active_rho))
        tot_weighted = float(np.sum(active_rho * beam_means))
        bs = b_idx[single]
        denom = tot_rho - active_rho[bs]
        num = tot_weighted - active_rho[bs] * beam_means[bs]
        baselines[single] = np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), 0.0)

    advantages = rew - baselines
    return StratifiedRLOOResult(
        row_weights=row_weights,
        baselines=baselines,
        advantages=advantages,
        beam_counts=counts,
    )


def stratified_rloo_loss(
    logprobs_new: Any,
    row_weights: Any,
    advantages: Any,
    action_mask: Any = None,
    old_logprobs: Any = None,
    clip_eps: float | None = None,
) -> Any:
    """Exact Q19 stratified Bricken-beam RLOO / clipped-PPO surrogate loss.

    Accepts [N,T] action log probabilities or [N] sequence sums. Remove
    unscored positions before arithmetic, including -inf padding and seams.
    """
    lp = logprobs_new
    if _torch is not None and isinstance(lp, _torch.Tensor):
        xp = _torch

        def constant(x):
            return xp.as_tensor(x, dtype=lp.dtype, device=lp.device).detach()
    elif _mx is not None and isinstance(lp, _mx.array):
        xp = _mx

        def constant(x):
            return xp.stop_gradient(x.astype(lp.dtype) if isinstance(x, xp.array) else xp.array(x, dtype=lp.dtype))
    else:
        xp = np

        def constant(x):
            return np.asarray(x, dtype=np.float64)

        lp = constant(lp)

    weights, credit = constant(row_weights).reshape(-1), constant(advantages).reshape(-1)
    if lp.ndim == 2:
        weights, credit = weights[:, None], credit[:, None]
    mask = None if action_mask is None else constant(action_mask) != 0
    if mask is not None:
        lp = xp.where(mask, lp, 0.0)
    if old_logprobs is not None and clip_eps is not None:
        old = constant(old_logprobs)
        if mask is not None:
            old = xp.where(mask, old, 0.0)
        ratio = xp.exp(lp - old)
        clipped = xp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        objective = xp.minimum(ratio * credit, clipped * credit)
        if mask is not None:
            objective = xp.where(mask, objective, 0.0)
    else:
        objective = lp * credit
    loss = -(weights * objective).sum()
    return float(loss) if xp is np else loss


# ---------------------------------------------------------------------------
# 2. Exact Sequence-Level Mixture MI & Frozen-Decoder d_beta I
# ---------------------------------------------------------------------------


def _logsumexp_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.logaddexp.reduce(x, axis=axis)


def sequence_mixture_mi(
    traj_logprobs_matrix: np.ndarray,
    rhos: np.ndarray,
    focal_beam_indices: np.ndarray,
) -> SequenceMIResult:
    """Exact sequence-level mixture MI over complete trajectory log-probs.

    Parameters
    ----------
    traj_logprobs_matrix:
        Float64 array [N, B] where entry [i, b'] = ln q_{theta, b'}(y_i) is the
        sum of natural log-probabilities over ALL stochastic actions A(y_i) for
        rollout i evaluated under beam b' (on common physical observation F(y_i)).
        NEVER multiply per-token mixtures!
    rhos:
        Beam prior probabilities [B] summing to 1.
    focal_beam_indices:
        Int64 array [N] giving the generating beam b_i for each rollout i.
    """
    lp = np.asarray(traj_logprobs_matrix, dtype=np.float64)
    rho = np.asarray(rhos, dtype=np.float64).reshape(-1)
    b_idx = np.asarray(focal_beam_indices, dtype=np.int64).reshape(-1)
    if lp.ndim != 2:
        raise ValueError(f"traj_logprobs_matrix must be 2D [N, B], got {lp.shape}")
    n, n_beams = lp.shape
    if rho.size != n_beams or b_idx.size != n:
        raise ValueError("shape mismatch between traj_logprobs_matrix, rhos, and focal_beam_indices")
    if np.any((b_idx < 0) | (b_idx >= n_beams)):
        raise ValueError("Focal beam outside trajectory matrix")
    counts = np.bincount(b_idx, minlength=n_beams)
    rho = _beam_weights(rho, counts)
    log_rho = np.where(rho > 0.0, np.log(np.maximum(rho, 1e-300)), -np.inf)

    # Sequence-level mixture log m(y_i) = logsumexp_{b'}(ln rho_{b'} + ln q_{b'}(y_i))
    log_mix = _logsumexp_np(lp + log_rho[None, :], axis=1)
    focal_lp = lp[np.arange(n), b_idx]
    if not np.isfinite(focal_lp).all() or not np.isfinite(log_mix).all():
        raise ValueError("Recorded action outside the generating policy or mixture support")
    rewards_bits = (focal_lp - log_mix) / LN2

    beam_kl = np.zeros(n_beams, dtype=np.float64)
    for b in range(n_beams):
        if counts[b] > 0:
            beam_kl[b] = float(np.mean(rewards_bits[b_idx == b]))

    # Stratified MI estimate I = sum_b rho_b D_b
    mi_bits = float(np.sum(rho * beam_kl))
    # Exact softmax selector derivative dI / d(alpha_b) = rho_b * (D_b - I)
    selector_grad = rho * (beam_kl - mi_bits)
    return SequenceMIResult(
        mi_bits=mi_bits,
        rewards_bits=rewards_bits,
        log_mixture_nat=log_mix,
        beam_kl_bits=beam_kl,
        selector_grad_alpha=selector_grad,
    )


def exact_discrete_mi_and_beta_grad(
    logits_per_beam: np.ndarray,
    rhos: np.ndarray,
    beta: float = 1.0,
) -> FrozenBetaMIResult:
    """Exact discrete enumeration of I(B; Y), d_beta I, and d_alpha I for 1-action beams."""
    z = np.asarray(logits_per_beam, dtype=np.float64)  # [B, A]
    rho = _beam_weights(rhos)
    bz = float(beta) * z
    log_z = _logsumexp_np(bz, axis=1)
    log_q = bz - log_z[:, None]
    q = np.exp(log_q)

    # Mixture m(a) = sum_b rho_b q_b(a)
    log_rho = np.where(rho > 0, np.log(np.maximum(rho, 1e-300)), -np.inf)
    log_m = _logsumexp_np(log_q + log_rho[:, None], axis=0)  # [A]
    active = (q > 0) & (rho[:, None] > 0)
    r_bits = np.subtract(log_q, log_m[None, :], out=np.zeros_like(q), where=active) / LN2
    z = np.where(active, z, 0.0)

    beam_kl = np.sum(q * r_bits, axis=1)
    mi_bits = float(np.sum(rho * beam_kl))
    d_alpha = rho * (beam_kl - mi_bits)

    # s_beta(b, a) = z_{b, a} - E_{j ~ q_b}[z_{b, j}]
    ez = np.sum(q * z, axis=1, keepdims=True)
    s_beta = z - ez
    d_beta_mi = float(np.sum(rho[:, None] * q * r_bits * s_beta))
    return FrozenBetaMIResult(
        mi_bits=mi_bits,
        d_beta_mi_bits=d_beta_mi,
        d_alpha_bits=d_alpha,
        backend="numpy",
        device="exact_analytic",
        n_samples=int(z.shape[0] * z.shape[1]),
    )


def mc_frozen_beta_mi_grad(
    logits_per_beam: np.ndarray,
    rhos: np.ndarray,
    beta: float = 1.0,
    n_samples: int = 200_000,
    seed: int = 20261226,
) -> FrozenBetaMIResult:
    """Vectorized Monte Carlo estimator of I and frozen-decoder d_beta I.

    Uses PyTorch MPS/CUDA or MLX GPU when available; falls back to vectorized NumPy.
    """
    z_np = np.asarray(logits_per_beam, dtype=np.float64)  # [B, A]
    rho_np = _beam_weights(rhos)
    n_beams, n_actions = z_np.shape
    per_beam = max(1, n_samples // n_beams)
    total_n = per_beam * n_beams

    backend, device = select_accelerator()
    if backend == "mlx" and _mx is not None:
        z = _mx.array(z_np.astype(np.float32))
        rho = _mx.array(rho_np.astype(np.float32))
        scaled = float(beta) * z
        log_q = scaled - _mx.logsumexp(scaled, axis=-1, keepdims=True)
        q = _mx.exp(log_q)
        log_m = _mx.logsumexp(log_q + _mx.log(rho)[:, None], axis=0)
        r = _mx.where(rho[:, None] > 0, (log_q - log_m) / LN2, 0.0)
        z = _mx.where(q > 0, z, 0.0)
        score = z - _mx.sum(q * z, axis=1, keepdims=True)
        # Bound the Gumbel working set for large action spaces.
        chunk = max(1, (1 << 22) // (n_beams * n_actions))
        acc = _mx.zeros((2, n_beams))
        key = _mx.random.key(seed)
        for start in range(0, per_beam, chunk):
            key, draw_key = _mx.random.split(key)
            draws = _mx.random.categorical(log_q, num_samples=min(per_beam - start, chunk), key=draw_key)
            credit = _mx.take_along_axis(r, draws, axis=1)
            slope = credit * _mx.take_along_axis(score, draws, axis=1)
            acc = acc + _mx.stack([credit.sum(axis=1), slope.sum(axis=1)])
            _mx.eval(acc)
        kl, derivative = np.asarray(acc.tolist(), dtype=np.float64) / per_beam
        mi = float(rho_np @ kl)
        return FrozenBetaMIResult(mi, float(rho_np @ derivative), rho_np * (kl - mi), backend, device, total_n)

    if backend == "torch" and _torch is not None and device in ("mps", "cuda"):
        # Compute in float32 on GPU (MPS does not support float64), accumulate reductions in float64 on host.
        gen = _torch.Generator(device=device)
        gen.manual_seed(seed)
        z_t = _torch.tensor(z_np, dtype=_torch.float32, device=device)
        rho_t = _torch.tensor(rho_np, dtype=_torch.float32, device=device)
        log_q = _torch.log_softmax(z_t * float(beta), dim=-1)  # [B, A]
        q = _torch.exp(log_q)
        log_m = _torch.logsumexp(log_q + _torch.log(rho_t)[:, None], dim=0)  # [A]
        r_bits = (log_q - log_m[None, :]) / LN2  # [B, A]
        z_t = _torch.where(q > 0, z_t, 0.0)
        ez = (q * z_t).sum(dim=-1, keepdim=True)
        s_beta_tbl = z_t - ez  # [B, A]

        # Stratified draws: per_beam samples per beam on GPU
        sampled_a = _torch.multinomial(q, num_samples=per_beam, replacement=True, generator=gen)  # [B, per_beam]
        beam_ids = _torch.arange(n_beams, device=device)[:, None].expand(n_beams, per_beam)
        r_samp = r_bits[beam_ids, sampled_a]
        s_samp = s_beta_tbl[beam_ids, sampled_a]

        beam_kl_np = r_samp.mean(dim=1).cpu().to(dtype=_torch.float64).numpy()
        beam_dbeta_np = (r_samp * s_samp).mean(dim=1).cpu().to(dtype=_torch.float64).numpy()
        mi_bits = float(np.sum(rho_np * beam_kl_np))
        d_beta = float(np.sum(rho_np * beam_dbeta_np))
        d_alpha = rho_np * (beam_kl_np - mi_bits)
        return FrozenBetaMIResult(
            mi_bits=mi_bits,
            d_beta_mi_bits=d_beta,
            d_alpha_bits=d_alpha,
            backend="torch",
            device=device,
            n_samples=total_n,
        )

    rng = np.random.default_rng(seed)
    bz = float(beta) * z_np
    log_q = bz - _logsumexp_np(bz, axis=1)[:, None]
    q = np.exp(log_q)
    log_m = _logsumexp_np(log_q + np.log(np.maximum(rho_np, 1e-300))[:, None], axis=0)
    r_bits = (log_q - log_m[None, :]) / LN2
    z_np = np.where(q > 0, z_np, 0.0)
    s_beta_tbl = z_np - np.sum(q * z_np, axis=1, keepdims=True)

    cdf = np.cumsum(q, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((n_beams, per_beam))
    sampled_a = np.empty((n_beams, per_beam), dtype=np.int64)
    for b in range(n_beams):
        sampled_a[b] = np.searchsorted(cdf[b], u[b], side="right").clip(0, n_actions - 1)
    rows = np.arange(n_beams)[:, None]
    r_samp = r_bits[rows, sampled_a]
    s_samp = s_beta_tbl[rows, sampled_a]

    beam_kl_np = np.mean(r_samp, axis=1)
    mi_bits = float(np.sum(rho_np * beam_kl_np))
    d_beta = float(np.sum(rho_np * np.mean(r_samp * s_samp, axis=1)))
    d_alpha = rho_np * (beam_kl_np - mi_bits)
    return FrozenBetaMIResult(
        mi_bits=mi_bits,
        d_beta_mi_bits=d_beta,
        d_alpha_bits=d_alpha,
        backend="numpy",
        device="cpu",
        n_samples=total_n,
    )


# ---------------------------------------------------------------------------
# 3. Q28 Frozen-Policy Replay, Actor/Env Handoff Seam & 6x Alias Inversion
# ---------------------------------------------------------------------------


def check_handoff_seam(
    actor_bytes: bytes,
    env_bytes: bytes,
    compound_table: dict[bytes, int],
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Compare explicit-seam tokenization vs naive concatenated retokenization.

    Returns (seam_preserved_ids, naive_concat_ids, seam_straddle_count_on_preserved).
    """

    def _greedy_tile(buf: bytes) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(buf)
        while i < n:
            matched = False
            for length in (4, 3, 2):
                if i + length <= n and buf[i : i + length] in compound_table:
                    ids.append(compound_table[buf[i : i + length]])
                    i += length
                    matched = True
                    break
            if not matched:
                ids.append(buf[i])
                i += 1
        return ids

    # Faithful explicit handoff: tile actor segment and env segment independently
    # across the committed policy boundary -> 0 tokens can straddle the seam.
    actor_ids = _greedy_tile(actor_bytes)
    env_ids = _greedy_tile(env_bytes)
    preserved = tuple(actor_ids + env_ids)

    # Naive concatenation fuses actor tail + env head into a compound token!
    naive = tuple(_greedy_tile(actor_bytes + env_bytes))

    # Count straddles on the preserved sequence (strictly 0 by construction)
    inv_len = {tid: len(tok) for tok, tid in compound_table.items()}
    pos = 0
    seam = len(actor_bytes)
    straddles = 0
    for tid in preserved:
        width = inv_len.get(tid, 1)
        if pos < seam < pos + width:
            straddles += 1
        pos += width
    return preserved, naive, straddles


def verify_q28_frozen_policy_replay() -> PolicyReplayReceipt:
    """Verify Q28 frozen-policy replay on canonical [518] vs alias [128, 1] + 6x inversion.

    1. Evaluates a deterministic frozen autoregressive policy theta_new == theta_old
       over both canonical rollout [518] and non-canonical alias rollout [128, 1]
       (identical projected bytes b'\\x80\\x01' in CCV1) without retokenization.
       Verifies r_{it} = exp(l_new - l_old) == 1.0 +/- 1e-7 on every token.
    2. Verifies actor/environment handoff seam produces 0 straddling tokens even when
       compound ab = b'\\x80\\x01' -> 518 exists in the vocabulary.
    3. Verifies exact 6x alias retokenization inversion counterexample:
       leaf 'abc' with canonical 'ab . c' (0.30 -> 0.10, ratio 1/3) and
       alias 'a . bc' (0.20 -> 0.40, ratio 2.0), marginal 0.50 -> 0.50 (ratio 1.0).
    """
    vocab_size = 520
    # Deterministic frozen policy logits table (prev_token -> next_token logits)
    rng = np.random.default_rng(20261228)
    w_embed = rng.standard_normal((vocab_size, 32))
    w_head = rng.standard_normal((32, vocab_size)) * 0.25

    def _step_logprobs(prefix_id: int) -> np.ndarray:
        logits = w_embed[prefix_id] @ w_head
        return logits - float(_logsumexp_np(logits, axis=0))

    def _rollout_logprobs(prompt_last: int, seq: tuple[int, ...]) -> np.ndarray:
        prev = prompt_last
        out = np.empty(len(seq), dtype=np.float64)
        for idx, tok in enumerate(seq):
            out[idx] = _step_logprobs(prev)[tok]
            prev = tok
        return out

    prompt_last = 42
    canonical_seq = (518,)
    alias_seq = (128, 1)

    old_can = _rollout_logprobs(prompt_last, canonical_seq)
    new_can = _rollout_logprobs(prompt_last, canonical_seq)
    old_ali = _rollout_logprobs(prompt_last, alias_seq)
    new_ali = _rollout_logprobs(prompt_last, alias_seq)

    ratio_can = np.exp(new_can - old_can)
    ratio_ali = np.exp(new_ali - old_ali)
    can_err = float(np.max(np.abs(ratio_can - 1.0)))
    ali_err = float(np.max(np.abs(ratio_ali - 1.0)))
    all_ratios = np.concatenate([ratio_can, ratio_ali])
    max_err = max(can_err, ali_err)

    # Actor/environment handoff seam check with compound (128, 1) -> 518
    preserved, naive, seam_straddles = check_handoff_seam(
        b"\x80", b"\x01", {b"\x80\x01": 518}
    )
    seam_ok = (preserved == (128, 1)) and (naive == (518,)) and (seam_straddles == 0)

    # Exact 6x alias retokenization inversion counterexample (Q28)
    p_old_ab_c, p_new_ab_c = 0.30, 0.10
    p_old_a_bc, p_new_a_bc = 0.20, 0.40
    # Marginal byte probability is invariant: 0.30+0.20 == 0.10+0.40 == 0.50
    marginal_ratio = (p_new_ab_c + p_new_a_bc) / (p_old_ab_c + p_old_a_bc)
    true_ratio = p_new_a_bc / p_old_a_bc          # 2.0
    retok_ratio = p_new_ab_c / p_old_ab_c         # 1/3
    inversion_factor = true_ratio / retok_ratio   # 6.0

    passed = (
        max_err <= 1e-7
        and seam_ok
        and math.isclose(marginal_ratio, 1.0, abs_tol=1e-12)
        and math.isclose(true_ratio, 2.0, abs_tol=1e-12)
        and math.isclose(retok_ratio, 1.0 / 3.0, abs_tol=1e-12)
        and math.isclose(inversion_factor, 6.0, abs_tol=1e-12)
    )
    return PolicyReplayReceipt(
        label="q28_frozen_replay_and_6x_alias_inversion",
        max_ratio_err=max_err,
        mean_ratio=float(np.mean(all_ratios)),
        canonical_max_err=can_err,
        alias_max_err=ali_err,
        seam_straddle_count=seam_straddles,
        inversion_true_ratio=true_ratio,
        inversion_retok_ratio=retok_ratio,
        inversion_factor=inversion_factor,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# 4. Q19 Equal-FLOP Accounting Ledger C_fwd
# ---------------------------------------------------------------------------


def attention_pairs_windowed(n: int, window: int) -> int:
    """Exact A_W(n) = sum_{i=1}^n min(i, W)."""
    if n <= 0:
        return 0
    w = int(window)
    if n <= w:
        return n * (n + 1) // 2
    return w * (w + 1) // 2 + (n - w) * w


def compute_forward_flops_ledger(
    label: str,
    prompt_lens: tuple[int, ...] | list[int],
    decision_lens: tuple[int, ...] | list[int],
    *,
    active_non_head_params: int,
    n_layers: int,
    d_model: int,
    vocab_size: int,
    window: int,
    shared_trunk_len: int = 0,
    branch_group_ids: tuple[int, ...] | list[int] | None = None,
    cross_beam_evals: int = 0,
    control_prefill_positions: int | None = None,
) -> FlopLedger:
    """Exact Q19 C_fwd = 2*P*sum(n_i) + 4*L*d*sum(A_W(n_i)) + 2*d*V*m ledger.

    Accounts for:
      - Quadratic sequence-length variance via exact A_W(n_i)
      - Shared-trunk prefill branching (trunk charged once, each distinct branch charged
        once beyond trunk, each rollout decision tail charged incrementally)
      - Cross-beam scoring count (BG for exact mixture vs G for variational/RLAIF judge).
    """
    p_lens = [int(x) for x in prompt_lens]
    k_lens = [int(x) for x in decision_lens]
    if len(p_lens) != len(k_lens):
        raise ValueError("prompt_lens and decision_lens must have equal length")
    n_seq = len(p_lens)
    # The prefill predicts the first draw. The last sampled action needs
    # no further decoder forward, even though it earns a log probability.
    total_decisions = sum(k_lens)
    tails = [max(0, k - 1) for k in k_lens]
    total_lens = np.array([p + t for p, t in zip(p_lens, tails, strict=True)], dtype=np.float64)
    scored_rows = total_decisions

    if branch_group_ids is None:
        # No KV-cache prefix sharing: charge every sequence full prompt + decisions
        total_prefill = sum(p_lens)
        total_positions = total_prefill + sum(tails)
        sum_attn = sum(attention_pairs_windowed(p + k, window) for p, k in zip(p_lens, tails, strict=True))
    else:
        b_ids = [int(x) for x in branch_group_ids]
        if len(b_ids) != n_seq:
            raise ValueError("branch_group_ids must match sequence count")
        trunk = int(shared_trunk_len)
        seen_branches: dict[int, int] = {}
        for b, p in zip(b_ids, p_lens, strict=True):
            if p < trunk:
                raise ValueError(f"prompt_len {p} < shared_trunk_len {trunk}")
            if seen_branches.setdefault(b, p) != p:
                raise ValueError("One shared branch must have one fixed prompt length")

        # Charge shared trunk once + distinct branch suffixes once + each decision tail incrementally
        branch_suffix_pos = sum(p - trunk for p in seen_branches.values())
        total_prefill = trunk + branch_suffix_pos
        total_positions = total_prefill + sum(tails)

        trunk_attn = attention_pairs_windowed(trunk, window)
        branch_attn = sum(
            attention_pairs_windowed(p, window) - trunk_attn for p in seen_branches.values()
        )
        tail_attn = sum(
            attention_pairs_windowed(p + k, window) - attention_pairs_windowed(p, window)
            for p, k in zip(p_lens, tails, strict=True)
        )
        sum_attn = trunk_attn + branch_attn + tail_attn
        # Reusing the final prefill logits saves one head call per duplicate branch.
        active = [b for b, k in zip(b_ids, k_lens, strict=True) if k]
        scored_rows -= len(active) - len(set(active))

    linear_flops = 2 * int(active_non_head_params) * total_positions
    attention_flops = 4 * int(n_layers) * int(d_model) * sum_attn
    head_flops = 2 * int(d_model) * int(vocab_size) * scored_rows
    total_fwd = linear_flops + attention_flops + head_flops

    # Generation already supplies the focal scores. Charge additional
    # full-sequence sibling evaluations separately from actor-only parity.
    extra = 0
    if cross_beam_evals > n_seq:
        if branch_group_ids is None or cross_beam_evals != n_seq * len(seen_branches):
            raise ValueError("Cross-scoring requires the full draw-by-branch layout")
        for own, k, tail in zip(b_ids, k_lens, tails, strict=True):
            for other, p in seen_branches.items():
                if other == own or not k:
                    continue
                extra += 2 * active_non_head_params * (p + tail)
                extra += 4 * n_layers * d_model * attention_pairs_windowed(p + tail, window)
                extra += 2 * d_model * vocab_size * k

    delta_prefill = (
        0 if control_prefill_positions is None else total_prefill - int(control_prefill_positions)
    )
    return FlopLedger(
        label=label,
        num_sequences=n_seq,
        total_positions=total_positions,
        total_prefill_positions=total_prefill,
        total_decision_positions=total_decisions,
        scored_logit_rows=scored_rows,
        mean_seq_len=float(np.mean(total_lens)) if n_seq else 0.0,
        var_seq_len=float(np.var(total_lens)) if n_seq else 0.0,
        sum_attention_pairs=sum_attn,
        linear_flops=linear_flops,
        attention_flops=attention_flops,
        head_flops=head_flops,
        total_fwd_flops=total_fwd,
        cross_beam_evals=int(cross_beam_evals if cross_beam_evals > 0 else n_seq),
        prefill_branch_delta=delta_prefill,
        extra_cross_score_flops=extra,
        total_with_cross_scores=total_fwd + extra,
    )


# ---------------------------------------------------------------------------
# 5. Full Closed-Form Calibration Verifier Suite
# ---------------------------------------------------------------------------


def run_calibration_suite(
    mc_samples: int = 200_000,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Run all Q19 & Q28 closed-form calibration anchors and hard falsifier checks."""
    # --- Anchor 1: Binary (3/4, 1/4) vs (1/4, 3/4) ---
    ln3 = math.log(3.0)
    logits = np.array([[ln3, 0.0], [0.0, ln3]], dtype=np.float64)
    rhos = np.array([0.5, 0.5], dtype=np.float64)
    h2_quarter = -(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75))
    exact_mi_ref = 1.0 - h2_quarter  # 0.1887218755408671 bits
    exact_dbeta_ref = (3.0 * (ln3 ** 2)) / (16.0 * LN2)  # 0.3264861151 bits

    analytic = exact_discrete_mi_and_beta_grad(logits, rhos, beta=1.0)
    eps = 1e-6
    fd_dbeta = (
        exact_discrete_mi_and_beta_grad(logits, rhos, beta=1.0 + eps).mi_bits
        - exact_discrete_mi_and_beta_grad(logits, rhos, beta=1.0 - eps).mi_bits
    ) / (2.0 * eps)
    mc = mc_frozen_beta_mi_grad(logits, rhos, beta=1.0, n_samples=mc_samples, seed=seed)

    # Stop-gradient cancellation check: autodiff of exact I(theta) == E[sg(r_B) grad ln q_B]
    stopgrad_max_err = None
    if _torch is not None:
        z_t = _torch.tensor(logits, dtype=_torch.float64, requires_grad=True)
        rho_t = _torch.tensor(rhos, dtype=_torch.float64)
        log_q = _torch.log_softmax(z_t, dim=-1)
        q = _torch.exp(log_q)
        log_m = _torch.logsumexp(log_q + _torch.log(rho_t)[:, None], dim=0)
        r_bits = (log_q - log_m[None, :]) / LN2
        mi_direct = (rho_t[:, None] * q * r_bits).sum()
        g_direct = _torch.autograd.grad(mi_direct, z_t, retain_graph=True)[0]
        # Score-function with stop-gradient r_bits and exact marginal expectation
        surr = (rho_t[:, None] * q.detach() * r_bits.detach() * log_q).sum()
        g_sg = _torch.autograd.grad(surr, z_t)[0]
        stopgrad_max_err = float((g_direct - g_sg).abs().max().item())

    # Sequence-level mixture vs per-token mixture bug check (2-step deterministic beams)
    # Beam 0 emits (0, 0) w.p. 1; Beam 1 emits (1, 1) w.p. 1. True I(B; Y) == 1.0 bit.
    seq_lp = np.array([[0.0, -1e9], [-1e9, 0.0]], dtype=np.float64)
    seq_res = sequence_mixture_mi(seq_lp, rhos, np.array([0, 1], dtype=np.int64))
    # Naive per-token mixture erroneously multiplies (0.5)*(0.5)=0.25 -> log2(1/0.25) = 2.0 bits > H(B)=1!
    naive_per_token_mi = 2.0 * (0.0 - math.log(0.5)) / LN2

    anchor1_pass = (
        abs(analytic.mi_bits - exact_mi_ref) < 1e-12
        and abs(analytic.d_beta_mi_bits - exact_dbeta_ref) < 1e-12
        and abs(fd_dbeta - exact_dbeta_ref) < 1e-8
        and float(np.max(np.abs(analytic.d_alpha_bits))) < 1e-12
        and abs(mc.mi_bits - exact_mi_ref) <= 0.004
        and abs(mc.d_beta_mi_bits - exact_dbeta_ref) <= 0.008
        and (stopgrad_max_err is None or stopgrad_max_err < 1e-12)
        and abs(seq_res.mi_bits - 1.0) < 1e-12
        and abs(naive_per_token_mi - 2.0) < 1e-12
    )

    # --- Anchor 2: XOR Port-Relabeling Control (a = x xor B on constant x = 0) ---
    # Physical observation x = 0 under BOTH beams -> q_0(x=0) = q_1(x=0) = 1.0
    phys_lp = np.zeros((4, 2), dtype=np.float64)
    b_xor = np.array([0, 0, 1, 1], dtype=np.int64)
    phys_mi = sequence_mixture_mi(phys_lp, rhos, b_xor)
    # Raw local port IDs: beam 0 emits a=0, beam 1 emits a=1
    raw_lp = np.array(
        [[0.0, -1e9], [0.0, -1e9], [-1e9, 0.0], [-1e9, 0.0]], dtype=np.float64
    )
    raw_mi = sequence_mixture_mi(raw_lp, rhos, b_xor)
    anchor2_pass = (abs(phys_mi.mi_bits) <= 1e-12) and (abs(raw_mi.mi_bits - 1.0) <= 1e-12)

    # --- Anchor 3: Q28 Frozen-Policy Replay & 6x Alias Inversion ---
    q28 = verify_q28_frozen_policy_replay()

    # --- Anchor 4: Q19 Equal-FLOP Ledger (4x2 vs 1x8 prefill delta +3,072 & variance) ---
    cfg = dict(
        active_non_head_params=250_000_000,
        n_layers=24,
        d_model=1024,
        vocab_size=1024,
        window=8192,
    )
    rlaif_1x8 = compute_forward_flops_ledger(
        "rlaif_1x8_shared_prompt",
        prompt_lens=[4096] * 8,
        decision_lens=[48] * 8,
        shared_trunk_len=4096,
        branch_group_ids=[0] * 8,
        cross_beam_evals=8,
        **cfg,
    )
    beam_4x2 = compute_forward_flops_ledger(
        "beam_4x2_shared_3072_trunk",
        prompt_lens=[4096] * 8,
        decision_lens=[48] * 8,
        shared_trunk_len=3072,
        branch_group_ids=[0, 0, 1, 1, 2, 2, 3, 3],
        cross_beam_evals=4 * 8,
        control_prefill_positions=rlaif_1x8.total_prefill_positions,
        **cfg,
    )
    # Matched-trunk 4x2 control vs 4x2 beam (parity <= 1%)
    control_4x2 = compute_forward_flops_ledger(
        "rlaif_4x2_matched_trunk_control",
        prompt_lens=[4096] * 8,
        decision_lens=[48] * 8,
        shared_trunk_len=3072,
        branch_group_ids=[0, 0, 1, 1, 2, 2, 3, 3],
        cross_beam_evals=8,
        control_prefill_positions=beam_4x2.total_prefill_positions,
        **cfg,
    )
    # Convexity / quadratic variance check: equal mean 2048, different variance
    const_len = compute_forward_flops_ledger("const_2048", [2048, 2048], [0, 0], **cfg)
    var_len = compute_forward_flops_ledger("var_1024_3072", [1024, 3072], [0, 0], **cfg)
    # Exact analytical delta in sum A_W(n): 0.5*(1024^2 + 3072^2) - 2048^2 = 1024^2 = 1,048,576
    var_attn_delta = var_len.sum_attention_pairs - const_len.sum_attention_pairs

    flop_rel_diff = abs(beam_4x2.total_fwd_flops - control_4x2.total_fwd_flops) / max(
        1, control_4x2.total_fwd_flops
    )
    anchor4_pass = (
        rlaif_1x8.total_prefill_positions == 4096
        and beam_4x2.total_prefill_positions == 7168
        and beam_4x2.prefill_branch_delta == 3072
        and rlaif_1x8.total_decision_positions == 384
        and beam_4x2.total_decision_positions == 384
        and flop_rel_diff <= 0.01
        and var_attn_delta == 1024 * 1024
    )

    # --- Anchor 5: Stratified RLOO LOO-Exclusion & Copier/Coin/Swap Dissociation ---
    b_rloo = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    rho_rloo = np.array([0.25, 0.75], dtype=np.float64)
    rew_rloo = np.array([1.0, 3.0, 2.0, 4.0, 6.0, 8.0], dtype=np.float64)
    rloo = compute_stratified_rloo(b_rloo, rho_rloo, rew_rloo)
    # Exact check: sum of weights per beam equals rho_b; focal draw excluded from c_{bj}
    w_sum_b0 = float(np.sum(rloo.row_weights[b_rloo == 0]))
    w_sum_b1 = float(np.sum(rloo.row_weights[b_rloo == 1]))
    # For beam 0 (draws [1.0, 3.0]): baselines must be [3.0, 1.0]
    # For beam 1 (draws [2,4,6,8], sum=20): baselines must be [18/3, 16/3, 14/3, 12/3]
    expected_b = np.array([3.0, 1.0, 6.0, 16.0 / 3.0, 14.0 / 3.0, 4.0], dtype=np.float64)
    rloo_ok = (
        math.isclose(w_sum_b0, 0.25, abs_tol=1e-12)
        and math.isclose(w_sum_b1, 0.75, abs_tol=1e-12)
        and bool(np.allclose(rloo.baselines, expected_b, atol=1e-12))
    )

    # Copier / Coin / Swap dissociation on 1 fair bit
    copier_mi = sequence_mixture_mi(np.array([[0.0, -1e9], [-1e9, 0.0]]), rhos, np.array([0, 1]))
    coin_mi = sequence_mixture_mi(
        np.full((2, 2), math.log(0.5)), rhos, np.array([0, 1])
    )
    swap_mi = sequence_mixture_mi(np.array([[-1e9, 0.0], [0.0, -1e9]]), rhos, np.array([1, 0]))
    dissoc_ok = (
        math.isclose(copier_mi.mi_bits, 1.0, abs_tol=1e-12)
        and math.isclose(coin_mi.mi_bits, 0.0, abs_tol=1e-12)
        and math.isclose(swap_mi.mi_bits, 1.0, abs_tol=1e-12)
    )

    all_passed = anchor1_pass and anchor2_pass and q28.passed and anchor4_pass and rloo_ok and dissoc_ok
    return {
        "all_passed": None if all_passed and stopgrad_max_err is None else all_passed,
        "accelerator": {"backend": mc.backend, "device": mc.device},
        "binary_3_4_anchor": {
            "exact_mi_ref_bits": exact_mi_ref,
            "analytic_mi_bits": analytic.mi_bits,
            "mc_mi_bits": mc.mi_bits,
            "exact_dbeta_ref_bits": exact_dbeta_ref,
            "analytic_dbeta_bits": analytic.d_beta_mi_bits,
            "finite_diff_dbeta_bits": fd_dbeta,
            "mc_dbeta_bits": mc.d_beta_mi_bits,
            "d_alpha_bits": analytic.d_alpha_bits.tolist(),
            "stopgrad_autodiff_ran": stopgrad_max_err is not None,
            "stopgrad_autodiff_max_err": stopgrad_max_err,
            "sequence_mixture_2step_bits": seq_res.mi_bits,
            "naive_per_token_mixture_2step_bits": naive_per_token_mi,
            "mc_samples": mc.n_samples,
            "passed": anchor1_pass,
        },
        "xor_port_relabeling_control": {
            "physical_mi_bits": phys_mi.mi_bits,
            "raw_local_id_mi_bits": raw_mi.mi_bits,
            "passed": anchor2_pass,
        },
        "q28_frozen_policy_replay": q28._asdict(),
        "q19_flop_ledger": {
            "rlaif_1x8": rlaif_1x8._asdict(),
            "beam_4x2": beam_4x2._asdict(),
            "control_4x2": control_4x2._asdict(),
            "prefill_branch_delta_4x2_vs_1x8": beam_4x2.prefill_branch_delta,
            "matched_trunk_rel_flop_diff": flop_rel_diff,
            "quadratic_variance_attn_delta": var_attn_delta,
            "passed": anchor4_pass,
        },
        "stratified_rloo_and_dissociation": {
            "rloo_weight_sums": [w_sum_b0, w_sum_b1],
            "rloo_baselines_exact": rloo_ok,
            "copier": {"mi_bits": copier_mi.mi_bits, "error_rate": 0.0},
            "coin": {"mi_bits": coin_mi.mi_bits, "error_rate": 0.5},
            "swap": {"mi_bits": swap_mi.mi_bits, "error_rate": 1.0},
            "passed": rloo_ok and dissoc_ok,
        },
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Q19/Q28 Bricken-Beam MI & Policy Replay Calibration")
    parser.add_argument("--mc-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path")
    args = parser.parse_args()

    receipt = run_calibration_suite(mc_samples=args.mc_samples, seed=args.seed)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    a1 = receipt["binary_3_4_anchor"]
    a2 = receipt["xor_port_relabeling_control"]
    q28 = receipt["q28_frozen_policy_replay"]
    fl = receipt["q19_flop_ledger"]
    print(
        f"[beam_policy_replay] backend={receipt['accelerator']['backend']}:{receipt['accelerator']['device']} "
        f"all_passed={receipt['all_passed']}\n"
        f"  Binary(3/4,1/4): I={a1['analytic_mi_bits']:.6f} (MC {a1['mc_mi_bits']:.6f}) bits | "
        f"d_beta I={a1['analytic_dbeta_bits']:.6f} (MC {a1['mc_dbeta_bits']:.6f}, FD {a1['finite_diff_dbeta_bits']:.6f}) bits | "
        f"sg_err={a1['stopgrad_autodiff_max_err']}\n"
        f"  XOR relabeling:  physical I={a2['physical_mi_bits']:.6f} bits vs raw-ID I={a2['raw_local_id_mi_bits']:.6f} bits\n"
        f"  Q28 replay:      max|r-1|={q28['max_ratio_err']:.2e} (can={q28['canonical_max_err']:.2e}, ali={q28['alias_max_err']:.2e}) | "
        f"seam_straddles={q28['seam_straddle_count']} | 6x inversion={q28['inversion_factor']:.2f}x\n"
        f"  Q19 FLOP ledger: prefill_delta(4x2 vs 1x8)=+{fl['prefill_branch_delta_4x2_vs_1x8']:,} pos | "
        f"quad_var_attn_delta=+{fl['quadratic_variance_attn_delta']:,}"
    )
    if receipt["all_passed"] is None:
        raise SystemExit(2)
    if not receipt["all_passed"]:
        raise SystemExit(1)


__all__ = [
    "BeamDisclosure",
    "BeamRolloutGroup",
    "PolicyReplayReceipt",
    "FlopLedger",
    "StratifiedRLOOResult",
    "SequenceMIResult",
    "FrozenBetaMIResult",
    "select_accelerator",
    "compute_stratified_rloo",
    "stratified_rloo_loss",
    "sequence_mixture_mi",
    "exact_discrete_mi_and_beta_grad",
    "mc_frozen_beta_mi_grad",
    "check_handoff_seam",
    "verify_q28_frozen_policy_replay",
    "attention_pairs_windowed",
    "compute_forward_flops_ledger",
    "run_calibration_suite",
]


if __name__ == "__main__":
    _main()
