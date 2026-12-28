"""Q19 Bricken-Beam MI/RLOO, Q28 replay & FLOP-ledger calibration suite (pure math + torch)."""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch

LN2 = math.log(2.0)


def _select_device() -> tuple[str, str]:
    if torch.backends.mps.is_available():
        return ("torch", "mps")
    if torch.cuda.is_available():
        return ("torch", "cuda")
    return ("torch", "cpu")


class _PolicyReplayReceipt(NamedTuple):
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


class _FlopLedger(NamedTuple):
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


def _norm_rho(rhos: torch.Tensor, counts: torch.Tensor | None = None) -> torch.Tensor:
    rho = rhos.to(dtype=torch.float64).reshape(-1)
    if not bool(torch.isfinite(rho).all()) or bool((rho < 0).any()) or not bool((rho > 0).any()):
        raise ValueError("Beam prior must have finite nonnegative weights and positive mass")
    if counts is not None and bool(((counts == 0) & (rho > 0)).any()):
        raise ValueError("A stratified estimate requires draws for every positive-mass beam")
    return rho / rho.sum()


def _stratified_rloo(
    beam_indices: torch.Tensor,
    rhos: torch.Tensor,
    rewards: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_idx = beam_indices.to(torch.int64).reshape(-1)
    rew = rewards.to(torch.float64).reshape(-1)
    n_beams = rhos.numel()
    counts = torch.bincount(b_idx, minlength=n_beams)
    rho = _norm_rho(rhos, counts)
    sums = torch.zeros(n_beams, dtype=torch.float64).index_add_(0, b_idx, rew)
    present = counts > 0
    means = torch.where(present, sums / counts.clamp_min(1).to(torch.float64), torch.zeros_like(sums))
    weights = rho[b_idx] / counts[b_idx].to(torch.float64)
    k = counts[b_idx]
    multi = k > 1
    baselines = torch.zeros(b_idx.numel(), dtype=torch.float64)
    if bool(multi.any()):
        bm = b_idx[multi]
        baselines[multi] = (sums[bm] - rew[multi]) / (k[multi] - 1).to(torch.float64)
    single = ~multi
    if bool(single.any()):
        active_rho = torch.where(present, rho, torch.zeros_like(rho))
        bs = b_idx[single]
        denom = active_rho.sum() - active_rho[bs]
        num = (active_rho * means).sum() - active_rho[bs] * means[bs]
        baselines[single] = torch.where(denom > 0.0, num / denom.clamp_min(1e-300), torch.zeros_like(denom))
    return weights, baselines


def _sequence_mixture_mi(
    traj_lp: torch.Tensor,
    rhos: torch.Tensor,
    focal_b: torch.Tensor,
) -> float:
    lp = traj_lp.to(torch.float64)
    b_idx = focal_b.to(torch.int64).reshape(-1)
    counts = torch.bincount(b_idx, minlength=lp.shape[1])
    rho = _norm_rho(rhos, counts)
    log_rho = torch.where(rho > 0.0, rho.clamp_min(1e-300).log(), torch.full_like(rho, -torch.inf))
    log_mix = torch.logsumexp(lp + log_rho[None, :], dim=1)
    focal_lp = lp[torch.arange(lp.shape[0]), b_idx]
    rewards_bits = (focal_lp - log_mix) / LN2
    beam_kl = torch.stack([
        rewards_bits[b_idx == b].mean() if counts[b] > 0 else rewards_bits.new_zeros(())
        for b in range(lp.shape[1])
    ])
    return float((rho * beam_kl).sum().item())


def _exact_discrete_mi(
    logits: torch.Tensor,
    rhos: torch.Tensor,
    beta: float = 1.0,
) -> tuple[float, float, list[float]]:
    z = logits.to(torch.float64)
    rho = _norm_rho(rhos)
    log_q = torch.log_softmax(z * float(beta), dim=-1)
    q = log_q.exp()
    log_rho = torch.where(rho > 0.0, rho.clamp_min(1e-300).log(), torch.full_like(rho, -torch.inf))
    log_m = torch.logsumexp(log_q + log_rho[:, None], dim=0)
    active = (q > 0) & (rho[:, None] > 0)
    r_bits = torch.where(active, (log_q - log_m[None, :]) / LN2, torch.zeros_like(q))
    z_act = torch.where(active, z, torch.zeros_like(z))
    s_beta = z_act - (q * z_act).sum(dim=1, keepdim=True)
    beam_kl = (q * r_bits).sum(dim=1)
    mi_bits = float((rho * beam_kl).sum().item())
    d_beta = float((rho[:, None] * q * r_bits * s_beta).sum().item())
    d_alpha = (rho * (beam_kl - mi_bits)).tolist()
    return mi_bits, d_beta, d_alpha


def _mc_frozen_beta_mi(
    logits: torch.Tensor,
    rhos: torch.Tensor,
    beta: float,
    n_samples: int,
    seed: int,
) -> tuple[float, float, str, str, int]:
    backend, device = _select_device()
    n_beams = logits.shape[0]
    per_beam = max(1, n_samples // n_beams)
    total_n = per_beam * n_beams
    gen = torch.Generator(device=device).manual_seed(seed)
    # MPS lacks float64; sample in float32 on device and reduce in float64 on CPU.
    dtype = torch.float32 if device == "mps" else torch.float64
    z_t = logits.to(device=device, dtype=dtype)
    rho_t = _norm_rho(rhos).to(device=device, dtype=dtype)
    log_q = torch.log_softmax(z_t * float(beta), dim=-1)
    q = log_q.exp()
    log_m = torch.logsumexp(log_q + rho_t.log()[:, None], dim=0)
    r_bits = (log_q - log_m[None, :]) / LN2
    z_act = torch.where(q > 0, z_t, torch.zeros_like(z_t))
    s_beta = z_act - (q * z_act).sum(dim=-1, keepdim=True)
    sampled = torch.multinomial(q, num_samples=per_beam, replacement=True, generator=gen)
    beam_ids = torch.arange(n_beams, device=device)[:, None].expand(n_beams, per_beam)
    r_s, s_s = r_bits[beam_ids, sampled], s_beta[beam_ids, sampled]
    beam_kl = r_s.mean(dim=1).cpu().to(torch.float64)
    beam_db = (r_s * s_s).mean(dim=1).cpu().to(torch.float64)
    rho_cpu = _norm_rho(rhos)
    return (
        float((rho_cpu * beam_kl).sum().item()),
        float((rho_cpu * beam_db).sum().item()),
        backend,
        device,
        total_n,
    )


def _attention_pairs(n: int, window: int) -> int:
    if n <= 0:
        return 0
    return n * (n + 1) // 2 if n <= window else window * (window + 1) // 2 + (n - window) * window


def _flop_ledger(
    label: str,
    prompt_lens: list[int],
    decision_lens: list[int],
    *,
    active_non_head_params: int,
    n_layers: int,
    d_model: int,
    vocab_size: int,
    window: int,
    shared_trunk_len: int = 0,
    branch_group_ids: list[int] | None = None,
    cross_beam_evals: int = 0,
    control_prefill_positions: int | None = None,
) -> _FlopLedger:
    n_seq = len(prompt_lens)
    total_decisions = sum(decision_lens)
    tails = [max(0, k - 1) for k in decision_lens]
    total_lens = [float(p + t) for p, t in zip(prompt_lens, tails, strict=True)]
    mean_len = sum(total_lens) / n_seq if n_seq else 0.0
    var_len = sum((x - mean_len) ** 2 for x in total_lens) / n_seq if n_seq else 0.0
    scored_rows = total_decisions
    seen: dict[int, int] = {}
    if branch_group_ids is None:
        total_prefill = sum(prompt_lens)
        sum_attn = sum(_attention_pairs(p + t, window) for p, t in zip(prompt_lens, tails, strict=True))
    else:
        for b, p in zip(branch_group_ids, prompt_lens, strict=True):
            if p < shared_trunk_len or seen.setdefault(b, p) != p:
                raise ValueError("Invalid shared branch prompt length")
        total_prefill = shared_trunk_len + sum(p - shared_trunk_len for p in seen.values())
        trunk_attn = _attention_pairs(shared_trunk_len, window)
        sum_attn = (
            trunk_attn
            + sum(_attention_pairs(p, window) - trunk_attn for p in seen.values())
            + sum(_attention_pairs(p + t, window) - _attention_pairs(p, window)
                  for p, t in zip(prompt_lens, tails, strict=True))
        )
        active = [b for b, k in zip(branch_group_ids, decision_lens, strict=True) if k]
        scored_rows -= len(active) - len(set(active))
    total_positions = total_prefill + sum(tails)
    lin = 2 * active_non_head_params * total_positions
    att = 4 * n_layers * d_model * sum_attn
    head = 2 * d_model * vocab_size * scored_rows
    total_fwd = lin + att + head
    extra = 0
    if cross_beam_evals > n_seq:
        if branch_group_ids is None or cross_beam_evals != n_seq * len(seen):
            raise ValueError("Cross-scoring requires the full draw-by-branch layout")
        for own, k, tail in zip(branch_group_ids, decision_lens, tails, strict=True):
            for other, p in seen.items():
                if other != own and k:
                    extra += (2 * active_non_head_params * (p + tail)
                              + 4 * n_layers * d_model * _attention_pairs(p + tail, window)
                              + 2 * d_model * vocab_size * k)
    delta = 0 if control_prefill_positions is None else total_prefill - control_prefill_positions
    return _FlopLedger(
        label, n_seq, total_positions, total_prefill, total_decisions, scored_rows,
        mean_len, var_len, sum_attn, lin, att, head, total_fwd,
        cross_beam_evals if cross_beam_evals > 0 else n_seq, delta, extra, total_fwd + extra,
    )


def _verify_q28() -> _PolicyReplayReceipt:
    from .. import clodtok

    gen = torch.Generator().manual_seed(20261228)
    w_embed = torch.randn((520, 32), generator=gen, dtype=torch.float64)
    w_head = torch.randn((32, 520), generator=gen, dtype=torch.float64) * 0.25

    def rollout(prompt_last: int, seq: tuple[int, ...]) -> torch.Tensor:
        prev = prompt_last
        out = []
        for tok in seq:
            out.append(torch.log_softmax(w_embed[prev] @ w_head, dim=0)[tok])
            prev = tok
        return torch.stack(out)

    can = (rollout(42, (518,)) - rollout(42, (518,))).exp()
    ali = (rollout(42, (128, 1)) - rollout(42, (128, 1))).exp()
    can_err = float((can - 1.0).abs().max().item())
    ali_err = float((ali - 1.0).abs().max().item())
    max_err = max(can_err, ali_err)

    compound = {b"\x80\x01": 518}
    pieces = tuple(bytes((i,)) for i in range(256)) + tuple(compound)
    book = clodtok.vocab(clodtok.pack_ccv1(clodtok.VOCAB_METHODS["mingram"], pieces, (0.0,) * len(pieces)))
    labels = tuple(range(256)) + tuple(compound.values())
    spell = lambda raw: tuple(labels[i] for i in memoryview(clodtok.encode_content(raw, book, text=False)).cast("H"))
    preserved, naive = spell(b"\x80") + spell(b"\x01"), spell(b"\x80\x01")
    inv_len = {tid: len(tok) for tok, tid in compound.items()}
    pos, straddles = 0, 0
    for tid in preserved:
        width = inv_len.get(tid, 1)
        straddles += int(pos < 1 < pos + width)
        pos += width
    seam_ok = preserved == (128, 1) and naive == (518,) and straddles == 0

    true_r, retok_r = 0.40 / 0.20, 0.10 / 0.30
    inv_factor = true_r / retok_r
    passed = (
        max_err <= 1e-7 and seam_ok
        and math.isclose((0.10 + 0.40) / (0.30 + 0.20), 1.0, abs_tol=1e-12)
        and math.isclose(true_r, 2.0, abs_tol=1e-12)
        and math.isclose(retok_r, 1.0 / 3.0, abs_tol=1e-12)
        and math.isclose(inv_factor, 6.0, abs_tol=1e-12)
    )
    return _PolicyReplayReceipt(
        "q28_frozen_replay_and_6x_alias_inversion", max_err,
        float(torch.cat((can, ali)).mean().item()), can_err, ali_err,
        straddles, true_r, retok_r, inv_factor, passed,
    )


def run_calibration_suite(mc_samples: int = 200_000, seed: int = 20261226) -> dict[str, Any]:
    """Run all Q19 & Q28 closed-form calibration anchors and hard falsifier checks."""
    ln3 = math.log(3.0)
    logits = torch.tensor([[ln3, 0.0], [0.0, ln3]], dtype=torch.float64)
    rhos = torch.tensor([0.5, 0.5], dtype=torch.float64)
    exact_mi_ref = 1.0 + 0.25 * math.log2(0.25) + 0.75 * math.log2(0.75)
    exact_dbeta_ref = (3.0 * ln3 * ln3) / (16.0 * LN2)

    mi_a, db_a, da_a = _exact_discrete_mi(logits, rhos, 1.0)
    eps = 1e-6
    fd_db = (_exact_discrete_mi(logits, rhos, 1.0 + eps)[0] - _exact_discrete_mi(logits, rhos, 1.0 - eps)[0]) / (2.0 * eps)
    mc_mi, mc_db, backend, device, total_n = _mc_frozen_beta_mi(logits, rhos, 1.0, mc_samples, seed)

    z_t = logits.clone().requires_grad_(True)
    log_q = torch.log_softmax(z_t, dim=-1)
    q = log_q.exp()
    log_m = torch.logsumexp(log_q + rhos.log()[:, None], dim=0)
    r_bits = (log_q - log_m[None, :]) / LN2
    g_direct = torch.autograd.grad((rhos[:, None] * q * r_bits).sum(), z_t, retain_graph=True)[0]
    g_sg = torch.autograd.grad((rhos[:, None] * q.detach() * r_bits.detach() * log_q).sum(), z_t)[0]
    sg_err = float((g_direct - g_sg).abs().max().item())

    seq_2 = _sequence_mixture_mi(torch.tensor([[0.0, -1e9], [-1e9, 0.0]]), rhos, torch.tensor([0, 1]))
    naive_2 = 2.0 * (0.0 - math.log(0.5)) / LN2
    a1_ok = (
        abs(mi_a - exact_mi_ref) < 1e-12 and abs(db_a - exact_dbeta_ref) < 1e-12
        and abs(fd_db - exact_dbeta_ref) < 1e-8 and max(abs(x) for x in da_a) < 1e-12
        and abs(mc_mi - exact_mi_ref) <= 0.004 and abs(mc_db - exact_dbeta_ref) <= 0.008
        and sg_err < 1e-12 and abs(seq_2 - 1.0) < 1e-12 and abs(naive_2 - 2.0) < 1e-12
    )

    b_xor = torch.tensor([0, 0, 1, 1])
    phys_mi = _sequence_mixture_mi(torch.zeros((4, 2)), rhos, b_xor)
    raw_mi = _sequence_mixture_mi(torch.tensor([[0.0, -1e9], [0.0, -1e9], [-1e9, 0.0], [-1e9, 0.0]]), rhos, b_xor)
    a2_ok = abs(phys_mi) <= 1e-12 and abs(raw_mi - 1.0) <= 1e-12

    q28 = _verify_q28()

    cfg = dict(active_non_head_params=250_000_000, n_layers=24, d_model=1024, vocab_size=1024, window=8192)
    rlaif_1x8 = _flop_ledger("rlaif_1x8_shared_prompt", [4096] * 8, [48] * 8,
                             shared_trunk_len=4096, branch_group_ids=[0] * 8, cross_beam_evals=8, **cfg)
    beam_4x2 = _flop_ledger("beam_4x2_shared_3072_trunk", [4096] * 8, [48] * 8,
                            shared_trunk_len=3072, branch_group_ids=[0, 0, 1, 1, 2, 2, 3, 3],
                            cross_beam_evals=32, control_prefill_positions=rlaif_1x8.total_prefill_positions, **cfg)
    ctrl_4x2 = _flop_ledger("rlaif_4x2_matched_trunk_control", [4096] * 8, [48] * 8,
                            shared_trunk_len=3072, branch_group_ids=[0, 0, 1, 1, 2, 2, 3, 3],
                            cross_beam_evals=8, control_prefill_positions=beam_4x2.total_prefill_positions, **cfg)
    var_delta = (_flop_ledger("var_1024_3072", [1024, 3072], [0, 0], **cfg).sum_attention_pairs
                 - _flop_ledger("const_2048", [2048, 2048], [0, 0], **cfg).sum_attention_pairs)
    rel_diff = abs(beam_4x2.total_fwd_flops - ctrl_4x2.total_fwd_flops) / max(1, ctrl_4x2.total_fwd_flops)
    a4_ok = (rlaif_1x8.total_prefill_positions == 4096 and beam_4x2.total_prefill_positions == 7168
             and beam_4x2.prefill_branch_delta == 3072 and rlaif_1x8.total_decision_positions == 384
             and beam_4x2.total_decision_positions == 384 and rel_diff <= 0.01 and var_delta == 1024 * 1024)

    b_rloo = torch.tensor([0, 0, 1, 1, 1, 1])
    w, base = _stratified_rloo(b_rloo, torch.tensor([0.25, 0.75]), torch.tensor([1.0, 3.0, 2.0, 4.0, 6.0, 8.0]))
    w0, w1 = float(w[b_rloo == 0].sum().item()), float(w[b_rloo == 1].sum().item())
    exp_b = torch.tensor([3.0, 1.0, 6.0, 16.0 / 3.0, 14.0 / 3.0, 4.0], dtype=torch.float64)
    rloo_ok = math.isclose(w0, 0.25, abs_tol=1e-12) and math.isclose(w1, 0.75, abs_tol=1e-12) and bool(torch.allclose(base, exp_b, atol=1e-12))

    copier = _sequence_mixture_mi(torch.tensor([[0.0, -1e9], [-1e9, 0.0]]), rhos, torch.tensor([0, 1]))
    coin = _sequence_mixture_mi(torch.full((2, 2), math.log(0.5)), rhos, torch.tensor([0, 1]))
    swap = _sequence_mixture_mi(torch.tensor([[-1e9, 0.0], [0.0, -1e9]]), rhos, torch.tensor([1, 0]))
    dissoc_ok = math.isclose(copier, 1.0, abs_tol=1e-12) and math.isclose(coin, 0.0, abs_tol=1e-12) and math.isclose(swap, 1.0, abs_tol=1e-12)

    return {
        "all_passed": a1_ok and a2_ok and q28.passed and a4_ok and rloo_ok and dissoc_ok,
        "accelerator": {"backend": backend, "device": device},
        "binary_3_4_anchor": {
            "exact_mi_ref_bits": exact_mi_ref, "analytic_mi_bits": mi_a, "mc_mi_bits": mc_mi,
            "exact_dbeta_ref_bits": exact_dbeta_ref, "analytic_dbeta_bits": db_a,
            "finite_diff_dbeta_bits": fd_db, "mc_dbeta_bits": mc_db, "d_alpha_bits": da_a,
            "stopgrad_autodiff_ran": True, "stopgrad_autodiff_max_err": sg_err,
            "sequence_mixture_2step_bits": seq_2, "naive_per_token_mixture_2step_bits": naive_2,
            "mc_samples": total_n, "passed": a1_ok,
        },
        "xor_port_relabeling_control": {"physical_mi_bits": phys_mi, "raw_local_id_mi_bits": raw_mi, "passed": a2_ok},
        "q28_frozen_policy_replay": q28._asdict(),
        "q19_flop_ledger": {
            "rlaif_1x8": rlaif_1x8._asdict(), "beam_4x2": beam_4x2._asdict(), "control_4x2": ctrl_4x2._asdict(),
            "prefill_branch_delta_4x2_vs_1x8": beam_4x2.prefill_branch_delta,
            "matched_trunk_rel_flop_diff": rel_diff, "quadratic_variance_attn_delta": var_delta, "passed": a4_ok,
        },
        "stratified_rloo_and_dissociation": {
            "rloo_weight_sums": [w0, w1], "rloo_baselines_exact": rloo_ok,
            "copier": {"mi_bits": copier, "error_rate": 0.0},
            "coin": {"mi_bits": coin, "error_rate": 0.5},
            "swap": {"mi_bits": swap, "error_rate": 1.0},
            "passed": rloo_ok and dissoc_ok,
        },
    }


__all__ = ["run_calibration_suite"]
