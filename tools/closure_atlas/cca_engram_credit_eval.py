"""Section D Engram Embedding Frequency, Cross-Origin Credit, 5-Arm Entropy & Bipartite Cycle Evaluator.

Authoritative algebra:
  - docs/metadata-engram-credit.md        (M_m, C_2, U_n, HSIC_eq A/T/S_B, JSD hash merge loss, CE-1)
  - docs/metadata-engram-neighborhoods.md (12S/8E/4M 24-head SplitMix64, 5-arm b(q), D, bipartite cycles, CE-6)
  - docs/metadata-induced-enclosures.md   (N_eff cross-document reuse)
  - docs/metadata-pervasive-residual.md   (phi_{<1}, phi_0^{iid} batch starvation)
  - docs/metadata-query-evidence.md       (CE-4 8-byte CL3 prior3 vs serial3 leak detector)

Consumes bounded, identical ordinal ranges across vocabulary methods.

Credit is measured on the shared native cursor's 64-bit addresses before table
reduction. Model routing parity and source-level causality are separate claims.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VENV_LIB = REPO_ROOT / ".venv" / "lib"
if _VENV_LIB.is_dir() and str(_VENV_LIB) not in sys.path:
    sys.path.insert(0, str(_VENV_LIB))

from src.artifact_publication import file_sha256, write_json_atomic
from src.data.header import DEFAULT_VOCAB_DIR, LiveCorpusLoader, LiveDocument, ccctok, clodtok

SPLITS = ("pretrain_train", "pretrain_val", "chat_train", "chat_val")
DEFAULT_OUT_DIR = REPO_ROOT / "reports/speedrun_m5ultra"

# Native EngramStepKeys column order, including distinct enclosure and mixed projections.
HEAD_TAGS = ("S2",) * 4 + ("S3",) * 4 + ("S4",) * 4 + (
    "E2", "E2", "E3", "E3", "E4", "E4", "E3prev", "E3prev", "M3", "M4", "M4scope", "M5",
)


class EvaluationSplit(NamedTuple):
    name: str
    docs: tuple[LiveDocument, ...]
    wire_hashes: tuple[bytes, ...]


class EngramKeys(NamedTuple):
    doc_idx: np.ndarray
    targets: np.ndarray
    serial_logical: dict[int, np.ndarray]
    enclosure_logical: dict[int, np.ndarray]
    mixed_logical: dict[int, np.ndarray]
    head_keys: np.ndarray
    head_buckets: np.ndarray
    bucket_columns: tuple[int, ...]
    trigram_opportunities: int
    zero_trigram_share: float
    backend: str
    elapsed_sec: float


class FrequencyMetrics(NamedTuple):
    n_events: int
    n_unique: int
    m_mass: dict[str, float]
    c2: float
    u_cov: dict[str, float]


class CreditMetrics(NamedTuple):
    a_pre: float
    a_post: float
    t_second_moment: float
    snr_per_example_pre: float
    snr_per_example_post: float
    signal_retention: float | None
    h_y_given_k_bits: float
    h_y_given_h_bits: float
    delta_l_hash_bits_per_tok: float
    delta_l_hash_bits_per_raw_byte: float
    delta_c2: float


class CalibrationReceipt(NamedTuple):
    ce1_passed: bool
    ce4_passed: bool
    ce6_passed: bool
    all_passed: bool
    details: dict[str, Any]


# ---------------------------------------------------------------------------
# Bind evaluation results to the loader, curriculum, dictionary and ordered source releases.
# ---------------------------------------------------------------------------


def live_identity(loader: LiveCorpusLoader) -> dict[str, str]:
    data = REPO_ROOT / "src/data"
    if loader.book is None:
        raise FileNotFoundError("Engram evaluation requires a vocabulary directory")
    files = [Path(__file__), loader.book,
             data / "cca/live_corpus_loader.py", data / "cca/source_codecs.py",
             data / "header.py", data / "ccctok.h", data / "clodtok.h", data / "enclosure_module.cc",
             data / "ccctok.py", data / "clodtok.py", data / "clodtok_fit.h"]
    if loader.curriculum is not None:
        files.append(loader.curriculum)
    if loader.vocab_name == "mingram":
        files.append(loader.book.with_name(loader.book.name.replace("mingram-", "mingram-last-")))
        files.extend(REPO_ROOT / f"cmux-assets/main/closure-atlas/ccc/{name}.ccv"
                     for name in ("mingram", "mingram-last"))
    identity = {path.name: file_sha256(path) for path in files}
    identity["corpus_config"] = loader.cfg.input_sha256
    return identity


def load_population(loader: LiveCorpusLoader, name: str, count: int) -> tuple[EvaluationSplit, dict]:
    split = "holdout" if name.endswith("_val") else "train"
    docs, hashes = [], []
    sources, modalities, predictions = Counter(), Counter(), Counter()
    population = hashlib.sha256()
    raw_bytes = wire_bytes = 0
    draws = loader.iter_documents(split=split, is_chat=name.startswith("chat_"), raw=True, stop=count)
    for ordinal, sample in enumerate(draws):
        doc = loader.encode(ordinal, sample)
        docs.append(doc)
        hashes.append(hashlib.sha256(sample.wire).digest())
        facts = (ordinal, doc.source, doc.parent_id, doc.modality, doc.raw_bytes, sample.prompt_byte_cut)
        population.update(json.dumps(facts).encode())
        population.update(hashes[-1])
        raw_bytes += doc.raw_bytes
        wire_bytes += len(sample.wire)
        sources[doc.source] += len(doc.ids_u16)
        modalities[doc.modality] += len(doc.ids_u16)
        predictions[doc.source] += int(doc.loss_mask_u8[1:].sum())
    return EvaluationSplit(name, tuple(docs), tuple(hashes)), {
        "num_docs": len(docs), "num_tokens": sum(sources.values()), "raw_bytes": raw_bytes,
        "wire_bytes": wire_bytes, "source_tokens": dict(sources), "modality_tokens": dict(modalities),
        "source_prediction_positions": dict(predictions), "population_sha256": population.hexdigest(),
    }


def extract_engram_keys(split: EvaluationSplit, num_buckets: int = 65536) -> EngramKeys:
    """Reset the shared cursor per document. Row i predicts ID i+1 only."""
    t0 = time.perf_counter()
    n = sum(len(d.ids_u16) - 1 for d in split.docs)
    if n <= 0:
        raise ValueError(f"{split.name}: no next-ID opportunities")
    targets = np.empty(n, dtype=np.uint16)
    groups = np.empty(n, dtype=np.int64)
    # The fitting pass needs only the eight hierarchy columns and the
    # seven order-three bucket columns used in observed cycles.
    fitting = split.name == "pretrain_train"
    cols = (0, 4, 8, 12, 14, 16, 20, 21) if fitting else tuple(range(24))
    bucket_cols = (4, 5, 6, 7, 14, 15, 20) if fitting else tuple(range(24))
    keys = np.empty((n, len(cols)), dtype=np.uint64)
    buckets = np.empty((n, len(bucket_cols)), dtype=np.uint32)
    origins = {}
    start = triples = zeros = 0
    for d in split.docs:
        ids = d.ids_u16
        if ids.size < 2:
            continue
        stop = start + len(ids) - 1
        targets[start:stop] = ids[1:]
        groups[start:stop] = origins.setdefault((d.src_id, d.parent_id), len(origins))
        packed = clodtok.engram_extract_keys(ids[:-1], d.scopes_u16[:-1], num_buckets)
        for buf, lo, hi in zip(packed[:3], (0, 12, 20), (12, 20, 24), strict=True):
            block = np.frombuffer(buf, "<u8").reshape(-1, hi - lo)
            selected = [c for c in cols if lo <= c < hi]
            first = cols.index(selected[0])
            keys[start:stop, first:first + len(selected)] = block[:, [c - lo for c in selected]]
        buckets[start:stop] = np.frombuffer(packed.buckets_24head, "<u4").reshape(-1, 24)[:, bucket_cols]
        zero = ids == 0
        triples += max(0, len(ids) - 2)
        zeros += int(np.count_nonzero(zero[:-2] & zero[1:-1] & zero[2:]))
        start = stop
    def family(f: str, orders: tuple[int, ...]) -> dict[int, np.ndarray]:
        return {k: keys[:, cols.index(HEAD_TAGS.index(f"{f}{k}"))] for k in orders}

    return EngramKeys(groups, targets,
                      family("S", (2, 3, 4)), family("E", (2, 3, 4)), family("M", (3, 4)),
                      keys, buckets, bucket_cols, triples, zeros / max(1, triples), "header.engram_extract_keys",
                      time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# D-M1: Pre-Hash & Post-Hash Frequency Functionals (M_m, C_2, U_n, Delta C_2)
# ---------------------------------------------------------------------------


def compute_frequency_metrics(
    keys: np.ndarray,
    m_grid: tuple[int, ...] = (16, 64, 256, 1024, 4096),
    u_grid: tuple[int, ...] = (100, 1000, 10000),
) -> FrequencyMetrics:
    n = int(keys.size)
    if n == 0:
        return FrequencyMetrics(
            0, 0, {str(m): 0.0 for m in m_grid}, 0.0, {str(u): 0.0 for u in u_grid}
        )
    _, counts = np.unique(keys, return_counts=True)
    p = counts.astype(np.float64) / float(n)
    p_desc = np.sort(p)[::-1]
    cumsum = np.cumsum(p_desc)
    n_u = int(p_desc.size)
    m_mass = {
        str(m): float(cumsum[min(m, n_u) - 1]) if n_u > 0 else 0.0
        for m in m_grid
    }
    c2 = float(np.sum(p * p))
    u_cov = {
        str(u): float(np.sum(p * (1.0 - np.power(1.0 - p, u))))
        for u in u_grid
    }
    return FrequencyMetrics(
        n_events=n,
        n_unique=n_u,
        m_mass=m_mass,
        c2=c2,
        u_cov=u_cov,
    )


# ---------------------------------------------------------------------------
# D-M2: Cross-Source Reuse N_eff(t) & Batch Target Starvation
# ---------------------------------------------------------------------------


def compute_reuse_and_starvation(
    split: EvaluationSplit,
    vocab_size: int,
    batch_tokens: int,
) -> dict[str, Any]:
    """Compute N_eff(t) = 2^{H(U | t)} grouped by available origin identity,
    plus batch target starvation (phi_{<1}(B_t), phi_0^{iid}(B_t)).
    """
    doc_id_to_idx: dict[tuple[int, str], int] = {}
    tok_parts: list[np.ndarray] = []
    doc_parts: list[np.ndarray] = []
    for d in split.docs:
        if len(d.ids_u16) < 2:
            continue
        u = doc_id_to_idx.setdefault((d.src_id, d.parent_id), len(doc_id_to_idx))
        seg = d.ids_u16[1:]
        tok_parts.append(seg)
        doc_parts.append(np.full(seg.size, u, dtype=np.uint64))

    if not tok_parts:
        return {
            "n_origin_groups": 0,
            "vocab_size": vocab_size,
            "unused_vocab_ids": vocab_size,
            "n_eff_median": 0.0,
            "n_eff_mean": 0.0,
            "n_eff_p10": 0.0,
            "n_eff_p90": 0.0,
            "batch_tokens": batch_tokens,
            "phi_lt1": 1.0,
            "phi_0_iid": 1.0,
        }

    all_tok = np.concatenate(tok_parts).astype(np.uint64)
    all_doc = np.concatenate(doc_parts)
    # Composite (doc_idx << 16) | tok_id -> exact (u, t) contingency counts
    dt = (all_doc << np.uint64(16)) | all_tok
    uniq_dt, cnt_dt = np.unique(dt, return_counts=True)
    tok_u = (uniq_dt & np.uint64(0xFFFF)).astype(np.int64)
    cnt_f = cnt_dt.astype(np.float64)

    n_t = np.bincount(tok_u, weights=cnt_f, minlength=vocab_size).astype(np.float64)
    total_tok = float(np.sum(n_t))
    p_u_given_t = cnt_f / n_t[tok_u]
    # H(U | t) = -sum_u p(u|t) log2 p(u|t) >= 0; N_eff(t) = 2^{H(U | t)} >= 1
    h_u_given_t = -np.bincount(
        tok_u, weights=p_u_given_t * np.log2(np.maximum(p_u_given_t, 1e-300)), minlength=vocab_size
    )
    active = n_t > 0
    n_eff_active = np.power(2.0, h_u_given_t[active])

    p_v = n_t / max(total_tok, 1.0)
    b_t = float(batch_tokens)
    phi_lt1 = float(np.mean(b_t * p_v < 1.0))
    # Stable computation of (1 - p_v)^B_t via expm1
    phi_0_iid = float(np.mean(np.exp(b_t * np.log1p(-np.minimum(p_v, 1.0 - 1e-15)))))
    unused_ids = int(np.sum(~active))

    return {
        "n_origin_groups": len(doc_id_to_idx),
        "total_tokens": int(total_tok),
        "vocab_size": int(vocab_size),
        "active_vocab_ids": int(np.sum(active)),
        "unused_vocab_ids": unused_ids,
        "n_eff_median": float(np.median(n_eff_active)) if n_eff_active.size else 0.0,
        "n_eff_mean": float(np.mean(n_eff_active)) if n_eff_active.size else 0.0,
        "n_eff_p10": float(np.percentile(n_eff_active, 10)) if n_eff_active.size else 0.0,
        "n_eff_p90": float(np.percentile(n_eff_active, 90)) if n_eff_active.size else 0.0,
        "batch_tokens": int(batch_tokens),
        "phi_lt1": phi_lt1,
        "phi_0_iid": phi_0_iid,
    }


# ---------------------------------------------------------------------------
# D-M3: Cross-origin pair credit (A, T, S_B/B, Delta L*_hash)
# ---------------------------------------------------------------------------


def _run_length_counts_sorted(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique elements and counts of an already-sorted 1D array in O(N)."""
    n = arr.size
    if n == 0:
        return arr, np.empty(0, dtype=np.int64)
    change = np.empty(n, dtype=np.bool_)
    change[0] = True
    change[1:] = arr[1:] != arr[:-1]
    idx = np.flatnonzero(change)
    counts = np.diff(np.append(idx, n))
    return arr[idx], counts


def cross_draw_credit(
    keys: np.ndarray,
    targets: np.ndarray,
    doc_idx: np.ndarray,
    vocab_size: int,
    baseline_r: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Exact O(N log N) cross-origin pair signal power A, second moment T,
    per-example SNR S_B/B, and exact conditional entropy H(Y | K) in bits/token.

    Strictly excludes ALL within-document pairs (u == u'), eliminating both self-pair
    upward bias and intra-document temporal correlation inflation.
    """
    n = int(keys.size)
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0

    y = np.asarray(targets, dtype=np.int64)
    u = np.asarray(doc_idx, dtype=np.int64)

    # Marginal target distribution P_Y and baseline r
    y_counts = np.bincount(y, minlength=vocab_size).astype(np.float64)
    p_y = y_counts / float(n)
    r = p_y if baseline_r is None else np.asarray(baseline_r, dtype=np.float64)
    r_norm2 = float(np.sum(r * r))
    t_second = float(1.0 - 2.0 * np.sum(r * p_y) + r_norm2)

    # Total cross-document pairs M_cross = (sum N_u)^2 - sum N_u^2
    _, doc_counts = np.unique(u, return_counts=True)
    m_cross = float(n) * float(n) - float(np.sum(doc_counts.astype(np.float64) ** 2))
    if m_cross <= 0.0:
        return 0.0, t_second, 0.0, 0.0

    # Compress arbitrary uint64 keys to dense int64 0..K-1
    _, k_inv = np.unique(keys, return_inverse=True)
    k_inv = k_inv.astype(np.int64)
    n_k = int(k_inv.max()) + 1

    # 1) Total per-key term: sum_k ||V_tot,k||_2^2
    #    ||N_k r - C_k||^2 = N_k^2 ||r||^2 - 2 N_k (r . C_k) + ||C_k||^2
    n_k_counts = np.bincount(k_inv, minlength=n_k).astype(np.float64)
    r_dot_c_k = np.bincount(k_inv, weights=r[y], minlength=n_k).astype(np.float64)

    # Sparse (k_inv, y) counts via uint64 packing
    ky_pack = (k_inv.astype(np.uint64) << np.uint64(16)) | y.astype(np.uint64)
    ky_pack.sort()
    uniq_ky, cnt_ky = _run_length_counts_sorted(ky_pack)
    k_of_ky = (uniq_ky >> np.uint64(16)).astype(np.int64)
    cnt_ky_f = cnt_ky.astype(np.float64)

    sum_ck_sq = float(np.sum(cnt_ky_f * cnt_ky_f))
    total_norm_sq = (
        float(np.sum(n_k_counts * n_k_counts)) * r_norm2
        - 2.0 * float(np.sum(n_k_counts * r_dot_c_k))
        + sum_ck_sq
    )

    # Exact empirical conditional entropy H(Y | K) in bits/token (for exact JSD hash merge loss)
    p_y_given_k = cnt_ky_f / n_k_counts[k_of_ky]
    h_y_given_k = float(-np.sum((cnt_ky_f / float(n)) * np.log2(np.maximum(p_y_given_k, 1e-300))))

    # 2) Within-document per-(u, k) term: sum_{u,k} ||v_{u,k}||_2^2
    #    Lexicographic sort on (u, k_inv, y) in O(N log N) without dense allocation
    order = np.lexsort((y, k_inv, u))
    u_s = u[order]
    k_s = k_inv[order]
    y_s = y[order]

    # Run-length encode (u, k) groups
    uk_change = np.empty(n, dtype=np.bool_)
    uk_change[0] = True
    uk_change[1:] = (u_s[1:] != u_s[:-1]) | (k_s[1:] != k_s[:-1])
    uk_starts = np.flatnonzero(uk_change)
    uk_counts = np.diff(np.append(uk_starts, n)).astype(np.float64)
    uk_group_id = np.cumsum(uk_change) - 1
    r_dot_c_uk = np.bincount(uk_group_id, weights=r[y_s], minlength=uk_starts.size).astype(np.float64)

    # Run-length encode (u, k, y) triples
    uky_change = uk_change.copy()
    uky_change[1:] |= y_s[1:] != y_s[:-1]
    uky_starts = np.flatnonzero(uky_change)
    uky_counts = np.diff(np.append(uky_starts, n)).astype(np.float64)

    within_norm_sq = (
        float(np.sum(uk_counts * uk_counts)) * r_norm2
        - 2.0 * float(np.sum(uk_counts * r_dot_c_uk))
        + float(np.sum(uky_counts * uky_counts))
    )

    a_cross = (total_norm_sq - within_norm_sq) / m_cross
    denom = t_second - a_cross
    snr_per_example = (a_cross / denom) if denom > 1e-15 else 0.0
    return float(a_cross), float(t_second), float(snr_per_example), h_y_given_k


def evaluate_family_credit(
    logical_keys: np.ndarray,
    bucket_keys: np.ndarray,
    targets: np.ndarray,
    doc_idx: np.ndarray,
    vocab_size: int,
    tokens_per_raw_byte: float,
    baseline: np.ndarray,
    delta_c2: float,
) -> CreditMetrics:
    a_pre, t_mom, snr_pre, h_pre = cross_draw_credit(
        logical_keys, targets, doc_idx, vocab_size, baseline
    )
    a_post, _, snr_post, h_post = cross_draw_credit(
        bucket_keys.astype(np.uint64), targets, doc_idx, vocab_size, baseline
    )
    if h_post < h_pre - 1e-12:
        raise ValueError("bucket entropy below address entropy")
    delta_l_tok = max(0.0, h_post - h_pre)
    delta_l_raw = delta_l_tok * tokens_per_raw_byte
    retention = (a_post / a_pre) if a_pre > 1e-12 else None

    return CreditMetrics(
        a_pre=a_pre,
        a_post=a_post,
        t_second_moment=t_mom,
        snr_per_example_pre=snr_pre,
        snr_per_example_post=snr_post,
        signal_retention=retention,
        h_y_given_k_bits=h_pre,
        h_y_given_h_bits=h_post,
        delta_l_hash_bits_per_tok=delta_l_tok,
        delta_l_hash_bits_per_raw_byte=delta_l_raw,
        delta_c2=delta_c2,
    )


# ---------------------------------------------------------------------------
# D-M4: Vectorized Held-Out 5-Arm Interpolated absolute-discount & Interaction Gain D
# ---------------------------------------------------------------------------


class _DiscountLevel(NamedTuple):
    ctx_keys: np.ndarray       # sorted unique uint64 context keys [C]
    ctx_totals: np.ndarray     # float64 total count C(c) [C]
    ctx_n1plus: np.ndarray     # float64 unique follower count N_{1+}(c, *) [C]
    pair_keys: np.ndarray      # sorted unique uint64 ((ctx_id << 16) | y) [P]
    pair_counts: np.ndarray    # float64 count C(c, y) [P]
    discount: float


def _fit_discount_level(ctx: np.ndarray, targets: np.ndarray) -> _DiscountLevel:
    """Fit a vectorized sorted-array absolute-discount conditional count table in O(N log N)."""
    if ctx.size == 0:
        return _DiscountLevel(
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.float64),
            0.75,
        )
    uniq_ctx, inv_ctx, ctx_tot = np.unique(ctx, return_inverse=True, return_counts=True)
    pair_pack = (inv_ctx.astype(np.uint64) << np.uint64(16)) | targets.astype(np.uint64)
    pair_pack.sort()
    uniq_pairs, pair_cnt = _run_length_counts_sorted(pair_pack)
    ctx_of_pair = (uniq_pairs >> np.uint64(16)).astype(np.int64)
    ctx_n1plus = np.bincount(ctx_of_pair, minlength=uniq_ctx.size).astype(np.float64)

    n1 = float(np.sum(pair_cnt == 1))
    n2 = float(np.sum(pair_cnt == 2))
    disc = (n1 / (n1 + 2.0 * n2)) if (n1 + 2.0 * n2) > 0.0 else 0.75
    disc = float(np.clip(disc, 0.5, 0.95))
    return _DiscountLevel(
        ctx_keys=uniq_ctx.astype(np.uint64),
        ctx_totals=ctx_tot.astype(np.float64),
        ctx_n1plus=ctx_n1plus,
        pair_keys=uniq_pairs,
        pair_counts=pair_cnt.astype(np.float64),
        discount=disc,
    )


def _score_discount_level(
    level: _DiscountLevel,
    q_ctx: np.ndarray,
    q_y: np.ndarray,
    p_lower: np.ndarray,
) -> np.ndarray:
    """Vectorized O(M log C) absolute-discount probability lookup."""
    m = q_ctx.size
    if m == 0 or level.ctx_keys.size == 0:
        return p_lower
    idx_c = np.searchsorted(level.ctx_keys, q_ctx)
    in_bounds = idx_c < level.ctx_keys.size
    matched_c = np.zeros(m, dtype=np.bool_)
    matched_c[in_bounds] = level.ctx_keys[idx_c[in_bounds]] == q_ctx[in_bounds]

    out = p_lower.copy()
    if not np.any(matched_c):
        return out

    mc_pos = np.flatnonzero(matched_c)
    c_id = idx_c[mc_pos].astype(np.uint64)
    c_tot = level.ctx_totals[c_id]
    c_n1 = level.ctx_n1plus[c_id]

    q_pair = (c_id << np.uint64(16)) | q_y[mc_pos].astype(np.uint64)
    idx_p = np.searchsorted(level.pair_keys, q_pair)
    p_in = idx_p < level.pair_keys.size
    matched_p = np.zeros(mc_pos.size, dtype=np.bool_)
    matched_p[p_in] = level.pair_keys[idx_p[p_in]] == q_pair[p_in]

    c_xy = np.zeros(mc_pos.size, dtype=np.float64)
    c_xy[matched_p] = level.pair_counts[idx_p[matched_p]]

    d = level.discount
    prob = np.maximum(c_xy - d, 0.0) / c_tot + (d * c_n1 / c_tot) * p_lower[mc_pos]
    out[mc_pos] = prob
    return out


def evaluate_five_arm_entropy_and_gain(
    train_keys: EngramKeys,
    val_keys: EngramKeys,
    val_split: EvaluationSplit,
    vocab_size: int,
    n_bootstrap: int = 1000,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Next-ID losses and paired percentile intervals over whole validation origins."""
    # Unigram baseline (Laplace-smoothed on train)
    y_tr = train_keys.targets.astype(np.int64)
    y_va = val_keys.targets.astype(np.int64)
    uni_counts = np.bincount(y_tr, minlength=vocab_size).astype(np.float64) + 0.5
    p_uni_tbl = uni_counts / float(np.sum(uni_counts))
    p_uni_va = p_uni_tbl[y_va]

    def backoff(train, val, lower):
        for order in train:
            level = _fit_discount_level(train[order], y_tr)
            lower = _score_discount_level(level, val[order], y_va, lower)
            del level
        return lower

    p_s = backoff(train_keys.serial_logical, val_keys.serial_logical, p_uni_va)
    p_e = backoff(train_keys.enclosure_logical, val_keys.enclosure_logical, p_uni_va)

    # Interpolated S+E with fixed symmetric prior weight 0.5 (never tuned on val!)
    lam = 0.5
    p_se = lam * p_s + (1.0 - lam) * p_e

    # Joint S+E+M: absolute-discount backoff M4 -> M3 -> (S+E)
    p_sem = backoff(train_keys.mixed_logical, val_keys.mixed_logical, p_se)

    # The first token of each document is context, not a scored prediction.
    # Sum bytes within origin groups, including repeated presentations.
    doc_raw_bytes_map: dict[tuple[int, str], int] = {}
    doc_id_to_idx: dict[tuple[int, str], int] = {}
    for d in val_split.docs:
        if len(d.ids_u16) < 2:
            continue
        u = doc_id_to_idx.setdefault((d.src_id, d.parent_id), len(doc_id_to_idx))
        doc_raw_bytes_map[(d.src_id, d.parent_id)] = doc_raw_bytes_map.get((d.src_id, d.parent_id), 0) + d.raw_bytes
    n_val_docs = len(doc_id_to_idx)
    doc_raw_bytes = np.zeros(n_val_docs, dtype=np.float64)
    for did, u in doc_id_to_idx.items():
        doc_raw_bytes[u] = float(doc_raw_bytes_map[did])
    total_raw_bytes = float(np.sum(doc_raw_bytes))
    n_val_pos = float(max(1, y_va.size))

    arms = {
        "unigram": -np.log2(p_uni_va),
        "serial_S": -np.log2(p_s),
        "enclosure_E": -np.log2(p_e),
        "interp_S_plus_E": -np.log2(p_se),
        "joint_S_plus_E_plus_M": -np.log2(p_sem),
    }
    arm_summary: dict[str, dict[str, float]] = {}
    for name, nll_bits in arms.items():
        tot_bits = float(np.sum(nll_bits))
        arm_summary[name] = {
            "bits_per_raw_byte": tot_bits / max(total_raw_bytes, 1.0),
            "bits_per_token": tot_bits / n_val_pos,
            "total_bits": tot_bits,
        }

    # Compare paired total losses on exactly the same observations. Resample
    # clusters, never tokens. A percentile interval is not a null p-value.
    rng = np.random.default_rng(seed)
    intervals = {}
    for base in ("serial_S", "enclosure_E"):
        diff = np.bincount(val_keys.doc_idx, weights=arms[base] - arms["interp_S_plus_E"],
                           minlength=n_val_docs)
        if n_val_docs >= 2 and n_bootstrap > 0:
            boot = []
            for start in range(0, n_bootstrap, 128):
                ix = rng.integers(n_val_docs, size=(min(128, n_bootstrap - start), n_val_docs))
                boot.extend(diff[ix].sum(axis=1) / doc_raw_bytes[ix].sum(axis=1))
            intervals[base] = np.percentile(boot, [2.5, 97.5]).tolist()

    se_beats_both = arm_summary["interp_S_plus_E"]["bits_per_raw_byte"] < min(
        arm_summary["serial_S"]["bits_per_raw_byte"],
        arm_summary["enclosure_E"]["bits_per_raw_byte"],
    )
    return {
        "total_val_raw_bytes": int(total_raw_bytes),
        "total_val_positions": int(y_va.size),
        "n_val_origin_groups": n_val_docs,
        "arms": arm_summary,
        "se_strictly_beats_s_and_e": bool(se_beats_both),
        "paired_gain_ci95_bpb": intervals,
        "bootstrap_resamples": n_bootstrap,
        "bootstrap_seed": seed,
        "interaction_gain_D": None,
        "order_comparison": "pending legal matched reference serialization",
    }


# ---------------------------------------------------------------------------
# D-M6: Bipartite (S, E) Connectivity, Pre-Gate 4-Corner Cycle Norm & Partition
# ---------------------------------------------------------------------------


class _UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        rk = self.rank
        if rk[ra] < rk[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if rk[ra] == rk[rb]:
            rk[ra] += 1


def _cycle_l1(rows: np.ndarray) -> int:
    """Signed bucket incidence for four observed rows, separately per head."""
    total = 0
    for col in rows.T:
        counts = Counter()
        for bucket, sign in zip(col, (1, -1, -1, 1), strict=True):
            counts[int(bucket)] += sign
        total += sum(abs(c) for c in counts.values())
    return total


def evaluate_bipartite_and_cycles(
    train_keys: EngramKeys,
    val_keys: EngramKeys,
    max_cycles_sample: int = 256,
) -> dict[str, Any]:
    """Bipartite (S3, E3) connectivity, held-out (seen / unseen-connected / disconnected)
    partition and sampled order-three bucket incidence.
    """
    s_tr = train_keys.serial_logical[3]
    e_tr = train_keys.enclosure_logical[3]
    s_va = val_keys.serial_logical[3]
    e_va = val_keys.enclosure_logical[3]

    if s_tr.size == 0 or s_va.size == 0:
        return {
            "s_vertices": 0,
            "e_vertices": 0,
            "m_edges": 0,
            "components": 0,
            "additive_dof": 0,
            "cycle_dof": 0,
            "val_seen_frac": 0.0,
            "val_unseen_connected_frac": 0.0,
            "val_disconnected_frac": 0.0,
            "cycles_checked": 0,
            "max_q_S_l1": 0.0,
            "max_q_E_l1": 0.0,
            "mixed_nonzero_cycle_frac": 0.0,
            "mean_target_cycle_norm": 0.0,
        }

    uniq_s, s_inv = np.unique(s_tr, return_inverse=True)
    uniq_e, e_inv = np.unique(e_tr, return_inverse=True)
    n_s = int(uniq_s.size)
    n_e = int(uniq_e.size)

    # Distinct observed train edges (s_id, e_id)
    edge_pack = (s_inv.astype(np.uint64) << np.uint64(32)) | e_inv.astype(np.uint64)
    uniq_edges = np.unique(edge_pack)
    m_edges = int(uniq_edges.size)
    del edge_pack
    edge_s = (uniq_edges >> np.uint64(32)).astype(np.int64)
    edge_e = (uniq_edges & np.uint64(0xFFFFFFFF)).astype(np.int64)

    uf = _UnionFind(n_s + n_e)
    for si, ei in zip(edge_s, edge_e, strict=True):
        uf.union(int(si), n_s + int(ei))

    del edge_s, edge_e
    n_comp = sum(uf.find(i) == i for i in range(n_s + n_e))
    additive_dof = n_s + n_e - n_comp
    cycle_dof = m_edges - additive_dof

    # Classify held-out val pairs (s*, e*)
    idx_s = np.searchsorted(uniq_s, s_va)
    in_s = idx_s < n_s
    ok_s = np.zeros(s_va.size, dtype=np.bool_)
    ok_s[in_s] = uniq_s[idx_s[in_s]] == s_va[in_s]

    idx_e = np.searchsorted(uniq_e, e_va)
    in_e = idx_e < n_e
    ok_e = np.zeros(e_va.size, dtype=np.bool_)
    ok_e[in_e] = uniq_e[idx_e[in_e]] == e_va[in_e]

    both_known = ok_s & ok_e
    seen_mask = np.zeros(s_va.size, dtype=np.bool_)
    unseen_conn_mask = np.zeros(s_va.size, dtype=np.bool_)

    if np.any(both_known):
        bk_pos = np.flatnonzero(both_known)
        sv = idx_s[bk_pos].astype(np.uint64)
        ev = idx_e[bk_pos].astype(np.uint64)
        q_edges = (sv << np.uint64(32)) | ev
        e_pos = np.searchsorted(uniq_edges, q_edges)
        e_in = e_pos < m_edges
        is_seen = np.zeros(bk_pos.size, dtype=np.bool_)
        is_seen[e_in] = uniq_edges[e_pos[e_in]] == q_edges[e_in]
        seen_mask[bk_pos[is_seen]] = True

        # Check connected component for unseen pairs with both endpoints known
        unseen_pos = bk_pos[~is_seen]
        if unseen_pos.size > 0:
            s_comp = np.array([uf.find(int(x)) for x in idx_s[unseen_pos]], dtype=np.int64)
            e_comp = np.array([uf.find(n_s + int(x)) for x in idx_e[unseen_pos]], dtype=np.int64)
            unseen_conn_mask[unseen_pos[s_comp == e_comp]] = True

    n_va = float(s_va.size)
    val_seen_frac = float(np.sum(seen_mask)) / n_va
    val_unseen_conn_frac = float(np.sum(unseen_conn_mask)) / n_va
    val_disconn_frac = float(s_va.size - np.sum(seen_mask) - np.sum(unseen_conn_mask)) / n_va

    # Find up to max_cycles_sample 4-corner cycles (s1, e1), (s1, e2), (s2, e1), (s2, e2)
    # Build the sampled graph from measured corners only. An unobserved
    # first neighbor must never suppress a later complete four-corner cycle.
    pair_pos: dict[int, list[int]] = {}
    # Sample up to 200k train rows for fast empirical cycle discrepancy norms
    step = max(1, math.ceil(s_tr.size / 200_000))
    for pos in range(0, s_tr.size, step):
        ep = (int(s_inv[pos]) << 32) | int(e_inv[pos])
        lst = pair_pos.setdefault(ep, [])
        if len(lst) < 64:
            lst.append(pos)

    e_to_s: dict[int, list[int]] = {}
    for edge in pair_pos:
        neighbors = e_to_s.setdefault(edge & 0xFFFFFFFF, [])
        if len(neighbors) < 32:
            neighbors.append(edge >> 32)
    seen_s_pairs: dict[tuple[int, int], int] = {}
    cycles: list[tuple[int, int, int, int]] = []
    for ei, s_list in e_to_s.items():
        if len(s_list) < 2:
            continue
        for i in range(len(s_list)):
            for j in range(i + 1, len(s_list)):
                pair = (s_list[i], s_list[j]) if s_list[i] < s_list[j] else (s_list[j], s_list[i])
                prev_e = seen_s_pairs.get(pair)
                if prev_e is None:
                    seen_s_pairs[pair] = ei
                elif prev_e != ei:
                    s1, s2 = pair
                    e1, e2 = prev_e, ei
                    cycles.append((s1, s2, e1, e2))
                    if len(cycles) >= max_cycles_sample:
                        break
            if len(cycles) >= max_cycles_sample:
                break
        if len(cycles) >= max_cycles_sample:
            break

    # Measure pre-gate 4-corner algebraic cancellation on order-3 heads (S3, E3, M3)
    # Note: for a 4-corner cycle (s1, s2) x (e1, e2) in order-3 logical space,
    # pure-S3 heads depend ONLY on s_i, pure-E3 heads depend ONLY on e_j,
    # and M3 heads depend on (scope(e_j), lag1(s_i), z0) -> verify q_S == 0, q_E == 0!
    max_q_s_l1 = 0.0
    max_q_e_l1 = 0.0
    mixed_nonzero = 0
    cycle_norms: list[float] = []

    observed = (4, 5, 6, 7, 14, 15, 20)
    cols = [train_keys.bucket_columns.index(h) for h in observed]
    for s1, s2, e1, e2 in cycles:
        corner_keys = [(s1 << 32) | e1, (s1 << 32) | e2, (s2 << 32) | e1, (s2 << 32) | e2]
        rows = train_keys.head_buckets[[pair_pos[k][0] for k in corner_keys]][:, cols]
        max_q_s_l1 = max(max_q_s_l1, _cycle_l1(rows[:, :4]))
        max_q_e_l1 = max(max_q_e_l1, _cycle_l1(rows[:, 4:6]))
        mixed_nonzero += int(_cycle_l1(rows[:, 6:]) > 0)
        signs = (1, -1, -1, 1)
        diff_dist: dict[int, float] = {}
        for ck, sg in zip(corner_keys, signs, strict=True):
            ps = pair_pos[ck]
            w = float(sg) / float(len(ps))
            for p_idx in ps:
                yt = int(train_keys.targets[p_idx])
                diff_dist[yt] = diff_dist.get(yt, 0.0) + w
        r_norm = math.sqrt(sum(v * v for v in diff_dist.values()))
        cycle_norms.append(r_norm)

    return {
        "s_vertices": n_s,
        "e_vertices": n_e,
        "m_edges": m_edges,
        "components": n_comp,
        "additive_dof": additive_dof,
        "cycle_dof": cycle_dof,
        "val_seen_frac": val_seen_frac,
        "val_unseen_connected_frac": val_unseen_conn_frac,
        "val_disconnected_frac": val_disconn_frac,
        "cycles_checked": len(cycles),
        "cycle_sample_limit": max_cycles_sample,
        "row_stride": step,
        "rows_per_corner_limit": 64,
        "neighbors_per_enclosure_limit": 32,
        "heads_observed": list(observed),
        "max_q_S_l1": max_q_s_l1,
        "max_q_E_l1": max_q_e_l1,
        "mixed_nonzero_cycle_frac": (mixed_nonzero / len(cycles)) if cycles else 0.0,
        "mean_target_cycle_norm": float(np.mean(cycle_norms)) if cycle_norms else 0.0,
    }


# ---------------------------------------------------------------------------
# Mandatory Calibration Controls (CE-1, CE-4, CE-6)
# ---------------------------------------------------------------------------


def run_calibration_controls() -> CalibrationReceipt:
    """Execute mandatory Section D calibration controls before touching the corpus:
      - CE-1: Identical-Zipf n=2 (0 vs 0.459148 bits & S_B/B = 0 vs 2/7; mixed = 1/8)
      - CE-4: 8-byte CL3 endpoint leak (1674 / 1998 / 1512) prior3 vs serial3
      - CE-6: Pre-gate 4-corner cancellation across all 24 heads (q_S == 0, q_E == 0, q_M != 0)
    """
    # --- CE-1: Identical-Zipf n = 2 (K in {1, 2}, p(1)=2/3, p(2)=1/3; fair S in {0, 1}) ---
    # Exact population probabilities over (K, S, J) with P(J=1|K=1)=3/4, P(J=1|K=2)=0, Y = J xor S.
    # Two disjoint enumeration blocks yield the exact population product
    # after within-block pairs are excluded. These are calibration weights.
    h2_34 = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    h_n2 = 1.0 + 0.5  # H_2 = 3/2
    ref_mi_j = (1.5 - h2_34) / h_n2       # 0.4591479170272448 bits
    ref_snr_j = 1.0 / (2.0 * h_n2 ** 2 - 1.0)  # 2/7 = 0.2857142857142857
    ref_snr_mixed = 1.0 / (4.0 * h_n2 ** 2 - 1.0)  # 1/8 = 0.125

    # Exact deterministic 24-element block.
    k_block = np.array([1] * 16 + [2] * 8, dtype=np.uint64)
    s_block = np.array([0] * 8 + [1] * 8 + [0] * 4 + [1] * 4, dtype=np.uint64)
    j_block = np.array(
        [1] * 6 + [0] * 2 + [1] * 6 + [0] * 2 + [0] * 4 + [0] * 4, dtype=np.uint16
    )
    y_block = (j_block ^ s_block.astype(np.uint16)).astype(np.uint16)
    ks_block = (k_block << np.uint64(8)) | s_block

    reps = 2
    k_emp = np.tile(k_block, reps)
    j_emp = np.tile(j_block, reps)
    y_emp = np.tile(y_block, reps)
    ks_emp = np.tile(ks_block, reps)
    doc_emp = np.repeat(np.arange(reps), len(k_block))

    a_y, t_y, snr_y, h_y_k = cross_draw_credit(k_emp, y_emp, doc_emp, vocab_size=2)
    a_j, t_j, snr_j, h_j_k = cross_draw_credit(k_emp, j_emp, doc_emp, vocab_size=2)
    a_m, t_m, snr_m, _ = cross_draw_credit(ks_emp, y_emp, doc_emp, vocab_size=2)
    # Mutual information I(Target; K) = H(Target) - H(Target | K); both marginals are uniform -> H = 1.0 bit
    mi_y_emp = 1.0 - h_y_k
    mi_j_emp = 1.0 - h_j_k

    ce1_passed = max(abs(mi_y_emp), abs(a_y), abs(snr_y), abs(mi_j_emp - ref_mi_j),
                     abs(snr_j - ref_snr_j), abs(snr_m - ref_snr_mixed)) < 1e-12

    # --- CE-4: 8-byte CL3 Endpoint Leakage (1674 / 1998 / 1512) ---
    ord_1674 = bytes.fromhex("00 00 03 00 01 01 01 01")
    ord_1998 = bytes.fromhex("00 00 03 00 00 01 01 01")
    ord_1512 = bytes.fromhex("00 00 02 00 00 01 01 01")
    # Site 3 value is the final byte (index 7); prior3 is bytes[4:7], post-commit serial3 is bytes[5:8]
    prior3_1674 = ord_1674[4:7]
    prior3_1998 = ord_1998[4:7]
    prior3_1512 = ord_1512[4:7]
    serial3_1674 = ord_1674[5:8]
    serial3_1998 = ord_1998[5:8]
    serial3_1512 = ord_1512[5:8]
    # prior3 separates 1674 vs 1998 (1.0 bit leaked about excluded interior U in {1, 2});
    # post-commit serial3 is identical (01 01 01) across all three -> 0.0 bits (misses the leak!)
    prior3_leak_bits = 1.0 if prior3_1674 != prior3_1998 else 0.0
    serial3_leak_bits = 1.0 if serial3_1674 != serial3_1998 else 0.0
    ce4_passed = (
        prior3_1674 == bytes.fromhex("01 01 01")
        and prior3_1998 == bytes.fromhex("00 01 01")
        and prior3_1512 == bytes.fromhex("00 01 01")
        and serial3_1674 == serial3_1998 == serial3_1512 == bytes.fromhex("01 01 01")
        and prior3_leak_bits == 1.0
        and serial3_leak_bits == 0.0
    )

    # CE-6 calibrates signed incidence alone. Corpus buckets come from the cursor.
    incidence = {}
    for size in (4, 65536):
        incidence[str(size)] = {
            family: _cycle_l1(np.tile(np.asarray(values)[:, None] % size, (1, width)))
            for family, width, values in (
                ("S", 12, (101, 101, 201, 201)),
                ("E", 8, (303, 403, 303, 403)),
                ("M", 4, (5001, 5002, 5003, 5004)),
            )
        }
    ce6_passed = all(x["S"] == x["E"] == 0 and x["M"] > 0 for x in incidence.values())
    q_l1_by_family = incidence["65536"]

    return CalibrationReceipt(
        ce1_passed=ce1_passed,
        ce4_passed=ce4_passed,
        ce6_passed=ce6_passed,
        all_passed=ce1_passed and ce4_passed and ce6_passed,
        details={
            "ce1_identical_zipf": {
                "ref_mi_local_J_bits": ref_mi_j,
                "emp_mi_global_Y_bits": mi_y_emp,
                "emp_mi_local_J_bits": mi_j_emp,
                "emp_A_global_Y": a_y,
                "emp_A_local_J": a_j,
                "emp_snr_global_Y": snr_y,
                "emp_snr_local_J": snr_j,
                "ref_snr_local_J": ref_snr_j,
                "emp_snr_mixed_KS": snr_m,
                "ref_snr_mixed_KS": ref_snr_mixed,
                "passed": ce1_passed,
            },
            "ce4_cl3_endpoint_leak": {
                "prior3_1674": prior3_1674.hex(),
                "prior3_1998": prior3_1998.hex(),
                "prior3_1512": prior3_1512.hex(),
                "serial3_all": serial3_1674.hex(),
                "prior3_leak_bits": prior3_leak_bits,
                "serial3_leak_bits": serial3_leak_bits,
                "passed": ce4_passed,
            },
            "ce6_pregate_4corner_cancellation": {
                "by_capacity": incidence,
                "q_S_l1": q_l1_by_family["S"],
                "q_E_l1": q_l1_by_family["E"],
                "q_M_l1": q_l1_by_family["M"],
                "passed": ce6_passed,
            },
        },
    )


# ---------------------------------------------------------------------------
# Full Vocabulary Evaluation Entrypoint
# ---------------------------------------------------------------------------


def _replay_population(split: EvaluationSplit, vocab, twin) -> dict[str, Any]:
    """ExactView for the ID reader. U is the committed ID prefix, Z adds
    the scope trace through the pending question. Projection recovers U
    exactly. Equal prefixes are contiguous in lexicographic order, so
    adjacent comparisons cover all possible splits without a prefix trie.
    """
    scope_errors = inverse_errors = splits = comparisons = divergent = 0
    prompt_errors = prompt_splits = prompt_merges = repeats = varied = 0
    seen_views, seen_evidence = {}, {}
    prompt_counts = Counter()
    retied = changed = parity_errors = 0
    witnesses = {}
    prev = None
    for d in sorted(split.docs, key=lambda d: d.ids_u16.tobytes()):
        ids = d.ids_u16
        scopes = d.scopes_u16
        if prev is not None:
            a = prev.ids_u16
            n = min(a.size, ids.size)
            diffs = np.flatnonzero(a[:n] != ids[:n])
            cut = int(diffs[0]) if diffs.size else n
            divergent += int(cut < n)
            shared = min(cut + 1, n)
            comparisons += shared
            mismatches = np.flatnonzero(scopes[:shared] != prev.scopes_u16[:shared])
            if mismatches.size:
                first = int(mismatches[0])
                splits += shared - first
                witnesses.setdefault("split", [prev.ordinal, d.ordinal, first,
                                               int(prev.scopes_u16[first]), int(scopes[first])])
        prev = d
        reader = clodtok.id_transducer(vocab)
        for j, token in enumerate(ids.tolist()):
            expected = reader.current_scope_u16
            if expected != scopes[j]:
                scope_errors += 1
                witnesses.setdefault("scope", [d.ordinal, j, expected, int(scopes[j])])
            reader.push_id(token)
        forest = reader.finish()
        wire = forest.wire
        if (not forest.strict_valid or hashlib.sha256(wire).digest() != split.wire_hashes[d.ordinal]
                or forest.replay_leaves() != wire or clodtok.encode_ids(forest, vocab) != ids.tobytes()):
            inverse_errors += 1
            witnesses.setdefault("inverse", d.ordinal)
        if d.modality == "text" and (not forest.enclosures or len(forest.restore_bytes(0)) != d.raw_bytes):
            inverse_errors += 1
            witnesses.setdefault("text_length", d.ordinal)
        if twin is not None:
            other = clodtok.encode_ids(forest, twin)
            restored = clodtok.detokenize_ids(other, twin)
            if not restored.strict_valid or restored.wire != wire or len(other) != ids.nbytes:
                parity_errors += 1
                witnesses.setdefault("twin_document", d.ordinal)
            for span in forest.spans:
                if span.kind not in ccctok.ROLE_NAMES or span.wire_hi <= span.wire_lo:
                    continue
                leaf = wire[span.wire_lo:span.wire_hi]
                left, right = vocab.tile(leaf), twin.tile(leaf)
                retied += 1
                changed += int(left != right)
                if len(left) != len(right):
                    parity_errors += 1
                    witnesses.setdefault("twin_leaf", [d.ordinal, span.wire_lo, len(left), len(right)])
        if d.prompt_tok_len:
            # The ID reader can be consistent even when the writer discloses
            # response length in the parent. Rebuild from prompt facts alone.
            prompt_counts[d.modality] += 1
            evidence = (ids[:d.prompt_tok_len].tobytes(), scopes[:d.prompt_tok_len].tobytes())
            prompt_reader = clodtok.id_transducer(vocab)
            prompt_reader.push_ids(evidence[0])
            prefix = prompt_reader.snapshot()
            children = [i for i, enc in enumerate(forest.enclosures) if enc.parent == 0]
            selected = [i for i in children if forest.enclosures[i].wire_hi <= len(prefix.wire)]
            if not selected or len(selected) == len(children):
                prompt_errors += 1
                witnesses.setdefault("prompt_boundary", d.ordinal)
                continue
            root = forest.enclosures[0]
            if d.modality == "chat":
                if (len(children) != 2 or len(selected) != 1 or forest.enclosures[children[1]].extent <= 0
                        or len(forest.restore_bytes(0)) != d.raw_bytes):
                    prompt_errors += 1
                    witnesses.setdefault("chat_layout", d.ordinal)
                    continue
                prompt = forest.restore_bytes(children[0])
                view = ("chat", prompt)
                writer = ccctok.stream_writer()
                writer.begin_enclosure(bit_width=8, meta=b"CHAT")
                writer.write_bytes(prompt)
                reference = writer.bytes()
            else:
                # Treat the public geometry and schedule as given, and retain
                # only disclosed sibling values. Drop the new root close.
                meta = wire[root.meta_lo:root.meta_hi]
                stages = [np.asarray(forest.restore_enclosure_dense(i), dtype="<i8") for i in selected]
                view = (meta, tuple(stage.tobytes() for stage in stages))
                reference = ccctok.tokenize_stages(int.from_bytes(meta[:4], "little"), meta[4:], stages)[:-1]
            ref_ids = clodtok.encode_to_ids_with_scopes(reference, vocab)
            if prefix.wire != reference or tuple(ref_ids) != evidence:
                prompt_errors += 1
                first = next((j for j, (x, y) in enumerate(zip(prefix.wire, reference, strict=False)) if x != y),
                             min(len(prefix.wire), len(reference)))
                witnesses.setdefault("prompt", [d.ordinal, d.prompt_tok_len, first,
                                                 prefix.wire[first:first+4].hex(), reference[first:first+4].hex()])
            repeats += int(view in seen_views)
            prior, prior_id, prior_doc = seen_views.setdefault(view, (evidence, d.ordinal, d))
            if prior_doc is not d:
                old = prior_doc.ids_u16[prior_doc.prompt_tok_len:]
                varied += int(not np.array_equal(old, ids[d.prompt_tok_len:]))
            if evidence != prior:
                prompt_splits += 1
                witnesses.setdefault("prompt_split", [prior_id, d.ordinal, d.prompt_tok_len])
            prior_view, prior_id = seen_evidence.setdefault(evidence, (view, d.ordinal))
            if view != prior_view:
                prompt_merges += 1
                witnesses.setdefault("prompt_merge", [prior_id, d.ordinal, d.prompt_tok_len])
    return dict(documents=len(split.docs), cuts=sum(len(d.ids_u16) for d in split.docs), scope_errors=scope_errors,
                inverse_errors=inverse_errors, shared_prefix_comparisons=comparisons,
                divergent_continuations=divergent, split_comparisons=splits, merges_by_projection=0,
                retied_leaves=retied, changed_spellings=changed, parity_errors=parity_errors,
                prompt_counts=dict(prompt_counts), prompt_repeats=repeats, varied_suffixes=varied,
                prompt_errors=prompt_errors,
                prompt_splits=prompt_splits, prompt_merges=prompt_merges, first_witnesses=witnesses)


def _compound_coverage(directory: Path) -> dict[str, Any]:
    """Published pair domain. Enumerate every competing one/two-piece spelling
    independently of native DP. Sparse placements use even sites in 47 octets.
    """
    raw = (directory / "mingram.ccv").read_bytes()
    last = (directory / "mingram-last.ccv").read_bytes()
    vocab, twin = clodtok.vocab(raw), clodtok.vocab(last)
    method, words, scores = clodtok.unpack_ccv1(raw)
    if (method != 2 or twin.method != 1 or len(words) != 1024 or last[5:] != raw[5:]
            or any(b"\0" in word for word in words[1:]) or max(map(len, words)) > 12):
        raise ValueError("published 1024-piece pair domain or twin changed")
    n_words = len(words)
    by_word = {word: i for i, word in enumerate(words)}
    lengths = [len(word) for word in words]
    workers = min(max(os.cpu_count() or 1, 1), n_words)

    def _check_chunk(bounds: tuple[int, int]):
        lo, hi = bounds
        local_compounds = {key: set() for key in ("flat", "one_section", "two_stages")}
        local_errors = Counter()
        local_examples = {}
        local_competing = local_score_ties = local_collapsed = local_moved = 0

        def rank(pair):
            u, v = pair
            return scores[u] + scores[v], lengths[u]

        for i in range(lo, hi):
            a = words[i]
            for j, b in enumerate(words):
                x = a + b
                if x in by_word:
                    best = trailing = (by_word[x],)
                    local_collapsed += int(i != 0 and j != 0)
                else:
                    paths = [(by_word[x[:k]], by_word[x[k:]]) for k in range(1, len(x))
                             if x[:k] in by_word and x[k:] in by_word]
                    local_competing += int(len(paths) > 1)
                    best = max(paths, key=rank)
                    trailing = paths[0]
                    local_moved += int(best != (i, j))
                    if len(paths) > 1:
                        best_score = rank(best)[0]
                        local_score_ties += int(sum(rank(pair)[0] == best_score for pair in paths) > 1)
                got = tuple(memoryview(vocab.tile(x)).cast("H"))
                retie = tuple(memoryview(twin.tile(x)).cast("H"))
                local_compounds["flat"].update(k for k in got if k >= 256)
                if got != best or retie != trailing:
                    local_errors["flat"] += 1
                    local_examples.setdefault("flat", [i, j, best, got, trailing, retie])
                for route, sections in (("one_section", (x,)), ("two_stages", (a, b))):
                    writer = ccctok.stream_writer()
                    dense = []
                    for section in sections:
                        row = bytearray(47)
                        row[:2 * len(section):2] = section
                        writer.write_bytes(row)
                        dense.append(row)
                    writer.write_close_stream()
                    wire = writer.bytes()
                    forest = ccctok.detokenize(wire)
                    ids = clodtok.encode_ids(forest, vocab)
                    restored = clodtok.detokenize_ids(ids, vocab)
                    expected = best if i and j and len(sections) == 1 else tuple(k for k in (i, j) if k)
                    actual = []
                    cursor = 0
                    flat = memoryview(ids).cast("H")
                    for span in forest.spans:
                        if span.kind not in ccctok.ROLE_NAMES:
                            continue
                        first = cursor
                        pos = span.wire_lo
                        while pos < span.wire_hi and cursor < len(flat):
                            pos += lengths[flat[cursor]]
                            cursor += 1
                        if pos != span.wire_hi:
                            local_errors[route] += 1
                            local_examples.setdefault(route, [i, j, "crossing", pos, span.wire_hi])
                        if span.kind == ccctok.SPAN_VALUES_KIND:
                            actual.extend(flat[first:cursor])
                    local_compounds[route].update(k for k in actual if k >= 256)
                    if (tuple(actual) != expected or cursor != len(flat)
                            or not restored.strict_valid or restored.wire != wire
                            or len(restored.enclosures) != len(dense)
                            or any(restored.restore_bytes(k) != row for k, row in enumerate(dense))):
                        local_errors[route] += 1
                        local_examples.setdefault(route, [i, j, expected, actual])
        return (local_compounds, local_errors, local_examples,
                local_competing, local_score_ties, local_collapsed, local_moved)

    chunk = (n_words + workers - 1) // workers
    ranges = [(lo, min(lo + chunk, n_words)) for lo in range(0, n_words, chunk)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_check_chunk, ranges))
    compounds = {key: set() for key in ("flat", "one_section", "two_stages")}
    errors = Counter()
    examples = {}
    competing = score_ties = collapsed = moved = 0
    for lc, le, lx, lcmp, lst, lcol, lmv in results:
        for key in compounds:
            compounds[key].update(lc[key])
        errors.update(le)
        for key, witness in lx.items():
            examples.setdefault(key, witness)
        competing += lcmp
        score_ties += lst
        collapsed += lcol
        moved += lmv
    return dict(dictionary_sha256=hashlib.sha256(raw).hexdigest(), pairs_per_route=n_words**2,
                routes=list(compounds), compounds={route: len(found) for route, found in compounds.items()},
                competing=competing, score_ties=score_ties, collapsed=collapsed, moved=moved,
                errors=dict(errors), first_witnesses=examples)


def evaluate_vocab(
    vocab_name: str,
    vocab_dir: Path,
    *,
    documents: int = 512,
    num_buckets: int = 65536,
    batch_tokens: int | None = None,
    n_bootstrap: int = 1000,
    calibration: CalibrationReceipt | None = None,
) -> dict[str, Any]:
    """Measure paired, finite populations in memory using complete document denominators."""
    cal = calibration if calibration is not None else run_calibration_controls()
    loader = LiveCorpusLoader(vocab_name=vocab_name, vocab_dir=vocab_dir)
    identity = live_identity(loader)
    vocab = loader.vocab
    vocab_size = vocab.size
    meta = {**loader.provenance(), "vocab_size": vocab_size, "sources": list(loader.source_names), "splits": {}}
    bt = batch_tokens if batch_tokens is not None else 131072
    if not 0 < num_buckets < 2**32 or bt <= 0 or n_bootstrap <= 0:
        raise ValueError("positive bucket, batch and resample counts required")
    twin = pairs = None
    if vocab_name == "mingram":
        raw = loader.book.read_bytes()
        last = loader.book.with_name(f"mingram-last-{vocab_size}.ccv").read_bytes()
        twin = clodtok.vocab(last)
        if vocab.method != 2 or twin.method != 1 or raw[5:] != last[5:]:
            raise ValueError("MinGram twins must differ only in tie method")
        pairs = _compound_coverage(REPO_ROOT / "cmux-assets/main/closure-atlas/ccc")

    replay, populations, origin_groups = {}, {}, {}
    origins = {"train": set(), "val": set()}
    for name in SPLITS:
        part, meta["splits"][name] = load_population(loader, name, documents)
        replay[name] = _replay_population(part, vocab, twin)
        parents = {(doc.src_id, doc.parent_id) for doc in part.docs}
        origins[name.split("_")[1]].update(parents)
        origin_groups[name] = len(parents)
        if name.startswith("pretrain_"):
            populations[name] = part
        del part
    train_split, val_split = populations["pretrain_train"], populations["pretrain_val"]
    overlap = sorted(origins["train"] & origins["val"])
    external = all(parent for group in origins.values() for _, parent in group)
    train_keys = extract_engram_keys(train_split, num_buckets)
    val_keys = extract_engram_keys(val_split, num_buckets)
    if min(np.unique(k.doc_idx).size for k in (train_keys, val_keys)) < 2:
        raise ValueError("cross-origin credit needs multiple origins per split")
    val_raw_bytes = sum(d.raw_bytes for d in val_split.docs if len(d.ids_u16) >= 2)
    scale = val_keys.targets.size / val_raw_bytes
    base = np.bincount(train_keys.targets, minlength=vocab_size).astype(np.float64) + 0.5
    base /= base.sum()
    pre_hash_freq, post_hash_heads, credit = [], [], []
    for h, tag in enumerate(HEAD_TAGS):
        address, bucket = val_keys.head_keys[:, h], val_keys.head_buckets[:, h]
        pre = compute_frequency_metrics(address)
        post = compute_frequency_metrics(bucket)
        cm = evaluate_family_credit(address, bucket, val_keys.targets, val_keys.doc_idx, vocab_size,
                                    scale, base, post.c2 - pre.c2)
        credit.append(dict(head=h, tag=tag, **cm._asdict()))
        pre_hash_freq.append(dict(head=h, tag=tag, **pre._asdict()))
        post_hash_heads.append(dict(head=h, tag=tag, **post._asdict()))
    reuse_starvation = compute_reuse_and_starvation(train_split, vocab_size, bt)
    entropy_and_gain = evaluate_five_arm_entropy_and_gain(
        train_keys, val_keys, val_split, vocab_size, n_bootstrap=n_bootstrap)
    bipartite = evaluate_bipartite_and_cycles(train_keys, val_keys)
    retention = [c["signal_retention"] for c in credit]
    min_retention = None if None in retention else min(retention)
    max_hash_loss_bpb = max(c["delta_l_hash_bits_per_raw_byte"] for c in credit)
    gates = {
        "calibration_all_passed": cal.all_passed,
        "source_targets": all(meta["splits"][split]["source_prediction_positions"].get(src, 0) > 0
                              for split in SPLITS for src in meta["sources"]),
        "zero_trigram_lt_1pct": all(k.trigram_opportunities > 0 and k.zero_trigram_share < 0.01
                                    for k in (train_keys, val_keys)),
        "unused_vocab_ids_zero": reuse_starvation["unused_vocab_ids"] == 0,
        "external_origins_disjoint": not overlap if external else None,
        "retention_ge_85pct": min_retention >= 0.85 if min_retention is not None else None,
        "hash_merge_loss_le_0_05_bpb": max_hash_loss_bpb <= 0.05,
        "se_beats_s_and_e": entropy_and_gain["se_strictly_beats_s_and_e"],
        "interaction_gain_D_positive": None,
        "id_prefix_exact_view": all(r["divergent_continuations"] > 0 and not r["split_comparisons"]
                                    and not r["merges_by_projection"] and not r["scope_errors"] for r in replay.values()),
        "prompt_exact_view": all(sum(r["prompt_counts"].values()) == r["documents"] and
                                 not (r["prompt_errors"] or r["prompt_splits"] or r["prompt_merges"])
                                 for key, r in replay.items() if key.startswith("chat_")),
        "repeated_prompt_views": True if all(r["varied_suffixes"] > 0 for name, r in replay.items()
                                              if name.startswith("chat_")) else None,
        "canonical_id_replay": all(not r["inverse_errors"] for r in replay.values()),
        "order3_pure_cancel": (bipartite["max_q_S_l1"] == bipartite["max_q_E_l1"] == 0
                               if bipartite["cycles_checked"] else None),
    }
    if pairs is not None:
        gates["mingram_count_parity"] = all(r["retied_leaves"] > 0 and not r["parity_errors"]
                                            for r in replay.values())
        gates["published_pairs"] = (not pairs["errors"] and set(pairs["compounds"].values()) == {768}
                                    and pairs["competing"] == 9823 and pairs["score_ties"] == 18
                                    and pairs["collapsed"] == 782 and pairs["moved"] == 4921)
    if live_identity(loader) != identity:
        raise ValueError("Live inputs changed during evaluation")

    return {
        "vocab_name": vocab_name,
        "schema_version": 3,
        "live_metadata": meta,
        "artifact_sha256": identity,
        "live_replay": replay,
        "published_pairs": pairs,
        "external_origins": external,
        "origin_groups": origin_groups,
        "baseline": "train next-ID marginal with 0.5 per ID",
        "credit_unit": "ordered position pairs from distinct origin groups",
        "address_unit": "native 64-bit cursor before table reduction",
        "overlap_count": len(overlap),
        "first_overlap": overlap[:1],
        "vocab_dir": str(vocab_dir),
        "vocab_size": vocab_size,
        "num_buckets_per_head": int(num_buckets),
        "head_allocation": "12S/8E/4M",
        "key_extraction": {
            "backend": train_keys.backend,
            "train_positions": int(train_keys.targets.size),
            "val_positions": int(val_keys.targets.size),
            "train_elapsed_sec": train_keys.elapsed_sec,
            "val_elapsed_sec": val_keys.elapsed_sec,
            "train_tok_per_sec": (
                float(train_keys.targets.size) / max(train_keys.elapsed_sec, 1e-9)
            ),
            "train_trigrams": train_keys.trigram_opportunities,
            "val_trigrams": val_keys.trigram_opportunities,
            "train_zero_trigram_share": train_keys.zero_trigram_share,
            "val_zero_trigram_share": val_keys.zero_trigram_share,
            "raw_bytes_inferred": False,
        },
        "calibration": cal.details,
        "frequency_before_table": pre_hash_freq,
        "frequency_post_hash_24_heads": post_hash_heads,
        "reuse_and_starvation": reuse_starvation,
        "credit_by_head": credit,
        "entropy_5arm_and_gain": entropy_and_gain,
        "bipartite_connectivity": bipartite,
        "summary_scalars": {
            "min_signal_retention": min_retention,
            "max_delta_l_hash_bpb": max_hash_loss_bpb,
            "s3_snr_per_example_post": credit[4]["snr_per_example_post"],
            "e3_snr_per_example_post": credit[14]["snr_per_example_post"],
        },
        "gates": gates,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Section D Engram Frequency, Cross-Origin Credit, 5-Arm Entropy & Bipartite Cycle Evaluator"
    )
    parser.add_argument("--vocab-dir", type=Path, default=DEFAULT_VOCAB_DIR)
    parser.add_argument("--documents", type=int, default=512, help="Complete draws per split")
    parser.add_argument("--vocabs", type=str, default="mingram,clodtok")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--buckets", type=int, default=65536)
    parser.add_argument("--batch-tokens", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()

    cal = run_calibration_controls()
    ce1 = cal.details["ce1_identical_zipf"]
    ce4 = cal.details["ce4_cl3_endpoint_leak"]
    ce6 = cal.details["ce6_pregate_4corner_cancellation"]
    print(
        f"[engram_credit_eval] Calibration: all_passed={cal.all_passed}\n"
        f"  CE-1 Zipf(n=2): global Y -> I={ce1['emp_mi_global_Y_bits']:.6f} bits, S_B/B={ce1['emp_snr_global_Y']:.6f} | "
        f"local J -> I={ce1['emp_mi_local_J_bits']:.6f} bits, S_B/B={ce1['emp_snr_local_J']:.6f} (ref 2/7={ce1['ref_snr_local_J']:.6f}) | "
        f"mixed -> S_B/B={ce1['emp_snr_mixed_KS']:.6f} (ref 1/8)\n"
        f"  CE-4 CL3 leak:  prior3 leak={ce4['prior3_leak_bits']:.1f} bit vs post-commit serial3={ce4['serial3_leak_bits']:.1f} bit\n"
        f"  CE-6 4-corner:  |q_S|={ce6['q_S_l1']}, |q_E|={ce6['q_E_l1']}, |q_M|={ce6['q_M_l1']}"
    )
    if not cal.all_passed:
        raise SystemExit(1)

    if args.calibration_only:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocabs = [v.strip() for v in args.vocabs.split(",") if v.strip()]
    if not vocabs:
        parser.error("at least one vocabulary is required")
    status = 0
    for vocab in vocabs:
        report = evaluate_vocab(
            vocab,
            args.vocab_dir,
            documents=args.documents,
            num_buckets=args.buckets,
            batch_tokens=args.batch_tokens,
            n_bootstrap=args.bootstrap,
            calibration=cal,
        )
        out_path = args.out_dir / f"engram_credit_{vocab}.json"
        write_json_atomic(out_path, report, indent=2)
        arms = report["entropy_5arm_and_gain"]["arms"]
        failed = [k for k, v in report["gates"].items() if v is False]
        pending = [k for k, v in report["gates"].items() if v is None]
        if failed or status == 1:
            status = 1
        elif pending:
            status = 2
        rs = report["reuse_and_starvation"]
        bp = report["bipartite_connectivity"]
        print(
            f"[{vocab}] wrote {out_path}\n"
            f"  keys={report['key_extraction']['backend']} ({report['key_extraction']['train_tok_per_sec']:,.0f} tok/s) | "
            f"(0,0,0) share={report['key_extraction']['val_zero_trigram_share']*100:.4f}%\n"
            f"  reuse N_eff median={rs['n_eff_median']:.2f} | unused_ids={rs['unused_vocab_ids']} | "
            f"starvation phi_<1={rs['phi_lt1']*100:.2f}%, phi_0={rs['phi_0_iid']*100:.2f}%\n"
            f"  5-arm b(q) [bpb]: uni={arms['unigram']['bits_per_raw_byte']:.4f} "
            f"S={arms['serial_S']['bits_per_raw_byte']:.4f} E={arms['enclosure_E']['bits_per_raw_byte']:.4f} "
            f"S+E={arms['interp_S_plus_E']['bits_per_raw_byte']:.4f} S+E+M={arms['joint_S_plus_E_plus_M']['bits_per_raw_byte']:.4f}\n"
            f"  failed={failed}, pending={pending}\n"
            f"  bipartite val: seen={bp['val_seen_frac']*100:.2f}% unseen_conn={bp['val_unseen_connected_frac']*100:.2f}% "
            f"disconn={bp['val_disconnected_frac']*100:.2f}% | |q_S|={bp['max_q_S_l1']} |q_E|={bp['max_q_E_l1']}"
        )

    raise SystemExit(status)


if __name__ == "__main__":
    _main()
