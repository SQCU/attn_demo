"""Section D Engram frequency, cross-origin credit, 5-arm entropy & bipartite cycle evaluator.

Consumes bounded, identical ordinal ranges across vocabulary methods. Credit is
measured on the shared native cursor's 64-bit addresses before table reduction.
"""
from __future__ import annotations

import argparse
import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, NamedTuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VENV_LIB = REPO_ROOT / ".venv" / "lib"
if _VENV_LIB.is_dir() and str(_VENV_LIB) not in sys.path:
    sys.path.insert(0, str(_VENV_LIB))

from src.artifact_publication import bytes_sha256, file_sha256, write_json_atomic
from src.data.cca.fused_views import engram_keys_view
from src.data.finite_schedule import run_group_ids
from src.data.header import DEFAULT_CURRICULUM_PATH, DEFAULT_VOCAB_DIR, LiveCorpusLoader, LiveDocument, ccctok, clodtok

SPLITS = ("pretrain_train", "pretrain_val", "chat_train", "chat_val")
DEFAULT_OUT_DIR = REPO_ROOT / "reports/speedrun_m5ultra"
HEAD_TAGS = ("S2",) * 4 + ("S3",) * 4 + ("S4",) * 4 + (
    "E2", "E2", "E3", "E3", "E4", "E4", "E3prev", "E3prev", "M3", "M4", "M4scope", "M5",
)
_SIGN_BIT = -(1 << 63)


class EvaluationSplit(NamedTuple):
    name: str
    docs: tuple[LiveDocument, ...]
    wire_hashes: tuple[str, ...]


class EngramKeys(NamedTuple):
    doc_idx: torch.Tensor
    targets: torch.Tensor
    serial_logical: dict[int, torch.Tensor]
    enclosure_logical: dict[int, torch.Tensor]
    mixed_logical: dict[int, torch.Tensor]
    head_keys: torch.Tensor
    head_buckets: torch.Tensor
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
# Buffer helpers (works on array.array, memoryview, bytes)
# ---------------------------------------------------------------------------

def _as_bytes(x: Any) -> bytes:
    if isinstance(x, (bytes, bytearray)):
        return bytes(x)
    return memoryview(x).cast("B").tobytes() if not isinstance(x, (list, tuple)) else array.array("H", x).tobytes()


def _as_u16_t(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(torch.int64) & 0xFFFF
    raw = bytearray(_as_bytes(x))
    return torch.frombuffer(raw, dtype=torch.int16).to(torch.int64) & 0xFFFF if raw else torch.empty(0, dtype=torch.int64)


def _as_u8_t(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(torch.int64) & 0xFF
    raw = bytearray(x if isinstance(x, (bytes, bytearray)) else memoryview(x).cast("B").tobytes()
                    if not isinstance(x, (list, tuple)) else bytes(x))
    return torch.frombuffer(raw, dtype=torch.uint8).to(torch.int64) if raw else torch.empty(0, dtype=torch.int64)


def _u64_ord_from_bytes(buf: bytes) -> torch.Tensor:
    return (torch.frombuffer(bytearray(buf), dtype=torch.int64) ^ _SIGN_BIT) if buf else torch.empty(0, dtype=torch.int64)


def _u32_i64_from_bytes(buf: bytes) -> torch.Tensor:
    return (torch.frombuffer(bytearray(buf), dtype=torch.int32).to(torch.int64) & 0xFFFFFFFF) if buf else torch.empty(0, dtype=torch.int64)


def _lexsort_3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Stable ascending sort index by primary=a, secondary=b, tertiary=c."""
    o = torch.argsort(c, stable=True)
    o = o[torch.argsort(b[o], stable=True)]
    return o[torch.argsort(a[o], stable=True)]


def _searchsorted_eq(sorted_keys: torch.Tensor, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.searchsorted(sorted_keys, queries.contiguous())
    in_bounds = idx < sorted_keys.numel()
    safe = idx.clamp_max(max(0, sorted_keys.numel() - 1))
    matched = in_bounds & (sorted_keys[safe] == queries) if sorted_keys.numel() else torch.zeros_like(queries, dtype=torch.bool)
    return idx, matched


def _percentiles(values: torch.Tensor, qs: tuple[float, ...]) -> list[float]:
    return [float(torch.quantile(values.to(torch.float64), q)) for q in qs]


def live_identity(loader: LiveCorpusLoader) -> dict[str, str]:
    data = REPO_ROOT / "src/data"
    if loader.book is None:
        raise FileNotFoundError("Engram evaluation requires a vocabulary directory")
    files = [Path(__file__), loader.book,
             data / "cca/computer_use.py", data / "cca/swf_inspect.py",
             data / "cca/interactive_rollout.py",
             data / "cca/slab_db.py", data / "cca/corpus_stores.py",
             data / "cca/live_corpus_loader.py",
             data / "cca/page_renderer.py", data / "cca/source_codecs.py",
             data / "header.py", data / "cca/fused_views.py",
             data / "air/emit_fused.ml", data / "ccctok.py", data / "clodtok.py"]
    if loader.curriculum is not None:
        files.append(loader.curriculum)
    if loader.vocab_name == "mingram":
        files.append(loader.book.with_name(loader.book.name.replace("mingram-", "mingram-last-")))
        legacy_m = REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/mingram.ccv"
        if loader.book.parent.resolve() == DEFAULT_VOCAB_DIR.resolve() and legacy_m.is_file():
            files.extend(REPO_ROOT / f"cmux-assets/main/closure-atlas/ccc/{name}.ccv" for name in ("mingram", "mingram-last"))
    return {**{p.name: file_sha256(p) for p in files}, "corpus_config": loader.cfg.input_sha256}


def load_population(loader: LiveCorpusLoader, name: str, count: int, *, max_tokens: int = 0) -> tuple[EvaluationSplit, dict]:
    split = "holdout" if name.endswith("_val") else "train"
    docs, hashes = [], []
    sources, modalities, predictions = Counter(), Counter(), Counter()
    population = hashlib.sha256()
    raw_bytes = wire_bytes = tot_toks = 0
    chunk_items: list[tuple[int, Any]] = []

    def _flush_chunk() -> bool:
        nonlocal raw_bytes, wire_bytes, tot_toks
        if not chunk_items:
            return False
        encoded_docs = loader.encode_batch(chunk_items)
        for (ordinal, sample), doc in zip(chunk_items, encoded_docs, strict=True):
            n_tok = len(doc.ids_u16)
            if max_tokens > 0 and docs and tot_toks >= max_tokens:
                chunk_items.clear()
                return True
            docs.append(doc)
            wire_hex = bytes_sha256(sample.wire)
            hashes.append(wire_hex)
            population.update(json.dumps((ordinal, doc.source, doc.parent_id, doc.modality, doc.raw_bytes, sample.prompt_byte_cut)).encode())
            population.update(bytes.fromhex(wire_hex))
            raw_bytes += doc.raw_bytes
            wire_bytes += len(sample.wire)
            tot_toks += n_tok
            sources[doc.source] += n_tok
            modalities[doc.modality] += n_tok
            predictions[doc.source] += int(torch.frombuffer(doc.loss_mask_u8, dtype=torch.uint8)[1:].sum().item())
        chunk_items.clear()
        return max_tokens > 0 and tot_toks >= max_tokens

    for ordinal, sample in enumerate(loader.iter_documents(split=split, is_chat=name.startswith("chat_"), raw=True, stop=count)):
        chunk_items.append((ordinal, sample))
        if len(chunk_items) >= 32 and _flush_chunk():
            break
    if chunk_items:
        _flush_chunk()
    return EvaluationSplit(name, tuple(docs), tuple(hashes)), {
        "num_docs": len(docs), "num_tokens": sum(sources.values()), "raw_bytes": raw_bytes,
        "wire_bytes": wire_bytes, "source_tokens": dict(sources), "modality_tokens": dict(modalities),
        "source_prediction_positions": dict(predictions), "population_sha256": population.hexdigest(),
    }


def extract_engram_keys(split: EvaluationSplit, num_buckets: int = 65536) -> EngramKeys:
    """Reset the shared cursor per document. Row i predicts ID i+1 only (zero intermediate `bytes` copies)."""
    t0 = time.perf_counter()
    doc_ids = [_as_u16_t(d.ids_u16) for d in split.docs]
    n = sum(max(0, t.numel() - 1) for t in doc_ids)
    if n <= 0:
        raise ValueError(f"{split.name}: no next-ID opportunities")
    fitting = split.name == "pretrain_train"
    cols = (0, 4, 8, 12, 14, 16, 20, 21) if fitting else tuple(range(24))
    bucket_cols = (4, 5, 6, 7, 14, 15, 20) if fitting else tuple(range(24))
    cols_idx = list(cols)
    bcols_idx = list(bucket_cols)
    targets = torch.empty(n, dtype=torch.int64)
    groups = torch.empty(n, dtype=torch.int64)
    keys = torch.empty((n, len(cols)), dtype=torch.int64)
    buckets = torch.empty((n, len(bucket_cols)), dtype=torch.int64)
    origins: dict[tuple[int, str], int] = {}
    start = triples = zeros = 0
    for d, ids in zip(split.docs, doc_ids, strict=True):
        if ids.numel() < 2:
            continue
        stop = start + ids.numel() - 1
        targets[start:stop] = ids[1:]
        groups[start:stop] = origins.setdefault((d.src_id, d.parent_id), len(origins))
        ids_v = torch.frombuffer(d.ids_u16, dtype=torch.uint16)[:-1]
        sc_v = torch.frombuffer(d.scopes_u16, dtype=torch.uint16)[:-1]
        k64, b32 = engram_keys_view(ids_v, sc_v, int(num_buckets))
        keys[start:stop] = (k64[:, cols_idx] ^ _SIGN_BIT)
        buckets[start:stop] = b32[:, bcols_idx].to(torch.int64) & 0xFFFFFFFF
        if ids.numel() >= 3:
            z = ids == 0
            triples += ids.numel() - 2
            zeros += int((z[:-2] & z[1:-1] & z[2:]).sum())
        start = stop

    def family(f: str, orders: tuple[int, ...]) -> dict[int, torch.Tensor]:
        return {k: keys[:, cols.index(HEAD_TAGS.index(f"{f}{k}"))] for k in orders}

    return EngramKeys(groups, targets, family("S", (2, 3, 4)), family("E", (2, 3, 4)), family("M", (3, 4)),
                      keys, buckets, bucket_cols, triples, zeros / max(1, triples),
                      "engram_keys_view", time.perf_counter() - t0)


def compute_frequency_metrics(
    keys: torch.Tensor,
    m_grid: tuple[int, ...] = (16, 64, 256, 1024, 4096),
    u_grid: tuple[int, ...] = (100, 1000, 10000),
) -> FrequencyMetrics:
    n = keys.numel()
    if n == 0:
        return FrequencyMetrics(0, 0, {str(m): 0.0 for m in m_grid}, 0.0, {str(u): 0.0 for u in u_grid})
    _, counts = torch.unique(keys, return_counts=True)
    p = counts.to(torch.float64) / float(n)
    cumsum = torch.sort(p, descending=True).values.cumsum(0)
    n_u = p.numel()
    return FrequencyMetrics(
        n_events=n, n_unique=n_u,
        m_mass={str(m): float(cumsum[min(m, n_u) - 1]) for m in m_grid},
        c2=float((p * p).sum()),
        u_cov={str(u): float((p * (1.0 - (1.0 - p).pow(u))).sum()) for u in u_grid},
    )


def compute_reuse_and_starvation(split: EvaluationSplit, vocab_size: int, batch_tokens: int) -> dict[str, Any]:
    """N_eff(t) = 2^{H(U|t)} grouped by origin identity, plus batch starvation."""
    origins: dict[tuple[int, str], int] = {}
    tok_parts, doc_parts = [], []
    for d in split.docs:
        seg = _as_u16_t(d.ids_u16)[1:]
        if not seg.numel():
            continue
        u = origins.setdefault((d.src_id, d.parent_id), len(origins))
        tok_parts.append(seg)
        doc_parts.append(torch.full_like(seg, u))
    if not tok_parts:
        return {"n_origin_groups": 0, "vocab_size": vocab_size, "unused_vocab_ids": vocab_size,
                "n_eff_median": 0.0, "n_eff_mean": 0.0, "n_eff_p10": 0.0, "n_eff_p90": 0.0,
                "batch_tokens": batch_tokens, "phi_lt1": 1.0, "phi_0_iid": 1.0}
    dt = (torch.cat(doc_parts) << 16) | torch.cat(tok_parts)
    uniq_dt, cnt_dt = torch.unique(dt, return_counts=True)
    tok_u = uniq_dt & 0xFFFF
    cnt_f = cnt_dt.to(torch.float64)
    n_t = torch.zeros(vocab_size, dtype=torch.float64).index_add_(0, tok_u, cnt_f)
    total_tok = float(n_t.sum())
    p_u_t = cnt_f / n_t[tok_u]
    h_u_t = -torch.zeros(vocab_size, dtype=torch.float64).index_add_(0, tok_u, p_u_t * p_u_t.clamp_min(1e-300).log2())
    active = n_t > 0
    n_eff = torch.pow(2.0, h_u_t[active])
    p_v = n_t / max(total_tok, 1.0)
    b_t = float(batch_tokens)
    p10, med, p90 = _percentiles(n_eff, (0.10, 0.50, 0.90)) if n_eff.numel() else (0.0, 0.0, 0.0)
    return {
        "n_origin_groups": len(origins), "total_tokens": int(total_tok), "vocab_size": int(vocab_size),
        "active_vocab_ids": int(active.sum()), "unused_vocab_ids": int((~active).sum()),
        "n_eff_median": med, "n_eff_mean": float(n_eff.mean()) if n_eff.numel() else 0.0,
        "n_eff_p10": p10, "n_eff_p90": p90, "batch_tokens": int(batch_tokens),
        "phi_lt1": float((b_t * p_v < 1.0).to(torch.float64).mean()),
        "phi_0_iid": float((b_t * torch.log1p(-p_v.clamp_max(1.0 - 1e-15))).exp().mean()),
    }


def cross_draw_credit(
    keys: torch.Tensor,
    targets: torch.Tensor,
    doc_idx: torch.Tensor,
    vocab_size: int,
    baseline_r: torch.Tensor | None = None,
) -> tuple[float, float, float, float]:
    """Exact O(N log N) cross-origin pair signal A, second moment T, S_B/B, and H(Y|K)."""
    n = keys.numel()
    if n < 2:
        return 0.0, 0.0, 0.0, 0.0
    y, u = targets.to(torch.int64), doc_idx.to(torch.int64)
    p_y = torch.bincount(y, minlength=vocab_size).to(torch.float64) / float(n)
    r = p_y if baseline_r is None else baseline_r.to(torch.float64)
    r_norm2 = float((r * r).sum())
    t_second = float(1.0 - 2.0 * (r * p_y).sum() + r_norm2)
    _, doc_counts = torch.unique(u, return_counts=True)
    m_cross = float(n) * float(n) - float(doc_counts.to(torch.float64).square().sum())
    if m_cross <= 0.0:
        return 0.0, t_second, 0.0, 0.0

    _, k_inv = torch.unique(keys, sorted=True, return_inverse=True)
    n_k = int(k_inv.max()) + 1
    n_k_counts = torch.bincount(k_inv, minlength=n_k).to(torch.float64)
    r_dot_c_k = torch.zeros(n_k, dtype=torch.float64).index_add_(0, k_inv, r[y])
    uniq_ky, cnt_ky = torch.unique_consecutive(torch.sort((k_inv << 16) | y).values, return_counts=True)
    cnt_ky_f = cnt_ky.to(torch.float64)
    total_norm_sq = float(n_k_counts.square().sum()) * r_norm2 - 2.0 * float((n_k_counts * r_dot_c_k).sum()) + float(cnt_ky_f.square().sum())
    p_y_k = cnt_ky_f / n_k_counts[uniq_ky >> 16]
    h_y_k = float(-((cnt_ky_f / float(n)) * p_y_k.clamp_min(1e-300).log2()).sum())

    order = _lexsort_3(u, k_inv, y)
    u_s, k_s, y_s = u[order], k_inv[order], y[order]
    uk_change = torch.ones(n, dtype=torch.bool)
    uk_change[1:] = (u_s[1:] != u_s[:-1]) | (k_s[1:] != k_s[:-1])
    uk_gid = run_group_ids(uk_change)
    uk_counts = torch.bincount(uk_gid).to(torch.float64)
    r_dot_c_uk = torch.zeros(uk_counts.numel(), dtype=torch.float64).index_add_(0, uk_gid, r[y_s])
    uky_change = uk_change.clone()
    uky_change[1:] |= y_s[1:] != y_s[:-1]
    uky_counts = torch.bincount(run_group_ids(uky_change)).to(torch.float64)
    within_norm_sq = float(uk_counts.square().sum()) * r_norm2 - 2.0 * float((uk_counts * r_dot_c_uk).sum()) + float(uky_counts.square().sum())

    a_cross = (total_norm_sq - within_norm_sq) / m_cross
    denom = t_second - a_cross
    return float(a_cross), t_second, float(a_cross / denom) if denom > 1e-15 else 0.0, h_y_k


def evaluate_family_credit(
    logical_keys: torch.Tensor,
    bucket_keys: torch.Tensor,
    targets: torch.Tensor,
    doc_idx: torch.Tensor,
    vocab_size: int,
    tokens_per_raw_byte: float,
    baseline: torch.Tensor,
    delta_c2: float,
) -> CreditMetrics:
    a_pre, t_mom, snr_pre, h_pre = cross_draw_credit(logical_keys, targets, doc_idx, vocab_size, baseline)
    a_post, _, snr_post, h_post = cross_draw_credit(bucket_keys, targets, doc_idx, vocab_size, baseline)
    if h_post < h_pre - 1e-12:
        raise ValueError("bucket entropy below address entropy")
    dl = max(0.0, h_post - h_pre)
    return CreditMetrics(a_pre, a_post, t_mom, snr_pre, snr_post, (a_post / a_pre) if a_pre > 1e-12 else None,
                         h_pre, h_post, dl, dl * tokens_per_raw_byte, delta_c2)


class _DiscountLevel(NamedTuple):
    ctx_keys: torch.Tensor
    ctx_totals: torch.Tensor
    ctx_n1plus: torch.Tensor
    pair_keys: torch.Tensor
    pair_counts: torch.Tensor
    discount: float


def _fit_discount_level(ctx: torch.Tensor, targets: torch.Tensor) -> _DiscountLevel:
    if not ctx.numel():
        e = torch.empty(0, dtype=torch.int64)
        ef = torch.empty(0, dtype=torch.float64)
        return _DiscountLevel(e, ef, ef, e, ef, 0.75)
    uniq_ctx, inv_ctx, ctx_tot = torch.unique(ctx, sorted=True, return_inverse=True, return_counts=True)
    uniq_pairs, pair_cnt = torch.unique_consecutive(torch.sort((inv_ctx << 16) | targets).values, return_counts=True)
    ctx_n1plus = torch.bincount(uniq_pairs >> 16, minlength=uniq_ctx.numel()).to(torch.float64)
    n1, n2 = float((pair_cnt == 1).sum()), float((pair_cnt == 2).sum())
    disc = max(0.5, min(0.95, n1 / (n1 + 2.0 * n2) if (n1 + 2.0 * n2) > 0.0 else 0.75))
    return _DiscountLevel(uniq_ctx, ctx_tot.to(torch.float64), ctx_n1plus, uniq_pairs, pair_cnt.to(torch.float64), disc)


def _score_discount_level(level: _DiscountLevel, q_ctx: torch.Tensor, q_y: torch.Tensor, p_lower: torch.Tensor) -> torch.Tensor:
    if not q_ctx.numel() or not level.ctx_keys.numel():
        return p_lower
    idx_c, matched_c = _searchsorted_eq(level.ctx_keys, q_ctx)
    if not matched_c.any():
        return p_lower
    mc_pos = matched_c.nonzero(as_tuple=True)[0]
    c_id = idx_c[mc_pos]
    c_tot, c_n1 = level.ctx_totals[c_id], level.ctx_n1plus[c_id]
    idx_p, matched_p = _searchsorted_eq(level.pair_keys, (c_id << 16) | q_y[mc_pos])
    c_xy = torch.zeros(mc_pos.numel(), dtype=torch.float64)
    c_xy[matched_p] = level.pair_counts[idx_p[matched_p]]
    d = level.discount
    out = p_lower.clone()
    out[mc_pos] = (c_xy - d).clamp_min(0.0) / c_tot + (d * c_n1 / c_tot) * p_lower[mc_pos]
    return out


def evaluate_five_arm_entropy_and_gain(
    train_keys: EngramKeys,
    val_keys: EngramKeys,
    val_split: EvaluationSplit,
    vocab_size: int,
    n_bootstrap: int = 1000,
    seed: int = 20261226,
) -> dict[str, Any]:
    y_tr, y_va = train_keys.targets, val_keys.targets
    uni = torch.bincount(y_tr, minlength=vocab_size).to(torch.float64) + 0.5
    p_uni = (uni / uni.sum())[y_va]

    def backoff(tr: dict[int, torch.Tensor], va: dict[int, torch.Tensor], lower: torch.Tensor) -> torch.Tensor:
        for order in tr:
            lower = _score_discount_level(_fit_discount_level(tr[order], y_tr), va[order], y_va, lower)
        return lower

    p_s = backoff(train_keys.serial_logical, val_keys.serial_logical, p_uni)
    p_e = backoff(train_keys.enclosure_logical, val_keys.enclosure_logical, p_uni)
    p_se = 0.5 * (p_s + p_e)
    p_sem = backoff(train_keys.mixed_logical, val_keys.mixed_logical, p_se)

    doc_map: dict[tuple[int, str], int] = {}
    doc_bytes: dict[tuple[int, str], int] = {}
    for d in val_split.docs:
        if len(_as_bytes(d.ids_u16)) < 4:
            continue
        key = (d.src_id, d.parent_id)
        doc_map.setdefault(key, len(doc_map))
        doc_bytes[key] = doc_bytes.get(key, 0) + d.raw_bytes
    n_val_docs = len(doc_map)
    doc_raw = torch.tensor([float(doc_bytes[k]) for k in doc_map], dtype=torch.float64)
    total_raw = float(doc_raw.sum())
    arms = {name: -p.log2() for name, p in (
        ("unigram", p_uni), ("serial_S", p_s), ("enclosure_E", p_e),
        ("interp_S_plus_E", p_se), ("joint_S_plus_E_plus_M", p_sem),
    )}
    arm_summary = {
        name: {"bits_per_raw_byte": float(nll.sum()) / max(total_raw, 1.0),
               "bits_per_token": float(nll.sum()) / max(1, y_va.numel()),
               "total_bits": float(nll.sum())}
        for name, nll in arms.items()
    }
    gen = torch.Generator().manual_seed(seed)
    intervals = {}
    if n_val_docs >= 2 and n_bootstrap > 0:
        for base in ("serial_S", "enclosure_E"):
            diff = torch.zeros(n_val_docs, dtype=torch.float64).index_add_(0, val_keys.doc_idx, arms[base] - arms["interp_S_plus_E"])
            boots = []
            for start in range(0, n_bootstrap, 128):
                ix = torch.randint(0, n_val_docs, (min(128, n_bootstrap - start), n_val_docs), generator=gen)
                boots.append(diff[ix].sum(dim=1) / doc_raw[ix].sum(dim=1))
            intervals[base] = _percentiles(torch.cat(boots), (0.025, 0.975))
    return {
        "total_val_raw_bytes": int(total_raw), "total_val_positions": y_va.numel(),
        "n_val_origin_groups": n_val_docs, "arms": arm_summary,
        "se_strictly_beats_s_and_e": arm_summary["interp_S_plus_E"]["bits_per_raw_byte"] < min(
            arm_summary["serial_S"]["bits_per_raw_byte"], arm_summary["enclosure_E"]["bits_per_raw_byte"]),
        "paired_gain_ci95_bpb": intervals, "bootstrap_resamples": n_bootstrap,
        "bootstrap_seed": seed, "interaction_gain_D": None,
        "order_comparison": "pending legal matched reference serialization",
    }


def _uf_find(parent: array.array, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _cycle_l1(rows: torch.Tensor) -> int:
    total = 0
    for col in rows.T.tolist():
        c: Counter[int] = Counter()
        for bucket, sign in zip(col, (1, -1, -1, 1), strict=True):
            c[bucket] += sign
        total += sum(abs(v) for v in c.values())
    return total


def evaluate_bipartite_and_cycles(train_keys: EngramKeys, val_keys: EngramKeys, max_cycles_sample: int = 256) -> dict[str, Any]:
    s_tr, e_tr = train_keys.serial_logical[3], train_keys.enclosure_logical[3]
    s_va, e_va = val_keys.serial_logical[3], val_keys.enclosure_logical[3]
    if not s_tr.numel() or not s_va.numel():
        return {"s_vertices": 0, "e_vertices": 0, "m_edges": 0, "components": 0, "additive_dof": 0, "cycle_dof": 0,
                "val_seen_frac": 0.0, "val_unseen_connected_frac": 0.0, "val_disconnected_frac": 0.0,
                "cycles_checked": 0, "max_q_S_l1": 0.0, "max_q_E_l1": 0.0, "mixed_nonzero_cycle_frac": 0.0,
                "mean_target_cycle_norm": 0.0}
    uniq_s, s_inv = torch.unique(s_tr, sorted=True, return_inverse=True)
    uniq_e, e_inv = torch.unique(e_tr, sorted=True, return_inverse=True)
    n_s, n_e = uniq_s.numel(), uniq_e.numel()
    uniq_edges = torch.unique((s_inv << 32) | e_inv, sorted=True)
    m_edges = uniq_edges.numel()
    parent = array.array("I", range(n_s + n_e))
    for si, ei in zip((uniq_edges >> 32).tolist(), (uniq_edges & 0xFFFFFFFF).tolist(), strict=True):
        ra, rb = _uf_find(parent, si), _uf_find(parent, n_s + ei)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    n_comp = sum(_uf_find(parent, i) == i for i in range(n_s + n_e))
    additive_dof = n_s + n_e - n_comp

    idx_s, ok_s = _searchsorted_eq(uniq_s, s_va)
    idx_e, ok_e = _searchsorted_eq(uniq_e, e_va)
    bk_pos = (ok_s & ok_e).nonzero(as_tuple=True)[0]
    seen_cnt = unseen_conn_cnt = 0
    if bk_pos.numel():
        sv, ev = idx_s[bk_pos], idx_e[bk_pos]
        _, is_seen = _searchsorted_eq(uniq_edges, (sv << 32) | ev)
        seen_cnt = int(is_seen.sum())
        for si, ei in zip(sv[~is_seen].tolist(), ev[~is_seen].tolist(), strict=True):
            if _uf_find(parent, si) == _uf_find(parent, n_s + ei):
                unseen_conn_cnt += 1
    n_va = float(s_va.numel())

    pair_pos: dict[int, list[int]] = {}
    step = max(1, math.ceil(s_tr.numel() / 200_000))
    for pos, si, ei in zip(range(0, s_tr.numel(), step), s_inv[::step].tolist(), e_inv[::step].tolist()):
        lst = pair_pos.setdefault((si << 32) | ei, [])
        if len(lst) < 64:
            lst.append(pos)
    e_to_s: dict[int, list[int]] = {}
    for edge in pair_pos:
        lst = e_to_s.setdefault(edge & 0xFFFFFFFF, [])
        if len(lst) < 32:
            lst.append(edge >> 32)
    seen_pairs: dict[tuple[int, int], int] = {}
    cycles: list[tuple[int, int, int, int]] = []
    for ei, s_list in e_to_s.items():
        for i in range(len(s_list)):
            for j in range(i + 1, len(s_list)):
                pair = (s_list[i], s_list[j]) if s_list[i] < s_list[j] else (s_list[j], s_list[i])
                prev_e = seen_pairs.get(pair)
                if prev_e is None:
                    seen_pairs[pair] = ei
                elif prev_e != ei:
                    cycles.append((*pair, prev_e, ei))
                    if len(cycles) >= max_cycles_sample:
                        break
            if len(cycles) >= max_cycles_sample:
                break
        if len(cycles) >= max_cycles_sample:
            break

    observed = (4, 5, 6, 7, 14, 15, 20)
    cols = [train_keys.bucket_columns.index(h) for h in observed]
    max_q_s_l1 = max_q_e_l1 = 0.0
    mixed_nonzero = 0
    cycle_norms: list[float] = []
    tr_targets = train_keys.targets.tolist()
    for s1, s2, e1, e2 in cycles:
        cks = ((s1 << 32) | e1, (s1 << 32) | e2, (s2 << 32) | e1, (s2 << 32) | e2)
        rows = train_keys.head_buckets[[pair_pos[k][0] for k in cks]][:, cols]
        max_q_s_l1 = max(max_q_s_l1, _cycle_l1(rows[:, :4]))
        max_q_e_l1 = max(max_q_e_l1, _cycle_l1(rows[:, 4:6]))
        mixed_nonzero += int(_cycle_l1(rows[:, 6:]) > 0)
        diff: dict[int, float] = {}
        for ck, sg in zip(cks, (1, -1, -1, 1), strict=True):
            ps = pair_pos[ck]
            w = sg / len(ps)
            for p_idx in ps:
                yt = tr_targets[p_idx]
                diff[yt] = diff.get(yt, 0.0) + w
        cycle_norms.append(math.sqrt(sum(v * v for v in diff.values())))
    return {
        "s_vertices": n_s, "e_vertices": n_e, "m_edges": m_edges, "components": n_comp,
        "additive_dof": additive_dof, "cycle_dof": m_edges - additive_dof,
        "val_seen_frac": seen_cnt / n_va, "val_unseen_connected_frac": unseen_conn_cnt / n_va,
        "val_disconnected_frac": (s_va.numel() - seen_cnt - unseen_conn_cnt) / n_va,
        "cycles_checked": len(cycles), "cycle_sample_limit": max_cycles_sample, "row_stride": step,
        "rows_per_corner_limit": 64, "neighbors_per_enclosure_limit": 32, "heads_observed": list(observed),
        "max_q_S_l1": max_q_s_l1, "max_q_E_l1": max_q_e_l1,
        "mixed_nonzero_cycle_frac": mixed_nonzero / len(cycles) if cycles else 0.0,
        "mean_target_cycle_norm": sum(cycle_norms) / len(cycle_norms) if cycle_norms else 0.0,
    }


def run_calibration_controls() -> CalibrationReceipt:
    """CE-1 (Identical-Zipf n=2), CE-4 (8-byte CL3 leak), CE-6 (4-corner cancellation)."""
    h_n2 = 1.5
    h2_34 = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    ref_mi_j = (h_n2 - h2_34) / h_n2
    ref_snr_j = 1.0 / (2.0 * h_n2 ** 2 - 1.0)
    ref_snr_mixed = 1.0 / (4.0 * h_n2 ** 2 - 1.0)
    k_b = torch.tensor([1] * 16 + [2] * 8, dtype=torch.int64)
    s_b = torch.tensor([0] * 8 + [1] * 8 + [0] * 4 + [1] * 4, dtype=torch.int64)
    j_b = torch.tensor([1] * 6 + [0] * 2 + [1] * 6 + [0] * 2 + [0] * 8, dtype=torch.int64)
    k_emp, j_emp, y_emp = k_b.repeat(2), j_b.repeat(2), (j_b ^ s_b).repeat(2)
    ks_emp = ((k_b << 8) | s_b).repeat(2)
    doc_emp = torch.arange(2, dtype=torch.int64).repeat_interleave(k_b.numel())
    a_y, _, snr_y, h_y_k = cross_draw_credit(k_emp, y_emp, doc_emp, 2)
    a_j, _, snr_j, h_j_k = cross_draw_credit(k_emp, j_emp, doc_emp, 2)
    _, _, snr_m, _ = cross_draw_credit(ks_emp, y_emp, doc_emp, 2)
    mi_y_emp, mi_j_emp = 1.0 - h_y_k, 1.0 - h_j_k
    ce1_passed = max(abs(mi_y_emp), abs(a_y), abs(snr_y), abs(mi_j_emp - ref_mi_j),
                     abs(snr_j - ref_snr_j), abs(snr_m - ref_snr_mixed)) < 1e-12

    ords = [bytes.fromhex(h) for h in ("00 00 03 00 01 01 01 01", "00 00 03 00 00 01 01 01", "00 00 02 00 00 01 01 01")]
    p3 = [o[4:7] for o in ords]
    s3 = [o[5:8] for o in ords]
    p3_leak, s3_leak = float(p3[0] != p3[1]), float(s3[0] != s3[1])
    ce4_passed = (p3 == [bytes.fromhex("01 01 01"), bytes.fromhex("00 01 01"), bytes.fromhex("00 01 01")]
                  and len(set(s3)) == 1 and s3[0] == bytes.fromhex("01 01 01") and p3_leak == 1.0 and s3_leak == 0.0)

    incidence = {
        str(sz): {
            fam: _cycle_l1((torch.tensor(vals, dtype=torch.int64)[:, None] % sz).expand(-1, width))
            for fam, width, vals in (("S", 12, (101, 101, 201, 201)), ("E", 8, (303, 403, 303, 403)), ("M", 4, (5001, 5002, 5003, 5004)))
        }
        for sz in (4, 65536)
    }
    ce6_passed = all(x["S"] == x["E"] == 0 and x["M"] > 0 for x in incidence.values())
    q = incidence["65536"]
    return CalibrationReceipt(
        ce1_passed, ce4_passed, ce6_passed, ce1_passed and ce4_passed and ce6_passed,
        {
            "ce1_identical_zipf": {
                "ref_mi_local_J_bits": ref_mi_j, "emp_mi_global_Y_bits": mi_y_emp, "emp_mi_local_J_bits": mi_j_emp,
                "emp_A_global_Y": a_y, "emp_A_local_J": a_j, "emp_snr_global_Y": snr_y, "emp_snr_local_J": snr_j,
                "ref_snr_local_J": ref_snr_j, "emp_snr_mixed_KS": snr_m, "ref_snr_mixed_KS": ref_snr_mixed, "passed": ce1_passed,
            },
            "ce4_cl3_endpoint_leak": {
                "prior3_1674": p3[0].hex(), "prior3_1998": p3[1].hex(), "prior3_1512": p3[2].hex(),
                "serial3_all": s3[0].hex(), "prior3_leak_bits": p3_leak, "serial3_leak_bits": s3_leak, "passed": ce4_passed,
            },
            "ce6_pregate_4corner_cancellation": {
                "by_capacity": incidence, "q_S_l1": q["S"], "q_E_l1": q["E"], "q_M_l1": q["M"], "passed": ce6_passed,
            },
        },
    )


def _replay_population(split: EvaluationSplit, vocab, twin) -> dict[str, Any]:
    """ExactView for the ID reader using sorted lexicographic adjacency."""
    scope_errors = inverse_errors = splits = comparisons = divergent = 0
    prompt_errors = prompt_splits = prompt_merges = repeats = varied = 0
    retied = changed = parity_errors = 0
    seen_views: dict[Any, tuple[Any, int, Any]] = {}
    seen_evidence: dict[Any, tuple[Any, int]] = {}
    prompt_counts: Counter[str] = Counter()
    witnesses: dict[str, Any] = {}
    prev_ids = prev_sc = None
    prev_ord = -1
    for d in sorted(split.docs, key=lambda d: _as_bytes(d.ids_u16)):
        id_bytes = _as_bytes(d.ids_u16)
        ids = _as_u16_t(id_bytes)
        scopes = _as_u16_t(d.scopes_u16)
        if prev_ids is not None:
            n = min(prev_ids.numel(), ids.numel())
            diffs = (prev_ids[:n] != ids[:n]).nonzero(as_tuple=True)[0]
            cut = int(diffs[0]) if diffs.numel() else n
            divergent += int(cut < n)
            shared = min(cut + 1, n)
            comparisons += shared
            mism = (scopes[:shared] != prev_sc[:shared]).nonzero(as_tuple=True)[0]
            if mism.numel():
                first = int(mism[0])
                splits += shared - first
                witnesses.setdefault("split", [prev_ord, d.ordinal, first, int(prev_sc[first]), int(scopes[first])])
        prev_ids, prev_sc, prev_ord = ids, scopes, d.ordinal
        reader = clodtok.id_transducer(vocab)
        for j, (tok, sc) in enumerate(zip(ids.tolist(), scopes.tolist(), strict=True)):
            if reader.current_scope_u16 != sc:
                scope_errors += 1
                witnesses.setdefault("scope", [d.ordinal, j, reader.current_scope_u16, sc])
            reader.push_id(tok)
        forest = reader.finish()
        wire = forest.wire
        if (not forest.strict_valid or bytes_sha256(wire) != split.wire_hashes[d.ordinal]
                or forest.replay_leaves() != wire or clodtok.encode_ids(forest, vocab) != id_bytes):
            inverse_errors += 1
            witnesses.setdefault("inverse", d.ordinal)
        if d.modality == "text" and (not forest.enclosures or len(forest.restore_bytes(0)) != d.raw_bytes):
            inverse_errors += 1
            witnesses.setdefault("text_length", d.ordinal)
        if twin is not None:
            other = clodtok.encode_ids(forest, twin)
            restored = clodtok.detokenize_ids(other, twin)
            if not restored.strict_valid or restored.wire != wire or len(other) != len(id_bytes):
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
            prompt_counts[d.modality] += 1
            ev = (id_bytes[:2 * d.prompt_tok_len], _as_bytes(d.scopes_u16)[:2 * d.prompt_tok_len])
            pr = clodtok.id_transducer(vocab)
            pr.push_ids(ev[0])
            prefix = pr.snapshot()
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
                view: Any = ("chat", prompt)
                ref_w, ref_cut = ccctok.encode_closure(ccctok.DeclaredClosure(b"CHAT", b"", (ccctok.ByteRoot(b"CHAT", b"", prompt), ccctok.ByteRoot(b"CHAT", b"", b"", requires=(0,)))))
                reference = ref_w[:ref_cut]
            else:
                meta = wire[root.meta_lo:root.meta_hi]
                sel_set = set(selected)
                keep_mask = [False] * len(forest.enclosures)
                keep_mask[0] = True
                for k_i in range(1, len(forest.enclosures)):
                    cur_p = k_i
                    while cur_p > 0 and forest.enclosures[cur_p].parent not in (0, 0xFFFFFFFF):
                        cur_p = forest.enclosures[cur_p].parent
                    if cur_p in sel_set:
                        keep_mask[k_i] = True
                stages_v = []
                for i in selected:
                    enc_i = forest.enclosures[i]
                    em = wire[enc_i.meta_lo:enc_i.meta_hi]
                    if enc_i.mark & ccctok.BIT_SUPPORT:
                        st, vl = forest.restore_enclosure_sparse(i)
                        stages_v.append((em, tuple(st), tuple(vl), b""))
                    else:
                        stages_v.append((em, (), (), forest.restore_bytes(i)))
                view = (meta, tuple(stages_v))
                reference = ccctok.beam(forest, keep_mask)[:-2]
            if prefix.wire != reference or tuple(clodtok.encode_to_ids_with_scopes(reference, vocab)) != ev:
                prompt_errors += 1
                first = next((j for j, (x, y) in enumerate(zip(prefix.wire, reference)) if x != y), min(len(prefix.wire), len(reference)))
                witnesses.setdefault("prompt", [d.ordinal, d.prompt_tok_len, first, prefix.wire[first:first + 4].hex(), reference[first:first + 4].hex()])
            repeats += int(view in seen_views)
            prior_ev, prior_id, prior_ids = seen_views.setdefault(view, (ev, d.ordinal, id_bytes[2 * d.prompt_tok_len:]))
            varied += int(prior_id != d.ordinal and prior_ids != id_bytes[2 * d.prompt_tok_len:])
            if ev != prior_ev:
                prompt_splits += 1
                witnesses.setdefault("prompt_split", [prior_id, d.ordinal, d.prompt_tok_len])
            prior_view, p_id = seen_evidence.setdefault(ev, (view, d.ordinal))
            if view != prior_view:
                prompt_merges += 1
                witnesses.setdefault("prompt_merge", [p_id, d.ordinal, d.prompt_tok_len])
    return dict(documents=len(split.docs), cuts=sum(len(_as_bytes(d.ids_u16)) // 2 for d in split.docs),
                scope_errors=scope_errors, inverse_errors=inverse_errors, shared_prefix_comparisons=comparisons,
                divergent_continuations=divergent, split_comparisons=splits, merges_by_projection=0,
                retied_leaves=retied, changed_spellings=changed, parity_errors=parity_errors,
                prompt_counts=dict(prompt_counts), prompt_repeats=repeats, varied_suffixes=varied,
                prompt_errors=prompt_errors, prompt_splits=prompt_splits, prompt_merges=prompt_merges,
                first_witnesses=witnesses)


def _compound_coverage(directory: Path, vocab_size: int | None = None) -> dict[str, Any]:
    """Enumerate every competing one/two-piece spelling in a published or fitted MinGram dictionary."""
    m_path = (directory / f"mingram-{vocab_size}.ccv") if (vocab_size is not None and (directory / f"mingram-{vocab_size}.ccv").is_file()) else (directory / "mingram.ccv")
    l_path = (directory / f"mingram-last-{vocab_size}.ccv") if (vocab_size is not None and (directory / f"mingram-last-{vocab_size}.ccv").is_file()) else (directory / "mingram-last.ccv")
    raw = m_path.read_bytes()
    last = l_path.read_bytes()
    vocab, twin = clodtok.vocab(raw), clodtok.vocab(last)
    method, words, scores = clodtok.unpack_ccv1(raw)
    exp_len = vocab_size if (vocab_size is not None and m_path.name != "mingram.ccv") else 1024
    if (method != 2 or twin.method != 1 or len(words) != exp_len or last[5:] != raw[5:]
            or max(map(len, words)) > 16):
        raise ValueError(f"MinGram pair domain or twin mismatch ({len(words)} vs {exp_len})")
    n_words = len(words)
    by_word = {w: i for i, w in enumerate(words)}
    lengths = [len(w) for w in words]
    rank = lambda pair: (scores[pair[0]] + scores[pair[1]], lengths[pair[0]])
    eng = clodtok.default_engine()
    compounds: dict[str, set[int]] = {k: set() for k in ("flat", "one_section", "two_stages")}
    errors: Counter[str] = Counter()
    examples: dict[str, Any] = {}
    comp = ties = coll = moved = 0
    row_step = 8
    for r0 in range(0, n_words, row_step):
        r1 = min(n_words, r0 + row_step)
        flat_buf = bytearray()
        flat_spans: list[tuple[int, int, int, int]] = []
        pair_meta: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = []
        wires_1: list[bytes] = []
        wires_2: list[bytes] = []
        for i in range(r0, r1):
            a = words[i]
            for j, b in enumerate(words):
                x = a + b
                if x in by_word:
                    best = trailing = (by_word[x],)
                    coll += int(i != 0 and j != 0)
                else:
                    paths = [(by_word[x[:k]], by_word[x[k:]]) for k in range(1, len(x)) if x[:k] in by_word and x[k:] in by_word]
                    comp += int(len(paths) > 1)
                    best, trailing = max(paths, key=rank), paths[0]
                    moved += int(best != (i, j))
                    if len(paths) > 1:
                        bs = rank(best)[0]
                        ties += int(sum(rank(p)[0] == bs for p in paths) > 1)
                flat_spans.append((len(flat_buf), len(x), 6, len(pair_meta)))
                flat_buf.extend(x)
                pair_meta.append((i, j, best, trailing))
                wires_1.append(ccctok.encode_closure(ccctok.DeclaredClosure(b"SECT", b"1", (ccctok.ByteRoot(b"", b"", x),)))[0])
                wires_2.append(ccctok.encode_closure(ccctok.DeclaredClosure(b"SECT", b"1", (ccctok.ByteRoot(b"", b"", a), ccctok.ByteRoot(b"", b"", b))))[0])
        fb_t = torch.frombuffer(flat_buf, dtype=torch.uint8)
        sp_t = torch.tensor(flat_spans, dtype=torch.int32)
        with eng._lock:
            got_ids, _, _ = eng.encode_spans_viterbi(fb_t, sp_t, None, vocab, rounds=1, count_only=True)
            ret_ids, _, _ = eng.encode_spans_viterbi(fb_t, sp_t, None, twin, rounds=1, count_only=True)
        got_l = (got_ids.view(torch.int16).to(torch.int64) & 0xFFFF).tolist()
        ret_l = (ret_ids.view(torch.int16).to(torch.int64) & 0xFFFF).tolist()
        gc = rc = 0
        for p_idx, (i, j, best, trailing) in enumerate(pair_meta):
            x_len = lengths[i] + lengths[j]
            g0, gb = gc, 0
            while gb < x_len and gc < len(got_l):
                gb += lengths[got_l[gc]]; gc += 1
            r0_c, rb = rc, 0
            while rb < x_len and rc < len(ret_l):
                rb += lengths[ret_l[rc]]; rc += 1
            got = tuple(got_l[g0:gc])
            retie = tuple(ret_l[r0_c:rc])
            compounds["flat"].update(k for k in got if k >= 256)
            if gb != x_len or rb != x_len or got != best or retie != trailing:
                errors["flat"] += 1
                examples.setdefault("flat", [i, j, best, got, trailing, retie])
        for route, w_list in (("one_section", wires_1), ("two_stages", wires_2)):
            w_ids_t, _, w_ib_t, _ = clodtok.encode_wires_batch_fused(w_list, vocab)
            w_ids_b = clodtok.tensor_bytes(w_ids_t)
            w_flat = memoryview(w_ids_b).cast("H")
            w_ib_l = w_ib_t.tolist()
            for p_idx, (i, j, best, _) in enumerate(pair_meta):
                wire = w_list[p_idx]
                forest = ccctok.detokenize(wire)
                i0, in_cnt = w_ib_l[p_idx][0], w_ib_l[p_idx][1]
                sub_flat = w_flat[i0:i0 + in_cnt]
                restored = ccctok.detokenize( b"".join(words[tid] for tid in sub_flat) )
                sections = (words[i] + words[j],) if route == "one_section" else (words[i], words[j])
                expected = best if lengths[i] and lengths[j] and len(sections) == 1 else tuple(k for k in (i, j) if lengths[k])
                actual: list[int] = []
                cursor = 0
                for sp in forest.spans:
                    if sp.kind not in ccctok.ROLE_NAMES:
                        continue
                    first, pos = cursor, sp.wire_lo
                    while pos < sp.wire_hi and cursor < len(sub_flat):
                        pos += lengths[sub_flat[cursor]]
                        cursor += 1
                    if pos != sp.wire_hi:
                        errors[route] += 1
                        examples.setdefault(route, [i, j, "crossing", pos, sp.wire_hi])
                    if sp.kind == ccctok.SPAN_VALUES_KIND:
                        actual.extend(sub_flat[first:cursor])
                compounds[route].update(k for k in actual if k >= 256)
                kids = [idx for idx, enc in enumerate(restored.enclosures) if enc.parent == 0]
                if (tuple(actual) != expected or cursor != len(sub_flat) or not restored.strict_valid
                        or restored.wire != wire or len(kids) != len(sections)
                        or any(restored.restore_bytes(kids[k]) != sections[k] for k in range(len(sections)))):
                    errors[route] += 1
                    examples.setdefault(route, [i, j, expected, actual])
    return dict(dictionary_sha256=bytes_sha256(raw), pairs_per_route=n_words ** 2,
                routes=list(compounds), compounds={k: len(v) for k, v in compounds.items()},
                competing=comp, score_ties=ties, collapsed=coll, moved=moved, errors=dict(errors), first_witnesses=examples)


def evaluate_vocab(
    vocab_name: str,
    vocab_dir: Path,
    *,
    curriculum: Path = DEFAULT_CURRICULUM_PATH,
    documents: int = 512,
    num_buckets: int = 65536,
    batch_tokens: int | None = None,
    n_bootstrap: int = 1000,
    calibration: CalibrationReceipt | None = None,
) -> dict[str, Any]:
    cal = calibration if calibration is not None else run_calibration_controls()
    loader = LiveCorpusLoader(curriculum=curriculum, vocab_name=vocab_name, vocab_dir=vocab_dir)
    identity = live_identity(loader)
    vocab = loader.vocab
    vocab_size = vocab.size
    meta = {**loader.provenance(), "vocab_size": vocab_size, "sources": list(loader.source_names), "splits": {}}
    bt = batch_tokens if batch_tokens is not None else 131072
    if not 0 < num_buckets < 2 ** 32 or bt <= 0 or n_bootstrap <= 0:
        raise ValueError("positive bucket, batch and resample counts required")
    twin = pairs = None
    is_legacy_vocab = vocab_dir.resolve() == DEFAULT_VOCAB_DIR.resolve()
    if vocab_name == "mingram":
        raw = loader.book.read_bytes()
        last = loader.book.with_name(f"mingram-last-{vocab_size}.ccv").read_bytes()
        twin = clodtok.vocab(last)
        if vocab.method != 2 or twin.method != 1 or raw[5:] != last[5:]:
            raise ValueError("MinGram twins must differ only in tie method")
        if is_legacy_vocab and (REPO_ROOT / "cmux-assets/main/closure-atlas/ccc/mingram.ccv").is_file():
            pairs = _compound_coverage(REPO_ROOT / "cmux-assets/main/closure-atlas/ccc")
        elif vocab_size <= 1024:
            pairs = _compound_coverage(vocab_dir, vocab_size)

    replay, populations, origin_groups = {}, {}, {}
    origins: dict[str, set[tuple[int, str]]] = {"train": set(), "val": set()}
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
    external = all(parent for grp in origins.values() for _, parent in grp)
    train_keys = extract_engram_keys(train_split, num_buckets)
    val_keys = extract_engram_keys(val_split, num_buckets)
    if min(torch.unique(k.doc_idx).numel() for k in (train_keys, val_keys)) < 2:
        raise ValueError("cross-origin credit needs multiple origins per split")
    val_raw_bytes = sum(d.raw_bytes for d in val_split.docs if len(_as_bytes(d.ids_u16)) >= 4)
    scale = val_keys.targets.numel() / val_raw_bytes
    base = torch.bincount(train_keys.targets, minlength=vocab_size).to(torch.float64) + 0.5
    base /= base.sum()
    pre_hash_freq, post_hash_heads, credit = [], [], []
    for h, tag in enumerate(HEAD_TAGS):
        address, bucket = val_keys.head_keys[:, h], val_keys.head_buckets[:, h]
        pre, post = compute_frequency_metrics(address), compute_frequency_metrics(bucket)
        cm = evaluate_family_credit(address, bucket, val_keys.targets, val_keys.doc_idx, vocab_size, scale, base, post.c2 - pre.c2)
        credit.append(dict(head=h, tag=tag, **cm._asdict()))
        pre_hash_freq.append(dict(head=h, tag=tag, **pre._asdict()))
        post_hash_heads.append(dict(head=h, tag=tag, **post._asdict()))
    reuse_starvation = compute_reuse_and_starvation(train_split, vocab_size, bt)
    entropy_and_gain = evaluate_five_arm_entropy_and_gain(train_keys, val_keys, val_split, vocab_size, n_bootstrap=n_bootstrap)
    bipartite = evaluate_bipartite_and_cycles(train_keys, val_keys)
    retention = [c["signal_retention"] for c in credit]
    min_retention = None if None in retention else min(retention)
    max_hash_loss_bpb = max(c["delta_l_hash_bits_per_raw_byte"] for c in credit)
    gates = {
        "calibration_all_passed": cal.all_passed,
        "source_targets": all(meta["splits"][s]["source_prediction_positions"].get(src, 0) > 0 for s in SPLITS for src in meta["sources"]),
        "zero_trigram_lt_1pct": all(k.trigram_opportunities > 0 and k.zero_trigram_share < 0.01 for k in (train_keys, val_keys)),
        "unused_vocab_ids_zero": reuse_starvation["unused_vocab_ids"] == 0,
        "external_origins_disjoint": not overlap if external else None,
        "retention_ge_85pct": min_retention >= 0.85 if min_retention is not None else None,
        "hash_merge_loss_le_0_05_bpb": max_hash_loss_bpb <= 0.05,
        "se_beats_s_and_e": entropy_and_gain["se_strictly_beats_s_and_e"],
        "interaction_gain_D_positive": None,
        "id_prefix_exact_view": all(r["divergent_continuations"] > 0 and not r["split_comparisons"] and not r["merges_by_projection"] and not r["scope_errors"] for r in replay.values()),
        "prompt_exact_view": all(sum(r["prompt_counts"].values()) == r["documents"] and not (r["prompt_errors"] or r["prompt_splits"] or r["prompt_merges"]) for k, r in replay.items() if k.startswith("chat_")),
        "repeated_prompt_views": True if all(r["varied_suffixes"] > 0 for k, r in replay.items() if k.startswith("chat_")) else None,
        "canonical_id_replay": all(not r["inverse_errors"] for r in replay.values()),
        "order3_pure_cancel": (bipartite["max_q_S_l1"] == bipartite["max_q_E_l1"] == 0 if bipartite["cycles_checked"] else None),
    }
    if pairs is not None:
        gates["mingram_count_parity"] = all(r["retied_leaves"] > 0 and not r["parity_errors"] for r in replay.values())
        if is_legacy_vocab:
            gates["published_pairs"] = (not pairs["errors"] and set(pairs["compounds"].values()) == {768}
                                        and pairs["competing"] == 9823 and pairs["score_ties"] == 18
                                        and pairs["collapsed"] == 782 and pairs["moved"] == 4921)
        else:
            gates["published_pairs"] = (
                not pairs["errors"]
                and min(pairs["compounds"].values()) >= int(0.95 * max(1, vocab_size - 256))
            )
    if live_identity(loader) != identity:
        raise ValueError("Live inputs changed during evaluation")
    return {
        "vocab_name": vocab_name, "schema_version": 3, "live_metadata": meta, "artifact_sha256": identity,
        "live_replay": replay, "published_pairs": pairs, "external_origins": external, "origin_groups": origin_groups,
        "baseline": "train next-ID marginal with 0.5 per ID",
        "credit_unit": "ordered position pairs from distinct origin groups",
        "address_unit": "native 64-bit cursor before table reduction",
        "overlap_count": len(overlap), "first_overlap": overlap[:1], "vocab_dir": str(vocab_dir),
        "vocab_size": vocab_size, "num_buckets_per_head": int(num_buckets), "head_allocation": "12S/8E/4M",
        "key_extraction": {
            "backend": train_keys.backend, "train_positions": train_keys.targets.numel(),
            "val_positions": val_keys.targets.numel(), "train_elapsed_sec": train_keys.elapsed_sec,
            "val_elapsed_sec": val_keys.elapsed_sec,
            "train_tok_per_sec": train_keys.targets.numel() / max(train_keys.elapsed_sec, 1e-9),
            "train_trigrams": train_keys.trigram_opportunities, "val_trigrams": val_keys.trigram_opportunities,
            "train_zero_trigram_share": train_keys.zero_trigram_share,
            "val_zero_trigram_share": val_keys.zero_trigram_share, "raw_bytes_inferred": False,
        },
        "calibration": cal.details, "frequency_before_table": pre_hash_freq,
        "frequency_post_hash_24_heads": post_hash_heads, "reuse_and_starvation": reuse_starvation,
        "credit_by_head": credit, "entropy_5arm_and_gain": entropy_and_gain, "bipartite_connectivity": bipartite,
        "summary_scalars": {
            "min_signal_retention": min_retention, "max_delta_l_hash_bpb": max_hash_loss_bpb,
            "s3_snr_per_example_post": credit[4]["snr_per_example_post"],
            "e3_snr_per_example_post": credit[14]["snr_per_example_post"],
        },
        "gates": gates,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Section D Engram credit, 5-arm entropy & bipartite evaluator")
    parser.add_argument("--curriculum", type=Path, default=DEFAULT_CURRICULUM_PATH)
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
    ce1, ce4, ce6 = cal.details["ce1_identical_zipf"], cal.details["ce4_cl3_endpoint_leak"], cal.details["ce6_pregate_4corner_cancellation"]
    print(f"[engram_credit_eval] Calibration: all_passed={cal.all_passed}\n"
          f"  CE-1 Zipf(n=2): global Y -> I={ce1['emp_mi_global_Y_bits']:.6f}, S_B/B={ce1['emp_snr_global_Y']:.6f} | "
          f"local J -> I={ce1['emp_mi_local_J_bits']:.6f}, S_B/B={ce1['emp_snr_local_J']:.6f} | mixed -> S_B/B={ce1['emp_snr_mixed_KS']:.6f}\n"
          f"  CE-4 CL3 leak:  prior3={ce4['prior3_leak_bits']:.1f} vs serial3={ce4['serial3_leak_bits']:.1f}\n"
          f"  CE-6 4-corner:  |q_S|={ce6['q_S_l1']}, |q_E|={ce6['q_E_l1']}, |q_M|={ce6['q_M_l1']}")
    if not cal.all_passed:
        raise SystemExit(1)
    if args.calibration_only:
        return
    vocabs = [v.strip() for v in args.vocabs.split(",") if v.strip()]
    if not vocabs:
        parser.error("at least one vocabulary is required")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for vocab in vocabs:
        report = evaluate_vocab(vocab, args.vocab_dir, curriculum=args.curriculum, documents=args.documents,
                                num_buckets=args.buckets, batch_tokens=args.batch_tokens,
                                n_bootstrap=args.bootstrap, calibration=cal)
        out_path = args.out_dir / f"engram_credit_{vocab}.json"
        write_json_atomic(out_path, report, indent=2)
        arms, rs, bp = report["entropy_5arm_and_gain"]["arms"], report["reuse_and_starvation"], report["bipartite_connectivity"]
        failed = [k for k, v in report["gates"].items() if v is False]
        pending = [k for k, v in report["gates"].items() if v is None]
        status = 1 if (failed or status == 1) else (2 if pending else status)
        print(f"[{vocab}] wrote {out_path} | keys={report['key_extraction']['train_tok_per_sec']:,.0f} tok/s | "
              f"reuse N_eff={rs['n_eff_median']:.2f} unused={rs['unused_vocab_ids']} | "
              f"bpb uni={arms['unigram']['bits_per_raw_byte']:.4f} S={arms['serial_S']['bits_per_raw_byte']:.4f} "
              f"E={arms['enclosure_E']['bits_per_raw_byte']:.4f} S+E={arms['interp_S_plus_E']['bits_per_raw_byte']:.4f} "
              f"S+E+M={arms['joint_S_plus_E_plus_M']['bits_per_raw_byte']:.4f} | failed={failed} pending={pending} | "
              f"|q_S|={bp['max_q_S_l1']} |q_E|={bp['max_q_E_l1']}")
    raise SystemExit(status)


if __name__ == "__main__":
    _main()
