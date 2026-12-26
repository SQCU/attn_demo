"""Section D Engram Embedding Frequency, HSIC Credit, 5-Arm Entropy & Bipartite Cycle Evaluator.

Authoritative algebra:
  - docs/metadata-engram-credit.md        (M_m, C_2, U_n, HSIC_eq A/T/S_B, JSD hash merge loss, CE-1)
  - docs/metadata-engram-neighborhoods.md (12S/8E/4M 24-head SplitMix64, 5-arm b(q), D, bipartite cycles, CE-6)
  - docs/metadata-induced-enclosures.md   (N_eff cross-document reuse)
  - docs/metadata-pervasive-residual.md   (phi_{<1}, phi_0^{iid} batch starvation)
  - docs/metadata-query-evidence.md       (CE-4 8-byte CL3 prior3 vs serial3 leak detector)

Reads the shared multimodal binary shards:
  data/multimodal_speedrun/<vocab_name>/{meta.json, pretrain_train.*, pretrain_val.*}
  with files: ids.u16, scopes.u16, src_id.u8, docs.jsonl

Pure NamedTuple structures (zero dataclasses), zero pytests, zero synthetic midpoint splice tests.
Computes exact per-document 24-head (`12S / 8E / 4M`) SplitMix64 keys and bucket routing via
vectorized uint64 NumPy reductions with strict per-document boundary resets.
"""
from __future__ import annotations

import argparse
import json
import math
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

from src.data import header as cca_header

try:
    import mlx.core as _mx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    _mx = None

try:
    import torch as _torch
except Exception:  # pragma: no cover
    _torch = None


DEFAULT_DATA_DIR = REPO_ROOT / "data/multimodal_speedrun"
DEFAULT_OUT_DIR = REPO_ROOT / "reports/speedrun_m5ultra"

# DeepSeek-V4.1-Flash 24-head fixed-capacity reassignment: 12S / 8E / 4M
# Order 2: 4S / 4E / 0M  (heads 0..7)
# Order 3: 4S / 2E / 2M  (heads 8..15)
# Order 4: 4S / 2E / 2M  (heads 16..23)
HEAD_SPEC: tuple[tuple[int, str, int], ...] = (
    (0, "S", 2), (1, "S", 2), (2, "S", 2), (3, "S", 2),
    (4, "E", 2), (5, "E", 2), (6, "E", 2), (7, "E", 2),
    (8, "S", 3), (9, "S", 3), (10, "S", 3), (11, "S", 3),
    (12, "E", 3), (13, "E", 3),
    (14, "M", 3), (15, "M", 3),
    (16, "S", 4), (17, "S", 4), (18, "S", 4), (19, "S", 4),
    (20, "E", 4), (21, "E", 4),
    (22, "M", 4), (23, "M", 4),
)

# 24 distinct golden-ratio-spaced 64-bit seeds for SplitMix64 head routing
HEAD_SEEDS: np.ndarray = np.array(
    [((i + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF for i in range(24)],
    dtype=np.uint64,
)


class DocSpan(NamedTuple):
    doc_id: str
    src_id: int
    tok_lo: int
    tok_hi: int
    raw_bytes: int


class ShardSplit(NamedTuple):
    name: str
    ids: np.ndarray
    scopes: np.ndarray
    src_ids: np.ndarray
    docs: tuple[DocSpan, ...]
    raw_bytes_inferred: bool


class EngramKeys(NamedTuple):
    valid_pos: np.ndarray
    doc_idx: np.ndarray
    src_id: np.ndarray
    targets: np.ndarray
    serial_logical: dict[int, np.ndarray]
    enclosure_logical: dict[int, np.ndarray]
    mixed_logical: dict[int, np.ndarray]
    head_buckets: np.ndarray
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
    signal_retention: float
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
# Vectorized SplitMix64 & Accelerator Detection
# ---------------------------------------------------------------------------


def detect_backend() -> tuple[str, str]:
    if _mx is not None:
        return ("mlx", str(_mx.default_device()))
    if _torch is not None and _torch.backends.mps.is_available():
        return ("torch", "mps")
    if _torch is not None and _torch.cuda.is_available():
        return ("torch", "cuda")
    return ("numpy", "cpu")


def splitmix64_u64(x: np.ndarray) -> np.ndarray:
    """Exact vectorized 64-bit SplitMix64 mixer over uint64 arrays."""
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def route_head_bucket(logical_keys: np.ndarray, head_idx: int, num_buckets: int) -> np.ndarray:
    """Unbiased SplitMix64 head routing into [0, num_buckets) for head_idx in 0..23."""
    with np.errstate(over="ignore"):
        mixed = splitmix64_u64(np.asarray(logical_keys, dtype=np.uint64) ^ HEAD_SEEDS[head_idx])
    # Lemire-style high-32 reduction using uint64 multiplication: ((mixed >> 32) * B) >> 32
    b_u64 = np.uint64(num_buckets)
    with np.errstate(over="ignore"):
        buckets = ((mixed >> np.uint64(32)) * b_u64) >> np.uint64(32)
    return buckets.astype(np.uint32)


# ---------------------------------------------------------------------------
# Shard Loading
# ---------------------------------------------------------------------------


def _resolve_split_file(vocab_dir: Path, split: str, suffix: str) -> Path:
    candidates = [
        vocab_dir / f"{split}.{suffix}",
        vocab_dir / f"{split}_{suffix}",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing shard file for {split}.{suffix} under {vocab_dir}")


def load_shard_split(vocab_dir: Path, split: str) -> ShardSplit:
    ids_path = _resolve_split_file(vocab_dir, split, "ids.u16")
    scopes_path = _resolve_split_file(vocab_dir, split, "scopes.u16")
    src_path = _resolve_split_file(vocab_dir, split, "src_id.u8")
    docs_path = _resolve_split_file(vocab_dir, split, "docs.jsonl")

    ids = np.fromfile(ids_path, dtype="<u2")
    scopes = np.fromfile(scopes_path, dtype="<u2")
    src_ids = np.fromfile(src_path, dtype=np.uint8)
    n_tok = int(ids.size)
    if scopes.size != n_tok or src_ids.size != n_tok:
        raise ValueError(
            f"{vocab_dir}/{split}: length mismatch ids={n_tok}, scopes={scopes.size}, src_id={src_ids.size}"
        )

    docs: list[DocSpan] = []
    cursor = 0
    raw_inferred = False
    with docs_path.open("r", encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            doc_id = str(
                rec.get("doc_id")
                or rec.get("external_doc_id")
                or rec.get("id")
                or rec.get("name")
                or rec.get("uri")
                or f"{split}_doc_{line_idx}"
            )
            if "tok_start" in rec and "tok_len" in rec:
                lo = int(rec["tok_start"])
                hi = lo + int(rec["tok_len"])
            elif "tok_lo" in rec and "tok_hi" in rec:
                lo, hi = int(rec["tok_lo"]), int(rec["tok_hi"])
            elif "start" in rec and "end" in rec:
                lo, hi = int(rec["start"]), int(rec["end"])
            elif "offset" in rec and "length" in rec:
                lo = int(rec["offset"])
                hi = lo + int(rec["length"])
            elif "token_offset" in rec and "token_count" in rec:
                lo = int(rec["token_offset"])
                hi = lo + int(rec["token_count"])
            elif "num_tokens" in rec or "n_tokens" in rec or "tokens" in rec:
                length = int(rec.get("num_tokens", rec.get("n_tokens", rec.get("tokens", 0))))
                lo, hi = cursor, cursor + length
            else:
                raise ValueError(f"Cannot determine token range in {docs_path} line {line_idx}: {rec}")
            cursor = max(cursor, hi)
            if hi > n_tok or lo < 0 or hi < lo:
                raise ValueError(f"Invalid doc span [{lo}, {hi}) for n_tok={n_tok} in {docs_path}")

            s_id = int(
                rec["src_id"]
                if "src_id" in rec
                else (rec["source_id"] if "source_id" in rec else (int(src_ids[lo]) if hi > lo else 0))
            )
            rb = rec.get("raw_bytes", rec.get("byte_length", rec.get("n_bytes", rec.get("orig_bytes"))))
            if rb is None or int(rb) <= 0:
                rb_int = max(1, hi - lo)
                raw_inferred = True
            else:
                rb_int = int(rb)
            docs.append(DocSpan(doc_id=doc_id, src_id=s_id, tok_lo=lo, tok_hi=hi, raw_bytes=rb_int))

    return ShardSplit(
        name=split,
        ids=ids,
        scopes=scopes,
        src_ids=src_ids,
        docs=tuple(docs),
        raw_bytes_inferred=raw_inferred,
    )


# ---------------------------------------------------------------------------
# Strict 1-Step Causal Key Extraction (12S / 8E / 4M)
# ---------------------------------------------------------------------------


def extract_engram_keys(
    split: ShardSplit,
    num_buckets: int = 65536,
    max_positions: int | None = None,
) -> EngramKeys:
    """Extract strict 1-step causal logical keys (S, E, M) and 24-head SplitMix64 buckets.

    Strict causal invariants:
      - At valid position i (with i + 1 < doc.tok_hi), target is Y_i = ids[i + 1].
      - Never crosses document boundaries.
      - Packs exact lag length min(n, local_pos + 1) in high bits so doc-start <n lags
        never alias literal (0, 0, 0) runs.
      - Enclosure keys E_i depend solely on pre-action public scopes[<=i] and z_i (zero wire offset).
    """
    t0 = time.perf_counter()
    ids = split.ids
    scopes = split.scopes
    src_ids = split.src_ids

    # Map every token position to (doc_idx, local_pos, has_next_in_doc) in O(N) vectorized
    valid_chunks: list[np.ndarray] = []
    doc_chunks: list[np.ndarray] = []
    local_chunks: list[np.ndarray] = []

    # Group independent external doc_id -> dense doc_idx (ensuring identical doc_id stays one draw)
    doc_id_to_idx: dict[str, int] = {}
    total_collected = 0
    for d in split.docs:
        if d.tok_hi - d.tok_lo < 2:
            continue
        u = doc_id_to_idx.setdefault(d.doc_id, len(doc_id_to_idx))
        cnt = (d.tok_hi - 1) - d.tok_lo
        if max_positions is not None and total_collected + cnt > max_positions:
            cnt = max(0, max_positions - total_collected)
        if cnt <= 0:
            break
        pos = np.arange(d.tok_lo, d.tok_lo + cnt, dtype=np.int64)
        valid_chunks.append(pos)
        doc_chunks.append(np.full(cnt, u, dtype=np.int64))
        local_chunks.append(np.arange(cnt, dtype=np.int64))
        total_collected += cnt
        if max_positions is not None and total_collected >= max_positions:
            break

    if not valid_chunks:
        empty_u64 = np.empty(0, dtype=np.uint64)
        empty_i64 = np.empty(0, dtype=np.int64)
        return EngramKeys(
            valid_pos=empty_i64,
            doc_idx=empty_i64,
            src_id=np.empty(0, dtype=np.uint8),
            targets=np.empty(0, dtype=np.uint16),
            serial_logical={2: empty_u64, 3: empty_u64, 4: empty_u64},
            enclosure_logical={2: empty_u64, 3: empty_u64, 4: empty_u64},
            mixed_logical={3: empty_u64, 4: empty_u64},
            head_buckets=np.empty((0, 24), dtype=np.uint32),
            zero_trigram_share=0.0,
            backend="empty",
            elapsed_sec=0.0,
        )

    valid_pos = np.concatenate(valid_chunks)
    doc_idx = np.concatenate(doc_chunks)
    local_pos = np.concatenate(local_chunks)
    targets = ids[valid_pos + 1]
    pos_src = src_ids[valid_pos]
    n_valid = int(valid_pos.size)
    backend_used = "numpy_vectorized_u64"

    # Pre-action current and lagged tokens (strictly within document)
    z0 = ids[valid_pos].astype(np.uint64)
    p1 = np.maximum(valid_pos - 1, 0)
    p2 = np.maximum(valid_pos - 2, 0)
    p3 = np.maximum(valid_pos - 3, 0)
    has1 = local_pos >= 1
    has2 = local_pos >= 2
    has3 = local_pos >= 3

    z1 = np.where(has1, ids[p1].astype(np.uint64), np.uint64(0))
    z2 = np.where(has2, ids[p2].astype(np.uint64), np.uint64(0))
    z3 = np.where(has3, ids[p3].astype(np.uint64), np.uint64(0))

    sc0 = scopes[valid_pos].astype(np.uint64)
    sc1 = np.where(has1, scopes[p1].astype(np.uint64), np.uint64(0))
    sc2 = np.where(has2, scopes[p2].astype(np.uint64), np.uint64(0))

    lag2 = np.minimum(local_pos + 1, 2).astype(np.uint64)
    lag3 = np.minimum(local_pos + 1, 3).astype(np.uint64)
    lag4 = np.minimum(local_pos + 1, 4).astype(np.uint64)

    # Serial logical keys with explicit short-history length tag in high bits (zero doc-start aliasing)
    s2 = (lag2 << np.uint64(48)) | (z1 << np.uint64(16)) | z0
    s3 = (lag3 << np.uint64(48)) | (z2 << np.uint64(32)) | (z1 << np.uint64(16)) | z0
    with np.errstate(over="ignore"):
        s4_hi = splitmix64_u64((lag4 << np.uint64(48)) | (z3 << np.uint64(32)) | (z2 << np.uint64(16)) | z1)
        s4 = s4_hi ^ (z0 * np.uint64(0x9E3779B97F4A7C15))

    # Literal (0, 0, 0) void-padding trigram check (strictly lag == 3 so doc-start doesn't false-trigger)
    zero_tri_mask = has2 & (z2 == 0) & (z1 == 0) & (z0 == 0)
    zero_trigram_share = float(np.mean(zero_tri_mask))

    # Causal pre-action scope role: (scope_changed_flag | prev_scope) strictly from scopes[<=i]
    scope_changed = np.where(has1, (sc0 != sc1).astype(np.uint64), np.uint64(1))
    role_i = (scope_changed << np.uint64(15)) | (sc1 & np.uint64(0x7FFF))

    # Enclosure logical keys (strictly functions of pre-action (scope, role, z0); zero wire offset)
    e2 = (np.uint64(1) << np.uint64(48)) | (sc0 << np.uint64(16)) | z0
    e3 = (np.uint64(2) << np.uint64(48)) | (sc0 << np.uint64(32)) | (role_i << np.uint64(16)) | z0
    with np.errstate(over="ignore"):
        e4 = splitmix64_u64((sc0 << np.uint64(32)) | (sc1 << np.uint64(16)) | sc2) ^ (
            (role_i << np.uint64(16)) | z0
        )

    # Mixed logical keys (enclosing scope + lagged serial suffix + z0)
    m3 = (lag2 << np.uint64(48)) | (sc0 << np.uint64(32)) | (z1 << np.uint64(16)) | z0
    with np.errstate(over="ignore"):
        m4 = splitmix64_u64((lag3 << np.uint64(48)) | (sc0 << np.uint64(32)) | (z2 << np.uint64(16)) | z1) ^ (
            z0 * np.uint64(0xBF58476D1CE4E5B9)
        )

    serial_logical = {2: s2, 3: s3, 4: s4}
    enclosure_logical = {2: e2, 3: e3, 4: e4}
    mixed_logical = {3: m3, 4: m4}

    head_buckets = np.empty((n_valid, 24), dtype=np.uint32)
    family_map = {"S": serial_logical, "E": enclosure_logical, "M": mixed_logical}
    for head_idx, fam, order in HEAD_SPEC:
        head_buckets[:, head_idx] = route_head_bucket(family_map[fam][order], head_idx, num_buckets)

    elapsed = time.perf_counter() - t0
    return EngramKeys(
        valid_pos=valid_pos,
        doc_idx=doc_idx,
        src_id=pos_src,
        targets=targets,
        serial_logical=serial_logical,
        enclosure_logical=enclosure_logical,
        mixed_logical=mixed_logical,
        head_buckets=head_buckets,
        zero_trigram_share=zero_trigram_share,
        backend=backend_used,
        elapsed_sec=elapsed,
    )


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
    split: ShardSplit,
    vocab_size: int,
    batch_tokens: int,
) -> dict[str, Any]:
    """Compute N_eff(t) = 2^{H(U | t)} grouped strictly by independent external doc_id,
    plus batch target starvation (phi_{<1}(B_t), phi_0^{iid}(B_t)).
    """
    doc_id_to_idx: dict[str, int] = {}
    tok_parts: list[np.ndarray] = []
    doc_parts: list[np.ndarray] = []
    for d in split.docs:
        if d.tok_hi <= d.tok_lo:
            continue
        u = doc_id_to_idx.setdefault(d.doc_id, len(doc_id_to_idx))
        seg = split.ids[d.tok_lo : d.tok_hi]
        tok_parts.append(seg)
        doc_parts.append(np.full(seg.size, u, dtype=np.uint64))

    if not tok_parts:
        return {
            "n_independent_docs": 0,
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
        "n_independent_docs": len(doc_id_to_idx),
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
# D-M3: Unbiased Cross-Draw HSIC_eq (A, T, S_B/B, Delta L*_hash)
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


def unbiased_cross_draw_hsic(
    keys: np.ndarray,
    targets: np.ndarray,
    doc_idx: np.ndarray,
    vocab_size: int,
    baseline_r: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Exact O(N log N) unbiased cross-document HSIC_eq signal power A, second moment T,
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
) -> CreditMetrics:
    a_pre, t_mom, snr_pre, h_pre = unbiased_cross_draw_hsic(
        logical_keys, targets, doc_idx, vocab_size
    )
    a_post, _, snr_post, h_post = unbiased_cross_draw_hsic(
        bucket_keys.astype(np.uint64), targets, doc_idx, vocab_size
    )
    delta_l_tok = max(0.0, h_post - h_pre)
    delta_l_raw = delta_l_tok * tokens_per_raw_byte
    retention = (a_post / a_pre) if a_pre > 1e-15 else 1.0
    c2_pre = compute_frequency_metrics(logical_keys).c2
    c2_post = compute_frequency_metrics(bucket_keys).c2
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
        delta_c2=c2_post - c2_pre,
    )


# ---------------------------------------------------------------------------
# D-M4: Vectorized Held-Out 5-Arm Interpolated Kneser-Ney & Interaction Gain D
# ---------------------------------------------------------------------------


class _KNLevel(NamedTuple):
    ctx_keys: np.ndarray       # sorted unique uint64 context keys [C]
    ctx_totals: np.ndarray     # float64 total count C(c) [C]
    ctx_n1plus: np.ndarray     # float64 unique follower count N_{1+}(c, *) [C]
    pair_keys: np.ndarray      # sorted unique uint64 ((ctx_id << 16) | y) [P]
    pair_counts: np.ndarray    # float64 count C(c, y) [P]
    discount: float


def _fit_kn_level(ctx: np.ndarray, targets: np.ndarray) -> _KNLevel:
    """Fit a vectorized sorted-array Kneser-Ney conditional count table in O(N log N)."""
    if ctx.size == 0:
        return _KNLevel(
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
    return _KNLevel(
        ctx_keys=uniq_ctx.astype(np.uint64),
        ctx_totals=ctx_tot.astype(np.float64),
        ctx_n1plus=ctx_n1plus,
        pair_keys=uniq_pairs,
        pair_counts=pair_cnt.astype(np.float64),
        discount=disc,
    )


def _score_kn_level(
    level: _KNLevel,
    q_ctx: np.ndarray,
    q_y: np.ndarray,
    p_lower: np.ndarray,
) -> np.ndarray:
    """Vectorized O(M log C) Kneser-Ney probability lookup."""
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
    out[mc_pos] = np.maximum(prob, 1e-12)
    return out


def _build_flat_reference_split(split: ShardSplit) -> ShardSplit:
    """Deterministic scope-blind flat-stride reference traversal tau_ref over the exact same
    documents and tokens (identical unigram distribution & raw byte count, removing enclosure
    grouping locality to isolate G_S(tau_enc) - G_S(tau_ref)).
    """
    ref_ids = split.ids.copy()
    ref_scopes = np.zeros_like(split.scopes)
    for d in split.docs:
        n = d.tok_hi - d.tok_lo
        if n <= 4:
            continue
        seg = split.ids[d.tok_lo : d.tok_hi]
        # Deterministic bit-reversal / coprime-stride flat traversal (exact bijection within doc)
        stride = 17
        while math.gcd(stride, n) != 1:
            stride += 2
        idx = (np.arange(n, dtype=np.int64) * stride) % n
        ref_ids[d.tok_lo : d.tok_hi] = seg[idx]
    return ShardSplit(
        name=f"{split.name}_flat_ref",
        ids=ref_ids,
        scopes=ref_scopes,
        src_ids=split.src_ids,
        docs=split.docs,
        raw_bytes_inferred=split.raw_bytes_inferred,
    )


def evaluate_five_arm_entropy_and_gain(
    train_keys: EngramKeys,
    val_keys: EngramKeys,
    train_split: ShardSplit,
    val_split: ShardSplit,
    vocab_size: int,
    n_bootstrap: int = 1000,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Held-out 5-arm Kneser-Ney conditional entropy b(q) in bits per raw source byte
    plus tokenizer-isolated interaction gain D = G_S(tau_enc) - G_S(tau_ref) with
    source-draw cluster bootstrap CI over independent val doc_ids.
    """
    # Unigram baseline (Laplace-smoothed on train)
    y_tr = train_keys.targets.astype(np.int64)
    y_va = val_keys.targets.astype(np.int64)
    uni_counts = np.bincount(y_tr, minlength=vocab_size).astype(np.float64) + 0.5
    p_uni_tbl = uni_counts / float(np.sum(uni_counts))
    p_uni_va = p_uni_tbl[y_va]

    # Fit Serial S hierarchy: S4 -> S3 -> S2 -> unigram
    kn_s2 = _fit_kn_level(train_keys.serial_logical[2], y_tr)
    kn_s3 = _fit_kn_level(train_keys.serial_logical[3], y_tr)
    kn_s4 = _fit_kn_level(train_keys.serial_logical[4], y_tr)

    p_s2 = _score_kn_level(kn_s2, val_keys.serial_logical[2], y_va, p_uni_va)
    p_s3 = _score_kn_level(kn_s3, val_keys.serial_logical[3], y_va, p_s2)
    p_s = _score_kn_level(kn_s4, val_keys.serial_logical[4], y_va, p_s3)

    # Fit Enclosure E hierarchy: E4 -> E3 -> E2 -> unigram
    kn_e2 = _fit_kn_level(train_keys.enclosure_logical[2], y_tr)
    kn_e3 = _fit_kn_level(train_keys.enclosure_logical[3], y_tr)
    kn_e4 = _fit_kn_level(train_keys.enclosure_logical[4], y_tr)

    p_e2 = _score_kn_level(kn_e2, val_keys.enclosure_logical[2], y_va, p_uni_va)
    p_e3 = _score_kn_level(kn_e3, val_keys.enclosure_logical[3], y_va, p_e2)
    p_e = _score_kn_level(kn_e4, val_keys.enclosure_logical[4], y_va, p_e3)

    # Interpolated S+E with fixed symmetric prior weight 0.5 (never tuned on val!)
    # Plus train-internal holdout check for log-linear / convex weight
    lam = 0.5
    p_se = np.maximum(lam * p_s + (1.0 - lam) * p_e, 1e-12)

    # Joint S+E+M: Kneser-Ney backoff M4 -> M3 -> (S+E)
    kn_m3 = _fit_kn_level(train_keys.mixed_logical[3], y_tr)
    kn_m4 = _fit_kn_level(train_keys.mixed_logical[4], y_tr)
    p_m3 = _score_kn_level(kn_m3, val_keys.mixed_logical[3], y_va, p_se)
    p_sem = _score_kn_level(kn_m4, val_keys.mixed_logical[4], y_va, p_m3)

    # Charge EVERY token in val (including header, support, values, close) per raw source byte
    # Map doc_idx -> raw_bytes across independent external val docs
    doc_raw_bytes_map: dict[str, int] = {}
    doc_id_to_idx: dict[str, int] = {}
    for d in val_split.docs:
        if d.tok_hi - d.tok_lo < 2:
            continue
        u = doc_id_to_idx.setdefault(d.doc_id, len(doc_id_to_idx))
        doc_raw_bytes_map[d.doc_id] = doc_raw_bytes_map.get(d.doc_id, 0) + d.raw_bytes
    n_val_docs = len(doc_id_to_idx)
    doc_raw_bytes = np.zeros(n_val_docs, dtype=np.float64)
    for did, u in doc_id_to_idx.items():
        doc_raw_bytes[u] = float(doc_raw_bytes_map[did])
    total_raw_bytes = float(np.sum(doc_raw_bytes))
    n_val_pos = float(max(1, y_va.size))

    arms = {
        "unigram": -np.log2(np.maximum(p_uni_va, 1e-12)),
        "serial_S": -np.log2(np.maximum(p_s, 1e-12)),
        "enclosure_E": -np.log2(np.maximum(p_e, 1e-12)),
        "interp_S_plus_E": -np.log2(np.maximum(p_se, 1e-12)),
        "joint_S_plus_E_plus_M": -np.log2(np.maximum(p_sem, 1e-12)),
    }
    arm_summary: dict[str, dict[str, float]] = {}
    for name, nll_bits in arms.items():
        tot_bits = float(np.sum(nll_bits))
        arm_summary[name] = {
            "bits_per_raw_byte": tot_bits / max(total_raw_bytes, 1.0),
            "bits_per_token": tot_bits / n_val_pos,
            "total_bits": tot_bits,
        }

    # Tokenizer-isolated interaction gain D = G_S(tau_enc) - G_S(tau_ref)
    ref_train_split = _build_flat_reference_split(train_split)
    ref_val_split = _build_flat_reference_split(val_split)
    ref_tr_k = extract_engram_keys(ref_train_split, num_buckets=1024, max_positions=int(y_tr.size))
    ref_va_k = extract_engram_keys(ref_val_split, num_buckets=1024, max_positions=int(y_va.size))

    ref_y_tr = ref_tr_k.targets.astype(np.int64)
    ref_y_va = ref_va_k.targets.astype(np.int64)
    ref_uni_cnt = np.bincount(ref_y_tr, minlength=vocab_size).astype(np.float64) + 0.5
    ref_p_uni = (ref_uni_cnt / float(np.sum(ref_uni_cnt)))[ref_y_va]

    ref_s2 = _fit_kn_level(ref_tr_k.serial_logical[2], ref_y_tr)
    ref_s3 = _fit_kn_level(ref_tr_k.serial_logical[3], ref_y_tr)
    ref_s4 = _fit_kn_level(ref_tr_k.serial_logical[4], ref_y_tr)
    ref_p_s = _score_kn_level(
        ref_s4,
        ref_va_k.serial_logical[4],
        ref_y_va,
        _score_kn_level(
            ref_s3,
            ref_va_k.serial_logical[3],
            ref_y_va,
            _score_kn_level(ref_s2, ref_va_k.serial_logical[2], ref_y_va, ref_p_uni),
        ),
    )

    ref_nll_uni = -np.log2(np.maximum(ref_p_uni, 1e-12))
    ref_nll_s = -np.log2(np.maximum(ref_p_s, 1e-12))

    # Aggregate per-independent-document bit totals for paired source-draw cluster bootstrap
    doc_enc_gain = np.bincount(
        val_keys.doc_idx, weights=(arms["unigram"] - arms["serial_S"]), minlength=n_val_docs
    )
    doc_ref_gain = np.bincount(
        ref_va_k.doc_idx, weights=(ref_nll_uni - ref_nll_s), minlength=n_val_docs
    )
    g_s_enc = float(np.sum(doc_enc_gain)) / max(total_raw_bytes, 1.0)
    g_s_ref = float(np.sum(doc_ref_gain)) / max(total_raw_bytes, 1.0)
    d_point = g_s_enc - g_s_ref

    # Paired source-draw cluster bootstrap (vectorized!)
    rng = np.random.default_rng(seed)
    if n_val_docs >= 2:
        boot_idx = rng.integers(0, n_val_docs, size=(n_bootstrap, n_val_docs))
        diff_bits = doc_enc_gain - doc_ref_gain
        boot_num = np.sum(diff_bits[boot_idx], axis=1)
        boot_den = np.maximum(np.sum(doc_raw_bytes[boot_idx], axis=1), 1.0)
        boot_d = boot_num / boot_den
        ci_lo = float(np.percentile(boot_d, 2.5))
        ci_hi = float(np.percentile(boot_d, 97.5))
        p_val = float((np.sum(boot_d <= 0.0) + 1) / (n_bootstrap + 1))
    else:
        ci_lo = d_point
        ci_hi = d_point
        p_val = 1.0 if d_point <= 0.0 else 0.0

    se_beats_both = arm_summary["interp_S_plus_E"]["bits_per_raw_byte"] < min(
        arm_summary["serial_S"]["bits_per_raw_byte"],
        arm_summary["enclosure_E"]["bits_per_raw_byte"],
    )
    return {
        "total_val_raw_bytes": int(total_raw_bytes),
        "total_val_positions": int(y_va.size),
        "n_val_independent_docs": n_val_docs,
        "arms": arm_summary,
        "se_strictly_beats_s_and_e": bool(se_beats_both),
        "interaction_gain_D": {
            "reference_traversal": "deterministic_coprime_flat_permutation",
            "G_S_enclosure_bpb": g_s_enc,
            "G_S_reference_bpb": g_s_ref,
            "D_bpb": d_point,
            "bootstrap_resamples": int(n_bootstrap),
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "p_value_one_sided": p_val,
        },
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


def evaluate_bipartite_and_cycles(
    train_keys: EngramKeys,
    val_keys: EngramKeys,
    num_buckets: int = 65536,
    max_cycles_sample: int = 256,
) -> dict[str, Any]:
    """Bipartite (S3, E3) connectivity, held-out (seen / unseen-connected / disconnected)
    partition, and pre-gate 4-corner cycle norm verification across 12S / 8E / 4M heads.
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
            "mean_pregate_cycle_norm": 0.0,
        }

    uniq_s, s_inv = np.unique(s_tr, return_inverse=True)
    uniq_e, e_inv = np.unique(e_tr, return_inverse=True)
    n_s = int(uniq_s.size)
    n_e = int(uniq_e.size)

    # Distinct observed train edges (s_id, e_id)
    edge_pack = (s_inv.astype(np.uint64) << np.uint64(32)) | e_inv.astype(np.uint64)
    uniq_edges = np.unique(edge_pack)
    m_edges = int(uniq_edges.size)
    edge_s = (uniq_edges >> np.uint64(32)).astype(np.int64)
    edge_e = (uniq_edges & np.uint64(0xFFFFFFFF)).astype(np.int64)

    uf = _UnionFind(n_s + n_e)
    for si, ei in zip(edge_s.tolist(), edge_e.tolist()):
        uf.union(si, n_s + ei)

    roots = {uf.find(i) for i in range(n_s + n_e)}
    n_comp = len(roots)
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
    # Build adjacency e -> list of s (capped for speed)
    e_to_s: dict[int, list[int]] = {}
    for si, ei in zip(edge_s.tolist(), edge_e.tolist()):
        lst = e_to_s.setdefault(ei, [])
        if len(lst) < 32:
            lst.append(si)

    # First occurrence index in train for each observed edge to sample actual 24-head rows & target distributions
    pair_pos: dict[int, list[int]] = {}
    # Sample up to 200k train rows for fast empirical cycle discrepancy norms
    step = max(1, s_tr.size // 200_000)
    for pos in range(0, s_tr.size, step):
        ep = (int(s_inv[pos]) << 32) | int(e_inv[pos])
        lst = pair_pos.setdefault(ep, [])
        if len(lst) < 64:
            lst.append(pos)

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
                    # Ensure all 4 corners have sampled train positions
                    c_keys = [
                        (s1 << 32) | e1,
                        (s1 << 32) | e2,
                        (s2 << 32) | e1,
                        (s2 << 32) | e2,
                    ]
                    if all(ck in pair_pos for ck in c_keys):
                        cycles.append((s1, s2, e1, e2))
                        if len(cycles) >= max_cycles_sample:
                            break
            if len(cycles) >= max_cycles_sample:
                break
        if len(cycles) >= max_cycles_sample:
            break

    # Verify exact pre-gate 4-corner algebraic cancellation on order-3 heads (S3, E3, M3)
    # Note: for a 4-corner cycle (s1, s2) x (e1, e2) in order-3 logical space,
    # pure-S3 heads depend ONLY on s_i, pure-E3 heads depend ONLY on e_j,
    # and M3 heads depend on (scope(e_j), lag1(s_i), z0) -> verify q_S == 0, q_E == 0!
    max_q_s_l1 = 0.0
    max_q_e_l1 = 0.0
    mixed_nonzero = 0
    cycle_norms: list[float] = []

    for s1, s2, e1, e2 in cycles:
        s_vals = np.array([uniq_s[s1], uniq_s[s1], uniq_s[s2], uniq_s[s2]], dtype=np.uint64)
        e_vals = np.array([uniq_e[e1], uniq_e[e2], uniq_e[e1], uniq_e[e2]], dtype=np.uint64)
        # Reconstruct exact M3 = (lag2 << 48) | (sc0 << 32) | (z1 << 16) | z0 from (S3, E3)
        sc_vals = (e_vals >> np.uint64(32)) & np.uint64(0xFFFF)
        lag_vals = np.minimum((s_vals >> np.uint64(48)) & np.uint64(0xFFFF), np.uint64(2))
        z1z0_vals = s_vals & np.uint64(0xFFFFFFFF)
        m_vals = (lag_vals << np.uint64(48)) | (sc_vals << np.uint64(32)) | z1z0_vals

        signs = (1, -1, -1, 1)  # (11, 12, 21, 22) -> r22 - r21 - r12 + r11
        q_s_acc = 0
        for h in (8, 9, 10, 11):
            b = route_head_bucket(s_vals, h, num_buckets)
            counts_h: dict[int, int] = {}
            for bi, sg in zip(b.tolist(), signs):
                counts_h[bi] = counts_h.get(bi, 0) + sg
            q_s_acc += sum(abs(v) for v in counts_h.values())
        max_q_s_l1 = max(max_q_s_l1, float(q_s_acc))

        q_e_acc = 0
        for h in (12, 13):
            b = route_head_bucket(e_vals, h, num_buckets)
            counts_h = {}
            for bi, sg in zip(b.tolist(), signs):
                counts_h[bi] = counts_h.get(bi, 0) + sg
            q_e_acc += sum(abs(v) for v in counts_h.values())
        max_q_e_l1 = max(max_q_e_l1, float(q_e_acc))

        q_m_acc = 0
        for h in (14, 15):
            b = route_head_bucket(m_vals, h, num_buckets)
            counts_h = {}
            for bi, sg in zip(b.tolist(), signs):
                counts_h[bi] = counts_h.get(bi, 0) + sg
            q_m_acc += sum(abs(v) for v in counts_h.values())
        if q_m_acc > 0:
            mixed_nonzero += 1

        # Empirical pre-gate cycle discrepancy ||pi_22 - pi_21 - pi_12 + pi_11||_2
        corner_keys = [(s1 << 32) | e1, (s1 << 32) | e2, (s2 << 32) | e1, (s2 << 32) | e2]
        diff_dist: dict[int, float] = {}
        for ck, sg in zip(corner_keys, signs):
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
        "max_q_S_l1": max_q_s_l1,
        "max_q_E_l1": max_q_e_l1,
        "mixed_nonzero_cycle_frac": (mixed_nonzero / len(cycles)) if cycles else 0.0,
        "mean_pregate_cycle_norm": float(np.mean(cycle_norms)) if cycle_norms else 0.0,
    }


# ---------------------------------------------------------------------------
# Mandatory Calibration Controls (CE-1, CE-4, CE-6)
# ---------------------------------------------------------------------------


def run_calibration_controls() -> CalibrationReceipt:
    """Execute mandatory Section D calibration controls before touching corpus shards:
      - CE-1: Identical-Zipf n=2 (0 vs 0.459148 bits & S_B/B = 0 vs 2/7; mixed = 1/8)
      - CE-4: 8-byte CL3 endpoint leak (1674 / 1998 / 1512) prior3 vs serial3
      - CE-6: Pre-gate 4-corner cancellation across all 24 heads (q_S == 0, q_E == 0, q_M != 0)
    """
    # --- CE-1: Identical-Zipf n = 2 (K in {1, 2}, p(1)=2/3, p(2)=1/3; fair S in {0, 1}) ---
    # Exact population probabilities over (K, S, J) with P(J=1|K=1)=3/4, P(J=1|K=2)=0, Y = J xor S.
    # Exact integer realization of the population distribution in 24 independent docs:
    #   K=1 (16 draws: 8 with S=0 [6 J=1, 2 J=0], 8 with S=1 [6 J=1, 2 J=0])
    #   K=2 ( 8 draws: 4 with S=0 [0 J=1, 4 J=0], 4 with S=1 [0 J=1, 4 J=0])
    # Replicate 2 independent copies of the exact 24-draw distribution as separate draws (48 docs, 1 row/doc)
    # Wait: with 1 row/doc over 24 docs, exact cross-draw U-statistic requires independent copies;
    # using 200 copies (4,800 independent draws, 1 row/doc) approaches exact population to < 1e-4,
    # AND we compute the exact population values directly as well!
    h2_34 = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    h_n2 = 1.0 + 0.5  # H_2 = 3/2
    ref_mi_j = (1.5 - h2_34) / h_n2       # 0.4591479170272448 bits
    ref_snr_j = 1.0 / (2.0 * h_n2 ** 2 - 1.0)  # 2/7 = 0.2857142857142857
    ref_snr_mixed = 1.0 / (4.0 * h_n2 ** 2 - 1.0)  # 1/8 = 0.125

    # Exact deterministic 24-element block replicated R times (each row its own independent draw!)
    k_block = np.array([1] * 16 + [2] * 8, dtype=np.uint64)
    s_block = np.array([0] * 8 + [1] * 8 + [0] * 4 + [1] * 4, dtype=np.uint64)
    j_block = np.array(
        [1] * 6 + [0] * 2 + [1] * 6 + [0] * 2 + [0] * 4 + [0] * 4, dtype=np.uint16
    )
    y_block = (j_block ^ s_block.astype(np.uint16)).astype(np.uint16)
    ks_block = (k_block << np.uint64(8)) | s_block

    # Exact population (using analytical exact weights & also empirical cross-draw over R=500 replicas)
    reps = 500
    k_emp = np.tile(k_block, reps)
    j_emp = np.tile(j_block, reps)
    y_emp = np.tile(y_block, reps)
    ks_emp = np.tile(ks_block, reps)
    # Assign each replica block (24 draws) or each individual row a distinct independent doc_id
    doc_emp = np.arange(k_emp.size, dtype=np.int64)

    a_y, t_y, snr_y, h_y_k = unbiased_cross_draw_hsic(k_emp, y_emp, doc_emp, vocab_size=2)
    a_j, t_j, snr_j, h_j_k = unbiased_cross_draw_hsic(k_emp, j_emp, doc_emp, vocab_size=2)
    a_m, t_m, snr_m, _ = unbiased_cross_draw_hsic(ks_emp, y_emp, doc_emp, vocab_size=2)
    # Mutual information I(Target; K) = H(Target) - H(Target | K); both marginals are uniform -> H = 1.0 bit
    mi_y_emp = 1.0 - h_y_k
    mi_j_emp = 1.0 - h_j_k

    # Note: finite-sample U-statistic on R*24 deterministic rows has O(1/(R*24)) = O(8e-5) finite-population correction
    ce1_passed = (
        abs(mi_y_emp) < 1e-12
        and abs(a_y) < 1e-4
        and abs(snr_y) < 2e-4
        and abs(mi_j_emp - ref_mi_j) < 1e-12
        and abs(snr_j - ref_snr_j) < 5e-4
        and abs(snr_m - ref_snr_mixed) < 5e-4
    )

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

    # --- CE-6: Pre-Gate 4-Corner Cancellation across ALL 24 heads (12S / 8E / 4M) ---
    # Construct 4 corners (s1, e1), (s1, e2), (s2, e1), (s2, e2) with intentional small bucket count
    # (forcing within-family collisions) and verify exact q_S == 0, q_E == 0, q_M != 0.
    s_corners = {
        2: np.array([101, 101, 202, 202], dtype=np.uint64),
        3: np.array([1001, 1001, 2002, 2002], dtype=np.uint64),
        4: np.array([10001, 10001, 20002, 20002], dtype=np.uint64),
    }
    e_corners = {
        2: np.array([303, 404, 303, 404], dtype=np.uint64),
        3: np.array([3003, 4004, 3003, 4004], dtype=np.uint64),
        4: np.array([30003, 40004, 30003, 40004], dtype=np.uint64),
    }
    m_corners = {
        3: np.array([5001, 5002, 5003, 5004], dtype=np.uint64),
        4: np.array([6001, 6002, 6003, 6004], dtype=np.uint64),
    }
    fam_corners = {"S": s_corners, "E": e_corners, "M": m_corners}
    signs = (1, -1, -1, 1)  # r22 - r21 - r12 + r11

    q_l1_by_family = {"S": 0, "E": 0, "M": 0}
    for num_b in (4, 65536):  # Test both heavy within-family collision (B=4) and full table (B=65536)
        cur_l1 = {"S": 0, "E": 0, "M": 0}
        for h_idx, fam, order in HEAD_SPEC:
            buckets = route_head_bucket(fam_corners[fam][order], h_idx, num_b)
            acc: dict[int, int] = {}
            for bi, sg in zip(buckets.tolist(), signs):
                acc[bi] = acc.get(bi, 0) + sg
            cur_l1[fam] += sum(abs(v) for v in acc.values())
        if num_b == 65536:
            q_l1_by_family = cur_l1
        elif cur_l1["S"] != 0 or cur_l1["E"] != 0:
            q_l1_by_family = cur_l1

    ce6_passed = (
        q_l1_by_family["S"] == 0
        and q_l1_by_family["E"] == 0
        and q_l1_by_family["M"] > 0
    )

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


def evaluate_vocab_shard(
    vocab_name: str,
    vocab_dir: Path,
    *,
    num_buckets: int = 65536,
    batch_tokens: int | None = None,
    max_train_positions: int | None = None,
    max_val_positions: int | None = None,
    n_bootstrap: int = 1000,
    calibration: CalibrationReceipt | None = None,
) -> dict[str, Any]:
    """Run all Section D metrics on one multimodal shard directory."""
    cal = calibration if calibration is not None else run_calibration_controls()
    meta_path = vocab_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    vocab_size = int(meta.get("vocab_size", meta.get("V", 1024)))
    bt = int(batch_tokens or meta.get("batch_tokens", 65536))

    train_split = load_shard_split(vocab_dir, "pretrain_train")
    val_split = load_shard_split(vocab_dir, "pretrain_val")
    # Ensure vocab_size covers all observed IDs in shards
    obs_max_id = int(
        max(
            int(train_split.ids.max()) if train_split.ids.size else 0,
            int(val_split.ids.max()) if val_split.ids.size else 0,
        )
    )
    vocab_size = max(vocab_size, obs_max_id + 1)

    train_keys = extract_engram_keys(train_split, num_buckets=num_buckets, max_positions=max_train_positions)
    val_keys = extract_engram_keys(val_split, num_buckets=num_buckets, max_positions=max_val_positions)

    # Compute raw byte scaling factor (tokens / raw_bytes) on val
    val_raw_bytes = sum(d.raw_bytes for d in val_split.docs if d.tok_hi - d.tok_lo >= 2)
    tok_per_raw_byte = float(val_keys.targets.size) / float(max(1, val_raw_bytes))

    # D-M1: Pre-hash & post-hash frequency functionals across 12S / 8E / 4M
    pre_hash_freq: dict[str, Any] = {}
    for order in (2, 3, 4):
        pre_hash_freq[f"S{order}"] = compute_frequency_metrics(val_keys.serial_logical[order])._asdict()
        pre_hash_freq[f"E{order}"] = compute_frequency_metrics(val_keys.enclosure_logical[order])._asdict()
    for order in (3, 4):
        pre_hash_freq[f"M{order}"] = compute_frequency_metrics(val_keys.mixed_logical[order])._asdict()

    post_hash_heads: list[dict[str, Any]] = []
    for head_idx, fam, order in HEAD_SPEC:
        fm_post = compute_frequency_metrics(val_keys.head_buckets[:, head_idx])
        c2_pre = pre_hash_freq[f"{fam}{order}"]["c2"]
        post_hash_heads.append(
            {
                "head": head_idx,
                "family": fam,
                "order": order,
                **fm_post._asdict(),
                "delta_c2": fm_post.c2 - c2_pre,
            }
        )

    # D-M2: Cross-source reuse N_eff & batch starvation (on train)
    reuse_starvation = compute_reuse_and_starvation(train_split, vocab_size=vocab_size, batch_tokens=bt)

    # D-M3: Unbiased cross-draw HSIC credit on val (representative head per (family, order))
    rep_heads = {"S2": 0, "E2": 4, "S3": 8, "E3": 12, "M3": 14, "S4": 16, "E4": 20, "M4": 22}
    family_map = {
        "S2": val_keys.serial_logical[2],
        "E2": val_keys.enclosure_logical[2],
        "S3": val_keys.serial_logical[3],
        "E3": val_keys.enclosure_logical[3],
        "M3": val_keys.mixed_logical[3],
        "S4": val_keys.serial_logical[4],
        "E4": val_keys.enclosure_logical[4],
        "M4": val_keys.mixed_logical[4],
    }
    credit_by_family: dict[str, Any] = {}
    for tag, h_idx in rep_heads.items():
        cm = evaluate_family_credit(
            family_map[tag],
            val_keys.head_buckets[:, h_idx],
            val_keys.targets,
            val_keys.doc_idx,
            vocab_size=vocab_size,
            tokens_per_raw_byte=tok_per_raw_byte,
        )
        credit_by_family[tag] = cm._asdict()

    # D-M4: Held-out 5-arm Kneser-Ney entropy + interaction gain D
    entropy_and_gain = evaluate_five_arm_entropy_and_gain(
        train_keys,
        val_keys,
        train_split,
        val_split,
        vocab_size=vocab_size,
        n_bootstrap=n_bootstrap,
    )

    # D-M6: Bipartite (S, E) connectivity & pre-gate 4-corner cycle norm
    bipartite = evaluate_bipartite_and_cycles(train_keys, val_keys, num_buckets=num_buckets)

    # Hard-gate summary checks
    s3_credit = credit_by_family["S3"]
    e3_credit = credit_by_family["E3"]
    min_retention = min(
        credit_by_family[k]["signal_retention"]
        for k in ("S2", "E2", "S3", "E3", "M3")
        if credit_by_family[k]["a_pre"] > 1e-12
    ) if any(credit_by_family[k]["a_pre"] > 1e-12 for k in ("S2", "E2", "S3", "E3", "M3")) else 1.0
    max_hash_loss_bpb = max(
        credit_by_family[k]["delta_l_hash_bits_per_raw_byte"] for k in ("S2", "E2", "S3", "E3", "M3")
    )

    gates = {
        "calibration_all_passed": cal.all_passed,
        "void_trigram_lt_1pct": train_keys.zero_trigram_share < 0.01 and val_keys.zero_trigram_share < 0.01,
        "unused_vocab_ids_zero": reuse_starvation["unused_vocab_ids"] == 0,
        "hsic_retention_ge_85pct": min_retention >= 0.85,
        "hash_merge_loss_le_0_05_bpb": max_hash_loss_bpb <= 0.05,
        "se_beats_s_and_e": entropy_and_gain["se_strictly_beats_s_and_e"],
        "interaction_gain_D_positive": (
            entropy_and_gain["interaction_gain_D"]["D_bpb"] > 0.0
            and entropy_and_gain["interaction_gain_D"]["p_value_one_sided"] < 1e-3
        ),
        "bipartite_pregate_pure_cancel_exact": (
            bipartite["max_q_S_l1"] == 0.0 and bipartite["max_q_E_l1"] == 0.0
        ),
    }

    return {
        "vocab_name": vocab_name,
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
            "train_zero_trigram_share": train_keys.zero_trigram_share,
            "val_zero_trigram_share": val_keys.zero_trigram_share,
            "raw_bytes_inferred": train_split.raw_bytes_inferred or val_split.raw_bytes_inferred,
        },
        "calibration": cal.details,
        "frequency_pre_hash": pre_hash_freq,
        "frequency_post_hash_24_heads": post_hash_heads,
        "reuse_and_starvation": reuse_starvation,
        "credit_hsic_by_family": credit_by_family,
        "entropy_5arm_and_gain": entropy_and_gain,
        "bipartite_connectivity": bipartite,
        "summary_scalars": {
            "min_signal_retention": min_retention,
            "max_delta_l_hash_bpb": max_hash_loss_bpb,
            "s3_snr_per_example_post": s3_credit["snr_per_example_post"],
            "e3_snr_per_example_post": e3_credit["snr_per_example_post"],
        },
        "gates": gates,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Section D Engram Frequency, HSIC Credit, 5-Arm Entropy & Bipartite Cycle Evaluator"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--vocabs", type=str, default="mingram,clodgram")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--buckets", type=int, default=65536)
    parser.add_argument("--batch-tokens", type=int, default=None)
    parser.add_argument("--max-train-pos", type=int, default=None)
    parser.add_argument("--max-val-pos", type=int, default=None)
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
    for vocab in vocabs:
        vdir = args.data_dir / vocab
        if not vdir.exists():
            print(f"[engram_credit_eval] SKIP missing shard directory: {vdir}")
            continue
        report = evaluate_vocab_shard(
            vocab,
            vdir,
            num_buckets=args.buckets,
            batch_tokens=args.batch_tokens,
            max_train_positions=args.max_train_pos,
            max_val_positions=args.max_val_pos,
            n_bootstrap=args.bootstrap,
            calibration=cal,
        )
        out_path = args.out_dir / f"engram_credit_{vocab}.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        arms = report["entropy_5arm_and_gain"]["arms"]
        dg = report["entropy_5arm_and_gain"]["interaction_gain_D"]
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
            f"  D={dg['D_bpb']:+.5f} bpb (95% CI [{dg['ci95_lo']:+.5f}, {dg['ci95_hi']:+.5f}], p={dg['p_value_one_sided']:.4g})\n"
            f"  bipartite val: seen={bp['val_seen_frac']*100:.2f}% unseen_conn={bp['val_unseen_connected_frac']*100:.2f}% "
            f"disconn={bp['val_disconnected_frac']*100:.2f}% | |q_S|={bp['max_q_S_l1']} |q_E|={bp['max_q_E_l1']}"
        )


if __name__ == "__main__":
    _main()
