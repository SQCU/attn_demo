"""Two-stage nanogptspeedrun -> nanochat trainer & on-policy CCA3 unenclosure evaluator.

Runs strictly on Multi-GPU Apple M5 Ultra Metal 4 cluster (`world_size >= 2`, `mx.gpu`):
  - Stage 0 (step 0 random init): Unconstrained autoregressive rollout & CCA3 unenclosure telemetry
  - Stage 1 (nanogptspeedrun):    Disjoint rank-sharded ragged pretraining + 8-source & Webtext/Media BPB
  - Stage 1b (end_pretrain):      Unconstrained autoregressive rollout & CCA3 unenclosure telemetry
  - Stage 2a (nanochat SFT):      Loss-masked chat & cross-modal fine-detail SFT + chat_val BPB/acc
  - Stage 2b (Bricken RLAIF/MI):  On-policy nested coarse/fine beam rollouts (K_b=2, RLOO, exact MI,
                                  token-in-token-out replay r_{it}==1.0 verification)
  - Stage 2c (end_nanochat):      Unconstrained autoregressive rollout & CCA3 unenclosure telemetry
"""
from __future__ import annotations

import argparse
import array
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mutils

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import header as cca_header
from src.models.cca_nanogpt_mlx import (
    CCANanoGPT,
    CCANanoGPTConfig,
    DistributedContext,
    MuonAdamW,
    OptimizerConfig,
    RolloutSample,
    all_reduce_scalar,
    barrier,
    broadcast_model_from_rank0,
    compute_top_p_logp_for_sequence,
    init_distributed_gpu,
    load_checkpoint,
    sample_unconstrained,
    save_checkpoint,
)


LN2 = math.log(2.0)
TARGET_BPB_THRESHOLDS: tuple[float, ...] = (6.0, 5.0, 4.5, 4.0, 3.5, 3.0)

DEFAULT_SOURCES = (
    (0, "su_text", "webtext", "text"),
    (1, "gamefaqs", "webtext", "text"),
    (2, "wikipedia", "webtext", "text"),
    (3, "reddit", "webtext", "text"),
    (4, "su_media", "multimodal_media", "image"),
    (5, "ghost_media", "multimodal_media", "image"),
    (6, "animatrix_media", "multimodal_media", "audio_residual"),
    (7, "utena_media", "multimodal_media", "motion_residual"),
)


# ---------------------------------------------------------------------------
# Pure Data Products (NamedTuple Only — Zero Dataclasses)
# ---------------------------------------------------------------------------

class SourceInfo(NamedTuple):
    src_id: int
    name: str
    group: str      # "webtext" | "multimodal_media"
    modality: str   # "text" | "image" | "audio_residual" | "motion_residual"


class DocMeta(NamedTuple):
    doc_index: int
    tok_lo: int
    tok_hi: int
    src_id: int
    raw_bytes: int
    modality: str = ""
    prompt_tok_len: int = 0


class PackedBatch(NamedTuple):
    input_ids: mx.array      # (B, T) uint16
    target_ids: mx.array     # (B, T) uint16
    scopes: mx.array         # (B, T) uint16
    doc_ids: mx.array        # (B, T) int32
    loss_mask: mx.array      # (B, T) float32
    src_ids: mx.array        # (B, T) uint8
    valid_tokens: int
    raw_bytes: float = 0.0


class RolloutDecodeStats(NamedTuple):
    crashed: bool
    escape_token_count: int
    intact_enclosures: int
    total_enclosures: int
    has_valid_enclosure: bool
    strict_valid: bool
    lifted_count: int
    useful_sparsity: bool
    max_sparsity_ratio: float
    lifted_bytes: int
    total_wire_bytes: int
    premature_closure_lifted_byte_frac: float
    outer_bytes: bytes
    error_msg: str


class BeamRolloutRecord(NamedTuple):
    beam_idx: int
    rho: float
    sample: RolloutSample
    r_mi_bits: float
    r_struct: float
    total_reward: float
    max_ratio_err: float


# ---------------------------------------------------------------------------
# Pure C++20 CCA3 Online Scope Tracking & Unenclosure Decoding
# ---------------------------------------------------------------------------

class OnlineCCA3ScopeTracker:
    """Tracks causal pre_action_scope_t via native C++20 `src.data.header.id_transducer`."""

    def __init__(self, initial_ids: list[int], cca_vocab: Any) -> None:
        self._id_tx = cca_header.id_transducer(cca_vocab)
        if initial_ids:
            u16_bytes = array.array("H", (int(t) & 0xFFFF for t in initial_ids)).tobytes()
            self._id_tx.push_ids(u16_bytes)

    def step(self, emitted_token_id: int) -> int:
        """Return strictly pre-action scope for `emitted_token_id`, then advance transducer."""
        pre_scope = int(self._id_tx.current_scope_u16)
        self._id_tx.push_id(int(emitted_token_id) & 0xFFFF)
        return pre_scope


def _extract_outer_bytes(forest: Any) -> bytes:
    """Call native C++20 `src.data.header.detokenize_outer_bytes(forest.wire)`."""
    return bytes(cca_header.detokenize_outer_bytes(forest.wire))


def decode_cca3_rollout(
    token_ids: list[int] | tuple[int, ...],
    cca_vocab: Any,
    useful_ratio_threshold: float = 1.15,
) -> RolloutDecodeStats:
    """Decode any unconstrained token sequence through C++20 CCA3 detokenize_ids + outer bytes."""
    vocab_size = int(cca_vocab.size)
    escape_count = sum(1 for tid in token_ids if tid < 0 or tid >= vocab_size)
    u16_arr = array.array("H", (int(tid) & 0xFFFF for tid in token_ids))
    id_bytes = u16_arr.tobytes()

    try:
        forest = cca_header.detokenize_ids(id_bytes, cca_vocab)
        outer_bytes = _extract_outer_bytes(forest)
    except Exception as exc:
        return RolloutDecodeStats(
            crashed=True,
            escape_token_count=escape_count,
            intact_enclosures=0,
            total_enclosures=0,
            has_valid_enclosure=False,
            strict_valid=False,
            lifted_count=max(1, len(id_bytes)),
            useful_sparsity=False,
            max_sparsity_ratio=0.0,
            lifted_bytes=len(id_bytes),
            total_wire_bytes=max(1, len(id_bytes)),
            premature_closure_lifted_byte_frac=1.0,
            outer_bytes=b"",
            error_msg=f"{type(exc).__name__}: {exc}",
        )

    wire_len = len(forest.wire)
    lifted_bytes = 0
    for sp in forest.spans:
        if int(sp.kind) == 0:  # SPAN_LITERAL (Q50 lifted / unbound exterior bytes)
            lifted_bytes += int(sp.wire_hi - sp.wire_lo)

    intact_cnt = 0
    max_ratio = 0.0
    useful_sparse = False
    for enc in forest.enclosures:
        if enc.complete and enc.intact:
            intact_cnt += 1
            ewire = int(enc.wire_hi - enc.wire_lo)
            ext = int(enc.extent)
            if ewire > 0 and ext > 0:
                ratio = float(ext) / float(ewire)
                if ratio > max_ratio:
                    max_ratio = ratio
                if ratio > useful_ratio_threshold:
                    useful_sparse = True

    lifted_frac = float(lifted_bytes) / float(max(1, wire_len))
    return RolloutDecodeStats(
        crashed=False,
        escape_token_count=escape_count,
        intact_enclosures=intact_cnt,
        total_enclosures=len(forest.enclosures),
        has_valid_enclosure=(intact_cnt > 0),
        strict_valid=bool(forest.strict_valid),
        lifted_count=int(forest.lifted_count),
        useful_sparsity=useful_sparse,
        max_sparsity_ratio=max_ratio,
        lifted_bytes=lifted_bytes,
        total_wire_bytes=wire_len,
        premature_closure_lifted_byte_frac=lifted_frac,
        outer_bytes=outer_bytes,
        error_msg="",
    )


# ---------------------------------------------------------------------------
# Binary Shard Contract Loader & Disjoint Rank-Sharded Ragged Packer
# ---------------------------------------------------------------------------

def _read_u16_array(path: Path) -> array.array:
    n_bytes = path.stat().st_size
    if n_bytes % 2 != 0:
        raise ValueError(f"odd byte length ({n_bytes}) in uint16 shard {path}")
    arr = array.array("H")
    with path.open("rb") as fh:
        arr.fromfile(fh, n_bytes // 2)
    return arr


def _read_u8_array(path: Path) -> array.array:
    n_bytes = path.stat().st_size
    arr = array.array("B")
    with path.open("rb") as fh:
        arr.fromfile(fh, n_bytes)
    return arr


def _parse_docs_jsonl(
    path: Path,
    src_id_arr: array.array,
    name_to_src_id: dict[str, int],
) -> tuple[DocMeta, ...]:
    docs: list[DocMeta] = []
    running_off = 0
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "tok_start" in rec and "tok_len" in rec:
                lo = int(rec["tok_start"])
                hi = lo + int(rec["tok_len"])
            elif "tok_lo" in rec and "tok_hi" in rec:
                lo, hi = int(rec["tok_lo"]), int(rec["tok_hi"])
            elif "start" in rec and "end" in rec:
                lo, hi = int(rec["start"]), int(rec["end"])
            elif "offset" in rec and ("length" in rec or "n_tokens" in rec):
                lo = int(rec["offset"])
                hi = lo + int(rec.get("length", rec.get("n_tokens", 0)))
            else:
                n_toks = int(rec.get("n_tokens", rec.get("tokens", rec.get("len", 0))))
                lo = running_off
                hi = lo + n_toks
            running_off = hi
            if hi <= lo:
                continue

            if "src_id" in rec:
                sid = int(rec["src_id"])
            elif "source_id" in rec:
                sid = int(rec["source_id"])
            elif "source" in rec and rec["source"] in name_to_src_id:
                sid = name_to_src_id[rec["source"]]
            elif lo < len(src_id_arr):
                sid = int(src_id_arr[lo])
            else:
                sid = 0

            raw_b = int(
                rec.get(
                    "raw_bytes",
                    rec.get(
                        "source_bytes",
                        rec.get("n_raw_bytes", rec.get("orig_bytes", rec.get("bytes", max(1, hi - lo)))),
                    ),
                )
            )
            mod_str = str(rec.get("modality", ""))
            p_tok_len = int(rec.get("prompt_tok_len", 0))
            docs.append(
                DocMeta(
                    doc_index=idx,
                    tok_lo=lo,
                    tok_hi=hi,
                    src_id=sid,
                    raw_bytes=max(1, raw_b),
                    modality=mod_str,
                    prompt_tok_len=p_tok_len,
                )
            )
    return tuple(docs)


class SpeedrunShardSplit:
    """Zero-NumPy memory-backed reader for the shared binary speedrun shard contract."""

    def __init__(
        self,
        shard_dir: Path,
        split_name: str,
        name_to_src_id: dict[str, int],
    ) -> None:
        self.split_name = split_name
        ids_path = shard_dir / f"{split_name}.ids.u16"
        scopes_path = shard_dir / f"{split_name}.scopes.u16"
        mask_path = shard_dir / f"{split_name}.loss_mask.u8"
        src_path = shard_dir / f"{split_name}.src_id.u8"
        docs_path = shard_dir / f"{split_name}.docs.jsonl"

        for p in (ids_path, scopes_path, mask_path, src_path, docs_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing required shard artifact: {p}")

        self.ids = _read_u16_array(ids_path)
        self.scopes = _read_u16_array(scopes_path)
        self.loss_mask = _read_u8_array(mask_path)
        self.src_id = _read_u8_array(src_path)
        n = len(self.ids)
        if not (len(self.scopes) == n and len(self.loss_mask) == n and len(self.src_id) == n):
            raise ValueError(
                f"Shard length mismatch in {split_name}: ids={len(self.ids)} scopes={len(self.scopes)} "
                f"mask={len(self.loss_mask)} src={len(self.src_id)}"
            )
        self.docs = _parse_docs_jsonl(docs_path, self.src_id, name_to_src_id)
        if not self.docs:
            raise ValueError(f"Shard split {split_name} has zero documents in {docs_path}")

    def total_tokens(self) -> int:
        return len(self.ids)

    def total_raw_bytes(self) -> int:
        return sum(d.raw_bytes for d in self.docs)


class RankRaggedPacker:
    """Disjoint rank-sharded random document-boundary-respecting ragged packer.

    - Strictly partitions documents by `doc_index % world_size == rank` (disjoint across ranks).
    - Randomly shuffles documents across all 8 sources uniformly every epoch (no shape bucketing).
    - Packs variable-length documents into `(B, T)` sequences with explicit `doc_ids` and masked
      cross-document boundaries so attention, loss, and Engram lags never leak across documents.
    """

    def __init__(
        self,
        split: SpeedrunShardSplit,
        rank: int,
        world_size: int,
        batch_size: int,
        seq_len: int,
        seed: int,
    ) -> None:
        self.split = split
        self.rank = rank
        self.world_size = world_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed

        self.rank_docs = [d for i, d in enumerate(split.docs) if (i % world_size) == rank]
        if not self.rank_docs:
            # Fallback only when a tiny split has fewer docs than world_size.
            self.rank_docs = [split.docs[rank % len(split.docs)]]

        self.epoch = 0
        self._order: list[DocMeta] = []
        self._doc_cursor = 0
        self._tok_cursor = 0
        self._reshuffle()

    def _reshuffle(self) -> None:
        rng = random.Random(self.seed + self.epoch * 100003 + self.rank * 1009)
        self._order = list(self.rank_docs)
        rng.shuffle(self._order)
        self._doc_cursor = 0
        self._tok_cursor = self._order[0].tok_lo
        self.epoch += 1

    def _advance_doc(self) -> None:
        self._doc_cursor += 1
        if self._doc_cursor >= len(self._order):
            self._reshuffle()
        else:
            self._tok_cursor = self._order[self._doc_cursor].tok_lo

    def next_batch(self) -> PackedBatch:
        bsz = self.batch_size
        seq = self.seq_len
        n_total = bsz * seq

        in_ids = array.array("H", [0]) * n_total
        tgt_ids = array.array("H", [0]) * n_total
        sc_arr = array.array("H", [0]) * n_total
        doc_arr = array.array("i", [0]) * n_total
        mask_arr = array.array("f", [0.0]) * n_total
        src_arr = array.array("B", [0]) * n_total

        ids_all = self.split.ids
        sc_all = self.split.scopes
        lm_all = self.split.loss_mask
        sid_all = self.split.src_id

        valid_tokens = 0
        batch_raw_bytes = 0.0
        doc_slot = 1

        for b in range(bsz):
            row_off = b * seq
            pos = 0
            while pos < seq:
                doc = self._order[self._doc_cursor]
                rem_doc = doc.tok_hi - self._tok_cursor
                if rem_doc < 2:
                    self._advance_doc()
                    continue
                # Need at least 2 tokens from doc so (in_t -> tgt_t) stays strictly inside the doc.
                rem_row = seq - pos
                take = min(rem_row, rem_doc - 1)
                lo = self._tok_cursor
                for k in range(take):
                    dst = row_off + pos + k
                    src_i = lo + k
                    in_ids[dst] = ids_all[src_i]
                    tgt_ids[dst] = ids_all[src_i + 1]
                    sc_arr[dst] = sc_all[src_i]
                    doc_arr[dst] = doc_slot
                    src_arr[dst] = sid_all[src_i + 1]
                    m = 1.0 if lm_all[src_i + 1] else 0.0
                    mask_arr[dst] = m
                    if m > 0.0:
                        valid_tokens += 1

                doc_pairs = max(1, doc.tok_hi - doc.tok_lo - 1)
                batch_raw_bytes += float(doc.raw_bytes) * (float(take) / float(doc_pairs))
                pos += take
                self._tok_cursor += take
                doc_slot += 1
                if self._tok_cursor >= doc.tok_hi - 1:
                    self._advance_doc()

        return PackedBatch(
            input_ids=mx.array(memoryview(in_ids)).reshape(bsz, seq),
            target_ids=mx.array(memoryview(tgt_ids)).reshape(bsz, seq),
            scopes=mx.array(memoryview(sc_arr)).reshape(bsz, seq),
            doc_ids=mx.array(memoryview(doc_arr)).reshape(bsz, seq),
            loss_mask=mx.array(memoryview(mask_arr)).reshape(bsz, seq),
            src_ids=mx.array(memoryview(src_arr)).reshape(bsz, seq),
            valid_tokens=valid_tokens,
            raw_bytes=batch_raw_bytes,
        )


# ---------------------------------------------------------------------------
# Held-Out 8-Source + Webtext/Media Exact BPB Evaluator
# ---------------------------------------------------------------------------

def evaluate_split_bpb(
    model: CCANanoGPT,
    split: SpeedrunShardSplit,
    sources: dict[int, SourceInfo],
    dist_ctx: DistributedContext,
    seq_len: int,
    batch_size: int,
    max_docs: int = 0,
) -> dict[str, Any]:
    """Evaluate exact cross-entropy nats/token, top-1 acc, and exact BPB across all 8 sources."""
    docs = split.docs[:max_docs] if (max_docs and max_docs > 0) else split.docs
    rank_docs = [d for i, d in enumerate(docs) if (i % dist_ctx.world_size) == dist_ctx.rank]

    n_sources = max(max(sources.keys(), default=7) + 1, 8)
    sum_nll = [0.0] * n_sources
    sum_toks = [0.0] * n_sources
    sum_corr = [0.0] * n_sources
    sum_bytes = [0.0] * n_sources

    ids_all = split.ids
    sc_all = split.scopes
    lm_all = split.loss_mask

    # Build contiguous evaluation windows preserving exact document boundaries & raw bytes.
    windows: list[tuple[int, int, int, float]] = []  # (lo, take, src_id, window_raw_bytes)
    for d in rank_docs:
        n_pairs = d.tok_hi - d.tok_lo - 1
        if n_pairs <= 0:
            continue
        # Count total masked target tokens in this doc so raw_bytes is accounted exactly once.
        total_doc_scored = 0
        for p in range(d.tok_lo + 1, d.tok_hi):
            if lm_all[p]:
                total_doc_scored += 1
        if total_doc_scored == 0:
            continue
        cursor = d.tok_lo
        while cursor < d.tok_hi - 1:
            take = min(seq_len, (d.tok_hi - 1) - cursor)
            win_scored = 0
            for p in range(cursor + 1, cursor + 1 + take):
                if lm_all[p]:
                    win_scored += 1
            if win_scored > 0:
                win_bytes = float(d.raw_bytes) * (float(win_scored) / float(total_doc_scored))
                windows.append((cursor, take, d.src_id, win_bytes))
            cursor += take

    # Process evaluation windows in microbatches on Metal 4 GPU.
    for start in range(0, len(windows), batch_size):
        chunk = windows[start : start + batch_size]
        cur_b = len(chunk)
        max_t = max(c[1] for c in chunk)

        in_buf = array.array("H", [0]) * (cur_b * max_t)
        tgt_buf = array.array("H", [0]) * (cur_b * max_t)
        sc_buf = array.array("H", [0]) * (cur_b * max_t)
        doc_buf = array.array("i", [0]) * (cur_b * max_t)
        msk_buf = array.array("f", [0.0]) * (cur_b * max_t)

        for bi, (lo, take, _, _) in enumerate(chunk):
            off = bi * max_t
            for k in range(take):
                in_buf[off + k] = ids_all[lo + k]
                tgt_buf[off + k] = ids_all[lo + k + 1]
                sc_buf[off + k] = sc_all[lo + k]
                doc_buf[off + k] = bi + 1
                msk_buf[off + k] = 1.0 if lm_all[lo + k + 1] else 0.0
            for k in range(take, max_t):
                doc_buf[off + k] = -(bi + 1)

        x_ids = mx.array(memoryview(in_buf)).reshape(cur_b, max_t)
        y_ids = mx.array(memoryview(tgt_buf)).reshape(cur_b, max_t)
        x_sc = mx.array(memoryview(sc_buf)).reshape(cur_b, max_t)
        x_doc = mx.array(memoryview(doc_buf)).reshape(cur_b, max_t)
        x_msk = mx.array(memoryview(msk_buf)).reshape(cur_b, max_t)

        logits = model(x_ids, scopes=x_sc, doc_ids=x_doc)
        per_tok_nll = nn.losses.cross_entropy(logits, y_ids.astype(mx.int32), reduction="none") * x_msk
        preds = mx.argmax(logits, axis=-1)
        per_tok_corr = (preds == y_ids.astype(mx.int32)).astype(mx.float32) * x_msk

        row_nll = mx.sum(per_tok_nll, axis=1)
        row_tok = mx.sum(x_msk, axis=1)
        row_corr = mx.sum(per_tok_corr, axis=1)
        mx.eval(row_nll, row_tok, row_corr)

        nll_list = row_nll.tolist()
        tok_list = row_tok.tolist()
        corr_list = row_corr.tolist()
        for bi, (_, _, sid, win_bytes) in enumerate(chunk):
            sidx = sid if 0 <= sid < n_sources else 0
            sum_nll[sidx] += float(nll_list[bi])
            sum_toks[sidx] += float(tok_list[bi])
            sum_corr[sidx] += float(corr_list[bi])
            sum_bytes[sidx] += win_bytes

    # All-reduce exact per-source statistics across all ranks.
    local_vec = mx.array(
        [sum_nll[i] for i in range(n_sources)]
        + [sum_toks[i] for i in range(n_sources)]
        + [sum_corr[i] for i in range(n_sources)]
        + [sum_bytes[i] for i in range(n_sources)],
        dtype=mx.float32,
    )
    red_vec = mx.distributed.all_sum(local_vec, group=dist_ctx.group, stream=mx.cpu)
    mx.eval(red_vec)
    vals = red_vec.tolist()

    g_nll = vals[0:n_sources]
    g_tok = vals[n_sources : 2 * n_sources]
    g_cor = vals[2 * n_sources : 3 * n_sources]
    g_byt = vals[3 * n_sources : 4 * n_sources]

    per_source: dict[str, dict[str, float]] = {}
    group_totals: dict[str, list[float]] = {
        "webtext": [0.0, 0.0, 0.0, 0.0],
        "multimodal_media": [0.0, 0.0, 0.0, 0.0],
    }

    tot_nll = tot_tok = tot_cor = tot_byt = 0.0
    for sid in range(n_sources):
        info = sources.get(sid, SourceInfo(sid, f"src_{sid}", "multimodal_media", "unknown"))
        nll_s, tok_s, cor_s, byt_s = g_nll[sid], g_tok[sid], g_cor[sid], g_byt[sid]
        tot_nll += nll_s
        tot_tok += tok_s
        tot_cor += cor_s
        tot_byt += byt_s
        if info.group in group_totals:
            gt = group_totals[info.group]
            gt[0] += nll_s
            gt[1] += tok_s
            gt[2] += cor_s
            gt[3] += byt_s
        per_source[info.name] = {
            "src_id": sid,
            "group": info.group,
            "modality": info.modality,
            "tokens": tok_s,
            "raw_bytes": byt_s,
            "nats_per_tok": nll_s / max(1.0, tok_s),
            "bpb": (nll_s / LN2) / max(1.0, byt_s),
            "acc": cor_s / max(1.0, tok_s),
        }

    groups_summary: dict[str, dict[str, float]] = {}
    for gname, (gn, gt, gc, gb) in group_totals.items():
        groups_summary[gname] = {
            "tokens": gt,
            "raw_bytes": gb,
            "nats_per_tok": gn / max(1.0, gt),
            "bpb": (gn / LN2) / max(1.0, gb),
            "acc": gc / max(1.0, gt),
        }

    return {
        "split": split.split_name,
        "tokens": tot_tok,
        "raw_bytes": tot_byt,
        "nats_per_tok": tot_nll / max(1.0, tot_tok),
        "bpb": (tot_nll / LN2) / max(1.0, tot_byt),
        "acc": tot_cor / max(1.0, tot_tok),
        "groups": groups_summary,
        "per_source": per_source,
    }


# ---------------------------------------------------------------------------
# On-Policy Unconstrained Rollout & CCA3 Unenclosure Telemetry
# ---------------------------------------------------------------------------

def _normalize_eval_modality(raw_mod: str) -> str:
    match raw_mod.lower():
        case "text" | "chat":
            return "text"
        case "image":
            return "image"
        case "audio" | "audio_residual":
            return "audio_residual"
        case "motion" | "motion_residual":
            return "motion_residual"
        case _:
            return raw_mod


def evaluate_unconstrained_rollouts(
    phase: str,
    step: int,
    model: CCANanoGPT,
    split: SpeedrunShardSplit,
    sources: dict[int, SourceInfo],
    cca_vocab: Any,
    dist_ctx: DistributedContext,
    eval_cfg: dict[str, Any],
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Run genuine unconstrained autoregressive rollouts across Text/Image/Audio/Motion.

    Passes every sampled continuation through C++20 `detokenize_ids` + `detokenize_outer_bytes`
    and records crash_count (must be 0), valid_enclosure_frac, useful_sparsity_frac (>1.15x),
    mean_lifted_count, prefix_intact_frac, premature_closure_lifted_byte_frac,
    escape_token_count (must be 0), and decoded artifacts.
    """
    modalities = ("text", "image", "audio_residual", "motion_residual")
    n_per_mod = int(eval_cfg.get("n_prompts_per_modality", 8))
    prompt_len = int(eval_cfg.get("prompt_len", 256))
    max_new = int(eval_cfg.get("max_new_tokens", 128))
    temperature = float(eval_cfg.get("temperature", 0.9))
    top_p = float(eval_cfg.get("top_p", 0.95))
    useful_thresh = float(eval_cfg.get("useful_sparsity_ratio_threshold", 1.15))
    save_samples = int(eval_cfg.get("save_samples_per_modality", 4))

    # Bucket held-out documents deterministically by modality (preferring per-doc modality tag).
    by_mod: dict[str, list[DocMeta]] = {m: [] for m in modalities}
    for d in split.docs:
        if (d.tok_hi - d.tok_lo) < 16:
            continue
        raw_m = d.modality or (sources[d.src_id].modality if d.src_id in sources else "")
        norm_m = _normalize_eval_modality(raw_m)
        if norm_m in by_mod:
            by_mod[norm_m].append(d)

    # Select deterministic global prompt list across all 4 modalities, then shard by rank.
    selected: list[tuple[str, str, DocMeta]] = []
    rng = random.Random(seed + 777)
    for mod in modalities:
        pool = list(by_mod[mod])
        if not pool:
            continue
        rng.shuffle(pool)
        for d in pool[:n_per_mod]:
            src_name = sources[d.src_id].name if d.src_id in sources else f"src_{d.src_id}"
            selected.append((mod, src_name, d))

    rank_items = [item for i, item in enumerate(selected) if (i % dist_ctx.world_size) == dist_ctx.rank]

    # Per-modality accumulators:
    # [0:count, 1:crashes, 2:valid_enc, 3:strict_valid, 4:intact_sum, 5:useful_sparse,
    #  6:lifted_frac_sum, 7:escape_sum, 8:lifted_count_sum, 9:prefix_intact_cnt, 10:outer_bytes_sum]
    mod_idx = {m: i for i, m in enumerate(modalities)}
    n_stats = 11
    local_acc = [0.0] * (len(modalities) * n_stats)
    rank_samples: list[dict[str, Any]] = []

    artifacts_dir = output_dir / "artifacts" / phase
    if dist_ctx.rank == 0:
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    for idx_in_rank, (mod, src_name, doc) in enumerate(rank_items):
        p_hi = min(doc.tok_hi, doc.tok_lo + prompt_len)
        p_ids = [int(split.ids[p]) for p in range(doc.tok_lo, p_hi)]
        p_sc = [int(split.scopes[p]) for p in range(doc.tok_lo, p_hi)]

        tracker = OnlineCCA3ScopeTracker(p_ids, cca_vocab)
        rollout = sample_unconstrained(
            model=model,
            prompt_ids=p_ids,
            prompt_scopes=p_sc,
            max_new_tokens=max_new,
            temperature=temperature,
            top_p=top_p,
            scope_stepper=tracker.step,
        )

        # Decode full sequence (prompt + generated continuation) AND standalone continuation.
        full_ids = list(rollout.prompt_ids) + list(rollout.gen_ids)
        full_dec = decode_cca3_rollout(full_ids, cca_vocab, useful_ratio_threshold=useful_thresh)
        cont_dec = decode_cca3_rollout(rollout.gen_ids, cca_vocab, useful_ratio_threshold=useful_thresh)

        base = mod_idx[mod] * n_stats
        local_acc[base + 0] += 1.0
        local_acc[base + 1] += 1.0 if (full_dec.crashed or cont_dec.crashed) else 0.0
        local_acc[base + 2] += 1.0 if full_dec.has_valid_enclosure else 0.0
        local_acc[base + 3] += 1.0 if full_dec.strict_valid else 0.0
        local_acc[base + 4] += float(full_dec.intact_enclosures)
        local_acc[base + 5] += 1.0 if full_dec.useful_sparsity else 0.0
        local_acc[base + 6] += full_dec.premature_closure_lifted_byte_frac
        local_acc[base + 7] += float(full_dec.escape_token_count + cont_dec.escape_token_count)
        local_acc[base + 8] += float(full_dec.lifted_count)
        local_acc[base + 9] += 1.0 if full_dec.lifted_count == 0 else 0.0
        local_acc[base + 10] += float(len(full_dec.outer_bytes))

        if dist_ctx.rank == 0 and idx_in_rank < save_samples * len(modalities):
            preview_utf8 = full_dec.outer_bytes[:400].decode("utf-8", errors="replace")
            cont_utf8 = cont_dec.outer_bytes[:240].decode("utf-8", errors="replace")
            art_path = artifacts_dir / f"{mod}_{src_name}_doc{doc.doc_index}.bin"
            art_path.write_bytes(full_dec.outer_bytes)
            rank_samples.append(
                {
                    "modality": mod,
                    "source": src_name,
                    "doc_index": doc.doc_index,
                    "prompt_tokens": len(rollout.prompt_ids),
                    "gen_tokens": len(rollout.gen_ids),
                    "crashed": full_dec.crashed or cont_dec.crashed,
                    "escape_token_count": full_dec.escape_token_count + cont_dec.escape_token_count,
                    "intact_enclosures": full_dec.intact_enclosures,
                    "total_enclosures": full_dec.total_enclosures,
                    "strict_valid": full_dec.strict_valid,
                    "lifted_count": full_dec.lifted_count,
                    "useful_sparsity": full_dec.useful_sparsity,
                    "max_sparsity_ratio": round(full_dec.max_sparsity_ratio, 4),
                    "premature_closure_lifted_byte_frac": round(
                        full_dec.premature_closure_lifted_byte_frac, 6
                    ),
                    "cont_lifted_byte_frac": round(
                        cont_dec.premature_closure_lifted_byte_frac, 6
                    ),
                    "outer_bytes_len": len(full_dec.outer_bytes),
                    "artifact_file": str(art_path.relative_to(output_dir)),
                    "outer_preview_utf8": preview_utf8 if mod == "text" else "",
                    "cont_preview_utf8": cont_utf8 if mod == "text" else "",
                    "outer_head_hex": full_dec.outer_bytes[:32].hex(),
                }
            )

    red = mx.distributed.all_sum(mx.array(local_acc, dtype=mx.float32), group=dist_ctx.group, stream=mx.cpu)
    mx.eval(red)
    vals = red.tolist()

    tot = [0.0] * n_stats
    by_mod_summary: dict[str, dict[str, float]] = {}
    for m in modalities:
        b = mod_idx[m] * n_stats
        cnt = vals[b + 0]
        for k in range(n_stats):
            tot[k] += vals[b + k]
        denom = max(1.0, cnt)
        m_prefix_intact = vals[b + 9] / denom
        m_unenclosure = ((cnt - vals[b + 9]) / denom) if cnt > 0.0 else 0.0
        by_mod_summary[m] = {
            "total_rollouts": int(round(cnt)),
            "n_rollouts": int(round(cnt)),
            "crash_count": int(round(vals[b + 1])),
            "exception_count": int(round(vals[b + 1])),
            "valid_enclosure_frac": vals[b + 2] / denom,
            "strict_valid_frac": vals[b + 3] / denom,
            "strict_valid_rate": vals[b + 3] / denom,
            "mean_intact_enclosures": vals[b + 4] / denom,
            "mean_lifted_count": vals[b + 8] / denom,
            "prefix_intact_frac": m_prefix_intact,
            "unenclosure_rate": m_unenclosure,
            "useful_sparsity_frac": vals[b + 5] / denom,
            "useful_sparsity": vals[b + 5] / denom,
            "premature_closure_lifted_byte_frac": vals[b + 6] / denom,
            "mean_bytes_recovered": vals[b + 10] / denom,
            "escape_token_count": int(round(vals[b + 7])),
        }

    tot_cnt = max(1.0, tot[0])
    total_rollouts_int = int(round(tot[0]))
    crash_count_int = int(round(tot[1]))
    strict_valid_rate = tot[3] / tot_cnt
    useful_sparsity_rate = tot[5] / tot_cnt
    mean_lifted_count = tot[8] / tot_cnt
    prefix_intact_frac = tot[9] / tot_cnt
    unenclosure_rate = ((tot[0] - tot[9]) / tot_cnt) if tot[0] > 0.0 else 0.0
    summary = {
        "phase": phase,
        "step": int(step),
        "total_rollouts": total_rollouts_int,
        "n_rollouts": total_rollouts_int,
        "crash_count": crash_count_int,
        "exception_count": crash_count_int,
        "valid_enclosure_frac": tot[2] / tot_cnt,
        "strict_valid_frac": strict_valid_rate,
        "strict_valid_rate": strict_valid_rate,
        "mean_intact_enclosures": tot[4] / tot_cnt,
        "mean_lifted_count": mean_lifted_count,
        "prefix_intact_frac": prefix_intact_frac,
        "unenclosure_rate": unenclosure_rate,
        "useful_sparsity_frac": useful_sparsity_rate,
        "useful_sparsity": useful_sparsity_rate,
        "premature_closure_lifted_byte_frac": tot[6] / tot_cnt,
        "mean_bytes_recovered": tot[10] / tot_cnt,
        "escape_token_count": int(round(tot[7])),
        "by_modality": by_mod_summary,
        "samples_rank0": rank_samples,
    }

    if dist_ctx.rank == 0:
        out_json = output_dir / f"rollouts_{phase}.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Hard invariant assertions from specification:
    if summary["crash_count"] != 0:
        raise RuntimeError(
            f"[{phase}] CCA3 decoder crashed on {summary['crash_count']} unconstrained rollouts!"
        )
    if summary["escape_token_count"] != 0:
        raise RuntimeError(
            f"[{phase}] Unconstrained rollouts emitted {summary['escape_token_count']} escape tokens!"
        )
    return summary


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2a Supervised Training Loop (Pretrain / Nanochat SFT)
# ---------------------------------------------------------------------------

def run_supervised_stage(
    stage_name: str,
    model: CCANanoGPT,
    opt: MuonAdamW,
    train_split: SpeedrunShardSplit,
    val_split: SpeedrunShardSplit,
    sources: dict[int, SourceInfo],
    dist_ctx: DistributedContext,
    stage_cfg: dict[str, Any],
    cluster_cfg: dict[str, Any],
    metrics_fh: Any,
    seed: int,
) -> dict[str, Any]:
    steps = int(stage_cfg["steps"])
    micro_bs = int(stage_cfg["micro_batch_size"])
    seq_len = int(stage_cfg["seq_len"])
    grad_accum = int(stage_cfg["grad_accum_steps"])
    log_interval = int(stage_cfg.get("log_interval", 10))
    eval_interval = int(stage_cfg.get("eval_interval", max(1, steps)))
    val_max_docs = int(stage_cfg.get("val_max_docs", 0))

    gpu_cores_total = dist_ctx.world_size * int(cluster_cfg.get("gpu_cores_per_rank", 64))
    roof_tflops_total = float(dist_ctx.world_size) * float(cluster_cfg.get("gpu_bf16_tflops_per_rank", 100.0))
    flops_per_tok = model.estimate_train_flops_per_token(seq_len)
    global_tokens_per_step = dist_ctx.world_size * micro_bs * grad_accum * seq_len

    packer = RankRaggedPacker(
        split=train_split,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
        batch_size=micro_bs,
        seq_len=seq_len,
        seed=seed,
    )

    def microbatch_loss(
        mdl: CCANanoGPT,
        x_ids: mx.array,
        y_ids: mx.array,
        x_sc: mx.array,
        x_doc: mx.array,
        x_msk: mx.array,
    ) -> mx.array:
        logits = mdl(x_ids, scopes=x_sc, doc_ids=x_doc)
        nll = nn.losses.cross_entropy(logits, y_ids.astype(mx.int32), reduction="none") * x_msk
        denom = mx.maximum(mx.sum(x_msk), mx.array(1.0, dtype=mx.float32))
        return mx.sum(nll) / denom

    loss_and_grad_fn = nn.value_and_grad(model, microbatch_loss)

    mx.reset_peak_memory()
    last_val: dict[str, Any] = {}
    best_val_bpb: float | None = None
    target_bpb_crossings: dict[str, dict[str, Any] | None] = {
        f"{thr:.1f}": None for thr in TARGET_BPB_THRESHOLDS
    }
    t_stage_start = time.perf_counter()
    total_train_step_wall_s = 0.0
    cum_raw_bytes = 0.0

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        accum_grads: dict[str, Any] | None = None
        loss_sum = 0.0
        local_raw_bytes = 0.0

        for _ in range(grad_accum):
            batch = packer.next_batch()
            local_raw_bytes += batch.raw_bytes
            loss_val, grads = loss_and_grad_fn(
                model,
                batch.input_ids,
                batch.target_ids,
                batch.scopes,
                batch.doc_ids,
                batch.loss_mask,
            )
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = mutils.tree_map(lambda a, b: a + b, accum_grads, grads)
            mx.eval(loss_val, accum_grads)
            loss_sum += float(loss_val.item())

        inv_acc = 1.0 / float(grad_accum)
        mean_local_grads = mutils.tree_map(lambda g: g * inv_acc, accum_grads)

        t_ar0 = time.perf_counter()
        avg_grads = nn.average_gradients(
            mean_local_grads,
            group=dist_ctx.group,
            all_reduce_size=16 * 1024 * 1024,
            communication_stream=mx.cpu,
        )
        mx.eval(avg_grads)
        allreduce_ms = (time.perf_counter() - t_ar0) * 1000.0

        lr_mult, grad_norm = opt.step(model, avg_grads)
        step_wall_s = time.perf_counter() - t0
        total_train_step_wall_s += step_wall_s

        local_loss = loss_sum * inv_acc
        step_stats_global = mx.distributed.all_sum(
            mx.array([local_loss, local_raw_bytes], dtype=mx.float32),
            group=dist_ctx.group,
            stream=mx.cpu,
        )
        mx.eval(step_stats_global)
        global_loss = float(step_stats_global[0].item()) / float(dist_ctx.world_size)
        cum_raw_bytes += float(step_stats_global[1].item())

        toks_per_sec = float(global_tokens_per_step) / max(step_wall_s, 1e-6)
        mfu_est = (toks_per_sec * flops_per_tok) / (roof_tflops_total * 1e12)
        peak_mem_gib = float(mx.get_peak_memory()) / float(1 << 30)

        if step == 1 or step % log_interval == 0 or step == steps:
            rec = {
                "event": "train_step",
                "stage": stage_name,
                "step": step,
                "total_steps": steps,
                "loss_nats": round(global_loss, 6),
                "lr_mult": round(lr_mult, 6),
                "grad_norm": round(grad_norm, 6),
                "world_size": dist_ctx.world_size,
                "gpu_cores_total": gpu_cores_total,
                "global_tokens_per_step": global_tokens_per_step,
                "cum_raw_bytes": int(round(cum_raw_bytes)),
                "tokens_per_sec": round(toks_per_sec, 1),
                "mfu_est": round(mfu_est, 4),
                "peak_gpu_mem_gib": round(peak_mem_gib, 3),
                "step_wall_ms": round(step_wall_s * 1000.0, 2),
                "allreduce_ms": round(allreduce_ms, 2),
            }
            if dist_ctx.rank == 0:
                metrics_fh.write(json.dumps(rec) + "\n")
                metrics_fh.flush()
                print(
                    f"[{stage_name} {step:>4}/{steps}] loss={global_loss:.4f} "
                    f"tok/s={toks_per_sec:,.0f} mfu={100*mfu_est:.1f}% "
                    f"mem={peak_mem_gib:.2f}GiB wall={step_wall_s*1000:.1f}ms "
                    f"ar={allreduce_ms:.1f}ms gnorm={grad_norm:.2f}",
                    flush=True,
                )

        if step % eval_interval == 0 or step == steps:
            last_val = evaluate_split_bpb(
                model=model,
                split=val_split,
                sources=sources,
                dist_ctx=dist_ctx,
                seq_len=seq_len,
                batch_size=micro_bs,
                max_docs=val_max_docs,
            )
            cur_val_bpb = float(last_val["bpb"])
            if best_val_bpb is None or cur_val_bpb < best_val_bpb:
                best_val_bpb = cur_val_bpb
            elapsed_wall_s = time.perf_counter() - t_stage_start
            for thr in TARGET_BPB_THRESHOLDS:
                tkey = f"{thr:.1f}"
                if target_bpb_crossings[tkey] is None and cur_val_bpb <= thr:
                    target_bpb_crossings[tkey] = {
                        "target_bpb": thr,
                        "step": step,
                        "val_bpb": round(cur_val_bpb, 6),
                        "wall_sec": round(elapsed_wall_s, 3),
                        "raw_bytes_consumed": int(round(cum_raw_bytes)),
                        "tokens_consumed": int(step * global_tokens_per_step),
                    }
            if dist_ctx.rank == 0:
                ev_rec = {"event": "val_eval", "stage": stage_name, "step": step, **last_val}
                metrics_fh.write(json.dumps(ev_rec) + "\n")
                metrics_fh.flush()
                wt = last_val["groups"]["webtext"]
                mm = last_val["groups"]["multimodal_media"]
                print(
                    f"  [val {val_split.split_name} @ step {step}] "
                    f"total_bpb={last_val['bpb']:.4f} (nats={last_val['nats_per_tok']:.4f} acc={100*last_val['acc']:.2f}%) | "
                    f"webtext_bpb={wt['bpb']:.4f} | media_bpb={mm['bpb']:.4f}",
                    flush=True,
                )

    mean_tok_per_sec = (
        float(steps * global_tokens_per_step) / max(total_train_step_wall_s, 1e-6)
        if steps > 0
        else 0.0
    )
    return {
        "stage": stage_name,
        "steps": steps,
        "wall_seconds": round(time.perf_counter() - t_stage_start, 2),
        "train_step_wall_seconds": round(total_train_step_wall_s, 2),
        "global_tokens_processed": steps * global_tokens_per_step,
        "raw_bytes_consumed": int(round(cum_raw_bytes)),
        "tok_per_sec": round(mean_tok_per_sec, 1),
        "best_val_bpb": round(best_val_bpb, 6) if best_val_bpb is not None else None,
        "target_bpb_crossings": target_bpb_crossings,
        "final_val": last_val,
    }


# ---------------------------------------------------------------------------
# Stage 2b — On-Policy Bricken-Beam RLAIF / MI Policy Gradient
# ---------------------------------------------------------------------------

def _construct_coarse_beam_prompt(
    doc_ids: list[int],
    doc_scopes: list[int],
    cca_vocab: Any,
    coarse_frac: float,
    prompt_tok_len: int = 0,
    max_prompt: int = 256,
) -> tuple[list[int], list[int]]:
    """Construct nested coarse Bricken beam disclosure for beam 0.

    Detokenizes the COMPLETE document so `detokenize_ids` sees closed strict-valid
    CCA3 enclosures and executes literal zero-edit `src.data.header.beam` before
    capping to `max_prompt`. Falls back to `prompt_tok_len` (when `8 <= prompt_tok_len <= max_prompt`
    and strictly shorter than the fine prompt) or the causal coarse prefix slice.
    """
    fine_len = min(len(doc_ids), max_prompt)
    fine_ids = doc_ids[:fine_len]

    u16_bytes = array.array("H", (x & 0xFFFF for x in doc_ids)).tobytes()
    try:
        forest = cca_header.detokenize_ids(u16_bytes, cca_vocab)
        e_cnt = len(forest.enclosures)
        if forest.strict_valid and e_cnt >= 3:
            keep_n = max(2, min(e_cnt - 1, int(round(e_cnt * coarse_frac))))
            keep_mask = [1 if i < keep_n else 0 for i in range(e_cnt)]
            beamed_wire = cca_header.beam(forest, keep_mask)
            beamed_pair = cca_header.encode_to_ids_with_scopes(beamed_wire, cca_vocab)
            c_ids_arr = array.array("H")
            c_ids_arr.frombytes(beamed_pair.ids_u16)
            c_sc_arr = array.array("H")
            c_sc_arr.frombytes(beamed_pair.scopes_u16)
            c_ids = [int(x) for x in c_ids_arr][:max_prompt]
            c_scopes = [int(x) for x in c_sc_arr][:max_prompt]
            if len(c_ids) >= 8 and c_ids != fine_ids:
                return c_ids, c_scopes
    except Exception:
        pass

    if 8 <= prompt_tok_len <= max_prompt and prompt_tok_len < fine_len:
        return doc_ids[:prompt_tok_len], doc_scopes[:prompt_tok_len]

    cut = max(8, min(fine_len - 1, int(round(fine_len * coarse_frac))))
    return doc_ids[:cut], doc_scopes[:cut]


def _score_completion_under_prompt(
    model: CCANanoGPT,
    prompt_ids: list[int],
    prompt_scopes: list[int],
    gen_ids: tuple[int, ...],
    gen_scopes: tuple[int, ...],
    temperature: float,
    top_p: float,
) -> mx.array:
    """Differentiable per-token logp of recorded `gen_ids` under given beam prompt (NO retokenizing!)."""
    full_ids = list(prompt_ids) + list(gen_ids)
    full_sc = list(prompt_scopes) + list(gen_scopes)
    # Input is full[:-1], target is full[1:]; generated tokens are predicted at positions [P-1 .. P+G-2].
    p_len = len(prompt_ids)
    g_len = len(gen_ids)
    x_ids = mx.array([full_ids[:-1]], dtype=mx.uint16)
    x_sc = mx.array([full_sc[:-1]], dtype=mx.uint16)
    logits = model(x_ids, scopes=x_sc, doc_ids=None)
    act_logits = logits[0, p_len - 1 : p_len - 1 + g_len, :]
    act_targets = mx.array(list(gen_ids), dtype=mx.uint16)
    return compute_top_p_logp_for_sequence(act_logits, act_targets, temperature=temperature, top_p=top_p)


def run_bricken_beam_rlaif_stage(
    model: CCANanoGPT,
    ref_model: CCANanoGPT,
    opt: MuonAdamW,
    prompt_split: SpeedrunShardSplit,
    cca_vocab: Any,
    dist_ctx: DistributedContext,
    rlaif_cfg: dict[str, Any],
    cluster_cfg: dict[str, Any],
    metrics_fh: Any,
    seed: int,
) -> dict[str, Any]:
    """On-policy Bricken-Beam RLAIF / MI policy-gradient stage (Section 4 & 5 exact estimator).

    - Nested coarse/fine beam disclosures (`n_beams = 2`, `rho_b = 1/n_beams`, `K_b = 2` rollouts/beam)
    - Exact sequence-level mixture MI + non-degenerate CCA3 sparsity structural reward
    - Within-beam leave-one-out baseline (`row_weight = rho_b / K_b`)
    - Exact token-in-token-out replay WITHOUT retokenizing + live `r_{it} == 1.0` verification
    """
    steps = int(rlaif_cfg["steps"])
    groups_per_rank = int(rlaif_cfg.get("groups_per_rank_per_step", 2))
    n_beams = int(rlaif_cfg.get("n_beams", 2))
    k_per_beam = int(rlaif_cfg.get("k_per_beam", 2))
    coarse_frac = float(rlaif_cfg.get("coarse_prompt_frac", 0.5))
    max_prompt = int(rlaif_cfg.get("max_prompt_tokens", 256))
    max_new = int(rlaif_cfg.get("max_new_tokens", 96))
    temperature = float(rlaif_cfg.get("temperature", 0.9))
    top_p = float(rlaif_cfg.get("top_p", 0.95))
    mi_weight = float(rlaif_cfg.get("mi_weight", 1.0))
    struct_weight = float(rlaif_cfg.get("struct_weight", 0.5))
    kl_beta = float(rlaif_cfg.get("kl_beta", 0.02))
    ratio_tol = float(rlaif_cfg.get("ratio_tol", 0.02))
    log_interval = int(rlaif_cfg.get("log_interval", 5))

    if n_beams != 2 or k_per_beam < 2:
        raise ValueError(f"Bricken-Beam RLOO requires n_beams==2 and k_per_beam>=2, got {n_beams}, {k_per_beam}")

    rho = 1.0 / float(n_beams)
    row_weight = rho / float(k_per_beam)
    gpu_cores_total = dist_ctx.world_size * int(cluster_cfg.get("gpu_cores_per_rank", 64))

    rank_docs = [
        d for i, d in enumerate(prompt_split.docs)
        if (i % dist_ctx.world_size) == dist_ctx.rank and (d.tok_hi - d.tok_lo) >= 32
    ]
    if not rank_docs:
        rank_docs = [prompt_split.docs[dist_ctx.rank % len(prompt_split.docs)]]
    rng = random.Random(seed + 4242 + dist_ctx.rank * 997)
    doc_cursor = 0
    rng.shuffle(rank_docs)

    t_stage_start = time.perf_counter()
    worst_ratio_err = 0.0
    final_mean_mi = 0.0
    final_mean_reward = 0.0

    for step in range(1, steps + 1):
        t0 = time.perf_counter()

        # 1. Collect on-policy nested coarse/fine beam groups + exact sequence-level MI + rewards.
        batch_rows: list[tuple[list[int], list[int], tuple[int, ...], tuple[int, ...], float, float]] = []
        # Each tuple: (prompt_ids, prompt_scopes, gen_ids, gen_scopes, advantage * row_weight, ref_logp_sum)
        step_mi_sum = 0.0
        step_struct_sum = 0.0
        step_rew_sum = 0.0
        step_ratio_max_err = 0.0
        step_useful_sparse = 0.0
        step_lifted_sum = 0.0
        step_rollouts = 0

        for _ in range(groups_per_rank):
            doc = rank_docs[doc_cursor % len(rank_docs)]
            doc_cursor += 1
            if doc_cursor % len(rank_docs) == 0:
                rng.shuffle(rank_docs)

            doc_ids = [int(prompt_split.ids[p]) for p in range(doc.tok_lo, doc.tok_hi)]
            doc_sc = [int(prompt_split.scopes[p]) for p in range(doc.tok_lo, doc.tok_hi)]
            fine_cap = min(len(doc_ids), max_prompt)
            fine_ids = doc_ids[:fine_cap]
            fine_sc = doc_sc[:fine_cap]
            coarse_ids, coarse_sc = _construct_coarse_beam_prompt(
                doc_ids,
                doc_sc,
                cca_vocab,
                coarse_frac=coarse_frac,
                prompt_tok_len=doc.prompt_tok_len,
                max_prompt=max_prompt,
            )
            beam_prompts = [(coarse_ids, coarse_sc), (fine_ids, fine_sc)]

            beam_records: list[list[BeamRolloutRecord]] = [[], []]

            for b_idx in range(n_beams):
                p_ids, p_sc = beam_prompts[b_idx]
                for _k in range(k_per_beam):
                    tracker = OnlineCCA3ScopeTracker(p_ids, cca_vocab)
                    sample = sample_unconstrained(
                        model=model,
                        prompt_ids=p_ids,
                        prompt_scopes=p_sc,
                        max_new_tokens=max_new,
                        temperature=temperature,
                        top_p=top_p,
                        scope_stepper=tracker.step,
                    )

                    # Exact token-in-token-out replay WITHOUT retokenizing under every beam!
                    seq_logps_by_beam: list[float] = []
                    max_r_err = 0.0
                    for b_eval in range(n_beams):
                        if b_eval == b_idx:
                            ep_ids = list(sample.prompt_ids)
                            ep_sc = list(sample.prompt_scopes)
                            eval_gen_sc = sample.gen_scopes
                        else:
                            ep_ids, ep_sc = beam_prompts[b_eval]
                            x_tracker = OnlineCCA3ScopeTracker(ep_ids, cca_vocab)
                            eval_gen_sc = tuple(x_tracker.step(tid) for tid in sample.gen_ids)
                        lp_vec = _score_completion_under_prompt(
                            model, ep_ids, ep_sc, sample.gen_ids, eval_gen_sc, temperature, top_p
                        )
                        mx.eval(lp_vec)
                        lp_list = lp_vec.tolist()
                        seq_logps_by_beam.append(sum(lp_list))

                        if b_eval == b_idx:
                            for lp_new, lp_old in zip(lp_list, sample.behavior_logps):
                                r_it = math.exp(max(-20.0, min(20.0, lp_new - lp_old)))
                                err = abs(r_it - 1.0)
                                if err > max_r_err:
                                    max_r_err = err

                    # Exact sequence-level mixture MI in bits (Section 3 & 4):
                    # ln m(y) = logsumexp_b' (ln rho + L_b'(y)); r_MI = (L_b(y) - ln m(y)) / ln 2
                    m_max = max(seq_logps_by_beam)
                    ln_m = math.log(rho) + m_max + math.log(
                        sum(math.exp(l_val - m_max) for l_val in seq_logps_by_beam)
                    )
                    r_mi_bits = (seq_logps_by_beam[b_idx] - ln_m) / LN2

                    # Non-degenerate CCA3 structural & useful-sparsity reward via pure C++20 decoder.
                    dec = decode_cca3_rollout(
                        list(sample.prompt_ids) + list(sample.gen_ids),
                        cca_vocab,
                        useful_ratio_threshold=1.15,
                    )
                    if dec.crashed or dec.escape_token_count > 0:
                        raise RuntimeError(
                            f"Bricken RLAIF rollout decode invariant violated: crash={dec.crashed} esc={dec.escape_token_count}"
                        )
                    non_degen_sparse = dec.useful_sparsity and (dec.max_sparsity_ratio <= 64.0)
                    r_struct = (
                        (0.5 if dec.has_valid_enclosure else 0.0)
                        + (1.0 if non_degen_sparse else 0.0)
                        - dec.premature_closure_lifted_byte_frac
                    )
                    tot_r = mi_weight * r_mi_bits + struct_weight * r_struct

                    beam_records[b_idx].append(
                        BeamRolloutRecord(
                            beam_idx=b_idx,
                            rho=rho,
                            sample=sample,
                            r_mi_bits=r_mi_bits,
                            r_struct=r_struct,
                            total_reward=tot_r,
                            max_ratio_err=max_r_err,
                        )
                    )

                    step_mi_sum += r_mi_bits
                    step_struct_sum += r_struct
                    step_rew_sum += tot_r
                    step_ratio_max_err = max(step_ratio_max_err, max_r_err)
                    step_useful_sparse += 1.0 if non_degen_sparse else 0.0
                    step_lifted_sum += dec.premature_closure_lifted_byte_frac
                    step_rollouts += 1

            # Within-beam leave-one-out baseline (RLOO, unbiased for K_b >= 2).
            for b_idx in range(n_beams):
                recs = beam_records[b_idx]
                sum_r = sum(r.total_reward for r in recs)
                for r in recs:
                    baseline = (sum_r - r.total_reward) / float(k_per_beam - 1)
                    adv = r.total_reward - baseline
                    p_ids = list(r.sample.prompt_ids)
                    p_sc = list(r.sample.prompt_scopes)
                    ref_lp = _score_completion_under_prompt(
                        ref_model, p_ids, p_sc, r.sample.gen_ids, r.sample.gen_scopes, temperature, top_p
                    )
                    mx.eval(ref_lp)
                    ref_lp_mean = float(mx.mean(ref_lp).item())
                    batch_rows.append(
                        (p_ids, p_sc, r.sample.gen_ids, r.sample.gen_scopes, row_weight * adv, ref_lp_mean)
                    )

        # Collectively verify token-in-token-out replay fidelity across all ranks so every rank agrees on abort.
        g_ratio_err_arr = mx.distributed.all_max(
            mx.array(step_ratio_max_err, dtype=mx.float32),
            group=dist_ctx.group,
            stream=mx.cpu,
        )
        mx.eval(g_ratio_err_arr)
        g_ratio_err = float(g_ratio_err_arr.item())
        worst_ratio_err = max(worst_ratio_err, g_ratio_err)
        if g_ratio_err > ratio_tol:
            raise RuntimeError(
                f"Token-in-token-out replay drift exceeded tolerance: global max |r_it - 1| = "
                f"{g_ratio_err:.6f} (local={step_ratio_max_err:.6f}) > {ratio_tol}"
            )

        # 2. Exact Bricken-Beam RLOO policy gradient step with Muon+AdamW across all 4 GPUs.
        def rlaif_loss_fn(mdl: CCANanoGPT) -> mx.array:
            total_obj = mx.array(0.0, dtype=mx.float32)
            for p_ids, p_sc, g_ids, g_sc, w_adv, ref_lp_mean in batch_rows:
                lp_vec = _score_completion_under_prompt(
                    mdl, p_ids, p_sc, g_ids, g_sc, temperature, top_p
                )
                seq_lp = mx.sum(lp_vec)
                pg_term = -mx.array(w_adv, dtype=mx.float32) * seq_lp
                kl_pen = mx.array(kl_beta, dtype=mx.float32) * (
                    (mx.mean(lp_vec) - mx.array(ref_lp_mean, dtype=mx.float32)) ** 2
                )
                total_obj = total_obj + pg_term + kl_pen
            return total_obj / mx.array(float(max(1, groups_per_rank)), dtype=mx.float32)

        loss_val, grads = nn.value_and_grad(model, rlaif_loss_fn)(model)
        mx.eval(loss_val, grads)

        t_ar0 = time.perf_counter()
        avg_grads = nn.average_gradients(
            grads,
            group=dist_ctx.group,
            all_reduce_size=16 * 1024 * 1024,
            communication_stream=mx.cpu,
        )
        mx.eval(avg_grads)
        allreduce_ms = (time.perf_counter() - t_ar0) * 1000.0

        lr_mult, grad_norm = opt.step(model, avg_grads)
        step_wall_s = time.perf_counter() - t0

        denom = float(max(1, step_rollouts))
        g_mi = all_reduce_scalar(step_mi_sum / denom, dist_ctx, mean=True)
        g_struct = all_reduce_scalar(step_struct_sum / denom, dist_ctx, mean=True)
        g_rew = all_reduce_scalar(step_rew_sum / denom, dist_ctx, mean=True)
        g_sparse = all_reduce_scalar(step_useful_sparse / denom, dist_ctx, mean=True)
        g_lifted = all_reduce_scalar(step_lifted_sum / denom, dist_ctx, mean=True)
        peak_mem_gib = float(mx.get_peak_memory()) / float(1 << 30)
        final_mean_mi = g_mi
        final_mean_reward = g_rew

        if step == 1 or step % log_interval == 0 or step == steps:
            rec = {
                "event": "rlaif_step",
                "stage": "bricken_rlaif",
                "step": step,
                "total_steps": steps,
                "mi_bits": round(g_mi, 5),
                "struct_reward": round(g_struct, 5),
                "total_reward": round(g_rew, 5),
                "useful_sparsity_frac": round(g_sparse, 4),
                "lifted_byte_frac": round(g_lifted, 5),
                "max_tito_ratio_err": round(g_ratio_err, 6),
                "lr_mult": round(lr_mult, 6),
                "grad_norm": round(grad_norm, 5),
                "world_size": dist_ctx.world_size,
                "gpu_cores_total": gpu_cores_total,
                "peak_gpu_mem_gib": round(peak_mem_gib, 3),
                "step_wall_ms": round(step_wall_s * 1000.0, 2),
                "allreduce_ms": round(allreduce_ms, 2),
            }
            if dist_ctx.rank == 0:
                metrics_fh.write(json.dumps(rec) + "\n")
                metrics_fh.flush()
                print(
                    f"[bricken_rlaif {step:>3}/{steps}] MI={g_mi:.4f}b struct={g_struct:.3f} "
                    f"R={g_rew:.3f} sparse={100*g_sparse:.1f}% lifted={100*g_lifted:.2f}% "
                    f"max|r-1|={g_ratio_err:.2e} wall={step_wall_s*1000:.0f}ms",
                    flush=True,
                )

    return {
        "stage": "bricken_rlaif",
        "steps": steps,
        "wall_seconds": round(time.perf_counter() - t_stage_start, 2),
        "final_mi_bits": round(final_mean_mi, 5),
        "final_reward": round(final_mean_reward, 5),
        "worst_tito_ratio_err": round(worst_ratio_err, 6),
        "ratio_tol": ratio_tol,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def _load_sources(cfg: dict[str, Any], meta: dict[str, Any]) -> tuple[dict[int, SourceInfo], dict[str, int]]:
    cfg_by_name: dict[str, SourceInfo] = {}
    for sid, name, grp, mod in DEFAULT_SOURCES:
        cfg_by_name[name] = SourceInfo(sid, name, grp, mod)
    for item in cfg.get("data", {}).get("sources", []):
        if isinstance(item, dict) and "name" in item:
            sid = int(item["src_id"])
            name = str(item["name"])
            cfg_by_name[name] = SourceInfo(
                src_id=sid,
                name=name,
                group=str(item.get("group", "webtext" if sid < 4 else "multimodal_media")),
                modality=str(item.get("modality", "text" if sid < 4 else "image")),
            )

    sources: dict[int, SourceInfo] = {}
    meta_sources = meta.get("sources")
    if isinstance(meta_sources, list) and meta_sources and all(isinstance(x, str) for x in meta_sources):
        for idx, name in enumerate(meta_sources):
            base = cfg_by_name.get(
                name,
                SourceInfo(idx, name, "webtext" if idx < 4 else "multimodal_media", "text" if idx < 4 else "image"),
            )
            sources[idx] = base._replace(src_id=idx)
    else:
        for info in cfg_by_name.values():
            sources[info.src_id] = info
    name_to_id = {info.name: sid for sid, info in sources.items()}
    return sources, name_to_id


def _locate_ccv1(shard_dir: Path, meta: dict[str, Any]) -> Path:
    candidates: list[Path] = []
    for key in ("vocab_path", "vocab_ccv1_path", "vocab_ccv1", "ccv1_path"):
        val = meta.get(key)
        if isinstance(val, str) and val:
            p = Path(val)
            candidates.append(p if p.is_absolute() else shard_dir / p)
            candidates.append(REPO_ROOT / p)
            # Remote-host relocatable lookup when meta.json recorded a local absolute path.
            candidates.append(shard_dir.parent / "vocabs" / p.name)
            candidates.append(shard_dir / p.name)
    candidates.extend([
        shard_dir.parent / "vocabs" / f"{shard_dir.name}.ccv",
        shard_dir / "vocab.ccv",
        shard_dir / "vocab.ccv1",
        shard_dir / f"{shard_dir.name}.ccv1",
    ])
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not locate CCV1 vocab file in {shard_dir} (checked {candidates})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-GPU M5 Ultra CCA3 nanogptspeedrun -> nanochat trainer")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--vocab-name", type=str, default=None)
    ap.add_argument("--engram-mode", type=str, default=None, choices=("none", "serial", "dual", "dual_mixed"))
    ap.add_argument("--pretrain-steps", type=int, default=None)
    ap.add_argument("--sft-steps", type=int, default=None)
    ap.add_argument("--rlaif-steps", type=int, default=None)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.vocab_name:
        cfg["data"]["vocab_name"] = args.vocab_name
    if args.engram_mode:
        cfg["model"]["engram_mode"] = args.engram_mode
    if args.pretrain_steps is not None:
        cfg["pretrain"]["steps"] = args.pretrain_steps
    if args.sft_steps is not None:
        cfg["nanochat_sft"]["steps"] = args.sft_steps
    if args.rlaif_steps is not None:
        cfg["bricken_rlaif"]["steps"] = args.rlaif_steps

    cluster_cfg = cfg["cluster"]
    dist_ctx = init_distributed_gpu(
        backend=str(cluster_cfg.get("distributed_backend", "ring")),
        expected_world_size=cluster_cfg.get("expected_world_size"),
    )

    seed = int(cfg.get("seed", 1337))
    mx.random.seed(seed)
    random.seed(seed)

    shard_dir = Path(cfg["data"]["shard_root"]) / str(cfg["data"]["vocab_name"])
    if not shard_dir.is_absolute():
        shard_dir = REPO_ROOT / shard_dir
    meta_path = shard_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing shard metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Align model vocab_size with shard meta.json.
    if "vocab_size" in meta:
        cfg["model"]["vocab_size"] = int(meta["vocab_size"])

    ccv1_path = _locate_ccv1(shard_dir, meta)
    ccv1_bytes = ccv1_path.read_bytes()
    cca_vocab = cca_header.vocab(ccv1_bytes)
    if int(cca_vocab.size) != int(cfg["model"]["vocab_size"]):
        cfg["model"]["vocab_size"] = int(cca_vocab.size)

    sources, name_to_id = _load_sources(cfg, meta)

    run_name = str(cfg.get("run_name", "cca_nanogpt_speedrun"))
    output_dir = args.output_dir or (REPO_ROOT / "reports" / "speedrun_m5ultra" / run_name)
    if dist_ctx.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    barrier(dist_ctx)

    # Load all 4 splits via pure stdlib zero-NumPy readers.
    pretrain_train = SpeedrunShardSplit(shard_dir, "pretrain_train", name_to_id)
    pretrain_val = SpeedrunShardSplit(shard_dir, "pretrain_val", name_to_id)
    chat_train = SpeedrunShardSplit(shard_dir, "chat_train", name_to_id)
    chat_val = SpeedrunShardSplit(shard_dir, "chat_val", name_to_id)

    model_cfg = CCANanoGPTConfig.from_dict(cfg["model"])
    opt_cfg = OptimizerConfig.from_dict(cfg["optimizer"])

    model = CCANanoGPT(model_cfg)
    mx.eval(model.parameters())
    broadcast_model_from_rank0(model, dist_ctx)

    # Reseed per-rank sampling after bit-identical weight broadcast so ranks generate distinct rollouts.
    mx.random.seed(seed + dist_ctx.rank * 7919)

    p_summary = model.param_summary()
    metrics_fh = (output_dir / "metrics.jsonl").open("a", encoding="utf-8") if dist_ctx.rank == 0 else None

    if dist_ctx.rank == 0:
        print(
            f"=== CCA3 nanogptspeedrun -> nanochat on {dist_ctx.world_size}x Apple M5 Ultra "
            f"({dist_ctx.world_size * int(cluster_cfg.get('gpu_cores_per_rank', 64))} Metal 4 GPU cores, "
            f"backend={dist_ctx.backend}) ===",
            flush=True,
        )
        print(
            f"  model: d={model_cfg.d_model} L={model_cfg.n_layer} H={model_cfg.n_head}/{model_cfg.n_kv_head} "
            f"V={model_cfg.vocab_size} engram={model_cfg.engram_mode} swa={model_cfg.swa_window} "
            f"params={p_summary['total']:,} (active={p_summary['active_non_table']:,})",
            flush=True,
        )
        print(
            f"  shards ({shard_dir.name}): pretrain_train={pretrain_train.total_tokens():,} tok "
            f"pretrain_val={pretrain_val.total_tokens():,} tok "
            f"chat_train={chat_train.total_tokens():,} tok chat_val={chat_val.total_tokens():,} tok",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Eval 0: Step 0 Random Init Unconstrained Rollouts & Unenclosure
    # ------------------------------------------------------------------
    t_run_start = time.perf_counter()
    pretrain_steps = int(cfg["pretrain"]["steps"])
    sft_steps = int(cfg["nanochat_sft"]["steps"])
    rlaif_steps = int(cfg["bricken_rlaif"].get("steps", 0))

    rollout_step0 = evaluate_unconstrained_rollouts(
        phase="step_0_random",
        step=0,
        model=model,
        split=pretrain_val,
        sources=sources,
        cca_vocab=cca_vocab,
        dist_ctx=dist_ctx,
        eval_cfg=cfg["rollout_eval"],
        output_dir=output_dir,
        seed=seed,
    )
    if dist_ctx.rank == 0:
        metrics_fh.write(json.dumps({"event": "rollout_eval", **rollout_step0}) + "\n")
        metrics_fh.flush()
        print(
            f"[rollout step_0_random] n={rollout_step0['total_rollouts']} crashes={rollout_step0['crash_count']} "
            f"valid_enc={100*rollout_step0['valid_enclosure_frac']:.1f}% "
            f"useful_sparse={100*rollout_step0['useful_sparsity_frac']:.1f}% "
            f"lifted_bytes={100*rollout_step0['premature_closure_lifted_byte_frac']:.2f}% "
            f"escapes={rollout_step0['escape_token_count']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 1: nanogptspeedrun Pretraining
    # ------------------------------------------------------------------
    opt_pretrain = MuonAdamW(model, opt_cfg, total_steps=int(cfg["pretrain"]["steps"]), lr_scale=1.0)
    pretrain_res = run_supervised_stage(
        stage_name="pretrain",
        model=model,
        opt=opt_pretrain,
        train_split=pretrain_train,
        val_split=pretrain_val,
        sources=sources,
        dist_ctx=dist_ctx,
        stage_cfg=cfg["pretrain"],
        cluster_cfg=cluster_cfg,
        metrics_fh=metrics_fh,
        seed=seed + 101,
    )

    ckpt_stage1 = output_dir / "checkpoints" / "stage1_pretrain"
    if dist_ctx.rank == 0:
        save_checkpoint(ckpt_stage1, model, extra_meta={"stage": "pretrain", "val": pretrain_res["final_val"]})
    barrier(dist_ctx)

    # Eval 1: End of Pretraining Unconstrained Rollouts & Unenclosure
    rollout_pretrain = evaluate_unconstrained_rollouts(
        phase="end_pretrain",
        step=pretrain_steps,
        model=model,
        split=pretrain_val,
        sources=sources,
        cca_vocab=cca_vocab,
        dist_ctx=dist_ctx,
        eval_cfg=cfg["rollout_eval"],
        output_dir=output_dir,
        seed=seed,
    )
    if dist_ctx.rank == 0:
        metrics_fh.write(json.dumps({"event": "rollout_eval", **rollout_pretrain}) + "\n")
        metrics_fh.flush()
        print(
            f"[rollout end_pretrain] n={rollout_pretrain['total_rollouts']} crashes={rollout_pretrain['crash_count']} "
            f"valid_enc={100*rollout_pretrain['valid_enclosure_frac']:.1f}% "
            f"useful_sparse={100*rollout_pretrain['useful_sparsity_frac']:.1f}% "
            f"lifted_bytes={100*rollout_pretrain['premature_closure_lifted_byte_frac']:.2f}% "
            f"escapes={rollout_pretrain['escape_token_count']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 2a: nanochat SFT (Reloading Stage-1 Checkpoint on Rank 0 -> Broadcast)
    # ------------------------------------------------------------------
    if dist_ctx.rank == 0:
        load_checkpoint(ckpt_stage1, model=model)
    broadcast_model_from_rank0(model, dist_ctx)

    sft_cfg = cfg["nanochat_sft"]
    opt_sft = MuonAdamW(
        model,
        opt_cfg,
        total_steps=int(sft_cfg["steps"]),
        lr_scale=float(sft_cfg.get("lr_scale", 0.25)),
    )
    sft_res = run_supervised_stage(
        stage_name="nanochat_sft",
        model=model,
        opt=opt_sft,
        train_split=chat_train,
        val_split=chat_val,
        sources=sources,
        dist_ctx=dist_ctx,
        stage_cfg=sft_cfg,
        cluster_cfg=cluster_cfg,
        metrics_fh=metrics_fh,
        seed=seed + 202,
    )

    ckpt_sft = output_dir / "checkpoints" / "stage2a_sft"
    if dist_ctx.rank == 0:
        save_checkpoint(ckpt_sft, model, extra_meta={"stage": "nanochat_sft", "val": sft_res["final_val"]})
    barrier(dist_ctx)

    # Frozen SFT reference model for KL anchor in Bricken-Beam RLAIF.
    ref_model = CCANanoGPT(model_cfg)
    ref_model.update(mutils.tree_unflatten([(k, mx.array(v)) for k, v in mutils.tree_flatten(model.parameters())]))
    mx.eval(ref_model.parameters())

    # ------------------------------------------------------------------
    # Stage 2b: On-Policy Bricken-Beam RLAIF / MI Policy Gradient
    # ------------------------------------------------------------------
    rlaif_cfg = cfg["bricken_rlaif"]
    rlaif_res: dict[str, Any] = {
        "stage": "bricken_rlaif",
        "steps": 0,
        "ratio_tol": float(rlaif_cfg.get("ratio_tol", 0.02)),
    }
    if int(rlaif_cfg.get("steps", 0)) > 0:
        opt_rlaif = MuonAdamW(
            model,
            opt_cfg,
            total_steps=int(rlaif_cfg["steps"]),
            lr_scale=float(rlaif_cfg.get("lr_scale", 0.1)),
        )
        rlaif_res = run_bricken_beam_rlaif_stage(
            model=model,
            ref_model=ref_model,
            opt=opt_rlaif,
            prompt_split=chat_train,
            cca_vocab=cca_vocab,
            dist_ctx=dist_ctx,
            rlaif_cfg=rlaif_cfg,
            cluster_cfg=cluster_cfg,
            metrics_fh=metrics_fh,
            seed=seed + 303,
        )

    final_chat_val = evaluate_split_bpb(
        model=model,
        split=chat_val,
        sources=sources,
        dist_ctx=dist_ctx,
        seq_len=int(sft_cfg["seq_len"]),
        batch_size=int(sft_cfg["micro_batch_size"]),
        max_docs=int(sft_cfg.get("val_max_docs", 0)),
    )
    final_pretrain_val = evaluate_split_bpb(
        model=model,
        split=pretrain_val,
        sources=sources,
        dist_ctx=dist_ctx,
        seq_len=int(cfg["pretrain"]["seq_len"]),
        batch_size=int(cfg["pretrain"]["micro_batch_size"]),
        max_docs=int(cfg["pretrain"].get("val_max_docs", 0)),
    )

    ckpt_stage2 = output_dir / "checkpoints" / "stage2_nanochat"
    if dist_ctx.rank == 0:
        save_checkpoint(
            ckpt_stage2,
            model,
            extra_meta={"stage": "nanochat_final", "chat_val": final_chat_val, "pretrain_val": final_pretrain_val},
        )
    barrier(dist_ctx)

    # Eval 2: End of Nanochat Unconstrained Rollouts & Unenclosure
    total_steps = pretrain_steps + sft_steps + rlaif_steps
    rollout_nanochat = evaluate_unconstrained_rollouts(
        phase="end_nanochat",
        step=total_steps,
        model=model,
        split=pretrain_val,
        sources=sources,
        cca_vocab=cca_vocab,
        dist_ctx=dist_ctx,
        eval_cfg=cfg["rollout_eval"],
        output_dir=output_dir,
        seed=seed,
    )
    if dist_ctx.rank == 0:
        metrics_fh.write(json.dumps({"event": "rollout_eval", **rollout_nanochat}) + "\n")
        metrics_fh.flush()
        print(
            f"[rollout end_nanochat] n={rollout_nanochat['total_rollouts']} crashes={rollout_nanochat['crash_count']} "
            f"valid_enc={100*rollout_nanochat['valid_enclosure_frac']:.1f}% "
            f"useful_sparse={100*rollout_nanochat['useful_sparsity_frac']:.1f}% "
            f"lifted_bytes={100*rollout_nanochat['premature_closure_lifted_byte_frac']:.2f}% "
            f"escapes={rollout_nanochat['escape_token_count']}",
            flush=True,
        )

        total_wall_sec = round(time.perf_counter() - t_run_start, 2)
        final_val_bpb = round(float(final_pretrain_val["bpb"]), 6)
        final_chat_val_bpb = round(float(final_chat_val["bpb"]), 6)
        pretrain_best_bpb = pretrain_res.get("best_val_bpb")
        best_val_bpb = (
            min(float(pretrain_best_bpb), final_val_bpb)
            if isinstance(pretrain_best_bpb, (int, float))
            else final_val_bpb
        )
        per_source_bpb = {
            str(src_name): round(float(src_rec["bpb"]), 6)
            for src_name, src_rec in final_pretrain_val["per_source"].items()
        }
        target_bpb_crossings = dict(pretrain_res.get("target_bpb_crossings", {}))
        total_raw_bytes_consumed = int(pretrain_res.get("raw_bytes_consumed", 0)) + int(
            sft_res.get("raw_bytes_consumed", 0)
        )
        total_tokens_consumed = int(pretrain_res.get("global_tokens_processed", 0)) + int(
            sft_res.get("global_tokens_processed", 0)
        )
        for thr in TARGET_BPB_THRESHOLDS:
            tkey = f"{thr:.1f}"
            if target_bpb_crossings.get(tkey) is None and final_val_bpb <= thr:
                target_bpb_crossings[tkey] = {
                    "target_bpb": thr,
                    "step": total_steps,
                    "val_bpb": final_val_bpb,
                    "wall_sec": total_wall_sec,
                    "raw_bytes_consumed": total_raw_bytes_consumed,
                    "tokens_consumed": total_tokens_consumed,
                }

        summary = {
            "run_name": run_name,
            "vocab_name": str(cfg["data"]["vocab_name"]),
            "engram_mode": str(model_cfg.engram_mode),
            "steps": total_steps,
            "wall_sec": total_wall_sec,
            "tok_per_sec": round(float(pretrain_res.get("tok_per_sec", 0.0)), 1),
            "final_val_bpb": final_val_bpb,
            "best_val_bpb": round(best_val_bpb, 6),
            "final_chat_val_bpb": final_chat_val_bpb,
            "per_source_bpb": per_source_bpb,
            "target_bpb_crossings": target_bpb_crossings,
            "world_size": dist_ctx.world_size,
            "gpu_cores_total": dist_ctx.world_size * int(cluster_cfg.get("gpu_cores_per_rank", 64)),
            "backend": dist_ctx.backend,
            "model_config": model_cfg._asdict(),
            "param_summary": p_summary,
            "peak_gpu_mem_gib": round(float(mx.get_peak_memory()) / float(1 << 30), 3),
            "stage1_pretrain": pretrain_res,
            "stage2a_nanochat_sft": sft_res,
            "stage2b_bricken_rlaif": rlaif_res,
            "final_pretrain_val": final_pretrain_val,
            "final_chat_val": final_chat_val,
            "rollout_trajectory": {
                "step_0_random": {k: v for k, v in rollout_step0.items() if k != "samples_rank0"},
                "end_pretrain": {k: v for k, v in rollout_pretrain.items() if k != "samples_rank0"},
                "end_nanochat": {k: v for k, v in rollout_nanochat.items() if k != "samples_rank0"},
            },
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        metrics_fh.close()
        print(f"=== Completed {run_name}; summary written to {output_dir / 'summary.json'} ===", flush=True)

    barrier(dist_ctx)


if __name__ == "__main__":
    main()
