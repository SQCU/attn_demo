"""Two-stage nanogptspeedrun -> nanochat trainer & on-policy CCA3 unenclosure evaluator.

Runs on Multi-GPU Apple M5 Ultra Metal 4 cluster (`world_size >= 2`, `mx.gpu`).
"""
from __future__ import annotations

import argparse
import array
from itertools import islice
import math
from pathlib import Path
import sys
import time
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mutils

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.artifact_publication import canonical_json_dumps, write_json_atomic
from src.data.header import MODALITY_ORDER, LiveCorpusLoader, ccctok, clodtok, mx_from_tensor_zero_copy
from src.literal_json import literal_json_loads
import torch
from src.models.cca_nanogpt_mlx import (
    CCANanoGPT,
    CCANanoGPTConfig,
    DistributedContext,
    MuonAdamW,
    OptimizerConfig,
    RolloutSample,
    barrier,
    broadcast_model_from_rank0,
    compute_top_p_logp_for_sequence,
    init_distributed_gpu,
    sample_unconstrained,
    save_checkpoint,
)

LN2 = math.log(2.0)
MAX_PHYSICAL_ROWS = 4
TARGET_BPB_THRESHOLDS: tuple[float, ...] = (6.0, 5.0, 4.5, 4.0, 3.5, 3.0)


class SourceInfo(NamedTuple):
    src_id: int
    name: str
    group: str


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
    pending: bool = False
    prefix_intact: bool = False


class BeamRolloutRecord(NamedTuple):
    sample: RolloutSample
    total_reward: float


# ---------------------------------------------------------------------------
# Buffer helpers (works on array.array, memoryview, bytes)
# ---------------------------------------------------------------------------

def _as_u16_list(x: Any) -> list[int]:
    if isinstance(x, list):
        return x
    if isinstance(x, (bytes, bytearray)):
        arr = array.array("H")
        arr.frombytes(x)
        return arr.tolist()
    if isinstance(x, array.array):
        return x.tolist()
    try:
        return memoryview(x).cast("H").tolist()
    except TypeError:
        return [int(v) for v in x.tolist()]


def _as_u8_list(x: Any) -> list[int]:
    if isinstance(x, (bytes, bytearray)):
        return list(x)
    try:
        return list(memoryview(x).cast("B"))
    except TypeError:
        return [int(v) for v in x.tolist()]


def _to_mx(x: Any, dtype: Any) -> mx.array | None:
    return mx_from_tensor_zero_copy(x, dtype)


class OnlineCCA3ScopeTracker:
    """Tracks causal pre_action_scope_t via native C++20 `clodtok.id_transducer`."""

    def __init__(self, initial_ids: list[int], cca_vocab: Any) -> None:
        self._id_tx = clodtok.id_transducer(cca_vocab)
        if initial_ids:
            self._id_tx.push_ids(array.array("H", (int(t) & 0xFFFF for t in initial_ids)).tobytes())

    def snapshot(self):
        return self._id_tx.snapshot()

    def step(self, emitted_token_id: int) -> int:
        pre_scope = int(self._id_tx.current_scope_u16)
        self._id_tx.push_id(int(emitted_token_id) & 0xFFFF)
        return pre_scope


def decode_cca3_rollout(
    sample: RolloutSample,
    cca_vocab: Any,
    prefix: Any,
    tracker: OnlineCCA3ScopeTracker,
    useful_ratio_threshold: float = 1.15,
) -> RolloutDecodeStats:
    """Parse in the original reader state and attribute outcomes only beyond the prompt."""
    escape_count = sum(tid < 0 or tid >= cca_vocab.size for tid in sample.gen_ids)
    try:
        forest = tracker.snapshot()
        outer_bytes = bytes(forest.outer_bytes())
    except Exception as exc:
        return RolloutDecodeStats(True, escape_count, 0, 0, False, False, 0, False, 0.0, 0, 0, 1.0, b"", f"{type(exc).__name__}: {exc}")

    cut = len(prefix.wire)
    wire_len = len(forest.wire) - cut
    lifted_bytes = 0
    gen_support, gen_values = set(), set()
    for sp in forest.spans:
        if sp.wire_hi <= cut:
            continue
        match int(sp.kind):
            case 0:
                lifted_bytes += sp.wire_hi - max(cut, sp.wire_lo)
            case 5:
                gen_support.add(sp.owner)
            case 6 if sp.wire_hi > sp.wire_lo:
                gen_values.add(sp.owner)

    enclosures = forest.enclosures
    prefix_intact = all(not e.intact or (i < len(enclosures) and enclosures[i].intact) for i, e in enumerate(prefix.enclosures))
    intact_cnt = 0
    max_ratio = 0.0
    useful_sparse = False
    for i in gen_values:
        enc = enclosures[i]
        occupied = int(enc.occ_count)
        if not (enc.complete and enc.intact and occupied > 0):
            continue
        intact_cnt += 1
        _, vals = forest.restore_enclosure_sparse(i)
        if i not in gen_support or occupied >= enc.extent or not any(vals):
            continue
        ratio = enc.extent / max(1, enc.wire_hi - enc.wire_lo)
        max_ratio = max(max_ratio, ratio)
        useful_sparse |= useful_ratio_threshold < ratio <= 64.0

    return RolloutDecodeStats(
        False, escape_count, intact_cnt,
        sum(e.wire_hi > cut or e.wire_lo >= cut for e in enclosures),
        intact_cnt > 0, bool(forest.strict_valid), int(forest.lifted_count - prefix.lifted_count),
        useful_sparse, max_ratio, lifted_bytes, wire_len, lifted_bytes / max(1, wire_len),
        outer_bytes, "", bool(forest.pending), prefix_intact,
    )


def evaluate_split_bpb(
    model: CCANanoGPT,
    loader: LiveCorpusLoader,
    sources: dict[int, SourceInfo],
    dist_ctx: DistributedContext,
    seq_len: int,
    batch_size: int,
    max_docs: int,
    is_chat: bool = False,
) -> dict[str, Any]:
    """Evaluate cross-entropy nats/token, top-1 accuracy and exact BPB across curriculum sources."""
    split_name = "chat_val" if is_chat else "pretrain_val"
    docs = loader.iter_documents(rank=dist_ctx.rank, world_size=dist_ctx.world_size,
                                 split="holdout", is_chat=is_chat, stop=max_docs)
    positions = {sid: i for i, sid in enumerate(sources)}
    n_sources = len(sources)
    sum_nll = [0.0] * n_sources
    sum_toks = [0] * n_sources
    sum_corr = [0] * n_sources
    sum_bytes = [0] * n_sources
    seen = [[0.0] * len(MODALITY_ORDER) for _ in range(n_sources)]

    def windows():
        for doc in docs:
            sidx = positions[doc.src_id]
            seen[sidx][MODALITY_ORDER.index(doc.modality)] = 1.0
            ids_t = torch.frombuffer(doc.ids_u16, dtype=torch.uint16)
            scs_t = torch.frombuffer(doc.scopes_u16, dtype=torch.uint16)
            msk_t = torch.frombuffer(doc.loss_mask_u8, dtype=torch.uint8).to(torch.float32)
            scored = doc.raw_bytes
            if doc.modality == "chat":
                forest = clodtok.detokenize_ids(doc.ids_u16, loader.vocab)
                kids = [e for e in forest.enclosures if e.parent == 0]
                if not forest.strict_valid or len(kids) != 2 or kids[0].extent + kids[1].extent != scored:
                    raise ValueError(f"Invalid CHAT response at ordinal {doc.ordinal}")
                scored = kids[1].extent
            sum_bytes[sidx] += scored
            n_tok = int(ids_t.numel())
            for lo in range(0, max(0, n_tok - 1), seq_len):
                take = min(seq_len, n_tok - 1 - lo)
                if lo + take >= doc.prompt_tok_len:
                    yield sidx, ids_t[lo:lo + take], ids_t[lo + 1:lo + take + 1], scs_t[lo:lo + take], msk_t[lo + 1:lo + take + 1], take

    batches = windows()
    while chunk := list(islice(batches, min(batch_size, MAX_PHYSICAL_ROWS))):
        bsz = len(chunk)
        width = max(row[5] for row in chunk)
        x_t = torch.zeros((bsz, width), dtype=torch.uint16)
        y_t = torch.zeros((bsz, width), dtype=torch.uint16)
        sc_t = torch.zeros((bsz, width), dtype=torch.uint16)
        m_t = torch.zeros((bsz, width), dtype=torch.float32)
        for ri, (_, rx, ry, rsc, rm, take) in enumerate(chunk):
            x_t[ri, :take].copy_(rx)
            y_t[ri, :take].copy_(ry)
            sc_t[ri, :take].copy_(rsc)
            m_t[ri, :take].copy_(rm)
        x_ids = _to_mx(x_t, mx.uint16)
        y_ids = _to_mx(y_t, mx.uint16)
        x_sc = _to_mx(sc_t, mx.uint16)
        x_msk = _to_mx(m_t, mx.float32)

        logits = model(x_ids, scopes=x_sc)
        yi = y_ids.astype(mx.int32)
        row_nll = mx.sum(nn.losses.cross_entropy(logits, yi, reduction="none") * x_msk, axis=1)
        row_tok = mx.sum(x_msk, axis=1)
        row_corr = mx.sum((mx.argmax(logits, axis=-1) == yi).astype(mx.float32) * x_msk, axis=1)
        batch_stats = mx.stack([row_nll, row_tok, row_corr], axis=1)
        mx.eval(batch_stats)
        for (sidx, *_), (nll_v, tok_v, cor_v) in zip(chunk, batch_stats.tolist(), strict=True):
            sum_nll[sidx] += float(nll_v)
            sum_toks[sidx] += int(tok_v)
            sum_corr[sidx] += int(cor_v)

    counts = sum_toks + sum_corr + sum_bytes
    local = sum_nll + [v & 65535 for v in counts] + [v >> 16 for v in counts]
    cstream = mx.cpu if dist_ctx.backend == "ring" else None
    reduced = mx.distributed.all_sum(mx.array(local, dtype=mx.float32), group=dist_ctx.group, stream=cstream).tolist()
    g_nll = reduced[:n_sources]
    totals = [int(lo) + (int(hi) << 16) for lo, hi in zip(reduced[n_sources:4 * n_sources], reduced[4 * n_sources:], strict=True)]
    g_tok, g_cor, g_byt = totals[:n_sources], totals[n_sources:2 * n_sources], totals[2 * n_sources:]
    if not sum(g_byt):
        raise ValueError(f"No scored bytes in {split_name}")

    per_source: dict[str, dict[str, Any]] = {}
    group_totals: dict[str, list[float]] = {"webtext": [0.0] * 4, "multimodal_media": [0.0] * 4}
    tot_nll = tot_tok = tot_cor = tot_byt = 0.0
    observed = mx.distributed.all_sum(mx.array(seen, dtype=mx.float32), group=dist_ctx.group, stream=cstream).tolist()
    for sid, info in enumerate(sources.values()):
        nll_s, tok_s, cor_s, byt_s = g_nll[sid], g_tok[sid], g_cor[sid], g_byt[sid]
        tot_nll += nll_s; tot_tok += tok_s; tot_cor += cor_s; tot_byt += byt_s
        if info.group in group_totals:
            gt = group_totals[info.group]
            gt[0] += nll_s; gt[1] += tok_s; gt[2] += cor_s; gt[3] += byt_s
        per_source[info.name] = {
            "src_id": info.src_id, "group": info.group,
            "modality": ", ".join(m for m, n in zip(MODALITY_ORDER, observed[sid], strict=True) if n),
            "tokens": tok_s, "raw_bytes": byt_s, "nats_per_tok": nll_s / max(1.0, tok_s),
            "bpb": (nll_s / LN2) / max(1.0, byt_s), "acc": cor_s / max(1.0, tok_s),
        }
    return {
        "split": split_name,
        "bpb_denominator": "response bytes for CHAT, raw field bytes for media" if is_chat else "raw source bytes",
        "tokens": tot_tok, "raw_bytes": tot_byt, "nats_per_tok": tot_nll / max(1.0, tot_tok),
        "bpb": (tot_nll / LN2) / max(1.0, tot_byt),
        "uniform_bpb": tot_tok * math.log2(model.cfg.vocab_size) / max(1.0, tot_byt),
        "acc": tot_cor / max(1.0, tot_tok),
        "groups": {gn: {"tokens": gt, "raw_bytes": gb, "nats_per_tok": gn_ / max(1.0, gt),
                        "bpb": (gn_ / LN2) / max(1.0, gb), "acc": gc / max(1.0, gt)}
                   for gn, (gn_, gt, gc, gb) in group_totals.items()},
        "per_source": per_source,
    }


def _score_completion_under_prompt(
    model: CCANanoGPT,
    prompt_ids: list[int],
    prompt_scopes: list[int],
    gen_ids: tuple[int, ...],
    gen_scopes: tuple[int, ...],
    temperature: float,
    top_p: float,
) -> mx.array:
    """Differentiable per-token logp of recorded `gen_ids` without retokenizing."""
    x_ids = mx.array([[*prompt_ids, *gen_ids][:-1]], dtype=mx.uint16)
    x_sc = mx.array([[*prompt_scopes, *gen_scopes][:-1]], dtype=mx.uint16)
    act_logits = model(x_ids, scopes=x_sc, logit_start=len(prompt_ids) - 1)[0]
    return compute_top_p_logp_for_sequence(act_logits, mx.array(list(gen_ids), dtype=mx.uint16), temperature=temperature, top_p=top_p)


def evaluate_unconstrained_rollouts(
    phase: str,
    step: int,
    model: CCANanoGPT,
    loader: LiveCorpusLoader,
    cca_vocab: Any,
    dist_ctx: DistributedContext,
    eval_cfg: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Unconstrained autoregressive rollouts across Text/Image/Audio/Motion."""
    modalities = ("text", "image", "audio", "motion")
    n_per_mod = int(eval_cfg.get("n_prompts_per_modality", 8))
    max_new = int(eval_cfg.get("max_new_tokens", 128))
    prompt_len = min(int(eval_cfg.get("prompt_len", 256)), model.cfg.max_seq_len - max_new)
    temperature = float(eval_cfg.get("temperature", 0.9))
    top_p = float(eval_cfg.get("top_p", 1.0))
    useful_thresh = float(eval_cfg.get("useful_sparsity_ratio_threshold", 1.15))
    save_samples = int(eval_cfg.get("save_samples_per_modality", 4))

    rank_items = (
        doc for mod in modalities
        for doc in loader.iter_documents(rank=dist_ctx.rank, world_size=dist_ctx.world_size,
                                         split="holdout", modality=mod, stop=n_per_mod)
    )
    mod_idx = {m: i for i, m in enumerate(modalities)}
    n_stats = 18
    local_acc = [0.0] * (len(modalities) * n_stats)
    saved = dict.fromkeys(modalities, 0)
    rank_samples: list[dict[str, Any]] = []
    artifacts_dir = output_dir / "artifacts" / phase
    if dist_ctx.rank == 0:
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    for doc in rank_items:
        ids_all, sc_all = _as_u16_list(doc.ids_u16), _as_u16_list(doc.scopes_u16)
        p_hi = min(prompt_len, len(ids_all) // 2)
        p_ids, p_sc = ids_all[:p_hi], sc_all[:p_hi]
        tracker = OnlineCCA3ScopeTracker(p_ids, cca_vocab)
        prefix = tracker.snapshot()
        rollout = sample_unconstrained(model=model, prompt_ids=p_ids, prompt_scopes=p_sc, max_new_tokens=max_new,
                                       temperature=temperature, top_p=top_p, scope_stepper=tracker.step)
        dec = decode_cca3_rollout(rollout, cca_vocab, prefix, tracker, useful_thresh)
        model_lp = _score_completion_under_prompt(model, p_ids, p_sc, rollout.gen_ids, rollout.gen_scopes, 1.0, 1.0)
        behavior_nll = -math.fsum(rollout.behavior_logps)
        ref_hi = min(p_hi + max_new, len(ids_all))
        ref_ids = tuple(ids_all[p_hi:ref_hi])
        ref_lp = _score_completion_under_prompt(model, p_ids, p_sc, ref_ids, tuple(sc_all[p_hi:ref_hi]), 1.0, 1.0)
        model_nll, ref_nll = (-mx.stack([mx.sum(model_lp), mx.sum(ref_lp)])).tolist()
        base = mod_idx[doc.modality] * n_stats
        for i, v in enumerate((
            1, dec.crashed, dec.has_valid_enclosure, dec.strict_valid, dec.intact_enclosures, dec.useful_sparsity,
            dec.lifted_bytes, dec.escape_token_count, dec.lifted_count, dec.prefix_intact, len(dec.outer_bytes),
            dec.pending, dec.lifted_count > 0, behavior_nll, model_nll, dec.total_wire_bytes, ref_nll, len(ref_ids),
        )):
            local_acc[base + i] += v
        if dist_ctx.rank == 0 and saved[doc.modality] < save_samples:
            saved[doc.modality] += 1
            art_path = artifacts_dir / f"{doc.modality}_{doc.source}_doc{doc.ordinal}.bin"
            art_path.write_bytes(dec.outer_bytes)
            rank_samples.append({
                "modality": doc.modality, "source": doc.source, "parent_id": doc.parent_id, "ordinal": doc.ordinal,
                "prompt_tokens": len(rollout.prompt_ids), "gen_tokens": len(rollout.gen_ids),
                "crashed": dec.crashed, "escape_token_count": dec.escape_token_count,
                "prefix_intact": dec.prefix_intact, "pending": dec.pending,
                "behavior_logp": -behavior_nll, "model_logp": -model_nll, "heldout_logp": -ref_nll, "heldout_ids": ref_ids,
                **rollout._asdict(),
                "intact_enclosures": dec.intact_enclosures, "total_enclosures": dec.total_enclosures,
                "strict_valid": dec.strict_valid, "lifted_count": dec.lifted_count, "useful_sparsity": dec.useful_sparsity,
                "max_sparsity_ratio": round(dec.max_sparsity_ratio, 4),
                "premature_closure_lifted_byte_frac": round(dec.premature_closure_lifted_byte_frac, 6),
                "outer_bytes_len": len(dec.outer_bytes), "artifact_file": str(art_path.relative_to(output_dir)),
                "outer_preview_utf8": dec.outer_bytes[:400].decode("utf-8", errors="replace") if doc.modality == "text" else "",
                "outer_head_hex": dec.outer_bytes[:32].hex(),
            })

    cstream = mx.cpu if dist_ctx.backend == "ring" else None
    red = mx.distributed.all_sum(mx.array(local_acc, dtype=mx.float32), group=dist_ctx.group, stream=cstream)
    mx.eval(red)
    vals = red.tolist()

    def summarize(row):
        (cnt, crashes, valid, strict, intact, sparse, lifted, escapes, lifts,
         prefix_ok, recovered, pending, unenclosed, b_nll, m_nll, wire, r_nll, r_cnt) = row
        n = max(1, cnt)
        return {
            "total_rollouts": int(cnt), "n_rollouts": int(cnt), "crash_count": int(crashes), "exception_count": int(crashes),
            "valid_enclosure_frac": valid / n, "strict_valid_frac": strict / n, "strict_valid_rate": strict / n,
            "mean_intact_enclosures": intact / n, "mean_lifted_count": lifts / n, "prefix_intact_frac": prefix_ok / n,
            "pending_frac": pending / n, "unenclosure_rate": unenclosed / n, "useful_sparsity_frac": sparse / n,
            "useful_sparsity": sparse / n, "p_useful_given_valid": sparse / valid if valid else None,
            "premature_closure_lifted_byte_frac": lifted / max(1, wire), "mean_bytes_recovered": recovered / n,
            "escape_token_count": int(escapes), "behavior_nats_per_token": b_nll / (n * max_new),
            "model_nats_per_token": m_nll / (n * max_new), "heldout_conditional_nats_per_token": r_nll / r_cnt if r_cnt else None,
        }

    rows = [vals[b:b + n_stats] for b in range(0, len(vals), n_stats)]
    summary = {"phase": phase, "step": int(step), "temperature": temperature, "top_p": top_p,
               **summarize(map(sum, zip(*rows, strict=True))),
               "by_modality": {m: summarize(r) for m, r in zip(modalities, rows, strict=True)},
               "samples_rank0": rank_samples}
    if dist_ctx.rank == 0:
        write_json_atomic(output_dir / f"rollouts_{phase}.json", summary, indent=2)
    if summary["crash_count"] or summary["escape_token_count"]:
        raise RuntimeError(f"[{phase}] crashes={summary['crash_count']}, escapes={summary['escape_token_count']}")
    return summary


def _emit_metric(metrics_fh: Any, record: dict[str, Any]) -> None:
    metrics_fh.write(canonical_json_dumps(record) + "\n")
    metrics_fh.flush()


def _log_rollout_eval(phase: str, summary: dict[str, Any], dist_ctx: DistributedContext, metrics_fh: Any) -> None:
    if dist_ctx.rank != 0:
        return
    _emit_metric(metrics_fh, {"event": "rollout_eval", **summary})
    print(f"[rollout {phase}] n={summary['total_rollouts']} crashes={summary['crash_count']} "
          f"valid_enc={100 * summary['valid_enclosure_frac']:.1f}% useful_sparse={100 * summary['useful_sparsity_frac']:.1f}% "
          f"lifted_bytes={100 * summary['premature_closure_lifted_byte_frac']:.2f}% escapes={summary['escape_token_count']}", flush=True)


def _accumulate(total, grads):
    return mutils.tree_map(lambda g: g.astype(mx.float32), grads) if total is None else mutils.tree_map(lambda a, g: a + g.astype(mx.float32), total, grads)


def _sync_gradients(grads, dist_ctx: DistributedContext, scale: float):
    scaled = mutils.tree_map(lambda g: (g * scale).astype(mx.bfloat16), grads)
    mx.eval(scaled)
    if dist_ctx.backend != "ring":
        avg = nn.average_gradients(scaled, group=dist_ctx.group, all_reduce_size=32 * 1024 ** 2)
        mx.eval(avg)
        return avg
    flat = mutils.tree_flatten(scaled)
    inv_n = 1.0 / float(dist_ctx.world_size)
    out_flat: list[tuple[str, mx.array]] = []
    chunk_bytes = 16 * 1024 ** 2
    i, n = 0, len(flat)
    with mx.stream(mx.cpu):
        while i < n:
            j, tot_b, acc_elems = i, 0, 0
            parts: list[mx.array] = []
            offs: list[int] = []
            while j < n and (j == i or tot_b + flat[j][1].nbytes <= chunk_bytes):
                if parts:
                    offs.append(acc_elems)
                arr = flat[j][1]
                parts.append(arr.reshape(-1))
                acc_elems += arr.size
                tot_b += arr.nbytes
                j += 1
            big = parts[0] if len(parts) == 1 else mx.concatenate(parts)
            red = mx.distributed.all_sum(big, group=dist_ctx.group, stream=mx.cpu) * mx.array(inv_n, dtype=big.dtype)
            mx.eval(red)
            splits = [red] if len(parts) == 1 else mx.split(red, offs)
            for k_off, sp in enumerate(splits):
                nm, orig = flat[i + k_off]
                out_flat.append((nm, sp.reshape(orig.shape)))
            mx.eval([x[1] for x in out_flat[i:j]])
            i = j
    return mutils.tree_unflatten(out_flat)


def _update_crossings(crossings: dict[str, dict[str, Any] | None], bpb: float, step: int, wall_sec: float, raw_bytes: int, tokens: int) -> None:
    for thr in TARGET_BPB_THRESHOLDS:
        tkey = f"{thr:.1f}"
        if crossings.get(tkey) is None and bpb <= thr:
            crossings[tkey] = {"target_bpb": thr, "step": step, "val_bpb": round(bpb, 6),
                               "wall_sec": round(wall_sec, 3), "raw_bytes_consumed": raw_bytes, "tokens_consumed": tokens}


def run_supervised_stage(
    stage_name: str,
    model: CCANanoGPT,
    opt: MuonAdamW,
    loader: LiveCorpusLoader,
    is_chat: bool,
    sources: dict[int, SourceInfo],
    dist_ctx: DistributedContext,
    stage_cfg: dict[str, Any],
    cluster_cfg: dict[str, Any],
    metrics_fh: Any,
) -> dict[str, Any]:
    steps, micro_bs, seq_len = int(stage_cfg["steps"]), int(stage_cfg["micro_batch_size"]), int(stage_cfg["seq_len"])
    grad_accum, val_max_docs = int(stage_cfg["grad_accum_steps"]), int(stage_cfg["val_max_docs"])
    log_interval = int(stage_cfg.get("log_interval", 10))
    eval_interval = int(stage_cfg.get("eval_interval", max(1, steps)))
    gpu_cores_total = dist_ctx.world_size * int(cluster_cfg.get("gpu_cores_per_rank", 64))
    roof_tflops_total = float(dist_ctx.world_size) * float(cluster_cfg.get("gpu_bf16_tflops_per_rank", 100.0))
    flops_per_tok = model.estimate_train_flops_per_token(seq_len)
    global_tokens_per_step = dist_ctx.world_size * micro_bs * grad_accum * seq_len
    rows = grad_accum * micro_bs
    physical = max(n for n in range(1, min(micro_bs, MAX_PHYSICAL_ROWS) + 1) if rows % n == 0)
    packer = loader.iter_windows(stage_cfg.get("start_ordinal", 0), dist_ctx.rank, dist_ctx.world_size, physical, seq_len, is_chat=is_chat)

    def microbatch_loss(mdl, x_ids, y_ids, x_sc, x_doc, x_msk):
        return mx.sum(nn.losses.cross_entropy(mdl(x_ids, scopes=x_sc, doc_ids=x_doc), y_ids.astype(mx.int32), reduction="none") * x_msk)

    loss_and_grad_fn = nn.value_and_grad(model, microbatch_loss)
    mx.reset_peak_memory()
    crossings: dict[str, dict[str, Any] | None] = {f"{thr:.1f}": None for thr in TARGET_BPB_THRESHOLDS}
    t_stage_start = time.perf_counter()
    total_step_wall = 0.0
    cum_raw_bytes = 0.0

    initial_val = evaluate_split_bpb(model, loader, sources, dist_ctx, seq_len, micro_bs, val_max_docs, is_chat)
    if dist_ctx.rank == 0:
        _emit_metric(metrics_fh, {"event": "val_eval", "stage": stage_name, "step": 0, **initial_val})
    last_val, best_val_bpb = initial_val, float(initial_val["bpb"])
    _update_crossings(crossings, best_val_bpb, 0, 0.0, 0, 0)

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        accum_grads = None
        loss_sum = mx.array(0.0, dtype=mx.float32)
        local_raw_bytes = 0.0
        local_targets = 0
        for _ in range(rows // physical):
            batch = next(packer)
            local_raw_bytes += batch.raw_bytes
            local_targets += batch.valid_tokens
            if not batch.valid_tokens:
                continue
            loss_val, grads = loss_and_grad_fn(
                model, *(_to_mx(x, dt) for x, dt in zip(batch[:5], (mx.uint16, mx.uint16, mx.uint16, mx.int32, mx.float32), strict=True))
            )
            accum_grads = _accumulate(accum_grads, grads)
            loss_sum = loss_sum + loss_val
            mx.eval(loss_sum, accum_grads)
            del grads

        t_ar0 = time.perf_counter()
        cstream = mx.cpu if dist_ctx.backend == "ring" else None
        s_vec = mx.stack([loss_sum, mx.array(float(local_targets)), mx.array(local_raw_bytes)])
        mx.eval(s_vec)
        nll_sum, targets, raw_bytes = mx.distributed.all_sum(
            s_vec, group=dist_ctx.group, stream=cstream
        ).tolist()
        cum_raw_bytes += raw_bytes
        if not targets:
            total_step_wall += time.perf_counter() - t0
            continue
        if accum_grads is None:
            accum_grads = mutils.tree_map(mx.zeros_like, model.trainable_parameters())
        avg_grads = _sync_gradients(accum_grads, dist_ctx, dist_ctx.world_size / targets)
        del accum_grads
        allreduce_ms = (time.perf_counter() - t_ar0) * 1000.0
        lr_mult, grad_norm = opt.step(model, avg_grads)
        del avg_grads
        step_wall_s = time.perf_counter() - t0
        total_step_wall += step_wall_s
        toks_per_sec = float(global_tokens_per_step) / max(step_wall_s, 1e-6)
        mfu_est = (toks_per_sec * flops_per_tok) / (roof_tflops_total * 1e12)
        peak_mem_gib = float(mx.get_peak_memory()) / float(1 << 30)

        if dist_ctx.rank == 0 and (step == 1 or step % log_interval == 0 or step == steps):
            _emit_metric(metrics_fh, {
                "event": "train_step", "stage": stage_name, "step": step, "total_steps": steps,
                "loss_nats": round(nll_sum / targets, 6), "scored_targets": int(targets),
                "lr_mult": round(lr_mult, 6), "grad_norm": round(grad_norm, 6),
                "world_size": dist_ctx.world_size, "gpu_cores_total": gpu_cores_total,
                "global_tokens_per_step": global_tokens_per_step, "cum_raw_bytes": int(round(cum_raw_bytes)),
                "tokens_per_sec": round(toks_per_sec, 1), "mfu_est": round(mfu_est, 4),
                "peak_gpu_mem_gib": round(peak_mem_gib, 3), "step_wall_ms": round(step_wall_s * 1000.0, 2),
                "allreduce_ms": round(allreduce_ms, 2),
            })
            print(f"[{stage_name} {step:>4}/{steps}] loss={nll_sum / targets:.4f} tok/s={toks_per_sec:,.0f} "
                  f"mfu={100 * mfu_est:.1f}% mem={peak_mem_gib:.2f}GiB wall={step_wall_s * 1000:.1f}ms "
                  f"ar={allreduce_ms:.1f}ms gnorm={grad_norm:.2f}", flush=True)

        if step % eval_interval == 0 or step == steps:
            last_val = evaluate_split_bpb(model, loader, sources, dist_ctx, seq_len, micro_bs, val_max_docs, is_chat)
            cur_bpb = float(last_val["bpb"])
            best_val_bpb = min(best_val_bpb, cur_bpb)
            _update_crossings(crossings, cur_bpb, step, time.perf_counter() - t_stage_start,
                              int(round(cum_raw_bytes)), step * global_tokens_per_step)
            if dist_ctx.rank == 0:
                _emit_metric(metrics_fh, {"event": "val_eval", "stage": stage_name, "step": step, **last_val})
                print(f"  [val {last_val['split']} @ step {step}] total_bpb={cur_bpb:.4f} "
                      f"(nats={last_val['nats_per_tok']:.4f} acc={100 * last_val['acc']:.2f}%) | "
                      f"webtext={last_val['groups']['webtext']['bpb']:.4f} | media={last_val['groups']['multimodal_media']['bpb']:.4f}", flush=True)

    return {
        "stage": stage_name, "steps": steps, "wall_seconds": round(time.perf_counter() - t_stage_start, 2),
        "train_step_wall_seconds": round(total_step_wall, 2),
        "global_tokens_processed": steps * global_tokens_per_step,
        "raw_bytes_consumed": int(round(cum_raw_bytes)),
        "tok_per_sec": round(float(steps * global_tokens_per_step) / max(total_step_wall, 1e-6), 1) if steps > 0 else 0.0,
        "best_val_bpb": round(best_val_bpb, 6), "target_bpb_crossings": crossings,
        "initial_val": initial_val, "final_val": last_val,
    }


def _beam_prompts(doc, vocab, max_prompt, coarse_frac):
    """Nested evidence only; never disclose a target or append a synthetic close."""
    end = min(max_prompt, doc.prompt_tok_len)
    ids, scopes = _as_u16_list(doc.ids_u16)[:end], _as_u16_list(doc.scopes_u16)[:end]
    prefix = OnlineCCA3ScopeTracker(ids, vocab).snapshot()
    wire = prefix.wire
    boundaries = [e.wire_hi for e in prefix.enclosures if e.complete and e.intact and e.wire_hi < len(wire)]
    cut = round(len(ids) * coarse_frac)
    if boundaries:
        idx = max(0, min(len(boundaries) - 1, round(coarse_frac * len(boundaries)) - 1))
        cut = len(clodtok.encode_ids(ccctok.detokenize(wire[:sorted(boundaries)[idx]]), vocab)) // 2
    cut = max(1, min(len(ids) - 1, cut))
    return (ids[:cut], scopes[:cut]), (ids, scopes)


def run_bricken_beam_rlaif_stage(
    model: CCANanoGPT,
    ref_model: CCANanoGPT,
    opt: MuonAdamW,
    loader: LiveCorpusLoader,
    cca_vocab: Any,
    dist_ctx: DistributedContext,
    rlaif_cfg: dict[str, Any],
    cluster_cfg: dict[str, Any],
    metrics_fh: Any,
) -> dict[str, Any]:
    """On-policy Bricken-Beam RLAIF / MI policy-gradient stage with exact replay check."""
    steps = int(rlaif_cfg["steps"])
    groups_per_rank = int(rlaif_cfg.get("groups_per_rank_per_step", 2))
    n_beams, k_per_beam = int(rlaif_cfg.get("n_beams", 2)), int(rlaif_cfg.get("k_per_beam", 2))
    if n_beams != 2 or k_per_beam < 2:
        raise ValueError(f"Bricken-Beam RLOO requires n_beams==2 and k_per_beam>=2, got {n_beams}, {k_per_beam}")
    coarse_frac = float(rlaif_cfg.get("coarse_prompt_frac", 0.5))
    max_new = int(rlaif_cfg.get("max_new_tokens", 96))
    max_prompt = min(int(rlaif_cfg.get("max_prompt_tokens", 256)), model.cfg.max_seq_len - max_new)
    useful_threshold = float(rlaif_cfg["useful_sparsity_ratio_threshold"])
    judge_weight = float(rlaif_cfg["judge_weight"])
    temperature, top_p = float(rlaif_cfg.get("temperature", 0.9)), float(rlaif_cfg.get("top_p", 0.95))
    mi_weight, struct_weight = float(rlaif_cfg.get("mi_weight", 1.0)), float(rlaif_cfg.get("struct_weight", 0.5))
    kl_beta, ratio_tol = float(rlaif_cfg.get("kl_beta", 0.02)), float(rlaif_cfg.get("ratio_tol", 0.02))
    log_interval = int(rlaif_cfg.get("log_interval", 5))
    rho = 1.0 / float(n_beams)
    row_weight = rho / float(k_per_beam)
    gpu_cores_total = dist_ctx.world_size * int(cluster_cfg.get("gpu_cores_per_rank", 64))
    rank_docs = loader.iter_documents(rank=dist_ctx.rank, world_size=dist_ctx.world_size,
                                      is_chat=True, stop=steps * groups_per_rank * dist_ctx.world_size)
    t_stage_start = time.perf_counter()
    worst_ratio_err = final_mean_mi = final_mean_reward = 0.0

    def replay(mdl, sample, credit):
        lp = _score_completion_under_prompt(mdl, *sample[:4], temperature, top_p)
        err = mx.max(mx.abs(mx.exp(lp - mx.array(sample.behavior_logps, dtype=mx.float32)) - 1.0))
        return -credit * mx.sum(lp), mx.where(mx.isfinite(err), err, math.inf)

    loss_and_grad = nn.value_and_grad(model, replay)
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        batch_rows, totals = [], [0.0] * 7
        for _ in range(groups_per_rank):
            prompts = _beam_prompts(next(rank_docs), cca_vocab, max_prompt, coarse_frac)
            for b_idx, (ids, scopes) in enumerate(prompts):
                records = []
                prefill = model.forward_with_cache(mx.array([ids], dtype=mx.uint16), mx.array([scopes], dtype=mx.uint16), logit_start=-1)
                for _ in range(k_per_beam):
                    tracker = OnlineCCA3ScopeTracker(ids, cca_vocab)
                    prefix = tracker.snapshot()
                    sample = sample_unconstrained(model, ids, scopes, max_new, temperature, top_p, tracker.step, prefill=prefill)
                    dec = decode_cca3_rollout(sample, cca_vocab, prefix, tracker, useful_threshold)
                    if dec.crashed or dec.escape_token_count:
                        raise RuntimeError(f"CCA3 rollout failed: {dec.error_msg}, escapes={dec.escape_token_count}")
                    other_ids, other_sc = prompts[1 - b_idx]
                    other = OnlineCCA3ScopeTracker(other_ids, cca_vocab)
                    other_gen_sc = tuple(other.step(tid) for tid in sample.gen_ids)
                    other_lp = _score_completion_under_prompt(model, other_ids, other_sc, sample.gen_ids, other_gen_sc, temperature, top_p)
                    ref_lp = _score_completion_under_prompt(ref_model, ids, scopes, sample.gen_ids, sample.gen_scopes, temperature, 1.0)
                    teacher_lp = ref_lp if b_idx == 1 else _score_completion_under_prompt(ref_model, other_ids, other_sc, sample.gen_ids, other_gen_sc, temperature, 1.0)
                    sibling, ref, judge = mx.stack([mx.sum(other_lp), mx.sum(ref_lp), mx.mean(teacher_lp)]).tolist()
                    focal = math.fsum(sample.behavior_logps)
                    delta = sibling - focal
                    mi = -(math.log(rho) + max(delta, 0.0) + math.log1p(math.exp(-abs(delta)))) / LN2
                    structure = 0.5 * dec.has_valid_enclosure + float(dec.useful_sparsity) - dec.premature_closure_lifted_byte_frac
                    kl = focal - ref
                    reward = mi_weight * mi + struct_weight * structure + judge_weight * judge - kl_beta * kl
                    records.append(BeamRolloutRecord(sample, reward))
                    for i, v in enumerate((mi, structure, reward, dec.useful_sparsity, dec.premature_closure_lifted_byte_frac, judge, kl)):
                        totals[i] += row_weight * v / groups_per_rank
                rsum = math.fsum(r.total_reward for r in records)
                for r in records:
                    batch_rows.append((r.sample, row_weight * (r.total_reward - (rsum - r.total_reward) / (k_per_beam - 1))))

        accum, max_err = None, mx.array(0.0)
        for sample, credit in batch_rows:
            (_, err), grads = loss_and_grad(model, sample, credit)
            max_err = mx.maximum(max_err, err)
            accum = _accumulate(accum, grads)
            mx.eval(max_err, accum)
            del grads
        t_ar0 = time.perf_counter()
        cstream = mx.cpu if dist_ctx.backend == "ring" else None
        r_vec = mx.concatenate([mx.array(totals, dtype=mx.float32), mx.where(mx.arange(dist_ctx.world_size) == dist_ctx.rank, max_err, 0.0)])
        mx.eval(r_vec)
        reduced = mx.distributed.all_sum(
            r_vec,
            group=dist_ctx.group,
            stream=cstream,
        ).tolist()
        g_ratio_err = max(reduced[7:])
        worst_ratio_err = max(worst_ratio_err, g_ratio_err)
        if not math.isfinite(g_ratio_err) or g_ratio_err > ratio_tol:
            raise RuntimeError(f"Token-in-token-out replay drift {g_ratio_err:.6g} exceeds {ratio_tol}")
        g_mi, g_struct, g_rew, g_sparse, g_lifted, g_judge, g_kl = (v / dist_ctx.world_size for v in reduced[:7])
        avg_grads = _sync_gradients(accum, dist_ctx, 1.0 / groups_per_rank)
        del accum
        allreduce_ms = (time.perf_counter() - t_ar0) * 1000.0
        lr_mult, grad_norm = opt.step(model, avg_grads)
        del avg_grads
        step_wall_s = time.perf_counter() - t0
        final_mean_mi, final_mean_reward = g_mi, g_rew
        if dist_ctx.rank == 0 and (step == 1 or step % log_interval == 0 or step == steps):
            _emit_metric(metrics_fh, {
                "event": "rlaif_step", "stage": "bricken_rlaif", "step": step, "total_steps": steps,
                "mi_bits": round(g_mi, 5), "mi_observation": "sampled_token_ids",
                "teacher_nats_per_token": round(-g_judge, 6), "sampled_sequence_kl_nats": round(g_kl, 6),
                "struct_reward": round(g_struct, 5), "total_reward": round(g_rew, 5),
                "useful_sparsity_frac": round(g_sparse, 4), "lifted_byte_frac": round(g_lifted, 5),
                "max_tito_ratio_err": round(g_ratio_err, 6), "lr_mult": round(lr_mult, 6),
                "grad_norm": round(grad_norm, 5), "world_size": dist_ctx.world_size,
                "gpu_cores_total": gpu_cores_total, "peak_gpu_mem_gib": round(float(mx.get_peak_memory()) / float(1 << 30), 3),
                "step_wall_ms": round(step_wall_s * 1000.0, 2), "allreduce_ms": round(allreduce_ms, 2),
            })
            print(f"[bricken_rlaif {step:>3}/{steps}] MI={g_mi:.4f}b struct={g_struct:.3f} R={g_rew:.3f} "
                  f"sparse={100 * g_sparse:.1f}% lifted={100 * g_lifted:.2f}% max|r-1|={g_ratio_err:.2e} "
                  f"wall={step_wall_s * 1000:.0f}ms", flush=True)
    return {"stage": "bricken_rlaif", "steps": steps, "wall_seconds": round(time.perf_counter() - t_stage_start, 2),
            "final_mi_bits": round(final_mean_mi, 5), "final_reward": round(final_mean_reward, 5),
            "worst_tito_ratio_err": worst_ratio_err, "ratio_tol": ratio_tol}


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-GPU M5 Ultra CCA3 nanogptspeedrun -> nanochat trainer")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--revision", type=str)
    ap.add_argument("--metadata-sha256", type=str)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--vocab-name", type=str, default=None)
    ap.add_argument("--engram-mode", type=str, default=None, choices=("none", "serial", "dual", "dual_mixed"))
    ap.add_argument("--pretrain-steps", type=int, default=None)
    ap.add_argument("--sft-steps", type=int, default=None)
    ap.add_argument("--rlaif-steps", type=int, default=None)
    args = ap.parse_args()

    cfg = literal_json_loads(args.config.read_text(encoding="utf-8"))
    for attr, section, key in (
        ("run_name", None, "run_name"), ("vocab_name", "data", "vocab_name"),
        ("engram_mode", "model", "engram_mode"), ("pretrain_steps", "pretrain", "steps"),
        ("sft_steps", "nanochat_sft", "steps"), ("rlaif_steps", "bricken_rlaif", "steps"),
    ):
        val = getattr(args, attr)
        if val is not None:
            (cfg if section is None else cfg[section])[key] = val

    cluster_cfg = cfg["cluster"]
    dist_ctx = init_distributed_gpu(backend=str(cluster_cfg.get("distributed_backend", "ring")),
                                    expected_world_size=cluster_cfg.get("expected_world_size"),
                                    cluster_cfg=cluster_cfg)
    seed = int(cfg.get("seed", 1337))
    mx.random.seed(seed)

    loader = LiveCorpusLoader(**cfg["data"])
    cca_vocab = loader.vocab
    provenance, digest = loader.provenance(), loader.input_digest()
    if dist_ctx.world_size > 1:
        cstream = mx.cpu if dist_ctx.backend == "ring" else None
        local = mx.where(mx.arange(dist_ctx.world_size)[:, None] == dist_ctx.rank, mx.array(list(digest), dtype=mx.float32), 0.0)
        mx.eval(local)
        hashes = mx.distributed.all_sum(local, group=dist_ctx.group, stream=cstream)
        if not mx.all(hashes == hashes[:1]).item():
            raise ValueError("Ranks selected different live inputs")
    if args.metadata_sha256 and digest.hex() != args.metadata_sha256:
        raise ValueError("Worker curriculum or dictionary differs from the launcher's selection")
    if cfg["model"]["vocab_size"] != cca_vocab.size:
        raise ValueError("Configured output head and clodtok dictionary must have the same size")
    provenance["revision"] = args.revision
    cfg["provenance"] = provenance
    groups = {"webtext": "webtext", "multimodal": "multimodal_media"}
    sources = {s.src_id: SourceInfo(s.src_id, s.name, groups[s.arm]) for s in loader.cfg.sources}
    run_name = str(cfg.get("run_name", "cca_nanogpt_speedrun"))
    output_dir = args.output_dir or (REPO_ROOT / "reports" / "speedrun_m5ultra" / run_name)
    if dist_ctx.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(output_dir / "resolved_config.json", cfg, indent=2)
    barrier(dist_ctx)

    model_cfg = CCANanoGPTConfig.from_dict(cfg["model"])
    for stage in ("pretrain", "nanochat_sft"):
        if not 0 < cfg[stage]["seq_len"] <= model_cfg.max_seq_len:
            raise ValueError(f"{stage} sequence length exceeds the configured context")
    opt_cfg = OptimizerConfig.from_dict(cfg["optimizer"])
    model = CCANanoGPT(model_cfg)
    mx.eval(model.parameters())
    broadcast_model_from_rank0(model, dist_ctx)
    mx.random.seed(seed + dist_ctx.rank * 7919)
    p_summary = model.param_summary()
    metrics_fh = (output_dir / "metrics.jsonl").open("w", encoding="utf-8") if dist_ctx.rank == 0 else None

    if dist_ctx.rank == 0:
        print(f"=== CCA3 nanogptspeedrun -> nanochat on {dist_ctx.world_size}x Apple M5 Ultra "
              f"({dist_ctx.world_size * int(cluster_cfg.get('gpu_cores_per_rank', 64))} GPU cores, backend={dist_ctx.backend}) ===\n"
              f"  model: d={model_cfg.d_model} L={model_cfg.n_layer} H={model_cfg.n_head}/{model_cfg.n_kv_head} "
              f"V={model_cfg.vocab_size} engram={model_cfg.engram_mode} swa={model_cfg.swa_window} "
              f"params={p_summary['total']:,} | live={loader.cfg.name}, {loader.book.name}, seed={loader.seed}", flush=True)

    t_run_start = time.perf_counter()
    pretrain_steps, sft_steps = int(cfg["pretrain"]["steps"]), int(cfg["nanochat_sft"]["steps"])
    rlaif_cfg = cfg["bricken_rlaif"]
    rlaif_steps = int(rlaif_cfg.get("steps", 0))

    rollout_step0 = evaluate_unconstrained_rollouts("step_0_random", 0, model, loader, cca_vocab, dist_ctx, cfg["rollout_eval"], output_dir)
    _log_rollout_eval("step_0_random", rollout_step0, dist_ctx, metrics_fh)

    opt_pretrain = MuonAdamW(model, opt_cfg, total_steps=pretrain_steps, lr_scale=1.0)
    pretrain_res = run_supervised_stage("pretrain", model, opt_pretrain, loader, False, sources, dist_ctx, cfg["pretrain"], cluster_cfg, metrics_fh)
    del opt_pretrain
    if dist_ctx.rank == 0:
        save_checkpoint(output_dir / "checkpoints/stage1_pretrain", model, extra_meta={**provenance, "stage": "pretrain", "val": pretrain_res["final_val"]})
    barrier(dist_ctx)
    rollout_pretrain = evaluate_unconstrained_rollouts("end_pretrain", pretrain_steps, model, loader, cca_vocab, dist_ctx, cfg["rollout_eval"], output_dir)
    _log_rollout_eval("end_pretrain", rollout_pretrain, dist_ctx, metrics_fh)

    sft_cfg = cfg["nanochat_sft"]
    opt_sft = MuonAdamW(model, opt_cfg, total_steps=sft_steps, lr_scale=float(sft_cfg.get("lr_scale", 0.25)))
    sft_res = run_supervised_stage("nanochat_sft", model, opt_sft, loader, True, sources, dist_ctx, sft_cfg, cluster_cfg, metrics_fh)
    del opt_sft
    retention_args = dict(model=model, loader=loader, sources=sources, dist_ctx=dist_ctx, seq_len=int(cfg["pretrain"]["seq_len"]),
                          batch_size=int(cfg["pretrain"]["micro_batch_size"]), max_docs=int(cfg["pretrain"]["val_max_docs"]))
    post_sft_pretrain_val = evaluate_split_bpb(**retention_args)
    if dist_ctx.rank == 0:
        save_checkpoint(output_dir / "checkpoints/stage2a_sft", model, extra_meta={**provenance, "stage": "nanochat_sft", "val": sft_res["final_val"], "pretrain_val": post_sft_pretrain_val})
    barrier(dist_ctx)

    rlaif_res: dict[str, Any] = {"stage": "bricken_rlaif", "steps": 0, "ratio_tol": float(rlaif_cfg.get("ratio_tol", 0.02))}
    if rlaif_steps > 0:
        model.set_dtype(mx.float32)
        ref_model = CCANanoGPT(model_cfg._replace(dtype="float32"))
        ref_model.update(model.parameters())
        mx.eval(ref_model.parameters())
        opt_rlaif = MuonAdamW(model, opt_cfg, total_steps=rlaif_steps, lr_scale=float(rlaif_cfg.get("lr_scale", 0.1)))
        rlaif_res = run_bricken_beam_rlaif_stage(model, ref_model, opt_rlaif, loader, cca_vocab, dist_ctx, rlaif_cfg, cluster_cfg, metrics_fh)
        del opt_rlaif, ref_model
        model.set_dtype(model.compute_dtype)
        mx.eval(model.parameters())

    final_chat_val = evaluate_split_bpb(model, loader, sources, dist_ctx, int(sft_cfg["seq_len"]), int(sft_cfg["micro_batch_size"]), int(sft_cfg["val_max_docs"]), True)
    final_pretrain_val = evaluate_split_bpb(**retention_args) if rlaif_steps else post_sft_pretrain_val
    if dist_ctx.rank == 0:
        save_checkpoint(output_dir / "checkpoints/stage2_nanochat", model, extra_meta={**provenance, "stage": "nanochat_final", "chat_val": final_chat_val, "pretrain_val": final_pretrain_val})
    barrier(dist_ctx)

    total_steps = pretrain_steps + sft_steps + rlaif_steps
    rollout_nanochat = evaluate_unconstrained_rollouts("end_nanochat", total_steps, model, loader, cca_vocab, dist_ctx, cfg["rollout_eval"], output_dir)
    _log_rollout_eval("end_nanochat", rollout_nanochat, dist_ctx, metrics_fh)
    if dist_ctx.rank == 0:
        total_wall_sec = round(time.perf_counter() - t_run_start, 2)
        final_val_bpb = round(float(final_pretrain_val["bpb"]), 6)
        pre_best = pretrain_res.get("best_val_bpb")
        crossings = dict(pretrain_res.get("target_bpb_crossings", {}))
        _update_crossings(crossings, final_val_bpb, total_steps, total_wall_sec,
                          int(pretrain_res.get("raw_bytes_consumed", 0)) + int(sft_res.get("raw_bytes_consumed", 0)),
                          int(pretrain_res.get("global_tokens_processed", 0)) + int(sft_res.get("global_tokens_processed", 0)))
        summary = {
            "run_name": run_name, "provenance": provenance, "vocab_name": str(cfg["data"]["vocab_name"]),
            "engram_mode": str(model_cfg.engram_mode), "steps": total_steps, "wall_sec": total_wall_sec,
            "tok_per_sec": round(float(pretrain_res.get("tok_per_sec", 0.0)), 1),
            "final_val_bpb": final_val_bpb,
            "best_val_bpb": round(min(float(pre_best), final_val_bpb) if isinstance(pre_best, (int, float)) else final_val_bpb, 6),
            "final_chat_val_bpb": round(float(final_chat_val["bpb"]), 6),
            "per_source_bpb": {str(k): round(float(v["bpb"]), 6) for k, v in final_pretrain_val["per_source"].items()},
            "target_bpb_crossings": crossings, "world_size": dist_ctx.world_size,
            "gpu_cores_total": dist_ctx.world_size * int(cluster_cfg.get("gpu_cores_per_rank", 64)),
            "backend": dist_ctx.backend, "model_config": model_cfg._asdict(), "param_summary": p_summary,
            "peak_gpu_mem_gib": round(float(mx.get_peak_memory()) / float(1 << 30), 3),
            "stage1_pretrain": pretrain_res, "stage2a_nanochat_sft": {**sft_res, "pretrain_val": post_sft_pretrain_val},
            "stage2b_bricken_rlaif": rlaif_res, "final_pretrain_val": final_pretrain_val, "final_chat_val": final_chat_val,
            "rollout_trajectory": {
                k: {rk: rv for rk, rv in r.items() if rk != "samples_rank0"}
                for k, r in (("step_0_random", rollout_step0), ("end_pretrain", rollout_pretrain), ("end_nanochat", rollout_nanochat))
            },
        }
        write_json_atomic(output_dir / "summary.json", summary, indent=2)
        metrics_fh.close()
        print(f"=== Completed {run_name}; summary written to {output_dir / 'summary.json'} ===", flush=True)
    barrier(dist_ctx)


if __name__ == "__main__":
    main()
