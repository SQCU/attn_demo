"""Two-stage nanogptspeedrun -> nanochat trainer & on-policy CCA3 unenclosure evaluator.

Runs strictly on Multi-GPU Apple M5 Ultra Metal 4 cluster (`world_size >= 2`, `mx.gpu`):
  - Stage 0 (step 0 random init): Unconstrained autoregressive rollout & CCA3 unenclosure telemetry
  - Stage 1 (nanogptspeedrun):    Disjoint rank-strided ragged pretraining + per-source & Webtext/Media BPB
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
from itertools import islice
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mutils

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.header import MODALITY_ORDER, LiveCorpusLoader, ccctok, clodtok
from src.literal_json import literal_json_loads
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
MAX_PHYSICAL_ROWS = 4  # M5 Ultra at T=1024. Preserve logical batch size by accumulating.
TARGET_BPB_THRESHOLDS: tuple[float, ...] = (6.0, 5.0, 4.5, 4.0, 3.5, 3.0)

# ---------------------------------------------------------------------------
# Pure Data Products (NamedTuple Only — Zero Dataclasses)
# ---------------------------------------------------------------------------

class SourceInfo(NamedTuple):
    src_id: int
    name: str
    group: str      # "webtext" | "multimodal_media"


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
# Pure C++20 CCA3 Online Scope Tracking & Unenclosure Decoding
# ---------------------------------------------------------------------------

class OnlineCCA3ScopeTracker:
    """Tracks causal pre_action_scope_t via native C++20 `clodtok.id_transducer`."""

    def __init__(self, initial_ids: list[int], cca_vocab: Any) -> None:
        self._id_tx = clodtok.id_transducer(cca_vocab)
        if initial_ids:
            u16_bytes = array.array("H", (int(t) & 0xFFFF for t in initial_ids)).tobytes()
            self._id_tx.push_ids(u16_bytes)

    def snapshot(self):
        return self._id_tx.snapshot()

    def step(self, emitted_token_id: int) -> int:
        """Return strictly pre-action scope for `emitted_token_id`, then advance transducer."""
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
        # A token budget is a transport pause. Keep pending Land digits
        # and native audit flags instead of forcing an end-of-stream flush.
        forest = tracker.snapshot()
        outer_bytes = bytes(forest.outer_bytes())
    except Exception as exc:
        return RolloutDecodeStats(
            crashed=True,
            escape_token_count=escape_count,
            intact_enclosures=0,
            total_enclosures=0,
            has_valid_enclosure=False,
            strict_valid=False,
            lifted_count=0,
            useful_sparsity=False,
            max_sparsity_ratio=0.0,
            lifted_bytes=0,
            total_wire_bytes=0,
            premature_closure_lifted_byte_frac=1.0,
            outer_bytes=b"",
            error_msg=f"{type(exc).__name__}: {exc}",
        )

    cut = len(prefix.wire)
    wire_len = len(forest.wire) - cut
    lifted_bytes = 0
    generated_support, generated_values = set(), set()
    for sp in forest.spans:
        if sp.wire_hi <= cut:
            continue
        match int(sp.kind):
            case 0:  # SPAN_LITERAL. SPAN_PENDING is a pause, never a lift.
                lifted_bytes += sp.wire_hi - max(cut, sp.wire_lo)
            case 5:  # SPAN_SUPPORT
                generated_support.add(sp.owner)
            case 6:  # SPAN_VALUES
                if sp.wire_hi > sp.wire_lo:
                    generated_values.add(sp.owner)

    enclosures = forest.enclosures
    prefix_intact = all(
        not enc.intact or (i < len(enclosures) and enclosures[i].intact)
        for i, enc in enumerate(prefix.enclosures)
    )
    intact_cnt = 0
    max_ratio = 0.0
    useful_sparse = False
    values = forest.values
    for i in generated_values:
        enc = enclosures[i]
        occupied = enc.data_hi - enc.data_lo
        if not (enc.complete and enc.intact and occupied > 0):
            continue
        intact_cnt += 1
        # An inherited extent, empty container or a closing byte alone is
        # insufficient. Require sparse occupancy and generated support + values.
        if i not in generated_support or occupied >= enc.extent or not any(values[enc.data_lo:enc.data_hi]):
            continue
        ratio = enc.extent / (enc.wire_hi - enc.wire_lo)
        max_ratio = max(max_ratio, ratio)
        useful_sparse |= useful_ratio_threshold < ratio <= 64.0

    lifted_frac = lifted_bytes / max(1, wire_len)
    return RolloutDecodeStats(
        crashed=False,
        escape_token_count=escape_count,
        intact_enclosures=intact_cnt,
        total_enclosures=sum(e.wire_hi > cut or e.wire_lo >= cut for e in enclosures),
        has_valid_enclosure=(intact_cnt > 0),
        strict_valid=bool(forest.strict_valid),
        lifted_count=int(forest.lifted_count - prefix.lifted_count),
        useful_sparsity=useful_sparse,
        max_sparsity_ratio=max_ratio,
        lifted_bytes=lifted_bytes,
        total_wire_bytes=wire_len,
        premature_closure_lifted_byte_frac=lifted_frac,
        outer_bytes=outer_bytes,
        error_msg="",
        pending=bool(forest.pending),
        prefix_intact=prefix_intact,
    )


# ---------------------------------------------------------------------------
# Held-Out Per-Source + Webtext/Media Exact BPB Evaluator
# ---------------------------------------------------------------------------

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
    """Evaluate cross-entropy nats/token, top-1 accuracy and exact BPB across all curriculum sources."""
    split_name = "chat_val" if is_chat else "pretrain_val"
    docs = loader.iter_documents(rank=dist_ctx.rank, world_size=dist_ctx.world_size,
                                 split="holdout", is_chat=is_chat, stop=max_docs)
    positions = {sid: i for i, sid in enumerate(sources)}
    n_sources = len(sources)
    sum_nll = [0.0] * n_sources
    sum_toks = [0] * n_sources
    sum_corr = [0] * n_sources
    sum_bytes = [0] * n_sources

    seen = np.zeros((n_sources, len(MODALITY_ORDER)), dtype=np.float32)

    def windows():
        for doc in docs:
            sidx = positions[doc.src_id]
            seen[sidx, MODALITY_ORDER.index(doc.modality)] = 1
            scored = doc.raw_bytes
            if doc.modality == "chat":
                forest = clodtok.detokenize_ids(doc.ids_u16, loader.vocab)
                prompt, response = (e for e in forest.enclosures if e.parent == 0)
                if not forest.strict_valid or prompt.extent + response.extent != scored:
                    raise ValueError(f"Invalid CHAT response at ordinal {doc.ordinal}")
                scored = response.extent
            sum_bytes[sidx] += scored
            for lo in range(0, len(doc.ids_u16) - 1, seq_len):
                take = min(seq_len, len(doc.ids_u16) - 1 - lo)
                if lo + take >= doc.prompt_tok_len:
                    yield doc, lo, take

    batches = windows()
    while chunk := list(islice(batches, min(batch_size, MAX_PHYSICAL_ROWS))):
        shape = (len(chunk), max(take for _, _, take in chunk))
        inputs, targets, scopes = np.zeros((3, *shape), dtype=np.uint16)
        mask = np.zeros(shape, dtype=np.float32)
        for row, (doc, lo, take) in enumerate(chunk):
            inputs[row, :take] = doc.ids_u16[lo:lo + take]
            targets[row, :take] = doc.ids_u16[lo + 1:lo + take + 1]
            scopes[row, :take] = doc.scopes_u16[lo:lo + take]
            mask[row, :take] = doc.loss_mask_u8[lo + 1:lo + take + 1]
        x_ids, y_ids, x_sc, x_msk = map(mx.array, (inputs, targets, scopes, mask))

        # Right padding follows every scored position in this single-document row.
        logits = model(x_ids, scopes=x_sc)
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
        for bi, (doc, _, _) in enumerate(chunk):
            sidx = positions[doc.src_id]
            sum_nll[sidx] += float(nll_list[bi])
            sum_toks[sidx] += int(tok_list[bi])
            sum_corr[sidx] += int(corr_list[bi])

    # Preserve integer counts above the FP32 exact-integer range. Each
    # rank contributes base-65536 limbs to the same compact sum collective.
    counts = sum_toks + sum_corr + sum_bytes
    local = sum_nll + [v & 65535 for v in counts] + [v >> 16 for v in counts]
    reduced = mx.distributed.all_sum(mx.array(local, dtype=mx.float32), group=dist_ctx.group).tolist()
    g_nll = reduced[:n_sources]
    totals = [int(lo) + (int(hi) << 16) for lo, hi in zip(
        reduced[n_sources:4 * n_sources], reduced[4 * n_sources:], strict=True
    )]
    g_tok, g_cor, g_byt = totals[:n_sources], totals[n_sources:2 * n_sources], totals[2 * n_sources:]
    if not sum(g_byt):
        raise ValueError(f"No scored bytes in {split_name}")

    per_source: dict[str, dict[str, float]] = {}
    group_totals: dict[str, list[float]] = {
        "webtext": [0.0, 0.0, 0.0, 0.0],
        "multimodal_media": [0.0, 0.0, 0.0, 0.0],
    }

    tot_nll = tot_tok = tot_cor = tot_byt = 0.0
    observed = mx.distributed.all_sum(mx.array(seen), group=dist_ctx.group).tolist()
    for sid, info in enumerate(sources.values()):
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
            "src_id": info.src_id,
            "group": info.group,
            "modality": ", ".join(m for m, n in zip(MODALITY_ORDER, observed[sid], strict=True) if n),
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
        "split": split_name,
        "bpb_denominator": "response bytes for CHAT, raw field bytes for media" if split_name == "chat_val" else "raw source bytes",
        "tokens": tot_tok,
        "raw_bytes": tot_byt,
        "nats_per_tok": tot_nll / max(1.0, tot_tok),
        "bpb": (tot_nll / LN2) / max(1.0, tot_byt),
        "uniform_bpb": tot_tok * math.log2(model.cfg.vocab_size) / max(1.0, tot_byt),
        "acc": tot_cor / max(1.0, tot_tok),
        "groups": groups_summary,
        "per_source": per_source,
    }


# ---------------------------------------------------------------------------
# On-Policy Unconstrained Rollout & CCA3 Unenclosure Telemetry
# ---------------------------------------------------------------------------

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
    """Run genuine unconstrained autoregressive rollouts across Text/Image/Audio/Motion.

    Reads sampled IDs through native CCA3 snapshots and outer-byte recovery
    and records crash_count (must be 0), valid_enclosure_frac, useful_sparsity_frac (>1.15x),
    mean_lifted_count, prefix_intact_frac, premature_closure_lifted_byte_frac,
    escape_token_count (must be 0), and decoded artifacts.
    """
    modalities = ("text", "image", "audio", "motion")
    n_per_mod = int(eval_cfg.get("n_prompts_per_modality", 8))
    max_new = int(eval_cfg.get("max_new_tokens", 128))
    prompt_len = min(int(eval_cfg.get("prompt_len", 256)), model.cfg.max_seq_len - max_new)
    temperature = float(eval_cfg.get("temperature", 0.9))
    top_p = float(eval_cfg.get("top_p", 1.0))
    useful_thresh = float(eval_cfg.get("useful_sparsity_ratio_threshold", 1.15))
    save_samples = int(eval_cfg.get("save_samples_per_modality", 4))

    # Fix the same validation draws at every checkpoint, partitioned across ranks.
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
        mod, src_name = doc.modality, doc.source
        p_hi = min(prompt_len, len(doc.ids_u16) // 2)
        p_ids = doc.ids_u16[:p_hi].tolist()
        p_sc = doc.scopes_u16[:p_hi].tolist()

        tracker = OnlineCCA3ScopeTracker(p_ids, cca_vocab)
        prefix = tracker.snapshot()
        rollout = sample_unconstrained(
            model=model,
            prompt_ids=p_ids,
            prompt_scopes=p_sc,
            max_new_tokens=max_new,
            temperature=temperature,
            top_p=top_p,
            scope_stepper=tracker.step,
        )

        full_dec = decode_cca3_rollout(rollout, cca_vocab, prefix, tracker, useful_thresh)
        # Conditional probability under the sampled policy and under the
        # untruncated model are different quantities at non-unit T or top-p.
        model_lp = _score_completion_under_prompt(
            model, p_ids, p_sc, rollout.gen_ids, rollout.gen_scopes, 1.0, 1.0
        )
        behavior_nll = -math.fsum(rollout.behavior_logps)
        ref_hi = min(p_hi + max_new, len(doc.ids_u16))
        ref_ids = tuple(doc.ids_u16[p_hi:ref_hi].tolist())
        ref_lp = _score_completion_under_prompt(
            model, p_ids, p_sc, ref_ids, tuple(doc.scopes_u16[p_hi:ref_hi].tolist()), 1.0, 1.0
        )
        model_nll, ref_nll = (-mx.stack([mx.sum(model_lp), mx.sum(ref_lp)])).tolist()
        base = mod_idx[mod] * n_stats
        for i, value in enumerate((
            1, full_dec.crashed, full_dec.has_valid_enclosure, full_dec.strict_valid,
            full_dec.intact_enclosures, full_dec.useful_sparsity, full_dec.lifted_bytes,
            full_dec.escape_token_count, full_dec.lifted_count, full_dec.prefix_intact,
            len(full_dec.outer_bytes), full_dec.pending, full_dec.lifted_count > 0,
            behavior_nll, model_nll, full_dec.total_wire_bytes, ref_nll, len(ref_ids),
        )):
            local_acc[base + i] += value

        if dist_ctx.rank == 0 and saved[mod] < save_samples:
            saved[mod] += 1
            preview_utf8 = full_dec.outer_bytes[:400].decode("utf-8", errors="replace")
            art_path = artifacts_dir / f"{mod}_{src_name}_doc{doc.ordinal}.bin"
            art_path.write_bytes(full_dec.outer_bytes)
            rank_samples.append(
                {
                    "modality": mod,
                    "source": src_name,
                    "parent_id": doc.parent_id, "ordinal": doc.ordinal,
                    "prompt_tokens": len(rollout.prompt_ids),
                    "gen_tokens": len(rollout.gen_ids),
                    "crashed": full_dec.crashed,
                    "escape_token_count": full_dec.escape_token_count,
                    "prefix_intact": full_dec.prefix_intact,
                    "pending": full_dec.pending,
                    "behavior_logp": -behavior_nll,
                    "model_logp": -model_nll,
                    "heldout_logp": -ref_nll,
                    "heldout_ids": ref_ids,
                    **rollout._asdict(),
                    "intact_enclosures": full_dec.intact_enclosures,
                    "total_enclosures": full_dec.total_enclosures,
                    "strict_valid": full_dec.strict_valid,
                    "lifted_count": full_dec.lifted_count,
                    "useful_sparsity": full_dec.useful_sparsity,
                    "max_sparsity_ratio": round(full_dec.max_sparsity_ratio, 4),
                    "premature_closure_lifted_byte_frac": round(
                        full_dec.premature_closure_lifted_byte_frac, 6
                    ),
                    "outer_bytes_len": len(full_dec.outer_bytes),
                    "artifact_file": str(art_path.relative_to(output_dir)),
                    "outer_preview_utf8": preview_utf8 if mod == "text" else "",
                    "outer_head_hex": full_dec.outer_bytes[:32].hex(),
                }
            )

    red = mx.distributed.all_sum(mx.array(local_acc, dtype=mx.float32), group=dist_ctx.group)
    mx.eval(red)
    vals = red.tolist()

    def summarize(row):
        (count, crashes, valid, strict, intact, sparse, lifted, escapes, lifts,
         prefix_ok, recovered, pending, unenclosed, behavior_nll, model_nll, wire, ref_nll, ref_count) = row
        n = max(1, count)
        return {
            "total_rollouts": int(count),
            "n_rollouts": int(count),
            "crash_count": int(crashes),
            "exception_count": int(crashes),
            "valid_enclosure_frac": valid / n,
            "strict_valid_frac": strict / n,
            "strict_valid_rate": strict / n,
            "mean_intact_enclosures": intact / n,
            "mean_lifted_count": lifts / n,
            "prefix_intact_frac": prefix_ok / n,
            "pending_frac": pending / n,
            "unenclosure_rate": unenclosed / n,
            "useful_sparsity_frac": sparse / n,
            "useful_sparsity": sparse / n,
            "p_useful_given_valid": sparse / valid if valid else None,
            "premature_closure_lifted_byte_frac": lifted / max(1, wire),
            "mean_bytes_recovered": recovered / n,
            "escape_token_count": int(escapes),
            "behavior_nats_per_token": behavior_nll / (n * max_new),
            "model_nats_per_token": model_nll / (n * max_new),
            "heldout_conditional_nats_per_token": ref_nll / ref_count if ref_count else None,
        }

    rows = [vals[b:b + n_stats] for b in range(0, len(vals), n_stats)]
    summary = {
        "phase": phase,
        "step": int(step),
        "temperature": temperature,
        "top_p": top_p,
        **summarize(map(sum, zip(*rows, strict=True))),
        "by_modality": {m: summarize(row) for m, row in zip(modalities, rows, strict=True)},
        "samples_rank0": rank_samples,
    }

    if dist_ctx.rank == 0:
        out_json = output_dir / f"rollouts_{phase}.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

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

def _accumulate(total, grads):
    if total is None:
        return mutils.tree_map(lambda g: g.astype(mx.float32), grads)
    return mutils.tree_map(lambda a, g: a + g.astype(mx.float32), total, grads)


def _sync_gradients(grads, dist_ctx: DistributedContext, scale: float):
    # One homogeneous communication dtype keeps MLX fusion for the scalar
    # and Engram parameters. Reduce once per optimizer update.
    wire = mutils.tree_map(lambda g: (g * scale).astype(mx.bfloat16), grads)
    avg = nn.average_gradients(wire, group=dist_ctx.group, all_reduce_size=32 * 1024**2)
    mx.eval(avg)
    return avg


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
    steps = int(stage_cfg["steps"])
    micro_bs = int(stage_cfg["micro_batch_size"])
    seq_len = int(stage_cfg["seq_len"])
    grad_accum = int(stage_cfg["grad_accum_steps"])
    log_interval = int(stage_cfg.get("log_interval", 10))
    eval_interval = int(stage_cfg.get("eval_interval", max(1, steps)))
    val_max_docs = int(stage_cfg["val_max_docs"])

    gpu_cores_total = dist_ctx.world_size * int(cluster_cfg.get("gpu_cores_per_rank", 64))
    roof_tflops_total = float(dist_ctx.world_size) * float(cluster_cfg.get("gpu_bf16_tflops_per_rank", 100.0))
    flops_per_tok = model.estimate_train_flops_per_token(seq_len)
    global_tokens_per_step = dist_ctx.world_size * micro_bs * grad_accum * seq_len

    rows = grad_accum * micro_bs
    physical = max(n for n in range(1, min(micro_bs, MAX_PHYSICAL_ROWS) + 1) if rows % n == 0)
    packer = loader.iter_windows(stage_cfg.get("start_ordinal", 0), dist_ctx.rank, dist_ctx.world_size,
                                 physical, seq_len, is_chat=is_chat)

    def microbatch_loss(
        mdl: CCANanoGPT,
        x_ids: mx.array,
        y_ids: mx.array,
        x_sc: mx.array,
        x_doc: mx.array | None,
        x_msk: mx.array,
    ) -> mx.array:
        logits = mdl(x_ids, scopes=x_sc, doc_ids=x_doc)
        nll = nn.losses.cross_entropy(logits, y_ids.astype(mx.int32), reduction="none") * x_msk
        return mx.sum(nll)

    loss_and_grad_fn = nn.value_and_grad(model, microbatch_loss)

    mx.reset_peak_memory()
    target_bpb_crossings: dict[str, dict[str, Any] | None] = {
        f"{thr:.1f}": None for thr in TARGET_BPB_THRESHOLDS
    }
    t_stage_start = time.perf_counter()
    total_train_step_wall_s = 0.0
    cum_raw_bytes = 0.0

    initial_val = evaluate_split_bpb(
        model, loader, sources, dist_ctx, seq_len, micro_bs, val_max_docs, is_chat
    )
    if dist_ctx.rank == 0:
        metrics_fh.write(json.dumps({"event": "val_eval", "stage": stage_name, "step": 0, **initial_val}) + "\n")
        metrics_fh.flush()
    last_val = initial_val
    best_val_bpb = initial_val["bpb"]
    for thr in TARGET_BPB_THRESHOLDS:
        if best_val_bpb <= thr:
            target_bpb_crossings[f"{thr:.1f}"] = {
                "target_bpb": thr, "step": 0, "val_bpb": best_val_bpb,
                "wall_sec": 0.0, "raw_bytes_consumed": 0, "tokens_consumed": 0,
            }

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        accum_grads: dict[str, Any] | None = None
        loss_sum = mx.array(0.0, dtype=mx.float32)
        local_raw_bytes = 0.0
        local_targets = 0
        for _ in range(rows // physical):
            batch = next(packer)
            local_raw_bytes += batch.raw_bytes
            local_targets += batch.valid_tokens
            if not batch.valid_tokens:
                continue
            loss_val, grads = loss_and_grad_fn(model, *(mx.array(x) if x is not None else None for x in batch[:5]))
            accum_grads = _accumulate(accum_grads, grads)
            loss_sum = loss_sum + loss_val
            mx.eval(loss_sum, accum_grads)
            del grads

        # Each scored target has identical weight, even with prompt-only rows/ranks.
        t_ar0 = time.perf_counter()
        stats = mx.distributed.all_sum(
            mx.stack([loss_sum, mx.array(float(local_targets)), mx.array(local_raw_bytes)]),
            group=dist_ctx.group,
        )
        nll_sum, targets, raw_bytes = stats.tolist()
        cum_raw_bytes += raw_bytes
        if not targets:
            total_train_step_wall_s += time.perf_counter() - t0
            continue
        if accum_grads is None:
            accum_grads = mutils.tree_map(mx.zeros_like, model.trainable_parameters())
        avg_grads = _sync_gradients(accum_grads, dist_ctx, dist_ctx.world_size / targets)
        del accum_grads
        allreduce_ms = (time.perf_counter() - t_ar0) * 1000.0
        lr_mult, grad_norm = opt.step(model, avg_grads)
        del avg_grads
        global_loss = nll_sum / targets
        step_wall_s = time.perf_counter() - t0
        total_train_step_wall_s += step_wall_s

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
                "scored_targets": int(targets),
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
                loader=loader,
                is_chat=is_chat,
                sources=sources,
                dist_ctx=dist_ctx,
                seq_len=seq_len,
                batch_size=micro_bs,
                max_docs=val_max_docs,
            )
            cur_val_bpb = float(last_val["bpb"])
            if cur_val_bpb < best_val_bpb:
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
                    f"  [val {last_val['split']} @ step {step}] "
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
        "best_val_bpb": round(best_val_bpb, 6),
        "target_bpb_crossings": target_bpb_crossings,
        "initial_val": initial_val,
        "final_val": last_val,
    }


# ---------------------------------------------------------------------------
# Stage 2b — On-Policy Bricken-Beam RLAIF / MI Policy Gradient
# ---------------------------------------------------------------------------

def _beam_prompts(doc, vocab, max_prompt, coarse_frac):
    """Nested evidence only. Never disclose a target or append a synthetic close."""
    end = min(max_prompt, doc.prompt_tok_len)
    ids = doc.ids_u16[:end].tolist()
    scopes = doc.scopes_u16[:end].tolist()
    prefix = OnlineCCA3ScopeTracker(ids, vocab).snapshot()
    # A prefix through an earlier sibling is the zero-edit beam before the
    # ancestor closes. A single partial leaf allows only a shorter ID prefix.
    wire = prefix.wire
    boundaries = [enc.wire_hi for enc in prefix.enclosures if enc.complete and enc.intact
                  and enc.wire_hi < len(wire)]
    cut = round(len(ids) * coarse_frac)
    if boundaries:
        index = max(0, min(len(boundaries) - 1, round(coarse_frac * len(boundaries)) - 1))
        coarse = ccctok.detokenize(wire[:sorted(boundaries)[index]])
        cut = len(clodtok.encode_ids(coarse, vocab)) // 2
    cut = max(1, min(len(ids) - 1, cut))
    return ((ids[:cut], scopes[:cut]), (ids, scopes))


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
    x_ids = mx.array([full_ids[:-1]], dtype=mx.uint16)
    x_sc = mx.array([full_sc[:-1]], dtype=mx.uint16)
    act_logits = model(x_ids, scopes=x_sc, logit_start=p_len - 1)[0]
    act_targets = mx.array(list(gen_ids), dtype=mx.uint16)
    return compute_top_p_logp_for_sequence(act_logits, act_targets, temperature=temperature, top_p=top_p)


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
    max_new = int(rlaif_cfg.get("max_new_tokens", 96))
    max_prompt = min(int(rlaif_cfg.get("max_prompt_tokens", 256)), model.cfg.max_seq_len - max_new)
    useful_threshold = float(rlaif_cfg["useful_sparsity_ratio_threshold"])
    judge_weight = float(rlaif_cfg["judge_weight"])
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

    rank_docs = loader.iter_documents(rank=dist_ctx.rank, world_size=dist_ctx.world_size,
                                      is_chat=True, stop=steps * groups_per_rank * dist_ctx.world_size)

    t_stage_start = time.perf_counter()
    worst_ratio_err = 0.0
    final_mean_mi = 0.0
    final_mean_reward = 0.0

    for step in range(1, steps + 1):
        t0 = time.perf_counter()

        # Estimate MI over exact action IDs. This is not decoded-answer MI
        # when the vocabulary admits multiple spellings of one observation.
        batch_rows = []
        totals = [0.0] * 7
        for _ in range(groups_per_rank):
            prompts = _beam_prompts(next(rank_docs), cca_vocab, max_prompt, coarse_frac)
            for b_idx, (ids, scopes) in enumerate(prompts):
                records = []
                # Caches are functional, so all draws of this beam can branch
                # from the exact same logits, keys, values and shifted history.
                prefill = model.forward_with_cache(
                    mx.array([ids], dtype=mx.uint16), mx.array([scopes], dtype=mx.uint16),
                    logit_start=-1,
                )
                for _ in range(k_per_beam):
                    tracker = OnlineCCA3ScopeTracker(ids, cca_vocab)
                    prefix = tracker.snapshot()
                    sample = sample_unconstrained(
                        model, ids, scopes, max_new, temperature, top_p, tracker.step, prefill=prefill
                    )
                    dec = decode_cca3_rollout(sample, cca_vocab, prefix, tracker, useful_threshold)
                    if dec.crashed or dec.escape_token_count:
                        raise RuntimeError(f"CCA3 rollout failed: {dec.error_msg}, escapes={dec.escape_token_count}")

                    # Regenerate bindings under the sibling reader without changing any sampled ID.
                    other_ids, other_sc = prompts[1 - b_idx]
                    other = OnlineCCA3ScopeTracker(other_ids, cca_vocab)
                    other_gen_sc = tuple(other.step(tid) for tid in sample.gen_ids)
                    other_lp = _score_completion_under_prompt(
                        model, other_ids, other_sc, sample.gen_ids, other_gen_sc, temperature, top_p
                    )
                    # The frozen SFT teacher scores both draws with identical fine evidence.
                    # A separate full-support reference at the actor's own prompt anchors KL.
                    ref_lp = _score_completion_under_prompt(
                        ref_model, ids, scopes, sample.gen_ids, sample.gen_scopes, temperature, 1.0
                    )
                    teacher_lp = ref_lp if b_idx == 1 else _score_completion_under_prompt(
                        ref_model, other_ids, other_sc, sample.gen_ids, other_gen_sc, temperature, 1.0
                    )
                    sibling, ref, judge = mx.stack([
                        mx.sum(other_lp), mx.sum(ref_lp), mx.mean(teacher_lp)
                    ]).tolist()
                    focal = math.fsum(sample.behavior_logps)
                    # Stable log-sum-exp of two full trajectory probabilities.
                    delta = sibling - focal
                    mi = -(math.log(rho) + max(delta, 0.0) + math.log1p(math.exp(-abs(delta)))) / LN2
                    structure = (0.5 * dec.has_valid_enclosure + float(dec.useful_sparsity)
                                 - dec.premature_closure_lifted_byte_frac)
                    # A detached log likelihood ratio gives the score-function
                    # gradient of sequence KL. The omitted constant has zero expectation.
                    kl = focal - ref
                    reward = mi_weight * mi + struct_weight * structure + judge_weight * judge - kl_beta * kl
                    records.append(BeamRolloutRecord(sample, reward))
                    for i, value in enumerate((mi, structure, reward, dec.useful_sparsity,
                                               dec.premature_closure_lifted_byte_frac, judge, kl)):
                        totals[i] += row_weight * value / groups_per_rank

                reward_sum = math.fsum(r.total_reward for r in records)
                for r in records:
                    baseline = (reward_sum - r.total_reward) / (k_per_beam - 1)
                    batch_rows.append((r.sample, row_weight * (r.total_reward - baseline)))

        # Differentiate one draw at a time. Check the actual gradient-bearing
        # replay, including Metal's training attention path, before updating.
        def replay(mdl, sample, credit):
            lp = _score_completion_under_prompt(mdl, *sample[:4], temperature, top_p)
            ratio = mx.exp(lp - mx.array(sample.behavior_logps, dtype=mx.float32))
            err = mx.max(mx.abs(ratio - 1.0))
            return -credit * mx.sum(lp), mx.where(mx.isfinite(err), err, math.inf)

        loss_and_grad = nn.value_and_grad(model, replay)
        accum = None
        max_err = mx.array(0.0)
        for sample, credit in batch_rows:
            (_, err), grads = loss_and_grad(model, sample, credit)
            max_err = mx.maximum(max_err, err)
            accum = _accumulate(accum, grads)
            mx.eval(max_err, accum)
            del grads
        t_ar0 = time.perf_counter()
        # Rank slots use the same sum collective as JACCL gradient buckets.
        stats = mx.concatenate([mx.array(totals, dtype=mx.float32),
                                mx.where(mx.arange(dist_ctx.world_size) == dist_ctx.rank, max_err, 0.0)])
        reduced = mx.distributed.all_sum(stats, group=dist_ctx.group).tolist()
        g_ratio_err = max(reduced[len(totals):])
        worst_ratio_err = max(worst_ratio_err, g_ratio_err)
        if not math.isfinite(g_ratio_err) or g_ratio_err > ratio_tol:
            raise RuntimeError(f"Token-in-token-out replay drift {g_ratio_err:.6g} exceeds {ratio_tol}")
        g_mi, g_struct, g_rew, g_sparse, g_lifted, g_judge, g_kl = (
            value / dist_ctx.world_size for value in reduced[:len(totals)]
        )
        avg_grads = _sync_gradients(accum, dist_ctx, 1.0 / groups_per_rank)
        del accum
        allreduce_ms = (time.perf_counter() - t_ar0) * 1000.0
        lr_mult, grad_norm = opt.step(model, avg_grads)
        del avg_grads
        step_wall_s = time.perf_counter() - t0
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
                "mi_observation": "sampled_token_ids",
                "teacher_nats_per_token": round(-g_judge, 6),
                "sampled_sequence_kl_nats": round(g_kl, 6),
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
        "worst_tito_ratio_err": worst_ratio_err,
        "ratio_tol": ratio_tol,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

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

    loader = LiveCorpusLoader(**cfg["data"])
    cca_vocab = loader.vocab
    provenance = loader.provenance()
    digest = loader.input_digest()
    if dist_ctx.world_size > 1:
        slots = mx.arange(dist_ctx.world_size)[:, None] == dist_ctx.rank
        local = mx.where(slots, mx.array(list(digest), dtype=mx.float32), 0.0)
        hashes = mx.distributed.all_sum(local, group=dist_ctx.group)
        if not mx.all(hashes == hashes[:1]).item():
            raise ValueError("Ranks selected different live inputs")
    if args.metadata_sha256 and digest.hex() != args.metadata_sha256:
        raise ValueError("Worker curriculum or dictionary differs from the launcher's selection")

    if cfg["model"]["vocab_size"] != cca_vocab.size:
        raise ValueError("The configured output head and clodtok dictionary must have the same size")
    provenance["revision"] = args.revision
    cfg["provenance"] = provenance
    groups = {"webtext": "webtext", "multimodal": "multimodal_media"}
    sources = {s.src_id: SourceInfo(s.src_id, s.name, groups[s.arm]) for s in loader.cfg.sources}

    run_name = str(cfg.get("run_name", "cca_nanogpt_speedrun"))
    output_dir = args.output_dir or (REPO_ROOT / "reports" / "speedrun_m5ultra" / run_name)
    if dist_ctx.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    barrier(dist_ctx)

    model_cfg = CCANanoGPTConfig.from_dict(cfg["model"])
    for stage in ("pretrain", "nanochat_sft"):
        if not 0 < cfg[stage]["seq_len"] <= model_cfg.max_seq_len:
            raise ValueError(f"{stage} sequence length exceeds the configured context")
    opt_cfg = OptimizerConfig.from_dict(cfg["optimizer"])

    model = CCANanoGPT(model_cfg)
    mx.eval(model.parameters())
    broadcast_model_from_rank0(model, dist_ctx)

    # Reseed per-rank sampling after bit-identical weight broadcast so ranks generate distinct rollouts.
    mx.random.seed(seed + dist_ctx.rank * 7919)

    p_summary = model.param_summary()
    metrics_fh = (output_dir / "metrics.jsonl").open("w", encoding="utf-8") if dist_ctx.rank == 0 else None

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
        print(f"  live corpus: {loader.cfg.name}, {loader.book.name}, seed={loader.seed}", flush=True)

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
        loader=loader,
        cca_vocab=cca_vocab,
        dist_ctx=dist_ctx,
        eval_cfg=cfg["rollout_eval"],
        output_dir=output_dir,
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
        loader=loader,
        is_chat=False,
        sources=sources,
        dist_ctx=dist_ctx,
        stage_cfg=cfg["pretrain"],
        cluster_cfg=cluster_cfg,
        metrics_fh=metrics_fh,
    )

    del opt_pretrain
    ckpt_stage1 = output_dir / "checkpoints" / "stage1_pretrain"
    if dist_ctx.rank == 0:
        save_checkpoint(ckpt_stage1, model, extra_meta={**provenance, "stage": "pretrain", "val": pretrain_res["final_val"]})
    barrier(dist_ctx)

    # Eval 1: End of Pretraining Unconstrained Rollouts & Unenclosure
    rollout_pretrain = evaluate_unconstrained_rollouts(
        phase="end_pretrain",
        step=pretrain_steps,
        model=model,
        loader=loader,
        cca_vocab=cca_vocab,
        dist_ctx=dist_ctx,
        eval_cfg=cfg["rollout_eval"],
        output_dir=output_dir,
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
    # Stage 2a continues from synchronized in-memory weights.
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
        loader=loader,
        is_chat=True,
        sources=sources,
        dist_ctx=dist_ctx,
        stage_cfg=sft_cfg,
        cluster_cfg=cluster_cfg,
        metrics_fh=metrics_fh,
    )

    del opt_sft
    retention_args = dict(
        model=model,
        loader=loader,
        sources=sources,
        dist_ctx=dist_ctx,
        seq_len=int(cfg["pretrain"]["seq_len"]),
        batch_size=int(cfg["pretrain"]["micro_batch_size"]),
        max_docs=int(cfg["pretrain"]["val_max_docs"]),
    )
    post_sft_pretrain_val = evaluate_split_bpb(**retention_args)
    ckpt_sft = output_dir / "checkpoints" / "stage2a_sft"
    if dist_ctx.rank == 0:
        save_checkpoint(ckpt_sft, model, extra_meta={**provenance, "stage": "nanochat_sft", "val": sft_res["final_val"],
                                             "pretrain_val": post_sft_pretrain_val})
    barrier(dist_ctx)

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
        # Cached decode and differentiable replay use different Metal kernels.
        # Keep this short policy stage in FP32, including the frozen reference.
        model.set_dtype(mx.float32)
        ref_model = CCANanoGPT(model_cfg._replace(dtype="float32"))
        ref_model.update(model.parameters())
        mx.eval(ref_model.parameters())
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
            loader=loader,
            cca_vocab=cca_vocab,
            dist_ctx=dist_ctx,
            rlaif_cfg=rlaif_cfg,
            cluster_cfg=cluster_cfg,
            metrics_fh=metrics_fh,
        )
        del opt_rlaif, ref_model
        model.set_dtype(model.compute_dtype)
        mx.eval(model.parameters())

    final_chat_val = evaluate_split_bpb(
        model=model,
        loader=loader,
        is_chat=True,
        sources=sources,
        dist_ctx=dist_ctx,
        seq_len=int(sft_cfg["seq_len"]),
        batch_size=int(sft_cfg["micro_batch_size"]),
        max_docs=int(sft_cfg["val_max_docs"]),
    )
    final_pretrain_val = evaluate_split_bpb(**retention_args) if rlaif_steps else post_sft_pretrain_val

    ckpt_stage2 = output_dir / "checkpoints" / "stage2_nanochat"
    if dist_ctx.rank == 0:
        save_checkpoint(
            ckpt_stage2,
            model,
            extra_meta={**provenance, "stage": "nanochat_final", "chat_val": final_chat_val, "pretrain_val": final_pretrain_val},
        )
    barrier(dist_ctx)

    # Eval 2: End of Nanochat Unconstrained Rollouts & Unenclosure
    total_steps = pretrain_steps + sft_steps + rlaif_steps
    rollout_nanochat = evaluate_unconstrained_rollouts(
        phase="end_nanochat",
        step=total_steps,
        model=model,
        loader=loader,
        cca_vocab=cca_vocab,
        dist_ctx=dist_ctx,
        eval_cfg=cfg["rollout_eval"],
        output_dir=output_dir,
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
            "provenance": provenance,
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
            "stage2a_nanochat_sft": {**sft_res, "pretrain_val": post_sft_pretrain_val},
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
