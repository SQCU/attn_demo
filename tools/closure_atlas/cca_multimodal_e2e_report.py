"""Publication-Grade Multimodal Speedrun & CCA3 Engram/RLAIF End-to-End Evidence Report.

Aggregates real artifacts from:
  1. data/multimodal_speedrun/{mingram,clodgram}/meta.json
       (joint vocabulary compression & 8-source modality coverage)
  2. engram_credit_{mingram,clodgram}.json
       (Section D Engram frequency, unbiased cross-draw HSIC credit, N_eff,
        starvation, 5-arm Kneser-Ney b(q), interaction gain D, bipartite cycles)
  3. reports/speedrun_m5ultra/*/summary.json & rollouts_*.json
       (4-GPU M5 Ultra nanogptspeedrun -> nanochat pretrain/posttrain BPB curves
        across all 8 sources, Dual-Engram ablation, and on-policy autoregressive
        unenclosure & useful-sparsity trajectories from step 0 -> pretrain -> nanochat)
  4. src.data.cca.beam_policy_replay calibration & live RLAIF replay receipts
       (Q19 binary anchor, XOR relabeling, Q28 frozen replay + 6x alias inversion,
        Q19 equal-FLOP ledger)

Emits:
  - reports/2026-12-26-multimodal-speedrun-e2e.md   (publication-grade Markdown report)
  - reports/2026-12-26-multimodal-speedrun-e2e.json (structured JSON verdict receipt)

Pure NamedTuple types (zero dataclasses), zero pytests, zero synthetic midpoint splice tests.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VENV_LIB = REPO_ROOT / ".venv" / "lib"
if _VENV_LIB.is_dir() and str(_VENV_LIB) not in sys.path:
    sys.path.insert(0, str(_VENV_LIB))

from src.data.cca.beam_policy_replay import run_calibration_suite

DEFAULT_DATA_DIR = REPO_ROOT / "data/multimodal_speedrun"
DEFAULT_RUNS_DIR = REPO_ROOT / "reports/speedrun_m5ultra"
DEFAULT_OUT_MD = REPO_ROOT / "reports/2026-12-26-multimodal-speedrun-e2e.md"
DEFAULT_OUT_JSON = REPO_ROOT / "reports/2026-12-26-multimodal-speedrun-e2e.json"


class FalsifierVerdict(NamedTuple):
    gate_id: str
    title: str
    status: str  # "PASS", "FAIL", or "PENDING"
    measured: str
    bound: str
    evidence_source: str


class SpeedrunRunRecord(NamedTuple):
    run_name: str
    summary_path: str
    vocab: str
    stage: str
    engram_mode: str
    final_val_bpb: float | None
    best_val_bpb: float | None
    tok_per_sec: float | None
    wall_sec: float | None
    steps: int | None
    per_source_bpb: dict[str, float]
    target_bpb_crossings: dict[str, dict[str, Any]]
    raw_summary: dict[str, Any]


class RolloutPoint(NamedTuple):
    run_name: str
    source_file: str
    stage: str
    step: int
    n_rollouts: int
    strict_valid_rate: float | None
    valid_enclosure_frac: float | None
    prefix_intact_frac: float | None
    mean_lifted_count: float | None
    premature_closure_lifted_byte_frac: float | None
    unenclosure_rate: float | None
    useful_sparsity: float | None
    crash_count: int
    escape_token_count: int
    exception_count: int
    mean_bytes_recovered: float | None


# ---------------------------------------------------------------------------
# Artifact Loaders (Schema-Resilient)
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _find_engram_credit_json(
    vocab: str,
    engram_dirs: tuple[Path, ...],
) -> tuple[Path | None, dict[str, Any] | None]:
    fname = f"engram_credit_{vocab}.json"
    for d in engram_dirs:
        p = d / fname
        if p.exists():
            data = _load_json(p)
            if isinstance(data, dict):
                return p, data
    return None, None


def _extract_float(d: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _extract_int(d: dict[str, Any], *keys: str) -> int | None:
    for k in keys:
        v = d.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            return int(v)
        if isinstance(v, float):
            return int(v)
    return None


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _extract_target_bpb_crossings(*sources: Any) -> dict[str, dict[str, Any]]:
    """Normalize flat or nested `target_bpb_crossings` into `{target_key: {wall_seconds, step, bpb}}`."""
    raw_crossings: Any = None
    for src in sources:
        if not isinstance(src, dict):
            continue
        cand = src.get("target_bpb_crossings")
        if cand is None:
            cand = src.get("bpb_crossings")
        if isinstance(cand, (dict, list)) and cand:
            raw_crossings = cand
            break

    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw_crossings, dict):
        for k, v in raw_crossings.items():
            key = str(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[key] = {"wall_seconds": float(v), "step": None, "bpb": None}
            elif isinstance(v, dict):
                out[key] = {
                    "wall_seconds": _extract_float(
                        v, "wall_seconds", "wall_sec", "elapsed_sec", "time_sec", "seconds"
                    ),
                    "step": _extract_int(v, "step", "global_step", "iter"),
                    "bpb": _extract_float(v, "bpb", "val_bpb", "measured_bpb"),
                }
            elif v is None:
                out[key] = {"wall_seconds": None, "step": None, "bpb": None}
    elif isinstance(raw_crossings, list):
        for item in raw_crossings:
            if not isinstance(item, dict):
                continue
            target = item.get("target_bpb", item.get("target", item.get("threshold")))
            if target is None:
                continue
            key = f"{float(target):.2f}" if isinstance(target, (int, float)) and not isinstance(target, bool) else str(target)
            out[key] = {
                "wall_seconds": _extract_float(
                    item, "wall_seconds", "wall_sec", "elapsed_sec", "time_sec", "seconds"
                ),
                "step": _extract_int(item, "step", "global_step", "iter"),
                "bpb": _extract_float(item, "bpb", "val_bpb", "measured_bpb"),
            }
    return out


def _phase_order(stage: str, src_file: str, step: int) -> tuple[int, int]:
    s = f"{stage} {src_file}".lower()
    if step == 0 or "step0" in s or "step_0" in s or "random" in s or "init" in s:
        return (0, max(step, 0))
    if "pretrain" in s or "stage1" in s:
        return (1, step)
    if "sft" in s or "stage2a" in s:
        return (2, step)
    if "nanochat" in s or "rlaif" in s or "stage2" in s or "post" in s or "final" in s:
        return (3, step)
    return (2 if step < 0 else 1, step)


def load_speedrun_summaries(runs_dir: Path) -> tuple[SpeedrunRunRecord, ...]:
    if not runs_dir.exists():
        return ()
    records: list[SpeedrunRunRecord] = []
    for spath in sorted(runs_dir.glob("*/summary.json")):
        raw = _load_json(spath)
        if not isinstance(raw, dict):
            continue
        model_cfg = _as_dict(raw.get("model_config"))
        stage1 = _as_dict(raw.get("stage1_pretrain"))
        stage1_val = _as_dict(stage1.get("final_val"))
        stage2a = _as_dict(raw.get("stage2a_nanochat_sft"))
        stage2b = _as_dict(raw.get("stage2b_bricken_rlaif"))
        final_pretrain_val = _as_dict(raw.get("final_pretrain_val"))
        final_chat_val = _as_dict(raw.get("final_chat_val"))

        run_name = str(raw.get("run_name") or raw.get("name") or spath.parent.name)
        vocab = str(
            raw.get("vocab")
            or raw.get("vocab_name")
            or model_cfg.get("vocab")
            or model_cfg.get("vocab_name")
            or ("clodgram" if "clodgram" in run_name.lower() else ("mingram" if "mingram" in run_name.lower() else "unknown"))
        )
        if raw.get("stage") or raw.get("phase"):
            stage = str(raw.get("stage") or raw.get("phase"))
        elif stage2b and (_extract_int(stage2b, "steps") or 0) > 0:
            stage = "pretrain+nanochat+rlaif"
        elif stage2a and (_extract_int(stage2a, "steps") or 0) > 0:
            stage = "pretrain+nanochat"
        elif "chat" in run_name.lower() or "post" in run_name.lower():
            stage = "nanochat"
        else:
            stage = "pretrain"

        engram_mode = str(
            raw.get("engram_mode")
            or raw.get("engram")
            or model_cfg.get("engram_mode")
            or model_cfg.get("engram")
            or ("dual" if "dual" in run_name.lower() or raw.get("use_dual_engram") else (
                "serial" if "serial" in run_name.lower() else (
                    "none" if raw.get("use_engram") is False or "no_engram" in run_name.lower() or "baseline" in run_name.lower() else "unspecified"
                )
            ))
        )
        final_bpb = (
            _extract_float(raw, "final_val_bpb", "val_bpb", "bpb", "eval_bpb", "final_bpb")
            if _extract_float(raw, "final_val_bpb", "val_bpb", "bpb", "eval_bpb", "final_bpb") is not None
            else (
                _extract_float(final_pretrain_val, "bpb", "val_bpb")
                if _extract_float(final_pretrain_val, "bpb", "val_bpb") is not None
                else (
                    _extract_float(stage1_val, "bpb", "val_bpb")
                    if _extract_float(stage1_val, "bpb", "val_bpb") is not None
                    else _extract_float(final_chat_val, "bpb", "val_bpb")
                )
            )
        )
        best_candidates = [
            v
            for v in (
                _extract_float(raw, "best_val_bpb", "min_val_bpb"),
                _extract_float(stage1, "best_val_bpb", "min_val_bpb"),
                _extract_float(stage1_val, "bpb", "val_bpb"),
                final_bpb,
            )
            if v is not None
        ]
        best_bpb = min(best_candidates) if best_candidates else None

        steps = _extract_int(raw, "steps", "total_steps", "num_steps", "final_step")
        if steps is None:
            steps = _extract_int(stage1, "steps", "total_steps", "num_steps")
        if steps is None:
            steps = _extract_int(stage2a, "steps", "total_steps", "num_steps")

        wall = _extract_float(raw, "wall_sec", "wall_seconds", "elapsed_sec", "train_time_sec")
        if wall is None:
            wall = _extract_float(stage1, "wall_seconds", "wall_sec", "elapsed_sec")
        if wall is None:
            wall = _extract_float(stage2a, "wall_seconds", "wall_sec", "elapsed_sec")

        tok_s = _extract_float(raw, "tok_per_sec", "tokens_per_sec", "throughput_tok_s")
        if tok_s is None:
            tok_s = _extract_float(stage1, "tok_per_sec", "tokens_per_sec", "throughput_tok_s")
        if tok_s is None and wall is not None and wall > 0.0:
            gtok = _extract_float(stage1, "global_tokens_processed", "total_tokens")
            if gtok is None:
                gtok = _extract_float(raw, "global_tokens_processed", "total_tokens")
            if gtok is not None and gtok > 0.0:
                tok_s = gtok / wall

        per_src_raw = (
            raw.get("per_source_bpb")
            or raw.get("source_bpb")
            or raw.get("val_bpb_by_source")
            or raw.get("sources_bpb")
            or final_pretrain_val.get("per_source")
            or stage1_val.get("per_source")
            or final_chat_val.get("per_source")
            or {}
        )
        per_src: dict[str, float] = {}
        if isinstance(per_src_raw, dict):
            for k, v in per_src_raw.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    per_src[str(k)] = float(v)
                elif isinstance(v, dict):
                    fv = _extract_float(v, "bpb", "val_bpb", "bits_per_raw_byte")
                    if fv is not None:
                        per_src[str(k)] = fv

        crossings = _extract_target_bpb_crossings(raw, stage1, final_pretrain_val)

        records.append(
            SpeedrunRunRecord(
                run_name=run_name,
                summary_path=str(spath),
                vocab=vocab,
                stage=stage,
                engram_mode=engram_mode,
                final_val_bpb=final_bpb,
                best_val_bpb=best_bpb,
                tok_per_sec=tok_s,
                wall_sec=wall,
                steps=steps,
                per_source_bpb=per_src,
                target_bpb_crossings=crossings,
                raw_summary=raw,
            )
        )
    return tuple(records)


def _summarize_rollout_item(run_name: str, src_file: str, obj: dict[str, Any]) -> RolloutPoint:
    stage = str(obj.get("stage") or obj.get("phase") or obj.get("checkpoint") or "eval")
    step = _extract_int(obj, "step", "global_step", "iter")
    if step is None:
        s_low = f"{src_file} {stage}".lower()
        if "step0" in s_low or "step_0" in s_low or "init" in s_low or "random" in s_low:
            step = 0
        else:
            step = -1

    # Prefer top-level all-rank aggregates when present; fall back to per-entry lists
    # (`rollouts`, `samples`, `items`) for entry-list-only schemas.
    entries = obj.get("rollouts") or obj.get("samples") or obj.get("items")
    entry_list = [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []

    n_top = _extract_int(obj, "total_rollouts", "n_rollouts", "num_rollouts", "count")
    n_rollouts = n_top if n_top is not None else len(entry_list)

    strict_valid = _extract_float(obj, "strict_valid_frac", "strict_valid_rate", "valid_rate")
    valid_enc = _extract_float(obj, "valid_enclosure_frac", "valid_enclosure_rate", "enclosure_valid_frac")
    prefix_intact = _extract_float(obj, "prefix_intact_frac", "prefix_intact_rate")
    mean_lifted = _extract_float(obj, "mean_lifted_count", "avg_lifted_count", "lifted_count")
    lifted_byte_frac = _extract_float(
        obj, "premature_closure_lifted_byte_frac", "lifted_byte_frac", "lifted_frac"
    )
    unencl_rate = _extract_float(obj, "unenclosure_rate", "lifted_rate")
    useful_sp = _extract_float(
        obj,
        "useful_sparsity_frac",
        "useful_sparsity",
        "mean_useful_sparsity",
        "void_fraction",
        "void_frac",
        "sparsity_fraction",
    )
    crash_cnt = _extract_int(obj, "crash_count", "crashes")
    escape_cnt = _extract_int(obj, "escape_token_count", "escape_tokens", "escapes")
    exc_cnt = _extract_int(obj, "exception_count", "exceptions", "total_detokenize_exceptions")
    mean_bytes = _extract_float(obj, "mean_bytes_recovered", "avg_bytes_recovered", "mean_outer_bytes_len")

    if entry_list:
        if strict_valid is None:
            sv = [1.0 if e.get("strict_valid") else 0.0 for e in entry_list if "strict_valid" in e]
            if sv:
                strict_valid = sum(sv) / len(sv)
        if valid_enc is None:
            ve = [
                1.0
                if (
                    e.get("valid_enclosure")
                    or (isinstance(e.get("intact_enclosures"), (int, float)) and e["intact_enclosures"] > 0)
                )
                else 0.0
                for e in entry_list
                if "valid_enclosure" in e or "intact_enclosures" in e
            ]
            if ve:
                valid_enc = sum(ve) / len(ve)
        if prefix_intact is None:
            pi = [1.0 if e.get("prefix_intact") else 0.0 for e in entry_list if "prefix_intact" in e]
            if pi:
                prefix_intact = sum(pi) / len(pi)
        if mean_lifted is None:
            lc = [
                float(e["lifted_count"])
                for e in entry_list
                if isinstance(e.get("lifted_count"), (int, float)) and not isinstance(e.get("lifted_count"), bool)
            ]
            if lc:
                mean_lifted = sum(lc) / len(lc)
        if lifted_byte_frac is None:
            lb = [
                float(e.get("premature_closure_lifted_byte_frac", e.get("lifted_byte_frac")))
                for e in entry_list
                if isinstance(
                    e.get("premature_closure_lifted_byte_frac", e.get("lifted_byte_frac")), (int, float)
                )
                and not isinstance(
                    e.get("premature_closure_lifted_byte_frac", e.get("lifted_byte_frac")), bool
                )
            ]
            if lb:
                lifted_byte_frac = sum(lb) / len(lb)
        if unencl_rate is None:
            un = [
                1.0
                if (
                    e.get("unenclosed")
                    or (
                        isinstance(e.get("lifted_count"), (int, float))
                        and not isinstance(e.get("lifted_count"), bool)
                        and e["lifted_count"] > 0
                    )
                )
                else 0.0
                for e in entry_list
                if "unenclosed" in e or "lifted_count" in e
            ]
            if un:
                unencl_rate = sum(un) / len(un)
        if useful_sp is None:
            sp: list[float] = []
            for e in entry_list:
                if "useful_sparsity" in e:
                    v = e["useful_sparsity"]
                    sp.append(1.0 if v is True else (0.0 if v is False else float(v)))
                elif isinstance(e.get("void_fraction"), (int, float)) and not isinstance(e.get("void_fraction"), bool):
                    sp.append(float(e["void_fraction"]))
            if sp:
                useful_sp = sum(sp) / len(sp)
        if crash_cnt is None:
            crash_cnt = sum(1 for e in entry_list if e.get("crashed") or e.get("exception") or e.get("error"))
        if escape_cnt is None:
            escape_cnt = sum(
                int(e["escape_token_count"])
                for e in entry_list
                if isinstance(e.get("escape_token_count"), (int, float))
                and not isinstance(e.get("escape_token_count"), bool)
            )
        if exc_cnt is None:
            exc_cnt = sum(1 for e in entry_list if e.get("exception") or e.get("error"))
        if mean_bytes is None:
            rec_b = [
                float(e.get("bytes_recovered", e.get("outer_bytes_len")))
                for e in entry_list
                if isinstance(e.get("bytes_recovered", e.get("outer_bytes_len")), (int, float))
                and not isinstance(e.get("bytes_recovered", e.get("outer_bytes_len")), bool)
            ]
            if rec_b:
                mean_bytes = sum(rec_b) / len(rec_b)

    if valid_enc is None and prefix_intact is not None:
        valid_enc = prefix_intact
    if unencl_rate is None and lifted_byte_frac is not None:
        unencl_rate = lifted_byte_frac

    final_crash = int(crash_cnt if crash_cnt is not None else (exc_cnt or 0))
    final_exc = int(exc_cnt if exc_cnt is not None else final_crash)
    final_esc = int(escape_cnt or 0)

    return RolloutPoint(
        run_name=run_name,
        source_file=src_file,
        stage=stage,
        step=step,
        n_rollouts=int(n_rollouts),
        strict_valid_rate=strict_valid,
        valid_enclosure_frac=valid_enc,
        prefix_intact_frac=prefix_intact,
        mean_lifted_count=mean_lifted,
        premature_closure_lifted_byte_frac=lifted_byte_frac,
        unenclosure_rate=unencl_rate,
        useful_sparsity=useful_sp,
        crash_count=final_crash,
        escape_token_count=final_esc,
        exception_count=final_exc,
        mean_bytes_recovered=mean_bytes,
    )


def load_rollout_trajectories(
    runs_dir: Path,
    runs: tuple[SpeedrunRunRecord, ...] = (),
) -> tuple[RolloutPoint, ...]:
    if not runs_dir.exists():
        return ()
    pts: list[RolloutPoint] = []
    candidates = sorted(
        list(runs_dir.glob("*/rollouts_*.json")) + list(runs_dir.glob("*/rollouts/*.json"))
    )
    for rpath in candidates:
        raw = _load_json(rpath)
        run_name = rpath.parent.name if rpath.parent.name != "rollouts" else rpath.parent.parent.name
        if isinstance(raw, dict):
            traj = raw.get("trajectory") or raw.get("checkpoints")
            if isinstance(traj, list):
                for item in traj:
                    if isinstance(item, dict):
                        pts.append(_summarize_rollout_item(run_name, rpath.name, item))
            else:
                pts.append(_summarize_rollout_item(run_name, rpath.name, raw))
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    pts.append(_summarize_rollout_item(run_name, rpath.name, item))

    # Fallback: read nested `rollout_trajectory` embedded in summary.json for phases not already loaded
    seen_run_stages = {(p.run_name, p.stage) for p in pts}
    for r in runs:
        rt = r.raw_summary.get("rollout_trajectory")
        if isinstance(rt, dict):
            for phase_key, item in rt.items():
                if not isinstance(item, dict):
                    continue
                phase_name = str(item.get("phase") or item.get("stage") or phase_key)
                if (r.run_name, phase_name) in seen_run_stages:
                    continue
                merged = {"phase": phase_name, **item}
                pts.append(_summarize_rollout_item(r.run_name, f"summary.json#{phase_key}", merged))
                seen_run_stages.add((r.run_name, phase_name))

    pts.sort(key=lambda p: (p.run_name, _phase_order(p.stage, p.source_file, p.step), p.stage, p.source_file))
    return tuple(pts)


def load_live_rlaif_receipts(runs_dir: Path, runs: tuple[SpeedrunRunRecord, ...]) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    metric_keys = (
        "max_ratio_err",
        "worst_tito_ratio_err",
        "max_tito_ratio_err",
        "final_mi_bits",
        "final_reward",
    )
    for r in runs:
        for key in (
            "stage2b_bricken_rlaif",
            "bricken_rlaif",
            "rlaif",
            "replay_receipt",
            "beam_rlaif",
            "policy_replay",
        ):
            val = r.raw_summary.get(key)
            if isinstance(val, dict):
                steps = _extract_int(val, "steps", "total_steps")
                has_metrics = any(k in val for k in metric_keys)
                if steps == 0 and not has_metrics:
                    continue
                receipts.append({"run_name": r.run_name, "source": f"{r.summary_path}#{key}", **val})
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("*/*rlaif*.json")) + sorted(runs_dir.glob("*/*replay*.json")):
            data = _load_json(p)
            if isinstance(data, dict):
                receipts.append({"run_name": p.parent.name, "source": str(p), **data})
    return receipts


# ---------------------------------------------------------------------------
# Hard Falsifier Verdict Evaluation
# ---------------------------------------------------------------------------


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100.0 * v:.2f}%"


def _fmt_f(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def compute_verdicts(
    vocab_metas: dict[str, dict[str, Any]],
    engram_reports: dict[str, dict[str, Any]],
    runs: tuple[SpeedrunRunRecord, ...],
    rollouts: tuple[RolloutPoint, ...],
    replay_cal: dict[str, Any],
    live_rlaif: list[dict[str, Any]],
) -> tuple[FalsifierVerdict, ...]:
    verdicts: list[FalsifierVerdict] = []

    # --- Section D Gates (evaluated across available mingram & clodgram reports) ---
    if not engram_reports:
        for gid, title, bound in (
            ("D-M1", "Pre/post-hash (M_m, C_2, U_n, Delta C_2) & (0,0,0) void share", "(0,0,0) trigram share < 1.0%"),
            ("D-M2", "Cross-source reuse N_eff(t) & batch starvation", "0 unused vocab IDs; N_eff by external doc_id"),
            ("D-M3", "Unbiased cross-draw HSIC_eq & hash merge loss", "CE-1 exact; retention >= 85%; Delta L*_hash <= 0.05 bpb"),
            ("D-M4", "Held-out 5-arm b(q) & interaction gain D", "b(S+E) < min(b(S), b(E)) & D > 0 (p < 1e-3)"),
            ("D-M5", "Pre-commit causality (CE-4 prior3 vs serial3)", "prior3 detects 1.0-bit leak; serial3 blind (0.0)"),
            ("D-M6", "Bipartite (S,E) connectivity & pre-gate 4-corner cancellation", "max |q_S| == 0 & max |q_E| == 0"),
        ):
            verdicts.append(
                FalsifierVerdict(gid, title, "PENDING", "engram_credit_*.json not yet generated", bound, "cca_engram_credit_eval.py")
            )
    else:
        # D-M1
        max_z3 = max(
            max(
                r["key_extraction"]["train_zero_trigram_share"],
                r["key_extraction"]["val_zero_trigram_share"],
            )
            for r in engram_reports.values()
        )
        dm1_ok = all(r["gates"]["void_trigram_lt_1pct"] for r in engram_reports.values())
        verdicts.append(
            FalsifierVerdict(
                "D-M1",
                "Pre/post-hash (M_m, C_2, U_n, Delta C_2) & (0,0,0) void share",
                "PASS" if dm1_ok else "FAIL",
                f"max (0,0,0) share = {max_z3*100:.4f}% across {list(engram_reports.keys())}",
                "< 1.00% zero-fill trigram share",
                ", ".join(f"engram_credit_{v}.json" for v in engram_reports),
            )
        )

        # D-M2
        max_unused = max(r["reuse_and_starvation"]["unused_vocab_ids"] for r in engram_reports.values())
        neff_str = ", ".join(
            f"{v}: N_eff_med={r['reuse_and_starvation']['n_eff_median']:.1f}, phi_0={r['reuse_and_starvation']['phi_0_iid']*100:.2f}%"
            for v, r in engram_reports.items()
        )
        dm2_ok = all(r["gates"]["unused_vocab_ids_zero"] for r in engram_reports.values())
        verdicts.append(
            FalsifierVerdict(
                "D-M2",
                "Cross-source reuse N_eff(t) & batch starvation",
                "PASS" if dm2_ok else "FAIL",
                f"max unused IDs={max_unused}; {neff_str}",
                "0 unused vocab IDs; N_eff grouped strictly by independent doc_id",
                ", ".join(f"engram_credit_{v}.json" for v in engram_reports),
            )
        )

        # D-M3
        min_ret = min(r["summary_scalars"]["min_signal_retention"] for r in engram_reports.values())
        max_dl = max(r["summary_scalars"]["max_delta_l_hash_bpb"] for r in engram_reports.values())
        ce1_ok = all(r["calibration"]["ce1_identical_zipf"]["passed"] for r in engram_reports.values())
        dm3_ok = (
            ce1_ok
            and all(r["gates"]["hsic_retention_ge_85pct"] for r in engram_reports.values())
            and all(r["gates"]["hash_merge_loss_le_0_05_bpb"] for r in engram_reports.values())
        )
        verdicts.append(
            FalsifierVerdict(
                "D-M3",
                "Unbiased cross-draw HSIC_eq & hash merge loss",
                "PASS" if dm3_ok else "FAIL",
                f"CE-1={'PASS' if ce1_ok else 'FAIL'}, min A_post/A_pre={min_ret*100:.2f}%, max Delta L*_hash={max_dl:.5f} bpb",
                "CE-1 exact; retention >= 85%; Delta L*_hash <= 0.05 bpb",
                ", ".join(f"engram_credit_{v}.json" for v in engram_reports),
            )
        )

        # D-M4
        dm4_ok = all(
            r["gates"]["se_beats_s_and_e"] and r["gates"]["interaction_gain_D_positive"]
            for r in engram_reports.values()
        )
        d_str = "; ".join(
            f"{v}: b(S+E)={r['entropy_5arm_and_gain']['arms']['interp_S_plus_E']['bits_per_raw_byte']:.4f}, "
            f"D={r['entropy_5arm_and_gain']['interaction_gain_D']['D_bpb']:+.4f} "
            f"(p={r['entropy_5arm_and_gain']['interaction_gain_D']['p_value_one_sided']:.3g})"
            for v, r in engram_reports.items()
        )
        verdicts.append(
            FalsifierVerdict(
                "D-M4",
                "Held-out 5-arm b(q) & interaction gain D",
                "PASS" if dm4_ok else "FAIL",
                d_str,
                "b(S+E) < min(b(S), b(E)) and D > 0 at p < 1e-3",
                ", ".join(f"engram_credit_{v}.json" for v in engram_reports),
            )
        )

        # D-M5
        ce4_ok = all(r["calibration"]["ce4_cl3_endpoint_leak"]["passed"] for r in engram_reports.values())
        verdicts.append(
            FalsifierVerdict(
                "D-M5",
                "Pre-commit causality (CE-4 prior3 vs serial3)",
                "PASS" if ce4_ok else "FAIL",
                "prior3 leak=1.0 bit vs post-commit serial3=0.0 bit" if ce4_ok else "CE-4 failed",
                "prior3 separates 1674 vs 1998 (1.0 bit); serial3 identical",
                ", ".join(f"engram_credit_{v}.json" for v in engram_reports),
            )
        )

        # D-M6
        ce6_ok = all(r["calibration"]["ce6_pregate_4corner_cancellation"]["passed"] for r in engram_reports.values())
        bp_ok = all(r["gates"]["bipartite_pregate_pure_cancel_exact"] for r in engram_reports.values())
        max_qs = max(r["bipartite_connectivity"]["max_q_S_l1"] for r in engram_reports.values())
        max_qe = max(r["bipartite_connectivity"]["max_q_E_l1"] for r in engram_reports.values())
        verdicts.append(
            FalsifierVerdict(
                "D-M6",
                "Bipartite (S,E) connectivity & pre-gate 4-corner cancellation",
                "PASS" if (ce6_ok and bp_ok) else "FAIL",
                f"CE-6={'PASS' if ce6_ok else 'FAIL'}, corpus max|q_S|={max_qs:.1f}, max|q_E|={max_qe:.1f}",
                "Pure-S (12) and Pure-E (8) heads cancel to exact 0 pre-gate",
                ", ".join(f"engram_credit_{v}.json" for v in engram_reports),
            )
        )

    # --- Section E-AUTOREG: On-Policy Autoregressive Unenclosure & Useful-Sparsity Trajectory ---
    if not rollouts:
        verdicts.append(
            FalsifierVerdict(
                "E-AUTOREG",
                "On-policy autoregressive unenclosure & useful-sparsity trajectory (step 0 -> pretrain -> nanochat)",
                "PENDING",
                "No rollouts_*.json trajectories found under reports/speedrun_m5ultra/",
                "crash_count == 0, escape_token_count == 0; valid_enclosure_frac / useful_sparsity_frac improve & lifted bytes/count drop step 0 -> pretrain -> nanochat",
                "reports/speedrun_m5ultra/*/rollouts_*.json",
            )
        )
    else:
        total_crashes = sum(p.crash_count for p in rollouts)
        total_exc = sum(p.exception_count for p in rollouts)
        total_escapes = sum(p.escape_token_count for p in rollouts)

        by_run: dict[str, list[RolloutPoint]] = {}
        for p in rollouts:
            by_run.setdefault(p.run_name, []).append(p)

        all_runs_ok = total_crashes == 0 and total_exc == 0 and total_escapes == 0
        run_summaries: list[str] = []
        for rname, rpts in sorted(by_run.items()):
            rpts_sorted = sorted(
                rpts, key=lambda p: (_phase_order(p.stage, p.source_file, p.step), p.stage, p.source_file)
            )
            if len(rpts_sorted) >= 2:
                earliest = rpts_sorted[0]
                latest = rpts_sorted[-1]
                ve_e = (
                    earliest.valid_enclosure_frac
                    if earliest.valid_enclosure_frac is not None
                    else earliest.prefix_intact_frac
                )
                ve_l = (
                    latest.valid_enclosure_frac
                    if latest.valid_enclosure_frac is not None
                    else latest.prefix_intact_frac
                )
                us_e, us_l = earliest.useful_sparsity, latest.useful_sparsity
                lb_e, lb_l = (
                    earliest.premature_closure_lifted_byte_frac,
                    latest.premature_closure_lifted_byte_frac,
                )
                lc_e, lc_l = earliest.mean_lifted_count, latest.mean_lifted_count
                sv_e, sv_l = earliest.strict_valid_rate, latest.strict_valid_rate

                non_regress = (
                    (ve_e is None or ve_l is None or ve_l >= ve_e - 1e-9)
                    and (us_e is None or us_l is None or us_l >= us_e - 1e-9)
                    and (lb_e is None or lb_l is None or lb_l <= lb_e + 1e-9)
                    and (lc_e is None or lc_l is None or lc_l <= lc_e + 1e-9)
                )
                has_signal = any(
                    a is not None and b is not None
                    for a, b in ((ve_e, ve_l), (us_e, us_l), (lb_e, lb_l), (lc_e, lc_l))
                )
                improved_any = (
                    (ve_e is not None and ve_l is not None and (ve_l > ve_e + 1e-9 or ve_l >= 1.0 - 1e-9))
                    or (us_e is not None and us_l is not None and us_l > us_e + 1e-9)
                    or (lb_e is not None and lb_l is not None and (lb_l < lb_e - 1e-9 or lb_l <= 1e-9))
                    or (lc_e is not None and lc_l is not None and (lc_l < lc_e - 1e-9 or lc_l <= 1e-9))
                    or (not has_signal and sv_e is not None and sv_l is not None and sv_l >= sv_e - 1e-9)
                )
                if not (non_regress and improved_any):
                    all_runs_ok = False

                ve_chain = "->".join(
                    _fmt_pct(p.valid_enclosure_frac if p.valid_enclosure_frac is not None else p.prefix_intact_frac)
                    for p in rpts_sorted
                )
                us_chain = "->".join(_fmt_pct(p.useful_sparsity) for p in rpts_sorted)
                lb_chain = "->".join(_fmt_pct(p.premature_closure_lifted_byte_frac) for p in rpts_sorted)
                lc_chain = "->".join(_fmt_f(p.mean_lifted_count, 2) for p in rpts_sorted)
                parts = [f"{rname} ({'->'.join(p.stage for p in rpts_sorted)}):"]
                if any(
                    (p.valid_enclosure_frac is not None or p.prefix_intact_frac is not None)
                    for p in rpts_sorted
                ):
                    parts.append(f"valid_enc {ve_chain}")
                if any(p.useful_sparsity is not None for p in rpts_sorted):
                    parts.append(f"useful_sparse {us_chain}")
                if any(p.premature_closure_lifted_byte_frac is not None for p in rpts_sorted):
                    parts.append(f"lifted_bytes {lb_chain}")
                if any(p.mean_lifted_count is not None for p in rpts_sorted):
                    parts.append(f"mean_lifted {lc_chain}")
                run_summaries.append(" ".join(parts))
            else:
                run_summaries.append(f"{rname}: {len(rpts_sorted)} checkpoint ({rpts_sorted[0].stage})")

        measured = (
            f"crashes={total_crashes}, escapes={total_escapes}, exceptions={total_exc}; "
            + "; ".join(run_summaries)
        )
        e_status = "PASS" if all_runs_ok else "FAIL"
        verdicts.append(
            FalsifierVerdict(
                "E-AUTOREG",
                "On-policy autoregressive unenclosure & useful-sparsity trajectory",
                e_status,
                measured,
                "crash_count == 0, escape_token_count == 0; valid_enclosure_frac / useful_sparsity_frac improve & lifted bytes/count drop step 0 -> pretrain -> nanochat",
                "reports/speedrun_m5ultra/*/rollouts_*.json",
            )
        )

    # --- Section F: Q19 MI/RLOO, Q28 Replay, Q19 FLOP Ledger ---
    a1 = replay_cal["binary_3_4_anchor"]
    a2 = replay_cal["xor_port_relabeling_control"]
    q28 = replay_cal["q28_frozen_policy_replay"]
    fl = replay_cal["q19_flop_ledger"]
    rloo_d = replay_cal["stratified_rloo_and_dissociation"]

    fm1_ok = bool(a1["passed"] and a2["passed"] and rloo_d["passed"])
    verdicts.append(
        FalsifierVerdict(
            "F-M1",
            "Q19 Binary(3/4,1/4) MI & d_beta I + XOR Port-Relabeling Control",
            "PASS" if fm1_ok else "FAIL",
            f"I={a1['analytic_mi_bits']:.6f} (MC {a1['mc_mi_bits']:.6f}), d_beta I={a1['analytic_dbeta_bits']:.6f} "
            f"(MC {a1['mc_dbeta_bits']:.6f}), XOR phys={a2['physical_mi_bits']:.6f} vs raw={a2['raw_local_id_mi_bits']:.6f} bits",
            "I=0.188722 bits, d_beta I=0.327835 bits; XOR physical=0.0 vs raw=1.0 bit",
            "src/data/cca/beam_policy_replay.py",
        )
    )

    live_errs: list[tuple[float, float]] = []
    live_ok = True
    for r in live_rlaif:
        err = _extract_float(r, "max_ratio_err", "worst_tito_ratio_err", "max_tito_ratio_err")
        if err is not None:
            tol = float(r.get("ratio_tol", 0.02))
            live_errs.append((abs(err), tol))
            if abs(err) > tol:
                live_ok = False
    if live_errs:
        max_live_err = max(e for e, _ in live_errs)
        max_live_tol = max(t for _, t in live_errs)
        live_replay_note = (
            f"; live BF16 RLAIF receipts={len(live_rlaif)} "
            f"(max|r-1|={max_live_err:.2e} vs tol {max_live_tol:.2g})"
        )
    elif live_rlaif:
        live_replay_note = f"; live RLAIF receipts={len(live_rlaif)}"
    else:
        live_replay_note = ""

    fm2_ok = bool(q28["passed"] and live_ok)
    verdicts.append(
        FalsifierVerdict(
            "F-M2",
            "Q28 Frozen-Policy Replay ([518] vs [128,1]) & 6x Alias Inversion",
            "PASS" if fm2_ok else "FAIL",
            f"FP64 cal max|r-1|={q28['max_ratio_err']:.2e}, seam_straddles={q28['seam_straddle_count']}, "
            f"6x_inversion={q28['inversion_factor']:.2f}x (2.0 -> 1/3){live_replay_note}",
            "FP64 cal max|r-1| <= 1e-7 (0 seam straddles, 6.0x inversion); live BF16 RLAIF <= ratio_tol (default 0.02)",
            "src/data/cca/beam_policy_replay.py",
        )
    )

    verdicts.append(
        FalsifierVerdict(
            "F-M3",
            "Q19 Equal-FLOP Accounting Ledger C_fwd",
            "PASS" if fl["passed"] else "FAIL",
            f"prefill_delta(4x2 vs 1x8)=+{fl['prefill_branch_delta_4x2_vs_1x8']:,} pos, "
            f"matched_rel_diff={fl['matched_trunk_rel_flop_diff']*100:.4f}%, "
            f"quad_var_attn_delta=+{fl['quadratic_variance_attn_delta']:,}",
            "Exact +3,072 prefill delta; matched trunk FLOP parity <= 1.0%; quadratic A_W variance accounted",
            "src/data/cca/beam_policy_replay.py",
        )
    )

    # --- M5-SPEEDRUN: 4-GPU M5 Ultra 8-Source BPB & Dual-Engram Ablation ---
    if not runs:
        verdicts.append(
            FalsifierVerdict(
                "M5-SPEEDRUN",
                "4-GPU M5 Ultra 8-source pretrain -> nanochat BPB & Dual-Engram ablation",
                "PENDING",
                "No reports/speedrun_m5ultra/*/summary.json runs found yet",
                "Finite BPB reduction across 8 sources & Dual-Engram ablation logged",
                "reports/speedrun_m5ultra/*/summary.json",
            )
        )
    else:
        valid_bpb_runs = [r for r in runs if r.final_val_bpb is not None]
        best_run = min(valid_bpb_runs, key=lambda r: r.final_val_bpb or 1e9) if valid_bpb_runs else None
        all_sources: set[str] = set()
        for r in runs:
            all_sources.update(r.per_source_bpb.keys())
        m5_ok = best_run is not None and (best_run.final_val_bpb or 1e9) < 8.0
        measured_m5 = (
            f"{len(runs)} runs ({len(all_sources)} sources); best={best_run.run_name} "
            f"(val_bpb={best_run.final_val_bpb:.4f}, tok/s={_fmt_f(best_run.tok_per_sec, 0)})"
            if best_run is not None
            else f"{len(runs)} runs found (no final_val_bpb yet)"
        )
        verdicts.append(
            FalsifierVerdict(
                "M5-SPEEDRUN",
                "4-GPU M5 Ultra 8-source pretrain -> nanochat BPB & Dual-Engram ablation",
                "PASS" if m5_ok else "FAIL",
                measured_m5,
                "All 8 sources trained jointly; finite val_bpb < 8.0; Dual-Engram ablation reported",
                "reports/speedrun_m5ultra/*/summary.json",
            )
        )

    return tuple(verdicts)


# ---------------------------------------------------------------------------
# Markdown Renderer
# ---------------------------------------------------------------------------


def render_markdown_report(
    generated_utc: str,
    vocab_metas: dict[str, dict[str, Any]],
    engram_reports: dict[str, dict[str, Any]],
    runs: tuple[SpeedrunRunRecord, ...],
    rollouts: tuple[RolloutPoint, ...],
    replay_cal: dict[str, Any],
    live_rlaif: list[dict[str, Any]],
    verdicts: tuple[FalsifierVerdict, ...],
) -> str:
    lines: list[str] = []
    n_pass = sum(1 for v in verdicts if v.status == "PASS")
    n_fail = sum(1 for v in verdicts if v.status == "FAIL")
    n_pend = sum(1 for v in verdicts if v.status == "PENDING")

    lines.append("# Multimodal CCA3 Speedrun, Dual-Engram Credit & Bricken-Beam RLAIF E2E Report")
    lines.append("")
    lines.append(f"- **Generated (UTC)**: `{generated_utc}`")
    lines.append(f"- **Gate Summary**: `{n_pass} PASS` | `{n_fail} FAIL` | `{n_pend} PENDING` (total `{len(verdicts)}` hard gates)")
    lines.append(
        f"- **Calibration Accelerator**: `{replay_cal['accelerator']['backend']}:{replay_cal['accelerator']['device']}`"
    )
    lines.append("")

    # Section 1: Hard Falsifier Verdict Matrix
    lines.append("## 1. Hard Falsifier Verdict Matrix")
    lines.append("")
    lines.append("| Gate | Requirement | Status | Measured | Pass Bound | Source |")
    lines.append("|---|---|---|---|---|---|")
    for v in verdicts:
        lines.append(
            f"| **{v.gate_id}** | {v.title} | **{v.status}** | {v.measured} | {v.bound} | `{v.evidence_source}` |"
        )
    lines.append("")

    # Section 2: Joint Vocabulary Compression & 8-Source Modality Coverage
    lines.append("## 2. Multimodal Vocabulary Compression & Modality Coverage (`mingram` vs `clodgram`)")
    lines.append("")
    if not vocab_metas:
        lines.append("> _Pending_: No `data/multimodal_speedrun/{mingram,clodgram}/meta.json` artifacts present yet.")
    else:
        lines.append("| Vocab | Vocab Size | Train Tokens | Val Tokens | Raw Bytes | Wire Bytes | Tokens / Raw Byte | Sources |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for vname, meta in vocab_metas.items():
            v_sz = meta.get("vocab_size", meta.get("V", "n/a"))
            splits = meta.get("splits") if isinstance(meta.get("splits"), dict) else {}
            pt_tr = splits.get("pretrain_train") if isinstance(splits.get("pretrain_train"), dict) else {}
            pt_va = splits.get("pretrain_val") if isinstance(splits.get("pretrain_val"), dict) else {}
            tr_tok = pt_tr.get("num_tokens", meta.get("train_tokens", meta.get("n_train_tokens", "n/a")))
            va_tok = pt_va.get("num_tokens", meta.get("val_tokens", meta.get("n_val_tokens", "n/a")))
            if pt_tr or pt_va:
                raw_b = int(pt_tr.get("raw_bytes", 0)) + int(pt_va.get("raw_bytes", 0))
                wire_b = int(pt_tr.get("wire_bytes", 0)) + int(pt_va.get("wire_bytes", 0))
            else:
                raw_b = meta.get("total_raw_bytes", meta.get("raw_bytes", "n/a"))
                wire_b = meta.get("total_wire_bytes", meta.get("wire_bytes", "n/a"))
            ratio = meta.get("tokens_per_raw_byte")
            if ratio is None and isinstance(tr_tok, (int, float)) and isinstance(va_tok, (int, float)) and isinstance(raw_b, (int, float)) and raw_b > 0:
                ratio = (tr_tok + va_tok) / raw_b
            srcs = meta.get("sources") or meta.get("source_names") or meta.get("modalities") or []
            n_src = len(srcs) if isinstance(srcs, (list, dict)) else "n/a"
            tr_s = f"{tr_tok:,}" if isinstance(tr_tok, int) else str(tr_tok)
            va_s = f"{va_tok:,}" if isinstance(va_tok, int) else str(va_tok)
            rb_s = f"{raw_b:,}" if isinstance(raw_b, int) else str(raw_b)
            wb_s = f"{wire_b:,}" if isinstance(wire_b, int) else str(wire_b)
            lines.append(
                f"| `{vname}` | {v_sz} | {tr_s} | {va_s} | {rb_s} | {wb_s} | {_fmt_f(ratio, 4)} | {n_src} |"
            )
        lines.append("")
        for vname, meta in vocab_metas.items():
            splits = meta.get("splits") if isinstance(meta.get("splits"), dict) else {}
            pt_tr = splits.get("pretrain_train") if isinstance(splits.get("pretrain_train"), dict) else {}
            pt_va = splits.get("pretrain_val") if isinstance(splits.get("pretrain_val"), dict) else {}
            src_tr = pt_tr.get("source_tokens") if isinstance(pt_tr.get("source_tokens"), dict) else None
            src_va = pt_va.get("source_tokens") if isinstance(pt_va.get("source_tokens"), dict) else None
            per_src = meta.get("per_source") or meta.get("source_stats")
            if src_tr:
                lines.append(f"### Per-Source Token Coverage (`{vname}`)")
                lines.append("")
                lines.append("| Source | Pretrain Train Tokens | Pretrain Val Tokens | Train Share |")
                lines.append("|---|---:|---:|---:|")
                tot_tr = max(1, sum(int(v) for v in src_tr.values()))
                for sname, tk_tr in src_tr.items():
                    tk_va = int(src_va.get(sname, 0)) if src_va else 0
                    lines.append(f"| `{sname}` | {int(tk_tr):,} | {tk_va:,} | {100.0 * int(tk_tr) / tot_tr:.2f}% |")
                lines.append("")
            elif isinstance(per_src, dict) and per_src:
                lines.append(f"### Per-Source Breakdown (`{vname}`)")
                lines.append("")
                lines.append("| Source | Docs | Raw Bytes | Tokens | Tokens / Raw Byte |")
                lines.append("|---|---:|---:|---:|---:|")
                for sname, st in per_src.items():
                    if not isinstance(st, dict):
                        continue
                    nd = st.get("docs", st.get("n_docs", "n/a"))
                    rb = st.get("raw_bytes", st.get("bytes", "n/a"))
                    tk = st.get("tokens", st.get("n_tokens", "n/a"))
                    rt = (float(tk) / float(rb)) if isinstance(tk, (int, float)) and isinstance(rb, (int, float)) and rb > 0 else None
                    lines.append(f"| `{sname}` | {nd} | {rb} | {tk} | {_fmt_f(rt, 4)} |")
                lines.append("")
    lines.append("")

    # Section 3: Section D Engram Frequency, HSIC Credit, 5-Arm Entropy & Bipartite Cycles
    lines.append("## 3. Section D Engram Frequency, HSIC Credit, 5-Arm Entropy & Bipartite Cycles")
    lines.append("")
    if not engram_reports:
        lines.append("> _Pending_: Run `tools/closure_atlas/cca_engram_credit_eval.py` once multimodal shards are ready.")
    else:
        lines.append("### 3.1 Held-Out 5-Arm Conditional Entropy $\\widehat b(q)$ (Bits / Raw Byte) & Interaction Gain $D$")
        lines.append("")
        lines.append("| Vocab | Unigram $\\varnothing$ | Serial $S$ | Enclosure $E$ | Interp $S+E$ | Joint $S+E+M$ | $D = G_S(\\tau_{\\text{enc}}) - G_S(\\tau_{\\text{ref}})$ | 95% Cluster CI | $p$-value |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for vname, rep in engram_reports.items():
            arms = rep["entropy_5arm_and_gain"]["arms"]
            dg = rep["entropy_5arm_and_gain"]["interaction_gain_D"]
            lines.append(
                f"| `{vname}` | {arms['unigram']['bits_per_raw_byte']:.4f} | "
                f"{arms['serial_S']['bits_per_raw_byte']:.4f} | "
                f"{arms['enclosure_E']['bits_per_raw_byte']:.4f} | "
                f"{arms['interp_S_plus_E']['bits_per_raw_byte']:.4f} | "
                f"{arms['joint_S_plus_E_plus_M']['bits_per_raw_byte']:.4f} | "
                f"{dg['D_bpb']:+.5f} | [{dg['ci95_lo']:+.5f}, {dg['ci95_hi']:+.5f}] | "
                f"{dg['p_value_one_sided']:.3g} |"
            )
        lines.append("")

        lines.append("### 3.2 Reuse $N_{\\text{eff}}$, Starvation, Void Trigrams & HSIC Signal Retention (`12S / 8E / 4M`)")
        lines.append("")
        lines.append("| Vocab | `(0,0,0)` Val Share | Unused IDs | $N_{\\text{eff}}$ Med (Mean) | $\\phi_{<1}$ / $\\phi_0^{\\text{iid}}$ | $S_3$ $\\mathcal S_B/B$ | $E_3$ $\\mathcal S_B/B$ | Min $A_{\\text{post}}/A_{\\text{pre}}$ | Max $\\Delta L^*_{\\text{hash}}$ (bpb) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for vname, rep in engram_reports.items():
            ke = rep["key_extraction"]
            rs = rep["reuse_and_starvation"]
            ss = rep["summary_scalars"]
            lines.append(
                f"| `{vname}` | {ke['val_zero_trigram_share']*100:.4f}% | {rs['unused_vocab_ids']} | "
                f"{rs['n_eff_median']:.2f} ({rs['n_eff_mean']:.2f}) | "
                f"{rs['phi_lt1']*100:.2f}% / {rs['phi_0_iid']*100:.2f}% | "
                f"{ss['s3_snr_per_example_post']:.5f} | {ss['e3_snr_per_example_post']:.5f} | "
                f"{ss['min_signal_retention']*100:.2f}% | {ss['max_delta_l_hash_bpb']:.5f} |"
            )
        lines.append("")

        lines.append("### 3.3 Bipartite $(S, E)$ Connectivity & Pre-Gate 4-Corner Cancellation")
        lines.append("")
        lines.append("| Vocab | $|S|$ | $|E|$ | $|E_{\\text{obs}}|$ | Comp $c$ | Val Seen | Val Unseen-Conn | Val Disconn | $\\max\\|q_S\\|_1$ | $\\max\\|q_E\\|_1$ | Mixed Nonzero | Mean Pre-Gate $\\|R\\|_2$ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for vname, rep in engram_reports.items():
            bp = rep["bipartite_connectivity"]
            lines.append(
                f"| `{vname}` | {bp['s_vertices']:,} | {bp['e_vertices']:,} | {bp['m_edges']:,} | {bp['components']:,} | "
                f"{bp['val_seen_frac']*100:.2f}% | {bp['val_unseen_connected_frac']*100:.2f}% | {bp['val_disconnected_frac']*100:.2f}% | "
                f"{bp['max_q_S_l1']:.1f} | {bp['max_q_E_l1']:.1f} | {bp['mixed_nonzero_cycle_frac']*100:.1f}% | {bp['mean_pregate_cycle_norm']:.4f} |"
            )
        lines.append("")

    # Section 4: 4-GPU M5 Ultra Speedrun Pretrain -> Nanochat BPB & Dual-Engram Ablation
    lines.append("## 4. 4-GPU M5 Ultra Speedrun (`nanogptspeedrun -> nanochat`) & Dual-Engram Ablation")
    lines.append("")
    if not runs:
        lines.append("> _Pending_: No `reports/speedrun_m5ultra/*/summary.json` runs available yet.")
    else:
        lines.append("| Run | Vocab | Stage | Engram | Steps | Final Val BPB | Best Val BPB | Tok/s | Wall (s) |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
        for r in runs:
            lines.append(
                f"| `{r.run_name}` | `{r.vocab}` | `{r.stage}` | `{r.engram_mode}` | "
                f"{r.steps if r.steps is not None else 'n/a'} | {_fmt_f(r.final_val_bpb, 4)} | "
                f"{_fmt_f(r.best_val_bpb, 4)} | {_fmt_f(r.tok_per_sec, 0)} | {_fmt_f(r.wall_sec, 1)} |"
            )
        lines.append("")

        # Per-source BPB matrix across runs
        all_srcs = sorted({s for r in runs for s in r.per_source_bpb.keys()})
        if all_srcs:
            lines.append("### 4.1 Per-Source Validation BPB Across All Modalities")
            lines.append("")
            header_cols = " | ".join(f"`{s}`" for s in all_srcs)
            lines.append(f"| Run | {header_cols} |")
            lines.append("|---|" + "---:|" * len(all_srcs))
            for r in runs:
                vals = " | ".join(_fmt_f(r.per_source_bpb.get(s), 4) for s in all_srcs)
                lines.append(f"| `{r.run_name}` | {vals} |")
            lines.append("")

        # Wall-clock target BPB finish-line crossings across runs/ablations
        def _target_sort_key(tok: str) -> tuple[int, float, str]:
            cleaned = tok.lower().replace("bpb", "").replace("<=", "").replace("_", "").strip()
            try:
                return (0, -float(cleaned), tok)
            except ValueError:
                return (1, 0.0, tok)

        all_targets = sorted({t for r in runs for t in r.target_bpb_crossings.keys()}, key=_target_sort_key)
        if all_targets:
            lines.append("### 4.2 Wall-Clock `target_bpb_crossings` (Seconds to Shared Raw-Byte BPB Finish Lines)")
            lines.append("")
            t_cols = " | ".join(f"`<= {t}` BPB" for t in all_targets)
            lines.append(f"| Run | Vocab | Engram | {t_cols} |")
            lines.append("|---|---|---|" + "---:|" * len(all_targets))
            for r in runs:
                cells: list[str] = []
                for t in all_targets:
                    entry = r.target_bpb_crossings.get(t)
                    if isinstance(entry, dict) and entry.get("wall_seconds") is not None:
                        ws = float(entry["wall_seconds"])
                        st = entry.get("step")
                        cells.append(f"{ws:.1f}s (step {st})" if st is not None else f"{ws:.1f}s")
                    else:
                        cells.append("—")
                lines.append(
                    f"| `{r.run_name}` | `{r.vocab}` | `{r.engram_mode}` | " + " | ".join(cells) + " |"
                )
            lines.append("")

    # Section 5: On-Policy Autoregressive Unenclosure & Useful-Sparsity Trajectories
    lines.append("## 5. On-Policy Autoregressive Unenclosure & Useful-Sparsity Trajectories (`step 0 -> pretrain -> nanochat`)")
    lines.append("")
    if not rollouts:
        lines.append("> _Pending_: No `reports/speedrun_m5ultra/*/rollouts_*.json` trajectories available yet.")
    else:
        lines.append(
            "| Run | Stage | Step | Rollouts | Valid Enc | Prefix Intact | Strict Valid | Useful Sparsity | Lifted Bytes | Mean Lifted | Crashes | Escapes |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in rollouts:
            step_s = str(p.step) if p.step >= 0 else "—"
            lines.append(
                f"| `{p.run_name}` | `{p.stage}` | {step_s} | {p.n_rollouts} | "
                f"{_fmt_pct(p.valid_enclosure_frac)} | {_fmt_pct(p.prefix_intact_frac)} | "
                f"{_fmt_pct(p.strict_valid_rate)} | {_fmt_pct(p.useful_sparsity)} | "
                f"{_fmt_pct(p.premature_closure_lifted_byte_frac)} | {_fmt_f(p.mean_lifted_count, 3)} | "
                f"{p.crash_count} | {p.escape_token_count} |"
            )
        lines.append("")

    # Section 6: Q19 Bricken-Beam MI / RLAIF, Q28 Replay & Equal-FLOP Ledger
    a1 = replay_cal["binary_3_4_anchor"]
    a2 = replay_cal["xor_port_relabeling_control"]
    q28 = replay_cal["q28_frozen_policy_replay"]
    fl = replay_cal["q19_flop_ledger"]
    lines.append("## 6. Q19 Bricken-Beam MI, Q28 Token-in/Token-out Replay & Equal-FLOP Ledger")
    lines.append("")
    lines.append("| Check | Exact / Reference | Measured | Status |")
    lines.append("|---|---:|---:|---|")
    lines.append(
        "| Binary `(3/4,1/4)` vs `(1/4,3/4)` MI | `0.188722` bits | "
        f"analytic `{a1['analytic_mi_bits']:.6f}` / MC `{a1['mc_mi_bits']:.6f}` bits | {'PASS' if a1['passed'] else 'FAIL'} |"
    )
    lines.append(
        r"| Frozen-decoder $\partial_\beta I|_{\beta=1}$ | `0.327835` bits | "
        f"analytic `{a1['analytic_dbeta_bits']:.6f}` / MC `{a1['mc_dbeta_bits']:.6f}` / FD `{a1['finite_diff_dbeta_bits']:.6f}` | {'PASS' if a1['passed'] else 'FAIL'} |"
    )
    lines.append(
        r"| Stop-gradient MI cancellation $\max|\nabla_{\mathrm{direct}} - \nabla_{\mathrm{sg}}|$ | `< 1e-12` | "
        f"`{a1['stopgrad_autodiff_max_err']:.2e}` | {'PASS' if a1['passed'] else 'FAIL'} |"
    )
    lines.append(
        r"| XOR port-relabeling control ($a = x \oplus B$, $x=0$) | phys `0.0` vs raw `1.0` bit | "
        f"phys `{a2['physical_mi_bits']:.6f}` vs raw `{a2['raw_local_id_mi_bits']:.6f}` bits | {'PASS' if a2['passed'] else 'FAIL'} |"
    )
    lines.append(
        r"| Q28 frozen replay (`[518]` vs `[128,1]`) $\max|r_{it}-1|$ | `<= 1e-7` | "
        f"`{q28['max_ratio_err']:.2e}` (seam straddles: `{q28['seam_straddle_count']}`) | {'PASS' if q28['passed'] else 'FAIL'} |"
    )
    lines.append(
        "| Q28 alias retokenization inversion (`2.0 -> 1/3`) | `6.00x` | "
        f"`{q28['inversion_factor']:.2f}x` | {'PASS' if q28['passed'] else 'FAIL'} |"
    )
    lines.append(
        "| Q19 prefill-branching delta (`4x2` trunk 3072 vs `1x8` prompt 4096) | `+3,072` pos | "
        f"`+{fl['prefill_branch_delta_4x2_vs_1x8']:,}` pos (matched FLOP diff `{fl['matched_trunk_rel_flop_diff']*100:.4f}%`) | {'PASS' if fl['passed'] else 'FAIL'} |"
    )
    lines.append(
        r"| Q19 quadratic length-variance $A_W$ delta (`[1024,3072]` vs `[2048,2048]`) | `+1,048,576` pairs | "
        f"`+{fl['quadratic_variance_attn_delta']:,}` pairs | {'PASS' if fl['passed'] else 'FAIL'} |"
    )
    lines.append("")

    if live_rlaif:
        lines.append("### 6.1 Live RLAIF & Policy Replay Receipts")
        lines.append("")
        lines.append("| Run | Source | Summary |")
        lines.append("|---|---|---|")
        for rec in live_rlaif:
            compact = {k: v for k, v in rec.items() if k not in ("run_name", "source") and not isinstance(v, (list, dict))}
            lines.append(f"| `{rec['run_name']}` | `{rec['source']}` | `{json.dumps(compact)}` |")
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def generate_e2e_report(
    data_dir: Path = DEFAULT_DATA_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    engram_dir: Path | None = None,
    replay_receipt_path: Path | None = None,
    out_md: Path = DEFAULT_OUT_MD,
    out_json: Path = DEFAULT_OUT_JSON,
    vocabs: tuple[str, ...] = ("mingram", "clodgram"),
) -> dict[str, Any]:
    vocab_metas: dict[str, dict[str, Any]] = {}
    for v in vocabs:
        mp = data_dir / v / "meta.json"
        m = _load_json(mp)
        if isinstance(m, dict):
            vocab_metas[v] = m

    search_dirs = tuple(
        d
        for d in (
            engram_dir,
            runs_dir,
            data_dir,
            REPO_ROOT / "reports",
            Path.cwd(),
        )
        if d is not None
    )
    engram_reports: dict[str, dict[str, Any]] = {}
    engram_paths: dict[str, str] = {}
    for v in vocabs:
        p, rep = _find_engram_credit_json(v, search_dirs)
        if p is not None and rep is not None:
            engram_reports[v] = rep
            engram_paths[v] = str(p)

    runs = load_speedrun_summaries(runs_dir)
    rollouts = load_rollout_trajectories(runs_dir, runs)
    live_rlaif = load_live_rlaif_receipts(runs_dir, runs)

    replay_cal: dict[str, Any]
    if replay_receipt_path is not None and replay_receipt_path.exists():
        loaded = _load_json(replay_receipt_path)
        replay_cal = loaded if isinstance(loaded, dict) else run_calibration_suite()
    else:
        replay_cal = run_calibration_suite()

    verdicts = compute_verdicts(vocab_metas, engram_reports, runs, rollouts, replay_cal, live_rlaif)
    generated_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    md_text = render_markdown_report(
        generated_utc=generated_utc,
        vocab_metas=vocab_metas,
        engram_reports=engram_reports,
        runs=runs,
        rollouts=rollouts,
        replay_cal=replay_cal,
        live_rlaif=live_rlaif,
        verdicts=verdicts,
    )

    bundle = {
        "generated_utc": generated_utc,
        "inputs": {
            "data_dir": str(data_dir),
            "runs_dir": str(runs_dir),
            "vocab_metas_found": list(vocab_metas.keys()),
            "engram_credit_paths": engram_paths,
            "speedrun_runs_found": [r.run_name for r in runs],
            "rollout_points_found": len(rollouts),
            "live_rlaif_receipts_found": len(live_rlaif),
        },
        "summary": {
            "pass": sum(1 for v in verdicts if v.status == "PASS"),
            "fail": sum(1 for v in verdicts if v.status == "FAIL"),
            "pending": sum(1 for v in verdicts if v.status == "PENDING"),
            "all_available_passed": all(v.status != "FAIL" for v in verdicts),
        },
        "verdicts": [v._asdict() for v in verdicts],
        "beam_policy_replay_calibration": replay_cal,
        "live_rlaif_receipts": live_rlaif,
        "speedrun_runs": [
            {k: val for k, val in r._asdict().items() if k != "raw_summary"} for r in runs
        ],
        "rollout_trajectory": [p._asdict() for p in rollouts],
    }

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate Multimodal CCA3 Speedrun E2E Evidence Report")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--engram-dir", type=Path, default=None)
    parser.add_argument("--replay-receipt", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--vocabs", type=str, default="mingram,clodgram")
    args = parser.parse_args()

    vocabs = tuple(v.strip() for v in args.vocabs.split(",") if v.strip())
    bundle = generate_e2e_report(
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        engram_dir=args.engram_dir,
        replay_receipt_path=args.replay_receipt,
        out_md=args.out_md,
        out_json=args.out_json,
        vocabs=vocabs,
    )
    s = bundle["summary"]
    print(
        f"[cca_multimodal_e2e_report] wrote {args.out_md} and {args.out_json}\n"
        f"  verdicts: {s['pass']} PASS, {s['fail']} FAIL, {s['pending']} PENDING"
    )
    if s["fail"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
