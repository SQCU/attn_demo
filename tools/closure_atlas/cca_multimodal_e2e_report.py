"""Report observed multimodal gates. Missing evidence remains pending.

The report separates finite calibration, shard measurements and future
model outcomes. No report status authorizes training.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from itertools import zip_longest
from pathlib import Path
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VENV_LIB = REPO_ROOT / ".venv" / "lib"
if _VENV_LIB.is_dir() and str(_VENV_LIB) not in sys.path:
    sys.path.insert(0, str(_VENV_LIB))

from src.data import header as cca_header
from src.data.cca.beam_policy_replay import run_calibration_suite
from src.data.cca.multimodal_sampler import SOURCE_ORDER
from src.data.cca_speedrun_shards import SPLITS, file_sha256
from tools.closure_atlas.cca_engram_credit_eval import HEAD_TAGS, load_shard_split, shard_identity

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
    crash_count: int | None
    escape_token_count: int | None
    exception_count: int | None
    mean_bytes_recovered: float | None
    pending_frac: float | None
    modality_counts: dict[str, int]


# ---------------------------------------------------------------------------
# Artifact Loaders (Schema-Resilient)
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    def finite(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{path}: non-finite measurement {value}")
        return number

    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=finite, parse_float=finite)
    if not isinstance(data, (dict, list)):
        raise ValueError(f"{path}: expected object or list")
    return data


def _find_engram_credit_json(
    vocab: str,
    engram_dirs: tuple[Path, ...],
) -> tuple[Path | None, dict[str, Any] | None]:
    fname = f"engram_credit_{vocab}.json"
    for d in engram_dirs:
        p = d / fname
        if p.exists():
            data = _load_json(p)
            if not isinstance(data, dict):
                raise ValueError(f"{p}: expected a credit object")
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
        if isinstance(v, float) and v.is_integer():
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
            raise ValueError(f"{spath}: expected a summary object")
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

    # A sample list supplies a count only, never implied success counters.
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
    )
    crash_cnt = _extract_int(obj, "crash_count", "crashes")
    escape_cnt = _extract_int(obj, "escape_token_count", "escape_tokens", "escapes")
    exc_cnt = _extract_int(obj, "exception_count", "exceptions", "total_detokenize_exceptions")
    mean_bytes = _extract_float(obj, "mean_bytes_recovered", "avg_bytes_recovered", "mean_outer_bytes_len")

    # Entry lists may be rank-local or illustrative. Only explicit all-rank
    # counters can establish zero crashes, exceptions or escape tokens.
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
        crash_count=crash_cnt,
        escape_token_count=escape_cnt,
        exception_count=exc_cnt,
        mean_bytes_recovered=mean_bytes,
        pending_frac=_extract_float(obj, "pending_frac"),
        modality_counts={key: _extract_int(_as_dict(row), "total_rollouts", "n_rollouts") or 0
                         for key, row in _as_dict(obj.get("by_modality")).items()},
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
        directory = rpath.parent if rpath.parent.name != "rollouts" else rpath.parent.parent
        run_name = next((r.run_name for r in runs if Path(r.summary_path).parent == directory), directory.name)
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


def _paired_population(data_dir: Path, vocabs: tuple[str, ...]) -> tuple[bool, str]:
    """Compare actual ordered releases, without assuming equal token lengths."""
    tables = [cca_header.vocab((data_dir / "vocabs" / f"{name}.ccv").read_bytes()) for name in vocabs]
    count = 0
    for name in SPLITS:
        shards = [load_shard_split(data_dir / v, name) for v in vocabs]
        for index, docs in enumerate(zip_longest(*(s.docs for s in shards))):
            if None in docs or len({(d.doc_id, d.origin, d.modality, d.raw_bytes, d.acquired_bytes, d.is_chat) for d in docs}) != 1:
                return False, f"first unmatched document at {name}[{index}]"
            releases = []
            for s, d, table in zip(shards, docs, tables, strict=True):
                ids = s.ids[d.tok_lo:d.tok_hi]
                full = cca_header.detokenize_ids(ids, table)
                if not full.strict_valid or len(full.wire) != d.wire_bytes:
                    return False, f"invalid release at {name}[{index}]"
                cut = b""
                if d.prompt_tok_len:
                    reader = cca_header.id_transducer(table)
                    reader.push_ids(ids[:d.prompt_tok_len])
                    cut = reader.snapshot().wire
                releases.append((full.wire, cut))
            if len(set(releases)) != 1:
                return False, f"wire or prompt differs at {name}[{index}]"
            count += 1
    return count > 0, f"{count} identical paired releases"


def compute_verdicts(
    vocab_metas: dict[str, dict[str, Any]],
    engram_reports: dict[str, dict[str, Any]],
    runs: tuple[SpeedrunRunRecord, ...],
    rollouts: tuple[RolloutPoint, ...],
    replay_cal: dict[str, Any],
    live_rlaif: list[dict[str, Any]],
    vocabs: tuple[str, ...] = ("mingram", "clodgram"),
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[FalsifierVerdict, ...]:
    verdicts: list[FalsifierVerdict] = []

    def record(gid, title, bound, values, detail, source):
        status = "FAIL" if False in values else "PENDING" if not values or None in values else "PASS"
        verdicts.append(FalsifierVerdict(gid, title, status, detail, bound, source))

    # Evaluate each requested vocabulary independently. A legacy failure is
    # still visible but a legacy success cannot certify a different shard.
    bindings = []
    for name in vocabs:
        meta = vocab_metas.get(name, {})
        report = engram_reports.get(name, {})
        current = report.get("schema_version") == 2
        source = f"engram_credit_{name}.json"
        bound = None
        if current and meta:
            try:
                bound = (report["artifact_sha256"] == shard_identity(data_dir / name)
                         and report["vocab_name"] == meta["vocab_name"] == name
                         and report["vocab_size"] == meta["vocab_size"])
            except FileNotFoundError:
                bound = None
        bindings.append(bound)
        coverage = []
        for split in SPLITS:
            part = meta.get("splits", {}).get(split)
            if not part:
                coverage.append(None)
                continue
            targets = part.get("source_prediction_positions", {})
            counts = part["source_tokens"]
            mods = part["modality_tokens"]
            required = ("chat" if split.startswith("chat_") else "text", "image", "motion", "audio")
            coverage.append(tuple(meta["sources"]) == SOURCE_ORDER and set(counts) == set(SOURCE_ORDER)
                            and all(targets.get(src, 0) > 0 for src in SOURCE_ORDER)
                            and min(counts.values()) > 0 and sum(counts.values()) == part["num_tokens"]
                            and all(mods.get(m, 0) > 0 for m in required)
                            and sum(mods.values()) == part["num_tokens"]
                            and min(part[k] for k in ("raw_bytes", "wire_bytes", "num_docs")) > 0)
        record(f"DATA/{name}", "Manifest and artifact identity", "all eight sources and four splits, bound to bytes",
               [*coverage, bound], f"covered splits={coverage.count(True)}/4, identity={bound}", source)

        def measure(gid, title, bound_text, checks, detail, *, name=name, bound=bound, source=source):
            record(f"{gid}/{name}", title, bound_text, [bound, *checks], detail, source)

        k = report.get("key_extraction", {})
        rs = report.get("reuse_and_starvation", {})
        shares = [k.get(f"{part}_zero_trigram_share") for part in ("train", "val")]
        measure("D-M1", "Literal zero-ID trigrams", "each split <1%, positive within-document denominator",
                [None if v is None else 0 <= v < 0.01 for v in shares] +
                [all(k.get(f"{part}_trigrams", 0) > 0 for part in ("train", "val")) if current else None],
                f"train/val={list(map(_fmt_pct, shares))}, no inference about cause")
        unused = rs.get("unused_vocab_ids")
        measure("D-M2", "Train targets and held-out origins", "zero unused, explicit disjoint external origins",
                [unused == 0 if unused is not None else None,
                 report["overlap_count"] == 0 if report.get("external_origins") else None],
                f"unused={unused}, external origins={report.get('external_origins')}, overlap={report.get('overlap_count')}")
        heads = report.get("credit_by_head", list(report.get("credit_hsic_by_family", {}).values()))
        ret = [h["signal_retention"] for h in heads if h["signal_retention"] is not None]
        losses = [h["delta_l_hash_bits_per_raw_byte"] for h in heads]
        cal = report.get("calibration", {})
        measure("D-M3", "Cross-origin address credit and empirical bucket loss",
                "CE-1, 24 heads, retention ≥85%, loss ≤0.05 bpb per head",
                [cal.get("ce1_identical_zipf", {}).get("passed"),
                 [h["head"] for h in heads] == list(range(24)) and
                 tuple(h["tag"] for h in heads) == HEAD_TAGS if current else None,
                 min(ret) >= 0.85 if ret else None, True if len(ret) == 24 else None,
                 min(losses) >= 0 and max(losses) <= 0.05 if losses else None],
                f"heads={len(heads)}, min retention={_fmt_pct(min(ret, default=None))}, "
                f"max loss={_fmt_f(max(losses, default=None))} bpb")
        entropy = report.get("entropy_5arm_and_gain", {})
        arms = entropy.get("arms")
        better = None
        if arms:
            b = {key: row["bits_per_raw_byte"] for key, row in arms.items()}
            better = len(b) == 5 and min(b.values()) >= 0 and b["interp_S_plus_E"] < min(b["serial_S"], b["enclosure_E"])
        measure("D-M4", "Five next-ID losses and legal order comparison",
                "S+E beats S and E, D > 0 at one-sided p < 0.001 on matched legal orders",
                [better, None], f"mixture wins={better}, admissible reference absent")
        replay = report.get("shard_replay", {})
        rows = [replay[s] for s in SPLITS if s in replay]
        complete = len(rows) == len(SPLITS) and all(
            s in meta.get("splits", {}) and
            replay[s]["cuts"] == meta["splits"][s]["num_tokens"] and
            replay[s]["documents"] == meta["splits"][s]["num_docs"] for s in SPLITS) if meta else None
        measure("D-M5", "Pre-action ExactView of committed IDs plus scope trace",
                "CE-4 and streaming replay, no scope mismatches, splits, merges or ID inverse errors",
                [cal.get("ce4_cl3_endpoint_leak", {}).get("passed"), complete if current else None,
                 *[r["divergent_continuations"] > 0 and not any(r[key] for key in
                    ("scope_errors", "split_comparisons", "merges_by_projection", "inverse_errors")) for r in rows]],
                f"cuts={sum(r['cuts'] for r in rows)}, divergent neighbors={sum(r['divergent_continuations'] for r in rows)}")
        chat = [replay[s] for s in ("chat_train", "chat_val") if s in replay]
        measure("PROMPT", "Chat and coarse media ExactView",
                "reconstructed prompts, repeated views with distinct continuations, no splits or merges",
                [complete if current else None, report.get("gates", {}).get("repeated_prompt_views"), *[
                    sum(r["prompt_counts"].values()) == r["documents"]
                    and not (r["prompt_errors"] or r["prompt_splits"] or r["prompt_merges"]) for r in chat]],
                f"cuts={sum(sum(r['prompt_counts'].values()) for r in chat)}, "
                f"repeated views={sum(r['prompt_repeats'] for r in chat)}, "
                f"changed continuations={sum(r['varied_suffixes'] for r in chat)}, "
                f"reference mismatches={sum(r['prompt_errors'] for r in chat)}")
        bp = report.get("bipartite_connectivity", {})
        cycles = bp.get("cycles_checked", 0)
        measure("D-M6", "Observed S3 × E3 bucket incidence", "CE-6 and nonempty cycles, exact pure cancellation",
                [cal.get("ce6_pregate_4corner_cancellation", {}).get("passed"),
                 bp["max_q_S_l1"] == bp["max_q_E_l1"] == 0 if cycles and current else None],
                f"sampled cycles={cycles}, native rows={current}")
        if name == "mingram":
            pairs = report.get("published_pairs")
            measure("TWIN", "MinGram and longest-last", "equal counts on every leaf, identical restored wire",
                    [complete if current else None, *[r["retied_leaves"] > 0 and r["parity_errors"] == 0 for r in rows]],
                    f"leaves={sum(r['retied_leaves'] for r in rows)}, changed spellings={sum(r['changed_spellings'] for r in rows)}")
            measure("PAIRS", "Published 1,024-piece dictionary", "1024² per route, 768 compounds, zero errors",
                    [report.get("gates", {}).get("published_pairs"),
                     pairs["pairs_per_route"] == 1024**2 and not pairs["errors"]
                     and pairs["compounds"] == dict.fromkeys(pairs["routes"], 768)
                     and (pairs["collapsed"], pairs["competing"], pairs["score_ties"], pairs["moved"]) == (782, 9823, 18, 4921)
                     and pairs["routes"] == ["flat", "one_section", "two_stages"] if pairs else None],
                    f"pairs per route={pairs['pairs_per_route'] if pairs else 'unmeasured'}")

    if len(vocabs) > 1:
        paired, detail = None, "current bound receipts required"
        if all(bindings):
            paired, detail = _paired_population(data_dir, vocabs)
        elif len(vocab_metas) == len(vocabs):
            for split in SPLITS:
                sizes = {(m.get("splits", {}).get(split, {}).get("num_docs"),
                          m.get("splits", {}).get(split, {}).get("raw_bytes")) for m in vocab_metas.values()}
                if len(sizes) > 1:
                    paired, detail = False, f"document or byte totals differ in {split}"
                    break
        record("PAIRED", "Cross-vocabulary population", "same documents, source units, wire bytes and cuts",
               [paired], detail, "shard manifests and ID tapes")

    # These obligations require source-side evidence absent from ID sidecars.
    record("SOURCE", "Source-level inverse, omission and protected cuts", "independent source facts and release witnesses",
           [None], "ID replay alone cannot certify source disclosure", "docs/metadata-correctness-coverage.md")

    by_run = {}
    for point in rollouts:
        by_run.setdefault(point.run_name, []).append(point)
    trajectory = [None for run in runs if run.run_name not in by_run]
    for points in by_run.values():
        ordered = sorted(points, key=lambda p: _phase_order(p.stage, p.source_file, p.step))
        metrics = []
        for p in ordered:
            trajectory.extend(None if count is None else count == 0
                              for count in (p.crash_count, p.exception_count, p.escape_token_count))
            if not p.modality_counts or p.pending_frac is None:
                trajectory.append(None)
            else:
                trajectory.append(set(p.modality_counts) == {"text", "image", "audio", "motion"}
                                  and min(p.modality_counts.values()) > 0 and 0 <= p.pending_frac <= 1
                                  and sum(p.modality_counts.values()) == p.n_rollouts)
            row = (p.valid_enclosure_frac, p.useful_sparsity, p.premature_closure_lifted_byte_frac, p.mean_lifted_count)
            if None in row or p.n_rollouts <= 0:
                trajectory.append(None)
                continue
            trajectory.append(all(0 <= x <= 1 for x in row[:3]) and row[3] >= 0)
            metrics.append((row[0], row[1], -row[2], -row[3]))
        phases = [_phase_order(p.stage, p.source_file, p.step)[0] for p in ordered]
        if any(not any(key in (p.stage + p.source_file).lower() for key in
                       ("pretrain", "stage1", "nanochat", "sft", "stage2", "rlaif")) for p in ordered[1:]):
            trajectory.append(None)
        if (not {0, 1, 3}.issubset(phases) or ordered[0].step != 0
                or len(metrics) != len(ordered) or any(p.step <= 0 for p in ordered[1:])):
            trajectory.append(None)
        else:
            trajectory.append(all(all(y >= x for x, y in zip(a, b, strict=True)) for a, b in zip(metrics, metrics[1:], strict=False))
                              and all(y > x or x == y == limit for x, y, limit in
                                      zip(metrics[0], metrics[-1], (1, 1, 0, 0), strict=True)) and metrics[-1] != metrics[0])
    record("E-AUTOREG", "On-policy unenclosure and useful sparsity",
           "step zero, pretrain, nanochat, zero crashes/exceptions/escapes, monotone improvement to limits",
           trajectory, f"{len(rollouts)} checkpoints across {len(by_run)} runs", "rollouts_*.json")

    # --- Section F: Q19 MI/RLOO, Q28 Replay, Q19 FLOP Ledger ---
    a1 = replay_cal["binary_3_4_anchor"]
    a2 = replay_cal["xor_port_relabeling_control"]
    q28 = replay_cal["q28_frozen_policy_replay"]
    fl = replay_cal["q19_flop_ledger"]
    rloo_d = replay_cal["stratified_rloo_and_dissociation"]

    mi = 1 + .75 * math.log2(.75) + .25 * math.log2(.25)
    dbeta = 3 / 16 * math.log(3)**2 / math.log(2)
    grad_err = _extract_float(a1, "stopgrad_autodiff_max_err")
    # The Monte Carlo accelerator does not identify the autodiff backend.
    grad_ran = a1.get("stopgrad_autodiff_ran") is True
    record("F-GRAD", "Stop-gradient cancellation", "measured autodiff error <1e-12",
           [0 <= grad_err < 1e-12 if grad_ran and grad_err is not None else None],
           f"autodiff error={grad_err if grad_ran else 'unverified'}", "beam_policy_replay.py")
    fm1_ok = (
        a1["passed"] is True and a2["passed"] is True and rloo_d["passed"] is True
        and abs(a1["analytic_mi_bits"] - mi) < 1e-12 and abs(a1["analytic_dbeta_bits"] - dbeta) < 1e-12
        and abs(a1["finite_diff_dbeta_bits"] - dbeta) < 1e-8
        and a1["mc_samples"] > 0 and abs(a1["mc_mi_bits"] - mi) <= .004
        and abs(a1["mc_dbeta_bits"] - dbeta) <= .008
        and abs(a2["physical_mi_bits"]) < 1e-12 and abs(a2["raw_local_id_mi_bits"] - 1) < 1e-12
        and rloo_d["rloo_baselines_exact"] is True and list(rloo_d["rloo_weight_sums"]) == [.25, .75]
        and all(abs(rloo_d[key]["mi_bits"] - mi_bits) < 1e-12 and rloo_d[key]["error_rate"] == error
                for key, mi_bits, error in (("copier", 1, 0), ("coin", 0, .5), ("swap", 1, 1)))
        and abs(a1["sequence_mixture_2step_bits"] - 1) < 1e-12
        and abs(a1["naive_per_token_mixture_2step_bits"] - 2) < 1e-12
    )
    verdicts.append(
        FalsifierVerdict(
            "F-M1",
            "Q19 Binary(3/4,1/4) MI & d_beta I + XOR Port-Relabeling Control",
            "PASS" if fm1_ok else "FAIL",
            f"I={a1['analytic_mi_bits']:.6f} (MC {a1['mc_mi_bits']:.6f}), d_beta I={a1['analytic_dbeta_bits']:.6f} "
            f"(MC {a1['mc_dbeta_bits']:.6f}), XOR phys={a2['physical_mi_bits']:.6f} vs raw={a2['raw_local_id_mi_bits']:.6f} bits",
            "I=0.188722 bits, d_beta I=0.326486 bits; XOR physical=0.0 vs raw=1.0 bit",
            "src/data/cca/beam_policy_replay.py",
        )
    )

    record("F-M2", "Frozen replay calibration and alias inversion",
           "max ratio error ≤1e-7, zero seam straddles, 6× inversion",
           [q28["passed"] is True, q28["seam_straddle_count"] == 0, 0 <= q28["max_ratio_err"] <= 1e-7,
            abs(q28["inversion_true_ratio"] - 2) < 1e-12,
            abs(q28["inversion_retok_ratio"] - 1 / 3) < 1e-12,
            abs(q28["inversion_factor"] - 6) < 1e-12],
           f"calibration error={q28['max_ratio_err']:.3g}, inversion={q28['inversion_factor']:.3g}",
           "beam_policy_replay.py")
    record("F-CAL", "Calibration receipt", "all calibration families passed",
           [replay_cal.get("all_passed"), True if grad_ran else None], "combined receipt status", "beam_policy_replay.py")
    live = []
    for receipt in live_rlaif:
        err = _extract_float(receipt, "max_ratio_err", "worst_tito_ratio_err", "max_tito_ratio_err")
        tol = _extract_float(receipt, "ratio_tol")
        steps = _extract_int(receipt, "steps", "total_steps")
        if err is not None:
            live.append(0 <= err <= .02)
        live.append(0 <= err <= tol <= .02 if err is not None and tol is not None and steps and steps > 0 else None)
    record("F-LIVE", "Live frozen-policy ratio", "positive steps and error ≤ declared tolerance ≤0.02",
           live, f"live receipts={len(live_rlaif)}", "stage2b_bricken_rlaif")

    beam_ledger = _as_dict(fl.get("beam_4x2"))
    extra = _extract_int(beam_ledger, "extra_cross_score_flops")
    total = _extract_int(beam_ledger, "total_with_cross_scores")
    actor = _extract_int(beam_ledger, "total_fwd_flops")
    record("F-CROSS", "Sibling scoring FLOPs", "full cost includes additional sibling scores",
           [extra > 0 and actor > 0 and actor + extra == total if None not in (extra, actor, total) else None],
           f"actor={actor}, additional={extra}, total={total}", "beam_policy_replay.py")
    verdicts.append(
        FalsifierVerdict(
            "F-M3",
            "Q19 Matched actor FLOPs before sibling scoring",
            "PASS" if (fl["passed"] is True and fl["prefill_branch_delta_4x2_vs_1x8"] == 3072
                       and 0 <= fl["matched_trunk_rel_flop_diff"] <= .01
                       and fl["quadratic_variance_attn_delta"] == 1024**2) else "FAIL",
            f"prefill_delta(4x2 vs 1x8)=+{fl['prefill_branch_delta_4x2_vs_1x8']:,} pos, "
            f"matched_rel_diff={fl['matched_trunk_rel_flop_diff']*100:.4f}%, "
            f"quad_var_attn_delta=+{fl['quadratic_variance_attn_delta']:,}",
            "Exact +3,072 prefill delta; matched trunk FLOP parity <= 1.0%; quadratic A_W variance accounted",
            "src/data/cca/beam_policy_replay.py",
        )
    )

    outcomes, modes = [], {}
    identities = {}
    for name in vocabs:
        directory = data_dir / name
        book = data_dir / "vocabs" / f"{name}.ccv"
        if name in vocab_metas and book.is_file():
            identities[name] = (file_sha256(directory / "meta.json"), file_sha256(book))
    for run in runs:
        raw = run.raw_summary
        provenance = _as_dict(raw.get("provenance"))
        identity = (provenance.get("metadata_sha256"), provenance.get("vocab_sha256"))
        bound_run = (identity == identities[run.vocab] and provenance.get("vocab_name") == run.vocab
                     if run.vocab in identities and all(identity) else None)
        outcomes.append(bound_run)
        stage = _as_dict(raw.get("stage1_pretrain"))
        budget = _extract_int(stage, "global_tokens_processed")
        outcomes.extend([
            raw.get("world_size") == 4 if "world_size" in raw else None,
            0 < run.final_val_bpb < 8 if _extract_float(raw, "final_val_bpb") is not None else None,
            set(run.per_source_bpb) == set(SOURCE_ORDER) and all(v > 0 for v in run.per_source_bpb.values()),
            (stage.get("steps") or 0) > 0, (_as_dict(raw.get("stage2a_nanochat_sft")).get("steps") or 0) > 0,
        ])
        final = _as_dict(raw.get("final_pretrain_val"))
        sources = _as_dict(final.get("per_source"))
        post_sft = _as_dict(_as_dict(raw.get("stage2a_nanochat_sft")).get("pretrain_val"))
        retention = _as_dict(post_sft.get("per_source"))
        start = _as_dict(_as_dict(stage.get("initial_val")).get("per_source"))
        end = _as_dict(_as_dict(stage.get("final_val")).get("per_source"))
        size = _extract_int(_as_dict(raw.get("model_config")), "vocab_size")
        if not size or size <= 1 or set(sources) != set(SOURCE_ORDER):
            outcomes.append(None)
        else:
            # A uniform predictor already clears 8 bpb on the retained
            # validation tapes. Compare on exactly the scored positions.
            for key, part in sources.items():
                n = _extract_float(part, "tokens")
                raw_bytes = _extract_float(part, "raw_bytes")
                bpb = _extract_float(part, "bpb")
                if None in (n, raw_bytes, bpb) or key not in run.per_source_bpb:
                    outcomes.append(None)
                    continue
                retained = _as_dict(retention.get(key))
                retained_bpb = _extract_float(retained, "bpb")
                outcomes.append(
                    retained.get("tokens") == n and retained.get("raw_bytes") == raw_bytes
                    and 0 < retained_bpb * raw_bytes < math.log2(size) * n
                    if retained_bpb is not None else None
                )
                before, after = _as_dict(start.get(key)), _as_dict(end.get(key))
                first, last = _extract_float(before, "bpb"), _extract_float(after, "bpb")
                support = [(_extract_float(row, "tokens"), _extract_float(row, "raw_bytes"))
                           for row in (before, after)]
                if first is None or last is None or any(None in pair for pair in support):
                    outcomes.append(None)
                else:
                    outcomes.append(all(pair == (n, raw_bytes) for pair in support) and 0 < last < first)
                outcomes.append(n > 0 and raw_bytes > 0 and 0 < bpb < math.log2(size) * n / raw_bytes
                                and abs(bpb - run.per_source_bpb[key]) <= 1e-6)
        if bound_run and budget and budget > 0 and raw.get("vocab_name") and raw.get("engram_mode"):
            modes.setdefault((run.vocab, budget), set()).add(run.engram_mode)
    for name in vocabs:
        matched = any(v == name and "dual" in group and group.intersection({"serial", "none"})
                      for (v, _), group in modes.items())
        outcomes.append(True if matched else None)
    record("M5-SPEEDRUN", "Four-rank eight-source BPB and ablation coverage",
           "each source improves from step zero at equal counts, beats uniform after SFT, total <8, matched dual/control",
           outcomes, f"runs={len(runs)}, observed budget groups={len(modes)}", "summary.json")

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
    lines.append("This report records evidence only. Legacy receipts cannot establish current passes.")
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

    # Section 3: Section D Engram Frequency, Cross-Origin Credit, 5-Arm Entropy & Bipartite Cycles
    lines.append("## 3. Section D Engram Frequency, Cross-Origin Credit, 5-Arm Entropy & Bipartite Cycles")
    lines.append("")
    if not engram_reports:
        lines.append("> _Pending_: Run `tools/closure_atlas/cca_engram_credit_eval.py` once multimodal shards are ready.")
    else:
        lines.append("### 3.1 Held-out next-ID bits per raw byte")
        lines.append("")
        lines.append("The first ID is context. The legacy shuffled reference cannot establish order gain D.")
        lines.append("")
        lines.append("| Vocabulary | Unigram | S | E | S+E | S+E+M | 95% paired gain intervals vs S and E |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for vname, rep in engram_reports.items():
            entropy = rep["entropy_5arm_and_gain"]
            arms = entropy["arms"]
            cells = " | ".join(f"{arms[k]['bits_per_raw_byte']:.4f}" for k in
                               ("unigram", "serial_S", "enclosure_E", "interp_S_plus_E", "joint_S_plus_E_plus_M"))
            intervals = ", ".join(f"{key} [{lo:.4f}, {hi:.4f}]" for key, (lo, hi) in
                                  entropy.get("paired_gain_ci95_bpb", {}).items())
            lines.append(f"| {vname} | {cells} | {intervals or 'unmeasured'} |")
        lines.append("")

        lines.append("### 3.2 Reuse $N_{\\text{eff}}$, Starvation, Zero-ID Trigrams & Cross-Origin Credit (`12S / 8E / 4M`)")
        lines.append("")
        lines.append("| Vocab | `(0,0,0)` Val Share | Unused IDs | $N_{\\text{eff}}$ Med (Mean) | $\\phi_{<1}$ / $\\phi_0^{\\text{iid}}$ | $S_3$ $\\mathcal S_B/B$ | $E_3$ $\\mathcal S_B/B$ | Min $A_{\\text{post}}/A_{\\text{pre}}$ | Max $\\Delta L^*_{\\text{hash}}$ (bpb) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for vname, rep in engram_reports.items():
            ke = rep["key_extraction"]
            rs = rep["reuse_and_starvation"]
            ss = rep["summary_scalars"]
            heads = rep.get("credit_by_head", list(rep.get("credit_hsic_by_family", {}).values()))
            loss = max(h["delta_l_hash_bits_per_raw_byte"] for h in heads)
            if rep.get("schema_version") != 2:
                vname += " (legacy subset)"
            lines.append(
                f"| `{vname}` | {ke['val_zero_trigram_share']*100:.4f}% | {rs['unused_vocab_ids']} | "
                f"{rs['n_eff_median']:.2f} ({rs['n_eff_mean']:.2f}) | "
                f"{rs['phi_lt1']*100:.2f}% / {rs['phi_0_iid']*100:.2f}% | "
                f"{ss['s3_snr_per_example_post']:.5f} | {ss['e3_snr_per_example_post']:.5f} | "
                f"{_fmt_pct(ss['min_signal_retention'])} | {loss:.5f} |"
            )
        lines.append("")

        lines.append("### 3.3 Bipartite $(S, E)$ Connectivity & Pre-Gate 4-Corner Cancellation")
        lines.append("")
        lines.append("| Vocab | S vertices | E vertices | Observed edges | Comp $c$ | Val Seen | Val Unseen-Conn | Val Disconn | $\\max\\|q_S\\|_1$ | $\\max\\|q_E\\|_1$ | Mixed Nonzero | Mean Target $\\|R\\|_2$ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for vname, rep in engram_reports.items():
            bp = rep["bipartite_connectivity"]
            if rep.get("schema_version") != 2:
                vname += " (legacy subset)"
            lines.append(
                f"| `{vname}` | {bp['s_vertices']:,} | {bp['e_vertices']:,} | {bp['m_edges']:,} | {bp['components']:,} | "
                f"{bp['val_seen_frac']*100:.2f}% | {bp['val_unseen_connected_frac']*100:.2f}% | {bp['val_disconnected_frac']*100:.2f}% | "
                f"{bp['max_q_S_l1']:.1f} | {bp['max_q_E_l1']:.1f} | {bp['mixed_nonzero_cycle_frac']*100:.1f}% | {bp.get('mean_target_cycle_norm', bp.get('mean_pregate_cycle_norm')):.4f} |"
            )
        lines.append("")

    # Section 4: 4-GPU M5 Ultra Speedrun Pretrain -> Nanochat BPB & Dual-Engram Ablation
    lines.append("## 4. Four-rank speedrun (`nanogptspeedrun -> nanochat`) & Dual-Engram Ablation")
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
            "| Run | Stage | Step | Rollouts | Valid Enc | Prefix Intact | Strict Valid | Useful Sparsity | Lifted Bytes | Mean Lifted | Pending | Crashes | Exceptions | Escapes |"
        )
        lines.append("|---|---|" + "---:|" * 12)
        for p in rollouts:
            step_s = str(p.step) if p.step >= 0 else "—"
            lines.append(
                f"| `{p.run_name}` | `{p.stage}` | {step_s} | {p.n_rollouts} | "
                f"{_fmt_pct(p.valid_enclosure_frac)} | {_fmt_pct(p.prefix_intact_frac)} | "
                f"{_fmt_pct(p.strict_valid_rate)} | {_fmt_pct(p.useful_sparsity)} | "
                f"{_fmt_pct(p.premature_closure_lifted_byte_frac)} | {_fmt_f(p.mean_lifted_count, 3)} | "
                f"{_fmt_pct(p.pending_frac)} | {p.crash_count} | {p.exception_count} | {p.escape_token_count} |"
            )
        lines.append("")

    # Section 6: Q19 Bricken-Beam MI / RLAIF, Q28 Replay & Equal-FLOP Ledger
    a1 = replay_cal["binary_3_4_anchor"]
    a2 = replay_cal["xor_port_relabeling_control"]
    q28 = replay_cal["q28_frozen_policy_replay"]
    fl = replay_cal["q19_flop_ledger"]
    lines.append("## 6. Q19 Bricken-Beam MI, Q28 Token-in/Token-out Replay & Equal-FLOP Ledger")
    lines.append("")
    lines.append("| Check | Exact / Reference | Measured | Producer status |")
    lines.append("|---|---:|---:|---|")
    lines.append(
        "| Binary `(3/4,1/4)` vs `(1/4,3/4)` MI | `0.188722` bits | "
        f"analytic `{a1['analytic_mi_bits']:.6f}` / MC `{a1['mc_mi_bits']:.6f}` bits | {'PASS' if a1['passed'] else 'FAIL'} |"
    )
    lines.append(
        r"| Frozen-decoder $\partial_\beta I\vert_{\beta=1}$ | `0.326486` bits | "
        f"analytic `{a1['analytic_dbeta_bits']:.6f}` / MC `{a1['mc_dbeta_bits']:.6f}` / FD `{a1['finite_diff_dbeta_bits']:.6f}` | {'PASS' if a1['passed'] else 'FAIL'} |"
    )
    lines.append(
        r"| Stop-gradient MI cancellation $\max\lvert \nabla_{\mathrm{direct}} - \nabla_{\mathrm{sg}}\rvert$ | `< 1e-12` | "
        f"{next(v.measured for v in verdicts if v.gate_id == 'F-GRAD')} | see F-GRAD |"
    )
    lines.append(
        r"| XOR port-relabeling control ($a = x \oplus B$, $x=0$) | phys `0.0` vs raw `1.0` bit | "
        f"phys `{a2['physical_mi_bits']:.6f}` vs raw `{a2['raw_local_id_mi_bits']:.6f}` bits | {'PASS' if a2['passed'] else 'FAIL'} |"
    )
    lines.append(
        r"| Q28 frozen replay (`[518]` vs `[128,1]`) $\max\lvert r_{it}-1\rvert$ | `<= 1e-7` | "
        f"`{q28['max_ratio_err']:.2e}` (seam straddles: `{q28['seam_straddle_count']}`) | {'PASS' if q28['passed'] else 'FAIL'} |"
    )
    lines.append(
        "| Q28 alias retokenization inversion (`2.0 -> 1/3`) | `6.00x` | "
        f"`{q28['inversion_factor']:.2f}x` | {'PASS' if q28['passed'] else 'FAIL'} |"
    )
    lines.append(
        "| Q19 prefill-branching delta (`4x2` trunk 3072 vs `1x8` prompt 4096) | `+3,072` pos | "
        f"`+{fl['prefill_branch_delta_4x2_vs_1x8']:,}` pos (matched actor FLOP diff `{fl['matched_trunk_rel_flop_diff']*100:.4f}%`) | {'PASS' if fl['passed'] else 'FAIL'} |"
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

    search_dirs = (engram_dir,) if engram_dir is not None else tuple(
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
    if replay_receipt_path is not None:
        loaded = _load_json(replay_receipt_path)
        if not isinstance(loaded, dict):
            raise ValueError(f"missing calibration receipt {replay_receipt_path}")
        replay_cal = loaded
    else:
        replay_cal = run_calibration_suite()
    if not vocabs or len(set(vocabs)) != len(vocabs):
        raise ValueError("select at least one distinct vocabulary")
    verdicts = compute_verdicts(vocab_metas, engram_reports, runs, rollouts, replay_cal, live_rlaif, vocabs, data_dir)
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
            "calibration_source": str(replay_receipt_path) if replay_receipt_path else "run_calibration_suite",
            "requested_vocabs": list(vocabs),
            "speedrun_runs_found": [r.run_name for r in runs],
            "rollout_points_found": len(rollouts),
            "live_rlaif_receipts_found": len(live_rlaif),
        },
        "summary": {
            "pass": sum(1 for v in verdicts if v.status == "PASS"),
            "fail": sum(1 for v in verdicts if v.status == "FAIL"),
            "pending": sum(1 for v in verdicts if v.status == "PENDING"),
            "all_passed": all(v.status == "PASS" for v in verdicts),
            "failed": [v.gate_id for v in verdicts if v.status == "FAIL"],
            "unmeasured": [v.gate_id for v in verdicts if v.status == "PENDING"],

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
    out_json.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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
    if s["pending"]:
        raise SystemExit(2)


if __name__ == "__main__":
    _main()
