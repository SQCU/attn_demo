"""Report observed multimodal gates. Missing evidence remains pending."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import sys
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VENV_LIB = REPO_ROOT / ".venv" / "lib"
if _VENV_LIB.is_dir() and str(_VENV_LIB) not in sys.path:
    sys.path.insert(0, str(_VENV_LIB))

from src.artifact_publication import write_json_atomic, write_text_atomic
from src.data.cca.beam_policy_replay import run_calibration_suite
from src.data.header import DEFAULT_VOCAB_DIR, LiveCorpusLoader
from src.literal_json import literal_json_loads
from tools.closure_atlas.cca_engram_credit_eval import HEAD_TAGS, SPLITS, live_identity

DEFAULT_RUNS_DIR = REPO_ROOT / "reports/speedrun_m5ultra"
DEFAULT_OUT_MD = REPO_ROOT / "reports/2026-12-26-multimodal-speedrun-e2e.md"
DEFAULT_OUT_JSON = REPO_ROOT / "reports/2026-12-26-multimodal-speedrun-e2e.json"

BINARY_3_4_MI_BITS = 1.0 + 0.75 * math.log2(0.75) + 0.25 * math.log2(0.25)
BINARY_3_4_DBETA_BITS = (3.0 / 16.0) * (math.log(3.0) ** 2) / math.log(2.0)
STOPGRAD_TOL = 1e-12
REPLAY_RATIO_TOL = 1e-7
LIVE_RATIO_TOL = 0.02
PREFILL_BRANCH_DELTA = 3072
MATCHED_TRUNK_REL_DIFF_TOL = 0.01
QUAD_VAR_ATTN_DELTA = 1024 ** 2
ZERO_TRIGRAM_SHARE_LIMIT = 0.01
MIN_HEAD_RETENTION = 0.85
MAX_HASH_LOSS_BPB = 0.05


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


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = literal_json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected object")
    return data


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100.0 * v:.2f}%"


def _fmt_f(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _phase_order(stage: str, src_file: str, step: int) -> tuple[int, int]:
    s = f"{stage} {src_file}".lower()
    if step == 0 or "step_0" in s or "step0" in s or "random" in s:
        return (0, max(step, 0))
    if "pretrain" in s or "stage1" in s:
        return (1, step)
    if "sft" in s or "stage2a" in s:
        return (2, step)
    if "nanochat" in s or "rlaif" in s or "stage2" in s:
        return (3, step)
    return (2 if step < 0 else 1, step)


def load_speedrun_summaries(runs_dir: Path) -> tuple[SpeedrunRunRecord, ...]:
    if not runs_dir.exists():
        return ()
    records = []
    for spath in sorted(runs_dir.glob("*/summary.json")):
        raw = _load_json(spath)
        if raw is None:
            continue
        s1 = raw.get("stage1_pretrain") or {}
        s2a = raw.get("stage2a_nanochat_sft") or {}
        s2b = raw.get("stage2b_bricken_rlaif") or {}
        stage = "pretrain+nanochat+rlaif" if s2b.get("steps", 0) > 0 else ("pretrain+nanochat" if s2a.get("steps", 0) > 0 else "pretrain")
        crossings = {
            str(k): {"wall_seconds": v.get("wall_sec"), "step": v.get("step"), "bpb": v.get("val_bpb")}
            if isinstance(v, dict) else {"wall_seconds": None, "step": None, "bpb": None}
            for k, v in (raw.get("target_bpb_crossings") or {}).items()
        }
        records.append(SpeedrunRunRecord(
            run_name=raw["run_name"], summary_path=str(spath), vocab=raw["vocab_name"],
            stage=stage, engram_mode=raw["engram_mode"],
            final_val_bpb=raw.get("final_val_bpb"), best_val_bpb=raw.get("best_val_bpb"),
            tok_per_sec=raw.get("tok_per_sec"), wall_sec=raw.get("wall_sec"),
            steps=raw.get("steps", s1.get("steps")),
            per_source_bpb={k: float(v) for k, v in (raw.get("per_source_bpb") or {}).items()},
            target_bpb_crossings=crossings, raw_summary=raw,
        ))
    return tuple(records)


def _rollout_point(run_name: str, src_file: str, obj: dict[str, Any]) -> RolloutPoint:
    by_mod = obj.get("by_modality") or {}
    return RolloutPoint(
        run_name=run_name, source_file=src_file,
        stage=str(obj.get("phase") or obj.get("stage") or "eval"),
        step=int(obj.get("step", -1)), n_rollouts=int(obj.get("total_rollouts", obj.get("n_rollouts", 0))),
        strict_valid_rate=obj.get("strict_valid_frac"),
        valid_enclosure_frac=obj.get("valid_enclosure_frac"),
        prefix_intact_frac=obj.get("prefix_intact_frac"),
        mean_lifted_count=obj.get("mean_lifted_count"),
        premature_closure_lifted_byte_frac=obj.get("premature_closure_lifted_byte_frac"),
        unenclosure_rate=obj.get("unenclosure_rate"),
        useful_sparsity=obj.get("useful_sparsity_frac"),
        crash_count=obj.get("crash_count"), escape_token_count=obj.get("escape_token_count"),
        exception_count=obj.get("exception_count"),
        mean_bytes_recovered=obj.get("mean_bytes_recovered"),
        pending_frac=obj.get("pending_frac"),
        modality_counts={k: int(row.get("total_rollouts", 0)) for k, row in by_mod.items()},
    )


def load_rollout_trajectories(runs_dir: Path, runs: tuple[SpeedrunRunRecord, ...] = ()) -> tuple[RolloutPoint, ...]:
    if not runs_dir.exists():
        return ()
    pts = []
    for rpath in sorted(runs_dir.glob("*/rollouts_*.json")):
        raw = _load_json(rpath)
        if raw is not None:
            run_name = next((r.run_name for r in runs if Path(r.summary_path).parent == rpath.parent), rpath.parent.name)
            pts.append(_rollout_point(run_name, rpath.name, raw))
    seen = {(p.run_name, p.stage) for p in pts}
    for r in runs:
        for phase_key, item in (r.raw_summary.get("rollout_trajectory") or {}).items():
            if isinstance(item, dict) and (r.run_name, item.get("phase", phase_key)) not in seen:
                pts.append(_rollout_point(r.run_name, f"summary.json#{phase_key}", {"phase": phase_key, **item}))
                seen.add((r.run_name, item.get("phase", phase_key)))
    pts.sort(key=lambda p: (p.run_name, _phase_order(p.stage, p.source_file, p.step), p.stage))
    return tuple(pts)


def load_live_rlaif_receipts(runs_dir: Path, runs: tuple[SpeedrunRunRecord, ...]) -> list[dict[str, Any]]:
    receipts = []
    for r in runs:
        val = r.raw_summary.get("stage2b_bricken_rlaif")
        if isinstance(val, dict) and (val.get("steps", 0) > 0 or "worst_tito_ratio_err" in val):
            receipts.append({"run_name": r.run_name, "source": f"{r.summary_path}#stage2b_bricken_rlaif", **val})
    if runs_dir.exists():
        for p in sorted(list(runs_dir.glob("*/*rlaif*.json")) + list(runs_dir.glob("*/*replay*.json"))):
            data = _load_json(p)
            if data is not None:
                receipts.append({"run_name": p.parent.name, "source": str(p), **data})
    return receipts


def _paired_population(metas: dict[str, dict[str, Any]], vocabs: tuple[str, ...]) -> tuple[bool, str]:
    count = 0
    for split in SPLITS:
        parts = [metas[v]["splits"][split] for v in vocabs]
        hashes = {p.get("population_sha256") for p in parts}
        if None in hashes or len(hashes) != 1:
            return False, f"ordered release digest differs or missing for {split}"
        count += parts[0]["num_docs"]
    return count > 0, f"{count} identical paired releases"


def compute_verdicts(
    vocab_metas: dict[str, dict[str, Any]],
    engram_reports: dict[str, dict[str, Any]],
    runs: tuple[SpeedrunRunRecord, ...],
    rollouts: tuple[RolloutPoint, ...],
    replay_cal: dict[str, Any],
    live_rlaif: list[dict[str, Any]],
    vocabs: tuple[str, ...] = ("mingram", "clodtok"),
    vocab_dir: Path | None = DEFAULT_VOCAB_DIR,
) -> tuple[FalsifierVerdict, ...]:
    verdicts: list[FalsifierVerdict] = []

    def record(gid: str, title: str, bound: str, values: list[bool | None], detail: str, source: str) -> None:
        status = "FAIL" if False in values else "PENDING" if not values or None in values else "PASS"
        verdicts.append(FalsifierVerdict(gid, title, status, detail, bound, source))

    loaders = {name: LiveCorpusLoader(vocab_name=name, vocab_dir=vocab_dir) for name in vocabs}
    source_names = loaders[vocabs[0]].source_names
    expected_sources = set(source_names)
    bindings = []
    for name, loader in loaders.items():
        meta, report = vocab_metas.get(name, {}), engram_reports.get(name, {})
        current = report.get("schema_version") == 3
        source = f"engram_credit_{name}.json"
        bound: bool | None = None
        if current and meta and loader.book is not None:
            try:
                bound = (
                    report["artifact_sha256"] == live_identity(loader)
                    and all(meta.get(k) == v for k, v in loader.provenance().items())
                    and report["vocab_name"] == meta["vocab_name"] == name
                    and report["vocab_size"] == meta["vocab_size"]
                )
            except FileNotFoundError:
                bound = None
        bindings.append(bound)
        coverage: list[bool | None] = []
        for split in SPLITS:
            part = meta.get("splits", {}).get(split)
            if not part:
                coverage.append(None)
                continue
            counts, mods = part["source_tokens"], part["modality_tokens"]
            targets = part.get("source_prediction_positions", {})
            required = ("chat" if split.startswith("chat_") else "text", "image", "motion", "audio")
            coverage.append(
                tuple(meta["sources"]) == source_names and set(counts) == expected_sources
                and all(targets.get(src, 0) > 0 for src in source_names)
                and min(counts.values()) > 0 and sum(counts.values()) == part["num_tokens"]
                and all(mods.get(m, 0) > 0 for m in required) and sum(mods.values()) == part["num_tokens"]
                and min(part[k] for k in ("raw_bytes", "wire_bytes", "num_docs")) > 0
            )
        record(f"DATA/{name}", "Live inputs and coverage", "all curriculum sources and four splits, bound to bytes",
               [*coverage, bound], f"covered splits={coverage.count(True)}/4, identity={bound}", source)

        def measure(gid: str, title: str, bound_text: str, checks: list[bool | None], detail: str,
                    *, name: str = name, bound: bool | None = bound, source: str = source) -> None:
            record(f"{gid}/{name}", title, bound_text, [bound, *checks], detail, source)

        k, rs = report.get("key_extraction", {}), report.get("reuse_and_starvation", {})
        shares = [k.get(f"{part}_zero_trigram_share") for part in ("train", "val")]
        measure("D-M1", "Literal zero-ID trigrams", f"each split <{100 * ZERO_TRIGRAM_SHARE_LIMIT:.0f}%, positive denominator",
                [None if v is None else 0 <= v < ZERO_TRIGRAM_SHARE_LIMIT for v in shares]
                + [all(k.get(f"{p}_trigrams", 0) > 0 for p in ("train", "val")) if current else None],
                f"train/val={list(map(_fmt_pct, shares))}")
        unused = rs.get("unused_vocab_ids")
        measure("D-M2", "Train targets and held-out origins", "zero unused, explicit disjoint external origins",
                [unused == 0 if unused is not None else None,
                 report["overlap_count"] == 0 if report.get("external_origins") else None],
                f"unused={unused}, external origins={report.get('external_origins')}, overlap={report.get('overlap_count')}")
        heads = report.get("credit_by_head", [])
        ret = [h["signal_retention"] for h in heads if h["signal_retention"] is not None]
        losses = [h["delta_l_hash_bits_per_raw_byte"] for h in heads]
        cal = report.get("calibration", {})
        measure("D-M3", "Cross-origin address credit and empirical bucket loss",
                f"CE-1, 24 heads, retention ≥{100 * MIN_HEAD_RETENTION:.0f}%, loss ≤{MAX_HASH_LOSS_BPB:.2f} bpb per head",
                [cal.get("ce1_identical_zipf", {}).get("passed"),
                 [h["head"] for h in heads] == list(range(24)) and tuple(h["tag"] for h in heads) == HEAD_TAGS if current else None,
                 min(ret) >= MIN_HEAD_RETENTION if ret else None, True if len(ret) == 24 else None,
                 min(losses) >= 0 and max(losses) <= MAX_HASH_LOSS_BPB if losses else None],
                f"heads={len(heads)}, min retention={_fmt_pct(min(ret, default=None))}, max loss={_fmt_f(max(losses, default=None))} bpb")
        arms = report.get("entropy_5arm_and_gain", {}).get("arms")
        better = (len(arms) == 5 and min(r["bits_per_raw_byte"] for r in arms.values()) >= 0
                  and arms["interp_S_plus_E"]["bits_per_raw_byte"] < min(arms["serial_S"]["bits_per_raw_byte"], arms["enclosure_E"]["bits_per_raw_byte"])) if arms else None
        measure("D-M4", "Five next-ID losses and legal order comparison",
                "S+E beats S and E, D > 0 at one-sided p < 0.001 on matched legal orders",
                [better, None], f"mixture wins={better}, admissible reference absent")
        replay = report.get("live_replay", {})
        rows = [replay[s] for s in SPLITS if s in replay]
        complete = len(rows) == len(SPLITS) and all(
            s in meta.get("splits", {}) and replay[s]["cuts"] == meta["splits"][s]["num_tokens"]
            and replay[s]["documents"] == meta["splits"][s]["num_docs"] for s in SPLITS
        ) if meta else None
        measure("D-M5", "Pre-action ExactView of committed IDs plus scope trace",
                "CE-4 and streaming replay, no scope mismatches, splits, merges or ID inverse errors",
                [cal.get("ce4_cl3_endpoint_leak", {}).get("passed"), complete if current else None,
                 *[r["divergent_continuations"] > 0 and not any(r[key] for key in ("scope_errors", "split_comparisons", "merges_by_projection", "inverse_errors")) for r in rows]],
                f"cuts={sum(r['cuts'] for r in rows)}, divergent neighbors={sum(r['divergent_continuations'] for r in rows)}")
        chat = [replay[s] for s in ("chat_train", "chat_val") if s in replay]
        measure("PROMPT", "Chat and coarse media ExactView",
                "reconstructed prompts, repeated views with distinct continuations, no splits or merges",
                [complete if current else None, report.get("gates", {}).get("repeated_prompt_views"),
                 *[sum(r["prompt_counts"].values()) == r["documents"] and not (r["prompt_errors"] or r["prompt_splits"] or r["prompt_merges"]) for r in chat]],
                f"cuts={sum(sum(r['prompt_counts'].values()) for r in chat)}, repeated={sum(r['prompt_repeats'] for r in chat)}, "
                f"varied={sum(r['varied_suffixes'] for r in chat)}, errors={sum(r['prompt_errors'] for r in chat)}")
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
                    f"leaves={sum(r['retied_leaves'] for r in rows)}, changed={sum(r['changed_spellings'] for r in rows)}")
            measure("PAIRS", "Published 1,024-piece dictionary", "1024² per route, 768 compounds, zero errors",
                    [report.get("gates", {}).get("published_pairs"),
                     pairs["pairs_per_route"] == 1024 ** 2 and not pairs["errors"]
                     and pairs["compounds"] == dict.fromkeys(pairs["routes"], 768)
                     and (pairs["collapsed"], pairs["competing"], pairs["score_ties"], pairs["moved"]) == (782, 9823, 18, 4921)
                     and pairs["routes"] == ["flat", "one_section", "two_stages"] if pairs else None],
                    f"pairs per route={pairs['pairs_per_route'] if pairs else 'unmeasured'}")

    if len(vocabs) > 1:
        paired: bool | None = None
        detail = "current bound receipts required"
        if all(bindings):
            paired, detail = _paired_population(vocab_metas, vocabs)
        elif len(vocab_metas) == len(vocabs):
            for split in SPLITS:
                sizes = {(m.get("splits", {}).get(split, {}).get("num_docs"), m.get("splits", {}).get(split, {}).get("raw_bytes"))
                         for m in vocab_metas.values()}
                if len(sizes) > 1:
                    paired, detail = False, f"document or byte totals differ in {split}"
                    break
        record("PAIRED", "Cross-vocabulary population", "same documents, source units, wire bytes and cuts",
               [paired], detail, "ordered live release digests")
    record("SOURCE", "Source-level inverse, omission and protected cuts", "independent source facts and release witnesses",
           [None], "ID replay alone cannot certify source disclosure", "docs/metadata-correctness-coverage.md")

    by_run: dict[str, list[RolloutPoint]] = {}
    for pt in rollouts:
        by_run.setdefault(pt.run_name, []).append(pt)
    trajectory: list[bool | None] = [None for r in runs if r.run_name not in by_run]
    for points in by_run.values():
        ordered = sorted(points, key=lambda p: _phase_order(p.stage, p.source_file, p.step))
        metrics = []
        for p in ordered:
            trajectory.extend(None if c is None else c == 0 for c in (p.crash_count, p.exception_count, p.escape_token_count))
            trajectory.append(
                set(p.modality_counts) == {"text", "image", "audio", "motion"} and min(p.modality_counts.values()) > 0
                and 0 <= p.pending_frac <= 1 and sum(p.modality_counts.values()) == p.n_rollouts
                if p.modality_counts and p.pending_frac is not None else None
            )
            row = (p.valid_enclosure_frac, p.useful_sparsity, p.premature_closure_lifted_byte_frac, p.mean_lifted_count)
            if None in row or p.n_rollouts <= 0:
                trajectory.append(None)
                continue
            trajectory.append(all(0 <= x <= 1 for x in row[:3]) and row[3] >= 0)
            metrics.append((row[0], row[1], -row[2], -row[3]))
        phases = [_phase_order(p.stage, p.source_file, p.step)[0] for p in ordered]
        if any(not any(k in (p.stage + p.source_file).lower() for k in ("pretrain", "stage1", "nanochat", "sft", "stage2", "rlaif")) for p in ordered[1:]):
            trajectory.append(None)
        if not {0, 1, 3}.issubset(phases) or ordered[0].step != 0 or len(metrics) != len(ordered) or any(p.step <= 0 for p in ordered[1:]):
            trajectory.append(None)
        else:
            trajectory.append(
                all(all(y >= x for x, y in zip(a, b, strict=True)) for a, b in zip(metrics, metrics[1:]))
                and all(y > x or x == y == lim for x, y, lim in zip(metrics[0], metrics[-1], (1, 1, 0, 0), strict=True))
                and metrics[-1] != metrics[0]
            )
    record("E-AUTOREG", "On-policy unenclosure and useful sparsity",
           "step zero, pretrain, nanochat, zero crashes/exceptions/escapes, monotone improvement to limits",
           trajectory, f"{len(rollouts)} checkpoints across {len(by_run)} runs", "rollouts_*.json")

    a1, a2, q28 = replay_cal["binary_3_4_anchor"], replay_cal["xor_port_relabeling_control"], replay_cal["q28_frozen_policy_replay"]
    fl, rloo_d = replay_cal["q19_flop_ledger"], replay_cal["stratified_rloo_and_dissociation"]
    grad_err = a1.get("stopgrad_autodiff_max_err")
    grad_ran = a1.get("stopgrad_autodiff_ran") is True
    record("F-GRAD", "Stop-gradient cancellation", f"measured autodiff error <{STOPGRAD_TOL:g}",
           [0 <= grad_err < STOPGRAD_TOL if grad_ran and grad_err is not None else None],
           f"autodiff error={grad_err if grad_ran else 'unverified'}", "beam_policy_replay.py")
    record("F-M1", "Q19 Binary(3/4,1/4) MI & d_beta I + XOR Port-Relabeling Control",
           f"I={BINARY_3_4_MI_BITS:.6f}, d_beta I={BINARY_3_4_DBETA_BITS:.6f}; XOR phys=0 vs raw=1 bit",
           [a1["passed"] is True and a2["passed"] is True and rloo_d["passed"] is True
            and abs(a1["analytic_mi_bits"] - BINARY_3_4_MI_BITS) < STOPGRAD_TOL
            and abs(a1["analytic_dbeta_bits"] - BINARY_3_4_DBETA_BITS) < STOPGRAD_TOL
            and abs(a1["finite_diff_dbeta_bits"] - BINARY_3_4_DBETA_BITS) < 1e-8
            and a1["mc_samples"] > 0 and abs(a1["mc_mi_bits"] - BINARY_3_4_MI_BITS) <= 0.004
            and abs(a1["mc_dbeta_bits"] - BINARY_3_4_DBETA_BITS) <= 0.008
            and abs(a2["physical_mi_bits"]) < STOPGRAD_TOL and abs(a2["raw_local_id_mi_bits"] - 1) < STOPGRAD_TOL
            and rloo_d["rloo_baselines_exact"] is True and list(rloo_d["rloo_weight_sums"]) == [0.25, 0.75]
            and all(abs(rloo_d[k]["mi_bits"] - mi) < STOPGRAD_TOL and rloo_d[k]["error_rate"] == er for k, mi, er in (("copier", 1, 0), ("coin", 0, 0.5), ("swap", 1, 1)))
            and abs(a1["sequence_mixture_2step_bits"] - 1) < STOPGRAD_TOL
            and abs(a1["naive_per_token_mixture_2step_bits"] - 2) < STOPGRAD_TOL],
           f"I={a1['analytic_mi_bits']:.6f} (MC {a1['mc_mi_bits']:.6f}), d_beta I={a1['analytic_dbeta_bits']:.6f} "
           f"(MC {a1['mc_dbeta_bits']:.6f}), XOR phys={a2['physical_mi_bits']:.6f} vs raw={a2['raw_local_id_mi_bits']:.6f}",
           "src/data/cca/beam_policy_replay.py")
    record("F-M2", "Frozen replay calibration and alias inversion",
           f"max ratio error ≤{REPLAY_RATIO_TOL:g}, zero seam straddles, 6× inversion",
           [q28["passed"] is True, q28["seam_straddle_count"] == 0, 0 <= q28["max_ratio_err"] <= REPLAY_RATIO_TOL,
            abs(q28["inversion_true_ratio"] - 2) < STOPGRAD_TOL, abs(q28["inversion_retok_ratio"] - 1 / 3) < STOPGRAD_TOL,
            abs(q28["inversion_factor"] - 6) < STOPGRAD_TOL],
           f"calibration error={q28['max_ratio_err']:.3g}, inversion={q28['inversion_factor']:.3g}", "beam_policy_replay.py")
    record("F-CAL", "Calibration receipt", "all calibration families passed",
           [replay_cal.get("all_passed"), True if grad_ran else None], "combined receipt status", "beam_policy_replay.py")
    live: list[bool | None] = []
    for rec in live_rlaif:
        err, tol, steps = rec.get("worst_tito_ratio_err"), rec.get("ratio_tol"), rec.get("steps")
        if err is not None:
            live.append(0 <= err <= LIVE_RATIO_TOL)
        live.append(0 <= err <= tol <= LIVE_RATIO_TOL if None not in (err, tol, steps) and steps > 0 else None)
    record("F-LIVE", "Live frozen-policy ratio", f"positive steps and error ≤ tolerance ≤{LIVE_RATIO_TOL}",
           live, f"live receipts={len(live_rlaif)}", "stage2b_bricken_rlaif")
    bl = fl.get("beam_4x2") or {}
    actor, extra, total = bl.get("total_fwd_flops"), bl.get("extra_cross_score_flops"), bl.get("total_with_cross_scores")
    record("F-CROSS", "Sibling scoring FLOPs", "full cost includes additional sibling scores",
           [extra > 0 and actor > 0 and actor + extra == total if None not in (extra, actor, total) else None],
           f"actor={actor}, additional={extra}, total={total}", "beam_policy_replay.py")
    record("F-M3", "Q19 Matched actor FLOPs before sibling scoring",
           f"exact +{PREFILL_BRANCH_DELTA:,} prefill delta; matched rel diff ≤{100 * MATCHED_TRUNK_REL_DIFF_TOL:.1f}%",
           [fl["passed"] is True and fl["prefill_branch_delta_4x2_vs_1x8"] == PREFILL_BRANCH_DELTA
            and 0 <= fl["matched_trunk_rel_flop_diff"] <= MATCHED_TRUNK_REL_DIFF_TOL
            and fl["quadratic_variance_attn_delta"] == QUAD_VAR_ATTN_DELTA],
           f"prefill_delta=+{fl['prefill_branch_delta_4x2_vs_1x8']:,}, matched_diff={fl['matched_trunk_rel_flop_diff'] * 100:.4f}%, "
           f"quad_var=+{fl['quadratic_variance_attn_delta']:,}", "src/data/cca/beam_policy_replay.py")

    outcomes: list[bool | None] = []
    modes: dict[tuple[str, int], set[str]] = {}
    identities = {name: loader.provenance() for name, loader in loaders.items() if loader.book is not None and loader.book.is_file()}
    for r in runs:
        raw = r.raw_summary
        prov, expected = raw.get("provenance") or {}, identities.get(r.vocab)
        bound_run = all(prov[k] == v for k, v in expected.items()) if expected and expected.keys() <= prov.keys() else None
        s1, s2a = raw.get("stage1_pretrain") or {}, raw.get("stage2a_nanochat_sft") or {}
        budget = s1.get("global_tokens_processed")
        outcomes.extend([
            bound_run, raw.get("world_size") == 4 if "world_size" in raw else None,
            0 < r.final_val_bpb < 8 if r.final_val_bpb is not None else None,
            set(r.per_source_bpb) == expected_sources and all(v > 0 for v in r.per_source_bpb.values()),
            (s1.get("steps") or 0) > 0, (s2a.get("steps") or 0) > 0,
        ])
        sources = (raw.get("final_pretrain_val") or {}).get("per_source") or {}
        retention = (s2a.get("pretrain_val") or {}).get("per_source") or {}
        start = (s1.get("initial_val") or {}).get("per_source") or {}
        end = (s1.get("final_val") or {}).get("per_source") or {}
        vsize = (raw.get("model_config") or {}).get("vocab_size")
        if not vsize or vsize <= 1 or set(sources) != expected_sources:
            outcomes.append(None)
        else:
            for key, part in sources.items():
                n, raw_b, bpb = part.get("tokens"), part.get("raw_bytes"), part.get("bpb")
                if None in (n, raw_b, bpb) or key not in r.per_source_bpb:
                    outcomes.append(None)
                    continue
                ret_row = retention.get(key) or {}
                ret_bpb = ret_row.get("bpb")
                outcomes.append(ret_row.get("tokens") == n and ret_row.get("raw_bytes") == raw_b
                                and 0 < ret_bpb * raw_b < math.log2(vsize) * n if ret_bpb is not None else None)
                bf, af = start.get(key) or {}, end.get(key) or {}
                first, last = bf.get("bpb"), af.get("bpb")
                outcomes.append(
                    (bf.get("tokens"), bf.get("raw_bytes")) == (n, raw_b)
                    and (af.get("tokens"), af.get("raw_bytes")) == (n, raw_b)
                    and 0 < last < first if None not in (first, last) else None
                )
                outcomes.append(n > 0 and raw_b > 0 and 0 < bpb < math.log2(vsize) * n / raw_b
                                and abs(bpb - r.per_source_bpb[key]) <= 1e-6)
        if bound_run and budget and budget > 0 and raw.get("vocab_name") and raw.get("engram_mode"):
            modes.setdefault((r.vocab, int(budget)), set()).add(r.engram_mode)
    for name in vocabs:
        outcomes.append(True if any(v == name and "dual" in g and g.intersection({"serial", "none"}) for (v, _), g in modes.items()) else None)
    record("M5-SPEEDRUN", "Four-rank BPB and ablation coverage across the curriculum",
           "each source improves from step zero, beats uniform after SFT, total <8, matched dual/control",
           outcomes, f"runs={len(runs)}, observed budget groups={len(modes)}", "summary.json")
    return tuple(verdicts)


def _table(headers: list[str], aligns: str, rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "|" + aligns, *("| " + " | ".join(r) + " |" for r in rows), ""]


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
    n_pass = sum(v.status == "PASS" for v in verdicts)
    n_fail = sum(v.status == "FAIL" for v in verdicts)
    n_pend = sum(v.status == "PENDING" for v in verdicts)
    lines = [
        "# Multimodal CCA3 Speedrun, Dual-Engram Credit & Bricken-Beam RLAIF E2E Report", "",
        "This report records evidence only. Legacy receipts cannot establish current passes.",
        f"- **Generated (UTC)**: `{generated_utc}`",
        f"- **Gate Summary**: `{n_pass} PASS` | `{n_fail} FAIL` | `{n_pend} PENDING` (total `{len(verdicts)}` hard gates)",
        f"- **Calibration Accelerator**: `{replay_cal['accelerator']['backend']}:{replay_cal['accelerator']['device']}`", "",
        "## 1. Hard Falsifier Verdict Matrix", "",
        *_table(["Gate", "Requirement", "Status", "Measured", "Pass Bound", "Source"],
                "---|---|---|---|---|---|",
                [[f"**{v.gate_id}**", v.title, f"**{v.status}**", v.measured, v.bound, f"`{v.evidence_source}`"] for v in verdicts]),
        "## 2. Multimodal Vocabulary Compression & Modality Coverage (`mingram` vs `clodtok`)", "",
    ]
    if not vocab_metas:
        lines += ["> _Pending_: No live corpus measurements available.", ""]
    else:
        rows = []
        for vn, meta in vocab_metas.items():
            sp = meta["splits"]
            tr, va = sp["pretrain_train"], sp["pretrain_val"]
            rb, wb = tr["raw_bytes"] + va["raw_bytes"], tr["wire_bytes"] + va["wire_bytes"]
            ratio = (tr["num_tokens"] + va["num_tokens"]) / rb if rb > 0 else None
            rows.append([f"`{vn}`", str(meta["vocab_size"]), f"{tr['num_tokens']:,}", f"{va['num_tokens']:,}",
                         f"{rb:,}", f"{wb:,}", _fmt_f(ratio), str(len(meta["sources"]))])
        lines += _table(["Vocab", "Vocab Size", "Train Tokens", "Val Tokens", "Raw Bytes", "Wire Bytes", "Tokens / Raw Byte", "Sources"],
                        "---|---:|---:|---:|---:|---:|---:|---:|", rows)
        for vn, meta in vocab_metas.items():
            src_tr, src_va = meta["splits"]["pretrain_train"]["source_tokens"], meta["splits"]["pretrain_val"]["source_tokens"]
            tot_tr = max(1, sum(src_tr.values()))
            lines += [f"### Per-Source Token Coverage (`{vn}`)", "",
                      *_table(["Source", "Pretrain Train Tokens", "Pretrain Val Tokens", "Train Share"],
                              "---|---:|---:|---:|",
                              [[f"`{s}`", f"{t:,}", f"{src_va.get(s, 0):,}", f"{100.0 * t / tot_tr:.2f}%"] for s, t in src_tr.items()])]

    lines += ["## 3. Section D Engram Frequency, Cross-Origin Credit, 5-Arm Entropy & Bipartite Cycles", ""]
    if not engram_reports:
        lines += ["> _Pending_: Run `tools/closure_atlas/cca_engram_credit_eval.py`.", ""]
    else:
        lines += ["### 3.1 Held-out next-ID bits per raw byte", "",
                  *_table(["Vocabulary", "Unigram", "S", "E", "S+E", "S+E+M", "95% paired gain intervals vs S and E"],
                          "---|---:|---:|---:|---:|---:|---|",
                          [[vn, *(f"{rep['entropy_5arm_and_gain']['arms'][k]['bits_per_raw_byte']:.4f}" for k in
                                  ("unigram", "serial_S", "enclosure_E", "interp_S_plus_E", "joint_S_plus_E_plus_M")),
                            ", ".join(f"{k} [{lo:.4f}, {hi:.4f}]" for k, (lo, hi) in rep["entropy_5arm_and_gain"].get("paired_gain_ci95_bpb", {}).items()) or "unmeasured"]
                           for vn, rep in engram_reports.items()]),
                  "### 3.2 Reuse, Starvation, Zero-ID Trigrams & Cross-Origin Credit (`12S / 8E / 4M`)", "",
                  *_table(["Vocab", "(0,0,0) Val", "Unused IDs", "N_eff Med (Mean)", "phi_<1 / phi_0", "S3 SNR", "E3 SNR", "Min Ret", "Max Hash Loss"],
                          "---|---:|---:|---:|---:|---:|---:|---:|---:|",
                          [[f"`{vn}`", f"{rep['key_extraction']['val_zero_trigram_share'] * 100:.4f}%",
                            str(rep["reuse_and_starvation"]["unused_vocab_ids"]),
                            f"{rep['reuse_and_starvation']['n_eff_median']:.2f} ({rep['reuse_and_starvation']['n_eff_mean']:.2f})",
                            f"{rep['reuse_and_starvation']['phi_lt1'] * 100:.2f}% / {rep['reuse_and_starvation']['phi_0_iid'] * 100:.2f}%",
                            f"{rep['summary_scalars']['s3_snr_per_example_post']:.5f}",
                            f"{rep['summary_scalars']['e3_snr_per_example_post']:.5f}",
                            _fmt_pct(rep["summary_scalars"]["min_signal_retention"]),
                            f"{max(h['delta_l_hash_bits_per_raw_byte'] for h in rep['credit_by_head']):.5f}"]
                           for vn, rep in engram_reports.items()]),
                  "### 3.3 Bipartite (S, E) Connectivity & Pre-Gate 4-Corner Cancellation", "",
                  *_table(["Vocab", "S", "E", "Edges", "Comp", "Val Seen", "Unseen-Conn", "Disconn", "|q_S|_1", "|q_E|_1", "Mixed >0", "Mean ||R||_2"],
                          "---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                          [[f"`{vn}`", f"{bp['s_vertices']:,}", f"{bp['e_vertices']:,}", f"{bp['m_edges']:,}", f"{bp['components']:,}",
                            f"{bp['val_seen_frac'] * 100:.2f}%", f"{bp['val_unseen_connected_frac'] * 100:.2f}%",
                            f"{bp['val_disconnected_frac'] * 100:.2f}%", f"{bp['max_q_S_l1']:.1f}", f"{bp['max_q_E_l1']:.1f}",
                            f"{bp['mixed_nonzero_cycle_frac'] * 100:.1f}%", f"{bp['mean_target_cycle_norm']:.4f}"]
                           for vn, bp in ((vn, rep["bipartite_connectivity"]) for vn, rep in engram_reports.items())])]

    lines += ["## 4. Four-rank speedrun (`nanogptspeedrun -> nanochat`) & Dual-Engram Ablation", ""]
    if not runs:
        lines += ["> _Pending_: No `reports/speedrun_m5ultra/*/summary.json` runs available yet.", ""]
    else:
        lines += _table(["Run", "Vocab", "Stage", "Engram", "Steps", "Final Val BPB", "Best Val BPB", "Tok/s", "Wall (s)"],
                        "---|---|---|---|---:|---:|---:|---:|---:|",
                        [[f"`{r.run_name}`", f"`{r.vocab}`", f"`{r.stage}`", f"`{r.engram_mode}`",
                          str(r.steps if r.steps is not None else "n/a"), _fmt_f(r.final_val_bpb),
                          _fmt_f(r.best_val_bpb), _fmt_f(r.tok_per_sec, 0), _fmt_f(r.wall_sec, 1)] for r in runs])
        all_srcs = sorted({s for r in runs for s in r.per_source_bpb})
        if all_srcs:
            lines += ["### 4.1 Per-Source Validation BPB Across All Modalities", "",
                      *_table(["Run", *(f"`{s}`" for s in all_srcs)], "---|" + "---:|" * len(all_srcs),
                              [[f"`{r.run_name}`", *(_fmt_f(r.per_source_bpb.get(s)) for s in all_srcs)] for r in runs])]
        all_targets = sorted({t for r in runs for t in r.target_bpb_crossings}, key=lambda t: (-float(t), t))
        if all_targets:
            lines += ["### 4.2 Wall-Clock `target_bpb_crossings`", "",
                      *_table(["Run", "Vocab", "Engram", *(f"`<= {t}` BPB" for t in all_targets)],
                              "---|---|---|" + "---:|" * len(all_targets),
                              [[f"`{r.run_name}`", f"`{r.vocab}`", f"`{r.engram_mode}`",
                                *(f"{e['wall_seconds']:.1f}s (step {e['step']})" if e and e.get("wall_seconds") is not None else "—"
                                  for e in (r.target_bpb_crossings.get(t) for t in all_targets))] for r in runs])]

    lines += ["## 5. On-Policy Autoregressive Unenclosure & Useful-Sparsity Trajectories", ""]
    if not rollouts:
        lines += ["> _Pending_: No `reports/speedrun_m5ultra/*/rollouts_*.json` trajectories available yet.", ""]
    else:
        lines += _table(
            ["Run", "Stage", "Step", "Rollouts", "Valid Enc", "Prefix Intact", "Strict Valid", "Useful Sparsity", "Lifted Bytes", "Mean Lifted", "Pending", "Crashes", "Exceptions", "Escapes"],
            "---|---|" + "---:|" * 12,
            [[f"`{p.run_name}`", f"`{p.stage}`", str(p.step) if p.step >= 0 else "—", str(p.n_rollouts),
              _fmt_pct(p.valid_enclosure_frac), _fmt_pct(p.prefix_intact_frac), _fmt_pct(p.strict_valid_rate),
              _fmt_pct(p.useful_sparsity), _fmt_pct(p.premature_closure_lifted_byte_frac), _fmt_f(p.mean_lifted_count, 3),
              _fmt_pct(p.pending_frac), str(p.crash_count), str(p.exception_count), str(p.escape_token_count)] for p in rollouts],
        )

    a1, a2, q28, fl = replay_cal["binary_3_4_anchor"], replay_cal["xor_port_relabeling_control"], replay_cal["q28_frozen_policy_replay"], replay_cal["q19_flop_ledger"]
    lines += [
        "## 6. Q19 Bricken-Beam MI, Q28 Token-in/Token-out Replay & Equal-FLOP Ledger", "",
        *_table(["Check", "Reference", "Measured", "Status"], "---|---:|---:|---|", [
            ["Binary (3/4,1/4) MI", f"`{BINARY_3_4_MI_BITS:.6f}` bits", f"analytic `{a1['analytic_mi_bits']:.6f}` / MC `{a1['mc_mi_bits']:.6f}`", "PASS" if a1["passed"] else "FAIL"],
            ["Frozen-decoder d_beta I", f"`{BINARY_3_4_DBETA_BITS:.6f}` bits", f"analytic `{a1['analytic_dbeta_bits']:.6f}` / MC `{a1['mc_dbeta_bits']:.6f}` / FD `{a1['finite_diff_dbeta_bits']:.6f}`", "PASS" if a1["passed"] else "FAIL"],
            ["Stop-gradient MI cancellation", f"`< {STOPGRAD_TOL:g}`", next(v.measured for v in verdicts if v.gate_id == "F-GRAD"), "see F-GRAD"],
            ["XOR port-relabeling control", "phys `0.0` vs raw `1.0`", f"phys `{a2['physical_mi_bits']:.6f}` vs raw `{a2['raw_local_id_mi_bits']:.6f}`", "PASS" if a2["passed"] else "FAIL"],
            ["Q28 frozen replay", f"`<= {REPLAY_RATIO_TOL:g}`", f"`{q28['max_ratio_err']:.2e}` (straddles: `{q28['seam_straddle_count']}`)", "PASS" if q28["passed"] else "FAIL"],
            ["Q28 alias retokenization inversion", "`6.00x`", f"`{q28['inversion_factor']:.2f}x`", "PASS" if q28["passed"] else "FAIL"],
            ["Q19 prefill-branching delta", f"`+{PREFILL_BRANCH_DELTA:,}` pos", f"`+{fl['prefill_branch_delta_4x2_vs_1x8']:,}` (diff `{fl['matched_trunk_rel_flop_diff'] * 100:.4f}%`)", "PASS" if fl["passed"] else "FAIL"],
            ["Q19 quadratic length-variance A_W", f"`+{QUAD_VAR_ATTN_DELTA:,}` pairs", f"`+{fl['quadratic_variance_attn_delta']:,}` pairs", "PASS" if fl["passed"] else "FAIL"],
        ]),
    ]
    if live_rlaif:
        lines += ["### 6.1 Live RLAIF & Policy Replay Receipts", "",
                  *_table(["Run", "Source", "Summary"], "---|---|---|",
                          [[f"`{r['run_name']}`", f"`{r['source']}`", f"`{json.dumps({k: v for k, v in r.items() if k not in ('run_name', 'source') and not isinstance(v, (list, dict))})}`"]
                           for r in live_rlaif])]
    return "\n".join(lines) + "\n"


def generate_e2e_report(
    vocab_dir: Path | None = DEFAULT_VOCAB_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    engram_dir: Path | None = None,
    replay_receipt_path: Path | None = None,
    out_md: Path = DEFAULT_OUT_MD,
    out_json: Path = DEFAULT_OUT_JSON,
    vocabs: tuple[str, ...] = ("mingram", "clodtok"),
) -> dict[str, Any]:
    if not vocabs or len(set(vocabs)) != len(vocabs):
        raise ValueError("select at least one distinct vocabulary")
    search_dirs = (engram_dir,) if engram_dir is not None else tuple(d for d in (runs_dir, vocab_dir, REPO_ROOT / "reports", Path.cwd()) if d is not None)
    vocab_metas: dict[str, dict[str, Any]] = {}
    engram_reports: dict[str, dict[str, Any]] = {}
    engram_paths: dict[str, str] = {}
    for v in vocabs:
        for d in search_dirs:
            p = d / f"engram_credit_{v}.json"
            if p.exists():
                rep = _load_json(p)
                if rep is None:
                    continue
                engram_reports[v], engram_paths[v] = rep, str(p)
                if rep.get("schema_version") == 3 and rep.get("live_metadata"):
                    vocab_metas[v] = rep["live_metadata"]
                break
    runs = load_speedrun_summaries(runs_dir)
    rollouts = load_rollout_trajectories(runs_dir, runs)
    live_rlaif = load_live_rlaif_receipts(runs_dir, runs)
    replay_cal = _load_json(replay_receipt_path) if replay_receipt_path is not None else run_calibration_suite()
    if replay_cal is None:
        raise ValueError(f"missing calibration receipt {replay_receipt_path}")
    verdicts = compute_verdicts(vocab_metas, engram_reports, runs, rollouts, replay_cal, live_rlaif, vocabs, vocab_dir)
    generated_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    md_text = render_markdown_report(generated_utc, vocab_metas, engram_reports, runs, rollouts, replay_cal, live_rlaif, verdicts)
    bundle = {
        "generated_utc": generated_utc,
        "inputs": {
            "vocab_dir": str(vocab_dir), "runs_dir": str(runs_dir),
            "vocab_metas_found": list(vocab_metas), "engram_credit_paths": engram_paths,
            "calibration_source": str(replay_receipt_path) if replay_receipt_path else "run_calibration_suite",
            "requested_vocabs": list(vocabs), "speedrun_runs_found": [r.run_name for r in runs],
            "rollout_points_found": len(rollouts), "live_rlaif_receipts_found": len(live_rlaif),
        },
        "summary": {
            "pass": sum(v.status == "PASS" for v in verdicts),
            "fail": sum(v.status == "FAIL" for v in verdicts),
            "pending": sum(v.status == "PENDING" for v in verdicts),
            "all_passed": all(v.status == "PASS" for v in verdicts),
            "failed": [v.gate_id for v in verdicts if v.status == "FAIL"],
            "unmeasured": [v.gate_id for v in verdicts if v.status == "PENDING"],
        },
        "verdicts": [v._asdict() for v in verdicts],
        "beam_policy_replay_calibration": replay_cal,
        "live_rlaif_receipts": live_rlaif,
        "speedrun_runs": [{k: val for k, val in r._asdict().items() if k != "raw_summary"} for r in runs],
        "rollout_trajectory": [p._asdict() for p in rollouts],
    }
    write_text_atomic(out_md, md_text)
    write_json_atomic(out_json, bundle, indent=2)
    return bundle


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate Multimodal CCA3 Speedrun E2E Evidence Report")
    parser.add_argument("--vocab-dir", type=Path, default=DEFAULT_VOCAB_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--engram-dir", type=Path, default=None)
    parser.add_argument("--replay-receipt", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--vocabs", type=str, default="mingram,clodtok")
    args = parser.parse_args()
    bundle = generate_e2e_report(
        vocab_dir=args.vocab_dir, runs_dir=args.runs_dir, engram_dir=args.engram_dir,
        replay_receipt_path=args.replay_receipt, out_md=args.out_md, out_json=args.out_json,
        vocabs=tuple(v.strip() for v in args.vocabs.split(",") if v.strip()),
    )
    s = bundle["summary"]
    print(f"[cca_multimodal_e2e_report] wrote {args.out_md} and {args.out_json}\n"
          f"  verdicts: {s['pass']} PASS, {s['fail']} FAIL, {s['pending']} PENDING")
    if s["fail"] > 0:
        raise SystemExit(1)
    if s["pending"]:
        raise SystemExit(2)


if __name__ == "__main__":
    _main()
