"""Region former: typed graph sections -> canonical, AOT-dumpable tile regions.

For every drawn sample, consume the aligned pair (PairGraph) and its
precision plan's typed chains (contraction site + traced-pointwise
suffix sequence, detected by dependency relation, not op name) and emit
``tile_regions.json`` — the boring canonical representation of every
graph section where a cuTile-level rewrite is POSSIBLE:

* the region: site, owner, epilogue op SEQUENCE (the plan's dataflow
  suffix — multi-op chains are first-class, matching what the FX walker
  forms), act line, rung;
* its semantics: each suffix op resolved to its torch callable and
  traced through ``lowering_semantics.trace_semantics`` — the region's
  meaning-addressed signatures come from the SAME derivation the FX
  backend uses, so AOT and FX-time signatures match by construction;
* its refinements: obligations as STRUCTURED records
  ``{predicate, args}`` rendered from the live constants (a tile-shape
  change re-renders them; no stale prose);
* its neighbors: the surrounding source spans and TIR types — the
  sedimentation substrate (what a macro-kernel could absorb next);
* its synthesis outcome: content-addressed kernel files per bias
  variant when the traced chain synthesizes, or the structured
  rejection ``{code, detail}`` when it does not.

Evidence is a value: the probe dump and kernel store arrive ONCE at the
CLI boundary (``--probe-dump`` / ``--kernel-dir`` through
``lowering_evidence.load_evidence``, fail closed) and flow into
``form_regions`` as an ``Evidence`` argument; the dump stamps the
evidence identity and the kernel dir it wrote into, so the AOT
pre-population and the FX-time loads name the same store instead of
diverging by ambient default.

The artifact is both an optimization plan and a TYPE ANNOTATION: "cuTile
can do something useful at this boundary" is a claim partner programs
(the measure harness, the manifest builder, rollout provers, boring glue)
consume without re-deriving. Rejections are first-class rows with coded
reasons for statistical or retrospective review — reviewable by
re-parsing, with no device compile in the loop.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from build_measure_manifest import PLAN_FILENAME
from cutile_kernels import TK, TN
from direct_style import attempt, write_json_atomic
from lowering_evidence import Evidence, load_evidence
from lowering_semantics import SEMANTICS_VERSION, semantics_signature, trace_semantics
from pair_analysis_common import PairGraph, iter_sample_dirs, site_owner
from tile_synthesis import write_kernel

REGIONS_FILENAME = "tile_regions.json"


def structured_reason(text: str) -> dict:
    """Split a ``'code: detail'`` reason string (the declared grammar of
    lowering_evidence / lowering_semantics / tile_synthesis reasons) into
    a record aggregation can key on. One boundary, not per-consumer
    string surgery."""

    code, sep, detail = (text or "").partition(":")
    return {"code": code.strip() or "unspecified",
            "detail": detail.strip() if sep else ""}


def obligation_records() -> list[dict]:
    """Refinement obligations as machine-checkable records, rendered from
    the LIVE constants: what tile-eligibility still needs at FX time
    (weight dims are an FX-time fact; statically we record the
    obligation, not a guess)."""

    return [
        {"predicate": "tile_divisible",
         "args": {"tk": TK, "tn": TN, "rule": "in_features % tk == 0 and out_features % tn == 0"}},
        {"predicate": "sole_consumer_chain", "args": {}},
    ]


def resolve_source_op(name):
    """``(callable, None)`` or ``(None, reason)``: mechanical name ->
    torch callable lookup (torch.nn.functional first, then torch), no
    alias tables. An unresolvable source spelling is a coded rejection,
    never a silent skip."""

    if not name:
        return None, "source_op_unresolvable: empty op name in suffix"
    fn = getattr(torch.nn.functional, name, None)
    if fn is None:
        fn = getattr(torch, name, None)
    if not callable(fn):
        return None, f"source_op_unresolvable: {name} (no torch.nn.functional or torch callable)"
    return fn, None


def trace_suffix(suffix: list) -> tuple:
    """``(traced_chain, None)`` or ``(None, reason)``: resolve and trace
    every suffix element through the derived-semantics authority."""

    traced_chain = []
    for position, element in enumerate(suffix):
        name = (element or {}).get("name")
        fn, reason = resolve_source_op(name)
        if fn is None:
            return None, f"{reason} at suffix[{position}]"
        traced, trace_reason = trace_semantics(fn)
        if traced is None:
            return None, f"{trace_reason} ({name} at suffix[{position}])"
        traced_chain.append(traced)
    if not traced_chain:
        return None, "empty_suffix: chain record carries no epilogue ops"
    return traced_chain, None


def neighbor_context(graph: PairGraph, act_line, site: str, hops: int = 3) -> dict:
    """Downstream spans/types from the region's terminal — the sedimentation view.

    The terminal is matched on function identity AND line (the site's
    function key qualifies the line number), not bare line equality —
    multi-file samples and coincidental line numbers no longer attach the
    wrong neighborhood."""

    function = site.rpartition("@")[0]
    terminal = None
    for node_id, node in graph.nodes.items():
        py = node.get("py") or {}
        if py.get("line") == act_line and node.get("text") and \
                (not function or (node.get("function") or "") == function):
            terminal = node_id
            break
    downstream = []
    current = terminal
    for _hop in range(hops):
        if current is None:
            break
        consumers = graph.succs.get(current, ())
        if not consumers:
            break
        current = consumers[0]
        node = graph.nodes.get(current) or {}
        downstream.append({
            "text": (node.get("text") or "")[:120],
            "line": (node.get("py") or {}).get("line"),
            "tir": graph.merged_tir(current)[:6],
            "fanout": len(graph.succs.get(current, ())),
        })
    return {"downstream": downstream, "terminal_found": terminal is not None}


def form_regions(sample_dir: Path, evidence: Evidence) -> dict:
    """One sample's canonical region dump. Every candidate lands as a row:
    synthesized (with kernel files), rejected (coded reason), or
    write_failed (traced fine, no variant produced a file). No silence —
    and status reports the SYNTHESIS outcome, never just classification."""

    graph, error = attempt(PairGraph, sample_dir)
    if error is not None:
        return {"sample": sample_dir.name, "error": error}
    plan_path = sample_dir / PLAN_FILENAME
    if not plan_path.exists():
        return {"sample": sample_dir.name, "regions": [], "rejected": [],
                "note": "no precision plan (no GEMM sites planned)"}
    plan = json.loads(plan_path.read_text())
    regions, rejected = [], []
    for chain in plan.get("fused_chains", []):
        suffix = chain.get("suffix") or []
        record = {
            "site": chain.get("site"),
            "owner": chain.get("owner") or site_owner(chain.get("site", "")),
            "ops": [element.get("name") for element in suffix],
            "suffix": suffix,
            "act_line": chain.get("act_line"),
            "rung": chain.get("rung"),
            "obligations": obligation_records(),
            "neighbors": neighbor_context(graph, chain.get("act_line"), chain.get("site", "")),
            "semantics_version": SEMANTICS_VERSION,
        }
        traced_chain, reason = trace_suffix(suffix)
        if traced_chain is None:
            record["status"] = "rejected"
            record["reject"] = structured_reason(reason)
            rejected.append(record)
            continue
        record["traced_sigs"] = {
            "bias_true": semantics_signature(traced_chain, True),
            "bias_false": semantics_signature(traced_chain, False),
        }
        # Synthesize both bias variants AOT (bias presence is an FX-time
        # fact); the variant axis is DATA, not key morphology.
        kernels = []
        for bias in (True, False):
            path, sig, kernel_error = write_kernel(traced_chain, bias, evidence)
            kernels.append({"bias": bias, "sig": sig,
                            "file": str(path) if path else None,
                            "error": kernel_error})
        record["kernels"] = kernels
        if any(k["file"] for k in kernels):
            record["status"] = "synthesized"
            regions.append(record)
        else:
            # Classification passed but NO variant produced a file: this
            # is a write failure, not a synthesized region — it must not
            # count as an accepted optimization claim.
            record["status"] = "write_failed"
            first_error = next((k["error"] for k in kernels if k["error"]), "unknown write failure")
            record["reject"] = structured_reason(first_error)
            rejected.append(record)
    return {
        "sample": sample_dir.name,
        "regions": regions,
        "rejected": rejected,
        "semantics_version": SEMANTICS_VERSION,
        "evidence": dict(evidence.identity),
        "kernel_dir": str(evidence.kernel_dir),
    }


def _detect_device():
    try:
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return None


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--probe-dump", type=Path, required=True,
                        help="device-probe evidence dump (the CLI is the ONE "
                             "evidence boundary; no discovery)")
    parser.add_argument("--kernel-dir", type=Path, required=True,
                        help="content-addressed kernel store — the SAME value "
                             "the measure boundary passes, so AOT pre-population "
                             "and FX-time loads share one store")
    parser.add_argument("--probe-sha256", default=None,
                        help="optional content pin for the probe dump")
    parser.add_argument("--device", default=None,
                        help="running device name the evidence must match "
                             "(default: torch.cuda.get_device_name(0) when available)")
    arguments = parser.parse_args()
    running_device = arguments.device or _detect_device()
    evidence, reason = load_evidence(arguments.probe_dump, arguments.kernel_dir,
                                     running_device, arguments.probe_sha256)
    if evidence is None:
        # Fail CLOSED at the boundary: no regions are formed against
        # unloadable or mismatched evidence.
        print(json.dumps({"error": "evidence_unavailable", "reason": reason}))
        raise SystemExit(2)
    totals = {"samples": 0, "synthesized": 0, "rejected": 0, "write_failed": 0, "errors": 0}
    reject_codes: dict[str, int] = {}
    for _suite, sample_dir in iter_sample_dirs(arguments.suites):
        report = form_regions(sample_dir, evidence)
        totals["samples"] += 1
        if "error" in report:
            totals["errors"] += 1
        else:
            totals["synthesized"] += len(report["regions"])
            for row in report["rejected"]:
                if row.get("status") == "write_failed":
                    totals["write_failed"] += 1
                else:
                    totals["rejected"] += 1
                code = (row.get("reject") or {}).get("code", "unspecified")
                reject_codes[code] = reject_codes.get(code, 0) + 1
        write_json_atomic(sample_dir / REGIONS_FILENAME, report)
        if report.get("regions") or report.get("rejected"):
            print(json.dumps({"sample": report["sample"],
                              "regions": len(report.get("regions", [])),
                              "rejected": len(report.get("rejected", []))}), flush=True)
    print(json.dumps({"totals": totals, "reject_codes": reject_codes,
                      "evidence": dict(evidence.identity),
                      "kernel_dir": str(evidence.kernel_dir)}))


if __name__ == "__main__":
    main()
