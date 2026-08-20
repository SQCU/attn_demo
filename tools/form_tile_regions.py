"""Region former: typed graph sections -> canonical, AOT-dumpable tile regions.

For every drawn sample, consume the aligned pair (PairGraph) and its
precision plan's typed chains (contraction site + activation, detected by
dependency relation, not op name) and emit ``tile_regions.json`` — the
boring canonical representation of every graph section where a
cuTile-level rewrite is POSSIBLE:

* the region: site, owner, epilogue op sequence, act line, rung;
* its refinements: what tile-eligibility still needs (weight dims are an
  FX-time fact; statically we record the obligation, not a guess);
* its neighbors: the surrounding source spans and TIR types — the
  sedimentation substrate (what a macro-kernel could absorb next);
* its synthesis outcome: content-addressed kernel file when the epilogue
  synthesizes, or the logged rejection reason when it does not.

The artifact is both an optimization plan and a TYPE ANNOTATION: "cuTile
can do something useful at this boundary" is a claim partner programs
(the measure harness, the manifest builder, rollout provers, boring glue)
consume without re-deriving. Rejections are first-class rows for
statistical or retrospective review — reviewable by re-parsing, with no
device compile in the loop.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from direct_style import attempt, write_json_atomic
from pair_analysis_common import PairGraph, artifact_path, iter_sample_dirs, site_owner
from tile_synthesis import VOCABULARY_VERSION, classify_op, write_kernel

PLAN_FILENAME = "precision_plan.json"
REGIONS_FILENAME = "tile_regions.json"
DEFAULT_KERNEL_DIR = Path(__file__).resolve().parents[1] / "figures" / "vine_lowering" / "tile_kernels"


def neighbor_context(graph: PairGraph, act_line, site: str, hops: int = 3) -> dict:
    """Downstream spans/types from the region's terminal — the sedimentation view."""

    terminal = None
    for node_id, node in graph.nodes.items():
        py = node.get("py") or {}
        if py.get("line") == act_line and node.get("text"):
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


def form_regions(sample_dir: Path, kernel_dir: Path) -> dict:
    """One sample's canonical region dump. Every candidate lands as a row:
    synthesized (with kernel file) or rejected (with reason). No silence."""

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
        ops = (chain.get("activation"),)
        record = {
            "site": chain.get("site"),
            "owner": chain.get("owner") or site_owner(chain.get("site", "")),
            "ops": list(ops),
            "act_line": chain.get("act_line"),
            "rung": chain.get("rung"),
            # Refinement obligations resolved at FX time (weight dims are
            # runtime facts; the static claim records what must hold):
            "obligations": ["tile_divisible(in%TK==0, out%TN==0)", "sole_consumer_chain"],
            "neighbors": neighbor_context(graph, chain.get("act_line"), chain.get("site", "")),
            "vocabulary_version": VOCABULARY_VERSION,
        }
        key, reason = classify_op(ops[0] or "")
        if key is None:
            record["status"] = "rejected"
            record["reject_reason"] = reason
            rejected.append(record)
            continue
        # Synthesize both bias variants AOT (bias presence is an FX-time fact).
        for bias in (True, False):
            path, sig, kernel_error = write_kernel((key,), bias, kernel_dir)
            record[f"kernel_bias_{str(bias).lower()}"] = {
                "sig": sig, "file": str(path) if path else None, "error": kernel_error,
            }
        record["status"] = "synthesized"
        regions.append(record)
    return {
        "sample": sample_dir.name,
        "regions": regions,
        "rejected": rejected,
        "vocabulary_version": VOCABULARY_VERSION,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--kernel-dir", type=Path, default=DEFAULT_KERNEL_DIR)
    arguments = parser.parse_args()
    totals = {"samples": 0, "regions": 0, "rejected": 0, "errors": 0}
    reject_reasons: dict[str, int] = {}
    for _suite, sample_dir in iter_sample_dirs(arguments.suites):
        report = form_regions(sample_dir, arguments.kernel_dir)
        totals["samples"] += 1
        if "error" in report:
            totals["errors"] += 1
        else:
            totals["regions"] += len(report["regions"])
            totals["rejected"] += len(report["rejected"])
            for row in report["rejected"]:
                reason = row["reject_reason"].split(":")[0]
                reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
        write_json_atomic(sample_dir / REGIONS_FILENAME, report)
        if report.get("regions") or report.get("rejected"):
            print(json.dumps({"sample": report["sample"],
                              "regions": len(report.get("regions", [])),
                              "rejected": len(report.get("rejected", []))}), flush=True)
    print(json.dumps({"totals": totals, "reject_reasons": reject_reasons}))


if __name__ == "__main__":
    main()
