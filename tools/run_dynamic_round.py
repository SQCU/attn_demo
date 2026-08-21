"""One fresh dynamic evaluation round: sample, ground, analyze, measure.

Draws N fresh TIMM models (entropy seed, ledgered, previously drawn
excluded), then per model:

1. instantiate once on CPU to read the module tree (instance grounding);
2. static pipeline over entries = {model forward} + concrete in-package
   module classes of the instance;
3. numeric-refinement plan inference over the resulting pair;
4. GPU measurement rows for the round's models (launched separately on
   the accelerator host; one JIT per (model, config) key).

Every invocation is a new draw; no model is ever measured or analyzed to
"improve" a previous round's numbers.
"""

from __future__ import annotations

from argparse import ArgumentParser
import gc
import json
from pathlib import Path

from build_measure_manifest import PLAN_FILENAME
from direct_style import staged, write_json_atomic
from pair_analysis_common import site_owner
from sample_benchmark_callgraphs import (
    OUT_ROOT,
    SUITE_DYNAMIC,
    fresh_draw,
    ledger_append,
    pipeline,
)
import infer_numeric_refinements


def instance_entries(name: str) -> tuple[str, list[str], dict[str, list[str]]]:
    """Entries and dispatch hints from one instantiated module tree."""

    import timm
    import torch.nn as nn

    model = timm.create_model(name, pretrained=False)
    main = f"{type(model).__module__}:{type(model).__qualname__}.forward"
    classes = sorted({
        f"{type(m).__module__}:{type(m).__qualname__}.forward"
        for m in model.modules()
        if type(m).__module__.startswith("timm.")
        and "forward" in type(m).__dict__  # inherited forwards are not entry symbols
    })
    hints: dict[str, list[str]] = {}
    for module in model.modules():
        owner = f"{type(module).__module__}:{type(module).__qualname__}"
        for attribute, child in module.named_children():
            if isinstance(child, (nn.Sequential, nn.ModuleList)):
                elements = sorted({
                    f"{type(e).__module__}:{type(e).__qualname__}"
                    for e in child
                    if type(e).__module__.startswith("timm.")
                })
                if elements:
                    hints.setdefault(f"{owner}.{attribute}", elements)
            elif type(child).__module__.startswith("timm."):
                hints.setdefault(
                    f"{owner}.{attribute}",
                    [f"{type(child).__module__}:{type(child).__qualname__}"],
                )
    del model
    gc.collect()
    return main, classes, hints


def stage_instances(record: dict) -> dict:
    """Instantiate the model class tree; ground entry, classes, hints."""

    main_entry, classes, hints = instance_entries(record["model"])
    # Hints stay in /tmp by stage-ordering constraint: they are written
    # before stage_static creates the sample directory they would otherwise
    # live in (the census notes the ordering as the reason).
    hints_path = Path("/tmp") / f"hints_{record['model']}.json"
    hints_path.write_text(json.dumps(hints, indent=1))
    return {"entry": main_entry, "instance_classes": classes, "hints_path": str(hints_path)}


def stage_static(record: dict) -> dict:
    """Emit + lower + pair the callgraph into the sample directory."""

    static = pipeline(
        record["entry"], SUITE_DYNAMIC, OUT_ROOT,
        extra_entries=record["instance_classes"],
        dispatch_hints=Path(record["hints_path"]), slug=record["model"],
    )
    return {"static": {k: v for k, v in static.items() if k != "dir"}, "dir": static["dir"]}


def stage_plan(record: dict) -> dict:
    """Infer the precision plan, filtered to this instance's owners."""

    sample_dir = Path(record["dir"])
    # site_owner is the one owner projection (instance-class keys share the
    # plan-site grammar minus "@line"; pair_analysis_common documents the
    # resolved rsplit/split divergence). analyze() applies the filter before
    # summarizing, so the returned dict is the artifact — written unchanged.
    owners = {site_owner(c) for c in record["instance_classes"]}
    plan = infer_numeric_refinements.analyze(sample_dir, owners=owners)
    if plan is None:  # missing static evidence — distinct from analyzed-empty
        return {"plan_rungs": None, "gemm_sites": 0, "plan_status": "static_evidence_missing"}
    written = infer_numeric_refinements.write_plan(sample_dir, plan)  # ONE writer, one condition
    return {"plan_rungs": plan.get("rungs"), "gemm_sites": plan.get("gemm_sites", 0),
            "plan_written": written}


DYNAMIC_SAMPLE_STAGES = (
    ("instances", stage_instances),
    ("static", stage_static),
    ("plan", stage_plan),
)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=None)
    arguments = parser.parse_args()
    import timm

    # The one ledgered fresh-draw mechanism (fresh-sample protocol):
    # entropy seed unless given, exclusion across both round sections.
    seed, chosen = fresh_draw(
        ("rounds", "dynamic_rounds"), timm.list_models(), arguments.count, arguments.seed,
    )
    print(f"seed {seed}: {chosen}")

    results = []
    for name in chosen:
        record = staged({"model": name}, *DYNAMIC_SAMPLE_STAGES)
        results.append(record)
        print(json.dumps({k: record.get(k) for k in ("model", "gemm_sites", "plan_rungs", "error")}), flush=True)

    ledger_append("dynamic_rounds", {
        "seed": seed,
        "kind": "instance-grounded-static+plan",
        "samples": [{"suite": SUITE_DYNAMIC, "entry": n} for n in chosen],
        "results": results,
    })
    # The round's model list lands next to the ledger (was a /tmp side
    # channel), keyed by seed so successive rounds never clobber a handoff.
    models_path = OUT_ROOT / f"round_models_{seed}.json"
    write_json_atomic(models_path, chosen)
    print(f"round recorded (seed {seed}); model list at {models_path}")


if __name__ == "__main__":
    main()
