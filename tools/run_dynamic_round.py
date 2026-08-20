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
import os
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from sample_benchmark_callgraphs import OUT_ROOT, LEDGER, pipeline  # noqa: E402
import infer_numeric_refinements  # noqa: E402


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


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=None)
    arguments = parser.parse_args()
    import timm

    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"rounds": []}
    used = {
        s["entry"]
        for section in ("rounds", "dynamic_rounds")
        for round_ in ledger.get(section, [])
        for s in round_["samples"]
    }
    seed = arguments.seed if arguments.seed is not None else int.from_bytes(os.urandom(4), "big")
    rng = random.Random(seed)
    fresh = [n for n in timm.list_models() if n not in used]
    rng.shuffle(fresh)
    chosen = fresh[: arguments.count]
    print(f"seed {seed}: {chosen}")

    results = []
    for name in chosen:
        record: dict[str, object] = {"model": name}
        try:
            main_entry, classes, hints = instance_entries(name)
            record["entry"] = main_entry
            record["instance_classes"] = classes
            hints_path = Path("/tmp") / f"hints_{name}.json"
            hints_path.write_text(json.dumps(hints, indent=1))
            static = pipeline(
                main_entry, "timm-dynamic2", OUT_ROOT,
                extra_entries=classes, dispatch_hints=hints_path,
            )
            record["static"] = {k: v for k, v in static.items() if k != "dir"}
            sample_dir = Path(static["dir"])
            plan = infer_numeric_refinements.analyze(sample_dir)
            record["plan_rungs"] = plan["rungs"] if plan else None
            record["gemm_sites"] = plan["gemm_sites"] if plan else 0
            if plan:
                (sample_dir / "precision_plan.json").write_text(json.dumps(plan, indent=1))
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"[:300]
        results.append(record)
        print(json.dumps({k: record.get(k) for k in ("model", "gemm_sites", "plan_rungs", "error")}), flush=True)

    ledger.setdefault("dynamic_rounds", []).append({
        "seed": seed,
        "kind": "instance-grounded-static+plan",
        "samples": [{"suite": "timm-dynamic2", "entry": n} for n in chosen],
        "results": results,
    })
    LEDGER.write_text(json.dumps(ledger, indent=1) + "\n")
    Path("/tmp/dynamic_round_models.json").write_text(json.dumps(chosen))
    print(f"round recorded (seed {seed}); model list at /tmp/dynamic_round_models.json")


if __name__ == "__main__":
    main()
