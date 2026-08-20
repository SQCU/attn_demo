"""Static pipeline + precision plan for one model (worker for fresh rounds).

argv[1] = model name. Prints one JSON record; writes artifacts into the
suite directory. Ledger writes belong to the round driver, not workers.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from sample_benchmark_callgraphs import OUT_ROOT, pipeline  # noqa: E402
from run_dynamic_round import instance_entries  # noqa: E402
import infer_numeric_refinements  # noqa: E402


def main() -> None:
    name = sys.argv[1]
    record: dict[str, object] = {"model": name}
    try:
        main_entry, classes, hints = instance_entries(name)
        record["entry"] = main_entry
        hints_path = Path("/tmp") / f"hints_{name}.json"
        hints_path.write_text(json.dumps(hints, indent=1))
        static = pipeline(
            main_entry, "timm-dynamic2", OUT_ROOT,
            extra_entries=classes, dispatch_hints=hints_path, slug=name,
        )
        record["static"] = {k: v for k, v in static.items() if k != "dir"}
        record["dir"] = static["dir"]
        sample_dir = Path(static["dir"])
        plan = infer_numeric_refinements.analyze(sample_dir)
        if plan:
            (sample_dir / "precision_plan.json").write_text(json.dumps(plan, indent=1))
            record["plan_rungs"] = plan["rungs"]
            record["gemm_sites"] = plan["gemm_sites"]
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"[:300]
    print(json.dumps(record))


if __name__ == "__main__":
    main()
