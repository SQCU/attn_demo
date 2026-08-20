"""Build the measurement manifest from a round's sample directories.

Single authority for the plan->measurement handoff: for each drawn model,
locate its sample dir, its precision plan, and derive ``cudagraph_safe``
from the transform roster (reduce-overhead is authorized only when the
roster shows zero ``host_sync_in_network`` instances — a device->host
join breaks capture). Previously this derivation lived in ad-hoc
heredocs; the review's configuration-authority screen says it lives here.

Deploy contract (explicit; it was previously implied by the manifest
values alone): the plan stage writes each model's plan at
``<samples_root>/<model>/precision_plan.json`` (PLAN_FILENAME below);
before a measurement round the plans are scp'd to the measure host as
``<plan-root>/<model>.json`` relative to the measurement CWD, and the
manifest's ``plan`` field names that measure-host path. ``--plan-root``
(default ``plans``) parameterizes the target directory; the copy step
and the manifest must use the same value.

Usage: build_measure_manifest.py models.json samples_root out_manifest.json
       [--plan-root plans]
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from direct_style import attempt, write_json_atomic
from pair_analysis_common import artifact_path

# The per-sample plan artifact's filename: written by run_dynamic_round's
# plan stage and infer_numeric_refinements' CLI, consumed here — the
# handoff authority names it once.
PLAN_FILENAME = "precision_plan.json"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def build(models: list[str], samples_root: Path, plan_root: str = "plans") -> dict:
    manifest = {}
    for name in models:
        sample_dir = samples_root / name
        plan = sample_dir / PLAN_FILENAME
        if not plan.exists():
            print(f"skip {name}: no precision plan (static stage failed or no GEMM sites)")
            continue
        roster_path = artifact_path(sample_dir, "transform_roster")
        host_sync = 0
        if roster_path.exists():
            roster, roster_error = attempt(_read_json, roster_path)
            if roster_error is None:
                host_sync = int(roster.get("counts", {}).get("host_sync_in_network", 0))
        else:
            # No roster at all is also no witness (the asymmetry the review
            # flagged: unreadable roster was unauthorized, missing was not).
            roster_error = "roster missing (static stage incomplete)"
        entry = {
            "plan": f"{plan_root}/{name}.json",
            # Conservative when the roster is unreadable: without a
            # zero-host-sync witness, reduce-overhead stays unauthorized.
            "cudagraph_safe": roster_error is None and host_sync == 0,
            "host_sync_instances": host_sync,
        }
        if roster_error is not None:
            entry["roster_error"] = roster_error
        manifest[name] = entry
    return manifest


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("models", help="JSON list of model names (e.g. the round's round_models_<seed>.json)")
    parser.add_argument("samples_root", help="suite directory holding one sample dir per model")
    parser.add_argument("out_manifest", help="output path for the manifest JSON")
    parser.add_argument(
        "--plan-root", default="plans",
        help="measure-host directory the plans are scp'd into; "
             "manifest plan fields become <plan-root>/<model>.json",
    )
    arguments = parser.parse_args()
    models = json.loads(Path(arguments.models).read_text())
    manifest = build(models, Path(arguments.samples_root), arguments.plan_root)
    write_json_atomic(arguments.out_manifest, manifest)
    safe = sum(1 for v in manifest.values() if v["cudagraph_safe"])
    print(f"{len(manifest)} models, {safe} cudagraph-safe -> {arguments.out_manifest}")


if __name__ == "__main__":
    main()
