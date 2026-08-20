"""Build the measurement manifest from a round's sample directories.

Single authority for the plan->measurement handoff: for each drawn model,
locate its sample dir, its precision plan, and derive ``cudagraph_safe``
from the transform roster (reduce-overhead is authorized only when the
roster shows zero ``host_sync_in_network`` instances — a device->host
join breaks capture). Previously this derivation lived in ad-hoc
heredocs; the review's configuration-authority screen says it lives here.

Usage: build_measure_manifest.py models.json samples_root out_manifest.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def build(models: list[str], samples_root: Path) -> dict:
    manifest = {}
    for name in models:
        sample_dir = samples_root / name
        plan = sample_dir / "precision_plan.json"
        if not plan.exists():
            print(f"skip {name}: no precision plan (static stage failed or no GEMM sites)")
            continue
        roster_path = sample_dir / "callgraph.transform_roster.json"
        host_sync = 0
        if roster_path.exists():
            roster = json.loads(roster_path.read_text())
            host_sync = int(roster.get("counts", {}).get("host_sync_in_network", 0))
        manifest[name] = {
            "plan": f"plans/{name}.json",
            "cudagraph_safe": host_sync == 0,
            "host_sync_instances": host_sync,
        }
    return manifest


def main() -> None:
    models = json.loads(Path(sys.argv[1]).read_text())
    samples_root = Path(sys.argv[2])
    manifest = build(models, samples_root)
    Path(sys.argv[3]).write_text(json.dumps(manifest, indent=1) + "\n")
    safe = sum(1 for v in manifest.values() if v["cudagraph_safe"])
    print(f"{len(manifest)} models, {safe} cudagraph-safe -> {sys.argv[3]}")


if __name__ == "__main__":
    main()
