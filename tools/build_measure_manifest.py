"""Build the measurement manifest from a round's sample directories.

Single authority for the plan->measurement handoff. The manifest is
versioned (MANIFEST_SCHEMA) and has two parts:

* a header carrying the round's EVIDENCE identities — {probe_dump,
  probe_sha256, kernel_dir, draw_seed} — which measure_backend_round
  hands to ``lowering_evidence.load_evidence`` exactly once at its
  process boundary. A manifest built without them produces a
  baseline-only round (typed candidates refused, loudly), never a
  round that discovers evidence from scenery.

* per-model entries under "models". For each drawn model with a plan:
  the measure-host plan path, the plan's sha256 pinned FROM THE ACTUAL
  SOURCE FILE at build time (a stale or partial scp then becomes a
  named error row on the measure host, not a silent measurement of last
  round's plan), and ``cudagraph_safe`` derived from the transform
  roster (reduce-overhead is authorized only when the roster shows zero
  ``host_sync_in_network`` instances — a device->host join breaks
  capture). Drawn models WITHOUT a plan get an ``{"excluded": reason}``
  entry instead of vanishing (census: silent drops inflated every
  downstream coverage denominator; the measure round emits a ledgered
  excluded row per entry so the draw and the measurement reconcile).

Deploy contract (explicit): the plan stage writes each model's plan at
``<samples_root>/<model>/precision_plan.json`` (PLAN_FILENAME below);
before a measurement round the plans are copied to the measure host as
``<plan-root>/<model>.json``, and the manifest's ``plan`` field names
that path. Relative paths in the manifest — plan entries and the
header's probe_dump/kernel_dir — are resolved by measure_backend_round
against the MANIFEST FILE's directory on the measure host, never the
ambient cwd, so the manifest and the plans travel together.

Usage: build_measure_manifest.py models.json samples_root out_manifest.json
       [--plan-root plans] [--probe-dump PATH] [--probe-sha256 HEX]
       [--kernel-dir PATH] [--draw-seed SEED]
"""

from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

from direct_style import attempt, write_json_atomic
from pair_analysis_common import artifact_path

# Manifest schema version: measure_backend_round selects header handling
# on the presence of the versioned "models" mapping; bare-string plan
# entries (the pre-schema form) are retired with a loud error row.
MANIFEST_SCHEMA = 2

# The per-sample plan artifact's filename: written by run_dynamic_round's
# plan stage and infer_numeric_refinements' CLI, consumed here — the
# handoff authority names it once.
PLAN_FILENAME = "precision_plan.json"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(models: list[str], samples_root: Path, plan_root: str = "plans") -> dict:
    """The per-model entries: included models carry plan identity and the
    cudagraph derivation; excluded models carry a coded reason."""

    entries = {}
    for name in models:
        sample_dir = samples_root / name
        plan = sample_dir / PLAN_FILENAME
        if not plan.exists():
            # A drawn model without a plan is still MEASURED: the draw is
            # the k, and every drawn model materializes its baseline
            # differences (eager, inductor, half, graphs). Excluding it
            # was a file-drawer — a no-GEMM network is where a structural
            # approach has the most relative headroom, and the planner's
            # GEMM anchoring is a planner fact, not a measurement fact.
            print(f"baseline-only {name}: no precision plan (measured without interventions)")
            entries[name] = {
                "plan": None,
                "baseline_only": "plan_missing: no precision plan artifact "
                                 "(static stage failed or no GEMM sites — indistinguishable here)",
                "cudagraph_safe": False,
                "host_sync_instances": 0,
            }
            continue
        plan_sha256, sha_error = attempt(_sha256_file, plan)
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
            # Content identity pinned from the source artifact at build
            # time; the measure host verifies the received file against it
            # before compiling (fail closed with a named error).
            "plan_sha256": plan_sha256,
            "plan_source": str(plan),
            "plan_written_unix": int(plan.stat().st_mtime),
            # Conservative when the roster is unreadable: without a
            # zero-host-sync witness, reduce-overhead stays unauthorized.
            "cudagraph_safe": roster_error is None and host_sync == 0,
            "host_sync_instances": host_sync,
        }
        if sha_error is not None:
            entry["plan_sha_error"] = sha_error
        if roster_error is not None:
            entry["roster_error"] = roster_error
        entries[name] = entry
    return entries


def build_manifest(models: list[str], samples_root: Path, plan_root: str,
                   probe_dump: str | None, probe_sha256: str | None,
                   kernel_dir: str | None, draw_seed=None) -> dict:
    """The full versioned manifest: evidence header + per-model entries.

    ``probe_sha256`` pins the probe dump's content for the measure-host
    loader; when not given explicitly it is computed from ``probe_dump``
    if that path is readable HERE, else left None (the loader then
    verifies device identity but cannot pin content — recorded, not
    guessed).
    """

    if probe_sha256 is None and probe_dump is not None:
        probe_path = Path(probe_dump)
        if probe_path.exists():
            probe_sha256, _sha_error = attempt(_sha256_file, probe_path)
    return {
        "schema": MANIFEST_SCHEMA,
        "probe_dump": probe_dump,
        "probe_sha256": probe_sha256,
        "kernel_dir": kernel_dir,
        "draw_seed": draw_seed,
        "plan_root": plan_root,
        "models": build(models, samples_root, plan_root),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("models", help="JSON list of model names (e.g. the round's round_models_<seed>.json)")
    parser.add_argument("samples_root", help="suite directory holding one sample dir per model")
    parser.add_argument("out_manifest", help="output path for the manifest JSON")
    parser.add_argument(
        "--plan-root", default="plans",
        help="measure-host directory the plans are copied into, relative to the "
             "manifest's own directory; manifest plan fields become <plan-root>/<model>.json",
    )
    parser.add_argument(
        "--probe-dump", default=None,
        help="measure-host path of the probe evidence dump (relative paths resolve "
             "against the manifest's directory); omitted = baseline-only round",
    )
    parser.add_argument(
        "--probe-sha256", default=None,
        help="explicit content pin for the probe dump; computed from --probe-dump "
             "when that file is readable here",
    )
    parser.add_argument(
        "--kernel-dir", default=None,
        help="measure-host content-addressed kernel store the evidence authorizes "
             "writes into (relative paths resolve against the manifest's directory)",
    )
    parser.add_argument(
        "--draw-seed", default=None,
        help="the round's draw seed, stamped into the header and every measured row "
             "(census: the seed lived only in the round_models filename)",
    )
    arguments = parser.parse_args()
    models = json.loads(Path(arguments.models).read_text())
    manifest = build_manifest(
        models, Path(arguments.samples_root), arguments.plan_root,
        arguments.probe_dump, arguments.probe_sha256, arguments.kernel_dir,
        arguments.draw_seed,
    )
    write_json_atomic(arguments.out_manifest, manifest)
    entries = manifest["models"]
    excluded = sum(1 for v in entries.values() if "excluded" in v)
    safe = sum(1 for v in entries.values() if v.get("cudagraph_safe"))
    evidence = "pinned" if manifest["probe_sha256"] else ("unpinned" if manifest["probe_dump"] else "absent")
    print(f"{len(entries)} models ({excluded} excluded), {safe} cudagraph-safe, "
          f"probe evidence {evidence} -> {arguments.out_manifest}")


if __name__ == "__main__":
    main()
