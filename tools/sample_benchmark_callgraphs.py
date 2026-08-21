"""Run the Vine callgraph pipeline over fresh uniform benchmark samples.

The compiler is general: it captures any program presentable in its host
source language. This harness evaluates it as such — on uniform random
samples from the PyTorch compile benchmark populations (TIMM
architectures, HuggingFace ``transformers`` modeling classes, TorchBench
models when the repo is present), with two anti-fakery rules:

1. **Fresh samples every round**: the sampling seed defaults to entropy,
   is recorded, and every drawn entry is written to a ledger; later
   rounds — static and dynamic alike — exclude every entry name
   previously drawn in any ledgered section, so no test or retest ever
   reuses material the tooling might have been tuned on.
2. **Uniform over the population**: entries are Module classes with a
   ``forward`` discovered by AST scan of the installed package — no
   hand-curated shortlists. Files the scan cannot parse are counted into
   the population report, never silently dropped.

For each sampled entry the full pipeline runs (emit → vine lowering dump
→ pair → transform roster → bundle), entirely AST-static (no GPU, no
model execution). Failures are recorded as data: the emission failure
modes on foreign code are findings about the compiler, not noise.

The aggregate report characterizes what the type metadata cashes out to
across the population: function/leaf counts, boundary-surface
distributions, roster defect-class counts, unification-conflict density,
and the typed fraction of TIR lets (information gain beyond ``T_Any``).
"""

from __future__ import annotations

from argparse import ArgumentParser
import ast
import json
import os
from pathlib import Path
import random
import subprocess
import time

from direct_style import attempt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "figures" / "vine_lowering" / "benchmark_samples"
LEDGER = OUT_ROOT / "ledger.json"
SUITE_DYNAMIC = "timm-dynamic2"  # the dynamic-round sample suite under OUT_ROOT


def ledger_append(section: str, record: dict) -> dict:
    """Append one round record under an exclusive lock, atomically.

    Re-reads the ledger inside the lock (another driver may have appended
    since our pre-run read) and publishes via temp-file + os.replace so a
    crash mid-write can never truncate the exclusion history.
    """

    import fcntl

    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    lock_path = LEDGER.with_suffix(".lock")
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"rounds": []}
        ledger.setdefault(section, []).append(record)
        temp = LEDGER.with_suffix(".tmp")
        temp.write_text(json.dumps(ledger, indent=1) + "\n")
        os.replace(temp, LEDGER)
    return ledger
PYTHON = str(PROJECT_ROOT / ".venv" / "bin" / "python")
DUMP = str(PROJECT_ROOT / "tools" / "vine_lowering" / "target" / "release" / "vine-lowering-dump")


def _used_entries(ledger: dict, sections) -> set[str]:
    """Entry names already drawn in the given ledger sections."""

    return {
        sample["entry"]
        for section in sections
        for round_ in ledger.get(section, [])
        for sample in round_["samples"]
    }


def fresh_draw(sections, population, count, seed=None, rng=None):
    """One ledgered fresh draw -> ``(seed, chosen)``; the protocol's mechanism.

    ``seed`` defaults to entropy and is returned so the round records it.
    The used-set is bare entry names across ALL given ledger ``sections``
    — the stricter of the two readings that had diverged (run_dynamic_round
    excluded by name over rounds+dynamic_rounds; this file excluded
    (suite, entry) pairs over rounds only): once an entry is drawn in any
    listed section it is never drawable again.

    Multi-suite callers pass one shared ``rng`` so a recorded seed
    reproduces the whole round's draws (per-suite reseeding broke
    seed-based audit of the ledger's own records).
    """

    if seed is None:
        seed = int.from_bytes(os.urandom(4), "big")
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"rounds": []}
    used = _used_entries(ledger, sections)
    fresh = [entry for entry in population if entry not in used]
    (rng or random.Random(seed)).shuffle(fresh)
    return seed, fresh[:count]


def site_packages() -> Path:
    import sysconfig

    return Path(sysconfig.get_paths()["purelib"])


def _parse_python(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def scan_forward_classes(package_root: Path, file_filter=None):
    """Every class defining ``forward`` under ``package_root``, by AST.

    Returns ``(entries, skipped)``: the sorted entry list plus one
    ``{"file", "error"}`` record per file that failed to read or parse.
    Skips are counted into the population report — an invisible shrink of
    the population would undermine the uniform-sampling claim.
    """

    entries: set[str] = set()
    skipped: list[dict] = []
    for path in sorted(package_root.rglob("*.py")):
        if file_filter is not None and not file_filter(path):
            continue
        tree, error = attempt(_parse_python, path)
        if error is not None:
            skipped.append({"file": str(path), "error": error})
            continue
        relative = path.relative_to(site_packages())
        module = ".".join(relative.with_suffix("").parts)
        if module.endswith(".__init__"):
            module = module[: -len(".__init__")]
        for statement in tree.body:
            if isinstance(statement, ast.ClassDef) and any(
                isinstance(item, ast.FunctionDef) and item.name == "forward"
                for item in statement.body
            ):
                entries.add(f"{module}:{statement.name}.forward")
    return sorted(entries), skipped


def populations() -> dict[str, tuple[list[str], list[dict]]]:
    """Per suite: ``(entries, parse_skipped)`` from the installed packages."""

    packages = site_packages()
    suites: dict[str, tuple[list[str], list[dict]]] = {}
    timm_root = packages / "timm" / "models"
    if timm_root.exists():
        suites["timm"] = scan_forward_classes(timm_root)
    transformers_root = packages / "transformers" / "models"
    if transformers_root.exists():
        suites["transformers"] = scan_forward_classes(
            transformers_root,
            file_filter=lambda p: p.name.startswith("modeling_")
            and "flax" not in p.name
            and "tf_" not in p.name,
        )
    for candidate in (Path.home() / "benchmark", Path.home() / "torchbench"):
        models = candidate / "torchbenchmark" / "models"
        if models.exists():
            suites["torchbench"] = scan_forward_classes(models)
            break
    return suites


def run_stage(command: list[str], log_path: Path, timeout: int) -> dict:
    started = time.perf_counter()
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout,
            cwd=PROJECT_ROOT,
        )
        ok = result.returncode == 0
        tail = (result.stdout + result.stderr)[-4000:]
    except subprocess.TimeoutExpired:
        ok, tail = False, f"timeout after {timeout}s"
    log_path.write_text(tail)
    return {"ok": ok, "seconds": round(time.perf_counter() - started, 1), "log": str(log_path)}


def _read_artifact(path: Path) -> dict:
    return json.loads(path.read_text())


def pipeline(entry: str, suite: str, out_dir: Path, extra_entries: list[str] | None = None, dispatch_hints: Path | None = None, slug: str | None = None) -> dict:
    """Run emit -> lower -> pair -> roster -> bundle for one program.

    ``extra_entries`` supports instance-grounded emission: architectures
    whose structure lives in module trees (config-built containers) list
    the concrete classes of the instantiated model as additional entries,
    so the callgraph covers the compute the instance actually runs.
    """

    slug = slug or entry.replace(":", "__").replace(".", "_")[:80]
    directory = out_dir / suite / slug
    directory.mkdir(parents=True, exist_ok=True)
    name = "callgraph"
    record: dict[str, object] = {"suite": suite, "entry": entry, "dir": str(directory)}
    # Entry packages resolve from the REPO ROOT first (generated
    # sourcegraphs — e.g. TRT's restructured programs — are local
    # packages), then site-packages (timm/transformers populations).
    top_package = entry.split(".")[0]
    local_package = PROJECT_ROOT / top_package
    if local_package.exists():
        source_root = str(local_package)
    else:
        source_root = str(site_packages() / top_package)
    stages = record["stages"] = {}
    emit_command = [PYTHON, "tools/emit_encoder_callgraph_vine.py", "--entry", entry,
                    "--source-root", source_root, "--out-dir", str(directory), "--name", name]
    for extra in (extra_entries or []):
        if extra != entry:
            emit_command += ["--entry", extra]
    if dispatch_hints is not None:
        emit_command += ["--dispatch-hints", str(dispatch_hints)]
    stages["emit"] = run_stage(emit_command, directory / "emit.log", 900)
    if stages["emit"]["ok"]:
        stages["lower"] = run_stage(
            [DUMP, str(directory / f"{name}.vi"), "--out", str(directory / f"{name}.lowering.json")],
            directory / "lower.log", 1800,
        )
    if stages.get("lower", {}).get("ok"):
        stages["pair"] = run_stage(
            [PYTHON, "tools/pair_vine_pygraph.py", "--dir", str(directory), "--name", name],
            directory / "pair.log", 900,
        )
    if stages.get("pair", {}).get("ok"):
        stages["roster"] = run_stage(
            [PYTHON, "tools/annotate_transform_roster.py", "--dir", str(directory), "--name", name],
            directory / "roster.log", 600,
        )
        stages["bundle"] = run_stage(
            [PYTHON, "tools/vine_bundle.py", "--dir", str(directory), "--name", name],
            directory / "bundle.log", 600,
        )
    # A corrupt stage artifact (e.g. from a killed stage) is data about the
    # round, not an excuse to crash out before the draw reaches the ledger:
    # each read travels the direct_style channel into record["artifact_error"].
    artifact_errors: list[str] = []
    roster_path = directory / f"{name}.transform_roster.json"
    if roster_path.exists():
        roster, error = attempt(_read_artifact, roster_path)
        if error is not None:
            artifact_errors.append(f"{roster_path.name}: {error}")
        else:
            record["surfaces"] = roster.get("leaf_surfaces")
            record["roster_counts"] = roster.get("counts")
    pygraph_path = directory / f"{name}.pygraph.json"
    if pygraph_path.exists():
        pygraph, error = attempt(_read_artifact, pygraph_path)
        if error is not None:
            artifact_errors.append(f"{pygraph_path.name}: {error}")
        else:
            record["nodes"] = len(pygraph.get("nodes", []))
            record["type_conflicts"] = len(pygraph.get("type_conflicts", []))
    paired_path = directory / f"{name}.paired.json"
    if paired_path.exists():
        paired, error = attempt(_read_artifact, paired_path)
        if error is not None:
            artifact_errors.append(f"{paired_path.name}: {error}")
        else:
            fanout = paired.get("local_fanout", [])
            typed = sum(1 for r in fanout if r.get("ty") not in (None, "T_Any"))
            record["locals"] = len(fanout)
            record["typed_locals_fraction"] = round(typed / len(fanout), 3) if fanout else None
    if artifact_errors:
        record["artifact_error"] = "; ".join(artifact_errors)
    return record


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--per-suite", type=int, default=2)
    parser.add_argument("--seed", type=int, default=None, help="recorded; defaults to entropy")
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--list-populations", action="store_true")
    arguments = parser.parse_args()

    suites = populations()
    if arguments.list_populations:
        for suite, (entries, skipped) in suites.items():
            print(f"{suite}: {len(entries)} forward-bearing classes ({len(skipped)} files parse-skipped)")
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sections = ("rounds", "dynamic_rounds")  # cross-section exclusion: see fresh_draw
    seed = arguments.seed if arguments.seed is not None else int.from_bytes(os.urandom(4), "big")
    rng = random.Random(seed)  # ONE stream across suites: the seed reproduces the round
    chosen: list[tuple[str, str]] = []
    for suite, (entries, _skipped) in suites.items():
        if arguments.suites and suite not in arguments.suites:
            continue
        seed, picks = fresh_draw(sections, entries, arguments.per_suite, seed, rng=rng)
        chosen += [(suite, entry) for entry in picks]

    results = []
    for suite, entry in chosen:
        print(f"[{suite}] {entry}", flush=True)
        record, error = attempt(pipeline, entry, suite, OUT_ROOT)
        if error is not None:
            # The failed sample still lands in results and the ledger below:
            # a crash must never un-draw material (fresh-sample protocol).
            record = {"suite": suite, "entry": entry, "error": error}
            results.append(record)
            print(f"  ERROR {error}", flush=True)
            continue
        results.append(record)
        state = " ".join(f"{k}:{'ok' if v['ok'] else 'FAIL'}" for k, v in record["stages"].items())
        print(f"  {state}  nodes={record.get('nodes')} conflicts={record.get('type_conflicts')} typed={record.get('typed_locals_fraction')}", flush=True)

    ledger = ledger_append("rounds", {
        "unix": int(time.time()),
        "seed": seed,
        "populations": {
            suite: {"entries": len(entries), "parse_skipped": len(skipped)}
            for suite, (entries, skipped) in suites.items()
        },
        "samples": [{"suite": s, "entry": e} for s, e in chosen],
        "results": results,
    })
    excluded = _used_entries(ledger, sections)
    print(f"round recorded (seed {seed}); ledger now excludes {len(excluded)} entries")


if __name__ == "__main__":
    main()
