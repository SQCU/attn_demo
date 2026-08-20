"""Run the Vine callgraph pipeline over fresh uniform benchmark samples.

The compiler is general: it captures any program presentable in its host
source language. This harness evaluates it as such — on uniform random
samples from the PyTorch compile benchmark populations (TIMM
architectures, HuggingFace ``transformers`` modeling classes, TorchBench
models when the repo is present), with two anti-fakery rules:

1. **Fresh samples every round**: the sampling seed defaults to entropy,
   is recorded, and every drawn (suite, entry) pair is written to a
   ledger; later rounds exclude everything previously drawn, so no test
   or retest ever reuses material the tooling might have been tuned on.
2. **Uniform over the population**: entries are Module classes with a
   ``forward`` discovered by AST scan of the installed package — no
   hand-curated shortlists.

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
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "figures" / "vine_lowering" / "benchmark_samples"
LEDGER = OUT_ROOT / "ledger.json"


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


def site_packages() -> Path:
    import sysconfig

    return Path(sysconfig.get_paths()["purelib"])


def scan_forward_classes(package_root: Path, module_prefix: str, file_filter=None):
    """Yield (module, class) for every class defining ``forward``, by AST."""

    for path in sorted(package_root.rglob("*.py")):
        if file_filter is not None and not file_filter(path):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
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
                yield f"{module}:{statement.name}.forward"


def populations() -> dict[str, list[str]]:
    packages = site_packages()
    suites: dict[str, list[str]] = {}
    timm_root = packages / "timm" / "models"
    if timm_root.exists():
        suites["timm"] = sorted(
            set(scan_forward_classes(timm_root, "timm.models"))
        )
    transformers_root = packages / "transformers" / "models"
    if transformers_root.exists():
        suites["transformers"] = sorted(
            set(
                scan_forward_classes(
                    transformers_root,
                    "transformers.models",
                    file_filter=lambda p: p.name.startswith("modeling_")
                    and "flax" not in p.name
                    and "tf_" not in p.name,
                )
            )
        )
    for candidate in (Path.home() / "benchmark", Path.home() / "torchbench"):
        models = candidate / "torchbenchmark" / "models"
        if models.exists():
            suites["torchbench"] = sorted(
                set(scan_forward_classes(models, "torchbenchmark.models"))
            )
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
    source_root = str(site_packages() / (entry.split(".")[0]))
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
    roster_path = directory / f"{name}.transform_roster.json"
    if roster_path.exists():
        roster = json.loads(roster_path.read_text())
        record["surfaces"] = roster.get("leaf_surfaces")
        record["roster_counts"] = roster.get("counts")
    pygraph_path = directory / f"{name}.pygraph.json"
    if pygraph_path.exists():
        pygraph = json.loads(pygraph_path.read_text())
        record["nodes"] = len(pygraph.get("nodes", []))
        record["type_conflicts"] = len(pygraph.get("type_conflicts", []))
    paired_path = directory / f"{name}.paired.json"
    if paired_path.exists():
        paired = json.loads(paired_path.read_text())
        fanout = paired.get("local_fanout", [])
        typed = sum(1 for r in fanout if r.get("ty") not in (None, "T_Any"))
        record["locals"] = len(fanout)
        record["typed_locals_fraction"] = round(typed / len(fanout), 3) if fanout else None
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
        for suite, entries in suites.items():
            print(f"{suite}: {len(entries)} forward-bearing classes")
        return
    seed = arguments.seed if arguments.seed is not None else int.from_bytes(os.urandom(4), "big")
    rng = random.Random(seed)
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"rounds": []}
    used = {(r["suite"], r["entry"]) for round_ in ledger["rounds"] for r in round_["samples"]}

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    chosen = []
    for suite, entries in suites.items():
        if arguments.suites and suite not in arguments.suites:
            continue
        fresh = [e for e in entries if (suite, e) not in used]
        rng.shuffle(fresh)
        chosen += [(suite, e) for e in fresh[: arguments.per_suite]]

    results = []
    for suite, entry in chosen:
        print(f"[{suite}] {entry}", flush=True)
        record = pipeline(entry, suite, OUT_ROOT)
        results.append(record)
        state = " ".join(f"{k}:{'ok' if v['ok'] else 'FAIL'}" for k, v in record["stages"].items())
        print(f"  {state}  nodes={record.get('nodes')} conflicts={record.get('type_conflicts')} typed={record.get('typed_locals_fraction')}", flush=True)

    ledger_append("rounds", {
        "unix": int(time.time()),
        "seed": seed,
        "samples": [{"suite": s, "entry": e} for s, e in chosen],
        "results": results,
    })
    print(f"round recorded (seed {seed}); ledger now excludes {len(used) + len(chosen)} entries")


if __name__ == "__main__":
    main()
