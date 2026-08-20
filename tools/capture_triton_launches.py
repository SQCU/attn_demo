"""Capture Triton launches and merge-site call operands from one real run.

The proving path for kernel-fusion atomics.  Runs the sparse SIT trainer on
its literal configured workload for a few seconds with two hooks installed:

1. ``triton.runtime.jit.JITFunction.run`` — every Triton launch is counted
   and timed (CUDA event pair) under its kernel name and the Python call site
   that launched it, so each annotated site gets its dynamic multiplicity and
   microseconds per training step.
2. The wrapper-level Python functions listed in ``CAPTURE_TARGETS`` (the
   sites the fusion-annotation pass named) — the first ``--samples`` calls of
   each have their arguments cloned to host memory (tensors, NamedTuples of
   tensors, scalars) so ``tools/prove_launch_merges.py`` can replay the paired
   and merged implementations on real operands.

Both hooks are context managers (patch on enter, restore in ``finally`` —
the ``inductor_counterfactual.capture`` shape), so the patch is scoped and
repeated entry cannot leave a target double-wrapped.

Outputs ``<out-dir>/launch_capture.json`` and ``<out-dir>/args.pt``.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager
import functools
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from direct_style import error_string, write_json_atomic  # noqa: E402


# The capture-target roster: the one spelling of the merge-site wrapper
# functions. prove_launch_merges imports this and derives each merged
# counterpart as f"{target}_merged".
CAPTURE_TARGETS = (
    "src.dnn.modules.counted_coefficient_operands_triton:prepare_counted_coefficient_projection_operands",
    "src.dnn.modules.counted_coefficient_operands_triton:scatter_counted_projected_rows",
    "src.dnn.modules.counted_coefficient_outputs_triton:prepare_counted_decoder_hidden_operands",
    "src.dnn.modules.counted_coefficient_outputs_triton:publish_counted_decoder_values",
)

# The capture handoff artifacts; prove_launch_merges imports these instead
# of re-spelling the filenames and default directory.
LAUNCH_CAPTURE_JSON = "launch_capture.json"
ARGS_PT = "args.pt"
DEFAULT_CAPTURE_DIR = ROOT / "runs" / "launch_capture"


def clone_value(value):
    """Clone tensors (to CPU), NamedTuples/tuples/lists/dicts of them, and scalars."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(clone_value(v) for v in value))
    if isinstance(value, (tuple, list)):
        return type(value)(clone_value(v) for v in value)
    if isinstance(value, dict):
        return {k: clone_value(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype, torch.device)):
        return value
    return {"__unclonable__": type(value).__name__}


class LaunchRecorder:
    def __init__(self, timing_limit: int, project_root: Path) -> None:
        self.counts: Counter = Counter()
        self.site_counts: Counter = Counter()
        self.events: list[tuple[str, str, torch.cuda.Event, torch.cuda.Event]] = []
        self.timing_limit = timing_limit
        self.project_root = str(project_root)
        self.grids: dict[str, list] = {}

    def caller_site(self) -> str:
        for frame in inspect.stack()[2:12]:
            filename = frame.filename
            if "/triton/" in filename or filename.endswith("capture_triton_launches.py"):
                continue
            rel = filename.replace(self.project_root + "/", "")
            return f"{rel}:{frame.lineno}"
        return "?"

    def record(self, name: str, grid, run):
        site = self.caller_site()
        self.counts[name] += 1
        self.site_counts[(name, site)] += 1
        if name not in self.grids:
            self.grids[name] = list(grid) if isinstance(grid, (tuple, list)) else [grid]
        if len(self.events) < self.timing_limit:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = run()
            end.record()
            self.events.append((name, site, start, end))
            return result
        return run()

    def summary(self) -> dict:
        torch.cuda.synchronize()
        by_kernel: dict[str, list[float]] = defaultdict(list)
        by_site: dict[str, list[float]] = defaultdict(list)
        for name, site, start, end in self.events:
            us = start.elapsed_time(end) * 1000.0
            by_kernel[name].append(us)
            by_site[f"{name} @ {site}"].append(us)

        def stats(values: list[float]) -> dict:
            values = sorted(values)
            return {
                "timed": len(values),
                "mean_us": sum(values) / len(values),
                "median_us": values[len(values) // 2],
                "min_us": values[0],
                "max_us": values[-1],
                "sum_us": sum(values),
            }

        return {
            "launch_counts": dict(self.counts.most_common()),
            "site_counts": {f"{name} @ {site}": count for (name, site), count in self.site_counts.most_common()},
            "grids": self.grids,
            "kernel_timing": {name: stats(values) for name, values in by_kernel.items()},
            "site_timing": {site: stats(values) for site, values in by_site.items()},
            "timed_launches": len(self.events),
        }


@contextmanager
def triton_hook(recorder: LaunchRecorder):
    """Count and time every Triton launch into ``recorder`` within the scope.

    Patch on enter, restore in ``finally`` (the house context-manager
    shape): the exactly-once install contract is structural — nested or
    repeated use cannot leave ``JITFunction.run`` double-wrapped after the
    scope closes.
    """

    from triton.runtime.jit import JITFunction

    original = JITFunction.run

    @functools.wraps(original)
    def run(self, *args, grid, warmup, **kwargs):
        if warmup:
            return original(self, *args, grid=grid, warmup=warmup, **kwargs)
        return recorder.record(self.fn.__name__, grid, lambda: original(self, *args, grid=grid, warmup=warmup, **kwargs))

    JITFunction.run = run
    try:
        yield recorder
    finally:
        JITFunction.run = original


class TargetRecorder:
    def __init__(self, samples: int) -> None:
        self.samples = samples
        self.calls: Counter = Counter()
        self.captured: dict[str, list[dict]] = defaultdict(list)
        self.durations: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)

    def wrap(self, target: str, function):
        recorder = self

        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            recorder.calls[target] += 1
            if len(recorder.captured[target]) < recorder.samples:
                recorder.captured[target].append({"args": clone_value(list(args)), "kwargs": clone_value(kwargs)})
            if len(recorder.durations[target]) < 2000:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                result = function(*args, **kwargs)
                end.record()
                recorder.durations[target].append((start, end))
                return result
            return function(*args, **kwargs)

        return wrapped

    def summary(self) -> dict:
        torch.cuda.synchronize()
        out = {}
        for target, count in self.calls.items():
            times = sorted(s.elapsed_time(e) * 1000.0 for s, e in self.durations[target])
            out[target] = {
                "calls": count,
                "captured_samples": len(self.captured[target]),
                "timed": len(times),
                "median_us": times[len(times) // 2] if times else None,
                "mean_us": sum(times) / len(times) if times else None,
                "sum_us": sum(times),
            }
        return out


@contextmanager
def target_hooks(recorder: TargetRecorder, targets):
    """Wrap every ``module:attr`` target with ``recorder`` within the scope.

    Rebinds the attribute on its owner and on every module that imported
    the name directly; each rebind is recorded and undone in ``finally``,
    so re-entry cannot double-wrap and the patch never outlives the scope.
    """

    installed: list[tuple[object, str, object]] = []
    for target in targets:
        module_name, _, attribute = target.partition(":")
        module = importlib.import_module(module_name)
        owner = module
        parts = attribute.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        function = getattr(owner, parts[-1])
        wrapped = recorder.wrap(target, function)
        setattr(owner, parts[-1], wrapped)
        installed.append((owner, parts[-1], function))
        # Callers that imported the name directly need the module rebound too:
        # every in-repo caller imports through the module at call time except
        # `from x import f` users, which are patched by name below.
        for other in list(sys.modules.values()):
            if other is None or other is module:
                continue
            if getattr(other, parts[-1], None) is function:
                setattr(other, parts[-1], wrapped)
                installed.append((other, parts[-1], function))
    try:
        yield recorder
    finally:
        for namespace, attribute_name, original in reversed(installed):
            setattr(namespace, attribute_name, original)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    parser.add_argument("--samples", type=int, default=2, help="calls per target whose operands are cloned")
    parser.add_argument("--timing-limit", type=int, default=200000)
    arguments = parser.parse_args()
    arguments.out_dir.mkdir(parents=True, exist_ok=True)

    launch_recorder = LaunchRecorder(arguments.timing_limit, ROOT)
    target_recorder = TargetRecorder(arguments.samples)
    with triton_hook(launch_recorder), target_hooks(target_recorder, CAPTURE_TARGETS):
        from train_sit_sparse_multilod import train  # noqa: E402  (after hooks)

        started = time.perf_counter()
        status = "ok"
        error = None
        error_traceback_tail = None
        try:
            train(
                arguments.configuration,
                fold_index=None,
                resume_path=None,
                deployment_path=None,
                island_name=None,
            )
        except SystemExit as exit_:  # the trainer may exit deliberately
            status = f"SystemExit({exit_.code})"
        except Exception as exception:  # keep the capture even when the run dies late
            import traceback as _traceback

            status = "exception"
            error = error_string(exception)
            # Crash artifacts need the stack, not just the ledger-row format
            # (review finding: localization provenance was lost).
            error_traceback_tail = _traceback.format_exc()[-2000:]
        elapsed = time.perf_counter() - started
        torch.cuda.synchronize()

    steps = None
    telemetry = ROOT / "runs" / "sit_sparse_multilod_launch_capture_6s" / "training.jsonl"
    if telemetry.exists():
        steps = sum(1 for _ in telemetry.open())

    report = {
        "configuration": str(arguments.configuration),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "status": status,
        "error": error,
        "error_traceback_tail": error_traceback_tail,
        "elapsed_seconds": elapsed,
        "telemetry_rows": steps,
        "launches": launch_recorder.summary(),
        "targets": target_recorder.summary(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    write_json_atomic(arguments.out_dir / LAUNCH_CAPTURE_JSON, report)
    torch.save(dict(target_recorder.captured), arguments.out_dir / ARGS_PT)
    print(json.dumps({k: v for k, v in report.items() if k not in ("launches", "targets")}, indent=1))
    print("targets:", json.dumps(report["targets"], indent=1))
    launches = report["launches"]
    print("top kernels by total us:")
    for name, stats in sorted(launches["kernel_timing"].items(), key=lambda kv: -kv[1]["sum_us"])[:25]:
        print(f"  {launches['launch_counts'][name]:7d}x  {stats['median_us']:9.1f} us med  {stats['sum_us'] / 1000:9.1f} ms total  {name}")


if __name__ == "__main__":
    main()
