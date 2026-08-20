"""Replay captured merge-site operands through paired and merged launches.

For every fusion-annotated wrapper function whose operands
``tools/capture_triton_launches.py`` captured, this replays the paired
(original) implementation and its ``_merged`` counterpart on the same
operands, on the accelerator, and reports:

* equality of every returned tensor and every tensor argument the call
  mutated (workspace arenas, counters), as max |difference|;
* for differentiable sites, equality of input gradients under one fixed
  random output gradient;
* eager and CUDA-graph replay microseconds for both, per captured call.

``MERGE_SITES`` derives from the capture roster: each capture target maps
to its ``_merged`` counterpart.  A site whose merged callable does not
exist yet is reported as ``pending``; a site whose module fails to import
is reported as ``import_failed`` with the error in ``resolve_error`` — a
broken module never masquerades as planned work.
"""

from __future__ import annotations

from argparse import ArgumentParser
import importlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capture_triton_launches import (  # noqa: E402
    ARGS_PT,
    CAPTURE_TARGETS,
    DEFAULT_CAPTURE_DIR,
    LAUNCH_CAPTURE_JSON,
)
from direct_style import attempt, write_json_atomic  # noqa: E402


# The merge-site roster derives from the capture authority: every merged
# callable is the target suffixed "_merged", so adding a capture target no
# longer requires a lockstep edit here.
MERGE_SITES = {target: f"{target}_merged" for target in CAPTURE_TARGETS}


def resolve(path: str):
    """Resolve ``module:attr.path`` to ``(callable, error)``.

    ``(fn, None)`` when found; ``(None, None)`` when the module imports
    but the attribute does not exist yet (the ``pending`` state: a merged
    callable not written yet); ``(None, error)`` when the module itself
    fails to import — the error channel is part of the return value so a
    broken module is reported as ``import_failed``, never as ``pending``.
    """

    module_name, _, attribute = path.partition(":")
    module, error = attempt(importlib.import_module, module_name)
    if error is not None:
        return None, error
    owner = module
    for part in attribute.split("."):
        owner = getattr(owner, part, None)
        if owner is None:
            return None, None
    return owner, None


def to_device(value, device, want_grad: bool):
    """Copy a captured value tree to ``device``, marking grad leaves.

    Returns the moved tree; the ``requires_grad`` flag set here is the
    ground truth callers filter on afterward (``tensors_in`` + flag), so
    no accumulator list rides along. NamedTuple fields propagate
    ``want_grad=False``, keeping the flag filter exact.
    """

    if isinstance(value, torch.Tensor):
        tensor = value.to(device, copy=True)
        if want_grad and tensor.is_floating_point():
            tensor.requires_grad_(True)
        return tensor
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(to_device(v, device, False) for v in value))
    if isinstance(value, (tuple, list)):
        return type(value)(to_device(v, device, want_grad) for v in value)
    if isinstance(value, dict):
        return {k: to_device(v, device, want_grad) for k, v in value.items()}
    return value


def tensors_in(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return [t for v in value for t in tensors_in(v)]
    if isinstance(value, dict):
        return [t for v in value.values() for t in tensors_in(v)]
    return []


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        return float("inf")
    if a.dtype.is_floating_point or b.dtype.is_floating_point:
        return (a.float() - b.float()).abs().max().item() if a.numel() else 0.0
    return (a.to(torch.int64) - b.to(torch.int64)).abs().max().item() if a.numel() else 0.0


def run_once(function, sample, device, *, backward: bool):
    args = to_device(sample["args"], device, backward)
    kwargs = to_device(sample["kwargs"], device, backward)
    tensors = tensors_in(args) + tensors_in(kwargs)
    grad_leaves = [t for t in tensors if t.requires_grad]
    before = [t for t in tensors if not t.requires_grad]
    result = function(*args, **kwargs)
    outputs = tensors_in(result)
    grads: list[torch.Tensor] = []
    if backward and outputs and any(o.requires_grad for o in outputs):
        generator = torch.Generator(device=device)
        generator.manual_seed(1)
        total = sum(
            (o * torch.randn(o.shape, device=device, generator=generator, dtype=o.dtype)).sum()
            for o in outputs if o.requires_grad
        )
        total.backward()
        grads = [leaf.grad if leaf.grad is not None else torch.zeros_like(leaf) for leaf in grad_leaves]
    torch.cuda.synchronize()
    return {"outputs": [o.detach() for o in outputs], "mutated": [t.detach().clone() for t in before], "grads": grads}


def time_call(function, sample, device, iterations: int) -> dict:
    args = to_device(sample["args"], device, False)
    kwargs = to_device(sample["kwargs"], device, False)
    for _ in range(5):
        function(*args, **kwargs)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        function(*args, **kwargs)
    end.record()
    torch.cuda.synchronize()
    eager = start.elapsed_time(end) * 1000.0 / iterations

    def capture_graph():
        # Side-stream warmup is part of the CUDA-graph capture ritual.
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(2):
                function(*args, **kwargs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            function(*args, **kwargs)
        return graph

    # capture may be refused for autograd paths — that alone is "uncapturable";
    # a failure in the timed replays is its own labeled error, never conflated.
    graph, capture_error = attempt(capture_graph)
    if capture_error is not None:
        return {"eager_us": eager, "graph_us": f"uncapturable: {capture_error}"}

    def timed_replays():
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        start.record()
        for _ in range(iterations):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000.0 / iterations

    graph_us, timing_error = attempt(timed_replays)
    if timing_error is not None:
        return {"eager_us": eager, "graph_us": f"graph_timing_error: {timing_error}"}
    return {"eager_us": eager, "graph_us": graph_us}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--out", type=Path, default=None)
    arguments = parser.parse_args()
    device = torch.device("cuda")
    captured = torch.load(arguments.capture_dir / ARGS_PT, weights_only=False)
    capture_report = json.loads((arguments.capture_dir / LAUNCH_CAPTURE_JSON).read_text())
    report = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__, "sites": {}}
    for target, merged_path in MERGE_SITES.items():
        paired, paired_error = resolve(target)
        merged, merged_error = resolve(merged_path)
        resolve_error = paired_error or merged_error
        samples = captured.get(target, [])
        site = {
            "merged": merged_path,
            "calls_per_capture": capture_report["targets"].get(target, {}).get("calls"),
            "capture_median_us": capture_report["targets"].get(target, {}).get("median_us"),
            "samples": len(samples),
            "status": "import_failed" if resolve_error is not None
            else ("pending" if merged is None else ("no_samples" if not samples else "proved")),
            "resolve_error": resolve_error,
            "replays": [],
        }
        if paired is not None and merged is not None and samples:
            backward = "scatter" in target or "hidden" in target or "publish" in target
            for index, sample in enumerate(samples):
                a = run_once(paired, sample, device, backward=backward)
                b = run_once(merged, sample, device, backward=backward)
                diffs = {
                    "outputs": [max_diff(x, y) for x, y in zip(a["outputs"], b["outputs"])],
                    "mutated": [max_diff(x, y) for x, y in zip(a["mutated"], b["mutated"])],
                    "grads": [max_diff(x, y) for x, y in zip(a["grads"], b["grads"])],
                }
                worst = max([0.0, *diffs["outputs"], *diffs["mutated"], *diffs["grads"]])
                timing = {
                    "paired": time_call(paired, sample, device, arguments.iterations),
                    "merged": time_call(merged, sample, device, arguments.iterations),
                }
                site["replays"].append({"sample": index, "max_abs_diff": worst, "diffs": diffs, "timing": timing})
                if worst > 0:
                    site["status"] = "mismatch"
        report["sites"][target] = site
        label = target.split(":")[-1]
        print(f"{label}: {site['status']} calls/capture={site['calls_per_capture']} capture_median_us={site['capture_median_us']}")
        for replay in site["replays"]:
            t = replay["timing"]
            print(
                f"   sample {replay['sample']}: max|d|={replay['max_abs_diff']:.3g}  eager {t['paired']['eager_us']:.1f} -> {t['merged']['eager_us']:.1f} us"
                f"  graph {t['paired']['graph_us']} -> {t['merged']['graph_us']}"
            )
    if arguments.out is not None:
        write_json_atomic(arguments.out, report)
        print(f"wrote {arguments.out}")


if __name__ == "__main__":
    main()
