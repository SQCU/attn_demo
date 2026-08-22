"""Replay one eval route mode N times in-process and bisect shared-state drift.

Runs evaluate_checkpoint_envelope repeatedly with a FIXED rng_counter under a
shared runtime (the evaluator's own cross-draw cache), checksumming every
tensor reachable from the shared `prepared` batch and `references` slabs
between invocations.  Identical inputs => any metric drift is order-dependent
in-process corruption, and the drifted checksums name the poisoned buffers.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from codec.sit_sparse_multilod_checkpoint_evaluation import (  # noqa: E402
    evaluate_checkpoint_envelope,
)


def _tensor_signature(value: torch.Tensor) -> tuple:
    with torch.no_grad():
        as_float = value.detach().float()
        return (
            tuple(value.shape),
            str(value.dtype),
            float(as_float.sum().item()),
            float(as_float.abs().sum().item()),
            int(value.count_nonzero().item()) if value.numel() else 0,
        )


def _walk(value: object, prefix: str, out: dict) -> None:
    if isinstance(value, torch.Tensor):
        out[prefix] = _tensor_signature(value)
    elif hasattr(value, "_fields"):
        for name in value._fields:
            _walk(getattr(value, name), f"{prefix}.{name}", out)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _walk(item, f"{prefix}[{index}]", out)
    elif isinstance(value, dict):
        for key, item in value.items():
            _walk(item, f"{prefix}[{key!r}]", out)


def _snapshot(shared: dict) -> dict:
    out: dict = {}
    for name in ("prepared", "references", "staged"):
        if name in shared:
            _walk(shared[name], name, out)
    model = shared.get("model")
    if model is not None:
        for name, buffer in model.named_buffers():
            out[f"model.buffer.{name}"] = _tensor_signature(buffer)
        for name, parameter in model.named_parameters():
            out[f"model.parameter.{name}"] = _tensor_signature(parameter)
    return out


def _find_scalar(node: object, key: str) -> list:
    found = []
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key and isinstance(value, (int, float)):
                found.append(value)
            found.extend(_find_scalar(value, key))
    elif isinstance(node, list):
        for item in node:
            found.extend(_find_scalar(item, key))
    return found


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--route-mode", default="public")
    parser.add_argument("--invocations", type=int, default=4)
    parser.add_argument("--rng-counter", type=int, default=0)
    parser.add_argument(
        "--vary-rng", action="store_true",
        help="use rng_counter=i per invocation instead of a fixed one",
    )
    parser.add_argument(
        "--fresh-runtime", action="store_true",
        help="rebuild the entire shared runtime (model, data) per invocation",
    )
    arguments = parser.parse_args()

    envelope = torch.load(
        arguments.checkpoint, map_location="cpu", weights_only=False
    )
    shared: dict = {}
    previous = None
    for invocation in range(arguments.invocations):
        if arguments.fresh_runtime:
            shared = {}
            previous = None
        counter = (
            invocation if arguments.vary_rng else arguments.rng_counter
        )
        output = evaluate_checkpoint_envelope(
            arguments.checkpoint,
            envelope,
            device_name=arguments.device,
            evaluation_profile=arguments.profile,
            route_mode=arguments.route_mode,
            rng_counter=counter,
            rng_seed=0x51A7E,
            output_suffix=f"replay{invocation}",
            _shared_runtime=shared,
        )
        report = json.load(open(output))
        correlations = _find_scalar(
            report.get("image_statistics_by_complete_content_scales", report),
            "spatial_correlation",
        )
        ratios = _find_scalar(report.get("routing", {}), "decoded_to_target_row_ratio")
        print(
            f"REPLAY invocation={invocation} rng_counter={counter} "
            f"corr={correlations[-1] if correlations else None} "
            f"row_ratio={ratios[-1] if ratios else None} "
            f"output={output}",
            flush=True,
        )
        current = _snapshot(shared)
        if previous is not None:
            drifted = [
                name for name, signature in current.items()
                if previous.get(name) != signature
            ]
            fresh = [name for name in current if name not in previous]
            print(
                f"REPLAY drift after invocation {invocation}: "
                f"{len(drifted)} drifted, {len(fresh)} new",
                flush=True,
            )
            for name in drifted:
                print(
                    f"  DRIFT {name}: {previous[name]} -> {current[name]}",
                    flush=True,
                )
        previous = current


if __name__ == "__main__":
    main()
