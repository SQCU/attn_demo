#!/usr/bin/env python3
"""Benchmark learned sparse expert FFN against the current dense FFN.

This reports theoretical active MACs separately from the MACs actually issued
by the capacity-padded batched GEMMs.  The wall-clock result is authoritative:
sorting and dispatch can make a pure-PyTorch sparse implementation slower even
when its matrix arithmetic is much smaller.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dnn.modules.sparse_ffn import LearnedSparseExpertFFN  # noqa: E402


class DenseFFN(torch.nn.Module):
    def __init__(self, model: int, hidden: int):
        super().__init__()
        self.up = torch.nn.Linear(model, hidden, bias=False)
        self.down = torch.nn.Linear(hidden, model, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.down(torch.nn.functional.silu(self.up(values)))


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _measure(
    function,
    *,
    warmup: int,
    iterations: int,
    samples: int,
    device: torch.device,
) -> dict[str, float]:
    for _ in range(warmup):
        function()
    _synchronize(device)

    observations = []
    for _ in range(samples):
        started = time.perf_counter()
        for _ in range(iterations):
            function()
        _synchronize(device)
        observations.append((time.perf_counter() - started) / iterations)
    median = statistics.median(observations)
    return {
        "latency_ms": median * 1_000.0,
        "minimum_latency_ms": min(observations) * 1_000.0,
        "maximum_latency_ms": max(observations) * 1_000.0,
    }


def _rates(
    result: dict[str, float],
    *,
    batch: int,
    tokens: int,
) -> dict[str, float]:
    seconds = result["latency_ms"] / 1_000.0
    return {
        **result,
        "images_per_second": batch / seconds,
        "tokens_per_second": tokens / seconds,
    }


def _benchmark_inference(
    module: torch.nn.Module,
    values: torch.Tensor,
    *,
    warmup: int,
    iterations: int,
    samples: int,
    device: torch.device,
) -> dict[str, float]:
    module.eval()

    def step() -> None:
        with torch.inference_mode():
            module(values)

    return _measure(
        step,
        warmup=warmup,
        iterations=iterations,
        samples=samples,
        device=device,
    )


def _benchmark_training(
    module: torch.nn.Module,
    values: torch.Tensor,
    *,
    warmup: int,
    iterations: int,
    samples: int,
    device: torch.device,
) -> dict[str, float]:
    module.train()
    training_values = values.detach().requires_grad_(True)

    def step() -> None:
        module.zero_grad(set_to_none=True)
        training_values.grad = None
        output = module(training_values)
        output.square().mean().backward()

    return _measure(
        step,
        warmup=warmup,
        iterations=iterations,
        samples=samples,
        device=device,
    )


def _conclusion(
    dense: dict[str, float],
    sparse: dict[str, float],
    *,
    mode: str,
) -> dict[str, float | str]:
    speedup = dense["latency_ms"] / sparse["latency_ms"]
    if speedup >= 1.0:
        statement = (
            f"Pure-PyTorch sparse dispatch is {speedup:.3f}x faster than "
            f"dense in measured {mode} wallclock on this device."
        )
    else:
        statement = (
            f"Pure-PyTorch sparse dispatch is {1.0 / speedup:.3f}x slower "
            f"than dense in measured {mode} wallclock on this device. "
            "Do not integrate it as a throughput optimization here without "
            "a fused grouped-GEMM/dispatch kernel."
        )
    return {
        "dense_over_sparse_speedup": speedup,
        "statement": statement,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tokens-per-image", type=int, default=727)
    parser.add_argument("--model", type=int, default=512)
    parser.add_argument("--dense-hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--rank", type=int, default=256)
    # Top-1 is the measured throughput-oriented operating point.  The module
    # uses an STE specifically so this choice does not freeze the router.
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--capacity",
        type=int,
        default=0,
        help="routes/expert; zero derives it from --capacity-factor",
    )
    parser.add_argument("--capacity-factor", type=float, default=1.25)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--mode",
        choices=("inference", "training", "both"),
        default="both",
    )
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    for name in (
        "batch",
        "tokens_per_image",
        "model",
        "dense_hidden",
        "experts",
        "rank",
        "top_k",
        "iterations",
        "samples",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.capacity < 0:
        raise ValueError("--capacity cannot be negative")
    if args.warmup < 0:
        raise ValueError("--warmup cannot be negative")

    device = _device(args.device)
    dtype = _dtype(args.dtype)
    total_tokens = args.batch * args.tokens_per_image
    sparse = LearnedSparseExpertFFN(
        model=args.model,
        experts=args.experts,
        rank=args.rank,
        top_k=args.top_k,
        capacity=args.capacity or None,
        capacity_factor=args.capacity_factor,
    ).to(device=device, dtype=dtype)
    dense = DenseFFN(args.model, args.dense_hidden).to(
        device=device,
        dtype=dtype,
    )
    values = torch.randn(
        args.batch,
        args.tokens_per_image,
        args.model,
        device=device,
        dtype=dtype,
    )

    measured_sparse = sparse
    measured_dense = dense
    if args.compile:
        measured_sparse = torch.compile(sparse)
        measured_dense = torch.compile(dense)

    result: dict[str, object] = {
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else device.type
        ),
        "dtype": str(dtype),
        "batch": args.batch,
        "tokens_per_image": args.tokens_per_image,
        "total_tokens": total_tokens,
        "compiled": args.compile,
        "cost": sparse.cost_report(
            tokens=total_tokens,
            dense_hidden=args.dense_hidden,
        ),
    }

    modes = (
        ("inference", "training")
        if args.mode == "both"
        else (args.mode,)
    )
    for mode in modes:
        benchmark = (
            _benchmark_inference
            if mode == "inference"
            else _benchmark_training
        )
        dense_result = _rates(
            benchmark(
                measured_dense,
                values,
                warmup=args.warmup,
                iterations=args.iterations,
                samples=args.samples,
                device=device,
            ),
            batch=args.batch,
            tokens=total_tokens,
        )
        sparse_result = _rates(
            benchmark(
                measured_sparse,
                values,
                warmup=args.warmup,
                iterations=args.iterations,
                samples=args.samples,
                device=device,
            ),
            batch=args.batch,
            tokens=total_tokens,
        )
        result[mode] = {
            "dense": dense_result,
            "sparse": sparse_result,
            "comparison": _conclusion(
                dense_result,
                sparse_result,
                mode=mode,
            ),
        }

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
