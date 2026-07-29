#!/usr/bin/env python3
"""Benchmark the factorized Codex III / Intercode IV hot kernels.

The benchmark never materializes the public vocabulary matrix.  It measures
one-token sparse row lookup, routing, and the bounded continuous VQ boundary
at a configurable batch/rate.  The two ``legacy_*`` cases retain the redundant
per-slot gathers and repeated evaluation QR so an invocation reports local,
hardware-specific speedups instead of an unqualified FLOP estimate.
"""

import argparse
import contextlib
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codec.intercode_iv import IntercodeIV                              # noqa: E402
from codec.vocab_codex_iii import (                                     # noqa: E402
    CodexIIITokenizer,
    CodexIIIVocabulary,
)


def _legacy_tokenizer_forward(
    tokenizer: CodexIIITokenizer,
    vectors: torch.Tensor,
    *,
    force_uncached_tables: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute the redundant pre-optimization routing/readback path."""
    if force_uncached_tables:
        tokenizer.vocabulary._inference_component_table_cache = None
    weights = tokenizer._metric(vectors, None)
    tables = tokenizer.vocabulary.component_tables()
    residual = vectors
    routed_sum = torch.zeros_like(vectors)
    coordinates = []

    for slot in range(tokenizer.components_per_token):
        table = tables[slot]
        squared_metric = weights.square()
        distance_score = (
            2.0
            * torch.einsum(
                "...d,kd->...k",
                residual * squared_metric,
                table,
            )
            - torch.einsum(
                "...d,kd->...k",
                squared_metric,
                table.square(),
            )
        )
        normalized = residual / residual.float().pow(2).mean(
            dim=-1,
            keepdim=True,
        ).add(tokenizer.eps).sqrt().to(residual.dtype)
        policy = torch.einsum(
            "...d,dk->...k",
            normalized,
            tokenizer.router_weight[slot].to(normalized.dtype),
        )
        policy = policy + tokenizer.router_bias[slot].to(policy.dtype)
        scores = (
            distance_score
            + tokenizer.router_strength * torch.tanh(policy)
        )
        index = scores.argmax(dim=-1)
        hard = torch.nn.functional.embedding(index, table)
        if tokenizer.training and torch.is_grad_enabled():
            probabilities = torch.nn.functional.softmax(
                scores / tokenizer.temperature,
                dim=-1,
            )
            soft = torch.einsum(
                "...k,kd->...d",
                probabilities,
                table,
            )
            selected = hard + soft - soft.detach()
        else:
            selected = hard
        coordinates.append(index)
        routed_sum = routed_sum + selected
        residual = residual - selected

    coordinates = torch.stack(coordinates, dim=-1)
    token_ids = tokenizer.vocabulary.row_ids(coordinates)
    if force_uncached_tables:
        tokenizer.vocabulary._inference_component_table_cache = None
    hard_tables = tokenizer.vocabulary.component_tables()
    hard_coordinates = tokenizer.vocabulary.row_components(token_ids)
    hard_slices = torch.stack(
        [
            torch.nn.functional.embedding(
                hard_coordinates[..., slot],
                hard_tables[slot],
            )
            for slot in range(tokenizer.components_per_token)
        ],
        dim=-2,
    )
    return routed_sum, hard_slices.sum(dim=-2)


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure(
    function,
    *,
    iterations: int,
    samples: int,
    warmup: int,
    device: torch.device,
    inference: bool,
) -> dict[str, float]:
    context = torch.inference_mode if inference else contextlib.nullcontext
    with context():
        for _ in range(warmup):
            function()
        _synchronize(device)

        elapsed = []
        for _ in range(samples):
            start = time.perf_counter()
            for _ in range(iterations):
                function()
            _synchronize(device)
            elapsed.append((time.perf_counter() - start) / iterations)

    median = statistics.median(elapsed)
    return {
        "latency_ms": 1_000.0 * median,
        "minimum_latency_ms": 1_000.0 * min(elapsed),
        "maximum_latency_ms": 1_000.0 * max(elapsed),
    }


def _rate(
    result: dict[str, float],
    *,
    vectors: int,
    images: int,
) -> dict[str, float]:
    latency = result["latency_ms"] / 1_000.0
    return {
        **result,
        "vectors_per_second": vectors / latency,
        "images_per_second": images / latency,
        "batches_per_second": 1.0 / latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=4)
    # The checked-in XL experiment's full-rate path is the default so the
    # report directly answers the 1,000 images/s/GPU target.  Lower-rate
    # prefixes remain selectable with --tokens.
    parser.add_argument("--tokens", type=int, default=727)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--components", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    for name in (
        "batch",
        "tokens",
        "dimension",
        "components",
        "iterations",
        "samples",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name} must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup cannot be negative")
    if args.dimension % 2:
        raise ValueError("--dimension must be even for Intercode IV")

    device = _device(args.device)
    amplitudes = torch.tensor(
        [-1.0, -0.25, 0.25, 1.0],
        device=device,
    )
    vocabulary = CodexIIIVocabulary(
        dimension=args.dimension,
        max_components=args.components,
        amplitudes=amplitudes,
        maximum_amplitude=2.0,
    ).to(device)
    tokenizer = CodexIIITokenizer(
        vocabulary,
        temperature=0.4,
        router_strength=0.5,
    ).to(device)
    intercode = IntercodeIV(
        args.dimension,
        maximum_tokens=args.tokens,
        components=args.components,
    ).to(device)

    vectors_per_batch = args.batch * args.tokens
    ids = torch.randint(
        vocabulary.vocabulary_size,
        (args.batch, args.tokens),
        dtype=torch.int64,
        device=device,
    )
    vectors = torch.randn(
        args.batch,
        args.tokens,
        args.dimension,
        device=device,
    )

    vocabulary.eval()
    tokenizer.eval()
    intercode.eval()

    def embedding_slices():
        return vocabulary.embedding_slices(ids)

    def legacy_slot_gathers():
        coordinates = vocabulary.row_components(ids)
        tables = vocabulary.component_tables()
        return torch.stack(
            [
                torch.nn.functional.embedding(
                    coordinates[..., slot],
                    tables[slot],
                )
                for slot in range(vocabulary.max_components)
            ],
            dim=-2,
        )

    def tokenizer_inference():
        return tokenizer(vectors)

    def legacy_tokenizer_inference():
        return _legacy_tokenizer_forward(
            tokenizer,
            vectors,
            force_uncached_tables=True,
        )

    def intercode_round_trip():
        context = intercode.context(vectors)
        return intercode.decode(
            intercode.encode(vectors, context=context),
            project=False,
            context=context,
        )

    def legacy_repeated_qr_round_trip():
        intercode._inference_axis_frame_cache = None
        intercode._inference_axis_scale_cache = None
        bounded = intercode.encode(vectors)
        intercode._inference_axis_frame_cache = None
        intercode._inference_axis_scale_cache = None
        return intercode.decode(bounded, project=False)

    common = {
        "iterations": args.iterations,
        "samples": args.samples,
        "warmup": args.warmup,
        "device": device,
        "inference": True,
    }
    cases = {
        "embedding_slices": _rate(
            _measure(embedding_slices, **common),
            vectors=vectors_per_batch,
            images=args.batch,
        ),
        "legacy_per_slot_embedding_slices": _rate(
            _measure(legacy_slot_gathers, **common),
            vectors=vectors_per_batch,
            images=args.batch,
        ),
        "tokenizer_inference": _rate(
            _measure(tokenizer_inference, **common),
            vectors=vectors_per_batch,
            images=args.batch,
        ),
        "legacy_tokenizer_redundant_readback": _rate(
            _measure(legacy_tokenizer_inference, **common),
            vectors=vectors_per_batch,
            images=args.batch,
        ),
        "intercode_inference_round_trip": _rate(
            _measure(intercode_round_trip, **common),
            vectors=vectors_per_batch,
            images=args.batch,
        ),
        "legacy_repeated_qr_round_trip": _rate(
            _measure(legacy_repeated_qr_round_trip, **common),
            vectors=vectors_per_batch,
            images=args.batch,
        ),
    }

    tokenizer.train()
    train_vectors = vectors.detach().clone().requires_grad_(True)

    def tokenizer_forward_backward():
        tokenizer.zero_grad(set_to_none=True)
        train_vectors.grad = None
        result = tokenizer(train_vectors)
        (
            result.passthrough.square().mean()
            + 0.1 * result.codebook_residual.square().mean()
        ).backward()

    train_measurement = _measure(
        tokenizer_forward_backward,
        iterations=args.iterations,
        samples=args.samples,
        warmup=args.warmup,
        device=device,
        inference=False,
    )
    cases["tokenizer_forward_backward"] = _rate(
        train_measurement,
        vectors=vectors_per_batch,
        images=args.batch,
    )

    def legacy_tokenizer_forward_backward():
        tokenizer.zero_grad(set_to_none=True)
        train_vectors.grad = None
        passthrough, quantized = _legacy_tokenizer_forward(
            tokenizer,
            train_vectors,
            force_uncached_tables=False,
        )
        (
            passthrough.square().mean()
            + 0.1
            * (train_vectors.detach() - quantized).square().mean()
        ).backward()

    cases["legacy_tokenizer_forward_backward"] = _rate(
        _measure(
            legacy_tokenizer_forward_backward,
            iterations=args.iterations,
            samples=args.samples,
            warmup=args.warmup,
            device=device,
            inference=False,
        ),
        vectors=vectors_per_batch,
        images=args.batch,
    )

    intercode.train()
    radial_vectors = vectors.detach().clone().requires_grad_(True)

    def intercode_forward_backward():
        intercode.zero_grad(set_to_none=True)
        radial_vectors.grad = None
        context = intercode.context(radial_vectors)
        reconstruction = intercode.decode(
            intercode.encode(radial_vectors, context=context),
            project=False,
            context=context,
        )
        sparse = intercode.sparse_pursuit_loss(
            radial_vectors,
            active=min(args.components, args.dimension),
            context=context,
        )
        (reconstruction.square().mean() + 0.1 * sparse).backward()

    cases["intercode_forward_backward"] = _rate(
        _measure(
            intercode_forward_backward,
            iterations=args.iterations,
            samples=args.samples,
            warmup=args.warmup,
            device=device,
            inference=False,
        ),
        vectors=vectors_per_batch,
        images=args.batch,
    )

    def legacy_intercode_forward_backward():
        intercode.zero_grad(set_to_none=True)
        radial_vectors.grad = None
        reconstruction = intercode.decode(
            intercode.encode(radial_vectors),
            project=False,
        )
        sparse = intercode.sparse_pursuit_loss(
            radial_vectors,
            active=min(args.components, args.dimension),
        )
        (reconstruction.square().mean() + 0.1 * sparse).backward()

    cases["legacy_intercode_forward_backward"] = _rate(
        _measure(
            legacy_intercode_forward_backward,
            iterations=args.iterations,
            samples=args.samples,
            warmup=args.warmup,
            device=device,
            inference=False,
        ),
        vectors=vectors_per_batch,
        images=args.batch,
    )

    optimized_gather = cases["embedding_slices"]["latency_ms"]
    legacy_gather = cases["legacy_per_slot_embedding_slices"]["latency_ms"]
    optimized_round_trip = cases[
        "intercode_inference_round_trip"
    ]["latency_ms"]
    legacy_round_trip = cases[
        "legacy_repeated_qr_round_trip"
    ]["latency_ms"]
    optimized_tokenizer_inference = cases[
        "tokenizer_inference"
    ]["latency_ms"]
    legacy_tokenizer_inference = cases[
        "legacy_tokenizer_redundant_readback"
    ]["latency_ms"]
    optimized_tokenizer_training = cases[
        "tokenizer_forward_backward"
    ]["latency_ms"]
    legacy_tokenizer_training = cases[
        "legacy_tokenizer_forward_backward"
    ]["latency_ms"]
    optimized_intercode_training = cases[
        "intercode_forward_backward"
    ]["latency_ms"]
    legacy_intercode_training = cases[
        "legacy_intercode_forward_backward"
    ]["latency_ms"]
    report = {
        "configuration": {
            "device": str(device),
            "torch_version": torch.__version__,
            "batch": args.batch,
            "tokens": args.tokens,
            "dimension": args.dimension,
            "components": args.components,
            "vectors_per_batch": vectors_per_batch,
            "iterations_per_sample": args.iterations,
            "samples": args.samples,
            "warmup": args.warmup,
        },
        "cases": cases,
        "speedups": {
            "single_gather_over_per_slot_gathers": (
                legacy_gather / optimized_gather
            ),
            "cached_eval_round_trip_over_repeated_qr": (
                legacy_round_trip / optimized_round_trip
            ),
            "tokenizer_inference_over_redundant_readback": (
                legacy_tokenizer_inference / optimized_tokenizer_inference
            ),
            "tokenizer_forward_backward_over_redundant_readback": (
                legacy_tokenizer_training / optimized_tokenizer_training
            ),
            "shared_training_context_over_three_qr_graphs": (
                legacy_intercode_training / optimized_intercode_training
            ),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
