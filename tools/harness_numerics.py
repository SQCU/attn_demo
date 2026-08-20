"""Single authority for measurement-harness numerics, primitives, and the runner.

Every harness that produces a ledgered row imports its measurement
mechanisms from here — numeric configuration, the timing protocol, the
parity certificate, kernel-time decomposition, model instantiation, and
the row-by-row measure loop — so a row can never be compared against a
row measured under silently different numerics or a drifted copy of a
primitive (review finding: median_ms copied 4x, autocast_call 3x,
kernel_decomposition 2x, GEMM token sets diverged, main loops copied 4x).
"""

from __future__ import annotations

import json
import time

import torch

from direct_style import attempt, write_json_atomic

# Measurement batch size: one authority so the frozen-row/batch-match
# invariant (crush_certificate profiles "batch matching the frozen rows")
# is structural, not conventional.
BATCH = 8

# Iterations for the steady-state median timing protocol.
TIMING_ITERATIONS = 20

# fp8-rung certificate threshold: beyond this max relative difference vs
# the bf16 reference, the plan is rolled back.
PARITY_TOLERANCE = 0.05

# GEMM-class kernel-name tokens for kernel_decomposition. Single authority.
# Resolved divergence: measure_typed_round's copy also contained "tile"
# (counting cuTile kernels as GEMM-class); measure_compile_modes' set — the
# one adopted here — does not, so cuTile kernels land in "other" and the
# gemm_fraction of a cuTile-rewritten program reflects the swap.
GEMM_TOKENS = ("gemm", "matmul", "cutlass", "wgmma", "nvjet", "attention", "flash", "mha")


def apply_numeric_config(tf32: bool | None = True) -> dict:
    """Set the harness numerics and return the provenance stamp. Single authority.

    ``tf32=True``/``False`` sets both TF32 backend flags (part of the
    backend-config key: rows measured under different TF32 states are
    distinct immutable ledger rows). ``tf32=None`` touches nothing and
    stamps the observed process defaults — the pre-consolidation behavior
    of env-gated harnesses (cudnn defaults ON; forcing False here was the
    review's CRITICAL numerics flip). Callers stamp the returned dict into
    every row so rows are never compared across silently different numerics.
    """

    if tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
    return {
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def median_ms(function, argument, iterations: int = TIMING_ITERATIONS) -> float:
    """Steady-state median latency in milliseconds. Single authority.

    Resolved divergence: measure_timm_compile's copy returned the raw
    median (rounding later); the live round path rounds to 3 digits
    inside, which is the behavior kept here.
    """

    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function(argument)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    times.sort()
    return round(times[len(times) // 2], 3)


def autocast_call(model):
    """The bf16 autocast wrapper around a model call. Single authority."""

    def call(argument):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(argument)

    return call


def model_and_batch(name: str, batch: int = BATCH, device: str = "cuda"):
    """Instantiate a timm model and its measurement batch. Single authority.

    Returns ``(model, batch_tensor, input_size)``: the model created with
    ``pretrained=False``, put in eval mode on ``device``, and a randn
    batch shaped from the model's ``default_cfg`` input size on the same
    device.
    """

    import timm

    model = timm.create_model(name, pretrained=False).to(device).eval()
    input_size = model.default_cfg["input_size"]
    batch_tensor = torch.randn(batch, *input_size, device=device)
    return model, batch_tensor, input_size


def timed_first_call(function, argument) -> float:
    """Wall-clock seconds for the first (compiling) call. Single authority.

    Synchronizes, times the call with perf_counter, synchronizes again,
    and returns seconds rounded to 2 digits. (Some pre-unification copies
    skipped the leading synchronize; the synchronized form is kept.)
    """

    torch.cuda.synchronize()
    start = time.perf_counter()
    function(argument)
    torch.cuda.synchronize()
    return round(time.perf_counter() - start, 2)


def parity_max_rel(outputs, reference) -> float:
    """The parity certificate: max relative difference vs the reference.

    Single authority for the formula and its epsilon —
    ``(out - ref).abs().max() / (ref.abs().max() + 1e-8)`` rounded to 5
    digits — the value gated by ``PARITY_TOLERANCE``.
    """

    return round(((outputs - reference).abs().max() / (reference.abs().max() + 1e-8)).item(), 5)


def kernel_decomposition(prof) -> dict:
    """GEMM-class vs other kernel-time split from a profiler. Single authority.

    Takes a completed ``torch.profiler.profile`` object and classifies
    self device time by ``GEMM_TOKENS``. Resolved divergence: the
    measure_typed_round copy skipped the device_type filter; the
    device_type-filtered form of the measure_compile_modes copy is kept.
    Returns total microseconds over the profiled iterations plus the
    fraction — callers that report per-iteration values divide by their
    own profiled iteration count.
    """

    gemm_us = 0.0
    other_us = 0.0
    for event in prof.key_averages():
        if event.device_type is None or "cuda" not in str(event.device_type).lower():
            continue
        duration = event.self_device_time_total
        if duration <= 0:
            continue
        if any(token in event.key.lower() for token in GEMM_TOKENS):
            gemm_us += duration
        else:
            other_us += duration
    total = gemm_us + other_us
    return {
        "gemm_us": round(gemm_us, 1),
        "other_us": round(other_us, 1),
        "gemm_fraction": round(gemm_us / total, 3) if total else None,
    }


def measure_rows(items, measure_one, out_path, cleanup=None) -> list:
    """The measure-stage row loop. Single authority.

    For each ``(name, entry)`` in ``items``: run
    ``measure_one(name, entry)`` through ``direct_style.attempt`` — a
    failure becomes the row ``{"model": name, "error": <error_string>}``
    instead of aborting the round — then run ``cleanup()`` (if given) in
    a finally per item, print the row as flushed JSON progress, and
    persist all rows so far atomically to ``out_path``. Returns the rows.
    """

    rows = []
    for name, entry in items:
        try:
            row, error = attempt(measure_one, name, entry)
        finally:
            if cleanup is not None:
                cleanup()
        if error is not None:
            row = {"model": name, "error": error}
        rows.append(row)
        print(json.dumps(row), flush=True)
        write_json_atomic(out_path, rows)
    return rows


def graphed_call(function, example):
    """Manual CUDA-graph wrap of a compiled callable: ``(replay, error)``.

    The composition mechanism: any surviving candidate (typed FX graph,
    future macrokernels) can be graph-captured without a second dynamo
    JIT — capture replays only device work, so the candidate's kernels
    ride under one launch. Inference, static shapes, single tensor
    argument. Failure returns the error channel; callers record it and
    the portfolio floor is untouched.
    """

    from direct_style import error_string

    try:
        # inference_mode throughout: the callable was compiled under
        # inference inputs; warming it in autograd mode triggers a dynamo
        # RECOMPILE whose backward pass our custom ops don't provide
        # (round 725584779: BackendCompilerFailed on every rewritten graph).
        inference = torch.inference_mode()
        inference.__enter__()
        static_in = example.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                function(static_in)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = function(static_in)

        def replay(argument):
            static_in.copy_(argument)
            graph.replay()
            return static_out

        replay(example)
        torch.cuda.synchronize()
        inference.__exit__(None, None, None)
        return replay, None
    except Exception as error:
        return None, error_string(error)
