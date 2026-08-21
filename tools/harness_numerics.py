"""Single authority for measurement-harness numerics, primitives, and the runner.

Every harness that produces a ledgered row imports its measurement
mechanisms from here — numeric configuration, the timing protocol, the
parity certificate, kernel-time decomposition, model instantiation, the
uniform candidate pipeline, and the row-by-row measure loop — so a row
can never be compared against a row measured under silently different
numerics or a drifted copy of a primitive (review finding: median_ms
copied 4x, autocast_call 3x, kernel_decomposition 2x, GEMM token sets
diverged, main loops copied 4x; composition census: the compile->warm->
median->parity SEQUENCE was transcribed inline five times in the round
harness with per-copy drift — ``run_candidate`` below is now the one
transcription).

Measurement authorities return RAW values. Rounding is presentation:
it happens exactly once, at the ledger-write boundary
(``candidate_record``), never inside ``median_ms`` / ``parity_max_rel``
/ ``timed_first_call`` (census: the round-inside-authority pattern
forced the salvage gate to fork the parity formula inline, so the
"single authority" certified two different boundaries).
"""

from __future__ import annotations

import json
import time
from typing import NamedTuple

import torch

from direct_style import attempt, write_json_atomic

# Measurement batch size: one authority so the frozen-row/batch-match
# invariant (crush_certificate profiles "batch matching the frozen rows")
# is structural, not conventional.
BATCH = 8

# Iterations for the steady-state median timing protocol.
TIMING_ITERATIONS = 20

# Steady-state warmup calls before the median protocol. Promoted to a
# named authority beside TIMING_ITERATIONS (census: `range(5)` was a
# bare literal repeated at four sites and had already drifted to 3 in
# one copy). Consumed only inside run_candidate; graphed_call's capture
# warmup is its own settled contract.
WARMUP_ITERATIONS = 5

# fp8-rung certificate threshold: beyond this max relative difference vs
# the bf16 reference, the plan is rolled back.
PARITY_TOLERANCE = 0.05

# Canonical ledger-boundary roundings (presentation only — see module
# docstring): milliseconds, compile seconds, parity certificate, ratios.
ROUND_MS_DIGITS = 3
ROUND_COMPILE_S_DIGITS = 2
ROUND_PARITY_DIGITS = 5
ROUND_RATIO_DIGITS = 3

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
    every row so rows are never compared across silently different
    numerics. Call it from ``main()``, never at module import: setting
    process-wide backend flags is a boundary effect, not an import effect
    (census: an import-time call made import order part of the
    measurement configuration).

    The stamp includes ``timm`` (census: the model behind a row's name is
    a function of the installed timm; without the version, a timm upgrade
    silently changes the population mid-campaign). ``None`` means timm is
    not importable on this host — recorded, not guessed.
    """

    if tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
    try:
        import timm
        timm_version = timm.__version__
    except Exception:
        timm_version = None
    return {
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch": torch.__version__,
        "timm": timm_version,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def median_ms(function, argument, iterations: int = TIMING_ITERATIONS) -> float:
    """Steady-state median latency in milliseconds, RAW. Single authority.

    Returns the unrounded median; the ledger boundary
    (``candidate_record``) rounds to ROUND_MS_DIGITS exactly once.
    (Resolved divergence, second round: the authority used to round to 3
    digits internally, which compounded presentation error into every
    downstream ratio of two rounded medians.)
    """

    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function(argument)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    times.sort()
    return times[len(times) // 2]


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

    ONE-CALL-PER-ROW CONTRACT: ``pretrained=False`` weights and the randn
    batch are unseeded, so two calls with the same name yield DIFFERENT
    models and inputs. Every candidate measured within one ledger row
    must close over the single (model, batch) instantiation of that row
    — never call this twice for one row (census: the reduce-overhead
    candidate was timed on a second random draw and entered the portfolio
    incommensurate with its competitors). No seeding is added: the
    invariant is single instantiation, matching the fresh-sample
    protocol.
    """

    import timm

    model = timm.create_model(name, pretrained=False).to(device).eval()
    input_size = model.default_cfg["input_size"]
    batch_tensor = torch.randn(batch, *input_size, device=device)
    return model, batch_tensor, input_size


def timed_first_call(function, argument) -> float:
    """Wall-clock seconds for the first (compiling) call, RAW. Single authority.

    Synchronizes, times the call with perf_counter, synchronizes again,
    and returns unrounded seconds (the ledger boundary rounds to
    ROUND_COMPILE_S_DIGITS). Some pre-unification copies skipped the
    leading synchronize; the synchronized form is kept.
    """

    torch.cuda.synchronize()
    start = time.perf_counter()
    function(argument)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def parity_max_rel(outputs, reference) -> float:
    """The parity certificate: max relative difference vs the reference, RAW.

    Single authority for the formula and its epsilon —
    ``(out - ref).abs().max() / (ref.abs().max() + 1e-8)`` — the value
    gated against ``PARITY_TOLERANCE``. Returns the raw float: every gate
    (primary, salvage, graph) compares the same unrounded value, and the
    ledger boundary rounds to ROUND_PARITY_DIGITS for presentation
    (census: rounding inside the authority moved the certification
    boundary and forced an inline fork of this formula).
    """

    return ((outputs - reference).abs().max() / (reference.abs().max() + 1e-8)).item()


class CandidateResult(NamedTuple):
    """One candidate's measurement, every field explicit.

    status is the closed outcome vocabulary set exactly once by
    ``run_candidate``: 'ok' | 'rolled_back' (parity gate failed) |
    'error' (build or measurement raised). Skips and salvage labeling are
    round-pipeline policy layered on top by the caller, not measurement
    states. ``output`` (the float()ed measured output) and ``callable_``
    (the live measured callable — the graph-capture / composition target)
    are live values that must NEVER enter a ledger row; serialization
    goes through ``candidate_record``, which drops them structurally
    (census: the live callable used to be smuggled through the row dict
    under a magic "_survivor" key).
    """

    name: str
    status: str
    compile_s: float | None
    ms: float | None
    parity: float | None
    error: str | None
    output: object | None
    callable_: object | None


def run_candidate(name: str, build, batch, reference=None, reset: bool = True) -> CandidateResult:
    """THE one gate/measure sequence, applied to every candidate.

    reset -> build() -> timed_first_call -> warm(WARMUP_ITERATIONS) ->
    median_ms -> output.float() -> parity gate against ``reference``
    (when given), with the error channel inside: any raise during build
    or measurement returns status='error' with the formatted error,
    never propagates. ``reference=None`` records no parity (the caller
    declares the exemption in the row — e.g. the baseline candidate that
    DEFINES the reference); a reference makes the gate structural:
    parity > PARITY_TOLERANCE is status='rolled_back', gated on the RAW
    certificate value.

    ``reset=False`` skips the leading ``torch._dynamo.reset()`` — for
    candidates composed over an already-compiled survivor (CUDA-graph
    replay), where a reset would force the extra JIT the composition
    exists to avoid.
    """

    def sequence():
        if reset:
            torch._dynamo.reset()
        function = build()
        with torch.inference_mode():
            compile_s = timed_first_call(function, batch)
            for _ in range(WARMUP_ITERATIONS):
                function(batch)
            ms = median_ms(function, batch)
            output = function(batch).float()
        return function, compile_s, ms, output

    value, error = attempt(sequence)
    if error is not None:
        return CandidateResult(name, "error", None, None, None, error, None, None)
    function, compile_s, ms, output = value
    if reference is None:
        return CandidateResult(name, "ok", compile_s, ms, None, None, output, function)
    parity = parity_max_rel(output, reference)
    status = "rolled_back" if parity > PARITY_TOLERANCE else "ok"
    return CandidateResult(name, status, compile_s, ms, parity, None, output, function)


def candidate_record(result: CandidateResult) -> dict:
    """Serialize a CandidateResult at the ledger boundary.

    The ONE place canonical roundings apply (ms 3, compile_s 2, parity
    5). Live values (output, callable_) are dropped structurally — a row
    built from these records can always be json.dumps'd.
    """

    record: dict[str, object] = {"status": result.status}
    if result.compile_s is not None:
        record["compile_s"] = round(result.compile_s, ROUND_COMPILE_S_DIGITS)
    if result.ms is not None:
        record["ms"] = round(result.ms, ROUND_MS_DIGITS)
    if result.parity is not None:
        record["parity_max_rel"] = round(result.parity, ROUND_PARITY_DIGITS)
    if result.error is not None:
        record["error"] = result.error
    return record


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
    instead of aborting the round — then run ``cleanup()`` (if given)
    through ``attempt`` per item (a cleanup failure lands in the row as
    ``cleanup_error``, never aborts the round), print the row as flushed
    JSON progress, and persist all rows so far atomically to
    ``out_path``. Returns the rows.

    The publish tail is inside the error channel too (census: a
    non-serializable row value or a CUDA error in cleanup used to abort
    every remaining model AFTER attempt() had already succeeded): an
    unserializable row is replaced by an error row that still persists,
    and a failed ledger write is printed and retried on the next row.
    Rows that reach this runner must be pure data — live objects travel
    in separate return positions (see CandidateResult), never in rows.
    """

    rows = []
    for name, entry in items:
        row, error = attempt(measure_one, name, entry)
        if cleanup is not None:
            _unused, cleanup_error = attempt(cleanup)
        else:
            cleanup_error = None
        if error is not None:
            row = {"model": name, "error": error}
        if cleanup_error is not None:
            row = {**row, "cleanup_error": cleanup_error} if isinstance(row, dict) else row
        serialized, serialize_error = attempt(json.dumps, row)
        if serialize_error is not None:
            row = {"model": name, "error": f"unserializable row: {serialize_error}"}
            serialized = json.dumps(row)
        rows.append(row)
        print(serialized, flush=True)
        _unused, write_error = attempt(write_json_atomic, out_path, rows)
        if write_error is not None:
            print(json.dumps({"model": name, "ledger_write_error": write_error}), flush=True)
    return rows


def graphed_call(function, example):
    """Manual CUDA-graph wrap of a compiled callable: ``(replay, error)``.

    The composition mechanism: any surviving candidate can be
    graph-captured without a second dynamo JIT. Two dtype/mode traps this
    encodes (both burned rounds): the compiled callable must be CALLED
    under inference_mode (autograd-mode warmup triggers a dynamo recompile
    whose backward custom ops don't provide), but the static input/output
    tensors must be created OUTSIDE inference_mode (an inference tensor
    rejects the replay-time copy_). Failure returns the error channel.
    """

    from direct_style import error_string

    try:
        static_in = example.clone()  # normal tensor: replay copies into it
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            with torch.inference_mode():
                for _ in range(3):
                    function(static_in)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode():
                static_out = function(static_in)

        def replay(argument):
            static_in.copy_(argument)
            graph.replay()
            return static_out

        replay(example)
        torch.cuda.synchronize()
        return replay, None
    except Exception as error:
        return None, error_string(error)
