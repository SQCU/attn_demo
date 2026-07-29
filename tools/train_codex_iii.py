import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dragonviews                                                       # noqa: E402
from codec.codex_experiment import (                                     # noqa: E402
    CodexIIICodec,
    calibrated_amplitudes,
)
from codec.critical_batch import (                                       # noqa: E402
    CriticalBatchConfig,
    DeviceObservationBuffer,
    GradientCoordinateSketch,
    OnlineCriticalBatchEstimator,
    gradient_pair_statistics,
)
from codec.image_losses import recovery_losses                           # noqa: E402
from codec.spec import load                                              # noqa: E402
from codec.training_evidence import (                                    # noqa: E402
    add_training_evidence_arguments,
    coordinate_training,
    is_training_worker,
    telemetry_path,
    training_evidence_protocol,
    trajectory_path,
)
from tools.train_codex_codecs import (                                   # noqa: E402
    bricks_to_image,
    evaluate,
    field_names,
    image_to_bricks,
    training_shape,
    weighted_recovery_loss,
)


RECOVERY_WEIGHT_NAMES = {
    "centered_nmse": "centered_weight",
    "coarse_nmse": "coarse_weight",
    "chroma_nmse": "chroma_weight",
    "chroma_covariance_nmse": "chroma_covariance_weight",
    "gradient_nmse": "gradient_weight",
}

TRAIN_METRIC_NAMES = (
    "loss",
    "reconstruction_loss",
    "structural_loss",
    "commitment_loss",
    "codebook_loss",
    "sparse_pursuit_loss",
    "active_components",
    "relative_quantization_error",
    *RECOVERY_WEIGHT_NAMES,
)


def write_json_line(handle, row, *, flush: bool = False) -> None:
    """Write compact telemetry without forcing one filesystem flush per update."""
    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    if flush:
        handle.flush()


def configured_positive(
    override,
    configured,
    *,
    name: str,
    integer: bool = True,
):
    """Resolve zero-as-config CLI overrides with one validation rule."""
    value = configured if override == 0 else override
    value = int(value) if integer else float(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def namespace_tree(value):
    """Convert the spec loader's nested namespaces into JSON-safe values."""
    if hasattr(value, "__dict__"):
        return {
            key: namespace_tree(item)
            for key, item in vars(value).items()
        }
    if isinstance(value, list):
        return [namespace_tree(item) for item in value]
    return value


def compile_reversible_transform(model, *, mode: str):
    """Compile the budget-independent learned transform in both directions.

    Compiling the whole codec would guard on the Python token budget and
    recompile across a range containing hundreds of values. The reversible
    transform owns the learned encoder/decoder FLOPs but is independent of that
    budget, so this narrower boundary keeps one dynamic-shape compilation while
    leaving rate routing eager.
    """
    transform = model.analysis.transform
    transform.forward = torch.compile(
        transform.forward,
        dynamic=True,
        mode=mode,
        fullgraph=False,
    )
    transform.inverse = torch.compile(
        transform.inverse,
        dynamic=True,
        mode=mode,
        fullgraph=False,
    )
    return model


class AcceleratorStepTimer:
    """Reusable phase timer with CUDA events and a synchronous CPU fallback."""

    _MARKS = (
        "start",
        "rendered",
        "serialized",
        "trained",
        "diagnostics",
        "optimized",
    )
    _INTERVALS = (
        ("render_seconds", "start", "rendered"),
        (
            "coefficient_serialization_seconds",
            "rendered",
            "serialized",
        ),
        ("forward_backward_seconds", "serialized", "trained"),
        ("diagnostic_barrier_seconds", "trained", "diagnostics"),
        ("optimizer_seconds", "diagnostics", "optimized"),
    )

    def __init__(self, device: torch.device):
        self.device = device
        self.events = (
            {
                name: torch.cuda.Event(enable_timing=True)
                for name in self._MARKS
            }
            if device.type == "cuda"
            else None
        )
        self.cpu_marks = {}

    def mark(self, name: str) -> None:
        if name not in self._MARKS:
            raise ValueError(f"unknown timing mark {name!r}")
        if self.events is not None:
            self.events[name].record()
        else:
            self.cpu_marks[name] = time.perf_counter()

    def durations(self) -> dict[str, float]:
        if self.events is not None:
            intervals = {
                label: self.events[start].elapsed_time(self.events[end])
                / 1000.0
                for label, start, end in self._INTERVALS
            }
        else:
            intervals = {
                label: self.cpu_marks[end] - self.cpu_marks[start]
                for label, start, end in self._INTERVALS
            }
        intervals["accelerator_timeline_seconds"] = sum(intervals.values())
        return intervals


class DeviceMetricBuffer:
    """Buffer compact train telemetry for one periodic device transfer."""

    def __init__(self, update_interval: int):
        if update_interval <= 0:
            raise ValueError("metric update interval must be positive")
        self.update_interval = update_interval
        self.rows = []
        self.example_weights = []
        self.active_token_weights = []

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def ready(self) -> bool:
        return len(self.rows) >= self.update_interval

    def append(
        self,
        row: torch.Tensor,
        *,
        examples: int,
        active_tokens: int,
    ) -> None:
        if row.ndim != 1:
            raise ValueError("one flat metric row is required per update")
        if examples <= 0:
            raise ValueError("metric row example count must be positive")
        if active_tokens <= 0:
            raise ValueError("metric row active-token count must be positive")
        self.rows.append(row.detach())
        self.example_weights.append(examples)
        self.active_token_weights.append(active_tokens)

    def drain(
        self,
        *,
        force: bool = False,
    ) -> tuple[torch.Tensor, list[int], list[int]] | None:
        if not self.rows or (not force and not self.ready):
            return None
        rows = torch.stack(self.rows).cpu()
        weights = self.example_weights
        token_weights = self.active_token_weights
        self.rows = []
        self.example_weights = []
        self.active_token_weights = []
        return rows, weights, token_weights


def summarize_metric_rows(
    rows: torch.Tensor,
    example_weights: list[int],
    active_token_weights: list[int],
) -> dict:
    """Reduce one synchronized telemetry interval on the host."""
    expected_width = len(TRAIN_METRIC_NAMES) + 3
    if rows.ndim != 2 or rows.shape[1] != expected_width:
        raise ValueError(
            f"metric rows must have shape [updates, {expected_width}]"
        )
    if (
        len(example_weights) != rows.shape[0]
        or len(active_token_weights) != rows.shape[0]
    ):
        raise ValueError("metric row weights must match the update count")
    weights = torch.tensor(example_weights, dtype=torch.float64)
    token_weights = torch.tensor(
        active_token_weights,
        dtype=torch.float64,
    )
    metric_values = (
        rows[:, : len(TRAIN_METRIC_NAMES)].double()
        .mul(weights.unsqueeze(1))
        .sum(dim=0)
        .div(weights.sum())
    )
    gradient_norms = rows[:, len(TRAIN_METRIC_NAMES)].double()
    finite = rows[:, len(TRAIN_METRIC_NAMES) + 1].bool()
    clipped = rows[:, len(TRAIN_METRIC_NAMES) + 2].bool()
    active_index = TRAIN_METRIC_NAMES.index("active_components")
    active_components = (
        rows[:, active_index].double() * token_weights
    ).sum()
    attempted_examples = int(weights.sum())
    applied_examples = int(weights.masked_select(finite).sum())
    return {
        "metric_means": dict(
            zip(TRAIN_METRIC_NAMES, metric_values.tolist())
        ),
        "gradient_norm_mean": float(gradient_norms.mean()),
        "gradient_norm_max": float(gradient_norms.max()),
        "finite_updates": int(finite.sum()),
        "clipped_updates": int(clipped.sum()),
        "attempted_examples": attempted_examples,
        "applied_examples": applied_examples,
        "active_components": float(active_components),
        "update_health": [
            {
                "gradient_norm": float(gradient_norms[index]),
                "finite": bool(finite[index]),
                "clipped": bool(clipped[index]),
            }
            for index in range(rows.shape[0])
        ],
    }


@torch.no_grad()
def post_clip_gradient_failure_report(
    named_parameters,
) -> dict:
    """Attribute nonfinite gradient elements after a rejected update.

    This runs only after an interval has already failed and training is about
    to stop.  It therefore adds no kernels or synchronization to a healthy
    optimization trajectory.  The gradients have passed through
    ``clip_grad_norm_``; the report explicitly records that stage so it cannot
    be mistaken for a pre-clipping magnitude profile.
    """

    affected = []
    total_nonfinite = 0
    tensors_with_gradients = 0
    for name, parameter in named_parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        tensors_with_gradients += 1
        detached = gradient.detach()
        nonfinite = ~torch.isfinite(detached)
        count = int(nonfinite.sum().cpu())
        if not count:
            continue
        total_nonfinite += count
        finite_maximum = torch.nan_to_num(
            detached.abs(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).amax()
        affected.append(
            {
                "parameter": name,
                "shape": list(parameter.shape),
                "dtype": str(detached.dtype),
                "nonfinite_elements": count,
                "finite_max_abs_after_clip": float(finite_maximum.cpu()),
            }
        )
    return {
        "stage": "after_clip_grad_norm_and_before_next_zero_grad",
        "tensors_with_gradients": tensors_with_gradients,
        "tensors_with_nonfinite_gradients": len(affected),
        "nonfinite_gradient_elements": total_nonfinite,
        "affected_parameters": affected,
    }


def safe_optimizer_step(
    optimizer,
    finite_update: torch.Tensor,
    *,
    device: torch.device,
) -> bool | None:
    """Apply or device-skip one step without synchronizing CUDA.

    The CUDA optimizer is constructed with ``fused=True``; its kernel consumes
    ``found_inf`` directly. CPU execution is synchronous and returns whether
    the step was applied.
    """
    if finite_update.ndim != 0 or finite_update.dtype != torch.bool:
        raise ValueError("finite-update predicate must be one boolean scalar")
    if device.type == "cuda":
        optimizer.found_inf = (~finite_update).float()
        optimizer.step()
        return None
    finite = bool(finite_update)
    if finite:
        optimizer.step()
    return finite


def evaluation_budgets(experiment) -> tuple[int, ...]:
    values = tuple(int(value) for value in experiment.eval_budgets)
    if not values or tuple(sorted(set(values))) != values:
        raise ValueError("eval_budgets must be positive, unique, and increasing")
    return values


def sample_token_budget(
    update: int,
    *,
    seed: int,
    minimum: int,
    maximum: int,
    upper_tail_probability: float,
) -> int:
    """Mixture of log-rate coverage and explicit full-rate pressure."""
    generator = random.Random(seed * 1_000_003 + update * 97_409)
    if generator.random() < upper_tail_probability:
        return maximum
    if minimum == maximum:
        return minimum
    position = generator.random()
    value = math.exp(
        math.log(minimum)
        + position * (math.log(maximum) - math.log(minimum))
    )
    return min(maximum, max(minimum, int(round(value))))


def rate_bin(
    budget: int,
    *,
    minimum: int,
    maximum: int,
    bins: int,
) -> int:
    if bins <= 1 or minimum == maximum:
        return 0
    position = (
        math.log(budget) - math.log(minimum)
    ) / (
        math.log(maximum) - math.log(minimum)
    )
    return min(bins - 1, max(0, int(position * bins)))


def throughput_rates(
    *,
    seconds: float,
    optimizer_updates: int,
    microbatches: int,
    examples: int,
    applied_examples: int,
    active_tokens: int,
    active_components: float,
) -> dict[str, float]:
    """Rates for a measured interval.

    One encoder or decoder NFE is one full-network forward invocation for one
    microbatch. Backward work is included in ``seconds`` but is not counted as
    another NFE. An active token is one non-padding VQ position presented for
    one example. Attempted examples measure input bandwidth; applied examples
    count only complete effective batches whose finite gradients reached the
    optimizer.
    """
    if seconds <= 0.0:
        raise ValueError("throughput interval must be positive")
    if min(
        optimizer_updates,
        microbatches,
        examples,
        applied_examples,
        active_tokens,
    ) < 0:
        raise ValueError("throughput counts cannot be negative")
    if applied_examples > examples:
        raise ValueError("applied examples cannot exceed attempted examples")
    return {
        "optimizer_updates_per_second": optimizer_updates / seconds,
        "microbatches_per_second": microbatches / seconds,
        "training_examples_per_second": examples / seconds,
        "finite_update_training_examples_per_second": (
            applied_examples / seconds
        ),
        "encoder_nfes_per_second": microbatches / seconds,
        "decoder_nfes_per_second": microbatches / seconds,
        "encoder_decoder_nfes_per_second": 2.0 * microbatches / seconds,
        "active_tokens_per_second": active_tokens / seconds,
        "active_components_per_second": active_components / seconds,
    }


def render_training_batch(
    sheets,
    *,
    microbatch: int,
    accumulations: int,
    height: int,
    width: int,
    seed: int,
    update: int,
    device: torch.device,
    parameter_stream: str = "effective",
) -> torch.Tensor:
    """Render one effective batch from a reproducible parameter stream.

    ``effective`` draws all parameters in one call. ``legacy-microbatch``
    retains each former per-microbatch seed and concatenates those parameter
    rows. Both make one vectorized renderer call before the training loop
    slices the image batch.
    """
    if microbatch <= 0 or accumulations <= 0:
        raise ValueError("microbatch and accumulations must be positive")
    base_seed = seed * 10_000_000 + update * 10_000
    if parameter_stream == "effective":
        parameters = dragonviews.draw_params(
            microbatch * accumulations,
            len(sheets),
            base_seed,
        )
    elif parameter_stream == "legacy-microbatch":
        parameters = torch.cat(
            [
                dragonviews.draw_params(
                    microbatch,
                    len(sheets),
                    base_seed + micro_step * 100,
                )
                for micro_step in range(accumulations)
            ],
            dim=0,
        )
    else:
        raise ValueError(f"unknown parameter stream {parameter_stream!r}")
    if device.type == "cuda":
        # One tiny contiguous H2D transfer replaces the renderer's repeated
        # per-field transfers. The default stream orders its consumption.
        parameters = parameters.to(device, non_blocking=True)
    images, _ = dragonviews.render_params(
        sheets,
        parameters,
        height,
        width,
        device,
    )
    return images


def initial_amplitudes(
    calibration: torch.Tensor,
    spec,
) -> torch.Tensor:
    if calibration.shape[-1] % spec.codebook.dim:
        raise ValueError("code dimension must divide coefficient brick width")
    groups = calibration.reshape(
        calibration.shape[0],
        calibration.shape[1],
        calibration.shape[-1] // spec.codebook.dim,
        spec.codebook.dim,
    )
    return calibrated_amplitudes(
        groups,
        entries=spec.codebook.entries,
        dimension=spec.codebook.dim,
    )


def calibrate_code_vocabulary(
    model,
    calibration,
    ordinals,
    spec,
) -> None:
    batch = int(spec.experiment.calibration_batch)
    code_vectors = []
    with torch.no_grad():
        for start in range(0, calibration.shape[0], batch):
            code_vectors.append(
                model.encoder_vectors(
                    calibration[start : start + batch],
                    ordinals,
                    code_count=int(spec.experiment.train_token_max),
                )
            )
    amplitudes = calibrated_amplitudes(
        torch.cat(code_vectors),
        entries=spec.codebook.entries,
        dimension=spec.codebook.dim,
    )
    model.quantizer.set_amplitudes_(amplitudes)
    # Calibration shapes need not retain mask objects for the training run.


def _semantic_attribute(value, *names):
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    joined = ", ".join(names)
    raise AttributeError(
        f"{type(value).__name__} exposes none of the semantic fields: {joined}"
    )


def _tensor_value(value) -> torch.Tensor:
    resolved = value() if callable(value) else value
    if not isinstance(resolved, torch.Tensor):
        raise TypeError("codec semantic value must resolve to a tensor")
    return resolved


def quantizer_amplitudes(model) -> torch.Tensor:
    quantizer = model.quantizer
    if hasattr(quantizer, "amplitudes"):
        return _tensor_value(quantizer.amplitudes)
    return _tensor_value(quantizer.vocabulary.amplitudes)


@torch.no_grad()
def set_quantizer_amplitudes_(
    model,
    amplitudes: torch.Tensor,
) -> None:
    quantizer = model.quantizer
    if hasattr(quantizer, "set_amplitudes_"):
        quantizer.set_amplitudes_(amplitudes)
        return
    vocabulary = quantizer.vocabulary
    if hasattr(vocabulary, "set_amplitudes_"):
        vocabulary.set_amplitudes_(amplitudes)
        return
    if not (
        hasattr(vocabulary, "amplitude_parameters")
        and hasattr(vocabulary, "maximum_amplitude")
    ):
        raise AttributeError(
            "quantizer vocabulary has no amplitude calibration interface"
        )
    levels = amplitudes.to(vocabulary.amplitude_parameters)
    maximum = vocabulary.maximum_amplitude.to(levels)
    if levels.shape != vocabulary.amplitude_parameters.shape:
        raise ValueError("calibrated amplitude alphabet shape changed")
    if torch.any(levels.abs() >= maximum):
        raise ValueError(
            "calibrated amplitudes must lie within maximum_amplitude"
        )
    normalized = (levels / maximum).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    vocabulary.amplitude_parameters.copy_(torch.atanh(normalized))


def vocabulary_attribute(model, *names):
    quantizer = model.quantizer
    for owner in (quantizer, quantizer.vocabulary):
        for name in names:
            if hasattr(owner, name):
                return getattr(owner, name)
    joined = ", ".join(names)
    raise AttributeError(f"quantizer vocabulary exposes none of: {joined}")


class CodecTrainingAdapter:
    """Semantic boundary between one codec assembly and the shared trainer."""

    scheme = ""
    field_scheme = ""
    requires_calibration = True
    amplitude_initialization = "calibrated_encoder_vector_quantiles"
    microbatch_kind = "configured_constant_full_rate_safe_batch"

    def initial_amplitudes(
        self,
        calibration: torch.Tensor,
        spec,
    ) -> torch.Tensor:
        return initial_amplitudes(calibration, spec)

    def build_model(self, spec, amplitudes: torch.Tensor):
        raise NotImplementedError

    def calibrate_model(
        self,
        model,
        calibration: torch.Tensor,
        ordinals: torch.Tensor,
        spec,
    ) -> None:
        raise NotImplementedError

    def commitment_residual(self, encoding) -> torch.Tensor:
        return _semantic_attribute(
            encoding,
            "commitment_residual",
            "residual",
        )

    def codebook_residual(self, encoding) -> torch.Tensor:
        return _semantic_attribute(encoding, "codebook_residual")

    def active_components(self, encoding) -> torch.Tensor:
        return _semantic_attribute(
            encoding,
            "active_components",
            "support_count",
        )

    def code_vectors(self, encoding) -> torch.Tensor:
        if hasattr(encoding, "code_vectors"):
            return encoding.code_vectors
        residual = self.commitment_residual(encoding)
        hard = _semantic_attribute(
            encoding,
            "hard_vector",
            "quantized",
        )
        return residual + hard.detach()

    def sparse_pursuit_loss(self, model, encoding, spec) -> torch.Tensor:
        return self.commitment_residual(encoding).new_zeros(())

    def validate_task_objective(self, experiment) -> None:
        del experiment

    def intercode_protocol(self, experiment) -> dict:
        return {}

    def architecture_protocol(self, spec) -> dict:
        return {}

    def field_protocol(self) -> dict:
        return {
            "coefficient_serialization": (
                "cdf_9_7_packed_plane_morton_rank_coarse_to_fine"
            ),
            "decoder_coefficient_order": (
                "cdf_9_7_packed_plane_morton_rank_coarse_to_fine"
            ),
            "code_order_semantics": None,
        }

    def token_protocol(self, model) -> dict:
        vocabulary = model.quantizer.vocabulary
        maximum_components = int(
            vocabulary_attribute(model, "max_components", "slots")
        )
        return {
            "rows": int(
                vocabulary_attribute(
                    model,
                    "vocabulary_size",
                )
            ),
            "bits_per_token": float(model.quantizer.bits_per_token),
            "bytes_per_token": float(model.quantizer.bits_per_token) / 8.0,
            "stream_rank": 2,
            "embedding_factorization": (
                "variable_support_sparse_E_equals_C_B"
            ),
            "components_per_embedding_row": maximum_components,
            "component_entries": int(
                vocabulary_attribute(
                    model,
                    "component_entries",
                    "row_radix",
                )
            ),
            "support_policy": "learned_variable_support_with_exact_zero",
            "maximum_active_components": maximum_components,
            "per_input_scale": False,
            "vocabulary_class": type(vocabulary).__name__,
        }


class CodexIIITrainingAdapter(CodecTrainingAdapter):
    scheme = "codex_iii"
    field_scheme = "codex_iii"
    amplitude_initialization = "initial_encoder_code_vector_quantiles"
    microbatch_kind = "measured_constant_full_rate_safe_batch"

    def build_model(self, spec, amplitudes: torch.Tensor):
        return CodexIIICodec(spec, 2, amplitudes)

    def calibrate_model(
        self,
        model,
        calibration: torch.Tensor,
        ordinals: torch.Tensor,
        spec,
    ) -> None:
        calibrate_code_vocabulary(
            model,
            calibration,
            ordinals,
            spec,
        )

    def sparse_pursuit_loss(self, model, encoding, spec) -> torch.Tensor:
        return model.intercode.sparse_pursuit_loss(
            encoding.analysis_vectors,
            active=int(spec.codebook.max_components),
            context=encoding.intercode_context,
        )

    def intercode_protocol(self, experiment) -> dict:
        return {
            "kind": "paired_bounded_radial_log_sqrt",
            "magnitude_preserving": True,
            "zero_exact": True,
            "per_input_scale": False,
            "axis_units": "calibrated_learned_per_token_per_axis_rms",
            "packed_row_readout": (
                "parallel_delta_slices_identity_initialized"
            ),
            "radius_knee_initial": float(
                experiment.intercode_radius_knee
            ),
            "companding_scale_initial": float(
                experiment.intercode_companding_scale
            ),
            "output_radius": float(experiment.intercode_output_radius),
            "maximum_decoded_radius": float(
                experiment.intercode_maximum_decoded_radius
            ),
        }


def checkpoint_payload(
    model,
    *,
    adapter,
    args,
    protocol,
    steps,
    images_seen,
    seconds,
    parameters,
    best_full_mse,
    best_full_objective,
    critical_states,
    throughput_state,
    failure,
):
    return {
        "scheme": adapter.scheme,
        "config": args.config,
        "model": model.state_dict(),
        "steps": steps,
        "images_seen": images_seen,
        "seconds": seconds,
        "parameters": parameters,
        "amplitudes": quantizer_amplitudes(model).detach().cpu(),
        "best_full_mse": best_full_mse,
        "best_full_objective": best_full_objective,
        "critical_batch_state": critical_states,
        "throughput_state": dict(throughput_state),
        "failure": failure,
        **protocol,
    }


def main(adapter: CodecTrainingAdapter | None = None):
    adapter = CodexIIITrainingAdapter() if adapter is None else adapter
    if not adapter.scheme or not adapter.field_scheme:
        raise ValueError("codec training adapter requires scheme names")
    repository = Path(__file__).resolve().parents[1]
    coordinated = coordinate_training(
        entry_script=Path(sys.argv[0]),
        repository=repository,
        fixed_scheme=adapter.scheme,
    )
    if coordinated is not None:
        return coordinated

    parser = argparse.ArgumentParser(
        description=(
            f"Train {adapter.scheme} on the procedural variable-rate "
            "Morton-coefficient curriculum"
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0,
        help="zero uses experiment.learning_rate",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--compile-mode",
        choices=("auto", "none", "default", "reduce-overhead", "max-autotune"),
        default="auto",
        help="auto uses experiment.compile_mode",
    )
    parser.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override the experiment TensorFloat-32 CUDA policy",
    )
    parser.add_argument(
        "--microbatch-size",
        type=int,
        default=0,
        help="zero uses the measured safe experiment.microbatch_size",
    )
    parser.add_argument(
        "--effective-batch-max",
        type=int,
        default=0,
        help="zero uses experiment.effective_batch_max",
    )
    parser.add_argument(
        "--effective-batch-min",
        type=int,
        default=0,
        help="zero uses experiment.effective_batch_min",
    )
    parser.add_argument(
        "--critical-batch-device-update-interval",
        type=int,
        default=0,
        help="zero uses the experiment policy",
    )
    parser.add_argument(
        "--critical-batch-min-effective-observations",
        type=float,
        default=0.0,
        help="zero uses the experiment policy",
    )
    parser.add_argument(
        "--critical-batch-min-signal-reliability",
        type=float,
        default=-1.0,
        help="negative uses the experiment policy",
    )
    parser.add_argument(
        "--critical-batch-max-target-change-factor",
        type=float,
        default=0.0,
        help="zero uses the experiment policy",
    )
    parser.add_argument(
        "--gradient-sketch-seed",
        type=int,
        default=-1,
        help="negative uses experiment.gradient_noise_sketch_seed",
    )
    parser.add_argument(
        "--gradient-clip-norm",
        type=float,
        default=0.0,
        help="zero uses experiment.gradient_clip_norm",
    )
    parser.add_argument(
        "--batch-preprocess",
        choices=("effective", "microbatch"),
        default="effective",
        help=(
            "serialize the full effective batch once for bandwidth, or use "
            "lower-memory per-microbatch serialization"
        ),
    )
    parser.add_argument(
        "--parameter-stream",
        choices=("effective", "legacy-microbatch"),
        default="effective",
        help=(
            "draw one reproducible effective-batch parameter stream, or retain "
            "the older independently seeded microbatch streams"
        ),
    )
    parser.add_argument(
        "--validation-interval-seconds",
        type=float,
        default=0.0,
        help="zero uses experiment.validation_interval_seconds",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="zero uses experiment.train_log_every_updates",
    )
    parser.add_argument(
        "--log-flush-seconds",
        type=float,
        default=0.0,
        help="zero uses experiment.log_flush_seconds",
    )
    parser.add_argument(
        "--target-images-per-second",
        type=float,
        default=1000.0,
        help="telemetry target; it does not alter optimization",
    )
    parser.add_argument("--lr-decay-start-ratio", type=float, default=0.5)
    parser.add_argument("--lr-final-ratio", type=float, default=0.1)
    parser.add_argument(
        "--trajectory-snapshots",
        type=int,
        default=7,
        help=(
            "initial, periodic, and final model states retained for rendered "
            "distribution/geometry trajectory evaluation"
        ),
    )
    add_training_evidence_arguments(parser)
    args = parser.parse_args()
    if args.minutes <= 0.0:
        raise ValueError("--minutes must be positive")
    if args.steps < 0:
        raise ValueError("--steps cannot be negative")
    if not 0.0 <= args.lr_decay_start_ratio < 1.0:
        raise ValueError("LR decay start ratio must lie in [0, 1)")
    if not 0.0 < args.lr_final_ratio <= 1.0:
        raise ValueError("final LR ratio must lie in (0, 1]")
    if args.trajectory_snapshots < 3:
        raise ValueError("trajectory evaluation requires at least three snapshots")
    if args.log_every < 0:
        raise ValueError("--log-every cannot be negative")
    if args.log_flush_seconds < 0.0:
        raise ValueError("--log-flush-seconds cannot be negative")
    if args.target_images_per_second <= 0.0:
        raise ValueError("--target-images-per-second must be positive")

    setup_start = time.perf_counter()
    device = torch.device(args.device)
    spec = load(args.config)
    experiment = spec.experiment
    learning_rate = configured_positive(
        args.lr,
        experiment.learning_rate,
        name="learning rate",
        integer=False,
    )
    resolved_tf32 = bool(experiment.tf32) if args.tf32 is None else args.tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = resolved_tf32
        torch.set_float32_matmul_precision(
            "high" if resolved_tf32 else "highest"
        )
    budgets = evaluation_budgets(experiment)
    train_minimum = int(experiment.train_token_min)
    train_maximum = int(experiment.train_token_max)
    if budgets[-1] != train_maximum or train_maximum > spec.codebook.tokens:
        raise ValueError(
            "the largest eval rate, training maximum, and configured code "
            "capacity must agree"
        )
    tail_probability = float(experiment.train_rate_tail_probability)
    if not 0.0 <= tail_probability <= 1.0:
        raise ValueError("upper-tail sampling probability must lie in [0, 1]")
    minimum_aspect = float(experiment.aspect_ratio_min)
    maximum_aspect = float(experiment.aspect_ratio_max)
    recovery_weights = {
        name: float(getattr(experiment, attribute))
        for name, attribute in RECOVERY_WEIGHT_NAMES.items()
    }
    uses_structural_objective = any(
        value != 0.0 for value in recovery_weights.values()
    )
    commitment_weight = float(experiment.commitment_weight)
    codebook_weight = float(experiment.codebook_weight)
    sparse_pursuit_weight = float(
        getattr(experiment, "sparse_pursuit_weight", 0.0)
    )
    adapter.validate_task_objective(experiment)
    if min(
        commitment_weight,
        codebook_weight,
        sparse_pursuit_weight,
        *recovery_weights.values(),
    ) < 0.0:
        raise ValueError("training objective weights must be nonnegative")
    microbatch = configured_positive(
        args.microbatch_size,
        experiment.microbatch_size,
        name="measured microbatch size",
    )
    maximum_effective_batch = configured_positive(
        args.effective_batch_max,
        experiment.effective_batch_max,
        name="maximum effective batch",
    )
    minimum_effective_batch = configured_positive(
        args.effective_batch_min,
        experiment.effective_batch_min,
        name="minimum effective batch",
    )
    validation_interval = configured_positive(
        args.validation_interval_seconds,
        experiment.validation_interval_seconds,
        name="validation interval",
        integer=False,
    )
    train_log_every = configured_positive(
        args.log_every,
        experiment.train_log_every_updates,
        name="train log update interval",
    )
    log_flush_seconds = configured_positive(
        args.log_flush_seconds,
        experiment.log_flush_seconds,
        name="log flush interval",
        integer=False,
    )
    if minimum_effective_batch < 2 * microbatch:
        raise ValueError(
            "minimum effective batch must admit two measured microbatches"
        )
    if maximum_effective_batch < minimum_effective_batch:
        raise ValueError(
            "maximum effective batch cannot be below its minimum"
        )
    initial_effective_batch = min(
        maximum_effective_batch,
        max(
            minimum_effective_batch,
            configured_positive(
                0,
                experiment.effective_batch_initial,
                name="initial effective batch",
            ),
        ),
    )
    critical_batch_device_interval = configured_positive(
        args.critical_batch_device_update_interval,
        experiment.critical_batch_device_update_interval,
        name="critical-batch device update interval",
    )
    minimum_effective_observations = configured_positive(
        args.critical_batch_min_effective_observations,
        experiment.critical_batch_min_effective_observations,
        name="minimum effective critical-batch observations",
        integer=False,
    )
    minimum_signal_reliability = (
        float(experiment.critical_batch_min_signal_reliability)
        if args.critical_batch_min_signal_reliability < 0.0
        else args.critical_batch_min_signal_reliability
    )
    maximum_target_change_factor = configured_positive(
        args.critical_batch_max_target_change_factor,
        experiment.critical_batch_max_target_change_factor,
        name="maximum critical-batch target change factor",
        integer=False,
    )
    gradient_sketch_seed = (
        int(experiment.gradient_noise_sketch_seed)
        if args.gradient_sketch_seed < 0
        else args.gradient_sketch_seed
    )
    gradient_clip_norm = configured_positive(
        args.gradient_clip_norm,
        experiment.gradient_clip_norm,
        name="gradient clip norm",
        integer=False,
    )
    gradient_noise_ema = float(experiment.gradient_noise_ema)
    critical_batch_target_ratio = float(
        experiment.critical_batch_target_ratio
    )

    torch.manual_seed(args.seed)
    sheets = dragonviews.sheet_pool(6, 500 + args.seed, device)
    if adapter.requires_calibration:
        calibration_images, _ = dragonviews.views(
            sheets,
            int(experiment.calibration_views),
            int(experiment.side),
            int(experiment.side),
            700 + args.seed,
            device,
        )
        calibration = image_to_bricks(
            adapter.field_scheme,
            calibration_images,
            spec,
        )
    else:
        calibration_images = None
        calibration = torch.empty(
            0,
            dtype=torch.get_default_dtype(),
            device=device,
        )
    amplitudes = adapter.initial_amplitudes(calibration, spec)
    torch.manual_seed(args.seed)
    model = adapter.build_model(spec, amplitudes).to(device)
    if adapter.requires_calibration:
        calibration_ordinals = field_names(
            adapter.field_scheme,
            calibration_images,
            calibration,
        )
        adapter.calibrate_model(
            model,
            calibration,
            calibration_ordinals,
            spec,
        )
    del calibration, calibration_images

    resolved_compile_mode = args.compile_mode
    if resolved_compile_mode == "auto":
        resolved_compile_mode = str(experiment.compile_mode)

    trainable_parameters = tuple(
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    named_trainable_parameters = tuple(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    parameter_count = sum(
        parameter.numel() for parameter in trainable_parameters
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=0.0,
        fused=device.type == "cuda",
    )
    training_model = (
        compile_reversible_transform(model, mode=resolved_compile_mode)
        if resolved_compile_mode != "none"
        else model
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    critical_batch_config = CriticalBatchConfig(
        rate_bins=int(experiment.gradient_noise_rate_bins),
        sketch_coordinates=int(
            experiment.gradient_noise_sketch_coordinates
        ),
        sketch_seed=gradient_sketch_seed,
        device_update_interval=critical_batch_device_interval,
        ema_new_weight=gradient_noise_ema,
        minimum_effective_observations=minimum_effective_observations,
        minimum_signal_reliability=minimum_signal_reliability,
        target_ratio=critical_batch_target_ratio,
        initial_effective_batch=initial_effective_batch,
        minimum_effective_batch=minimum_effective_batch,
        maximum_effective_batch=maximum_effective_batch,
        maximum_target_change_factor=maximum_target_change_factor,
    )
    sketch = GradientCoordinateSketch(
        trainable_parameters,
        coordinates=critical_batch_config.sketch_coordinates,
        seed=critical_batch_config.sketch_seed,
    )
    critical_batch_estimator = OnlineCriticalBatchEstimator(
        critical_batch_config
    )
    critical_batch_buffer = DeviceObservationBuffer(critical_batch_config)
    metric_buffer = DeviceMetricBuffer(
        critical_batch_config.device_update_interval
    )
    validation_images, validation_parameters = dragonviews.views(
        sheets,
        int(experiment.validation_views),
        int(experiment.side),
        int(experiment.side),
        900 + args.seed,
        device,
    )

    bits_per_token = float(model.quantizer.bits_per_token)
    bytes_per_token = bits_per_token / 8.0
    jpeg_q2_bytes = float(experiment.jpeg_q2_mean_bytes)
    jpeg_q80_bytes = float(experiment.jpeg_q80_mean_bytes)
    protocol = {
        "seed": args.seed,
        "batch": {
            "kind": "buffered_online_gradient_noise_scale",
            "microbatch_kind": adapter.microbatch_kind,
            "microbatch_size": microbatch,
            "measured_probe": namespace_tree(experiment.microbatch_probe),
            "reason": (
                "learned encoder/decoder cost is largely rate-independent; "
                "the former inverse-token heuristic underfilled the GPU"
            ),
        },
        "side": int(experiment.side),
        "aspect_ratio_range": [minimum_aspect, maximum_aspect],
        "budgets": list(budgets),
        "evaluation_budgets": list(budgets),
        "training_token_range": [train_minimum, train_maximum],
        "training_rate_distribution": {
            "kind": "log_uniform_plus_upper_tail",
            "upper_tail_probability": tail_probability,
        },
        "learning_rate": learning_rate,
        "optimizer": {
            "kind": "adamw",
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0.0,
            "gradient_claim": (
                "positive_diagonal_preconditioning_of_exponential_"
                "averages_of_sampled_task_gradients"
            ),
        },
        "bf16": args.bf16,
        "tf32": resolved_tf32 if device.type == "cuda" else False,
        "compile_mode": resolved_compile_mode,
        "compile_dynamic_shapes": resolved_compile_mode != "none",
        "compile_scope": (
            "reversible_transform_forward_forward_with_aux_and_inverse"
            if resolved_compile_mode != "none"
            else "none"
        ),
        "full_codec_compile": (
            "disabled_to_avoid_python_token_budget_recompilation"
        ),
        "device": str(device),
        "codec_architecture": adapter.architecture_protocol(spec),
        "all_budgets": False,
        "monotonic_weight": 0.0,
        "monotonic_margin": 0.0,
        "lr_decay_start": args.minutes * 60.0 * args.lr_decay_start_ratio,
        "lr_final_ratio": args.lr_final_ratio,
        "view_phases": 1,
        "definition_points": 0,
        "definition_weight": 0.0,
        "recovery_weights": recovery_weights,
        "task_objective": (
            "mean_squared_field_reconstruction"
            if not uses_structural_objective
            else "mean_squared_field_reconstruction_plus_declared_recovery_terms"
        ),
        "commitment_weight": commitment_weight,
        "codebook_weight": codebook_weight,
        "sparse_pursuit_weight": sparse_pursuit_weight,
        "amplitude_initialization": adapter.amplitude_initialization,
        "corpus_calibration": bool(adapter.requires_calibration),
        **adapter.field_protocol(),
        "intercode": adapter.intercode_protocol(experiment),
        "token_vocabulary": adapter.token_protocol(model),
        "jpeg_rate_exchange": {
            "measurement_views": 256,
            "measurement_seed": 900,
            "jpeg_encoder": "Pillow optimized 4:2:0",
            "jpeg_q2_mean_bytes": jpeg_q2_bytes,
            "jpeg_q2_tokens": math.ceil(jpeg_q2_bytes / bytes_per_token),
            "jpeg_q80_mean_bytes": jpeg_q80_bytes,
            "jpeg_q80_tokens": math.ceil(jpeg_q80_bytes / bytes_per_token),
        },
        "batch_schedule": {
            "microbatch": microbatch,
            "effective_batch_min": minimum_effective_batch,
            "effective_batch_initial": initial_effective_batch,
            "effective_batch_max": maximum_effective_batch,
            "gradient_clip_norm": gradient_clip_norm,
            "critical_batch": dict(vars(critical_batch_config)),
            "gradient_noise_sketch_coordinates": sketch.coordinates,
            "gradient_noise_sketch_total_coordinates": (
                sketch.total_coordinates
            ),
            "gradient_noise_sketch_sum_estimator_multiplier": (
                sketch.sum_estimator_multiplier
            ),
        },
        "throughput_telemetry": {
            "timing_scope": (
                "data_generation_plus_forward_backward_plus_optimizer"
            ),
            "optimizer_update": (
                "one device-finite effective batch applied by fused AdamW; "
                "attempted and applied counts are recorded separately"
            ),
            "finite_update_training_example": (
                "one image in an effective batch whose finite gradient was "
                "accepted by fused AdamW"
            ),
            "microbatch": (
                "one encoder forward, one decoder forward, and backward"
            ),
            "encoder_nfe": (
                "one full encoder-network forward invocation per microbatch"
            ),
            "decoder_nfe": (
                "one full decoder-network forward invocation per microbatch"
            ),
            "backward_nfe_counted": False,
            "active_token": (
                "one non-padding VQ token position for one training example"
            ),
            "active_component": (
                "one routed nonzero vocabulary component within an active token"
            ),
            "instantaneous_denominator": (
                "one synchronized device-observation interval"
            ),
            "active_cumulative_denominator": (
                "sum of synchronized training intervals"
            ),
            "wallclock_cumulative_denominator": (
                "whole training wallclock including eval and checkpoint I/O"
            ),
            "device_synchronization": (
                "critical-batch statistics and all scalar telemetry remain "
                "device-resident and drain every configured update interval; "
                "fused AdamW skips nonfinite updates using a device predicate"
            ),
            "data_batch_generation": (
                (
                    "one deterministic effective-batch parameter draw and "
                    "one effective-batch renderer call"
                )
                if args.parameter_stream == "effective"
                else (
                    "deterministic legacy microbatch parameter draws "
                    "concatenated before one effective-batch renderer call"
                )
            ),
            "parameter_stream": args.parameter_stream,
            "coefficient_preprocessing_batch": args.batch_preprocess,
            "train_jsonl_every_updates": train_log_every,
            "jsonl_flush_interval_seconds": log_flush_seconds,
            "validation_interval_seconds": validation_interval,
            "target_training_images_per_second": (
                args.target_images_per_second
            ),
            "cuda_graphs": (
                "delegated_to_torch_compile_for_repeated_shapes; a monolithic "
                "graph is invalid because aspect, budget, microbatch, and "
                "critical-batch accumulation count are dynamic"
            ),
            "double_buffer_prefetch": (
                "not used: the next effective batch depends on the current "
                "rate-bin gradient-noise observation, and rendering it on the "
                "training accelerator would contend with the current update"
            ),
        },
        "trajectory_checkpoints": {
            "count": args.trajectory_snapshots,
            "schedule": (
                "uniform_progress_toward_first_active_stopping_condition_"
                "including_initial_and_final"
            ),
            "directory": args.ckpt + ".trajectory",
        },
        "training_evidence": training_evidence_protocol(
            args,
            repository=repository,
        ),
    }

    log_path = telemetry_path(args.out)
    os.makedirs(log_path.parent, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
    trajectory_directory = trajectory_path(args.ckpt)
    protocol["trajectory_checkpoints"]["directory"] = str(
        trajectory_directory
    )
    trajectory_directory.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w")
    model.eval()
    with torch.no_grad():
        initial = evaluate(
            model,
            adapter.scheme,
            validation_images,
            spec,
            budgets,
            recovery_weights=recovery_weights,
            sheets=sheets,
            parameters=validation_parameters,
        )
    setup_seconds = time.perf_counter() - setup_start
    write_json_line(
        log,
        {
            "phase": "initial",
            "step": 0,
            "setup_seconds": round(setup_seconds, 4),
            "parameters": parameter_count,
            **protocol,
            **initial,
        },
        flush=True,
    )

    full_budget = budgets[-1]
    best_full_mse = initial[f"val_mse_{full_budget}"]
    best_full_objective = initial[f"val_objective_{full_budget}"]
    rate_bins = critical_batch_config.rate_bins
    throughput_state = {
        "active_train_seconds": 0.0,
        "optimizer_attempts": 0,
        "optimizer_updates": 0,
        "microbatches": 0,
        "examples": 0,
        "applied_examples": 0,
        "active_tokens": 0,
        "active_components": 0.0,
    }
    initial_checkpoint = checkpoint_payload(
        model,
        adapter=adapter,
        args=args,
        protocol=protocol,
        steps=0,
        images_seen=0,
        seconds=0.0,
        parameters=parameter_count,
        best_full_mse=best_full_mse,
        best_full_objective=best_full_objective,
        critical_states=critical_batch_estimator.state_dict(),
        throughput_state=throughput_state,
        failure=None,
    )
    torch.save(initial_checkpoint, args.ckpt + ".best")
    torch.save(
        initial_checkpoint,
        trajectory_directory / "snapshot_00_step00000000.pt",
    )

    duration = args.minutes * 60.0
    log_flush_interval = min(log_flush_seconds, validation_interval)
    last_log_flush = 0.0
    last_train_log = 0
    next_validation = validation_interval
    train_start = time.perf_counter()
    update = 0
    images_seen = 0
    failure = None
    next_snapshot = 1
    model.train()
    training_model.train()
    interval_timers = []
    interval_start = train_start
    interval_updates = 0
    interval_microbatches = 0
    interval_examples = 0
    interval_active_tokens = 0
    interval_update_contexts = []

    while time.perf_counter() - train_start < duration:
        if args.steps and update >= args.steps:
            break
        elapsed_before = time.perf_counter() - train_start
        decay_start = duration * args.lr_decay_start_ratio
        progress = min(
            1.0,
            max(
                0.0,
                (elapsed_before - decay_start)
                / max(duration - decay_start, spec.norm.eps),
            ),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr_factor = (
            args.lr_final_ratio
            + (1.0 - args.lr_final_ratio) * cosine
        )
        optimizer.param_groups[0]["lr"] = learning_rate * lr_factor

        budget = sample_token_budget(
            update,
            seed=args.seed,
            minimum=train_minimum,
            maximum=train_maximum,
            upper_tail_probability=tail_probability,
        )
        bin_index = rate_bin(
            budget,
            minimum=train_minimum,
            maximum=train_maximum,
            bins=rate_bins,
        )
        critical_report = critical_batch_estimator.report(bin_index)
        requested_effective_batch = max(
            critical_report.target_effective_batch,
            2 * microbatch,
        )
        accumulations = min(
            maximum_effective_batch // microbatch,
            math.ceil(requested_effective_batch / microbatch),
        )
        effective_batch = accumulations * microbatch
        height, width = training_shape(
            int(experiment.side),
            minimum_aspect,
            maximum_aspect,
            update,
        )

        step_timer = AcceleratorStepTimer(device)
        interval_timers.append(step_timer)
        step_timer.mark("start")
        optimizer.zero_grad(set_to_none=True)
        effective_images = render_training_batch(
            sheets,
            microbatch=microbatch,
            accumulations=accumulations,
            height=height,
            width=width,
            seed=args.seed,
            update=update,
            device=device,
            parameter_stream=args.parameter_stream,
        )
        step_timer.mark("rendered")
        if args.batch_preprocess == "effective":
            effective_coefficients = image_to_bricks(
                adapter.field_scheme,
                effective_images,
                spec,
            )
            effective_ordinals = field_names(
                adapter.field_scheme,
                effective_images,
                effective_coefficients,
            )
        else:
            effective_coefficients = None
            effective_ordinals = None
        step_timer.mark("serialized")
        first_gradient = None
        accumulated_two_gradients = None
        metric_totals = torch.zeros(
            len(TRAIN_METRIC_NAMES),
            dtype=torch.float32,
            device=device,
        )
        for micro_step in range(accumulations):
            image_start = micro_step * microbatch
            images = effective_images[
                image_start : image_start + microbatch
            ]
            if effective_coefficients is None:
                coefficients = image_to_bricks(
                    adapter.field_scheme,
                    images,
                    spec,
                )
                ordinals = field_names(
                    adapter.field_scheme,
                    images,
                    coefficients,
                )
            else:
                coefficients = effective_coefficients[
                    image_start : image_start + microbatch
                ]
                ordinals = effective_ordinals
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=args.bf16 and device.type == "cuda",
            ):
                result = training_model(
                    coefficients,
                    ordinals,
                    budget=budget,
                )
                reconstruction = bricks_to_image(
                    adapter.field_scheme,
                    result.reconstruction,
                    tuple(int(size) for size in images.shape[-3:]),
                    spec,
                )
                reconstruction_loss = (
                    reconstruction - images
                ).square().mean()
                recovery = recovery_losses(
                    (
                        reconstruction
                        if uses_structural_objective
                        else reconstruction.detach()
                    ).unsqueeze(0),
                    images,
                    eps=spec.norm.eps,
                )
                structural_loss = (
                    weighted_recovery_loss(
                        recovery,
                        recovery_weights,
                    ).mean()
                    if uses_structural_objective
                    else reconstruction_loss.new_zeros(())
                )
                commitment_residual = adapter.commitment_residual(
                    result.encoding
                )
                codebook_residual = adapter.codebook_residual(
                    result.encoding
                )
                active_components = adapter.active_components(
                    result.encoding
                )
                code_vectors = adapter.code_vectors(result.encoding)
                commitment_loss = (
                    commitment_residual
                    if commitment_weight
                    else commitment_residual.detach()
                ).float().square().mean()
                codebook_loss = (
                    codebook_residual
                    if codebook_weight
                    else codebook_residual.detach()
                ).float().square().mean()
                sparse_pursuit_loss = adapter.sparse_pursuit_loss(
                    model,
                    result.encoding,
                    spec,
                )
                loss = reconstruction_loss + structural_loss
                if commitment_weight:
                    loss = loss + commitment_weight * commitment_loss
                if codebook_weight:
                    loss = loss + codebook_weight * codebook_loss
                if sparse_pursuit_weight:
                    loss = loss + sparse_pursuit_weight * sparse_pursuit_loss
                scaled_loss = loss / accumulations
            scaled_loss.backward()
            if micro_step == 0:
                first_gradient = sketch.read()
            elif micro_step == 1:
                accumulated_two_gradients = sketch.read()
            metric_totals.add_(
                torch.stack(
                    (
                        loss.detach(),
                        reconstruction_loss.detach(),
                        structural_loss.detach(),
                        commitment_loss.detach(),
                        codebook_loss.detach(),
                        sparse_pursuit_loss.detach(),
                        active_components.detach().float().mean(),
                        (
                            commitment_residual.detach().norm()
                            / code_vectors.detach()
                            .norm()
                            .clamp_min(spec.norm.eps)
                        ),
                        *(
                            recovery[name].detach().mean()
                            for name in RECOVERY_WEIGHT_NAMES
                        ),
                    )
                ).float()
            )
        if first_gradient is None or accumulated_two_gradients is None:
            raise RuntimeError(
                "critical-batch measurement requires two microbatches"
            )
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            gradient_clip_norm,
        )
        gradient_statistics = gradient_pair_statistics(
            first_gradient,
            accumulated_two_gradients,
            microbatch_examples=microbatch,
            gradient_multiplier=(
                accumulations * sketch.sum_estimator_multiplier
            ),
        )
        device_metrics = metric_totals.div(accumulations)
        finite_update = torch.isfinite(
            torch.cat(
                (
                    device_metrics,
                    gradient_norm.detach().float().reshape(1),
                )
            )
        ).all()
        clipped_update = gradient_norm.detach() > gradient_clip_norm
        critical_batch_buffer.append(
            gradient_statistics,
            rate_bins=bin_index,
            clipped=clipped_update,
        )
        active_tokens = effective_batch * budget
        metric_buffer.append(
            torch.cat(
                (
                    device_metrics,
                    gradient_norm.detach().float().reshape(1),
                    finite_update.float().reshape(1),
                    clipped_update.float().reshape(1),
                )
            ),
            examples=effective_batch,
            active_tokens=active_tokens,
        )
        interval_update_contexts.append(
            {
                "step": update + 1,
                "budget": budget,
                "shape": [height, width],
                "rate_bin": bin_index,
                "effective_batch": effective_batch,
                "gradient_accumulations": accumulations,
            }
        )
        step_timer.mark("trained")
        del effective_images, effective_coefficients
        step_timer.mark("diagnostics")
        safe_optimizer_step(
            optimizer,
            finite_update,
            device=device,
        )
        step_timer.mark("optimized")
        update += 1
        images_seen += effective_batch
        interval_updates += 1
        interval_microbatches += accumulations
        interval_examples += effective_batch
        interval_active_tokens += active_tokens

        # No unconditional synchronize: both compact device buffers drain at
        # the configured cadence. The first copy waits for all queued updates;
        # the second is then a tiny already-ready transfer.
        if not metric_buffer.ready:
            continue
        drain_start = time.perf_counter()
        metric_payload = metric_buffer.drain()
        critical_observations = critical_batch_buffer.drain()
        drain_end = time.perf_counter()
        if metric_payload is None:
            raise RuntimeError("ready metric buffer failed to drain")
        metric_rows, example_weights, active_token_weights = metric_payload
        interval_summary = summarize_metric_rows(
            metric_rows,
            example_weights,
            active_token_weights,
        )
        critical_batch_estimator.update_many(critical_observations)
        critical_report = critical_batch_estimator.report(bin_index)
        interval_seconds = drain_end - interval_start
        phase_seconds = {}
        for timer in interval_timers:
            for name, value in timer.durations().items():
                phase_seconds[name] = phase_seconds.get(name, 0.0) + value
        phase_seconds["periodic_device_drain_wall_seconds"] = (
            drain_end - drain_start
        )
        phase_seconds["unattributed_host_seconds"] = max(
            0.0,
            interval_seconds
            - phase_seconds["accelerator_timeline_seconds"],
        )
        bottleneck_phase, bottleneck_seconds = max(
            (
                (name, value)
                for name, value in phase_seconds.items()
                if name
                not in (
                    "accelerator_timeline_seconds",
                    "periodic_device_drain_wall_seconds",
                )
            ),
            key=lambda item: item[1],
        )
        metric_means = interval_summary["metric_means"]
        finite_updates = interval_summary["finite_updates"]
        if finite_updates != interval_updates:
            failure = "nonfinite_training_update"
        if len(interval_update_contexts) != len(
            interval_summary["update_health"]
        ):
            raise RuntimeError(
                "update contexts and device metric rows lost alignment"
            )
        interval_update_health = [
            context | health
            for context, health in zip(
                interval_update_contexts,
                interval_summary["update_health"],
            )
        ]
        throughput_state["active_train_seconds"] += interval_seconds
        throughput_state["optimizer_attempts"] += interval_updates
        throughput_state["optimizer_updates"] += finite_updates
        throughput_state["microbatches"] += interval_microbatches
        throughput_state["examples"] += interval_examples
        if interval_summary["attempted_examples"] != interval_examples:
            raise RuntimeError(
                "device metric rows and attempted-example telemetry "
                "lost alignment"
            )
        interval_applied_examples = interval_summary["applied_examples"]
        throughput_state["applied_examples"] += interval_applied_examples
        throughput_state["active_tokens"] += interval_active_tokens
        throughput_state["active_components"] += interval_summary[
            "active_components"
        ]
        instantaneous_rates = throughput_rates(
            seconds=interval_seconds,
            optimizer_updates=finite_updates,
            microbatches=interval_microbatches,
            examples=interval_examples,
            applied_examples=interval_applied_examples,
            active_tokens=interval_active_tokens,
            active_components=interval_summary["active_components"],
        )
        active_cumulative_rates = throughput_rates(
            seconds=throughput_state["active_train_seconds"],
            optimizer_updates=throughput_state["optimizer_updates"],
            microbatches=throughput_state["microbatches"],
            examples=throughput_state["examples"],
            applied_examples=throughput_state["applied_examples"],
            active_tokens=throughput_state["active_tokens"],
            active_components=throughput_state["active_components"],
        )
        elapsed = time.perf_counter() - train_start
        wallclock_cumulative_rates = throughput_rates(
            seconds=max(elapsed, spec.norm.eps),
            optimizer_updates=throughput_state["optimizer_updates"],
            microbatches=throughput_state["microbatches"],
            examples=throughput_state["examples"],
            applied_examples=throughput_state["applied_examples"],
            active_tokens=throughput_state["active_tokens"],
            active_components=throughput_state["active_components"],
        )
        row = {
            "phase": "train",
            "step": update,
            "seconds": round(elapsed, 4),
            "images_seen": images_seen,
            "images_per_second": round(
                images_seen / max(elapsed, spec.norm.eps),
                4,
            ),
            "synchronized_interval_seconds": round(interval_seconds, 6),
            "interval_updates": interval_updates,
            "interval_finite_updates": finite_updates,
            "interval_clipped_updates": interval_summary["clipped_updates"],
            "interval_update_health": interval_update_health,
            **{
                name: round(value, 6)
                for name, value in phase_seconds.items()
            },
            **{
                name: round(value, 6)
                for name, value in instantaneous_rates.items()
            },
            "target_images_per_second": args.target_images_per_second,
            "target_images_per_second_fraction": round(
                instantaneous_rates["training_examples_per_second"]
                / args.target_images_per_second,
                6,
            ),
            "bottleneck_phase": bottleneck_phase,
            "bottleneck_fraction": round(
                bottleneck_seconds / max(interval_seconds, spec.norm.eps),
                6,
            ),
            **{
                f"active_cumulative_{name}": round(value, 6)
                for name, value in active_cumulative_rates.items()
            },
            **{
                f"wallclock_cumulative_{name}": round(value, 6)
                for name, value in wallclock_cumulative_rates.items()
            },
            "budget": budget,
            "nominal_bytes": round(budget * bytes_per_token, 3),
            "shape": [height, width],
            "rate_bin": bin_index,
            "microbatch": microbatch,
            "gradient_accumulations": accumulations,
            "effective_batch": effective_batch,
            "requested_effective_batch": requested_effective_batch,
            "next_effective_batch_target": (
                critical_report.target_effective_batch
            ),
            "critical_batch": critical_report.as_dict(),
            "critical_batch_by_rate_bin": [
                critical_batch_estimator.report(index).as_dict()
                for index in range(rate_bins)
            ],
            "gradient_norm_mean": interval_summary["gradient_norm_mean"],
            "gradient_norm_max": interval_summary["gradient_norm_max"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "peak_memory_gib": (
                round(
                    torch.cuda.max_memory_allocated(device) / 2**30,
                    4,
                )
                if device.type == "cuda"
                else None
            ),
            **metric_means,
        }

        validated = elapsed >= next_validation
        if validated:
            model.eval()
            with torch.no_grad():
                validation = evaluate(
                    model,
                    adapter.scheme,
                    validation_images,
                    spec,
                    budgets,
                    recovery_weights=recovery_weights,
                    sheets=sheets,
                    parameters=validation_parameters,
                )
            model.train()
            row.update(validation)
            full_mse = validation[f"val_mse_{full_budget}"]
            full_objective = validation[
                f"val_objective_{full_budget}"
            ]
            if full_objective < best_full_objective:
                best_full_mse = full_mse
                best_full_objective = full_objective
                torch.save(
                    checkpoint_payload(
                        model,
                        adapter=adapter,
                        args=args,
                        protocol=protocol,
                        steps=update,
                        images_seen=images_seen,
                        seconds=elapsed,
                        parameters=parameter_count,
                        best_full_mse=best_full_mse,
                        best_full_objective=best_full_objective,
                        critical_states=(
                            critical_batch_estimator.state_dict()
                        ),
                        throughput_state=throughput_state,
                        failure=None,
                    ),
                    args.ckpt + ".best",
                )
                row["best_checkpoint"] = True
            while next_validation <= elapsed:
                next_validation += validation_interval
        if failure is not None:
            row["gradient_failure_report"] = (
                post_clip_gradient_failure_report(
                    named_trainable_parameters
                )
            )
        should_log = (
            update - last_train_log >= train_log_every
            or validated
            or failure is not None
        )
        if should_log:
            flush_log = (
                validated
                or elapsed - last_log_flush >= log_flush_interval
            )
            write_json_line(
                log,
                row,
                flush=flush_log,
            )
            if flush_log:
                last_log_flush = elapsed
            last_train_log = update
        stopping_progress = max(
            elapsed / duration,
            (
                update / args.steps
                if args.steps > 0
                else 0.0
            ),
        )
        while (
            next_snapshot < args.trajectory_snapshots - 1
            and stopping_progress
            >= next_snapshot / (args.trajectory_snapshots - 1)
        ):
            torch.save(
                checkpoint_payload(
                    model,
                    adapter=adapter,
                    args=args,
                    protocol=protocol,
                    steps=update,
                    images_seen=images_seen,
                    seconds=elapsed,
                    parameters=parameter_count,
                    best_full_mse=best_full_mse,
                    best_full_objective=best_full_objective,
                    critical_states=critical_batch_estimator.state_dict(),
                    throughput_state=throughput_state,
                    failure=None,
                ),
                trajectory_directory
                / (
                    f"snapshot_{next_snapshot:02d}_"
                    f"step{update:08d}.pt"
                ),
            )
            next_snapshot += 1
        interval_timers = []
        interval_updates = 0
        interval_microbatches = 0
        interval_examples = 0
        interval_active_tokens = 0
        interval_update_contexts = []
        interval_start = time.perf_counter()
        if failure is not None:
            break

    if len(metric_buffer):
        metric_payload = metric_buffer.drain(force=True)
        critical_observations = critical_batch_buffer.drain(force=True)
        if metric_payload is None:
            raise RuntimeError("pending metric buffer failed to drain")
        metric_rows, example_weights, active_token_weights = metric_payload
        pending_summary = summarize_metric_rows(
            metric_rows,
            example_weights,
            active_token_weights,
        )
        critical_batch_estimator.update_many(critical_observations)
        pending_seconds = time.perf_counter() - interval_start
        finite_updates = pending_summary["finite_updates"]
        throughput_state["active_train_seconds"] += pending_seconds
        throughput_state["optimizer_attempts"] += interval_updates
        throughput_state["optimizer_updates"] += finite_updates
        throughput_state["microbatches"] += interval_microbatches
        throughput_state["examples"] += interval_examples
        if pending_summary["attempted_examples"] != interval_examples:
            raise RuntimeError(
                "pending device metric rows and attempted-example telemetry "
                "lost alignment"
            )
        throughput_state["applied_examples"] += pending_summary[
            "applied_examples"
        ]
        throughput_state["active_tokens"] += interval_active_tokens
        throughput_state["active_components"] += pending_summary[
            "active_components"
        ]
        if finite_updates != interval_updates:
            failure = failure or "nonfinite_training_update"

    elapsed = time.perf_counter() - train_start
    final_throughput = {}
    if throughput_state["optimizer_updates"]:
        final_throughput = throughput_rates(
            seconds=throughput_state["active_train_seconds"],
            optimizer_updates=throughput_state["optimizer_updates"],
            microbatches=throughput_state["microbatches"],
            examples=throughput_state["examples"],
            applied_examples=throughput_state["applied_examples"],
            active_tokens=throughput_state["active_tokens"],
            active_components=throughput_state["active_components"],
        )
        final_throughput.update(
            {
                f"wallclock_cumulative_{name}": value
                for name, value in throughput_rates(
                    seconds=max(elapsed, spec.norm.eps),
                    optimizer_updates=throughput_state["optimizer_updates"],
                    microbatches=throughput_state["microbatches"],
                    examples=throughput_state["examples"],
                    applied_examples=throughput_state[
                        "applied_examples"
                    ],
                    active_tokens=throughput_state["active_tokens"],
                    active_components=throughput_state["active_components"],
                ).items()
            }
        )
        final_throughput["target_images_per_second_fraction"] = (
            final_throughput["training_examples_per_second"]
            / args.target_images_per_second
        )
    model.eval()
    with torch.no_grad():
        final = evaluate(
            model,
            adapter.scheme,
            validation_images,
            spec,
            budgets,
            recovery_weights=recovery_weights,
            sheets=sheets,
            parameters=validation_parameters,
        )
    full_mse = final[f"val_mse_{full_budget}"]
    full_objective = final[f"val_objective_{full_budget}"]
    if full_objective < best_full_objective:
        best_full_mse = full_mse
        best_full_objective = full_objective
        torch.save(
            checkpoint_payload(
                model,
                adapter=adapter,
                args=args,
                protocol=protocol,
                steps=update,
                images_seen=images_seen,
                seconds=elapsed,
                parameters=parameter_count,
                best_full_mse=best_full_mse,
                best_full_objective=best_full_objective,
                critical_states=critical_batch_estimator.state_dict(),
                throughput_state=throughput_state,
                failure=failure,
            ),
            args.ckpt + ".best",
        )
    final_checkpoint = checkpoint_payload(
        model,
        adapter=adapter,
        args=args,
        protocol=protocol,
        steps=update,
        images_seen=images_seen,
        seconds=elapsed,
        parameters=parameter_count,
        best_full_mse=best_full_mse,
        best_full_objective=best_full_objective,
        critical_states=critical_batch_estimator.state_dict(),
        throughput_state=throughput_state,
        failure=failure,
    )
    torch.save(final_checkpoint, args.ckpt)
    while next_snapshot < args.trajectory_snapshots - 1:
        catchup_checkpoint = dict(final_checkpoint)
        catchup_checkpoint["trajectory_requested_fraction"] = (
            next_snapshot / (args.trajectory_snapshots - 1)
        )
        catchup_checkpoint["trajectory_catchup_at_final"] = True
        torch.save(
            catchup_checkpoint,
            trajectory_directory
            / (
                f"snapshot_{next_snapshot:02d}_"
                f"step{update:08d}.pt"
            ),
        )
        next_snapshot += 1
    torch.save(
        final_checkpoint,
        trajectory_directory
        / (
            f"snapshot_{args.trajectory_snapshots - 1:02d}_"
            f"step{update:08d}.pt"
        ),
    )
    write_json_line(
        log,
        {
            "phase": "final",
            "step": update,
            "seconds": round(elapsed, 4),
            "images_seen": images_seen,
            "failure": failure,
            "throughput_state": throughput_state,
            "critical_batch_by_rate_bin": [
                critical_batch_estimator.report(index).as_dict()
                for index in range(rate_bins)
            ],
            **{
                name: round(value, 6)
                for name, value in final_throughput.items()
            },
            **protocol,
            **final,
        },
        flush=True,
    )
    log.close()
    if not is_training_worker():
        print(
            json.dumps(
                {
                    "scheme": adapter.scheme,
                    "steps": update,
                    "images_seen": images_seen,
                    "seconds": round(elapsed, 3),
                    "parameters": parameter_count,
                    "failure": failure,
                    "throughput_state": throughput_state,
                    "peak_memory_gib": (
                        round(
                            torch.cuda.max_memory_allocated(device) / 2**30,
                            4,
                        )
                        if device.type == "cuda"
                        else None
                    ),
                    **{
                        key: round(value, 6)
                        for key, value in final_throughput.items()
                    },
                    **{
                        key: round(value, 6)
                        for key, value in final.items()
                    },
                },
                indent=1,
            )
        )
    return 0 if failure is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
