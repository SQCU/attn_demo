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
from codec.image_losses import recovery_losses                           # noqa: E402
from codec.spec import load                                              # noqa: E402
from tools.train_codex_codecs import (                                   # noqa: E402
    bricks_to_image,
    evaluate,
    field_names,
    image_to_bricks,
    training_shape,
    weighted_recovery_loss,
    write_json_line,
)


RECOVERY_WEIGHT_NAMES = {
    "centered_nmse": "centered_weight",
    "coarse_nmse": "coarse_weight",
    "chroma_nmse": "chroma_weight",
    "chroma_covariance_nmse": "chroma_covariance_weight",
    "gradient_nmse": "gradient_weight",
}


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


def microbatch_for_budget(
    budget: int,
    *,
    token_capacity: int,
    minimum: int,
    maximum: int,
) -> int:
    return min(
        maximum,
        max(minimum, token_capacity // max(1, budget)),
    )


class GradientSketch:
    """Uniform deterministic coordinate sketch of the accumulated gradient."""

    def __init__(self, parameters, coordinates: int):
        self.parameters = [
            parameter
            for parameter in parameters
            if parameter.requires_grad
        ]
        total = sum(parameter.numel() for parameter in self.parameters)
        if total <= 0 or coordinates <= 0:
            raise ValueError("gradient sketch needs parameters and coordinates")
        self.stride = max(1, math.ceil(total / coordinates))
        self.selections = []
        global_position = 0
        for parameter in self.parameters:
            first = (-global_position) % self.stride
            count = (
                0
                if first >= parameter.numel()
                else 1 + (parameter.numel() - 1 - first) // self.stride
            )
            self.selections.append((parameter, first, count))
            global_position += parameter.numel()
        self.coordinates = sum(count for _, _, count in self.selections)

    def read(self) -> torch.Tensor:
        pieces = []
        for parameter, first, count in self.selections:
            if not count:
                continue
            if parameter.grad is None:
                pieces.append(
                    parameter.new_zeros(count, dtype=torch.float32)
                )
            else:
                pieces.append(
                    parameter.grad.reshape(-1)[first :: self.stride].float()
                )
        return torch.cat(pieces).detach()


def update_critical_batch(
    state: dict,
    first_gradient: torch.Tensor,
    accumulated_two_gradients: torch.Tensor,
    *,
    microbatch: int,
    ema: float,
    target_ratio: float,
    minimum_effective_batch: int,
    maximum_effective_batch: int,
) -> dict:
    second_gradient = accumulated_two_gradients - first_gradient
    signal_observation = float(
        torch.dot(first_gradient, second_gradient).clamp_min(1e-20)
    )
    noise_observation = float(
        (first_gradient - second_gradient).square().sum().mul(0.5)
    ) * microbatch
    if state["signal"] is None:
        signal = signal_observation
        noise = noise_observation
    else:
        signal = (1.0 - ema) * state["signal"] + ema * signal_observation
        noise = (1.0 - ema) * state["noise"] + ema * noise_observation
    critical = noise / max(signal, 1e-20)
    proposed = max(
        minimum_effective_batch,
        target_ratio * critical,
    )
    proposed = 2 ** int(round(math.log2(max(1.0, proposed))))
    proposed = min(maximum_effective_batch, max(minimum_effective_batch, proposed))
    previous = int(state["target"])
    target = min(previous * 2, max(max(1, previous // 2), proposed))
    state.update(
        {
            "signal": signal,
            "noise": noise,
            "critical_batch": critical,
            "target": int(target),
            "observations": int(state["observations"]) + 1,
        }
    )
    return state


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
    raw_vectors = []
    model.eval()
    with torch.no_grad():
        for start in range(0, calibration.shape[0], batch):
            raw_vectors.append(
                model.analysis(
                    calibration[start : start + batch],
                    ordinals,
                    code_count=int(spec.experiment.train_token_max),
                )
            )
    model.intercode.set_axis_scales_(torch.cat(raw_vectors))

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


def checkpoint_payload(
    model,
    *,
    args,
    protocol,
    steps,
    images_seen,
    seconds,
    parameters,
    best_full_mse,
    best_full_objective,
    critical_states,
    failure,
):
    return {
        "scheme": "codex_iii",
        "config": args.config,
        "model": model.state_dict(),
        "steps": steps,
        "images_seen": images_seen,
        "seconds": seconds,
        "parameters": parameters,
        "amplitudes": model.quantizer.amplitudes.detach().cpu(),
        "best_full_mse": best_full_mse,
        "best_full_objective": best_full_objective,
        "critical_batch_state": critical_states,
        "failure": failure,
        **protocol,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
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

    setup_start = time.perf_counter()
    device = torch.device(args.device)
    spec = load(args.config)
    experiment = spec.experiment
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
    commitment_weight = float(experiment.commitment_weight)
    codebook_weight = float(experiment.codebook_weight)
    sparse_pursuit_weight = float(experiment.sparse_pursuit_weight)

    torch.manual_seed(args.seed)
    sheets = dragonviews.sheet_pool(6, 500 + args.seed, device)
    calibration_images, _ = dragonviews.views(
        sheets,
        int(experiment.calibration_views),
        int(experiment.side),
        int(experiment.side),
        700 + args.seed,
        device,
    )
    calibration = image_to_bricks("codex_iii", calibration_images, spec)
    amplitudes = initial_amplitudes(calibration, spec)
    torch.manual_seed(args.seed)
    model = CodexIIICodec(spec, 2, amplitudes).to(device)
    calibration_ordinals = field_names(
        "codex_iii",
        calibration_images,
        calibration,
    )
    calibrate_code_vocabulary(
        model,
        calibration,
        calibration_ordinals,
        spec,
    )
    del calibration, calibration_images

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        fused=device.type == "cuda",
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sketch = GradientSketch(
        model.parameters(),
        int(experiment.gradient_noise_sketch_coordinates),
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
            "kind": "online_gradient_noise_scale",
            "microbatch_kind": "inverse_token_activation_budget",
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
        "learning_rate": args.lr,
        "bf16": args.bf16,
        "device": str(device),
        "all_budgets": False,
        "monotonic_weight": 0.0,
        "monotonic_margin": 0.0,
        "lr_decay_start": args.minutes * 60.0 * args.lr_decay_start_ratio,
        "lr_final_ratio": args.lr_final_ratio,
        "view_phases": 1,
        "definition_points": 0,
        "definition_weight": 0.0,
        "recovery_weights": recovery_weights,
        "commitment_weight": commitment_weight,
        "codebook_weight": codebook_weight,
        "sparse_pursuit_weight": sparse_pursuit_weight,
        "amplitude_initialization": "initial_encoder_code_vector_quantiles",
        "coefficient_serialization": (
            "cdf_9_7_packed_plane_morton_rank_coarse_to_fine"
        ),
        "decoder_coefficient_order": (
            "cdf_9_7_packed_plane_morton_rank_coarse_to_fine"
        ),
        "code_order_semantics": None,
        "intercode": {
            "kind": "paired_bounded_radial_log_sqrt",
            "magnitude_preserving": True,
            "zero_exact": True,
            "per_input_scale": False,
            "axis_units": (
                "calibrated_learned_per_token_per_axis_rms"
            ),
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
        },
        "token_vocabulary": {
            "rows": model.quantizer.vocabulary_size,
            "bits_per_token": bits_per_token,
            "bytes_per_token": bytes_per_token,
            "stream_rank": 2,
            "embedding_factorization": "variable_support_sparse_E_equals_C_B",
            "components_per_embedding_row": (
                model.quantizer.components_per_token
            ),
            "component_entries": model.quantizer.component_entries,
            "support_policy": "learned_variable_support_with_exact_zero",
            "maximum_active_components": (
                model.quantizer.vocabulary.max_components
            ),
            "per_input_scale": False,
        },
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
            "microbatch_token_capacity": int(
                experiment.microbatch_token_capacity
            ),
            "microbatch_range": [
                int(experiment.microbatch_min),
                int(experiment.microbatch_max),
            ],
            "effective_batch_initial": int(
                experiment.effective_batch_initial
            ),
            "effective_batch_max": int(experiment.effective_batch_max),
            "critical_batch_target_ratio": float(
                experiment.critical_batch_target_ratio
            ),
            "gradient_noise_ema": float(experiment.gradient_noise_ema),
            "gradient_noise_rate_bins": int(
                experiment.gradient_noise_rate_bins
            ),
            "gradient_noise_sketch_coordinates": sketch.coordinates,
        },
        "trajectory_checkpoints": {
            "count": args.trajectory_snapshots,
            "schedule": "uniform_training_wallclock_including_initial_and_final",
            "directory": args.ckpt + ".trajectory",
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
    trajectory_directory = Path(args.ckpt + ".trajectory")
    trajectory_directory.mkdir(parents=True, exist_ok=True)
    log = open(args.out, "w")
    model.eval()
    with torch.no_grad():
        initial = evaluate(
            model,
            "codex_iii",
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
    )

    full_budget = budgets[-1]
    best_full_mse = initial[f"val_mse_{full_budget}"]
    best_full_objective = initial[f"val_objective_{full_budget}"]
    rate_bins = int(experiment.gradient_noise_rate_bins)
    critical_states = {
        str(index): {
            "signal": None,
            "noise": None,
            "critical_batch": None,
            "target": int(experiment.effective_batch_initial),
            "observations": 0,
        }
        for index in range(rate_bins)
    }
    initial_checkpoint = checkpoint_payload(
        model,
        args=args,
        protocol=protocol,
        steps=0,
        images_seen=0,
        seconds=0.0,
        parameters=parameter_count,
        best_full_mse=best_full_mse,
        best_full_objective=best_full_objective,
        critical_states=critical_states,
        failure=None,
    )
    torch.save(initial_checkpoint, args.ckpt + ".best")
    torch.save(
        initial_checkpoint,
        trajectory_directory / "snapshot_00_step00000000.pt",
    )

    duration = args.minutes * 60.0
    validation_interval = float(experiment.validation_interval_seconds)
    next_validation = validation_interval
    train_start = time.perf_counter()
    update = 0
    images_seen = 0
    failure = None
    next_snapshot = 1
    model.train()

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
        optimizer.param_groups[0]["lr"] = args.lr * lr_factor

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
        microbatch = microbatch_for_budget(
            budget,
            token_capacity=int(experiment.microbatch_token_capacity),
            minimum=int(experiment.microbatch_min),
            maximum=int(experiment.microbatch_max),
        )
        state = critical_states[str(bin_index)]
        requested_effective_batch = max(
            int(state["target"]),
            2 * microbatch,
        )
        accumulations = math.ceil(requested_effective_batch / microbatch)
        effective_batch = accumulations * microbatch
        height, width = training_shape(
            int(experiment.side),
            minimum_aspect,
            maximum_aspect,
            update,
        )

        optimizer.zero_grad(set_to_none=True)
        first_gradient = None
        accumulated_two_gradients = None
        micro_records = []
        for micro_step in range(accumulations):
            view_seed = (
                args.seed * 10_000_000
                + update * 10_000
                + micro_step * 100
            )
            images, _ = dragonviews.views(
                sheets,
                microbatch,
                height,
                width,
                view_seed,
                device,
            )
            coefficients = image_to_bricks("codex_iii", images, spec)
            ordinals = field_names(
                "codex_iii",
                images,
                coefficients,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=args.bf16 and device.type == "cuda",
            ):
                result = model(coefficients, ordinals, budget=budget)
                reconstruction = bricks_to_image(
                    "codex_iii",
                    result.reconstruction,
                    tuple(int(size) for size in images.shape[-3:]),
                    spec,
                )
                reconstruction_loss = (
                    reconstruction - images
                ).square().mean()
                recovery = recovery_losses(
                    reconstruction.unsqueeze(0),
                    images,
                    eps=spec.norm.eps,
                )
                structural_loss = weighted_recovery_loss(
                    recovery,
                    recovery_weights,
                ).mean()
                commitment_loss = (
                    result.encoding.residual.float().square().mean()
                )
                codebook_loss = (
                    result.encoding.codebook_residual.float().square().mean()
                )
                sparse_pursuit_loss = model.intercode.sparse_pursuit_loss(
                    result.encoding.analysis_vectors,
                    active=int(spec.codebook.max_components),
                )
                loss = (
                    reconstruction_loss
                    + structural_loss
                    + commitment_weight * commitment_loss
                    + codebook_weight * codebook_loss
                    + sparse_pursuit_weight * sparse_pursuit_loss
                )
                scaled_loss = loss / accumulations
            if not bool(torch.isfinite(scaled_loss)):
                failure = "nonfinite_loss"
                break
            scaled_loss.backward()
            if micro_step == 0:
                first_gradient = sketch.read()
            elif micro_step == 1:
                accumulated_two_gradients = sketch.read()
            micro_records.append(
                {
                    "loss": loss.detach(),
                    "reconstruction_loss": reconstruction_loss.detach(),
                    "structural_loss": structural_loss.detach(),
                    "commitment_loss": commitment_loss.detach(),
                    "codebook_loss": codebook_loss.detach(),
                    "sparse_pursuit_loss": sparse_pursuit_loss.detach(),
                    "active_components": (
                        result.encoding.active_components.detach().float().mean()
                    ),
                    "relative_quantization_error": (
                        result.encoding.residual.detach().norm()
                        / result.encoding.code_vectors.detach().norm().clamp_min(
                            spec.norm.eps
                        )
                    ),
                    **{
                        name: values.detach().mean()
                        for name, values in recovery.items()
                    },
                }
            )
        if failure is not None:
            optimizer.zero_grad(set_to_none=True)
            break

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )
        if not bool(torch.isfinite(gradient_norm)):
            failure = "nonfinite_gradient"
            optimizer.zero_grad(set_to_none=True)
            break
        optimizer.step()
        update += 1
        images_seen += effective_batch

        state = update_critical_batch(
            state,
            first_gradient,
            accumulated_two_gradients,
            microbatch=microbatch,
            ema=float(experiment.gradient_noise_ema),
            target_ratio=float(experiment.critical_batch_target_ratio),
            minimum_effective_batch=2 * microbatch,
            maximum_effective_batch=int(experiment.effective_batch_max),
        )
        critical_states[str(bin_index)] = state
        elapsed = time.perf_counter() - train_start
        metric_means = {
            name: float(
                torch.stack([record[name] for record in micro_records]).mean()
            )
            for name in micro_records[0]
        }
        row = {
            "phase": "train",
            "step": update,
            "seconds": round(elapsed, 4),
            "images_seen": images_seen,
            "images_per_second": round(
                images_seen / max(elapsed, spec.norm.eps),
                4,
            ),
            "budget": budget,
            "nominal_bytes": round(budget * bytes_per_token, 3),
            "shape": [height, width],
            "rate_bin": bin_index,
            "microbatch": microbatch,
            "gradient_accumulations": accumulations,
            "effective_batch": effective_batch,
            "next_effective_batch_target": state["target"],
            "critical_batch_estimate": round(state["critical_batch"], 4),
            "gradient_noise_signal_ema": state["signal"],
            "gradient_noise_trace_ema": state["noise"],
            "gradient_norm": float(gradient_norm),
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

        if elapsed >= next_validation:
            model.eval()
            with torch.no_grad():
                validation = evaluate(
                    model,
                    "codex_iii",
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
                        args=args,
                        protocol=protocol,
                        steps=update,
                        images_seen=images_seen,
                        seconds=elapsed,
                        parameters=parameter_count,
                        best_full_mse=best_full_mse,
                        best_full_objective=best_full_objective,
                        critical_states=critical_states,
                        failure=None,
                    ),
                    args.ckpt + ".best",
                )
                row["best_checkpoint"] = True
            while next_validation <= elapsed:
                next_validation += validation_interval
        write_json_line(log, row)
        crossed_snapshot = None
        while (
            next_snapshot < args.trajectory_snapshots - 1
            and elapsed
            >= duration
            * next_snapshot
            / (args.trajectory_snapshots - 1)
        ):
            crossed_snapshot = next_snapshot
            next_snapshot += 1
        if crossed_snapshot is not None:
            torch.save(
                checkpoint_payload(
                    model,
                    args=args,
                    protocol=protocol,
                    steps=update,
                    images_seen=images_seen,
                    seconds=elapsed,
                    parameters=parameter_count,
                    best_full_mse=best_full_mse,
                    best_full_objective=best_full_objective,
                    critical_states=critical_states,
                    failure=None,
                ),
                trajectory_directory
                / (
                    f"snapshot_{crossed_snapshot:02d}_"
                    f"step{update:08d}.pt"
                ),
            )

    elapsed = time.perf_counter() - train_start
    model.eval()
    with torch.no_grad():
        final = evaluate(
            model,
            "codex_iii",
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
                args=args,
                protocol=protocol,
                steps=update,
                images_seen=images_seen,
                seconds=elapsed,
                parameters=parameter_count,
                best_full_mse=best_full_mse,
                best_full_objective=best_full_objective,
                critical_states=critical_states,
                failure=failure,
            ),
            args.ckpt + ".best",
        )
    final_checkpoint = checkpoint_payload(
        model,
        args=args,
        protocol=protocol,
        steps=update,
        images_seen=images_seen,
        seconds=elapsed,
        parameters=parameter_count,
        best_full_mse=best_full_mse,
        best_full_objective=best_full_objective,
        critical_states=critical_states,
        failure=failure,
    )
    torch.save(final_checkpoint, args.ckpt)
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
            **protocol,
            **final,
        },
    )
    log.close()
    print(
        json.dumps(
            {
                "scheme": "codex_iii",
                "steps": update,
                "images_seen": images_seen,
                "seconds": round(elapsed, 3),
            "parameters": parameter_count,
            "failure": failure,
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
                    for key, value in final.items()
                },
            },
            indent=1,
        )
    )
    return 0 if failure is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
