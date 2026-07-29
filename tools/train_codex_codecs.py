import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dragonviews                                                       # noqa: E402
import serializer                                                        # noqa: E402
from codec.codex_experiment import (                                     # noqa: E402
    CodexICodec,
    CodexIScanCodec,
    CodexIICodec,
    CodexIIHouseholderCodec,
    CodexIIMortonCodec,
    CodexIIICodec,
    calibrated_amplitudes,
    raw_bricks,
    raw_image,
)
from codec.device_metrics import transfer_scalars                        # noqa: E402
from codec.householder_basis import (                                   # noqa: E402
    HouseholderBasis,
    principal_householder_vectors,
    progressive_coordinates,
)
from codec.image_losses import recovery_losses                           # noqa: E402
from codec.rectangular_field import (                                   # noqa: E402
    field_layout,
    field_to_raster,
    raster_to_field,
)
from codec.spec import load                                              # noqa: E402
from codec.token_autoencoder import TokenAutoencoderCodec                # noqa: E402
from codec.training_evidence import (                                    # noqa: E402
    add_training_evidence_arguments,
    coordinate_training,
    is_training_worker,
    telemetry_path,
    training_evidence_protocol,
    trajectory_path,
)


RECOVERY_WEIGHT_ARGUMENTS = {
    "centered_nmse": "centered_weight",
    "coarse_nmse": "coarse_weight",
    "chroma_nmse": "chroma_weight",
    "chroma_covariance_nmse": "chroma_covariance_weight",
    "gradient_nmse": "gradient_weight",
}

_ORDINAL_CACHE_LIMIT = 64
_ORDINAL_CACHE = {}


def cached_field_ordinals(length, device):
    """Reuse Morton rank tensors without synchronizing validation each step."""
    key = (int(length), str(torch.device(device)))
    ordinals = _ORDINAL_CACHE.get(key)
    if ordinals is not None:
        # Refresh insertion order so the bounded dictionary behaves as LRU.
        del _ORDINAL_CACHE[key]
        _ORDINAL_CACHE[key] = ordinals
        return ordinals
    if len(_ORDINAL_CACHE) >= _ORDINAL_CACHE_LIMIT:
        del _ORDINAL_CACHE[next(iter(_ORDINAL_CACHE))]
    # Validation calls this cache from inference mode, while the same immutable
    # index is reused later by an autograd-enabled training step. Construct the
    # cached tensor outside inference mode so index_select may save it for
    # backward; its values and device placement are unchanged.
    with torch.inference_mode(False):
        ordinals = torch.arange(
            key[0],
            dtype=torch.int64,
            device=device,
        )
    _ORDINAL_CACHE[key] = ordinals
    return ordinals


def image_to_bricks(scheme, images, spec):
    if scheme == "token_ae":
        return raster_to_field(images)[0]
    if scheme in ("codex_i", "codex_i_scan", "codex_iii", "codex_iv"):
        return serializer.useful_serializer(images, spec.field.levels)
    cells = spec.width.brick // images.shape[-3]
    return raw_bricks(images, cells)


def bricks_to_image(scheme, bricks, shape, spec):
    if scheme == "token_ae":
        channels, height, width = shape
        layout = field_layout(
            height=height,
            width=width,
            channels=channels,
            device=bricks.device,
            dtype=bricks.dtype,
        )
        return field_to_raster(bricks, layout)
    if scheme in ("codex_i", "codex_i_scan", "codex_iii", "codex_iv"):
        return serializer.useful_deserializer(bricks, shape, spec.field.levels)
    return raw_image(bricks, shape)


def field_names(scheme, images, bricks):
    if scheme == "token_ae":
        return field_layout(
            height=int(images.shape[-2]),
            width=int(images.shape[-1]),
            channels=int(images.shape[-3]),
            device=images.device,
            dtype=images.dtype,
        )
    return cached_field_ordinals(bricks.shape[1], bricks.device)


def training_shape(side, minimum_aspect, maximum_aspect, step):
    """Constant-area rectangular curriculum, log-uniform in width / height."""
    if side <= 0:
        raise ValueError("the reference side must be positive")
    if (
        minimum_aspect <= 0.0
        or maximum_aspect < minimum_aspect
    ):
        raise ValueError("aspect ratio bounds must satisfy 0 < min <= max")
    if minimum_aspect == maximum_aspect:
        ratio = minimum_aspect
    else:
        # Irrational rotation gives a deterministic, non-repeating coverage of
        # the log-aspect interval without coupling data RNG state to shape.
        fraction = (step * 0.6180339887498949) % 1.0
        ratio = math.exp(
            math.log(minimum_aspect)
            + fraction
            * (math.log(maximum_aspect) - math.log(minimum_aspect))
        )
    height = max(1, round(side / math.sqrt(ratio)))
    width = max(1, round(side * math.sqrt(ratio)))
    return int(height), int(width)


def build_model(
    scheme,
    spec,
    amplitudes,
    *,
    basis_vectors=None,
    basis_scales=None,
):
    if scheme == "token_ae":
        return TokenAutoencoderCodec(spec, amplitudes)
    if scheme == "codex_i":
        return CodexICodec(spec, 3, amplitudes)
    if scheme == "codex_i_scan":
        return CodexIScanCodec(spec, 3, amplitudes)
    if scheme == "codex_ii_householder":
        return CodexIIHouseholderCodec(
            spec,
            3,
            amplitudes,
            basis_vectors=basis_vectors,
            basis_scales=basis_scales,
        )
    if scheme == "codex_ii_morton":
        return CodexIIMortonCodec(spec, 3, amplitudes)
    if scheme == "codex_iii":
        return CodexIIICodec(spec, 2, amplitudes)
    return CodexIICodec(spec, 3, amplitudes)


def weighted_recovery_loss(losses, weights):
    first = next(iter(losses.values()))
    total = torch.zeros_like(first)
    for name, values in losses.items():
        total = total + weights.get(name, 0.0) * values
    return total


@torch.inference_mode()
def evaluate(
    model,
    scheme,
    images,
    spec,
    budgets,
    *,
    recovery_weights,
    sheets=None,
    parameters=None,
    definition_points=0,
    definition_weight=0.0,
    definition_seed=0,
):
    shape = tuple(int(size) for size in images.shape[-3:])
    bricks = image_to_bricks(scheme, images, spec)
    ordinals = field_names(scheme, images, bricks)
    encoding = model.encode(bricks, ordinals, budget=max(budgets))
    zero_mse = images.pow(2).mean()
    mean_mse = (images - images.mean(dim=0, keepdim=True)).pow(2).mean()
    metric_tensors = {
        "val_zero_mse": zero_mse,
        "val_zero_psnr": (
            -10.0 * torch.log10(zero_mse.clamp_min(spec.norm.eps))
        ),
        "val_mean_mse": mean_mse,
        "val_mean_psnr": (
            -10.0 * torch.log10(mean_mse.clamp_min(spec.norm.eps))
        ),
    }
    reconstructions = []
    if hasattr(model, "decode_prefixes"):
        decoded_prefixes = model.decode_prefixes(
            encoding.quantized,
            ordinals,
            tuple(int(budget) for budget in budgets),
        )
    else:
        decoded_prefixes = None
    for index, budget in enumerate(budgets):
        reconstruction = (
            decoded_prefixes[index]
            if decoded_prefixes is not None
            else model.decode_ids(encoding.ids[:, :budget], ordinals)
        )
        rendered = bricks_to_image(scheme, reconstruction, shape, spec)
        reconstructions.append(rendered)
        mse = (rendered - images).pow(2).mean()
        metric_tensors[f"val_mse_{budget}"] = mse
        metric_tensors[f"val_psnr_{budget}"] = (
            -10.0 * torch.log10(mse.clamp_min(spec.norm.eps))
        )

    stacked = torch.stack(reconstructions)
    recovery = recovery_losses(stacked, images, eps=spec.norm.eps)
    structural_per_image = weighted_recovery_loss(
        recovery,
        recovery_weights,
    )
    if definition_points:
        if sheets is None or parameters is None:
            raise ValueError(
                "definition validation requires sheets and view parameters"
            )
        definition_per_image = definition_losses(
            stacked,
            sheets,
            parameters,
            definition_points,
            definition_seed,
            images.device,
        )
    else:
        definition_per_image = torch.zeros_like(structural_per_image)

    for index, budget in enumerate(budgets):
        for name, values in recovery.items():
            metric_tensors[f"val_{name}_{budget}"] = values[index].mean()
        structural = structural_per_image[index].mean()
        definition = definition_per_image[index].mean()
        objective = (
            stacked[index].sub(images).pow(2).mean()
            + structural
            + definition_weight * definition
        )
        metric_tensors[f"val_structural_loss_{budget}"] = structural
        metric_tensors[f"val_definition_loss_{budget}"] = definition
        metric_tensors[f"val_objective_{budget}"] = objective
    return transfer_scalars(metric_tensors)


def decode_prefix_batch(
    model,
    scheme,
    encoding,
    ordinals,
    images,
    spec,
    budgets,
):
    """Decode every requested prefix in one enlarged GPU batch."""
    maximum = max(budgets)
    if encoding.passthrough.shape[1] != maximum:
        raise ValueError("all-prefix training must encode exactly the maximum budget")
    if hasattr(model, "decode_prefixes"):
        decoded = model.decode_prefixes(
            encoding.passthrough,
            ordinals,
            tuple(int(budget) for budget in budgets),
        )
        rendered = bricks_to_image(
            scheme,
            decoded,
            tuple(int(size) for size in images.shape[-3:]),
            spec,
        )
        return rendered
    positions = torch.arange(maximum, device=images.device)
    masks = torch.stack(
        [positions < budget for budget in budgets],
        dim=0,
    ).to(encoding.passthrough.dtype)
    groups = (
        encoding.passthrough.unsqueeze(0)
        * masks[:, None, :, None]
    )
    count, batch, _, dimension = groups.shape
    decoded = model.decode_groups(
        groups.reshape(count * batch, maximum, dimension),
        ordinals,
    )
    rendered = bricks_to_image(
        scheme,
        decoded,
        tuple(int(size) for size in images.shape[-3:]),
        spec,
    )
    return rendered.reshape(count, batch, *images.shape[-3:])


def definition_losses(
    reconstructions,
    sheets,
    parameters,
    points,
    seed,
    device,
):
    """Per-prefix, per-image error at fresh continuous definition points."""
    count, batch = reconstructions.shape[:2]
    generator = torch.Generator().manual_seed(seed)
    xy = (
        torch.rand(batch, points, 2, generator=generator) * 2.0 - 1.0
    ).to(device)
    truth = dragonviews.sample_at(sheets, parameters, xy, device)
    grid = xy.reshape(batch, 1, points, 2)
    grids = (
        grid.unsqueeze(0)
        .expand(count, -1, -1, -1, -1)
        .reshape(count * batch, 1, points, 2)
    )
    sampled = torch.nn.functional.grid_sample(
        reconstructions.reshape(count * batch, *reconstructions.shape[2:]),
        grids,
        mode="bilinear",
        align_corners=True,
    ).reshape(count, batch, 3, points)
    return (sampled - truth.unsqueeze(0)).pow(2).mean(dim=(2, 3))


def write_json_line(handle, row):
    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    handle.flush()


def main():
    repository = Path(__file__).resolve().parents[1]
    coordinated = coordinate_training(
        entry_script=Path(sys.argv[0]),
        repository=repository,
        fixed_scheme=None,
    )
    if coordinated is not None:
        return coordinated

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scheme",
        choices=(
            "codex_i",
            "codex_i_scan",
            "codex_ii",
            "codex_ii_householder",
            "codex_ii_morton",
            "codex_iii",
            "token_ae",
        ),
        required=True,
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--minutes", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--side", type=int, default=0)
    parser.add_argument("--validation-every", type=int, default=0)
    parser.add_argument("--all-budgets", action="store_true")
    parser.add_argument("--monotonic-weight", type=float, default=0.0)
    parser.add_argument("--monotonic-margin", type=float, default=0.0)
    parser.add_argument("--lr-decay-start", type=float, default=0.0)
    parser.add_argument("--lr-final-ratio", type=float, default=0.1)
    parser.add_argument("--view-phases", type=int, default=1)
    parser.add_argument("--definition-points", type=int, default=0)
    parser.add_argument("--definition-weight", type=float, default=0.0)
    parser.add_argument("--centered-weight", type=float, default=0.0)
    parser.add_argument("--coarse-weight", type=float, default=0.0)
    parser.add_argument("--chroma-weight", type=float, default=0.0)
    parser.add_argument(
        "--chroma-covariance-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument("--gradient-weight", type=float, default=0.0)
    parser.add_argument(
        "--basis-orthogonality-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--frame-tightness-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument("--subspace-weight", type=float, default=0.0)
    parser.add_argument(
        "--centered-subspace-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument("--dc-subspace-weight", type=float, default=0.0)
    parser.add_argument("--sparse-pursuit-weight", type=float, default=0.0)
    parser.add_argument("--router-balance-weight", type=float, default=0.0)
    parser.add_argument(
        "--coefficient-scale-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument("--commitment-weight", type=float, default=0.0)
    parser.add_argument(
        "--codebook-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for ||sg(encoder_vector)-token_embedding||^2. "
            "This is opt-in so historical Morton runs retain their exact "
            "one-sided VQ objective."
        ),
    )
    parser.add_argument("--basis-lr-ratio", type=float)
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
    if args.basis_lr_ratio is None:
        if args.scheme == "codex_ii_householder":
            args.basis_lr_ratio = 0.001
        elif args.scheme == "codex_ii_morton":
            args.basis_lr_ratio = 0.5
        else:
            args.basis_lr_ratio = 1.0
    if args.steps <= 0 and args.minutes <= 0:
        raise ValueError("at least one positive stopping condition is required")
    if args.trajectory_snapshots < 3:
        raise ValueError("trajectory evaluation requires at least three snapshots")
    if args.monotonic_weight < 0.0 or args.monotonic_margin < 0.0:
        raise ValueError("monotonic loss weight and margin cannot be negative")
    if args.monotonic_weight and not args.all_budgets:
        raise ValueError("the monotonic loss requires --all-budgets")
    if args.lr_decay_start < 0.0:
        raise ValueError("lr decay start cannot be negative")
    if not 0.0 < args.lr_final_ratio <= 1.0:
        raise ValueError("lr final ratio must lie in (0, 1]")
    if args.lr_decay_start and args.minutes <= 0:
        raise ValueError("wall-clock LR decay requires a positive --minutes")
    if args.view_phases <= 0:
        raise ValueError("view phases must be positive")
    if args.definition_points < 0 or args.definition_weight < 0.0:
        raise ValueError("definition points and weight cannot be negative")
    if bool(args.definition_points) != bool(args.definition_weight):
        raise ValueError(
            "definition points and definition weight must either both be zero "
            "or both be positive"
        )
    recovery_weights = {
        name: getattr(args, argument)
        for name, argument in RECOVERY_WEIGHT_ARGUMENTS.items()
    }
    if any(weight < 0.0 for weight in recovery_weights.values()):
        raise ValueError("image recovery loss weights cannot be negative")
    if (
        args.basis_orthogonality_weight < 0.0
        or args.frame_tightness_weight < 0.0
        or args.subspace_weight < 0.0
        or args.centered_subspace_weight < 0.0
        or args.dc_subspace_weight < 0.0
        or args.sparse_pursuit_weight < 0.0
        or args.router_balance_weight < 0.0
        or args.coefficient_scale_weight < 0.0
        or args.commitment_weight < 0.0
        or args.codebook_weight < 0.0
    ):
        raise ValueError("basis and coefficient loss weights cannot be negative")
    if not 0.0 <= args.basis_lr_ratio <= 1.0:
        raise ValueError("basis LR ratio must lie in [0, 1]")
    if (
        args.scheme not in ("codex_ii_householder", "codex_ii_morton")
        and args.basis_lr_ratio != 1.0
    ):
        raise ValueError(
            "a non-default basis LR ratio requires a learned basis scheme"
        )
    if (
        args.scheme != "codex_ii_morton"
        and (
            args.basis_orthogonality_weight
            or args.frame_tightness_weight
            or args.subspace_weight
            or args.centered_subspace_weight
            or args.dc_subspace_weight
            or args.sparse_pursuit_weight
            or args.router_balance_weight
            or args.coefficient_scale_weight
        )
    ):
        raise ValueError(
            "basis orthogonality and frame losses require codex_ii_morton"
        )

    device = torch.device(args.device)
    spec = load(args.config)
    experiment = spec.experiment
    batch = args.batch or experiment.train_batch
    side = args.side or experiment.side
    minimum_aspect = float(
        getattr(experiment, "aspect_ratio_min", 1.0)
    )
    maximum_aspect = float(
        getattr(experiment, "aspect_ratio_max", 1.0)
    )
    if args.scheme not in ("token_ae", "codex_iii") and (
        minimum_aspect != 1.0 or maximum_aspect != 1.0
    ):
        raise ValueError(
            "variable rectangular training currently requires token_ae"
        )
    validation_every = args.validation_every or experiment.validation_every
    budget_values = getattr(experiment, "eval_budgets", None)
    if budget_values is None:
        budget_values = experiment.train_budgets
    budgets = tuple(int(value) for value in budget_values)
    if batch % args.view_phases:
        raise ValueError("training batch must be divisible by --view-phases")
    protocol = {
        "seed": args.seed,
        "batch": batch,
        "side": side,
        "aspect_ratio_range": [minimum_aspect, maximum_aspect],
        "budgets": list(budgets),
        "learning_rate": args.lr,
        "bf16": args.bf16,
        "device": str(device),
        "all_budgets": args.all_budgets,
        "monotonic_weight": args.monotonic_weight,
        "monotonic_margin": args.monotonic_margin,
        "lr_decay_start": args.lr_decay_start,
        "lr_final_ratio": args.lr_final_ratio,
        "view_phases": args.view_phases,
        "definition_points": args.definition_points,
        "definition_weight": args.definition_weight,
        "recovery_weights": recovery_weights,
        "basis_orthogonality_weight": args.basis_orthogonality_weight,
        "frame_tightness_weight": args.frame_tightness_weight,
        "subspace_weight": args.subspace_weight,
        "centered_subspace_weight": args.centered_subspace_weight,
        "dc_subspace_weight": args.dc_subspace_weight,
        "sparse_pursuit_weight": args.sparse_pursuit_weight,
        "router_balance_weight": args.router_balance_weight,
        "coefficient_scale_weight": args.coefficient_scale_weight,
        "commitment_weight": args.commitment_weight,
        "codebook_weight": args.codebook_weight,
        "basis_initialization": (
            "uncentered_calibration_svd"
            if args.scheme == "codex_ii_householder"
            else (
                "random_stiefel_no_data"
                if args.scheme == "codex_ii_morton"
                else None
            )
        ),
        "basis_lr_ratio": args.basis_lr_ratio,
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

    torch.manual_seed(args.seed)
    sheets = dragonviews.sheet_pool(6, 500 + args.seed, device)
    calibration_images, _ = dragonviews.views(
        sheets,
        experiment.calibration_views,
        side,
        side,
        700 + args.seed,
        device,
    )
    calibration = image_to_bricks(args.scheme, calibration_images, spec)
    learned_morton_calibration = (
        calibration if args.scheme == "codex_ii_morton" else None
    )
    basis_vectors = None
    basis_scales = None
    basis_priority_values = None
    if args.scheme == "codex_ii_householder":
        basis_rank = min(
            spec.codebook.dim,
            experiment.calibration_views,
        )
        basis_vectors = principal_householder_vectors(
            calibration.flatten(1),
            basis_rank,
            eps=spec.norm.eps,
        )
        priorities = progressive_coordinates(
            rank=basis_rank,
            group=spec.codebook.dim,
            groups=max(budgets),
            dimension=calibration[0].numel(),
        ).to(device)
        calibration_basis = HouseholderBasis(
            calibration[0].numel(),
            basis_vectors,
            priorities,
            eps=spec.norm.eps,
        ).to(device)
        with torch.no_grad():
            calibration = calibration_basis(
                calibration.flatten(1)
            ).reshape_as(calibration)
        basis_priority_values = calibration.flatten(1).index_select(
            1,
            priorities,
        )
        basis_scales = basis_priority_values.float().pow(2).mean(
            dim=0
        ).sqrt().clamp_min(spec.norm.eps)
        basis_priority_values = (
            basis_priority_values / basis_scales
        )
        del calibration_basis
        protocol["basis_rank"] = basis_rank
        protocol["coefficient_normalization"] = "principal_rms"
        protocol["amplitude_initialization"] = "normalized_empirical_quantiles"
    elif args.scheme == "codex_ii_morton":
        protocol["basis_rank"] = int(experiment.morton_basis_rank)
        protocol["coefficient_normalization"] = (
            "paired_running_causal_token_axis_rms_in_physical_latent_metric"
        )
        protocol["coefficient_scale_momentum"] = float(
            experiment.coefficient_scale_momentum
        )
        protocol["amplitude_initialization"] = (
            "initial_learned_coefficient_quantiles"
        )
        protocol["coefficient_routing"] = (
            "causal_learned_rotation_matching_pursuit"
        )
        protocol["field_unembedding_order"] = "morton_brick_major"
        probe_count = int(
            getattr(experiment, "basis_orthogonality_probes", 0)
        )
        protocol["basis_orthogonality_estimator"] = {
            "kind": (
                "rademacher_probe"
                if probe_count
                else "exact_gram"
            ),
            "probes": probe_count,
        }

    token_kind = (
        str(getattr(spec.codebook, "kind", "sparse_additive"))
        if args.scheme in ("token_ae", "codex_iii")
        else None
    )
    fixed_token_alphabet = token_kind in (
        "lookup_free_binary",
        "lookup_free_scalar",
        "routed_nvfp4",
    )
    if args.scheme == "token_ae":
        amplitude_source = calibration
    else:
        groups_per_brick = spec.width.brick // spec.codebook.dim
        amplitude_source = calibration.reshape(
            calibration.shape[0],
            calibration.shape[1],
            groups_per_brick,
            spec.codebook.dim,
        ).reshape(
            calibration.shape[0],
            calibration.shape[1] * groups_per_brick,
            spec.codebook.dim,
        )[:, : max(budgets)]
    if fixed_token_alphabet:
        # These tokenizers define their finite value alphabets internally.
        # The empty constructor argument is never an encoded side channel.
        amplitudes = torch.empty(0, device=device)
    elif basis_priority_values is None:
        amplitudes = calibrated_amplitudes(
            amplitude_source,
            entries=spec.codebook.entries,
            dimension=spec.codebook.dim,
        )
    else:
        amplitudes = calibrated_amplitudes(
            basis_priority_values,
            entries=spec.codebook.entries,
            dimension=spec.codebook.dim,
        )
    torch.manual_seed(args.seed)
    model = build_model(
        args.scheme,
        spec,
        amplitudes,
        basis_vectors=basis_vectors,
        basis_scales=basis_scales,
    ).to(device)
    if (
        args.scheme == "token_ae"
        and not fixed_token_alphabet
    ):
        calibration_layout = field_names(
            args.scheme,
            calibration_images,
            calibration,
        )
        with torch.no_grad():
            model.analysis.basis.set_calibration_scales(
                calibration,
                calibration_layout,
                budget=max(budgets),
            )
            learned_coefficients = model.analysis.vectors(
                calibration,
                calibration_layout,
                budget=max(budgets),
            )
            amplitudes = calibrated_amplitudes(
                learned_coefficients,
                entries=spec.codebook.entries,
                dimension=spec.codebook.dim,
            )
            if hasattr(model.quantizer, "set_amplitudes_"):
                model.quantizer.set_amplitudes_(amplitudes)
            else:
                model.quantizer.amplitudes.copy_(amplitudes)
        protocol["amplitude_initialization"] = (
            "initial_encoder_vector_quantiles"
        )
        protocol["coefficient_normalization"] = (
            "paired_running_token_coordinate_rms"
        )
        protocol["coefficient_scale_momentum"] = float(
            model.analysis.basis.scale_momentum
        )
        del learned_coefficients
    elif args.scheme == "token_ae":
        calibration_layout = field_names(
            args.scheme,
            calibration_images,
            calibration,
        )
        model.analysis.basis.set_calibration_scales(
            calibration,
            calibration_layout,
            budget=max(budgets),
        )
        protocol["amplitude_initialization"] = (
            "finite_scalar_levels_in_paired_coefficient_rms_units"
        )
        protocol["coefficient_normalization"] = (
            "paired_running_token_coordinate_rms"
        )
        protocol["coefficient_scale_momentum"] = float(
            model.analysis.basis.scale_momentum
        )
    elif args.scheme == "codex_iii":
        calibration_ordinals = torch.arange(
            calibration.shape[1],
            device=device,
        )
        with torch.no_grad():
            initial_code_vectors = model.encoder_vectors(
                calibration,
                calibration_ordinals,
            )
            amplitudes = calibrated_amplitudes(
                initial_code_vectors,
                entries=spec.codebook.entries,
                dimension=spec.codebook.dim,
            )
            model.quantizer.set_amplitudes_(amplitudes)
        del initial_code_vectors
        protocol["amplitude_initialization"] = (
            "initial_encoder_code_vector_quantiles"
        )
        protocol["coefficient_serialization"] = (
            "cdf_9_7_packed_plane_morton_rank_coarse_to_fine"
        )
        protocol["decoder_coefficient_order"] = (
            "cdf_9_7_packed_plane_morton_rank_coarse_to_fine"
        )
        protocol["code_order_semantics"] = None
    if learned_morton_calibration is not None:
        calibration_ordinals = torch.arange(
            learned_morton_calibration.shape[1],
            device=device,
        )
        with torch.no_grad():
            for _ in range(3):
                model.analysis.set_calibration_scales(
                    learned_morton_calibration,
                    calibration_ordinals,
                )
                learned_coefficients = model.analysis.coefficients(
                    learned_morton_calibration,
                    calibration_ordinals,
                )
                amplitudes = calibrated_amplitudes(
                    learned_coefficients,
                    entries=spec.codebook.entries,
                    dimension=spec.codebook.dim,
                )
                model.quantizer.amplitudes.copy_(amplitudes)
        del learned_coefficients, learned_morton_calibration
    del calibration_images, calibration, amplitude_source
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    protocol["token_vocabulary"] = {
        "rows": model.quantizer.vocabulary_size,
        "bits_per_token": model.quantizer.bits_per_token,
        "stream_rank": 2,
        "embedding_factorization": (
            "variable_support_sparse_E_equals_C_B"
            if token_kind == "codex_iii"
            else (
                "routed_sparse_E_equals_C_B"
                if token_kind == "routed_nvfp4"
                else "sparse_E_equals_C_B"
            )
        ),
        "components_per_embedding_row": (
            model.quantizer.components_per_token
        ),
        "component_entries": model.quantizer.component_entries,
        "search": (
            token_kind
            if token_kind in (
                "lookup_free_binary",
                "lookup_free_scalar",
                "routed_nvfp4",
            )
            else (
                "greedy_additive"
                if model.quantizer.beam_width == 1
                else f"additive_beam_{model.quantizer.beam_width}"
            )
        ),
    }
    if token_kind == "codex_iii":
        protocol["token_vocabulary"].update(
            {
                "support_policy": "learned_variable_support_with_exact_zero",
                "maximum_active_components": (
                    model.quantizer.vocabulary.max_components
                ),
                "active_amplitude_alphabet": [
                    float(value)
                    for value in model.quantizer.amplitudes.detach()
                ],
                "maximum_amplitude": float(
                    model.quantizer.vocabulary.maximum_amplitude
                ),
                "per_input_scale": False,
                "code_order_semantics": None,
            }
        )
    if token_kind == "routed_nvfp4":
        protocol["token_vocabulary"].update(
            {
                "support_policy": "learned_bounded_top_k",
                "active_coordinates": model.quantizer.vocabulary.active,
                "support_rows": model.quantizer.vocabulary.support_count,
                "value_alphabet": "fixed_nvfp4_e2m1",
                "bits_per_active_value": 4,
                "level_scale": model.quantizer.vocabulary.level_scale,
                "per_input_scale": False,
            }
        )
    if hasattr(model, "active_parameter_flops"):
        protocol["active_parameter_flop_scope"] = (
            "forward multiply-adds through learned matrix parameters that are "
            "actually selected for this sample"
        )
        protocol["uncredited_compute"] = [
            "qr_retractions",
            "gram_or_probe_constraints",
            "topk_and_vocabulary_search",
            "attention_score_and_index_selection",
            "normalization_and_elementwise_gates",
            "loss_and_metric_evaluation",
        ]
        protocol["active_parameter_flops_full_encode_decode"] = (
            model.active_parameter_flops(max(budgets))
        )
        protocol["training_active_parameter_flops_per_sample"] = (
            model.training_active_parameter_flops(
                len(budgets),
                max(budgets),
            )
        )
        refiner = model.synthesis.refiner
        protocol["coefficient_refiner"] = (
            None
            if refiner is None
            else {
                "depth": refiner.depth,
                "model": refiner.model,
                "attention_top_k": refiner.attention_top_k,
                "experts": refiner.expert_count,
                "expert_hidden": refiner.expert_hidden,
                "expert_top_k": refiner.expert_top_k,
                "active_parameter_flops": refiner.active_parameter_flops(
                    max(budgets)
                ),
                **refiner.parameter_activity(),
            }
        )
    if args.scheme in ("codex_ii_householder", "codex_ii_morton"):
        if args.scheme == "codex_ii_householder":
            basis_parameters = list(model.analysis.basis.parameters())
        else:
            # The whole-field functions have 49,152 coordinates apiece; use a
            # slower manifold drift while allowing the learned token frame to
            # order those functions at the ordinary optimizer rate.
            basis_parameters = [model.analysis.basis.field]
        basis_ids = {id(parameter) for parameter in basis_parameters}
        remaining_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in basis_ids
        ]
        optimizer_parameters = [
            {
                "params": remaining_parameters,
                "lr_scale": 1.0,
                "lr": args.lr,
            },
            {
                "params": basis_parameters,
                "lr_scale": args.basis_lr_ratio,
                "lr": args.lr * args.basis_lr_ratio,
                "weight_decay": 0.0,
            },
        ]
    else:
        optimizer_parameters = [
            {
                "params": list(model.parameters()),
                "lr_scale": 1.0,
                "lr": args.lr,
            }
        ]
    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=args.lr,
        fused=device.type == "cuda",
    )

    validation_images, validation_parameters = dragonviews.views(
        sheets,
        experiment.validation_views,
        side,
        side,
        900 + args.seed,
        device,
    )
    log_path = telemetry_path(args.out)
    os.makedirs(log_path.parent, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
    trajectory_directory = trajectory_path(args.ckpt)
    protocol["trajectory_checkpoints"]["directory"] = str(
        trajectory_directory
    )
    trajectory_directory.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w")
    start = time.perf_counter()

    model.eval()
    with torch.no_grad():
        initial = evaluate(
            model,
            args.scheme,
            validation_images,
            spec,
            budgets,
            recovery_weights=recovery_weights,
            sheets=sheets,
            parameters=validation_parameters,
            definition_points=args.definition_points,
            definition_weight=args.definition_weight,
            definition_seed=900_000 + args.seed,
        )
    write_json_line(
        log,
        {
            "phase": "initial",
            "step": 0,
            "seconds": round(time.perf_counter() - start, 4),
            "parameters": parameter_count,
            "amplitudes": [
                float(value)
                for value in model.quantizer.amplitudes.detach().flatten()
            ],
            **protocol,
            **initial,
        },
    )

    step = 0
    images_seen = 0
    last_log = start
    full_budget = max(budgets)
    best_full_objective = initial[f"val_objective_{full_budget}"]
    best_full_mse = initial[f"val_mse_{full_budget}"]
    initial_checkpoint = {
        "scheme": args.scheme,
        "config": args.config,
        "model": model.state_dict(),
        "steps": 0,
        "images_seen": 0,
        "seconds": time.perf_counter() - start,
        "parameters": parameter_count,
        "amplitudes": model.quantizer.amplitudes.detach().cpu(),
        "best_full_mse": best_full_mse,
        "best_full_objective": best_full_objective,
        **protocol,
    }
    torch.save(initial_checkpoint, args.ckpt + ".best")
    torch.save(
        initial_checkpoint,
        trajectory_directory / "snapshot_00_step00000000.pt",
    )
    model.train()
    failure = None
    next_snapshot = 1
    while True:
        if args.steps > 0 and step >= args.steps:
            break
        if args.minutes > 0 and time.perf_counter() - start >= args.minutes * 60.0:
            break

        elapsed_before_step = time.perf_counter() - start
        if args.lr_decay_start:
            end = args.minutes * 60.0
            progress = (
                (elapsed_before_step - args.lr_decay_start)
                / max(end - args.lr_decay_start, spec.norm.eps)
            )
            progress = min(1.0, max(0.0, progress))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            factor = args.lr_final_ratio + (1.0 - args.lr_final_ratio) * cosine
            for group in optimizer.param_groups:
                group["lr"] = args.lr * group["lr_scale"] * factor

        budget = max(budgets) if args.all_budgets else budgets[step % len(budgets)]
        view_seed = args.seed * 10_000_000 + step * 100
        height, width = training_shape(
            side,
            minimum_aspect,
            maximum_aspect,
            step,
        )
        if args.view_phases == 1:
            images, view_parameters = dragonviews.views(
                sheets,
                batch,
                height,
                width,
                view_seed,
                device,
            )
        else:
            images, view_parameters = dragonviews.phased_views(
                sheets,
                batch,
                height,
                width,
                view_seed,
                device,
                args.view_phases,
            )
        bricks = image_to_bricks(args.scheme, images, spec)
        ordinals = field_names(args.scheme, images, bricks)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=args.bf16 and device.type == "cuda",
        ):
            if args.all_budgets:
                encoding = model.encode(bricks, ordinals, budget=budget)
                reconstructions = decode_prefix_batch(
                    model,
                    args.scheme,
                    encoding,
                    ordinals,
                    images,
                    spec,
                    budgets,
                )
                per_image = (
                    reconstructions - images.unsqueeze(0)
                ).pow(2).mean(dim=(2, 3, 4))
                prefix_losses = per_image.mean(dim=1)
                reconstruction_loss = prefix_losses.mean()
                recovery = recovery_losses(
                    reconstructions,
                    images,
                    eps=spec.norm.eps,
                )
                structural_per_image = weighted_recovery_loss(
                    recovery,
                    recovery_weights,
                )
                structural_loss = structural_per_image.mean()
                if args.definition_points:
                    definition_per_image = definition_losses(
                        reconstructions,
                        sheets,
                        view_parameters,
                        args.definition_points,
                        args.seed * 10_000_000 + step,
                        device,
                    )
                    definition_loss = definition_per_image.mean()
                else:
                    definition_per_image = torch.zeros_like(per_image)
                    definition_loss = reconstruction_loss.new_zeros(())
                objective_per_image = (
                    per_image
                    + args.definition_weight * definition_per_image
                    + structural_per_image
                )
                if len(budgets) > 1:
                    monotonic_loss = torch.nn.functional.relu(
                        objective_per_image[1:]
                        - objective_per_image[:-1].detach()
                        + args.monotonic_margin
                    ).mean()
                else:
                    monotonic_loss = reconstruction_loss.new_zeros(())
                loss = (
                    reconstruction_loss
                    + args.definition_weight * definition_loss
                    + structural_loss
                    + args.monotonic_weight * monotonic_loss
                )
                reconstruction = reconstructions[-1]
            else:
                result = model(bricks, ordinals, budget=budget)
                encoding = result.encoding
                reconstruction = bricks_to_image(
                    args.scheme,
                    result.reconstruction,
                    tuple(int(size) for size in images.shape[-3:]),
                    spec,
                )
                reconstruction_loss = (reconstruction - images).pow(2).mean()
                monotonic_loss = reconstruction_loss.new_zeros(())
                prefix_losses = None
                recovery = recovery_losses(
                    reconstruction.unsqueeze(0),
                    images,
                    eps=spec.norm.eps,
                )
                structural_per_image = weighted_recovery_loss(
                    recovery,
                    recovery_weights,
                )
                structural_loss = structural_per_image.mean()
                if args.definition_points:
                    definition_loss = definition_losses(
                        reconstruction.unsqueeze(0),
                        sheets,
                        view_parameters,
                        args.definition_points,
                        args.seed * 10_000_000 + step,
                        device,
                    ).mean()
                else:
                    definition_loss = reconstruction_loss.new_zeros(())
                loss = reconstruction_loss
                loss = loss + args.definition_weight * definition_loss
                loss = loss + structural_loss
            if hasattr(model, "geometry_losses"):
                with torch.autocast(
                    device_type=device.type,
                    enabled=False,
                ):
                    geometry_losses = model.geometry_losses()
                    learned_basis_losses = model.learning_losses(
                        bricks,
                        ordinals,
                    )
                basis_orthogonality_loss = geometry_losses[
                    "basis_orthogonality"
                ]
                frame_tightness_loss = geometry_losses["frame_tightness"]
                subspace_loss = learned_basis_losses["subspace"]
                centered_subspace_loss = learned_basis_losses[
                    "centered_subspace"
                ]
                dc_subspace_loss = learned_basis_losses["dc_subspace"]
                sparse_pursuit_loss = learned_basis_losses[
                    "sparse_pursuit"
                ]
                router_balance_loss = learned_basis_losses[
                    "router_balance"
                ]
                coefficient_scale_loss = learned_basis_losses[
                    "scale_calibration"
                ]
                loss = (
                    loss
                    + args.basis_orthogonality_weight
                    * basis_orthogonality_loss
                    + args.frame_tightness_weight
                    * frame_tightness_loss
                    + args.subspace_weight * subspace_loss
                    + args.centered_subspace_weight
                    * centered_subspace_loss
                    + args.dc_subspace_weight * dc_subspace_loss
                    + args.sparse_pursuit_weight
                    * sparse_pursuit_loss
                    + args.router_balance_weight
                    * router_balance_loss
                    + args.coefficient_scale_weight
                    * coefficient_scale_loss
                )
            else:
                basis_orthogonality_loss = loss.new_zeros(())
                frame_tightness_loss = loss.new_zeros(())
                subspace_loss = loss.new_zeros(())
                centered_subspace_loss = loss.new_zeros(())
                dc_subspace_loss = loss.new_zeros(())
                sparse_pursuit_loss = loss.new_zeros(())
                router_balance_loss = loss.new_zeros(())
                coefficient_scale_loss = loss.new_zeros(())
            commitment_loss = encoding.residual.float().pow(2).mean()
            codebook_loss = encoding.codebook_residual.float().pow(2).mean()
            loss = (
                loss
                + args.commitment_weight * commitment_loss
                + args.codebook_weight * codebook_loss
            )
        if not bool(torch.isfinite(loss)):
            failure = "nonfinite_loss"
            write_json_line(
                log,
                {
                    "phase": "failure",
                    "step": step,
                    "seconds": round(time.perf_counter() - start, 4),
                    "reason": failure,
                },
            )
            break
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(gradient_norm)):
            failure = "nonfinite_gradient"
            optimizer.zero_grad(set_to_none=True)
            write_json_line(
                log,
                {
                    "phase": "failure",
                    "step": step,
                    "seconds": round(time.perf_counter() - start, 4),
                    "reason": failure,
                },
            )
            break
        optimizer.step()

        step += 1
        images_seen += batch
        elapsed = time.perf_counter() - start
        should_validate = step % validation_every == 0
        should_log = step % args.log_every == 0 or should_validate
        if should_log:
            now = time.perf_counter()
            ids = encoding.ids.detach()
            residual = encoding.residual.detach()
            coded = encoding.quantized.detach() + residual
            row = {
                "phase": "train",
                "step": step,
                "seconds": round(elapsed, 4),
                "images_seen": images_seen,
                "images_per_second": round(images_seen / max(elapsed, spec.norm.eps), 4),
                "step_seconds": round((now - last_log) / args.log_every, 6),
                "budget": budget,
                "loss": float(loss.detach()),
                "reconstruction_loss": float(reconstruction_loss.detach()),
                "structural_loss": float(structural_loss.detach()),
                "monotonic_loss": float(monotonic_loss.detach()),
                "definition_loss": float(definition_loss.detach()),
                "basis_orthogonality_loss": float(
                    basis_orthogonality_loss.detach()
                ),
                "frame_tightness_loss": float(
                    frame_tightness_loss.detach()
                ),
                "subspace_loss": float(subspace_loss.detach()),
                "centered_subspace_loss": float(
                    centered_subspace_loss.detach()
                ),
                "dc_subspace_loss": float(dc_subspace_loss.detach()),
                "sparse_pursuit_loss": float(
                    sparse_pursuit_loss.detach()
                ),
                "router_balance_loss": float(
                    router_balance_loss.detach()
                ),
                "coefficient_scale_loss": float(
                    coefficient_scale_loss.detach()
                ),
                "commitment_loss": float(commitment_loss.detach()),
                "codebook_loss": float(codebook_loss.detach()),
                "psnr": float(
                    -10.0
                    * torch.log10(
                        (
                            prefix_losses[-1]
                            if prefix_losses is not None
                            else reconstruction_loss
                        ).detach().clamp_min(spec.norm.eps)
                    )
                ),
                "types": int(torch.unique(ids).numel()),
                "relative_quantization_error": float(
                    residual.norm() / coded.norm().clamp_min(spec.norm.eps)
                ),
                "coefficient_rms_ratio": float(
                    encoding.coefficients.detach().pow(2).mean().sqrt()
                    / bricks.detach().pow(2).mean().sqrt().clamp_min(spec.norm.eps)
                ),
                "gradient_norm": float(gradient_norm),
                "amplitude_min": float(model.quantizer.amplitudes.detach().min()),
                "amplitude_max": float(model.quantizer.amplitudes.detach().max()),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "basis_learning_rate": (
                    optimizer.param_groups[1]["lr"]
                    if args.scheme in (
                        "codex_ii_householder",
                        "codex_ii_morton",
                    )
                    else optimizer.param_groups[0]["lr"]
                ),
            }
            if hasattr(encoding, "code_vectors"):
                row["encoder_code_vector_rms"] = float(
                    encoding.code_vectors.detach().pow(2).mean().sqrt()
                )
            if getattr(encoding, "active_components", None) is not None:
                row["active_components_mean"] = float(
                    encoding.active_components.detach().float().mean()
                )
            active_flops = protocol.get(
                "training_active_parameter_flops_per_sample"
            )
            if active_flops is not None:
                row["active_learned_forward_tflops_per_second"] = round(
                    active_flops
                    * images_seen
                    / max(elapsed, spec.norm.eps)
                    / 1e12,
                    4,
                )
                row["active_learned_forward_petaflops"] = round(
                    active_flops * images_seen / 1e15,
                    6,
                )
            row.update(
                {
                    f"train_{name}": float(values.mean().detach())
                    for name, values in recovery.items()
                }
            )
            if prefix_losses is not None:
                row.update(
                    {
                        f"train_mse_{prefix}": float(value.detach())
                        for prefix, value in zip(budgets, prefix_losses)
                    }
                )
                for name, values in recovery.items():
                    row.update(
                        {
                            f"train_{name}_{prefix}": float(value.detach())
                            for prefix, value in zip(
                                budgets,
                                values.mean(dim=1),
                            )
                        }
                    )
            last_log = now
            if should_validate:
                model.eval()
                with torch.no_grad():
                    row.update(
                        evaluate(
                            model,
                            args.scheme,
                            validation_images,
                            spec,
                            budgets,
                            recovery_weights=recovery_weights,
                            sheets=sheets,
                            parameters=validation_parameters,
                            definition_points=args.definition_points,
                            definition_weight=args.definition_weight,
                            definition_seed=900_000 + args.seed,
                        )
                    )
                model.train()
                full_mse = row[f"val_mse_{max(budgets)}"]
                full_objective = row[f"val_objective_{max(budgets)}"]
                if full_objective < best_full_objective:
                    best_full_objective = full_objective
                    best_full_mse = full_mse
                    torch.save(
                        {
                            "scheme": args.scheme,
                            "config": args.config,
                            "model": model.state_dict(),
                            "steps": step,
                            "images_seen": images_seen,
                            "seconds": elapsed,
                            "parameters": parameter_count,
                            "amplitudes": model.quantizer.amplitudes.detach().cpu(),
                            "best_full_mse": best_full_mse,
                            "best_full_objective": best_full_objective,
                            **protocol,
                        },
                        args.ckpt + ".best",
                    )
                    row["best_checkpoint"] = True
            write_json_line(log, row)

        stopping_progress = max(
            (
                ([step / args.steps] if args.steps > 0 else [])
                + (
                    [elapsed / (args.minutes * 60.0)]
                    if args.minutes > 0
                    else []
                )
            )
        )
        while (
            next_snapshot < args.trajectory_snapshots - 1
            and stopping_progress
            >= next_snapshot / (args.trajectory_snapshots - 1)
        ):
            snapshot_index = next_snapshot
            next_snapshot += 1
            torch.save(
                {
                    "scheme": args.scheme,
                    "config": args.config,
                    "model": model.state_dict(),
                    "steps": step,
                    "images_seen": images_seen,
                    "seconds": elapsed,
                    "parameters": parameter_count,
                    "amplitudes": model.quantizer.amplitudes.detach().cpu(),
                    "best_full_mse": best_full_mse,
                    "best_full_objective": best_full_objective,
                    **protocol,
                },
                trajectory_directory
                / (
                    f"snapshot_{snapshot_index:02d}_"
                    f"step{step:08d}.pt"
                ),
            )

    elapsed = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        final = evaluate(
            model,
            args.scheme,
            validation_images,
            spec,
            budgets,
            recovery_weights=recovery_weights,
            sheets=sheets,
            parameters=validation_parameters,
            definition_points=args.definition_points,
            definition_weight=args.definition_weight,
            definition_seed=900_000 + args.seed,
        )
    checkpoint = {
        "scheme": args.scheme,
        "config": args.config,
        "model": model.state_dict(),
        "steps": step,
        "images_seen": images_seen,
        "seconds": elapsed,
        "parameters": parameter_count,
        "amplitudes": model.quantizer.amplitudes.detach().cpu(),
        "failure": failure,
        "best_full_mse": best_full_mse,
        "best_full_objective": best_full_objective,
        **protocol,
    }
    torch.save(checkpoint, args.ckpt)
    while next_snapshot < args.trajectory_snapshots - 1:
        catchup_checkpoint = dict(checkpoint)
        catchup_checkpoint["trajectory_requested_fraction"] = (
            next_snapshot / (args.trajectory_snapshots - 1)
        )
        catchup_checkpoint["trajectory_catchup_at_final"] = True
        torch.save(
            catchup_checkpoint,
            trajectory_directory
            / (
                f"snapshot_{next_snapshot:02d}_"
                f"step{step:08d}.pt"
            ),
        )
        next_snapshot += 1
    torch.save(
        checkpoint,
        trajectory_directory
        / (
            f"snapshot_{args.trajectory_snapshots - 1:02d}_"
            f"step{step:08d}.pt"
        ),
    )
    write_json_line(
        log,
        {
            "phase": "final",
            "step": step,
            "seconds": round(elapsed, 4),
            "images_seen": images_seen,
            "images_per_second": round(images_seen / max(elapsed, spec.norm.eps), 4),
            "failure": failure,
            **protocol,
            **final,
        },
    )
    log.close()
    if not is_training_worker():
        print(
            json.dumps(
                {
                    "scheme": args.scheme,
                    "steps": step,
                    "images_seen": images_seen,
                    "seconds": round(elapsed, 3),
                    "parameters": parameter_count,
                    **{key: round(value, 6) for key, value in final.items()},
                },
                indent=1,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
