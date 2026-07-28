import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dragonviews                                                       # noqa: E402
from codec.codex_experiment import (                                     # noqa: E402
    CodexICodec,
    CodexIScanCodec,
    CodexIICodec,
    CodexIIHouseholderCodec,
    CodexIIMortonCodec,
    CodexIIICodec,
    raw_bricks,
    raw_image,
)
from codec.eval_figures import write_evidence_png                        # noqa: E402
from codec.image_metrics import HIGHER_IS_BETTER                        # noqa: E402
from codec.rectangular_field import (                                   # noqa: E402
    field_layout,
    field_to_raster,
    raster_to_field,
)
from codec.spec import load                                              # noqa: E402
from codec.sdf_svg_metrics import (                                     # noqa: E402
    analyze_image_geometry,
    write_contour_svg,
)
from codec.strict_image_eval import StrictImageAccumulator               # noqa: E402
from codec.token_autoencoder import TokenAutoencoderCodec                # noqa: E402
import serializer                                                        # noqa: E402


def entropy_bits(counts):
    probabilities = counts / counts.sum().clamp_min(1)
    probabilities = probabilities[probabilities > 0]
    return float(-(probabilities * probabilities.log2()).sum())


def image_to_bricks(scheme, images, spec):
    if scheme == "token_ae":
        return raster_to_field(images)[0]
    if scheme in ("codex_i", "codex_i_scan", "codex_iii"):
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
    if scheme in ("codex_i", "codex_i_scan", "codex_iii"):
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
    return torch.arange(bricks.shape[1], device=bricks.device)


def build_model(scheme, spec, amplitudes):
    if scheme == "token_ae":
        return TokenAutoencoderCodec(spec, amplitudes)
    if scheme == "codex_i":
        return CodexICodec(spec, 3, amplitudes)
    if scheme == "codex_i_scan":
        return CodexIScanCodec(spec, 3, amplitudes)
    if scheme == "codex_ii_householder":
        return CodexIIHouseholderCodec(spec, 3, amplitudes)
    if scheme == "codex_ii_morton":
        return CodexIIMortonCodec(spec, 3, amplitudes)
    if scheme == "codex_iii":
        return CodexIIICodec(spec, 2, amplitudes)
    return CodexIICodec(spec, 3, amplitudes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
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
    parser.add_argument("--views", type=int, default=256)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--renders", type=int, default=8)
    parser.add_argument("--defpoints", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    # Retained for compatibility with existing launch scripts.  The strict
    # image suite is now mandatory rather than an opt-in attached to MSE.
    parser.add_argument(
        "--image-statistics",
        action="store_true",
        default=True,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--histogram-bins",
        type=int,
        default=64,
        help="bins used for cross-image colour-histogram conditioning",
    )
    parser.add_argument(
        "--geometry-views",
        type=int,
        default=64,
        help="deterministic evaluation views used by the CPU SDF/SVG suite",
    )
    parser.add_argument(
        "--geometry-side",
        type=int,
        default=64,
        help="longest raster side transferred to the CPU geometry evaluator",
    )
    parser.add_argument(
        "--geometry-workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="CPU workers used after batched accelerator evaluation completes",
    )
    parser.add_argument(
        "--identity-coefficient-refiner",
        action="store_true",
        help=(
            "Ablate the learned decoder correction by restoring its exact "
            "identity initialization."
        ),
    )
    args = parser.parse_args()
    height = args.height or args.side
    width = args.width or args.side
    if height <= 0 or width <= 0:
        raise ValueError("evaluation height and width must be positive")
    if args.views % args.batch:
        raise ValueError("--views must be divisible by --batch")
    if args.histogram_bins < 2:
        raise ValueError("--histogram-bins must be at least two")
    if args.views < 2:
        raise ValueError("strict histogram conditioning needs at least two views")
    if not 2 <= args.geometry_views <= args.views:
        raise ValueError("--geometry-views must lie in [2, --views]")
    if args.geometry_side < 16:
        raise ValueError("--geometry-side must be at least 16")
    if args.geometry_workers < 0:
        raise ValueError("--geometry-workers cannot be negative")
    if args.renders < 1:
        raise ValueError(
            "strict codec evaluation requires at least one rendered "
            "colour/SDF/SVG evidence figure"
        )

    device = torch.device(args.device)
    spec = load(args.config)
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=True)
    if checkpoint["scheme"] != args.scheme:
        raise ValueError(
            f"checkpoint scheme {checkpoint['scheme']} != requested {args.scheme}"
        )
    model = build_model(args.scheme, spec, checkpoint["amplitudes"]).to(device)
    model.load_state_dict(checkpoint["model"])
    if args.identity_coefficient_refiner:
        refiner = getattr(getattr(model, "synthesis", None), "refiner", None)
        if refiner is None:
            raise ValueError(
                "--identity-coefficient-refiner requires a configured refiner"
            )
        with torch.no_grad():
            refiner.output_gate.zero_()
    model.eval()

    budget_values = getattr(spec.experiment, "eval_budgets", None)
    if budget_values is None:
        budget_values = spec.experiment.train_budgets
    budgets = tuple(int(value) for value in budget_values)
    torch.manual_seed(0)
    sheets = dragonviews.sheet_pool(6, args.seed, device)
    ids_all = []
    raster_floor_error = []
    definition_error = {budget: [] for budget in budgets}
    raster_error = {budget: [] for budget in budgets}
    strict_evaluator = StrictImageAccumulator(
        rates=len(budgets),
        expected_views=args.views,
        histogram_bins=args.histogram_bins,
        geometry_views=args.geometry_views,
        geometry_side=args.geometry_side,
        geometry_workers=args.geometry_workers,
        geometry_directions=16,
    )
    render_tensor = None

    with torch.no_grad():
        for lo in range(0, args.views, args.batch):
            images, parameters = dragonviews.views(
                sheets,
                args.batch,
                height,
                width,
                args.seed * 1000 + lo,
                device,
            )
            bricks = image_to_bricks(args.scheme, images, spec)
            ordinals = field_names(args.scheme, images, bricks)
            encoding = model.encode(bricks, ordinals, budget=max(budgets))
            ids_all.append(encoding.ids.detach())
            budget_reconstructions = {}
            decoded_prefixes = (
                model.decode_prefixes(
                    (
                        encoding.quantized_slices
                        if getattr(
                            encoding,
                            "quantized_slices",
                            None,
                        )
                        is not None
                        else encoding.quantized
                    ),
                    ordinals,
                    budgets,
                )
                if hasattr(model, "decode_prefixes")
                else None
            )

            generator = torch.Generator().manual_seed(args.seed + lo)
            xy = (
                torch.rand(args.batch, args.defpoints, 2, generator=generator) * 2
                - 1
            ).to(device)
            truth = dragonviews.sample_at(sheets, parameters, xy, device)
            grid = xy.reshape(args.batch, 1, args.defpoints, 2)
            raster_at = torch.nn.functional.grid_sample(
                images,
                grid,
                mode="bilinear",
                align_corners=True,
            ).reshape(args.batch, 3, args.defpoints)
            raster_floor_error.append(
                (raster_at - truth).pow(2).mean(dim=(1, 2)).detach()
            )

            for budget_index, budget in enumerate(budgets):
                decoded = (
                    decoded_prefixes[budget_index]
                    if decoded_prefixes is not None
                    else model.decode_ids(encoding.ids[:, :budget], ordinals)
                )
                reconstruction = bricks_to_image(
                    args.scheme,
                    decoded,
                    (3, height, width),
                    spec,
                )
                budget_reconstructions[budget] = reconstruction
                raster_error[budget].append(
                    (reconstruction - images)
                    .pow(2)
                    .mean(dim=(1, 2, 3))
                    .detach()
                )
                reconstruction_at = torch.nn.functional.grid_sample(
                    reconstruction,
                    grid,
                    mode="bilinear",
                    align_corners=True,
                ).reshape(args.batch, 3, args.defpoints)
                definition_error[budget].append(
                    (reconstruction_at - truth)
                    .pow(2)
                    .mean(dim=(1, 2))
                    .detach()
                )

            strict_evaluator.add(
                images,
                torch.stack(
                    [
                        budget_reconstructions[budget]
                        for budget in budgets
                    ],
                    dim=0,
                ),
            )

            # One full-resolution transfer supplies every raster and evidence
            # figure for the first batch; no per-view synchronization.
            if lo == 0 and args.renders > 0:
                render_count = min(args.renders, args.batch)
                render_tensor = (
                    torch.stack(
                        [images[:render_count]]
                        + [
                            budget_reconstructions[budget][:render_count]
                            for budget in budgets
                        ],
                        dim=0,
                    )
                    .float()
                    .clamp(0.0, 1.0)
                    .detach()
                )

    strict_results = strict_evaluator.finalize()
    render_arrays = (
        render_tensor.cpu().numpy()
        if render_tensor is not None
        else None
    )

    os.makedirs(args.out, exist_ok=True)
    evidence_files = []
    if render_arrays is not None:
        from PIL import Image

        labels = [str(budget) for budget in budgets[:-1]] + ["full"]
        suffix = "_".join(labels)
        for index in range(render_arrays.shape[1]):
            strip = np.concatenate(
                [
                    np.moveaxis(render_arrays[rate, index], 0, -1)
                    for rate in range(len(budgets) + 1)
                ],
                axis=1,
            )
            strip_name = f"view{index:02d}_in_{suffix}.png"
            Image.fromarray(
                np.round(strip * 255.0).astype(np.uint8)
            ).save(os.path.join(args.out, strip_name))
            for budget_index, budget in enumerate(budgets):
                target = render_arrays[0, index]
                reconstruction = render_arrays[budget_index + 1, index]
                geometry = analyze_image_geometry(reconstruction, target)
                target_flat = target.reshape(3, -1)
                reconstruction_flat = reconstruction.reshape(3, -1)
                histogram_w1 = float(
                    np.abs(
                        np.sort(target_flat, axis=-1)
                        - np.sort(reconstruction_flat, axis=-1)
                    ).mean()
                )
                prefix = f"view{index:02d}_budget{budget:04d}"
                evidence_name = prefix + "_evidence.png"
                svg_name = prefix + "_sdf_contours.svg"
                write_evidence_png(
                    os.path.join(args.out, evidence_name),
                    target=target,
                    reconstruction=reconstruction,
                    geometry=geometry,
                    color_histogram_w1=histogram_w1,
                    budget=budget,
                    checkpoint_step=int(checkpoint["steps"]),
                )
                write_contour_svg(
                    os.path.join(args.out, svg_name),
                    geometry,
                    title=(
                        f"view {index}, step {checkpoint['steps']}, "
                        f"{budget} tokens"
                    ),
                )
                evidence_files.append(
                    {
                        "view": index,
                        "budget": budget,
                        "reconstruction_strip": strip_name,
                        "evidence_png": evidence_name,
                        "contours_svg": svg_name,
                        "color_histogram_w1": round(histogram_w1, 6),
                        "sdf_svg_transport_distance": round(
                            geometry.statistics[
                                "sdf_svg_transport_distance"
                            ],
                            6,
                        ),
                    }
                )

    ids = torch.cat(ids_all)
    _, token_counts = torch.unique(ids.reshape(-1), return_counts=True)
    token_counts = token_counts.float()
    token_report = {
        "unigram_bits": round(entropy_bits(token_counts), 3),
        "types": int(token_counts.numel()),
        "top10_mass": round(
            float(
                torch.topk(
                    token_counts,
                    min(10, token_counts.numel()),
                ).values.sum()
                / token_counts.sum()
            ),
            3,
        ),
        "vocabulary_size": model.quantizer.vocabulary_size,
        "log2_vocab": round(model.quantizer.bits_per_token, 3),
        "stream_shape": list(ids.shape),
    }
    # Component usage is an implementation diagnostic for E=CB, never a
    # second token stream.
    component_ids = model.quantizer.vocabulary.row_components(ids)
    component_report = {}
    for component in range(model.quantizer.components_per_token):
        counts = torch.bincount(
            component_ids[..., component].reshape(-1),
            minlength=model.quantizer.component_entries,
        ).float()
        component_report[f"factor{component}"] = {
            "unigram_bits": round(entropy_bits(counts), 3),
            "types": int((counts > 0).sum()),
        }
    token_report["embedding_factor_diagnostics"] = component_report

    image_statistics_by_budget = {
        str(budget): row
        for budget, row in zip(
            budgets,
            strict_results["statistics_by_rate"],
        )
    }
    histogram_control_report = {
        str(budget): row
        for budget, row in zip(
            budgets,
            strict_results["histogram_conditioning_controls_by_rate"],
        )
    }
    image_statistic_nulls = strict_results["image_statistic_nulls"]
    geometry_null_rows = strict_results["geometry_nulls"]

    floor = torch.cat(raster_floor_error).mean()
    report = {
        "scheme": args.scheme,
        "ckpt": args.ckpt,
        "steps": checkpoint["steps"],
        "images_seen": checkpoint["images_seen"],
        "training_seconds": checkpoint["seconds"],
        "parameters": checkpoint["parameters"],
        "evaluation_ablation": (
            "identity_coefficient_refiner"
            if args.identity_coefficient_refiner
            else None
        ),
        "training_protocol": {
            key: checkpoint[key]
            for key in (
                "seed",
                "batch",
                "side",
                "aspect_ratio_range",
                "budgets",
                "learning_rate",
                "bf16",
                "device",
                "all_budgets",
                "monotonic_weight",
                "monotonic_margin",
                "lr_decay_start",
                "lr_final_ratio",
                "view_phases",
                "definition_points",
                "definition_weight",
                "recovery_weights",
                "basis_initialization",
                "basis_rank",
                "amplitude_initialization",
                "basis_lr_ratio",
                "coefficient_normalization",
                "coefficient_scale_momentum",
                "coefficient_routing",
                "field_unembedding_order",
                "basis_orthogonality_estimator",
                "basis_orthogonality_weight",
                "frame_tightness_weight",
                "subspace_weight",
                "centered_subspace_weight",
                "dc_subspace_weight",
                "sparse_pursuit_weight",
                "router_balance_weight",
                "active_parameter_flop_scope",
                "uncredited_compute",
                "active_parameter_flops_full_encode_decode",
                "training_active_parameter_flops_per_sample",
                "coefficient_refiner",
                "coefficient_scale_weight",
                "commitment_weight",
                "codebook_weight",
                "token_vocabulary",
                "evaluation_budgets",
                "training_token_range",
                "training_rate_distribution",
                "jpeg_rate_exchange",
                "batch_schedule",
                "trajectory_checkpoints",
                "coefficient_serialization",
                "decoder_coefficient_order",
                "code_order_semantics",
                "intercode",
            )
            if key in checkpoint
        },
        "views": args.views,
        "evaluation_shape": [height, width],
        "renders": min(args.renders, args.batch),
        "tokens": token_report,
        "strict_image_evaluation": {
            **strict_results["configuration"],
            "primary_lower_is_better": [
                "color_histogram_w1",
                "color_sliced_w1",
                "spatial_color_sliced_w1",
                "color_histogram_spread_log_error",
                "sdf_svg_transport_distance",
                "sdf_svg_contour_transport",
                "sdf_svg_volume_transport",
                "sdf_svg_sdf_l1",
            ],
            "primary_higher_is_better": [
                "color_histogram_conditioning",
                "color_histogram_conditioning_cka",
                "color_histogram_recovery_fraction",
                "sdf_svg_recovery_fraction",
                "sdf_svg_contour_recovery_fraction",
                "sdf_svg_volume_recovery_fraction",
            ],
            "geometry_nulls": geometry_null_rows,
            "evidence": evidence_files,
        },
        "raster_floor": {
            "rmse": round(float(floor.sqrt()), 5),
            "psnr_db": round(float(-10 * floor.log10()), 3),
        },
        "raster_space_by_budget": {},
        "definition_space_by_budget": {},
    }
    for budget in budgets:
        raster_mse = torch.cat(raster_error[budget]).mean()
        definition_mse = torch.cat(definition_error[budget]).mean()
        report["raster_space_by_budget"][str(budget)] = {
            "rmse": round(float(raster_mse.sqrt()), 5),
            "psnr_db": round(float(-10 * raster_mse.log10()), 3),
        }
        report["definition_space_by_budget"][str(budget)] = {
            "rmse": round(float(definition_mse.sqrt()), 5),
            "psnr_db": round(float(-10 * definition_mse.log10()), 3),
        }

    report["image_statistics_by_budget"] = image_statistics_by_budget
    report["color_histogram_conditioning_controls_by_budget"] = (
        histogram_control_report
    )
    report["image_statistic_nulls"] = image_statistic_nulls
    report["image_statistic_gain_over_channel_mean"] = {}
    channel_mean = report["image_statistic_nulls"]["per_image_channel_mean"]
    for budget, values in report["image_statistics_by_budget"].items():
        report["image_statistic_gain_over_channel_mean"][budget] = {
            name: round(
                (
                    value - channel_mean[name]
                    if name in HIGHER_IS_BETTER
                    else channel_mean[name] - value
                ),
                6,
            )
            for name, value in values.items()
            if name in channel_mean
        }

    monotonicity = {}
    for name in report["image_statistics_by_budget"][str(budgets[0])]:
        values = [
            report["image_statistics_by_budget"][str(budget)][name]
            for budget in budgets
        ]
        if name in HIGHER_IS_BETTER:
            violations = sum(
                right < left
                for left, right in zip(values, values[1:])
            )
            net_gain = values[-1] - values[0]
        else:
            violations = sum(
                right > left
                for left, right in zip(values, values[1:])
            )
            net_gain = values[0] - values[-1]
        monotonicity[name] = {
            "violations": violations,
            "net_improvement": round(net_gain, 6),
        }
    report["image_statistic_rate_monotonicity"] = monotonicity

    os.makedirs(args.out, exist_ok=True)
    destination = os.path.join(args.out, "eval.json")
    with open(destination, "w") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
