"""Render unreduced MPSAE gradient geometry across views and checkpoints.

This end-to-end diagnostic runs the deployed coefficient task and captures a
deterministic sample of raw gradient coordinates before optimizer, distributed,
or scalar-norm reduction. Reconstruction and epsilon-support gradients are
captured separately on the same graph so their scale and angular conflict stay
visible at every logical parameter group.
"""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.mpsae_checkpoint_evaluation import (  # noqa: E402
    load_checkpoint_envelope,
    strict_load_codec,
)
from src.data import (  # noqa: E402
    CoefficientBatch,
    coefficient_execution_capacity,
    encoder_coefficient_training,
    open_source,
    prepare_batch,
)
from src.dnn.modules import (  # noqa: E402
    MPSAETrainingProgram,
    coefficient_mse_reconstruction_losses,
    coefficient_reconstruction_losses,
    epsilon_support_information_losses,
)


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
SIGNED_QUANTILES = np.asarray(
    [0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0]
)
ABSOLUTE_QUANTILES = np.asarray(
    [0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
)
LOG_ABS_EDGES = np.asarray(
    [-30.0, -16.0, -14.0, -12.0, -10.0, -9.0, -8.0, -7.0,
     -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 2.0, 8.0]
)


def _group_name(parameter_name: str) -> str:
    pieces = parameter_name.split(".")
    if pieces[:2] == ["encoder", "backbone"] and len(pieces) > 3:
        return ".".join(pieces[:4])
    if pieces[:2] == ["decoder", "backbone"] and len(pieces) > 3:
        return ".".join(pieces[:4])
    if pieces[:2] == ["decoder", "coefficient_output"] and len(pieces) > 2:
        return ".".join(pieces[:3])
    if pieces[0] in ("encoder_support_head", "decoder_support_head"):
        return pieces[0]
    if pieces[0] == "intercode":
        return "intercode"
    if len(pieces) > 1:
        return ".".join(pieces[:2])
    return pieces[0]


def _sample_indices(size: int, maximum: int, name: str) -> torch.Tensor:
    if size <= maximum:
        return torch.arange(size, dtype=torch.int64)
    digest = hashlib.sha256(name.encode()).digest()
    offset = int.from_bytes(digest[:8], "little") % size
    stride = max(1, size // maximum)
    return (offset + torch.arange(maximum) * stride).remainder(size)


def _sample_plan(
    codec: torch.nn.Module,
    coordinates_per_tensor: int,
) -> dict[str, tuple[str, torch.Tensor, int]]:
    return {
        name: (
            _group_name(name),
            _sample_indices(parameter.numel(), coordinates_per_tensor, name),
            parameter.numel(),
        )
        for name, parameter in codec.named_parameters()
    }


def _capture(
    codec: torch.nn.Module,
    plan: dict[str, tuple[str, torch.Tensor, int]],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, object]]]:
    grouped: dict[str, list[np.ndarray]] = {}
    tensors: dict[str, dict[str, object]] = {}
    for name, parameter in codec.named_parameters():
        group, indices, coordinate_count = plan[name]
        if parameter.grad is None:
            values = np.zeros(indices.numel(), dtype=np.float32)
            has_gradient = False
        else:
            values = (
                parameter.grad.detach()
                .reshape(-1)
                .index_select(0, indices.to(parameter.device))
                .float()
                .cpu()
                .numpy()
            )
            has_gradient = True
        grouped.setdefault(group, []).append(values)
        tensors[name] = {
            "group": group,
            "shape": list(parameter.shape),
            "coordinates": coordinate_count,
            "sample_coordinates": int(values.size),
            "has_gradient": has_gradient,
            "finite_coordinates": int(np.isfinite(values).sum()),
            "nan_coordinates": int(np.isnan(values).sum()),
            "infinite_coordinates": int(np.isinf(values).sum()),
            "signed_quantiles": np.quantile(
                values[np.isfinite(values)]
                if np.isfinite(values).any()
                else np.zeros(1, dtype=np.float32),
                SIGNED_QUANTILES,
            ).tolist(),
            "absolute_quantiles": np.quantile(
                np.abs(values[np.isfinite(values)])
                if np.isfinite(values).any()
                else np.zeros(1, dtype=np.float32),
                ABSOLUTE_QUANTILES,
            ).tolist(),
            "zero_fraction": float(np.mean(values == 0)),
        }
    return (
        {
            group: np.concatenate(values).astype(np.float32, copy=False)
            for group, values in grouped.items()
        },
        tensors,
    )


def _distribution(values: np.ndarray) -> dict[str, object]:
    finite_mask = np.isfinite(values)
    nan_coordinates = int(np.isnan(values).sum())
    infinite_coordinates = int(np.isinf(values).sum())
    finite_values = values[finite_mask]
    if not finite_values.size:
        finite_values = np.zeros(1, dtype=np.float32)
    values = finite_values
    absolute = np.abs(values)
    nonzero = absolute[absolute > 0]
    log_values = (
        np.log10(nonzero)
        if nonzero.size
        else np.empty(0, dtype=np.float32)
    )
    histogram, _ = np.histogram(log_values, bins=LOG_ABS_EDGES)
    mean = float(np.mean(values))
    standard_deviation = float(np.std(values))
    centered = values - mean
    standardized = (
        centered / standard_deviation
        if standard_deviation > 0
        else np.zeros_like(centered)
    )
    tail_count = max(1, math.ceil(values.size * 0.01))
    tail_threshold = values.size - tail_count
    top_absolute = np.partition(absolute, tail_threshold)[tail_threshold:]
    absolute_mass = float(absolute.sum())
    return {
        "sample_coordinates": int(finite_mask.size),
        "finite_coordinates": int(finite_mask.sum()),
        "nan_coordinates": nan_coordinates,
        "infinite_coordinates": infinite_coordinates,
        "zero_fraction": float(np.mean(values == 0)),
        "positive_fraction": float(np.mean(values > 0)),
        "negative_fraction": float(np.mean(values < 0)),
        "signed_quantiles": np.quantile(
            values,
            SIGNED_QUANTILES,
        ).tolist(),
        "absolute_quantiles": np.quantile(
            absolute,
            ABSOLUTE_QUANTILES,
        ).tolist(),
        "log10_absolute_histogram_edges": LOG_ABS_EDGES.tolist(),
        "log10_absolute_histogram_counts": histogram.tolist(),
        "signed_mean": mean,
        "standard_deviation": standard_deviation,
        "skewness": float(np.mean(standardized**3)),
        "excess_kurtosis": float(np.mean(standardized**4) - 3.0),
        "top_one_percent_absolute_mass_fraction": (
            float(top_absolute.sum()) / absolute_mass
            if absolute_mass > 0
            else 0.0
        ),
        "sample_l2": float(np.linalg.norm(values)),
    }


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = np.nan_to_num(left, nan=0.0, posinf=0.0, neginf=0.0)
    right = np.nan_to_num(right, nan=0.0, posinf=0.0, neginf=0.0)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return (
        float(np.dot(left, right) / denominator)
        if denominator > 0
        else 0.0
    )


def _pairwise_cosines(vectors: list[np.ndarray]) -> list[list[float]]:
    return [
        [_cosine(left, right) for right in vectors]
        for left in vectors
    ]


def _view_gradient_geometry(vectors: list[np.ndarray]) -> dict[str, float]:
    matrix = np.nan_to_num(
        np.stack(vectors).astype(np.float32, copy=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    row_norms = np.linalg.norm(matrix, axis=1)
    norm_sum = float(row_norms.sum())
    cancellation_ratio = (
        float(np.linalg.norm(matrix.sum(axis=0))) / norm_sum
        if norm_sum > 0
        else 0.0
    )
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    spectrum = singular_values**2
    spectrum_sum = float(spectrum.sum())
    probabilities = (
        spectrum / spectrum_sum
        if spectrum_sum > 0
        else np.zeros_like(spectrum)
    )
    nonzero_probabilities = probabilities[probabilities > 0]
    effective_rank = (
        float(
            np.exp(
                -np.sum(
                    nonzero_probabilities
                    * np.log(nonzero_probabilities)
                )
            )
        )
        if nonzero_probabilities.size
        else 0.0
    )
    signs = np.sign(matrix)
    sign_consensus = float(np.mean(np.abs(signs.mean(axis=0))))
    return {
        "batch_cancellation_ratio": cancellation_ratio,
        "coordinate_sign_consensus": sign_consensus,
        "view_gradient_effective_rank": effective_rank,
        "leading_view_gradient_energy_fraction": (
            float(probabilities[0]) if probabilities.size else 0.0
        ),
    }


def _reconstruction_loss(
    output,
    configuration: dict[str, object],
    rates: int,
) -> torch.Tensor:
    values = configuration["loss"]
    if str(values["name"]) == "coefficient_cumulative_mse":
        losses = coefficient_mse_reconstruction_losses(
            output.decoding.coefficients,
            output.targets,
            rates=rates,
        )
    else:
        losses = coefficient_reconstruction_losses(
            output.decoding.coefficients,
            output.targets,
            rates=rates,
            charbonnier_weight=float(values["charbonnier_weight"]),
            charbonnier_epsilon=float(values["charbonnier_epsilon"]),
            document_mean_weight=float(values["document_mean_weight"]),
            document_rms_weight=float(values["document_rms_weight"]),
            document_covariance_weight=float(
                values["document_covariance_weight"]
            ),
        )
    return losses.total.mean()


def _support_loss(
    output,
    configuration: dict[str, object],
    rates: int,
) -> torch.Tensor:
    values = configuration["loss"]["epsilon_support"]
    losses = epsilon_support_information_losses(
        output.support,
        output.targets,
        rates=rates,
        encoder_nll_weight=float(values["encoder_nll_weight"]),
        decoder_nll_weight=float(values["decoder_nll_weight"]),
        information_gap_weight=float(values["information_gap_weight"]),
        normalization_epsilon=float(values["normalization_epsilon"]),
    )
    return losses.total.mean()


def _indexer_loss(output, configuration: dict[str, object]) -> torch.Tensor:
    statistics = (
        output.encoding.encoder.indexer_distillation
        + output.decoding.indexer_distillation
    )
    if not statistics:
        return output.decoding.coefficients.bricks.new_zeros(())
    return (
        torch.stack(tuple(value.loss_sum for value in statistics)).sum()
        / torch.stack(tuple(value.query_count for value in statistics))
        .sum()
        .clamp_min(1)
        * float(configuration["loss"].get("indexer_distillation_weight", 0.0))
    )


def _model_document(batch: CoefficientBatch, dtype: torch.dtype) -> CoefficientBatch:
    return CoefficientBatch(
        bricks=batch.bricks.to(dtype=dtype),
        geometry=batch.geometry,
        source_parameters=batch.source_parameters,
    )


def _checkpoint_geometry(
    checkpoint: Path,
    *,
    device: torch.device,
    token_budget: int,
    coordinates_per_tensor: int,
    routed_interaction_fraction: float | None,
    raw: dict[str, np.ndarray],
) -> dict[str, object]:
    envelope = load_checkpoint_envelope(checkpoint)
    configuration = envelope["configuration"]
    codec_configuration = configuration["codec"]
    data_configuration = codec_configuration["data"]
    sample_keys = tuple(configuration["evaluation"]["sample_keys"])
    source = open_source(
        str(data_configuration["source"]),
        config=data_configuration["config"],
        device=device,
    )
    first = prepare_batch(source, (sample_keys[0],))
    codec, _, _ = strict_load_codec(
        envelope,
        coefficient_dim=first.layouts[0].brick_width,
        device=device,
    )
    codec.train()
    model_dtype = DTYPES[str(codec_configuration["model"]["dtype"])]
    maximum_blocks = codec.config.encoder_context_maximum_blocks
    context_fraction = codec.config.encoder_context_fraction
    program = MPSAETrainingProgram(
        codec,
        token_capacity=token_budget,
        content_tokens_per_document=token_budget,
    )
    plan = _sample_plan(codec, coordinates_per_tensor)
    checkpoint_key = checkpoint.stem
    view_records = []
    view_vectors: dict[str, dict[str, list[np.ndarray]]] = {}
    tensor_records = {}
    routed_fraction = (
        None
        if routed_interaction_fraction is None
        else torch.tensor(
            routed_interaction_fraction,
            dtype=torch.float32,
            device=device,
        )
    )

    for view, sample_key in enumerate(sample_keys):
        complete = _model_document(
            prepare_batch(source, (sample_key,)),
            model_dtype,
        )
        prepared, stream = encoder_coefficient_training(
            complete,
            maximum_blocks,
            maximum_blocks,
            context_fraction,
        )
        capacity = coefficient_execution_capacity(
            prepared,
            maximum_blocks,
        )
        def execute():
            return program(
                prepared,
                stream,
                capacity,
                routed_fraction,
            )

        codec.zero_grad(set_to_none=True)
        reconstruction_output = execute()
        reconstruction = _reconstruction_loss(
            reconstruction_output,
            configuration,
            token_budget,
        )
        reconstruction.backward()
        reconstruction_vectors, reconstruction_tensors = _capture(codec, plan)
        codec.zero_grad(set_to_none=True)
        if (
            reconstruction_output.support is None
            or configuration["loss"].get("epsilon_support") is None
        ):
            support = reconstruction.new_zeros(())
            support_vectors, support_tensors = _capture(codec, plan)
        else:
            support_output = execute()
            support = _support_loss(
                support_output,
                configuration,
                token_budget,
            )
            support.backward()
            support_vectors, support_tensors = _capture(codec, plan)
        codec.zero_grad(set_to_none=True)
        indexer_output = execute()
        indexer = _indexer_loss(indexer_output, configuration)
        if indexer.requires_grad:
            indexer.backward()
            indexer_vectors, indexer_tensors = _capture(codec, plan)
        else:
            indexer_vectors, indexer_tensors = _capture(codec, plan)
        codec.zero_grad(set_to_none=True)

        groups = sorted(reconstruction_vectors)
        group_records = {}
        for group in groups:
            reconstruction_values = reconstruction_vectors[group]
            support_values = support_vectors[group]
            indexer_values = indexer_vectors[group]
            total_values = (
                reconstruction_values + support_values + indexer_values
            )
            view_vectors.setdefault(
                group,
                {
                    "reconstruction": [],
                    "epsilon_support": [],
                    "indexer_distillation": [],
                    "total": [],
                },
            )
            view_vectors[group]["reconstruction"].append(
                reconstruction_values
            )
            view_vectors[group]["epsilon_support"].append(support_values)
            view_vectors[group]["indexer_distillation"].append(indexer_values)
            view_vectors[group]["total"].append(total_values)
            raw[f"{checkpoint_key}/view_{view:02d}/{group}/reconstruction"] = (
                reconstruction_values
            )
            raw[f"{checkpoint_key}/view_{view:02d}/{group}/epsilon_support"] = (
                support_values
            )
            raw[
                f"{checkpoint_key}/view_{view:02d}/{group}/indexer_distillation"
            ] = indexer_values
            raw[f"{checkpoint_key}/view_{view:02d}/{group}/total"] = total_values
            reconstruction_norm = float(
                np.linalg.norm(
                    np.nan_to_num(
                        reconstruction_values,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                )
            )
            support_norm = float(
                np.linalg.norm(
                    np.nan_to_num(
                        support_values,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                )
            )
            indexer_norm = float(
                np.linalg.norm(
                    np.nan_to_num(
                        indexer_values,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                )
            )
            group_records[group] = {
                "reconstruction": _distribution(reconstruction_values),
                "epsilon_support": _distribution(support_values),
                "indexer_distillation": _distribution(indexer_values),
                "total": _distribution(total_values),
                "support_to_reconstruction_l2": (
                    support_norm / reconstruction_norm
                    if reconstruction_norm > 0
                    else math.inf
                ),
                "reconstruction_support_cosine": _cosine(
                    reconstruction_values,
                    support_values,
                ),
                "indexer_to_reconstruction_l2": (
                    indexer_norm / reconstruction_norm
                    if reconstruction_norm > 0
                    else math.inf
                ),
                "reconstruction_indexer_cosine": _cosine(
                    reconstruction_values,
                    indexer_values,
                ),
            }
        tensor_records[f"view_{view:02d}"] = {
            "reconstruction": reconstruction_tensors,
            "epsilon_support": support_tensors,
            "indexer_distillation": indexer_tensors,
        }
        view_records.append(
            {
                "view": view,
                "sample_key": sample_key,
                "reconstruction_loss": float(reconstruction.detach().cpu()),
                "epsilon_support_loss": float(support.detach().cpu()),
                "indexer_distillation_loss": float(indexer.detach().cpu()),
                "groups": group_records,
            }
        )

    group_geometry = {}
    for group, components in view_vectors.items():
        total_vectors = components["total"]
        reconstruction_vectors = components["reconstruction"]
        support_vectors = components["epsilon_support"]
        indexer_vectors = components["indexer_distillation"]
        total_cosines = _pairwise_cosines(total_vectors)
        off_diagonal = [
            total_cosines[left][right]
            for left in range(len(total_cosines))
            for right in range(left + 1, len(total_cosines))
        ]
        group_geometry[group] = {
            "total_view_cosine_matrix": total_cosines,
            "median_cross_view_total_cosine": float(
                np.median(off_diagonal)
            ),
            "minimum_cross_view_total_cosine": float(
                np.min(off_diagonal)
            ),
            "reconstruction_view_cosine_matrix": _pairwise_cosines(
                reconstruction_vectors
            ),
            "epsilon_support_view_cosine_matrix": _pairwise_cosines(
                support_vectors
            ),
            "indexer_distillation_view_cosine_matrix": _pairwise_cosines(
                indexer_vectors
            ),
            "mean_reconstruction_support_cosine": float(
                np.mean(
                    [
                        _cosine(reconstruction_values, support_values)
                        for reconstruction_values, support_values in zip(
                            reconstruction_vectors,
                            support_vectors,
                        )
                    ]
                )
            ),
            "mean_reconstruction_indexer_cosine": float(
                np.mean(
                    [
                        _cosine(reconstruction_values, indexer_values)
                        for reconstruction_values, indexer_values in zip(
                            reconstruction_vectors,
                            indexer_vectors,
                        )
                    ]
                )
            ),
            "mean_indexer_to_reconstruction_l2": float(
                np.mean(
                    [
                        np.linalg.norm(indexer_values)
                        / max(np.linalg.norm(reconstruction_values), 1e-30)
                        for reconstruction_values, indexer_values in zip(
                            reconstruction_vectors,
                            indexer_vectors,
                        )
                    ]
                )
            ),
            "median_total_absolute_gradient": float(
                np.median(
                    np.concatenate(
                        [np.abs(values) for values in total_vectors]
                    )
                )
            ),
            "mean_total_zero_fraction": float(
                np.mean([np.mean(values == 0) for values in total_vectors])
            ),
            "total_view_geometry": _view_gradient_geometry(total_vectors),
            "reconstruction_view_geometry": _view_gradient_geometry(
                reconstruction_vectors
            ),
            "epsilon_support_view_geometry": _view_gradient_geometry(
                support_vectors
            ),
        }

    return {
        "checkpoint": str(checkpoint),
        "step": int(envelope["training_state"]["steps"]),
        "training_seconds": float(
            envelope["training_state"]["training_seconds"]
        ),
        "token_budget": token_budget,
        "routed_interaction_fraction": routed_interaction_fraction,
        "sample_keys": list(sample_keys),
        "signed_quantile_probabilities": SIGNED_QUANTILES.tolist(),
        "absolute_quantile_probabilities": ABSOLUTE_QUANTILES.tolist(),
        "views": view_records,
        "parameter_tensors": tensor_records,
        "group_geometry": group_geometry,
    }


def _render(report: dict[str, object], destination: Path) -> None:
    checkpoints = report["checkpoints"]
    groups = sorted(
        {
            group
            for checkpoint in checkpoints
            for group in checkpoint["group_geometry"]
        }
    )
    labels = [
        f"step {checkpoint['step']}\n{checkpoint['training_seconds']:.0f}s"
        for checkpoint in checkpoints
    ]
    median_log = np.full((len(groups), len(checkpoints)), np.nan)
    cross_view = np.full_like(median_log, np.nan)
    objective_cosine = np.full_like(median_log, np.nan)
    indexer_cosine = np.full_like(median_log, np.nan)
    indexer_relative_scale = np.full_like(median_log, np.nan)
    zero_fraction = np.full_like(median_log, np.nan)
    cancellation_ratio = np.full_like(median_log, np.nan)
    effective_rank = np.full_like(median_log, np.nan)
    for column, checkpoint in enumerate(checkpoints):
        for row, group in enumerate(groups):
            geometry = checkpoint["group_geometry"][group]
            median_log[row, column] = math.log10(
                max(geometry["median_total_absolute_gradient"], 1e-30)
            )
            cross_view[row, column] = geometry[
                "median_cross_view_total_cosine"
            ]
            objective_cosine[row, column] = geometry[
                "mean_reconstruction_support_cosine"
            ]
            indexer_cosine[row, column] = geometry[
                "mean_reconstruction_indexer_cosine"
            ]
            indexer_relative_scale[row, column] = math.log10(
                max(geometry["mean_indexer_to_reconstruction_l2"], 1e-30)
            )
            zero_fraction[row, column] = geometry[
                "mean_total_zero_fraction"
            ]
            cancellation_ratio[row, column] = geometry[
                "total_view_geometry"
            ]["batch_cancellation_ratio"]
            effective_rank[row, column] = geometry[
                "total_view_geometry"
            ]["view_gradient_effective_rank"]

    figure, axes = plt.subplots(
        2,
        4,
        figsize=(18, max(10, len(groups) * 0.58)),
        constrained_layout=True,
    )
    panels = (
        (median_log, "median log10 |raw grad|", "viridis", None, None),
        (
            cancellation_ratio,
            "batch cancellation ratio",
            "viridis",
            0.0,
            1.0,
        ),
        (
            effective_rank,
            "effective rank across 8 views",
            "viridis",
            1.0,
            8.0,
        ),
        (cross_view, "median cosine across views", "coolwarm", -1.0, 1.0),
        (
            objective_cosine,
            "reconstruction ↔ ε-support cosine",
            "coolwarm",
            -1.0,
            1.0,
        ),
        (
            indexer_cosine,
            "reconstruction ↔ indexer cosine",
            "coolwarm",
            -1.0,
            1.0,
        ),
        (
            indexer_relative_scale,
            "log10 indexer/reconstruction L2",
            "viridis",
            None,
            None,
        ),
        (zero_fraction, "exact-zero sampled mass", "magma_r", 0.0, 1.0),
    )
    for axis, (values, title, cmap, minimum, maximum) in zip(
        axes.reshape(-1),
        panels,
    ):
        image = axis.imshow(
            values,
            aspect="auto",
            cmap=cmap,
            vmin=minimum,
            vmax=maximum,
        )
        axis.set_title(title)
        axis.set_xticks(range(len(labels)), labels)
        axis.set_yticks(range(len(groups)), groups, fontsize=7)
        figure.colorbar(image, ax=axis, fraction=0.035, pad=0.02)
    figure.suptitle(
        "MPSAE unreduced gradient geometry — reconstruction, ε-support, indexer",
        fontsize=14,
    )
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--token-budget", type=int, default=27)
    parser.add_argument("--coordinates-per-tensor", type=int, default=256)
    parser.add_argument("--routed-interaction-fraction", type=float)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(arguments.device)
    raw: dict[str, np.ndarray] = {}
    checkpoints = [
        _checkpoint_geometry(
            checkpoint.expanduser().resolve(),
            device=device,
            token_budget=arguments.token_budget,
            coordinates_per_tensor=arguments.coordinates_per_tensor,
            routed_interaction_fraction=(
                arguments.routed_interaction_fraction
            ),
            raw=raw,
        )
        for checkpoint in arguments.checkpoint
    ]
    report = {
        "format": "mpsae_unreduced_gradient_geometry_v1",
        "checkpoints": checkpoints,
    }
    report_path = output / "gradient_geometry.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output / "raw_gradient_samples.npz", **raw)
    _render(report, output / "gradient_geometry.png")
    print(report_path)


if __name__ == "__main__":
    main()
