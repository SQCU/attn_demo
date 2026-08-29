"""Render recovered documents from the r6 autoembedding checkpoint.

Loads the retained final.pt affine-pair state, autoembeds real sampled
documents on the exact trainer path, and reports error in the declared
measure spaces:

- coefficient space (primary, per the representation-ontology doctrine):
  relative squared error sum(err^2)/sum(target^2) per source and per
  refinement stage, plus the trainer's normalized (after c_in) MSE;
- raster space (secondary, haar only): relative raster error of the
  synthesized image.

No KL divergence exists here: nothing emits a distribution — the
autoembedding pair is a deterministic affine round trip, so squared error
in the emitted basis is the whole story.

Renders per haar document: original raster, policy-truncated raster
(selected rows, exact values — the epsilon-ZTC rejection alone), and
autoembedded raster (selected rows through the trained pair). The gap
between the last two is the embedding error; between the first two, the
declared truncation.

Probe script, not a test (test embargo per CLAUDE.md). Run from a
committed checkout with the dataset fabric reachable:

    uv run --frozen --extra viz python \
      reports/2026-08-29-autoembedding-recovery-renders/probe_recovered_images.py \
      <checkpoint.pt> <output-directory>
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from codec.task_basis_presentation import task_basis_policy_for_step
from codec.task_basis_source_operations import (
    open_task_basis_source,
    prepare_task_basis_source_autoencoding,
)
from codec.task_basis_experiment import DTYPES, build_task_basis_codec
from src.data.coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from src.data.haar_source_form import (
    HaarSynthesisGeometry,
    synthesize_haar_raster_amplitudes,
)
from src.data.task_basis_source_case import (
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    autoembed_normalized_task_basis_row_span,
)


SAMPLE_IDS = tuple(range(4))


def _autoembed_rows(model, packet, row_capacity):
    rows = packet.rows
    outputs = []
    for start in range(0, rows.values.shape[0], row_capacity):
        stop = min(rows.values.shape[0], start + row_capacity)
        positions = torch.arange(
            start, stop, dtype=torch.int64, device=rows.values.device
        )
        normalized = autoembed_normalized_task_basis_row_span(
            model, packet, positions
        ).values.to(torch.float32)
        sigmas = coefficient_population_sigmas(
            packet.content_layout.population_sigma,
            packet.content_layout.population_sigma_positions.index_select(
                0, positions
            ),
            normalized,
        )
        outputs.append(
            (
                restore_coefficient_values(normalized, sigmas),
                precondition_coefficient_values(
                    rows.values.index_select(0, positions).to(torch.float32),
                    sigmas,
                ),
                normalized,
            )
        )
    task_output = torch.cat([o[0] for o in outputs])
    normalized_target = torch.cat([o[1] for o in outputs])
    normalized_output = torch.cat([o[2] for o in outputs])
    return task_output, normalized_target, normalized_output


def _live_mask(values, valid_counts):
    lanes = torch.arange(values.shape[1], device=values.device)
    return lanes[None, :] < valid_counts[:, None]


def _relative_errors(rows, task_output, normalized_target, normalized_output):
    live = _live_mask(rows.values, rows.valid_counts).to(torch.float64)
    target = rows.values.to(torch.float64)
    err = (task_output.to(torch.float64) - target).square() * live
    energy = target.square() * live
    nerr = (
        normalized_output.to(torch.float64)
        - normalized_target.to(torch.float64)
    ).square() * live
    stages = rows.refinement_stages
    stage_count = int(stages.max()) + 1
    stage_err = torch.zeros(stage_count, dtype=torch.float64).index_add(
        0, stages.cpu(), err.sum(1).cpu()
    )
    stage_energy = torch.zeros(stage_count, dtype=torch.float64).index_add(
        0, stages.cpu(), energy.sum(1).cpu()
    )
    return {
        "relative_coefficient_error": float(err.sum() / energy.sum()),
        "normalized_mse_after_c_in": float(nerr.sum() / live.sum()),
        "per_stage_relative_error": [
            float(e / max(g, 1e-30))
            for e, g in zip(stage_err.tolist(), stage_energy.tolist())
        ],
        "per_stage_energy_fraction": [
            float(g / stage_energy.sum()) for g in stage_energy.tolist()
        ],
        "live_scalars": float(live.sum()),
    }


def _haar_rasters(relation, selected_rows, task_output, device):
    geometry = HaarSynthesisGeometry(
        heights=relation.heights,
        widths=relation.widths,
        levels=relation.levels,
        channel_counts=relation.channel_counts,
    )
    complete = relation.complete_rows

    def synthesized(values_for_selected):
        values = torch.zeros_like(complete.values)
        match values_for_selected:
            case None:
                values = complete.values
            case _:
                values[selected_rows.complete_row_positions] = (
                    values_for_selected.to(complete.values.dtype)
                )
        replaced = complete._replace(values=values)
        return synthesize_haar_raster_amplitudes(replaced, geometry)

    return (
        synthesized(None),
        synthesized(selected_rows.values),
        synthesized(task_output),
    )


def _save_raster_grid(path, rasters, heights, widths, channel_counts):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plot

    titles = ("original", "policy-truncated", "autoembedded")
    document_count = heights.shape[0]
    figure, axes = plot.subplots(
        document_count,
        3,
        figsize=(9, 3 * document_count),
        squeeze=False,
    )
    for document in range(document_count):
        start = int(
            (heights[:document] * widths[:document]).sum()
        )
        height = int(heights[document])
        width = int(widths[document])
        channels = int(channel_counts[document])
        for column, synthesis in enumerate(rasters):
            image = (
                synthesis.values[start : start + height * width, :channels]
                .reshape(height, width, channels)
                .cpu()
                .float()
            )
            match channels:
                case 1:
                    axes[document][column].imshow(
                        image[:, :, 0], cmap="gray", vmin=0.0, vmax=1.0
                    )
                case _:
                    axes[document][column].imshow(image.clamp(0.0, 1.0))
            axes[document][column].set_title(
                f"doc {document}: {titles[column]}", fontsize=8
            )
            axes[document][column].axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plot.close(figure)


def main():
    checkpoint_path = Path(sys.argv[1])
    output_directory = Path(sys.argv[2])
    output_directory.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    configuration = checkpoint["configuration"]
    model_values = configuration["model"]
    device = torch.device("cuda", 0)
    model = build_task_basis_codec(
        model_values,
        device=device,
        dtype=DTYPES[str(model_values["dtype"])],
    )
    missing, unexpected = model.load_state_dict(
        checkpoint["model_state"], strict=False
    )
    match unexpected:
        case []:
            pass
        case names:
            raise ValueError(f"unexpected checkpoint keys {names!r}")
    loaded = len(checkpoint["model_state"])
    model.eval()
    policy = task_basis_policy_for_step(configuration["training"], 0)
    row_capacity = int(
        configuration["execution"]["task_basis_document_continuation"][
            "physical_row_capacity"
        ]
    )
    members = task_basis_source_members_from_mapping(configuration)
    report = {
        "checkpoint": str(checkpoint_path),
        "training_state": checkpoint["training_state"],
        "loaded_affine_pair_tensors": loaded,
        "sample_ids": list(SAMPLE_IDS),
        "sources": {},
    }
    with torch.no_grad():
        for member in members:
            source = open_task_basis_source(
                member.source_case,
                model_configuration=model_values,
                dataset_configuration=member.dataset_configuration,
                source_configuration=member.source_configuration,
                device=device,
            )
            prepared = prepare_task_basis_source_autoencoding(
                member.source_case,
                source,
                model_values,
                member.source_configuration,
                device,
                SAMPLE_IDS,
                policy,
                member.coefficient_preconditioning,
            )
            packet = prepared.encoder
            task_output, normalized_target, normalized_output = (
                _autoembed_rows(model, packet, row_capacity)
            )
            report["sources"][member.name] = _relative_errors(
                packet.rows, task_output, normalized_target, normalized_output
            )
            match member.name:
                case "haar_dragon":
                    relation = prepared.target
                    rasters = _haar_rasters(
                        relation, packet.rows, task_output, device
                    )
                    _save_raster_grid(
                        output_directory / "haar_recovered_images.png",
                        rasters,
                        relation.heights,
                        relation.widths,
                        relation.channel_counts,
                    )
                    original, truncated, embedded = rasters
                    denominator = float(
                        original.values.to(torch.float64).square().sum()
                    )
                    report["sources"][member.name]["raster"] = {
                        "policy_truncation_relative_error": float(
                            (truncated.values - original.values)
                            .to(torch.float64)
                            .square()
                            .sum()
                            / denominator
                        ),
                        "autoembedded_relative_error": float(
                            (embedded.values - original.values)
                            .to(torch.float64)
                            .square()
                            .sum()
                            / denominator
                        ),
                    }
                case _:
                    pass
            print(member.name, json.dumps(report["sources"][member.name]))
    (output_directory / "recovery_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("wrote", output_directory / "recovery_report.json")


match __name__:
    case "__main__":
        main()
    case _:
        pass
