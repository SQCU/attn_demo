"""Render the two video-like sources from an autoembedding checkpoint.

The motion source (R=3, T=1) is parametric-scene video: procedurally
sampled chromatic scenes, field relation [time_frame, vertical,
horizontal] x 3 channels, blocks [4,8,8] with a declared temporal chirp.
The pulse-echo source (R=4, T=2) is the wiggling-amongus phased array:
a real receiver field [pulse, tau, elevation, azimuth] x 1 channel,
blocks [4,8,2,2] with the fast-time pulse chirp — raw echo traces, not
camera frames.

Renders per source, one figure: original field, exact-dual synthesis
from COMPLETE rows (round-trip control), synthesis from policy-SELECTED
exact rows (epsilon-ZTC truncation alone), and synthesis from the
autoembedded selected rows. Motion shows RGB time slices of document 0;
pulse-echo shows the max-|value| projection over (elevation, azimuth)
as a [pulse x tau] echo-trace image per pulse row, plus one azimuth
line-scan.

Probe script, not a test (test embargo per CLAUDE.md). Run:

    uv run --frozen --extra viz python \
      reports/2026-08-29-autoembedding-recovery-renders/probe_video_renders.py \
      <checkpoint.pt> <output-directory>
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_recovered_images import _autoembed_rows, _relative_errors

from codec.task_basis_presentation import task_basis_policy_for_step
from codec.task_basis_source_operations import (
    analyze_task_basis_source,
    open_task_basis_source,
    prepare_analyzed_task_basis_source_autoencoding,
)
from codec.task_basis_experiment import DTYPES, build_task_basis_codec
from src.data.motion_chirplet_source_documents import (
    synthesize_motion_chirplets,
)
from src.data.pulse_echo_source_documents import (
    synthesize_pulse_echo_chirplets,
)
from src.data.task_basis_source_case import (
    task_basis_source_members_from_mapping,
    task_basis_source_member_by_name,
)


SAMPLE_IDS = tuple(range(2))
VARIANTS = (
    "original field",
    "dual of complete rows",
    "policy-truncated rows",
    "autoembedded rows",
)


def _document_field(fields, document, extents_override=None):
    start = int(fields.document_offsets[document])
    stop = int(fields.document_offsets[document + 1])
    extents = tuple(
        int(v)
        for v in (
            fields.domain_extents[document]
            if extents_override is None
            else extents_override
        )
    )
    return fields.values[start:stop].reshape(*extents, -1)


def _synthesize(name, rows, geometry):
    match name:
        case "motion_chirplet":
            return synthesize_motion_chirplets(rows, geometry)
        case "pulse_echo":
            return synthesize_pulse_echo_chirplets(rows, geometry)


def _variant_fields(name, prepared, task_output):
    target = prepared.target
    selected = target.rows
    yield prepared.source_reference
    yield _synthesize(name, target.complete_rows, target.geometry)
    yield _synthesize(name, selected, target.geometry)
    yield _synthesize(
        name,
        selected._replace(values=task_output.to(selected.values.dtype)),
        target.geometry,
    )


def _render_motion(axes, row, field):
    frame_count = field.shape[0]
    slices = sorted({0, frame_count // 3, (2 * frame_count) // 3, frame_count - 1})
    for column, frame in enumerate(slices):
        image = field[frame].cpu().float().clamp(0.0, 1.0)
        axes[row][column].imshow(image)
        axes[row][column].set_title(
            f"{VARIANTS[row]}: t={frame}", fontsize=7
        )
        axes[row][column].axis("off")
    return len(slices)


def _render_pulse(axes, row, field):
    # field: [P, tau, E, A, C=1] -> echo-trace image [P, tau] by max |.|
    # over the beam, plus one azimuth scan at mid elevation, mid pulse.
    magnitude = field[..., 0].abs()
    trace = magnitude.amax(dim=(2, 3)).cpu().float()
    axes[row][0].imshow(trace, aspect="auto", cmap="magma")
    axes[row][0].set_title(f"{VARIANTS[row]}: max|.| over beam", fontsize=7)
    axes[row][0].set_xlabel("tau", fontsize=6)
    axes[row][0].set_ylabel("pulse", fontsize=6)
    mid_pulse = field.shape[0] // 2
    mid_elevation = field.shape[2] // 2
    scan = field[mid_pulse, :, mid_elevation, :, 0].cpu().float()
    axes[row][1].imshow(scan.T, aspect="auto", cmap="coolwarm")
    axes[row][1].set_title(
        f"{VARIANTS[row]}: azimuth x tau @ mid pulse", fontsize=7
    )
    axes[row][1].set_xlabel("tau", fontsize=6)
    axes[row][1].set_ylabel("azimuth", fontsize=6)
    return 2


def main():
    checkpoint_path = Path(sys.argv[1])
    output_directory = Path(sys.argv[2])
    output_directory.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plot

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
    model.load_state_dict(checkpoint["model_state"], strict=False)
    model.eval()
    policy = task_basis_policy_for_step(configuration["training"], 0)
    row_capacity = int(
        configuration["execution"]["task_basis_document_continuation"][
            "physical_row_capacity"
        ]
    )
    members = task_basis_source_members_from_mapping(configuration)
    report = {"checkpoint": str(checkpoint_path), "sources": {}}
    renderers = {
        "motion_chirplet": (_render_motion, 4),
        "pulse_echo": (_render_pulse, 2),
    }
    with torch.no_grad():
        for name, (renderer, columns) in renderers.items():
            member = task_basis_source_member_by_name(members, name)
            source = open_task_basis_source(
                member.source_case,
                model_configuration=model_values,
                dataset_configuration=member.dataset_configuration,
                source_configuration=member.source_configuration,
                device=device,
            )
            analyzed = analyze_task_basis_source(
                member.source_case,
                source,
                model_values,
                member.source_configuration,
                device,
                SAMPLE_IDS,
            )
            prepared = prepare_analyzed_task_basis_source_autoencoding(
                member.source_case,
                analyzed,
                policy,
                member.coefficient_preconditioning,
            )
            packet = prepared.encoder
            task_output, normalized_target, normalized_output = (
                _autoembed_rows(model, packet, row_capacity)
            )
            report["sources"][name] = _relative_errors(
                packet.rows, task_output, normalized_target, normalized_output
            )
            figure, axes = plot.subplots(
                4, columns, figsize=(3.2 * columns, 10), squeeze=False
            )
            fields = list(_variant_fields(name, prepared, task_output))
            original = _document_field(fields[0], 0)
            crop = tuple(slice(0, extent) for extent in original.shape[:-1])
            dual_defect = None
            for row, variant in enumerate(fields):
                field = _document_field(variant, 0)[crop]
                renderer(axes, row, field)
                match row:
                    case 1:
                        dual_defect = float(
                            (field - original).to(torch.float64).square().sum()
                            / original.to(torch.float64).square().sum()
                        )
                    case _:
                        pass
            report["sources"][name]["complete_dual_relative_defect"] = (
                dual_defect
            )
            figure.tight_layout()
            figure.savefig(output_directory / f"{name}_renders.png", dpi=110)
            plot.close(figure)
            print(name, json.dumps(report["sources"][name]))
    (output_directory / "video_render_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("wrote", output_directory / "video_render_report.json")


match __name__:
    case "__main__":
        main()
    case _:
        pass
