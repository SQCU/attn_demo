"""Render the video sources through the CANONICAL artifact publishers.

Replaces the earlier PNG-grid inlining (a type error): motion documents
are rendered as target/reconstruction/difference VIDEO montages by
``codec/motion_chirplet_artifacts.py`` and pulse-echo documents as
phase-false-color slow-time montages by ``codec/pulse_echo_artifacts.py``
— the one presentation home each, driven by the declared presentation
fragments. The reconstruction rows are the autoembedded selected rows
under the declared universal selection law.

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

from codec.motion_chirplet_evaluation import (
    consume_motion_chirplet_artifacts,
    interpret_motion_chirplet_output,
    publish_motion_chirplet_evaluation_artifacts,
)
from codec.pulse_echo_evaluation import (
    consume_pulse_echo_artifacts,
    interpret_pulse_echo_output,
    publish_pulse_echo_evaluation_artifacts,
)
from codec.sit_configuration_io import load_configuration, merge_configuration
from codec.task_basis_presentation import task_basis_policy_for_step
from codec.task_basis_source_operations import (
    analyze_task_basis_source,
    open_task_basis_source,
    prepare_analyzed_task_basis_source_autoencoding,
)
from codec.task_basis_experiment import DTYPES, build_task_basis_codec
from src.data.basis_rejection import selection_epsilon_and_tail
from src.data.basis_rows import BasisRejectionPolicy
from src.data.motion_chirplet_source_documents import (
    motion_chirplet_task_metric_relation,
)
from src.data.pulse_echo_source_documents import (
    pulse_echo_task_metric_relation,
)
from src.data.task_basis_source_case import (
    task_basis_source_members_from_mapping,
    task_basis_source_member_by_name,
)


SOURCES = {
    "motion_chirplet": (
        "configs/presentation/motion_chirplet_training_evidence.json",
        interpret_motion_chirplet_output,
        motion_chirplet_task_metric_relation,
        publish_motion_chirplet_evaluation_artifacts,
        consume_motion_chirplet_artifacts,
    ),
    "pulse_echo": (
        "configs/presentation/pulse_echo_training_evidence.json",
        interpret_pulse_echo_output,
        pulse_echo_task_metric_relation,
        publish_pulse_echo_evaluation_artifacts,
        consume_pulse_echo_artifacts,
    ),
}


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
    model.load_state_dict(checkpoint["model_state"], strict=False)
    model.eval()
    selection = task_basis_policy_for_step(configuration["training"], 0)
    epsilon, tail = selection_epsilon_and_tail(selection)
    presentation_policy = BasisRejectionPolicy(
        "refinement_rejection_sampling_v1", epsilon, tail
    )
    row_capacity = int(
        configuration["execution"]["task_basis_document_continuation"][
            "physical_row_capacity"
        ]
    )
    members = task_basis_source_members_from_mapping(configuration)
    report = {"checkpoint": str(checkpoint_path), "sources": {}}
    with torch.no_grad():
        for name, (
            presentation_reference,
            interpret,
            metric_relation,
            publish,
            consume,
        ) in SOURCES.items():
            presentation_root = load_configuration(
                ROOT / presentation_reference
            )["presentation"]
            presentation = dict(presentation_root["members"][name])
            presentation["metric_figures"] = presentation_root[
                "metric_figures"
            ]
            member = task_basis_source_member_by_name(members, name)
            source = open_task_basis_source(
                member.source_case,
                model_configuration=model_values,
                dataset_configuration=member.dataset_configuration,
                source_configuration=member.source_configuration,
                device=device,
            )
            source_identities = tuple(
                int(value)
                for case in presentation["cases"]
                for value in case["source_identities"]
            )
            analyzed = analyze_task_basis_source(
                member.source_case,
                source,
                model_values,
                member.source_configuration,
                device,
                source_identities,
            )
            prepared = prepare_analyzed_task_basis_source_autoencoding(
                member.source_case,
                analyzed,
                selection,
                member.coefficient_preconditioning,
            )
            packet = prepared.encoder
            task_output, normalized_target, normalized_output = (
                _autoembed_rows(model, packet, row_capacity)
            )
            report["sources"][name] = _relative_errors(
                packet.rows, task_output, normalized_target, normalized_output
            )
            reconstruction_rows = prepared.target.rows._replace(
                values=task_output.to(prepared.target.rows.values.dtype)
            )
            interpretation = interpret(
                {},
                prepared,
                reconstruction_rows,
                prepared.target.geometry,
            )
            relation = metric_relation(
                member.source_case,
                prepared,
                prepared.target.rows,
                prepared.target.retained_coefficient_energy,
                reconstruction_rows,
            )
            arrival = publish(
                device,
                prepared,
                reconstruction_rows,
                interpretation,
                relation,
                presentation_policy,
                source_identities,
                presentation,
            )
            match arrival:
                case None:
                    print(name, "publisher returned no arrival")
                case _:
                    records = consume(
                        arrival,
                        output_directory / name,
                    )
                    report["sources"][name]["artifacts"] = [
                        str(record) for record in records
                    ][:8]
            print(name, json.dumps(report["sources"][name])[:400])
    (output_directory / "video_render_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("wrote", output_directory / "video_render_report.json")


match __name__:
    case "__main__":
        main()
    case _:
        pass
