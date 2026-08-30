"""Evidence probe: the four members as (T, R) rows through ONE source case.

Runs the collapsed dispatcher end to end on CPU for every declared member:
sampled fields -> analyze_declared_task_documents (the one functional) ->
realize_task_basis_selection (the one composed-PDF law) -> preconditioning ->
encoder packet.  Audio uses locally fabricated synthetic ``PackedAudioClips``
to avoid the dataset fabric; motion, pulse, and haar run their real
procedural samplers with the shipped declared operands.

Run:  PYTHONPATH=. .venv/bin/python \
          reports/2026-08-29-tr-member-surface/probe_tr_members.py
"""

from __future__ import annotations

import json
import math

import torch

from codec.task_basis_source_operations import (
    analyze_task_basis_source,
    open_task_basis_source,
    prepare_analyzed_task_basis_source_autoencoding,
)
from src.data.coefficient_population_preconditioning import (
    coefficient_population_preconditioning_from_mapping,
)
from src.data.audio_media import PackedAudioClips
from src.data.header import (
    PackedBasisAutoencoding,
    analyze_declared_task_documents,
    audio_clip_field_samples,
    pack_basis_autoencoding_packets,
    synthesize_declared_documents,
)
from src.data.task_basis_source_case import (
    task_basis_source_case_from_mapping,
)

DEVICE = torch.device("cpu")
DESCRIPTOR_WIDTH = 16
MODEL_CONFIGURATION = {"metadata_rvq": {"descriptor_width": DESCRIPTOR_WIDTH}}
SELECTION = {
    "density": {
        "components": [
            {
                "density": "own_magnitude_v1",
                "weight": 4.0,
                "critical_epsilon": 1.0,
            },
            {"density": "sibling_deviation_v1", "weight": 1.0},
            {"density": "subtree_undercommitment_v1", "weight": 1.0},
        ]
    },
    "sampling_seed": 92756,
    "coefficient_row_budget": 1024,
}

SOURCE_FRAGMENTS = {
    "motion_chirplet": "configs/data/sources/parametric_scene_motion_chirplet.json",
    "pulse_echo": "configs/data/sources/pulse_echo_wiggling_amongus.json",
    "haar_dragon": "configs/data/sources/haar_dragon.json",
    "audio_chirplet": "configs/data/sources/audio_chirplet_ghost_in_shell.json",
}

PROCEDURAL_DATASETS = {
    "motion_chirplet": {
        "case": "procedural_source_v1",
        "identity": "parametric_scene_motion_v1",
    },
    "pulse_echo": {
        "case": "procedural_source_v1",
        "identity": "procedural_amongus_pulse_echo_v1",
    },
    "haar_dragon": {
        "case": "procedural_source_v1",
        "identity": "procedural_dragon_v1",
    },
}


def _member_row(name: str) -> dict:
    with open(SOURCE_FRAGMENTS[name]) as handle:
        return json.load(handle)["task_basis_source_members"][name]


def _synthetic_audio_clips() -> PackedAudioClips:
    sample_rate = 24000
    generator = torch.Generator(device="cpu").manual_seed(20260829)
    parts = []
    counts = []
    for clip, seconds in enumerate((1.0, 1.5)):
        count = int(sample_rate * seconds)
        time = torch.arange(count, dtype=torch.float32) / sample_rate
        sweep = torch.sin(
            2.0 * math.pi * (220.0 * (clip + 1)) * time
            + 2.0 * math.pi * 400.0 * time.square()
        )
        noise = 0.05 * torch.randn(count, generator=generator)
        parts.append((sweep + noise)[:, None])
        counts.append(count)
    offsets = torch.tensor(
        [0, counts[0], counts[0] + counts[1]],
        dtype=torch.int64,
    )
    document_count = len(counts)
    zeros = torch.zeros(document_count, dtype=torch.int64)
    return PackedAudioClips(
        values=torch.cat(parts),
        document_offsets=offsets,
        channel_counts=torch.ones(document_count, dtype=torch.int64),
        sample_rate=sample_rate,
        sample_ids=torch.tensor([11, 12], dtype=torch.int64),
        duration_indices=zeros,
        media_indices=zeros,
        media_start_samples=zeros,
        artifact_ids=zeros,
    )


def _stage_histogram(stages: torch.Tensor) -> torch.Tensor:
    return torch.bincount(stages)


def _report(name: str, basis, analyzed, prepared) -> None:
    target = prepared.target
    complete = target.complete_rows
    selected = target.rows
    complete_stages = _stage_histogram(complete.refinement_stages)
    selected_stages = torch.zeros_like(complete_stages)
    selected_hist = _stage_histogram(selected.refinement_stages)
    selected_stages[: selected_hist.shape[0]] = selected_hist
    retention = selected_stages.to(torch.float64) / complete_stages.clamp_min(
        1
    ).to(torch.float64)
    sigma = prepared.encoder.complete_layout.population_sigma
    print(f"\n=== member {name}: T={basis.temporal_axis_count} "
          f"R={basis.total_axis_count} ===")
    print(f"documents: {complete.document_offsets.shape[0] - 1}")
    print(f"domain extents:\n{analyzed.samples.domain_extents.tolist()}")
    print(f"complete rows: {complete.values.shape[0]} "
          f"(per doc {complete.document_offsets.diff().tolist()})")
    print(f"selected rows: {selected.values.shape[0]} "
          f"(per doc {selected.document_offsets.diff().tolist()})")
    print(f"policy row budgets: {prepared.policy_row_budgets.tolist()}")
    print("stage | complete | selected | retention")
    for stage in range(complete_stages.shape[0]):
        print(
            f"{stage:5d} | {int(complete_stages[stage]):8d} | "
            f"{int(selected_stages[stage]):8d} | {float(retention[stage]):9.4f}"
        )
    print("sigma table (per refinement stage, online population RMS):")
    for band, value in zip(
        sigma.resolution_band_ids.tolist(),
        sigma.population_root_mean_squares.tolist(),
    ):
        print(f"  stage {band}: sigma {value:.6e}")
    # Exact-dual check: complete rows + transmitted geometry reproduce the
    # sampled fields (selection-independent invariant of the one functional).
    synthesis = synthesize_declared_documents(
        analyzed.complete.complete_rows,
        analyzed.complete.geometry,
    )
    width = analyzed.samples.values.shape[1]
    reference = analyzed.samples.values.to(torch.float32)
    error = (synthesis.values[:, :width] - reference).norm()
    scale = reference.norm().clamp_min(torch.finfo(torch.float32).tiny)
    print(f"complete-rows synthesis relative error: {float(error / scale):.3e}")


def _run_member(name: str) -> None:
    row = _member_row(name)
    basis = task_basis_source_case_from_mapping(row["task_basis_source"])
    preconditioning = coefficient_population_preconditioning_from_mapping(
        row["coefficient_preconditioning"]
    )
    match name:
        case "audio_chirplet":
            samples = audio_clip_field_samples(_synthetic_audio_clips())
            analyzed = analyze_declared_task_documents(
                samples,
                basis,
                descriptor_width=DESCRIPTOR_WIDTH,
            )
            print("(audio: synthetic local PackedAudioClips — no fabric)")
        case _:
            source = open_task_basis_source(
                basis,
                model_configuration=MODEL_CONFIGURATION,
                dataset_configuration=PROCEDURAL_DATASETS[name],
                source_configuration=row["source"],
                device=DEVICE,
            )
            analyzed = analyze_task_basis_source(
                basis,
                source,
                MODEL_CONFIGURATION,
                row["source"],
                DEVICE,
                (3, 4),
            )
    prepared = prepare_analyzed_task_basis_source_autoencoding(
        basis,
        analyzed,
        SELECTION,
        preconditioning,
    )
    _report(name, basis, analyzed, prepared)
    return prepared


def main() -> None:
    torch.manual_seed(0)
    print("declared (T, R) member surface probe — one source case, one law")
    print(f"selection fragment: {json.dumps(SELECTION)}")
    prepared_members = tuple(
        _run_member(name)
        for name in (
            "motion_chirplet",
            "pulse_echo",
            "haar_dragon",
            "audio_chirplet",
        )
    )
    packed = pack_basis_autoencoding_packets(
        tuple(
            PackedBasisAutoencoding(
                complete_rows=prepared.target.complete_rows,
                encoder=prepared.encoder,
            )
            for prepared in prepared_members
        )
    )
    print(
        "\njoint heterogeneous pack across all four members: "
        f"{packed.encoder.rows.values.shape[0]} selected rows, "
        f"{packed.complete_rows.values.shape[0]} complete rows, "
        f"{packed.encoder.rows.document_offsets.shape[0] - 1} documents, "
        f"value lane capacity {packed.encoder.rows.values.shape[1]}"
    )


if __name__ == "__main__":
    main()
