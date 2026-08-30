"""Evidence probe: ONE output-form presentation over the four (T, R) members.

Runs the collapsed presentation end to end on CPU for every declared member:
sampled fields -> the one declared functional -> the one selection law ->
noised reconstruction rows -> the facade interpretation -> the generic
``codec/document_presentation`` publish/consume pair with a host publisher
stand-in.  Every branch writes its real terminals (PNG triple, WAV pair,
montage mp4s, secondary metric grids, coefficient-difference atlas mp4s)
through the canonical writers and the receipt is checked for the hard
constraint the checkpoint evaluator pattern-matches (exactly one
representative per requested identity).

Audio uses locally fabricated synthetic clips (no dataset fabric), so its
declared presentation ``sample_rate`` is overridden to the synthetic clip
rate for honest WAV labeling.

Probe script, not a test (test embargo per CLAUDE.md).  Run:

    PYTHONPATH=. .venv/bin/python \
        reports/2026-08-29-output-form-presentation/probe_output_form_presentation.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from codec.document_presentation import (
    _publish_output_form_artifacts,
    consume_output_form_artifacts,
    output_form_signature,
)
from codec.sit_configuration_io import load_configuration
from codec.task_basis_presentation import task_basis_member_presentation
from codec.task_basis_source_operations import (
    _declared_axis_names,
    analyze_task_basis_source,
    conditioned_task_basis_metric_relation,
    interpret_task_basis_output,
    open_task_basis_source,
    prepare_analyzed_task_basis_source_autoencoding,
)
from src.data.audio_media import PackedAudioClips
from src.data.coefficient_population_preconditioning import (
    coefficient_population_preconditioning_from_mapping,
)
from src.data.header import (
    analyze_declared_task_documents,
    audio_clip_field_samples,
)
from src.data.task_basis_source_case import task_basis_source_case_from_mapping

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "artifacts"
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

MEMBERS = {
    "motion_chirplet": (
        "configs/data/sources/parametric_scene_motion_chirplet.json",
        "configs/presentation/motion_chirplet_training_evidence.json",
        {
            "case": "procedural_source_v1",
            "identity": "parametric_scene_motion_v1",
        },
    ),
    "pulse_echo": (
        "configs/data/sources/pulse_echo_wiggling_amongus.json",
        "configs/presentation/pulse_echo_training_evidence.json",
        {
            "case": "procedural_source_v1",
            "identity": "procedural_amongus_pulse_echo_v1",
        },
    ),
    "haar_dragon": (
        "configs/data/sources/haar_dragon.json",
        "configs/presentation/haar_task_basis_training_evidence.json",
        {
            "case": "procedural_source_v1",
            "identity": "procedural_dragon_v1",
        },
    ),
    "audio_chirplet": (
        "configs/data/sources/audio_chirplet_ghost_in_shell.json",
        "configs/presentation/audio_chirplet_training_evidence.json",
        None,
    ),
}


class _HostArrivalValues:
    """Host stand-in for one published slab: already-decoded named tuples."""

    def __init__(self, values: dict) -> None:
        self._values = values

    def wait_consume(self, retain):
        return retain(self._values)


class _HostPublisher:
    """Host stand-in for the CUDA arrival publisher used by the probe."""

    def publish(self, stream):
        return _HostArrivalValues(
            {
                name: tuple(
                    float(value)
                    for value in tensor.detach()
                    .to(torch.float32)
                    .reshape(-1)
                    .tolist()
                )
                for name, tensor in stream
            }
        )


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


def _member_analyzed(name: str, basis, source_configuration):
    match name:
        case "audio_chirplet":
            print("(audio: synthetic local PackedAudioClips — no fabric)")
            return analyze_declared_task_documents(
                audio_clip_field_samples(_synthetic_audio_clips()),
                basis,
                descriptor_width=DESCRIPTOR_WIDTH,
            )
        case _:
            source = open_task_basis_source(
                basis,
                model_configuration=MODEL_CONFIGURATION,
                dataset_configuration=MEMBERS[name][2],
                source_configuration=source_configuration,
                device=DEVICE,
            )
            return analyze_task_basis_source(
                basis,
                source,
                MODEL_CONFIGURATION,
                source_configuration,
                DEVICE,
                (3, 4),
            )


def _run_member(name: str) -> None:
    source_reference, presentation_reference, _dataset = MEMBERS[name]
    with open(ROOT / source_reference) as handle:
        row = json.load(handle)["task_basis_source_members"][name]
    basis = task_basis_source_case_from_mapping(row["task_basis_source"])
    preconditioning = coefficient_population_preconditioning_from_mapping(
        row["coefficient_preconditioning"]
    )
    presentation = dict(
        task_basis_member_presentation(
            load_configuration(ROOT / presentation_reference)["presentation"],
            name,
        )
    )
    match name:
        case "audio_chirplet":
            presentation["sample_rate"] = 24000
        case _:
            pass
    analyzed = _member_analyzed(name, basis, row["source"])
    prepared = prepare_analyzed_task_basis_source_autoencoding(
        basis,
        analyzed,
        SELECTION,
        preconditioning,
    )
    target_rows = prepared.target.rows
    generator = torch.Generator(device="cpu").manual_seed(271828)
    noise_scale = 0.05 * target_rows.values.std().clamp_min(
        torch.finfo(torch.float32).tiny
    )
    reconstruction_rows = target_rows._replace(
        values=target_rows.values
        + noise_scale
        * torch.randn(
            target_rows.values.shape,
            generator=generator,
            dtype=target_rows.values.dtype,
        )
    )
    task_relation = conditioned_task_basis_metric_relation(
        basis,
        prepared,
        reconstruction_rows,
    )
    interpretation = interpret_task_basis_output(
        basis,
        {},
        prepared,
        reconstruction_rows,
        prepared.target.geometry,
    )
    samples = prepared.source_reference
    (
        temporal_names,
        _temporal_ordinals,
        support_names,
        _support_ordinals,
    ) = _declared_axis_names(basis)
    signature = output_form_signature(
        temporal_axis_count=basis.temporal_axis_count,
        total_axis_count=basis.total_axis_count,
        channel_count=int(samples.channel_counts.max()),
        temporal_axis_names=temporal_names,
        support_axis_names=support_names,
        functional_name=interpretation.relation.basis_name,
    )
    representative = (int(samples.source_identities[0]),)
    arrival = _publish_output_form_artifacts(
        _HostPublisher(),
        signature,
        samples,
        interpretation.reconstruction.values,
        prepared.target.rows,
        reconstruction_rows,
        prepared.encoder.complete_layout,
        task_relation,
        interpretation.relation,
        selection=SELECTION,
        representative_source_identities=representative,
        configuration=presentation,
    )
    output_directory = OUTPUT / name
    receipt = consume_output_form_artifacts(arrival, output_directory)
    print(
        f"\n=== member {name}: T={signature.temporal_axis_count} "
        f"S={signature.support_axis_count} C={signature.channel_count} ==="
    )
    print(f"selection descriptor: {arrival.layout.selection_descriptor}")
    match receipt:
        case {
            "case": "output_form_artifacts_v1",
            "representatives": [
                {"source_identity": int() as retained_identity}
            ],
        }:
            match retained_identity == representative[0]:
                case True:
                    print(
                        "receipt constraint: one representative, "
                        f"source_identity {retained_identity} — OK"
                    )
                case False:
                    raise RuntimeError(
                        f"receipt identity {retained_identity} != "
                        f"{representative[0]}"
                    )
        case malformed:
            raise RuntimeError(f"malformed receipt {malformed!r}")
    for record in receipt["representatives"]:
        for key, value in sorted(record.items()):
            match value:
                case str() as reference if reference.startswith("reports/"):
                    size = (ROOT / reference).stat().st_size
                    print(f"  {key}: {reference} ({size} bytes)")
                case dict() as image_paths:
                    for variant, reference in sorted(image_paths.items()):
                        size = (ROOT / reference).stat().st_size
                        print(
                            f"  {key}.{variant}: {reference} ({size} bytes)"
                        )
                case _:
                    print(f"  {key}: {value}")
    print(f"  amplitude_denominator_law: {receipt['amplitude_denominator_law']}")
    print(f"  coefficient_difference_law: {receipt['coefficient_difference_law']}")


def main() -> None:
    torch.manual_seed(0)
    print(
        "output-form presentation probe — one module, four declared "
        "(T, S, C) signatures"
    )
    print(f"selection fragment: {json.dumps(SELECTION)}")
    for name in ("haar_dragon", "audio_chirplet", "motion_chirplet", "pulse_echo"):
        _run_member(name)


if __name__ == "__main__":
    main()
