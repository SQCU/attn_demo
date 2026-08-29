"""Progressive fine-to-coarse corruption stream via rejection sampling.

One 16-second music stream, eight consecutive 2-second segments. Segment k
is sparsified by `sample_basis_rejection` under a progressively harsher
declared density fragment (epsilon ladder as the own-magnitude location,
sibling-deviation and subtree-undercommitment components active, a fresh
seed per segment) and re-synthesized through the canonical dual. Ancestor
closure makes the corruption fine-to-coarse by construction: a node can be
sampled away only after all its descendants are, so fine stages empty
first. Per-segment stage occupancy is retained as the receipt.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from src.data.audio_chirplet_types import audio_chirplet_config_from_mapping
from src.data.audio_chirplet_analysis import analyze_audio_chirplets
from src.data.audio_chirplet_synthesis import synthesize_audio_chirplets
from src.data.audio_media import PackedAudioClips
from src.data.audio_waveform_relation import (
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from src.data.header import sample_basis_rejection

OUT = Path(__file__).resolve().parent
RATE = 48000
SEGMENT_SECONDS = 2.0
SEGMENT_SAMPLES = int(RATE * SEGMENT_SECONDS)
SEGMENT_EPSILONS = (None, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
SOURCE = (
    Path.home()
    / "Music/Music/Media.localized/Music/MOGRA/夜の帳 – Yoru No Tobari 2026-05-09/夜の帳 – Yoru No Tobari 2026-05-09.mp3"
)
START_SECONDS = 600.0


def ffmpeg(*arguments: str) -> None:
    subprocess.run(
        ("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *arguments),
        check=True,
    )


def clips_of(wave: torch.Tensor) -> PackedAudioClips:
    return PackedAudioClips(
        values=wave[:, None],
        document_offsets=torch.tensor([0, wave.shape[0]]),
        channel_counts=torch.tensor([1]),
        sample_rate=RATE,
        sample_ids=torch.tensor([0]),
        duration_indices=torch.tensor([0]),
        media_indices=torch.tensor([0]),
        media_start_samples=torch.tensor([0]),
        artifact_ids=torch.tensor([0]),
    )


def fragment(epsilon: float, seed: int) -> dict:
    return {
        "density": {
            "components": [
                {
                    "density": "own_magnitude_v1",
                    "weight": 2.0,
                    "critical_epsilon": epsilon,
                },
                {"density": "sibling_deviation_v1", "weight": 0.5},
                {"density": "subtree_undercommitment_v1", "weight": 0.5},
            ]
        },
        "sampling_seed": seed,
    }


def main() -> None:
    configuration = load_configuration(
        ROOT
        / "configs"
        / "sit_joint_haar_audio_motion_pulse_chirplet_autoencoding_10min_h200.json"
    )
    member = configuration["task_basis_source_members"]["audio_chirplet"]
    basis = audio_chirplet_config_from_mapping(
        member["task_basis_source"]["audio_chirplet"]
    )
    mel = audio_mel_relation_config_from_mapping(
        configuration["evaluation"]["members"]["audio_chirplet"]
        ["secondary_metrics"]["audio_synthesis"]
    )

    total_seconds = SEGMENT_SECONDS * len(SEGMENT_EPSILONS)
    raw = OUT / "reference.f32"
    ffmpeg(
        "-ss", str(START_SECONDS), "-i", str(SOURCE), "-t", str(total_seconds),
        "-ac", "1", "-ar", str(RATE), "-f", "f32le", str(raw),
    )
    stream = torch.frombuffer(
        bytearray(raw.read_bytes()), dtype=torch.float32
    ).clone()[: SEGMENT_SAMPLES * len(SEGMENT_EPSILONS)]

    output_parts = []
    receipts = []
    for segment, epsilon in enumerate(SEGMENT_EPSILONS):
        wave = stream[segment * SEGMENT_SAMPLES : (segment + 1) * SEGMENT_SAMPLES]
        reference = clips_of(wave)
        documents = analyze_audio_chirplets(reference, basis, descriptor_width=16)
        complete = documents.complete_rows
        if epsilon is None:
            selected = complete
            realized = None
        else:
            realized = sample_basis_rejection(
                complete,
                documents.intrinsic_graph,
                documents.complete_coefficient_energy,
                fragment(epsilon, seed=1000 + segment),
            )
            selected = realized.rows
        synthesis = synthesize_audio_chirplets(selected, documents.geometry)
        reconstructed = synthesis.values[:SEGMENT_SAMPLES, 0]
        relation = measure_audio_waveform_synthesis_relation(
            reference,
            synthesis._replace(
                values=reconstructed[:, None],
                document_offsets=torch.tensor([0, SEGMENT_SAMPLES]),
            ),
            mel,
        )
        columns = dict(
            zip(relation.metric_names, relation.metric_columns[0].tolist())
        )
        stage_counts = torch.bincount(
            selected.refinement_stages,
            minlength=int(complete.refinement_stages.max()) + 1,
        ).tolist()
        complete_stage_counts = torch.bincount(
            complete.refinement_stages,
            minlength=int(complete.refinement_stages.max()) + 1,
        ).tolist()
        receipts.append({
            "segment": segment,
            "critical_epsilon": epsilon,
            "retained_rows": int(selected.values.shape[0]),
            "complete_rows": int(complete.values.shape[0]),
            "stage_retained": stage_counts,
            "stage_complete": complete_stage_counts,
            **columns,
        })
        output_parts.append(reconstructed)
        print(
            f"segment {segment} eps={epsilon} rows "
            f"{int(selected.values.shape[0])}/{int(complete.values.shape[0])} "
            f"stages {stage_counts} "
            f"log_mel_mse={columns.get('log_mel_spectrogram_mse', float('nan')):.4g}"
        )

    degraded = torch.cat(output_parts).clamp(-1.0, 1.0)
    degraded_raw = OUT / "degraded.f32"
    degraded_raw.write_bytes(degraded.numpy().tobytes())
    ffmpeg(
        "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", str(degraded_raw),
        str(OUT / "progressive_corruption_stream.wav"),
    )
    ffmpeg(
        "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", str(raw),
        str(OUT / "reference_stream.wav"),
    )
    (OUT / "receipts.json").write_text(json.dumps(receipts, indent=1))
    print("wrote", OUT / "progressive_corruption_stream.wav")


if __name__ == "__main__":
    main()
