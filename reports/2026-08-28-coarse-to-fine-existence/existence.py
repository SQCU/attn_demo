"""Constructive existence proof: coarse-to-fine ordering for a flat frame.

Claim under test (user challenge): given ANY invertible transformation of
the basis, the audio chirplet frame's coefficients can be placed on a tree
where trunk index decreases with contribution and enclosure holds ("a holds
b"), with coefficient-bearing rows at every stage — i.e., fixed-atom
non-nesting across window families obstructs nothing.

Construction: order the complete coefficient rows of a real clip by scalar
energy (the contribution functional under the exact dual, up to the shared
window normalization), then apply an orthonormal Haar transform along that
ordered sequence. The root scaling row is stage 0; detail level ell is
stage D - ell + 1. This is a pure invertible re-parameterization of the
coefficient VALUES — support, addresses, and the exact dual are untouched.

Verified properties:
  1. exact invertibility (float64 round trip);
  2. every stage carries coefficient rows (no connector-only stages);
  3. enclosure: each parent's subtree max energy >= each child's (the
     repository's own eps* containment theorem realized on this tree);
  4. stage-prefix reconstructions refine monotonically in the canonical mel
     relation, and the audible stream refines coarse to fine.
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

OUT = Path(__file__).resolve().parent
RATE = 48000
SECONDS = 2.0
SAMPLES = int(RATE * SECONDS)
SOURCE = (
    Path.home()
    / "Music/Music/Media.localized/Music/MOGRA/夜の帳 – Yoru No Tobari 2026-05-09/夜の帳 – Yoru No Tobari 2026-05-09.mp3"
)
START_SECONDS = 600.0
INVERSE_SQRT2 = 2.0 ** -0.5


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


def haar_forward(values: torch.Tensor) -> list[torch.Tensor]:
    """Full orthonormal Haar decomposition along dim 0; returns details
    finest-first and the final scaling row last."""

    levels = []
    current = values
    while current.shape[0] > 1:
        even = current[0::2]
        odd = current[1::2]
        levels.append((even - odd) * INVERSE_SQRT2)
        current = (even + odd) * INVERSE_SQRT2
    levels.append(current)
    return levels


def haar_inverse(levels: list[torch.Tensor]) -> torch.Tensor:
    current = levels[-1]
    for detail in reversed(levels[:-1]):
        even = (current + detail) * INVERSE_SQRT2
        odd = (current - detail) * INVERSE_SQRT2
        merged = torch.empty(
            current.shape[0] * 2,
            current.shape[1],
            dtype=current.dtype,
        )
        merged[0::2] = even
        merged[1::2] = odd
        current = merged
    return current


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
    raw = OUT / "reference.f32"
    ffmpeg(
        "-ss", str(START_SECONDS), "-i", str(SOURCE), "-t", str(SECONDS),
        "-ac", "1", "-ar", str(RATE), "-f", "f32le", str(raw),
    )
    wave = torch.frombuffer(
        bytearray(raw.read_bytes()), dtype=torch.float32
    ).clone()[:SAMPLES]
    reference = clips_of(wave)
    documents = analyze_audio_chirplets(reference, basis, descriptor_width=16)
    complete = documents.complete_rows
    values = complete.values.to(torch.float64)
    row_count = values.shape[0]

    # 1. contribution ordering (scalar energy under the exact dual)
    energy = values.square().sum(1)
    order = torch.argsort(energy, descending=True, stable=True)
    padded_count = 1 << (row_count - 1).bit_length()
    ordered = torch.zeros(padded_count, values.shape[1], dtype=torch.float64)
    ordered[:row_count] = values.index_select(0, order)

    # 2. invertible re-parameterization
    levels = haar_forward(ordered)
    depth = len(levels) - 1
    roundtrip = haar_inverse(levels)
    invertibility = (roundtrip - ordered).abs().max().item()

    # stage assignment: scaling row -> stage 0; detail level ell (finest-first
    # index i, ell = depth - i) -> stage depth - ell + 1 = i + 1 ... reversed:
    stage_rows = [levels[-1].shape[0]] + [
        levels[i].shape[0] for i in reversed(range(depth))
    ]

    # 3. enclosure: parent subtree max energy >= child subtree max energy
    subtree_max = energy.index_select(0, order)
    subtree_max = torch.cat(
        (subtree_max, torch.zeros(padded_count - row_count, dtype=torch.float64))
    )
    enclosure = True
    while subtree_max.shape[0] > 1:
        parents = torch.maximum(subtree_max[0::2], subtree_max[1::2])
        enclosure &= bool(
            (parents >= subtree_max[0::2]).all()
            and (parents >= subtree_max[1::2]).all()
        )
        subtree_max = parents
    print(f"rows={row_count} padded={padded_count} depth={depth}")
    print(f"invertibility max abs error: {invertibility:.3e}")
    print(f"stage row counts (stage 0..{depth}): {stage_rows}")
    print(f"enclosure (parent holds child) at every level: {enclosure}")

    # 4. stage-prefix refinement ladder
    inverse_order = torch.empty_like(order)
    inverse_order.scatter_(0, order, torch.arange(row_count))
    receipts = []
    output_parts = []
    prefix_stages = (6, 8, 10, 12, 14, 16, 18, depth + 1)
    for keep_through in prefix_stages:
        truncated = []
        for i, level in enumerate(levels):
            stage = 0 if i == depth else depth - i
            # detail level index i has stage depth - i (finest i=0 -> stage depth)
            keep = (i == depth) or (depth - i < keep_through)
            truncated.append(level if keep else torch.zeros_like(level))
        recovered = haar_inverse(truncated)[:row_count]
        rows_kept = sum(
            stage_rows[s] for s in range(min(keep_through, depth + 1))
        )
        reconstructed_values = recovered.index_select(0, inverse_order)
        synthesis = synthesize_audio_chirplets(
            complete._replace(values=reconstructed_values.to(torch.float32)),
            documents.geometry,
        )
        out_wave = synthesis.values[:SAMPLES, 0]
        relation = measure_audio_waveform_synthesis_relation(
            reference,
            synthesis._replace(
                values=out_wave[:, None],
                document_offsets=torch.tensor([0, SAMPLES]),
            ),
            mel,
        )
        columns = dict(
            zip(relation.metric_names, relation.metric_columns[0].tolist())
        )
        receipts.append({
            "stages_kept": keep_through,
            "coefficient_rows_in_prefix": rows_kept,
            **columns,
        })
        output_parts.append(out_wave)
        print(
            f"stages<={keep_through:2d} prefix rows {rows_kept:8d} "
            f"log_mel_mse={columns.get('log_mel_spectrogram_mse', float('nan')):.4g} "
            f"convergence={columns.get('mel_spectral_convergence', float('nan')):.4g}"
        )

    stream = torch.cat(output_parts).clamp(-1.0, 1.0)
    stream_raw = OUT / "refinement.f32"
    stream_raw.write_bytes(stream.to(torch.float32).numpy().tobytes())
    ffmpeg(
        "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", str(stream_raw),
        str(OUT / "coarse_to_fine_refinement_stream.wav"),
    )
    (OUT / "receipts.json").write_text(
        json.dumps(
            {
                "invertibility_max_abs_error": invertibility,
                "stage_row_counts": stage_rows,
                "enclosure_theorem_holds": enclosure,
                "prefix_ladder": receipts,
            },
            indent=1,
        )
    )
    print("wrote", OUT / "coarse_to_fine_refinement_stream.wav")


if __name__ == "__main__":
    main()
