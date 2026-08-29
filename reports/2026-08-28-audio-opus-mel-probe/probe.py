"""Opus-vs-chirplet-truncation mel probe (end-to-end evaluation, no model).

Question under test: can the canonical audio chirplet rendering path —
analyze -> epsilon-selected rows -> `synthesize_audio_chirplets` — recover
audio at Opus-comparable rates under the repository's own mel relation
(`measure_audio_waveform_synthesis_relation`)? Both arms are measured by the
identical metric against the identical reference; the Opus arm uses the
same ffmpeg/libopus encoder the Opus donor law declares.

This is a model-free rendering probe of the coefficient path only. Rates:
Opus reports actual encoded bytes; chirplets report retained coefficient
scalars and a naive 16-bit-per-scalar byte bound (an upper bound — no
entropy coding is applied).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from src.data.audio_chirplet_types import audio_chirplet_config_from_mapping
from src.data.audio_chirplet_analysis import analyze_audio_chirplets
from src.data.audio_chirplet_synthesis import (
    PackedAudioChirpletSynthesis,
    synthesize_audio_chirplets,
)
from src.data.audio_media import PackedAudioClips
from src.data.audio_waveform_relation import (
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from src.data.basis_rows import BasisRejectionPolicy
from src.data.header import realize_basis_rejection

OUT = Path(__file__).resolve().parent
RATE = 48000
SECONDS = 4.0
SAMPLES = int(RATE * SECONDS)
OPUS_BITRATES = (16, 24, 32, 48, 64, 96)
EPSILONS = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)


def ffmpeg(*arguments: str) -> None:
    subprocess.run(
        ("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *arguments),
        check=True,
    )


def load_reference(source: Path, start: float, name: str) -> torch.Tensor:
    raw = OUT / f"{name}_reference.f32"
    ffmpeg(
        "-ss", str(start), "-i", str(source), "-t", str(SECONDS),
        "-ac", "1", "-ar", str(RATE), "-f", "f32le", str(raw),
    )
    wave = torch.frombuffer(
        bytearray(raw.read_bytes()), dtype=torch.float32
    ).clone()[:SAMPLES]
    assert wave.shape[0] == SAMPLES, wave.shape
    return wave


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


def synthesis_of(wave: torch.Tensor) -> PackedAudioChirpletSynthesis:
    return PackedAudioChirpletSynthesis(
        values=wave[:, None],
        document_offsets=torch.tensor([0, wave.shape[0]]),
        channel_counts=torch.tensor([1]),
        sample_rate=RATE,
    )


def mel_row(reference: PackedAudioClips, wave: torch.Tensor, mel) -> dict:
    relation = measure_audio_waveform_synthesis_relation(
        reference, synthesis_of(wave), mel
    )
    columns = dict(zip(relation.metric_names, relation.metric_columns[0].tolist()))
    return columns


def opus_arm(name: str, reference_wave: torch.Tensor, reference: PackedAudioClips, mel):
    raw = OUT / f"{name}_reference.f32"
    rows = []
    for kbps in OPUS_BITRATES:
        encoded = OUT / f"{name}_opus_{kbps}k.ogg"
        decoded = OUT / f"{name}_opus_{kbps}k.f32"
        ffmpeg(
            "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", str(raw),
            "-c:a", "libopus", "-b:a", f"{kbps}k", str(encoded),
        )
        ffmpeg(
            "-i", str(encoded), "-ac", "1", "-ar", str(RATE),
            "-f", "f32le", str(decoded),
        )
        wave = torch.frombuffer(
            bytearray(decoded.read_bytes()), dtype=torch.float32
        ).clone()
        wave = torch.nn.functional.pad(
            wave[:SAMPLES], (0, max(0, SAMPLES - wave.shape[0]))
        )
        columns = mel_row(reference, wave, mel)
        rows.append({
            "arm": "opus",
            "bitrate_kbps": kbps,
            "encoded_bytes": encoded.stat().st_size,
            **columns,
        })
        print(f"[{name}] opus {kbps:3d}kbps bytes={encoded.stat().st_size:7d} "
              + " ".join(f"{k}={v:.4g}" for k, v in columns.items() if "mel" in k or "convergence" in k))
    return rows


def chirplet_arm(name: str, reference: PackedAudioClips, mel, basis):
    t0 = time.perf_counter()
    documents = analyze_audio_chirplets(reference, basis, descriptor_width=16)
    t1 = time.perf_counter()
    complete = documents.complete_rows
    total_scalars = int(complete.valid_counts.sum())
    print(f"[{name}] analyzed in {t1-t0:.1f}s: {complete.values.shape[0]} rows, "
          f"{total_scalars} scalars ({total_scalars * 2 / SECONDS / 1000:.0f} kB/s at fp16)")
    rows = []
    for eps in EPSILONS:
        realized = realize_basis_rejection(
            complete,
            documents.intrinsic_graph,
            documents.complete_coefficient_energy,
            BasisRejectionPolicy("probe", eps, 0.0),
        )
        selected = realized.rows
        scalars = int(selected.valid_counts.sum())
        synthesis = synthesize_audio_chirplets(selected, documents.geometry)
        wave = synthesis.values[:SAMPLES, 0]
        columns = mel_row(reference, wave, mel)
        naive_bytes = scalars * 2  # fp16 upper bound, no entropy coding
        rows.append({
            "arm": "chirplet",
            "critical_epsilon": eps,
            "retained_rows": int(selected.values.shape[0]),
            "retained_scalars": scalars,
            "naive_fp16_bytes": naive_bytes,
            "naive_kbps": naive_bytes * 8 / SECONDS / 1000,
            **columns,
        })
        print(f"[{name}] chirplet eps={eps:7.4f} rows={selected.values.shape[0]:7d} "
              f"naive={naive_bytes*8/SECONDS/1000:7.1f}kbps "
              + " ".join(f"{k}={v:.4g}" for k, v in columns.items() if "mel" in k or "convergence" in k))
    return rows


def main() -> None:
    configuration = load_configuration(
        ROOT / "configs" / "sit_joint_haar_audio_motion_pulse_chirplet_autoencoding_10min_h200.json"
    )
    member = configuration["task_basis_source_members"]["audio_chirplet"]
    basis = audio_chirplet_config_from_mapping(
        member["task_basis_source"]["audio_chirplet"]
    )
    mel = audio_mel_relation_config_from_mapping(
        configuration["evaluation"]["members"]["audio_chirplet"]
        ["secondary_metrics"]["audio_synthesis"]
    )
    references = {
        "evalwav": (
            Path.home() / "Music/Music/Media.localized/Music/Unknown Artist/"
            "Unknown Album/sample_6000003_time_balanced_magnitude_rows_per_second_v1_rate_256_target.wav",
            1.0,
        ),
        "mogra": (
            Path.home() / "Music/Music/Media.localized/Music/MOGRA/"
            "夜の帳 – Yoru No Tobari 2026-05-09/夜の帳 – Yoru No Tobari 2026-05-09.mp3",
            600.0,
        ),
    }
    report = {}
    for name, (path, start) in references.items():
        if not path.exists():
            print(f"[{name}] missing: {path}")
            continue
        wave = load_reference(path, start, name)
        reference = clips_of(wave)
        report[name] = {
            "source": str(path),
            "start_seconds": start,
            "opus": opus_arm(name, wave, reference, mel),
            "chirplet": chirplet_arm(name, reference, mel, basis),
        }
    (OUT / "results.json").write_text(json.dumps(report, indent=1))
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
