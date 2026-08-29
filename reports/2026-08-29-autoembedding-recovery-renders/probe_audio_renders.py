"""Prove audio unembeds from the current basis: waveforms and spectrograms.

Autoembeds real Opus-authority clips through the trained affine pair and
synthesizes audio back through the canonical dual. Emits, per document:
original / dual-of-complete-rows / policy-truncated / autoembedded WAV
files and one spectrogram comparison figure, plus relative waveform
errors in float64.

Probe script, not a test (test embargo per CLAUDE.md). Run:

    uv run --frozen --extra viz python \
      reports/2026-08-29-autoembedding-recovery-renders/probe_audio_renders.py \
      <checkpoint.pt> <output-directory>
"""

import json
import sys
import wave
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_recovered_images import _autoembed_rows

from codec.task_basis_presentation import task_basis_policy_for_step
from codec.task_basis_source_operations import (
    analyze_task_basis_source,
    open_task_basis_source,
    prepare_analyzed_task_basis_source_autoencoding,
)
from codec.task_basis_experiment import DTYPES, build_task_basis_codec
from src.data.audio_chirplet_synthesis import synthesize_audio_chirplets
from src.data.task_basis_source_case import (
    task_basis_source_members_from_mapping,
    task_basis_source_member_by_name,
)


SAMPLE_IDS = (0, 1)
VARIANTS = (
    "original",
    "dual of complete rows",
    "policy-truncated",
    "autoembedded",
)


def _write_wav(path, samples, sample_rate):
    scaled = (
        (samples.clamp(-1.0, 1.0) * 32767.0)
        .to(torch.int16)
        .cpu()
        .numpy()
    )
    with wave.open(str(path), "wb") as sink:
        sink.setnchannels(scaled.shape[1])
        sink.setsampwidth(2)
        sink.setframerate(sample_rate)
        sink.writeframes(scaled.tobytes())


def _document_samples(values, offsets, document, channels):
    start = int(offsets[document])
    stop = int(offsets[document + 1])
    return values[start:stop, :channels]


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
    member = task_basis_source_member_by_name(members, "audio_chirplet")
    report = {"checkpoint": str(checkpoint_path), "documents": {}}
    with torch.no_grad():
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
        task_output, _normalized_target, _normalized_output = (
            _autoembed_rows(model, packet, row_capacity)
        )
        conditioning = prepared.target
        clips = analyzed.source_clips
        selected = packet.rows
        syntheses = tuple(
            synthesize_audio_chirplets(rows, conditioning.geometry)
            for rows in (
                conditioning.complete_rows,
                selected,
                selected._replace(
                    values=task_output.to(selected.values.dtype)
                ),
            )
        )
        sample_rate = int(conditioning.sample_rate)
        document_count = clips.document_offsets.shape[0] - 1
        figure, axes = plot.subplots(
            document_count,
            4,
            figsize=(16, 3.2 * document_count),
            squeeze=False,
        )
        for document in range(document_count):
            channels = int(clips.channel_counts[document])
            original = _document_samples(
                clips.values, clips.document_offsets, document, channels
            ).float()
            waves = [original] + [
                _document_samples(
                    synthesis.values,
                    synthesis.document_offsets,
                    document,
                    channels,
                ).float()[: original.shape[0]]
                for synthesis in syntheses
            ]
            errors = {}
            denominator = float(original.double().square().sum())
            for name, samples in zip(VARIANTS[1:], waves[1:]):
                errors[name] = float(
                    (samples.double() - original.double())
                    .square()
                    .sum()
                    / denominator
                )
            report["documents"][document] = {
                "sample_count": int(original.shape[0]),
                "relative_waveform_error": errors,
            }
            for column, (name, samples) in enumerate(zip(VARIANTS, waves)):
                axes[document][column].specgram(
                    samples[:, 0].cpu().numpy(),
                    Fs=sample_rate,
                    NFFT=1024,
                    noverlap=768,
                    cmap="magma",
                )
                axes[document][column].set_title(
                    f"doc {document}: {name}", fontsize=8
                )
                slug = name.replace(" ", "_")
                _write_wav(
                    output_directory / f"doc{document}_{slug}.wav",
                    samples,
                    sample_rate,
                )
            print(document, json.dumps(report["documents"][document]))
        figure.tight_layout()
        figure.savefig(output_directory / "audio_spectrograms.png", dpi=110)
        plot.close(figure)
    (output_directory / "audio_render_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("wrote", output_directory / "audio_render_report.json")


match __name__:
    case "__main__":
        main()
