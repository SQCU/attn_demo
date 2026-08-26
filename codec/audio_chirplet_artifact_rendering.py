"""Bounded host terminal for selected audio chirplet evidence."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import torch

from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    write_metric_grid,
    write_metric_video,
)
from codec.repository_paths import repository_reference
from src.data.video_export import write_rgb_video


class AudioChirpletArtifactLayout(NamedTuple):
    sample_rate: int
    channel_count: int
    policy_name: str
    critical_epsilon: float
    child_logit_tail_mass: float
    metric_names: tuple[str, ...]
    mel_metric_names: tuple[str, ...]
    representative_names: tuple[str, ...]
    coefficient_atlas_frame_count: int
    coefficient_atlas_size: int
    coefficient_atlas_rate: int
    metric_figure_layout: MetricFigureLayout


def _metric_series(
    names: tuple[str, ...],
    columns: torch.Tensor,
    x_values: tuple[float, ...],
    x_label: str,
) -> tuple[MetricSeries, ...]:
    return tuple(
        MetricSeries(
            title=name,
            x_label=x_label,
            x_values=x_values,
            center_values=tuple(
                float(value) for value in columns[:, index].tolist()
            ),
            lower_values=None,
            upper_values=None,
        )
        for index, name in enumerate(names)
    )


def _metric_receipts(
    series: tuple[MetricSeries, ...],
    figure: Path,
) -> dict[str, object]:
    return {
        item.title: {
            "values": item.center_values,
            "mean": float(torch.tensor(item.center_values).mean()),
            "variance": float(
                torch.tensor(item.center_values).var(unbiased=False)
            ),
            "minimum": min(item.center_values),
            "maximum": max(item.center_values),
            "figure": repository_reference(figure),
        }
        for item in series
    }


def _write_waveform(
    path: Path,
    values: Sequence[float | int],
    *,
    channel_count: int,
    sample_rate: int,
) -> None:
    samples = torch.tensor(values, dtype=torch.float32).view(-1, channel_count)
    pcm = (
        samples.clamp(-1.0, 1.0)
        .mul(32767.0)
        .round()
        .to(torch.int16)
        .numpy()
        .tobytes()
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channel_count)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm)


def _render_representative(
    values: Mapping[str, Sequence[float | int]],
    layout: AudioChirpletArtifactLayout,
    output: Path,
    *,
    position: int,
    name: str,
    sample_cursor: int,
    block_cursor: int,
    mel_block_cursor: int,
    sample_count: int,
    block_count: int,
    mel_block_count: int,
) -> dict[str, object]:
    scalar_begin = sample_cursor * layout.channel_count
    scalar_end = scalar_begin + sample_count * layout.channel_count
    prefix = (
        f"{name}_{layout.policy_name}_epsilon_{layout.critical_epsilon:g}"
        f"_tail_{layout.child_logit_tail_mass:g}"
    )
    target_path = output / f"{prefix}_target.wav"
    reconstruction_path = output / f"{prefix}_reconstruction.wav"
    _write_waveform(
        target_path,
        values["target_waveforms"][scalar_begin:scalar_end],
        channel_count=layout.channel_count,
        sample_rate=layout.sample_rate,
    )
    _write_waveform(
        reconstruction_path,
        values["reconstruction_waveforms"][scalar_begin:scalar_end],
        channel_count=layout.channel_count,
        sample_rate=layout.sample_rate,
    )
    metric_width = len(layout.metric_names)
    block_begin = block_cursor * metric_width
    block_end = (block_cursor + block_count) * metric_width
    metrics = torch.tensor(
        values["block_metric_columns"][block_begin:block_end],
        dtype=torch.float64,
    ).view(block_count, metric_width)
    block_seconds = tuple(
        float(value)
        for value in values["block_seconds"][
            block_cursor : block_cursor + block_count
        ]
    )
    task_series = _metric_series(
        layout.metric_names,
        metrics,
        block_seconds,
        "seconds",
    )
    task_metric_path = output / f"{prefix}_task_metrics_vs_time.png"
    write_metric_grid(
        task_metric_path,
        task_series,
        layout.metric_figure_layout,
        heading=(
            f"Chirplet task metrics | {layout.policy_name} | "
            f"epsilon={layout.critical_epsilon:g} "
            f"tail={layout.child_logit_tail_mass:g}"
        ),
    )
    metric_receipts = _metric_receipts(task_series, task_metric_path)
    metric_video_paths = {}
    for metric_index, metric_name in enumerate(layout.metric_names):
        match metric_name:
            case "autoencoding_coefficient_mse" | "coefficient_histogram_kl":
                metric_video_path = output / f"{prefix}_{metric_name}_vs_time.mp4"
                write_metric_video(
                    metric_video_path,
                    metrics[:, metric_index].tolist(),
                    title=(
                        f"{metric_name} | {layout.policy_name} | "
                        f"epsilon={layout.critical_epsilon:g} "
                        f"tail={layout.child_logit_tail_mass:g}"
                    ),
                    rate=24,
                    x_values=block_seconds,
                    x_label="seconds",
                )
                metric_video_paths[metric_name] = repository_reference(
                    metric_video_path
                )
            case _:
                pass
    mel_metric_width = len(layout.mel_metric_names)
    mel_begin = mel_block_cursor * mel_metric_width
    mel_end = (mel_block_cursor + mel_block_count) * mel_metric_width
    mel_metrics = torch.tensor(
        values["mel_block_metric_columns"][mel_begin:mel_end],
        dtype=torch.float64,
    ).view(mel_block_count, mel_metric_width)
    mel_seconds = tuple(
        float(value)
        for value in values["mel_seconds"][
            mel_block_cursor : mel_block_cursor + mel_block_count
        ]
    )
    mel_series = _metric_series(
        layout.mel_metric_names,
        mel_metrics,
        mel_seconds,
        "seconds",
    )
    mel_metric_path = output / f"{prefix}_secondary_metrics_vs_time.png"
    write_metric_grid(
        mel_metric_path,
        mel_series,
        layout.metric_figure_layout,
        heading=(
            f"Named synthesis metrics | {layout.policy_name} | "
            f"epsilon={layout.critical_epsilon:g} "
            f"tail={layout.child_logit_tail_mass:g}"
        ),
    )
    mel_metric_receipts = _metric_receipts(mel_series, mel_metric_path)
    mel_metric_videos = {}
    for metric_index, metric_name in enumerate(layout.mel_metric_names):
        match metric_name:
            case "log_mel_spectrogram_mse" | "mel_energy_symmetric_kl":
                metric_video_path = output / f"{prefix}_{metric_name}_vs_time.mp4"
                write_metric_video(
                    metric_video_path,
                    mel_metrics[:, metric_index].tolist(),
                    title=(
                        f"{metric_name} | {layout.policy_name} | "
                        f"epsilon={layout.critical_epsilon:g} "
                        f"tail={layout.child_logit_tail_mass:g}"
                    ),
                    rate=24,
                    x_values=mel_seconds,
                    x_label="seconds",
                )
                mel_metric_videos[metric_name] = repository_reference(
                    metric_video_path
                )
            case _:
                pass
    atlas_paths = {}
    atlas_scalar_count = (
        layout.coefficient_atlas_frame_count
        * 3
        * layout.coefficient_atlas_size
        * layout.coefficient_atlas_size
    )
    atlas_begin = position * atlas_scalar_count
    atlas_end = atlas_begin + atlas_scalar_count
    for variant in ("target", "reconstruction", "difference"):
        atlas = torch.tensor(
            values[f"{variant}_coefficient_atlas"][atlas_begin:atlas_end],
            dtype=torch.float32,
        ).view(
            layout.coefficient_atlas_frame_count,
            3,
            layout.coefficient_atlas_size,
            layout.coefficient_atlas_size,
        ).permute(0, 2, 3, 1)
        atlas_path = output / f"{prefix}_{variant}_coefficient_atlas.mp4"
        write_rgb_video(
            atlas_path,
            atlas,
            rate=layout.coefficient_atlas_rate,
        )
        atlas_paths[variant] = repository_reference(atlas_path)
    return {
        "representative": name,
        "document_index": int(values["representative_document_indices"][position]),
        "target_audio": repository_reference(target_path),
        "reconstruction_audio": repository_reference(reconstruction_path),
        "task_metric_time_relation": metric_receipts,
        "task_metric_figure": repository_reference(task_metric_path),
        "task_metric_videos": metric_video_paths,
        "secondary_metric_time_relation": mel_metric_receipts,
        "secondary_metric_figure": repository_reference(mel_metric_path),
        "secondary_metric_videos": mel_metric_videos,
        "coefficient_atlas_videos": atlas_paths,
    }


def render_audio_chirplet_artifacts(
    values: Mapping[str, Sequence[float | int]],
    layout: AudioChirpletArtifactLayout,
    output_directory: str | Path,
) -> dict[str, object]:
    """Write WAV pairs and task-error trajectories for selected documents."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    sample_counts = tuple(int(value) for value in values["sample_counts"])
    block_counts = tuple(int(value) for value in values["block_counts"])
    mel_block_counts = tuple(int(value) for value in values["mel_block_counts"])
    records = []
    sample_cursor = 0
    block_cursor = 0
    mel_block_cursor = 0
    for position, name in enumerate(layout.representative_names):
        records.append(
            _render_representative(
                values,
                layout,
                output,
                position=position,
                name=name,
                sample_cursor=sample_cursor,
                block_cursor=block_cursor,
                mel_block_cursor=mel_block_cursor,
                sample_count=sample_counts[position],
                block_count=block_counts[position],
                mel_block_count=mel_block_counts[position],
            )
        )
        sample_cursor += sample_counts[position]
        block_cursor += block_counts[position]
        mel_block_cursor += mel_block_counts[position]
    return {
        "policy": layout.policy_name,
        "critical_epsilon": layout.critical_epsilon,
        "child_logit_tail_mass": layout.child_logit_tail_mass,
        "sample_rate": layout.sample_rate,
        "channel_count": layout.channel_count,
        "representatives": records,
    }


__all__ = ["AudioChirpletArtifactLayout", "render_audio_chirplet_artifacts"]
