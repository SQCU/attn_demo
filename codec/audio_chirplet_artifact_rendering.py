"""Bounded host terminal for selected audio chirplet evidence."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

from PIL import Image, ImageDraw
import torch


class AudioChirpletArtifactLayout(NamedTuple):
    sample_rate: int
    channel_count: int
    policy_name: str
    critical_epsilon: float
    child_logit_tail_mass: float
    metric_names: tuple[str, ...]
    representative_names: tuple[str, ...]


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


def _write_metric_plot(
    path: Path,
    values: Sequence[float | int],
    *,
    title: str,
) -> None:
    width, height = 960, 320
    finite = tuple(float(value) for value in values if math.isfinite(value))
    minimum = min(finite)
    maximum = max(finite)
    span = max(maximum - minimum, 1.0e-12)
    points = tuple(
        (
            36 + index * (width - 56) / max(len(values) - 1, 1),
            height - 28 - (float(value) - minimum) * (height - 64) / span,
        )
        for index, value in enumerate(values)
    )
    image = Image.new("RGB", (width, height), (14, 14, 18))
    draw = ImageDraw.Draw(image)
    if len(points) > 1:
        draw.line(points, fill=(100, 190, 255), width=2)
    draw.text((12, 8), title, fill=(240, 240, 240))
    draw.text(
        (12, height - 20),
        f"min={minimum:.8g} max={maximum:.8g}",
        fill=(180, 180, 180),
    )
    image.save(path)


def _render_representative(
    values: Mapping[str, Sequence[float | int]],
    layout: AudioChirpletArtifactLayout,
    output: Path,
    *,
    position: int,
    name: str,
    sample_cursor: int,
    block_cursor: int,
    sample_count: int,
    block_count: int,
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
    metric_paths = {}
    for metric_index, metric_name in enumerate(layout.metric_names):
        metric_path = output / f"{prefix}_{metric_name}_vs_time.png"
        _write_metric_plot(
            metric_path,
            metrics[:, metric_index].tolist(),
            title=(
                f"{metric_name} by chirplet time block | "
                f"{layout.policy_name} | epsilon={layout.critical_epsilon:g} "
                f"tail={layout.child_logit_tail_mass:g}"
            ),
        )
        metric_paths[metric_name] = str(metric_path)
    return {
        "representative": name,
        "document_index": int(values["representative_document_indices"][position]),
        "target_audio": str(target_path),
        "reconstruction_audio": str(reconstruction_path),
        "task_metric_time_series": metric_paths,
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
    records = []
    sample_cursor = 0
    block_cursor = 0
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
                sample_count=sample_counts[position],
                block_count=block_counts[position],
            )
        )
        sample_cursor += sample_counts[position]
        block_cursor += block_counts[position]
    return {
        "policy": layout.policy_name,
        "critical_epsilon": layout.critical_epsilon,
        "child_logit_tail_mass": layout.child_logit_tail_mass,
        "sample_rate": layout.sample_rate,
        "channel_count": layout.channel_count,
        "representatives": records,
    }


__all__ = ["AudioChirpletArtifactLayout", "render_audio_chirplet_artifacts"]
