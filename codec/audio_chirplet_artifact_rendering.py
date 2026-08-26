"""Bounded host terminal for selected audio chirplet evidence."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

from PIL import Image, ImageDraw
import torch

from src.data.video_export import open_video_sink, write_rgb_video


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


def _write_metric_video(
    path: Path,
    values: Sequence[float | int],
    *,
    title: str,
    rate: int,
) -> None:
    size = 512
    finite = tuple(float(value) for value in values if math.isfinite(value))
    minimum = min(finite)
    maximum = max(finite)
    span = max(maximum - minimum, 1.0e-12)
    points = tuple(
        (
            30 + index * (size - 46) / max(len(values) - 1, 1),
            size - 30 - (float(value) - minimum) * (size - 64) / span,
        )
        for index, value in enumerate(values)
    )
    sink = open_video_sink(path, size, rate)
    for terminal in range(len(points)):
        image = Image.new("RGB", (size, size), (14, 14, 18))
        draw = ImageDraw.Draw(image)
        if len(points) > 1:
            draw.line(points, fill=(55, 75, 88), width=2)
        if terminal > 0:
            draw.line(points[: terminal + 1], fill=(100, 190, 255), width=3)
        draw.line(
            ((points[terminal][0], 24), (points[terminal][0], size - 26)),
            fill=(255, 180, 70),
            width=2,
        )
        draw.text((10, 7), title, fill=(240, 240, 240))
        frame = torch.frombuffer(
            bytearray(image.tobytes()),
            dtype=torch.uint8,
        ).reshape(size, size, 3).to(torch.float32) / 255.0
        sink.write_frame(frame)
    sink.close()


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
    metric_paths = {}
    metric_video_paths = {}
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
        if metric_name in (
            "autoencoding_coefficient_mse",
            "coefficient_histogram_kl",
        ):
            metric_video_path = output / f"{prefix}_{metric_name}_vs_time.mp4"
            _write_metric_video(
                metric_video_path,
                metrics[:, metric_index].tolist(),
                title=(
                    f"{metric_name} | {layout.policy_name} | "
                    f"epsilon={layout.critical_epsilon:g} "
                    f"tail={layout.child_logit_tail_mass:g}"
                ),
                rate=24,
            )
            metric_video_paths[metric_name] = str(metric_video_path)
    mel_metric_width = len(layout.mel_metric_names)
    mel_begin = mel_block_cursor * mel_metric_width
    mel_end = (mel_block_cursor + mel_block_count) * mel_metric_width
    mel_metrics = torch.tensor(
        values["mel_block_metric_columns"][mel_begin:mel_end],
        dtype=torch.float64,
    ).view(mel_block_count, mel_metric_width)
    mel_metric_receipts = {}
    for metric_index, metric_name in enumerate(layout.mel_metric_names):
        metric_path = output / f"{prefix}_{metric_name}_vs_time.png"
        _write_metric_plot(
            metric_path,
            mel_metrics[:, metric_index].tolist(),
            title=(
                f"{metric_name} by mel frame | {layout.policy_name} | "
                f"epsilon={layout.critical_epsilon:g} "
                f"tail={layout.child_logit_tail_mass:g}"
            ),
        )
        metric_video_path = output / f"{prefix}_{metric_name}_vs_time.mp4"
        _write_metric_video(
            metric_video_path,
            mel_metrics[:, metric_index].tolist(),
            title=(
                f"{metric_name} | {layout.policy_name} | "
                f"epsilon={layout.critical_epsilon:g} "
                f"tail={layout.child_logit_tail_mass:g}"
            ),
            rate=24,
        )
        column = mel_metrics[:, metric_index]
        mel_metric_receipts[metric_name] = {
            "values": column.tolist(),
            "mean": float(column.mean()),
            "variance": float(column.var(unbiased=False)),
            "minimum": float(column.min()),
            "maximum": float(column.max()),
            "figure": str(metric_path),
            "video": str(metric_video_path),
        }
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
        atlas_paths[variant] = str(atlas_path)
    return {
        "representative": name,
        "document_index": int(values["representative_document_indices"][position]),
        "target_audio": str(target_path),
        "reconstruction_audio": str(reconstruction_path),
        "task_metric_time_series": metric_paths,
        "task_metric_videos": metric_video_paths,
        "secondary_metric_time_relation": mel_metric_receipts,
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
