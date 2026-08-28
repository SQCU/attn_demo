"""Bounded host terminal for selected audio chirplet evidence."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

from PIL import Image, ImageDraw
import torch

from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    write_metric_grid,
)
from codec.repository_paths import repository_reference
from src.data.coefficient_population_preconditioning import (
    COEFFICIENT_POPULATION_PRECONDITIONING_LAW,
)
from src.data.video_export import open_video_sink


class AudioChirpletArtifactLayout(NamedTuple):
    target_sample_rate: int
    reconstruction_sample_rate: int
    target_channel_count: int
    reconstruction_channel_count: int
    policy_name: str
    critical_epsilon: float
    child_logit_tail_mass: float
    metric_names: tuple[str, ...]
    mel_metric_names: tuple[str, ...]
    representative_names: tuple[str, ...]
    representative_source_identities: tuple[int, ...]
    coefficient_atlas_frame_count: int
    coefficient_atlas_size: int
    coefficient_atlas_rate: int
    coefficient_atlas_contrast_magnification: float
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
) -> int:
    samples = torch.tensor(values, dtype=torch.float32).view(-1, channel_count)
    clipped_scalar_count = int(
        torch.count_nonzero((samples < -1.0) | (samples > 1.0))
    )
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
    return clipped_scalar_count


def _complete_metric_layout(
    series: tuple[MetricSeries, ...],
    layout: MetricFigureLayout,
) -> MetricFigureLayout:
    return layout._replace(
        rows=(len(series) + layout.columns - 1) // layout.columns
    )


def _coefficient_atlas_tensor(
    values: Mapping[str, Sequence[float | int]],
    layout: AudioChirpletArtifactLayout,
    variant: str,
    atlas_begin: int,
    atlas_end: int,
) -> torch.Tensor:
    return torch.tensor(
        values[f"{variant}_coefficient_atlas"][atlas_begin:atlas_end],
        dtype=torch.float32,
    ).view(
        layout.coefficient_atlas_frame_count,
        3,
        layout.coefficient_atlas_size,
        layout.coefficient_atlas_size,
    ).permute(0, 2, 3, 1)


def _write_coefficient_atlas_comparison(
    path: Path,
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    difference: torch.Tensor,
    layout: AudioChirpletArtifactLayout,
) -> None:
    size = layout.coefficient_atlas_size
    output_size = size * 2
    sink = open_video_sink(path, output_size, layout.coefficient_atlas_rate)
    for target_frame, reconstruction_frame, difference_frame in zip(
        target,
        reconstruction,
        difference,
        strict=True,
    ):
        canvas = torch.zeros(output_size, output_size, 3, dtype=torch.float32)
        canvas[:size, :size] = target_frame
        canvas[:size, size:] = reconstruction_frame
        canvas[size:, :size] = difference_frame
        image = Image.fromarray(
            canvas.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy(),
            mode="RGB",
        )
        draw = ImageDraw.Draw(image)
        for origin, label in (
            ((0, 0), "TARGET COEFFICIENT ATLAS"),
            ((size, 0), "RECONSTRUCTION COEFFICIENT ATLAS"),
            ((0, size), "MAGNIFIED FALSE-COLOR DIFFERENCE"),
        ):
            draw.rectangle(
                (
                    origin[0],
                    origin[1],
                    origin[0] + size,
                    origin[1] + 20,
                ),
                fill=(0, 0, 0),
            )
            draw.text(
                (origin[0] + 6, origin[1] + 5),
                label,
                fill=(255, 255, 255),
            )
        draw.multiline_text(
            (size + 12, size + 16),
            (
                "SIGNED COMPLEX CHIRPLET COEFFICIENTS\n\n"
                "values divided by population sigma\n"
                "red: positive real\n"
                "green: negative real\n"
                "blue: imaginary magnitude\n\n"
                "atlas contrast magnification: "
                f"{layout.coefficient_atlas_contrast_magnification:g}x"
            ),
            fill=(230, 230, 230),
            spacing=6,
        )
        frame = torch.frombuffer(
            bytearray(image.tobytes()),
            dtype=torch.uint8,
        ).reshape(output_size, output_size, 3).to(torch.float32) / 255.0
        sink.write_frame(frame)
    sink.close()


def _render_representative(
    values: Mapping[str, Sequence[float | int]],
    layout: AudioChirpletArtifactLayout,
    output: Path,
    *,
    position: int,
    name: str,
    target_sample_cursor: int,
    reconstruction_sample_cursor: int,
    block_cursor: int,
    mel_block_cursor: int,
    target_sample_count: int,
    reconstruction_sample_count: int,
    block_count: int,
    mel_block_count: int,
) -> dict[str, object]:
    target_scalar_begin = target_sample_cursor * layout.target_channel_count
    target_scalar_end = (
        target_scalar_begin + target_sample_count * layout.target_channel_count
    )
    reconstruction_scalar_begin = (
        reconstruction_sample_cursor * layout.reconstruction_channel_count
    )
    reconstruction_scalar_end = (
        reconstruction_scalar_begin
        + reconstruction_sample_count * layout.reconstruction_channel_count
    )
    prefix = (
        f"{name}_{layout.policy_name}_epsilon_{layout.critical_epsilon:g}"
        f"_tail_{layout.child_logit_tail_mass:g}"
    )
    target_path = output / f"{prefix}_target.wav"
    reconstruction_path = output / f"{prefix}_reconstruction.wav"
    target_wav_clipped_scalar_count = _write_waveform(
        target_path,
        values["target_waveforms"][target_scalar_begin:target_scalar_end],
        channel_count=layout.target_channel_count,
        sample_rate=layout.target_sample_rate,
    )
    reconstruction_wav_clipped_scalar_count = _write_waveform(
        reconstruction_path,
        values["reconstruction_waveforms"][
            reconstruction_scalar_begin:reconstruction_scalar_end
        ],
        channel_count=layout.reconstruction_channel_count,
        sample_rate=layout.reconstruction_sample_rate,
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
    combined_series = task_series + mel_series
    metric_layout = _complete_metric_layout(
        combined_series,
        layout.metric_figure_layout,
    )
    metric_path = output / f"{prefix}_metrics_vs_time.png"
    metric_heading = (
        f"Chirplet task and named synthesis metrics | {layout.policy_name} | "
        f"epsilon={layout.critical_epsilon:g} "
        f"tail={layout.child_logit_tail_mass:g}"
    )
    write_metric_grid(
        metric_path,
        combined_series,
        metric_layout,
        heading=metric_heading,
    )
    metric_receipts = _metric_receipts(task_series, metric_path)
    mel_metric_receipts = _metric_receipts(mel_series, metric_path)
    atlas_scalar_count = (
        layout.coefficient_atlas_frame_count
        * 3
        * layout.coefficient_atlas_size
        * layout.coefficient_atlas_size
    )
    atlas_begin = position * atlas_scalar_count
    atlas_end = atlas_begin + atlas_scalar_count
    target_atlas = _coefficient_atlas_tensor(
        values,
        layout,
        "target",
        atlas_begin,
        atlas_end,
    )
    reconstruction_atlas = _coefficient_atlas_tensor(
        values,
        layout,
        "reconstruction",
        atlas_begin,
        atlas_end,
    )
    difference_atlas = _coefficient_atlas_tensor(
        values,
        layout,
        "difference",
        atlas_begin,
        atlas_end,
    )
    atlas_path = output / f"{prefix}_coefficient_atlas_comparison.mp4"
    _write_coefficient_atlas_comparison(
        atlas_path,
        target_atlas,
        reconstruction_atlas,
        difference_atlas,
        layout,
    )
    return {
        "case": "source_assigned_audio_chirplet_source_form_representative_v3",
        "representative": name,
        "source_identity": layout.representative_source_identities[position],
        "document_index": int(values["representative_document_indices"][position]),
        "target_audio": repository_reference(target_path),
        "reconstruction_audio": repository_reference(reconstruction_path),
        "target_sample_count": target_sample_count,
        "reconstruction_sample_count": reconstruction_sample_count,
        "target_wav_clipped_scalar_count": target_wav_clipped_scalar_count,
        "reconstruction_wav_clipped_scalar_count": (
            reconstruction_wav_clipped_scalar_count
        ),
        "task_metric_time_relation": metric_receipts,
        "secondary_metric_time_relation": mel_metric_receipts,
        "metric_time_figure": repository_reference(metric_path),
        "coefficient_atlas_comparison_video": repository_reference(atlas_path),
        "coefficient_atlas_panel_order": {
            "top_left": "target",
            "top_right": "reconstruction",
            "bottom_left": "magnified_false_color_difference",
            "bottom_right": "signed_complex_color_legend",
        },
    }


def render_audio_chirplet_artifacts(
    values: Mapping[str, Sequence[float | int]],
    layout: AudioChirpletArtifactLayout,
    output_directory: str | Path,
) -> dict[str, object]:
    """Write WAV pairs and task-error trajectories for selected documents."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    target_sample_counts = tuple(
        int(value) for value in values["target_sample_counts"]
    )
    reconstruction_sample_counts = tuple(
        int(value) for value in values["reconstruction_sample_counts"]
    )
    block_counts = tuple(int(value) for value in values["block_counts"])
    mel_block_counts = tuple(int(value) for value in values["mel_block_counts"])
    records = []
    target_sample_cursor = 0
    reconstruction_sample_cursor = 0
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
                target_sample_cursor=target_sample_cursor,
                reconstruction_sample_cursor=reconstruction_sample_cursor,
                block_cursor=block_cursor,
                mel_block_cursor=mel_block_cursor,
                target_sample_count=target_sample_counts[position],
                reconstruction_sample_count=(
                    reconstruction_sample_counts[position]
                ),
                block_count=block_counts[position],
                mel_block_count=mel_block_counts[position],
            )
        )
        target_sample_cursor += target_sample_counts[position]
        reconstruction_sample_cursor += reconstruction_sample_counts[position]
        block_cursor += block_counts[position]
        mel_block_cursor += mel_block_counts[position]
    return {
        "case": "source_assigned_audio_chirplet_source_form_artifacts_v3",
        "policy": layout.policy_name,
        "critical_epsilon": layout.critical_epsilon,
        "child_logit_tail_mass": layout.child_logit_tail_mass,
        "target_sample_rate": layout.target_sample_rate,
        "reconstruction_sample_rate": layout.reconstruction_sample_rate,
        "target_channel_count": layout.target_channel_count,
        "reconstruction_channel_count": layout.reconstruction_channel_count,
        "coefficient_atlas_normalization": (
            COEFFICIENT_POPULATION_PRECONDITIONING_LAW
        ),
        "coefficient_atlas_contrast_magnification": (
            layout.coefficient_atlas_contrast_magnification
        ),
        "coefficient_atlas_contrast_law": (
            "log1p_population_normalized_color_times_magnification_divided_"
            "by_log1p_magnification_v1"
        ),
        "wav_clipping_law": (
            "scalar_amplitude_strictly_outside_closed_interval_negative_"
            "one_positive_one_before_int16_clamp_v1"
        ),
        "representatives": records,
    }


__all__ = ["AudioChirpletArtifactLayout", "render_audio_chirplet_artifacts"]
