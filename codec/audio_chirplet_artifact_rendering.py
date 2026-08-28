"""Bounded host terminal for audio and chirplet-difference artifacts."""

from __future__ import annotations

import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import torch

from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    write_metric_grid,
)
from codec.repository_paths import repository_reference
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
    synthesis_metric_names: tuple[str, ...]
    representative_names: tuple[str, ...]
    representative_source_identities: tuple[int, ...]
    coefficient_difference_frame_count: int
    coefficient_difference_size: int
    coefficient_difference_rate: int
    difference_magnification: float
    metric_figure_layout: MetricFigureLayout


def _metric_series(
    names: tuple[str, ...],
    columns: torch.Tensor,
    x_values: tuple[float, ...],
) -> tuple[MetricSeries, ...]:
    return tuple(
        MetricSeries(
            title=name,
            x_label="seconds",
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
    output_path: Path,
    values: Sequence[float | int],
    *,
    channel_count: int,
    sample_rate: int,
) -> None:
    pcm = (
        torch.tensor(values, dtype=torch.float32)
        .view(-1, channel_count)
        .clamp(-1.0, 1.0)
        .mul(32767.0)
        .round()
        .to(torch.int16)
        .numpy()
        .tobytes()
    )
    with wave.open(str(output_path), "wb") as output:
        output.setnchannels(channel_count)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm)


def _complete_metric_layout(
    series: tuple[MetricSeries, ...],
    layout: MetricFigureLayout,
) -> MetricFigureLayout:
    return layout._replace(
        rows=(len(series) + layout.columns - 1) // layout.columns
    )


def _coefficient_difference_tensor(
    values: Mapping[str, Sequence[float | int]],
    layout: AudioChirpletArtifactLayout,
    begin: int,
    end: int,
) -> torch.Tensor:
    return torch.tensor(
        values["difference_coefficient_atlas"][begin:end],
        dtype=torch.float32,
    ).view(
        layout.coefficient_difference_frame_count,
        3,
        layout.coefficient_difference_size,
        layout.coefficient_difference_size,
    ).permute(0, 2, 3, 1)


def _write_coefficient_difference_video(
    output_path: Path,
    difference: torch.Tensor,
    layout: AudioChirpletArtifactLayout,
) -> None:
    sink = open_video_sink(
        output_path,
        layout.coefficient_difference_size,
        layout.coefficient_difference_rate,
    )
    for frame in difference:
        sink.write_frame(frame.clamp(0.0, 1.0))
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
    synthesis_cursor: int,
    target_sample_count: int,
    reconstruction_sample_count: int,
    block_count: int,
    synthesis_count: int,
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
    _write_waveform(
        target_path,
        values["target_waveforms"][target_scalar_begin:target_scalar_end],
        channel_count=layout.target_channel_count,
        sample_rate=layout.target_sample_rate,
    )
    _write_waveform(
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
    task_series = _metric_series(
        layout.metric_names,
        torch.tensor(
            values["block_metric_columns"][block_begin:block_end],
            dtype=torch.float64,
        ).view(block_count, metric_width),
        tuple(
            float(value)
            for value in values["block_seconds"][
                block_cursor : block_cursor + block_count
            ]
        ),
    )
    synthesis_width = len(layout.synthesis_metric_names)
    synthesis_begin = synthesis_cursor * synthesis_width
    synthesis_end = (synthesis_cursor + synthesis_count) * synthesis_width
    synthesis_series = _metric_series(
        layout.synthesis_metric_names,
        torch.tensor(
            values["synthesis_metric_columns"][
                synthesis_begin:synthesis_end
            ],
            dtype=torch.float64,
        ).view(synthesis_count, synthesis_width),
        tuple(
            float(value)
            for value in values["synthesis_seconds"][
                synthesis_cursor : synthesis_cursor + synthesis_count
            ]
        ),
    )
    combined_series = task_series + synthesis_series
    metric_path = output / f"{prefix}_mse_and_channel_histogram_kl_vs_time.png"
    write_metric_grid(
        metric_path,
        combined_series,
        _complete_metric_layout(combined_series, layout.metric_figure_layout),
        heading=(
            f"Audio MSE and channel-histogram KL | {layout.policy_name} | "
            f"epsilon={layout.critical_epsilon:g} "
            f"tail={layout.child_logit_tail_mass:g}"
        ),
    )
    difference_scalar_count = (
        layout.coefficient_difference_frame_count
        * 3
        * layout.coefficient_difference_size
        * layout.coefficient_difference_size
    )
    difference_begin = position * difference_scalar_count
    difference_end = difference_begin + difference_scalar_count
    difference_path = output / f"{prefix}_coefficient_false_color_difference.mp4"
    _write_coefficient_difference_video(
        difference_path,
        _coefficient_difference_tensor(
            values,
            layout,
            difference_begin,
            difference_end,
        ),
        layout,
    )
    return {
        "case": "source_assigned_audio_chirplet_source_form_representative_v4",
        "representative": name,
        "source_identity": layout.representative_source_identities[position],
        "document_index": int(values["representative_document_indices"][position]),
        "target_audio": repository_reference(target_path),
        "reconstruction_audio": repository_reference(reconstruction_path),
        "target_sample_count": target_sample_count,
        "reconstruction_sample_count": reconstruction_sample_count,
        "task_metric_time_relation": _metric_receipts(task_series, metric_path),
        "synthesis_metric_time_relation": _metric_receipts(
            synthesis_series,
            metric_path,
        ),
        "metric_time_figure": repository_reference(metric_path),
        "coefficient_false_color_difference_video": repository_reference(
            difference_path
        ),
    }


def render_audio_chirplet_artifacts(
    values: Mapping[str, Sequence[float | int]],
    layout: AudioChirpletArtifactLayout,
    output_directory: str | Path,
) -> dict[str, object]:
    """Write source-form WAV pairs, allowed metrics, and a 4x difference video."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    target_sample_counts = tuple(
        int(value) for value in values["target_sample_counts"]
    )
    reconstruction_sample_counts = tuple(
        int(value) for value in values["reconstruction_sample_counts"]
    )
    block_counts = tuple(int(value) for value in values["block_counts"])
    synthesis_counts = tuple(
        int(value) for value in values["synthesis_block_counts"]
    )
    records = []
    target_sample_cursor = 0
    reconstruction_sample_cursor = 0
    block_cursor = 0
    synthesis_cursor = 0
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
                synthesis_cursor=synthesis_cursor,
                target_sample_count=target_sample_counts[position],
                reconstruction_sample_count=reconstruction_sample_counts[
                    position
                ],
                block_count=block_counts[position],
                synthesis_count=synthesis_counts[position],
            )
        )
        target_sample_cursor += target_sample_counts[position]
        reconstruction_sample_cursor += reconstruction_sample_counts[position]
        block_cursor += block_counts[position]
        synthesis_cursor += synthesis_counts[position]
    return {
        "case": "source_assigned_audio_chirplet_source_form_artifacts_v4",
        "policy": layout.policy_name,
        "critical_epsilon": layout.critical_epsilon,
        "child_logit_tail_mass": layout.child_logit_tail_mass,
        "target_sample_rate": layout.target_sample_rate,
        "reconstruction_sample_rate": layout.reconstruction_sample_rate,
        "target_channel_count": layout.target_channel_count,
        "reconstruction_channel_count": layout.reconstruction_channel_count,
        "coefficient_difference_law": (
            "four_times_population_sigma_normalized_target_minus_"
            "reconstruction_positive_negative_imaginary_magnitude_v1"
        ),
        "difference_magnification": layout.difference_magnification,
        "representatives": records,
    }


__all__ = ["AudioChirpletArtifactLayout", "render_audio_chirplet_artifacts"]
