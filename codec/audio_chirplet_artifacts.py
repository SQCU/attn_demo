"""Device selection and asynchronous arrival for audio chirplet evidence."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.arrival import Arrival

from codec.audio_chirplet_artifact_rendering import (
    AudioChirpletArtifactLayout,
    render_audio_chirplet_artifacts,
)
from codec.metric_figure_rendering import MetricFigureLayout
from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.task_basis_artifacts import (
    representative_document_indices,
    task_metric_table,
)
from src.data.audio_media import PackedAudioClips
from src.data.audio_chirplet_types import PackedAudioChirpletDocuments
from src.data.audio_chirplet_relation import audio_chirplet_coefficient_union
from src.data.audio_waveform_relation import AudioMelTimeRelation
from src.data.basis_rows import PackedBasisRows
from src.data.source_sampling import exclusive_prefix_offsets
from src.data.task_metric_relation import TaskMetricRelation, TaskMetricTable


class AudioChirpletArtifactArrival(NamedTuple):
    values: Arrival[dict[str, tuple[float | int, ...]]]
    layout: AudioChirpletArtifactLayout


def _retain_arrived_values(values):
    return values


def _packed_waveform_positions(
    clips: PackedAudioClips,
    selected: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    counts = clips.document_offsets.diff().index_select(0, selected)
    selected_offsets = exclusive_prefix_offsets(counts)
    output_document_ids = torch.repeat_interleave(
        torch.arange(
            selected.shape[0],
            dtype=torch.int64,
            device=selected.device,
        ),
        counts,
    )
    local_samples = (
        torch.arange(selected_offsets[-1], device=selected.device)
        - selected_offsets[output_document_ids]
    )
    source_positions = (
        clips.document_offsets[selected[output_document_ids]] + local_samples
    )
    return counts, source_positions


def _selected_time_blocks(
    relation: TaskMetricTable,
    selected_sample_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    retained = torch.isin(relation.axis_coordinates[:, 0], selected_sample_ids)
    sample_ids = relation.axis_coordinates[retained, 0]
    selected_positions = (
        sample_ids[:, None] == selected_sample_ids[None, :]
    ).to(torch.int64).argmax(1)
    coordinates = relation.axis_coordinates[retained]
    order = torch.arange(coordinates.shape[0], device=coordinates.device)
    for axis in range(coordinates.shape[1] - 1, 0, -1):
        order = order[
            torch.argsort(coordinates[order, axis], stable=True)
        ]
    order = order[torch.argsort(selected_positions[order], stable=True)]
    return (
        torch.bincount(selected_positions, minlength=selected_sample_ids.shape[0]),
        coordinates[order, 1].to(torch.float32) / 24.0,
        relation.metric_columns[retained][order],
    )


def _selected_mel_time_blocks(
    relation: AudioMelTimeRelation,
    selected_sample_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    retained = torch.isin(relation.sample_ids, selected_sample_ids)
    sample_ids = relation.sample_ids[retained]
    selected_positions = (
        sample_ids[:, None] == selected_sample_ids[None, :]
    ).to(torch.int64).argmax(1)
    seconds = relation.seconds[retained]
    order = torch.argsort(seconds, stable=True)
    order = order[torch.argsort(selected_positions[order], stable=True)]
    return (
        torch.bincount(selected_positions, minlength=selected_sample_ids.shape[0]),
        seconds[order],
        relation.metric_columns[retained][order],
    )


def _coefficient_colors(values: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            values[..., 0].clamp_min(0.0).mean(1),
            (-values[..., 0]).clamp_min(0.0).mean(1),
            values[..., 1].abs().mean(1),
        ),
        dim=1,
    )


def _coefficient_atlas(
    documents: PackedAudioChirpletDocuments,
    selected_documents: torch.Tensor,
    colors: torch.Tensor,
    *,
    frame_count: int,
    size: int,
    magnification: float,
) -> torch.Tensor:
    rows = documents.rows
    selected_positions = (
        rows.document_ids[:, None] == selected_documents[None, :]
    ).to(torch.int64).argmax(1)
    selected_live = torch.isin(rows.document_ids, selected_documents)
    row_positions = torch.nonzero(selected_live).flatten()
    document_ids = rows.document_ids.index_select(0, row_positions)
    representative_ids = selected_positions.index_select(0, row_positions)
    addresses = rows.addresses.index_select(0, row_positions)
    scale = addresses[:, 0]
    window_lengths = torch.tensor(
        documents.window_lengths,
        dtype=torch.int64,
        device=rows.values.device,
    )
    hop_lengths = torch.tensor(
        documents.hop_lengths,
        dtype=torch.int64,
        device=rows.values.device,
    )
    frame = torch.div(
        addresses[:, 1]
        * hop_lengths[scale]
        * frame_count,
        documents.sample_counts[document_ids],
        rounding_mode="floor",
    ).clamp_max(frame_count - 1)
    frequency = torch.div(
        (addresses[:, 2] * 2 + window_lengths[scale]) * size,
        window_lengths[scale] * 2,
        rounding_mode="floor",
    ).clamp(0, size - 1)
    panel_count = len(documents.window_lengths) * len(
        documents.chirp_rates_hz_per_second
    )
    panel = scale * len(documents.chirp_rates_hz_per_second) + addresses[:, 3]
    destination = (
        (representative_ids * frame_count + frame) * size * panel_count
        + frequency * panel_count
        + panel
    )
    flat_count = selected_documents.shape[0] * frame_count * size * panel_count
    atlas = torch.zeros(
        flat_count,
        3,
        dtype=torch.float32,
        device=rows.values.device,
    ).index_add(0, destination, colors.index_select(0, row_positions))
    counts = torch.zeros(
        flat_count,
        dtype=torch.float32,
        device=rows.values.device,
    ).index_add(0, destination, torch.ones_like(destination, dtype=torch.float32))
    atlas = atlas / counts.clamp_min(1.0)[:, None]
    atlas = atlas.view(
        selected_documents.shape[0] * frame_count,
        size,
        panel_count,
        3,
    ).permute(0, 3, 1, 2)
    atlas = F.interpolate(atlas, size=(size, size), mode="nearest")
    atlas = torch.log1p(atlas * magnification) / torch.log1p(
        atlas.new_tensor(magnification)
    )
    return atlas.view(selected_documents.shape[0], frame_count, 3, size, size)


def _coefficient_atlases(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedBasisRows,
    selected_documents: torch.Tensor,
    *,
    frame_count: int,
    size: int,
    magnification: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scalar_capacity = target.channel_capacity * 2
    target_values = target.rows.values[:, :scalar_capacity].to(torch.float32).view(
        target.rows.values.shape[0], target.channel_capacity, 2
    )
    reconstruction_values = reconstruction.values[:, :scalar_capacity].to(
        torch.float32
    ).view(reconstruction.values.shape[0], target.channel_capacity, 2)
    target_scale = target.coefficient_rms.index_select(
        0,
        target.rows.document_ids,
    )
    reconstruction_scale = target.coefficient_rms.index_select(
        0,
        reconstruction.document_ids,
    )
    target_colors = _coefficient_colors(
        target_values / target_scale[:, None, None]
    )
    reconstruction_colors = _coefficient_colors(
        reconstruction_values / reconstruction_scale[:, None, None]
    )
    union = audio_chirplet_coefficient_union(target, reconstruction)
    union_target = union.target_values.view(
        union.target_values.shape[0],
        target.channel_capacity,
        2,
    )
    union_reconstruction = union.reconstruction_values.view(
        union.reconstruction_values.shape[0],
        target.channel_capacity,
        2,
    )
    union_scale = target.coefficient_rms.index_select(0, union.document_ids)
    difference_colors = _coefficient_colors(
        (union_target - union_reconstruction) / union_scale[:, None, None]
    )
    operands = {
        "frame_count": frame_count,
        "size": size,
        "magnification": magnification,
    }
    return (
        _coefficient_atlas(target, selected_documents, target_colors, **operands),
        _coefficient_atlas(
            target._replace(rows=reconstruction),
            selected_documents,
            reconstruction_colors,
            **operands,
        ),
        _coefficient_atlas(
            target._replace(
                rows=PackedBasisRows(
                    values=union.target_values - union.reconstruction_values,
                    addresses=union.addresses,
                    morton_codes=torch.zeros_like(union.document_ids),
                    morton_depths=torch.zeros_like(union.document_ids),
                    valid_counts=union.scalar_counts,
                    document_ids=union.document_ids,
                    document_offsets=exclusive_prefix_offsets(
                        torch.bincount(
                            union.document_ids,
                            minlength=target.sample_counts.shape[0],
                        )
                    ),
                )
            ),
            selected_documents,
            difference_colors,
            **operands,
        ),
    )


def _publish_audio_chirplet_artifacts(
    publisher: CudaNamedTensorArrivalPublisher,
    target: PackedAudioClips,
    reconstruction: PackedAudioClips,
    target_coefficients: PackedAudioChirpletDocuments,
    reconstruction_coefficient_rows: PackedBasisRows,
    relation: TaskMetricRelation,
    secondary_time_relation: AudioMelTimeRelation,
    *,
    policy_name: str,
    critical_epsilon: float,
    child_logit_tail_mass: float,
    representative_source_identities: tuple[int, ...],
    coefficient_atlas_frame_count: int,
    coefficient_atlas_size: int,
    coefficient_error_magnification: float,
    metric_figure_layout: MetricFigureLayout,
) -> AudioChirpletArtifactArrival | None:
    """Publish bounded representative waveforms and retained time columns."""

    document_relation = task_metric_table(relation, "document")
    time_relation = task_metric_table(relation, "coefficient_time")
    selected = representative_document_indices(
        document_relation,
        representative_source_identities,
    )
    counts, source_positions = _packed_waveform_positions(target, selected)
    block_counts, block_seconds, block_columns = _selected_time_blocks(
        time_relation,
        document_relation.axis_coordinates[selected, 0],
    )
    mel_block_counts, mel_seconds, mel_block_columns = _selected_mel_time_blocks(
        secondary_time_relation,
        document_relation.axis_coordinates[selected, 0],
    )
    target_atlas, reconstruction_atlas, difference_atlas = _coefficient_atlases(
        target_coefficients,
        reconstruction_coefficient_rows,
        selected,
        frame_count=coefficient_atlas_frame_count,
        size=coefficient_atlas_size,
        magnification=coefficient_error_magnification,
    )
    arrival = publisher.publish(
        (
            ("representative_document_indices", selected),
            ("sample_counts", counts),
            ("block_counts", block_counts),
            ("block_seconds", block_seconds),
            ("target_waveforms", target.values.index_select(0, source_positions)),
            (
                "reconstruction_waveforms",
                reconstruction.values.index_select(0, source_positions),
            ),
            ("block_metric_columns", block_columns),
            ("mel_block_counts", mel_block_counts),
            ("mel_seconds", mel_seconds),
            ("mel_block_metric_columns", mel_block_columns),
            ("target_coefficient_atlas", target_atlas),
            ("reconstruction_coefficient_atlas", reconstruction_atlas),
            ("difference_coefficient_atlas", difference_atlas),
        )
    )
    match arrival:
        case None:
            return None
        case _:
            return AudioChirpletArtifactArrival(
                values=arrival,
                layout=AudioChirpletArtifactLayout(
                    sample_rate=target.sample_rate,
                    channel_count=target.values.shape[1],
                    policy_name=policy_name,
                    critical_epsilon=critical_epsilon,
                    child_logit_tail_mass=child_logit_tail_mass,
                    metric_names=time_relation.metric_names,
                    mel_metric_names=secondary_time_relation.metric_names,
                    representative_names=tuple(
                        f"source_identity_{source_identity}"
                        for source_identity in representative_source_identities
                    ),
                    coefficient_atlas_frame_count=coefficient_atlas_frame_count,
                    coefficient_atlas_size=coefficient_atlas_size,
                    coefficient_atlas_rate=24,
                    metric_figure_layout=metric_figure_layout,
                ),
            )


def consume_audio_chirplet_artifacts(
    arrival: AudioChirpletArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
    """Render only the selected tensors after their bounded host arrival."""

    values = arrival.values.wait_consume(_retain_arrived_values)
    return render_audio_chirplet_artifacts(
        values,
        arrival.layout,
        output_directory,
    )


def publish_audio_chirplet_artifacts(
    device: torch.device,
    *args,
    **kwargs,
) -> AudioChirpletArtifactArrival | None:
    publisher = CudaNamedTensorArrivalPublisher(device, torch.float32)
    return _publish_audio_chirplet_artifacts(publisher, *args, **kwargs)


__all__ = [
    "AudioChirpletArtifactArrival",
    "consume_audio_chirplet_artifacts",
    "publish_audio_chirplet_artifacts",
]
