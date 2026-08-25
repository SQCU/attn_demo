"""Device selection and asynchronous arrival for audio chirplet evidence."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
from de_fault_transformer.arrival import Arrival

from codec.audio_chirplet_artifact_rendering import (
    AudioChirpletArtifactLayout,
    render_audio_chirplet_artifacts,
)
from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from src.data.audio_media import PackedAudioClips
from src.data.source_sampling import exclusive_prefix_offsets
from src.data.task_metric_relation import TaskMetricRelation, TaskMetricTable


class AudioChirpletArtifactArrival(NamedTuple):
    values: Arrival[dict[str, tuple[float | int, ...]]]
    layout: AudioChirpletArtifactLayout


def _representative_indices(
    document_relation: TaskMetricTable,
    sample_ids: tuple[int, ...],
) -> torch.Tensor:
    requested = torch.tensor(
        sample_ids,
        dtype=document_relation.axis_coordinates.dtype,
        device=document_relation.axis_coordinates.device,
    )
    return (
        document_relation.axis_coordinates[:, 0, None]
        == requested[None, :]
    ).to(torch.int64).argmax(0)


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
) -> tuple[torch.Tensor, torch.Tensor]:
    retained = torch.isin(relation.axis_coordinates[:, 0], selected_sample_ids)
    sample_ids = relation.axis_coordinates[retained, 0]
    selected_positions = (
        sample_ids[:, None] == selected_sample_ids[None, :]
    ).to(torch.int64).argmax(1)
    coordinates = relation.axis_coordinates[retained]
    order = torch.arange(coordinates.shape[0], device=coordinates.device)
    for axis in (3, 1, 2):
        order = order[
            torch.argsort(coordinates[order, axis], stable=True)
        ]
    order = order[torch.argsort(selected_positions[order], stable=True)]
    return (
        torch.bincount(selected_positions, minlength=selected_sample_ids.shape[0]),
        relation.metric_columns[retained][order],
    )


class CudaAudioChirpletArtifactPublisher:
    """Publish bounded representative waveforms and retained time columns."""

    __slots__ = ("_publisher",)

    def __init__(self, device: torch.device) -> None:
        self._publisher = CudaNamedTensorArrivalPublisher(device, torch.float32)

    def publish(
        self,
        target: PackedAudioClips,
        reconstruction: PackedAudioClips,
        relation: TaskMetricRelation,
        *,
        policy_name: str,
        critical_epsilon: float,
        child_logit_tail_mass: float,
        representative_sample_ids: tuple[int, ...],
    ) -> AudioChirpletArtifactArrival | None:
        document_relation = next(
            table for table in relation.tables if table.name == "document"
        )
        time_relation = next(
            table
            for table in relation.tables
            if table.name == "coefficient_frame"
        )
        selected = _representative_indices(
            document_relation,
            representative_sample_ids,
        )
        counts, source_positions = _packed_waveform_positions(target, selected)
        block_counts, block_columns = _selected_time_blocks(
            time_relation,
            document_relation.axis_coordinates[selected, 0],
        )
        arrival = self._publisher.publish(
            (
                ("representative_document_indices", selected),
                ("sample_counts", counts),
                ("block_counts", block_counts),
                ("target_waveforms", target.values.index_select(0, source_positions)),
                (
                    "reconstruction_waveforms",
                    reconstruction.values.index_select(0, source_positions),
                ),
                ("block_metric_columns", block_columns),
            )
        )
        if arrival is None:
            return None
        return AudioChirpletArtifactArrival(
            values=arrival,
            layout=AudioChirpletArtifactLayout(
                sample_rate=target.sample_rate,
                channel_count=target.values.shape[1],
                policy_name=policy_name,
                critical_epsilon=critical_epsilon,
                child_logit_tail_mass=child_logit_tail_mass,
                metric_names=time_relation.metric_names,
                representative_names=tuple(
                    f"sample_{sample_id}"
                    for sample_id in representative_sample_ids
                ),
            ),
        )


def consume_audio_chirplet_artifacts(
    arrival: AudioChirpletArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
    """Render only the selected tensors after their bounded host arrival."""

    values = arrival.values.wait_consume(lambda item: item)
    return render_audio_chirplet_artifacts(
        values,
        arrival.layout,
        output_directory,
    )


__all__ = [
    "AudioChirpletArtifactArrival",
    "CudaAudioChirpletArtifactPublisher",
    "consume_audio_chirplet_artifacts",
]
