"""Primary chirplet-coordinate relation and secondary waveform relation."""

from typing import NamedTuple

import torch

from .audio_chirplet_types import PackedAudioChirpletDocuments


class AudioChirpletSupportUnion(NamedTuple):
    document_ids: torch.Tensor
    block_ordinals: torch.Tensor
    global_blocks: torch.Tensor
    frequency_indices: torch.Tensor
    target_present: torch.Tensor
    reconstruction_present: torch.Tensor
    scalar_counts: torch.Tensor
    squared_error: torch.Tensor
    target_energy: torch.Tensor


class AudioChirpletMeasurementRelation(NamedTuple):
    sample_ids: torch.Tensor
    document_metric_names: tuple[str, ...]
    document_metric_columns: torch.Tensor
    block_document_ids: torch.Tensor
    block_ordinals: torch.Tensor
    block_chirp_rate_indices: torch.Tensor
    block_metric_names: tuple[str, ...]
    block_metric_columns: torch.Tensor
    union_document_ids: torch.Tensor
    union_block_ordinals: torch.Tensor
    union_frequency_indices: torch.Tensor
    union_target_present: torch.Tensor
    union_reconstruction_present: torch.Tensor
    union_squared_error: torch.Tensor


def _sum_by(
    values: torch.Tensor,
    groups: torch.Tensor,
    count: int,
) -> torch.Tensor:
    return values.new_zeros(count).index_add(0, groups, values)


def _row_keys(documents: PackedAudioChirpletDocuments) -> torch.Tensor:
    rows = documents.rows
    blocks = (
        documents.program_rows.document_row_offsets[rows.document_ids]
        + rows.addresses[:, 0]
    )
    return blocks * documents.frequency_count + rows.addresses[:, 1]


def _values_at_union(
    keys: torch.Tensor,
    documents: PackedAudioChirpletDocuments,
    union: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    positions = torch.searchsorted(sorted_keys, union)
    safe = positions.clamp_max(sorted_keys.shape[0] - 1)
    present = positions.lt(sorted_keys.shape[0]) & sorted_keys[safe].eq(union)
    source = order[safe]
    return (
        torch.where(
            present[:, None],
            documents.rows.values[source],
            torch.zeros_like(documents.rows.values[source]),
        ),
        torch.where(
            present,
            documents.rows.valid_counts[source],
            torch.zeros_like(documents.rows.valid_counts[source]),
        ),
        present,
    )


def _support_union(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedAudioChirpletDocuments,
) -> AudioChirpletSupportUnion:
    union = torch.unique(
        torch.cat((_row_keys(target), _row_keys(reconstruction))),
        sorted=True,
    )
    target_values, target_counts, target_present = _values_at_union(
        _row_keys(target), target, union
    )
    reconstructed, reconstructed_counts, reconstructed_present = (
        _values_at_union(_row_keys(reconstruction), reconstruction, union)
    )
    scalar_counts = torch.maximum(target_counts, reconstructed_counts)
    scalar_live = (
        torch.arange(target_values.shape[1], device=target_values.device)[
            None, :
        ]
        < scalar_counts[:, None]
    )
    global_blocks = torch.div(
        union,
        target.frequency_count,
        rounding_mode="floor",
    )
    block_offsets = target.program_rows.document_row_offsets
    document_ids = torch.bucketize(
        global_blocks,
        block_offsets[1:],
        right=True,
    )
    return AudioChirpletSupportUnion(
        document_ids=document_ids,
        block_ordinals=global_blocks - block_offsets[document_ids],
        global_blocks=global_blocks,
        frequency_indices=torch.remainder(union, target.frequency_count),
        target_present=target_present,
        reconstruction_present=reconstructed_present,
        scalar_counts=scalar_counts,
        squared_error=(
            (target_values - reconstructed).square() * scalar_live
        ).sum(1),
        target_energy=(target_values.square() * scalar_live).sum(1),
    )


def _document_columns(
    target: PackedAudioChirpletDocuments,
    union: AudioChirpletSupportUnion,
) -> torch.Tensor:
    count = target.sample_counts.shape[0]
    target_present = union.target_present.to(torch.float32)
    reconstructed = union.reconstruction_present.to(torch.float32)
    matched = (union.target_present & union.reconstruction_present).to(
        torch.float32
    )
    target_rows = _sum_by(target_present, union.document_ids, count)
    reconstructed_rows = _sum_by(reconstructed, union.document_ids, count)
    matched_rows = _sum_by(matched, union.document_ids, count)
    squared_error = _sum_by(union.squared_error, union.document_ids, count)
    union_present = (
        union.target_present | union.reconstruction_present
    ).to(torch.float32)
    scalar_count = _sum_by(
        union.scalar_counts.to(torch.float32) * union_present,
        union.document_ids,
        count,
    )
    target_energy = _sum_by(union.target_energy, union.document_ids, count)
    duration_seconds = target.sample_counts / target.sample_rate
    return torch.stack(
        (
            target_rows,
            reconstructed_rows,
            matched_rows,
            _sum_by(
                (union.target_present & ~union.reconstruction_present).to(
                    torch.float32
                ),
                union.document_ids,
                count,
            ),
            _sum_by(
                (~union.target_present & union.reconstruction_present).to(
                    torch.float32
                ),
                union.document_ids,
                count,
            ),
            matched_rows / target_rows.clamp_min(1.0),
            matched_rows / reconstructed_rows.clamp_min(1.0),
            squared_error / scalar_count.clamp_min(1.0),
            squared_error
            / target_energy.clamp_min(torch.finfo(torch.float32).tiny),
            reconstructed_rows / duration_seconds,
            _sum_by(
                union.scalar_counts.to(torch.float32) * reconstructed,
                union.document_ids,
                count,
            )
            / duration_seconds,
        ),
        dim=1,
    )


def _block_columns(
    target: PackedAudioChirpletDocuments,
    union: AudioChirpletSupportUnion,
) -> torch.Tensor:
    count = target.program_rows.values.shape[0]
    target_present = union.target_present.to(torch.float32)
    reconstructed = union.reconstruction_present.to(torch.float32)
    matched = (union.target_present & union.reconstruction_present).to(
        torch.float32
    )
    target_rows = _sum_by(target_present, union.global_blocks, count)
    reconstructed_rows = _sum_by(reconstructed, union.global_blocks, count)
    matched_rows = _sum_by(matched, union.global_blocks, count)
    squared_error = _sum_by(union.squared_error, union.global_blocks, count)
    union_present = (
        union.target_present | union.reconstruction_present
    ).to(torch.float32)
    scalar_count = _sum_by(
        union.scalar_counts.to(torch.float32) * union_present,
        union.global_blocks,
        count,
    )
    target_energy = _sum_by(union.target_energy, union.global_blocks, count)
    return torch.stack(
        (
            target_rows,
            reconstructed_rows,
            matched_rows / target_rows.clamp_min(1.0),
            matched_rows / reconstructed_rows.clamp_min(1.0),
            squared_error / scalar_count.clamp_min(1.0),
            squared_error
            / target_energy.clamp_min(torch.finfo(torch.float32).tiny),
        ),
        dim=1,
    )


def measure_audio_chirplet_relation(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedAudioChirpletDocuments,
) -> AudioChirpletMeasurementRelation:
    """Retain chirplet support and value error at every declared axis."""

    union = _support_union(target, reconstruction)
    block_offsets = target.program_rows.document_row_offsets
    block_documents = torch.repeat_interleave(
        torch.arange(
            target.sample_counts.shape[0],
            dtype=torch.int64,
            device=target.rows.values.device,
        ),
        block_offsets.diff(),
    )
    block_ordinals = (
        torch.arange(
            target.program_rows.values.shape[0],
            device=target.rows.values.device,
        )
        - block_offsets[block_documents]
    )
    return AudioChirpletMeasurementRelation(
        sample_ids=target.sample_ids,
        document_metric_names=(
            "target_rows",
            "reconstruction_rows",
            "matched_rows",
            "missed_rows",
            "invented_rows",
            "support_recall",
            "support_precision",
            "coefficient_union_mse",
            "coefficient_relative_squared_error",
            "coefficient_rows_per_second",
            "coefficient_scalars_per_second",
        ),
        document_metric_columns=_document_columns(target, union),
        block_document_ids=block_documents,
        block_ordinals=block_ordinals,
        block_chirp_rate_indices=target.program_rows.values[:, 2],
        block_metric_names=(
            "target_rows",
            "reconstruction_rows",
            "support_recall",
            "support_precision",
            "coefficient_union_mse",
            "coefficient_relative_squared_error",
        ),
        block_metric_columns=_block_columns(target, union),
        union_document_ids=union.document_ids,
        union_block_ordinals=union.block_ordinals,
        union_frequency_indices=union.frequency_indices,
        union_target_present=union.target_present,
        union_reconstruction_present=union.reconstruction_present,
        union_squared_error=union.squared_error,
    )


__all__ = [
    "AudioChirpletMeasurementRelation",
    "measure_audio_chirplet_relation",
]
