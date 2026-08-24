"""Adaptive complex block-chirplet analysis over ragged audio."""

import math

import torch

from .audio_chirplet_types import (
    AUDIO_CHIRPLET_BLOCK_PROGRAM_TAG,
    AudioChirpletConfig,
    PackedAudioChirpletDocuments,
)
from .audio_media import PackedAudioClips
from .basis_rows import PackedBasisProgramRows, PackedBasisRows
from .source_sampling import exclusive_prefix_offsets


def _blocks(
    clips: PackedAudioClips,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sample_counts = clips.document_offsets.diff()
    block_counts = torch.div(
        sample_counts + block_size - 1,
        block_size,
        rounding_mode="floor",
    )
    block_offsets = exclusive_prefix_offsets(block_counts)
    documents = torch.repeat_interleave(
        torch.arange(
            sample_counts.shape[0],
            dtype=torch.int64,
            device=clips.values.device,
        ),
        block_counts,
    )
    ordinals = (
        torch.arange(
            block_offsets[-1],
            dtype=torch.int64,
            device=clips.values.device,
        )
        - block_offsets[documents]
    )
    local_samples = (
        ordinals[:, None] * block_size
        + torch.arange(block_size, device=clips.values.device)[None, :]
    )
    live = local_samples < sample_counts[documents, None]
    positions = (
        clips.document_offsets[documents, None]
        + local_samples.clamp_max(sample_counts[documents, None] - 1)
    )
    values = clips.values.index_select(0, positions.reshape(-1)).view(
        documents.shape[0],
        block_size,
        clips.values.shape[1],
    )
    return (
        torch.where(live[..., None], values, torch.zeros_like(values)),
        documents,
        ordinals,
        live.sum(1),
    )


def _adaptive_coefficients(
    blocks: torch.Tensor,
    config: AudioChirpletConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    time = (
        torch.arange(
            config.block_size,
            dtype=torch.float32,
            device=blocks.device,
        )
        + 0.5
    ) / config.block_size - 0.5
    best_score = torch.full(
        (blocks.shape[0],),
        -torch.inf,
        dtype=torch.float32,
        device=blocks.device,
    )
    best_rate = torch.zeros(
        blocks.shape[0], dtype=torch.int64, device=blocks.device
    )
    best_coefficients = torch.zeros(
        blocks.shape,
        dtype=torch.complex64,
        device=blocks.device,
    )
    concentration_rows = min(
        config.analysis_concentration_rows,
        config.block_size,
    )
    for rate_index, rate in enumerate(config.chirp_rates_cycles_per_block):
        phase = torch.polar(
            torch.ones_like(time),
            -2.0 * math.pi * rate * time.square(),
        )
        coefficients = torch.fft.fft(
            blocks.to(torch.complex64) * phase[None, :, None],
            dim=1,
            norm="ortho",
        )
        energy = coefficients.abs().square().sum(-1)
        concentration = energy.topk(
            concentration_rows,
            dim=1,
        ).values.sum(1) / energy.sum(1).clamp_min(
            torch.finfo(torch.float32).tiny
        )
        selected = concentration > best_score
        best_score = torch.where(selected, concentration, best_score)
        best_rate = torch.where(
            selected,
            torch.full_like(best_rate, rate_index),
            best_rate,
        )
        best_coefficients = torch.where(
            selected[:, None, None],
            coefficients,
            best_coefficients,
        )
    return best_coefficients, best_rate


def _reference_support(
    coefficients: torch.Tensor,
    config: AudioChirpletConfig,
) -> torch.Tensor:
    energy = coefficients.abs().square().sum(-1)
    order = torch.argsort(energy, dim=1, descending=True, stable=True)
    cumulative = torch.cumsum(energy.gather(1, order), dim=1)
    counts = (
        torch.searchsorted(
            cumulative,
            energy.sum(1, keepdim=True) * config.reference_energy_fraction,
            right=False,
        ).squeeze(1)
        + 1
    ).clamp_max(config.reference_maximum_rows_per_block)
    ranks = torch.empty_like(order)
    ranks.scatter_(
        1,
        order,
        torch.arange(config.block_size, device=coefficients.device)[
            None, :
        ].expand_as(order),
    )
    return ranks < counts[:, None]


def analyze_audio_chirplets(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    *,
    hidden_dim: int,
) -> PackedAudioChirpletDocuments:
    """Analyze a ragged pack into explicit time-block/frequency H rows."""

    blocks, block_documents, block_ordinals, valid_samples = _blocks(
        clips,
        config.block_size,
    )
    coefficients, rate_indices = _adaptive_coefficients(blocks, config)
    selected = _reference_support(coefficients, config).nonzero()
    selected_blocks = selected[:, 0]
    frequencies = selected[:, 1]
    scalar_values = torch.view_as_real(
        coefficients[selected_blocks, frequencies]
    ).reshape(selected.shape[0], -1)
    document_ids = block_documents[selected_blocks]
    return PackedAudioChirpletDocuments(
        rows=PackedBasisRows(
            values=torch.nn.functional.pad(
                scalar_values,
                (0, hidden_dim - scalar_values.shape[1]),
            ),
            addresses=torch.stack(
                (block_ordinals[selected_blocks], frequencies),
                dim=1,
            ),
            valid_counts=clips.channel_counts[document_ids] * 2,
            document_ids=document_ids,
            document_offsets=exclusive_prefix_offsets(
                torch.bincount(
                    document_ids,
                    minlength=clips.document_offsets.shape[0] - 1,
                )
            ),
        ),
        program_rows=PackedBasisProgramRows(
            values=torch.stack(
                (
                    torch.full_like(
                        block_ordinals,
                        AUDIO_CHIRPLET_BLOCK_PROGRAM_TAG,
                    ),
                    block_ordinals,
                    rate_indices,
                    valid_samples,
                ),
                dim=1,
            ),
            document_row_offsets=exclusive_prefix_offsets(
                torch.bincount(
                    block_documents,
                    minlength=clips.document_offsets.shape[0] - 1,
                )
            ),
        ),
        sample_counts=clips.document_offsets.diff(),
        channel_counts=clips.channel_counts,
        channel_capacity=clips.values.shape[1],
        sample_rate=clips.sample_rate,
        block_size=config.block_size,
        frequency_count=config.block_size,
        chirp_rates_cycles_per_block=config.chirp_rates_cycles_per_block,
        sample_ids=clips.sample_ids,
        duration_indices=clips.duration_indices,
        media_indices=clips.media_indices,
        media_start_samples=clips.media_start_samples,
        artifact_ids=clips.artifact_ids,
    )


__all__ = ["analyze_audio_chirplets"]
