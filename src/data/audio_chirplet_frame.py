"""Value-free window support and pyramid structure for audio chirplets."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .audio_chirplet_types import audio_chirplet_assigned_rate_indices
from .finite_product_chirplet import (
    FiniteProductPyramidStructure,
    compile_sparse_pyramid,
)
from .sampled_fields import PackedSampledFieldGeometry
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


class AudioWindowSupport(NamedTuple):
    """One source window lattice and its exact PCM-read operands."""

    window_family: int
    length: int
    hop: int
    first_window_start: int
    window_law_identifier: int
    window_offsets: torch.Tensor
    window_documents: torch.Tensor
    window_ordinals: torch.Tensor
    root_epochs: torch.Tensor
    time_coordinates: torch.Tensor
    assigned_rate_indices: torch.Tensor


class AudioWindowBlock(NamedTuple):
    """One fixed-rate causal-epoch window block."""

    root_epoch: int
    rate_ordinal: int
    coefficient_positions: torch.Tensor
    frequency_positions: torch.Tensor
    pyramid: FiniteProductPyramidStructure


class WindowSamplePositions(NamedTuple):
    local_samples: torch.Tensor
    source_live: torch.Tensor


def audio_window_sample_positions(
    support: AudioWindowSupport,
    window_positions: torch.Tensor,
    sample_counts: torch.Tensor,
) -> WindowSamplePositions:
    """Lower requested window ordinals to samples at acquisition/synthesis."""

    ordinals = support.window_ordinals.index_select(0, window_positions)
    documents = support.window_documents.index_select(0, window_positions)
    local_samples = (
        support.first_window_start
        + ordinals[:, None] * support.hop
        + torch.arange(support.length, device=ordinals.device)[None, :]
    )
    return WindowSamplePositions(
        local_samples,
        (local_samples >= 0) & (local_samples < sample_counts.index_select(0, documents)[:, None]),
    )


class AudioWindowPlan(NamedTuple):
    """Transient window support and its fixed-rate pyramid blocks."""

    support: AudioWindowSupport
    blocks: tuple[AudioWindowBlock, ...]
    document_offsets: torch.Tensor


def audio_window_pyramid_keys(
    plan: AudioWindowPlan,
    axis_widths: tuple[int, int],
    root_epoch_samples: int,
) -> tuple[tuple[object, ...], ...]:
    """Name each exact pyramid from its CPU-authored construction inputs."""

    return tuple(
        (
            axis_widths,
            tuple(
                int(value)
                for value in plan.support.time_coordinates.index_select(
                    0,
                    block.coefficient_positions,
                )
            ),
            (plan.support.length, root_epoch_samples),
        )
        for block in plan.blocks
    )


def audio_chirplet_root_time_extent(
    root_epoch_samples: int,
    common_time_quantum: int,
) -> int:
    """Return the literal root-time extent shared by both directions."""

    return (root_epoch_samples + common_time_quantum - 1) // (
        common_time_quantum
    )


def compile_audio_chirplet_window_support(
    geometry: PackedSampledFieldGeometry,
    assignment_phases: torch.Tensor,
    *,
    window_family: int,
    length: int,
    hop: int,
    first_window_start: int,
    window_law_identifier: int,
    rate_count: int,
    root_epoch_samples: int,
    common_time_quantum: int,
) -> AudioWindowSupport:
    """Compile one window lattice without reading sampled-field values."""

    sample_counts = geometry.domain_extents[:, 0]
    window_counts = torch.div(
        sample_counts - first_window_start + hop - 1,
        hop,
        rounding_mode="floor",
    )
    window_offsets = exclusive_prefix_offsets(window_counts)
    window_documents = packed_owner_ids(window_offsets)
    window_ordinals = (
        torch.arange(
            int(window_offsets[-1]),
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        )
        - window_offsets.index_select(0, window_documents)
    )
    availability_samples = first_window_start + window_ordinals * hop + length
    root_epochs = torch.div(
        availability_samples - 1,
        root_epoch_samples,
        rounding_mode="floor",
    )
    time_coordinates = torch.div(
        availability_samples - 1 - root_epochs * root_epoch_samples,
        common_time_quantum,
        rounding_mode="floor",
    )
    return AudioWindowSupport(
        window_family,
        length,
        hop,
        first_window_start,
        window_law_identifier,
        window_offsets,
        window_documents,
        window_ordinals,
        root_epochs,
        time_coordinates,
        audio_chirplet_assigned_rate_indices(
            assignment_phases,
            window_documents,
            window_family,
            window_ordinals,
            rate_count,
        ),
    )


def compile_audio_window_plan(
    support: AudioWindowSupport,
    *,
    rate_count: int,
    root_epoch_samples: int,
    common_time_quantum: int,
) -> AudioWindowPlan:
    """Compile present-coordinate pyramids within fixed-rate subsequences."""

    declared_time_width = max(
        audio_chirplet_root_time_extent(
            root_epoch_samples,
            common_time_quantum,
        )
        - 1,
        0,
    ).bit_length()
    declared_frequency_width = max(root_epoch_samples - 1, 0).bit_length()
    blocks: list[AudioWindowBlock] = []
    block_counts: list[int] = []
    pyramids: dict[tuple[int, ...], FiniteProductPyramidStructure] = {}
    document_count = support.window_offsets.shape[0] - 1
    for document in range(document_count):
        in_document = torch.nonzero(
            support.window_documents.eq(document)
        ).flatten()
        if in_document.shape[0] == 0:
            block_counts.append(0)
            continue
        document_block_count = 0
        frequency_positions = torch.fft.fftshift(
            torch.arange(
                support.length,
                dtype=torch.int64,
                device=support.window_documents.device,
            )
        )
        frequency_coordinates = torch.div(
            torch.arange(
                support.length,
                dtype=torch.int64,
                device=support.window_documents.device,
            ) * root_epoch_samples,
            support.length,
            rounding_mode="floor",
        )
        for rate_ordinal in range(rate_count):
            rate_positions = in_document[
                support.assigned_rate_indices.index_select(
                    0, in_document
                ).eq(rate_ordinal)
            ]
            if rate_positions.shape[0] == 0:
                continue
            rate_epochs = support.root_epochs.index_select(0, rate_positions)
            epoch_values, epoch_counts = torch.unique_consecutive(
                rate_epochs,
                return_counts=True,
            )
            epoch_start = 0
            for epoch_value, epoch_count in zip(
                epoch_values.tolist(), epoch_counts.tolist(), strict=True
            ):
                positions = rate_positions[
                    epoch_start : epoch_start + epoch_count
                ]
                epoch_start += epoch_count
                time_coordinates = support.time_coordinates.index_select(0, positions)
                key = tuple(time_coordinates.tolist())
                match pyramids.get(key):
                    case None:
                        pyramid = compile_sparse_pyramid(
                            torch.tensor(
                                (epoch_count, support.length), dtype=torch.int64,
                                device=support.window_documents.device,
                            ),
                            [declared_time_width, declared_frequency_width],
                            (time_coordinates, frequency_coordinates),
                        )
                        pyramids[key] = pyramid
                    case pyramid:
                        pass
                blocks.append(
                    AudioWindowBlock(
                        root_epoch=epoch_value,
                        rate_ordinal=rate_ordinal,
                        coefficient_positions=positions,
                        frequency_positions=frequency_positions,
                        pyramid=pyramid,
                    )
                )
                document_block_count += 1
        block_counts.append(document_block_count)
    return AudioWindowPlan(
        support,
        tuple(blocks),
        exclusive_prefix_offsets(
            torch.tensor(
                block_counts,
                dtype=torch.int64,
                device=support.window_documents.device,
            )
        ),
    )


__all__ = [
    "audio_chirplet_root_time_extent",
    "audio_window_pyramid_keys",
    "audio_window_sample_positions",
    "compile_audio_window_plan",
    "compile_audio_chirplet_window_support",
]
