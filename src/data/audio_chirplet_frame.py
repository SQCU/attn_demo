"""Value-free window support and pyramid structure for audio chirplets."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .audio_chirplet_types import audio_chirplet_assigned_rate_indices
from .finite_product_chirplet import (
    FiniteProductPyramidStructure,
    compile_finite_product_pyramid_structure,
)
from .sampled_fields import PackedSampledFieldGeometry
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


class AudioChirpletWindowSupport(NamedTuple):
    """One literal window lattice shared by analysis and synthesis."""

    window_family: int
    length: int
    hop: int
    first_window_start: int
    window_law_identifier: int
    window_offsets: torch.Tensor
    window_documents: torch.Tensor
    window_ordinals: torch.Tensor
    local_samples: torch.Tensor
    source_positions: torch.Tensor
    source_live: torch.Tensor
    root_epochs: torch.Tensor
    time_coordinates: torch.Tensor
    assigned_rate_indices: torch.Tensor


class AudioChirpletPyramidGenerator(NamedTuple):
    """One document/epoch's window positions and compiled pyramid."""

    root_epoch: int
    coefficient_positions: torch.Tensor
    local_times: torch.Tensor
    time_offset: int
    pyramid: FiniteProductPyramidStructure


class AudioChirpletWindowPyramidStructure(NamedTuple):
    """One window support with every value-free document/epoch pyramid."""

    support: AudioChirpletWindowSupport
    declared_time_width: int
    engaged_time_width: int
    engaged_frequency_width: int
    generators: tuple[AudioChirpletPyramidGenerator, ...]
    generator_document_offsets: torch.Tensor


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
) -> AudioChirpletWindowSupport:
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
    local_samples = (
        first_window_start
        + window_ordinals[:, None] * hop
        + torch.arange(length, device=geometry.domain_extents.device)[None, :]
    )
    source_live = (local_samples >= 0) & (
        local_samples
        < sample_counts.index_select(0, window_documents)[:, None]
    )
    source_positions = (
        geometry.document_offsets.index_select(0, window_documents)[:, None]
        + local_samples.clamp_min(0).minimum(
            sample_counts.index_select(0, window_documents)[:, None] - 1
        )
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
    return AudioChirpletWindowSupport(
        window_family,
        length,
        hop,
        first_window_start,
        window_law_identifier,
        window_offsets,
        window_documents,
        window_ordinals,
        local_samples,
        source_positions,
        source_live,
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


def compile_audio_chirplet_window_pyramid_structure(
    support: AudioChirpletWindowSupport,
    *,
    root_epoch_samples: int,
    common_time_quantum: int,
) -> AudioChirpletWindowPyramidStructure:
    """Compile every document/epoch pyramid over one window support."""

    time_stride = support.hop // common_time_quantum
    if time_stride & (time_stride - 1):
        raise TypeError(
            "audio pyramid requires power-of-two hop/quantum stride, "
            f"got {time_stride!r}"
        )
    stride_bits = time_stride.bit_length() - 1
    declared_time_width = max(
        audio_chirplet_root_time_extent(
            root_epoch_samples,
            common_time_quantum,
        )
        - 1,
        0,
    ).bit_length()
    engaged_time_width = declared_time_width - stride_bits
    engaged_frequency_width = max(support.length - 1, 0).bit_length()
    generators: list[AudioChirpletPyramidGenerator] = []
    generator_counts: list[int] = []
    document_count = support.window_offsets.shape[0] - 1
    for document in range(document_count):
        in_document = torch.nonzero(
            support.window_documents.eq(document)
        ).flatten()
        if in_document.shape[0] == 0:
            generator_counts.append(0)
            continue
        document_epochs = support.root_epochs.index_select(0, in_document)
        epoch_values, epoch_counts = torch.unique_consecutive(
            document_epochs,
            return_counts=True,
        )
        epoch_start = int(in_document[0])
        for epoch_value, epoch_count in zip(
            epoch_values.tolist(),
            epoch_counts.tolist(),
        ):
            positions = torch.arange(
                epoch_start,
                epoch_start + epoch_count,
                dtype=torch.int64,
                device=support.window_documents.device,
            )
            epoch_start += epoch_count
            local_times = support.time_coordinates.index_select(0, positions)
            time_offset = int(local_times[0]) >> stride_bits
            generators.append(
                AudioChirpletPyramidGenerator(
                    epoch_value,
                    positions,
                    local_times,
                    time_offset,
                    compile_finite_product_pyramid_structure(
                        torch.tensor(
                            (epoch_count, support.length),
                            dtype=torch.int64,
                            device=support.window_documents.device,
                        ),
                        [engaged_time_width, engaged_frequency_width],
                        torch.tensor(
                            (time_offset, 0),
                            dtype=torch.int64,
                            device=support.window_documents.device,
                        ),
                    ),
                )
            )
        generator_counts.append(epoch_values.shape[0])
    return AudioChirpletWindowPyramidStructure(
        support,
        declared_time_width,
        engaged_time_width,
        engaged_frequency_width,
        tuple(generators),
        exclusive_prefix_offsets(
            torch.tensor(
                generator_counts,
                dtype=torch.int64,
                device=support.window_documents.device,
            )
        ),
    )


__all__ = [
    "AudioChirpletPyramidGenerator",
    "AudioChirpletWindowPyramidStructure",
    "AudioChirpletWindowSupport",
    "audio_chirplet_root_time_extent",
    "compile_audio_chirplet_window_pyramid_structure",
    "compile_audio_chirplet_window_support",
]
