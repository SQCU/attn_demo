"""Canonical-dual synthesis driven by the recovered audio header."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .audio_chirplet_types import (
    CHIRPLET_BOUNDARY_RECORD,
    CHIRPLET_RATE_ASSIGNMENT_RECORD,
    CHIRPLET_RATE_RECORD,
    CHIRPLET_WINDOW_FAMILY_RECORD,
    SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
    audio_chirplet_assigned_rate_indices,
    audio_chirplet_demodulations,
    CHIRP_RATE_ADDRESS_COLUMN,
    SIGNED_FREQUENCY_ADDRESS_COLUMN,
    WINDOW_FAMILY_ADDRESS_COLUMN,
    WINDOW_ORDINAL_ADDRESS_COLUMN,
)
from .basis_rows import PackedBasisRows
from .finite_product_chirplet import (
    coarse_to_fine_pyramid_inverse,
)
from .sampled_fields import PackedSampledFields
from .source_sampling import exclusive_prefix_offsets


class RecoveredAudioChirpletFunctional(NamedTuple):
    """Canonical-dual operands decoded from transmitted header RVQ tokens."""

    sample_counts: torch.Tensor
    sample_rates: torch.Tensor
    channel_counts: torch.Tensor
    root_epoch_samples: torch.Tensor
    common_time_quantum_samples: torch.Tensor
    window_family_ordinals: torch.Tensor
    window_lengths: torch.Tensor
    hop_lengths: torch.Tensor
    window_law_identifiers: torch.Tensor
    first_window_start_samples: torch.Tensor
    window_document_offsets: torch.Tensor
    chirp_rate_ordinals: torch.Tensor
    chirp_rates_q16: torch.Tensor
    chirp_rate_document_offsets: torch.Tensor
    chirp_rate_assignment_law_identifiers: torch.Tensor
    chirp_rate_assignment_phases: torch.Tensor
    time_boundary_identifiers: torch.Tensor
    frequency_boundary_identifiers: torch.Tensor


class PackedAudioChirpletSynthesis(NamedTuple):
    """Shared sampled fields plus recovered per-document sample rates."""

    samples: PackedSampledFields
    sample_rates: torch.Tensor


def _record_documents(records: PackedIntegerDescriptorRows) -> torch.Tensor:
    return torch.repeat_interleave(
        torch.arange(
            records.document_row_offsets.shape[0] - 1,
            dtype=torch.int64,
            device=records.values.device,
        ),
        records.document_row_offsets.diff(),
    )


def recovered_audio_chirplet_functional(
    geometry: PackedIntegerDescriptorRows,
) -> RecoveredAudioChirpletFunctional:
    """Decode every audio synthesis operand without target/config fallback."""

    sources = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD,
    )
    documents = _record_documents(sources)
    tags = sources.values[
        :,
        geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN,
    ]
    header_positions = torch.nonzero(
        tags.eq(SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD)
    ).flatten()
    window_positions = torch.nonzero(
        tags.eq(CHIRPLET_WINDOW_FAMILY_RECORD)
    ).flatten()
    rate_positions = torch.nonzero(tags.eq(CHIRPLET_RATE_RECORD)).flatten()
    boundary_positions = torch.nonzero(
        tags.eq(CHIRPLET_BOUNDARY_RECORD)
    ).flatten()
    assignment_positions = torch.nonzero(
        tags.eq(CHIRPLET_RATE_ASSIGNMENT_RECORD)
    ).flatten()
    document_count = geometry.document_row_offsets.shape[0] - 1
    window_documents = documents.index_select(0, window_positions)
    rate_documents = documents.index_select(0, rate_positions)
    headers = sources.values.index_select(0, header_positions)
    windows = sources.values.index_select(0, window_positions)
    rates = sources.values.index_select(0, rate_positions)
    boundaries = sources.values.index_select(0, boundary_positions)
    assignments = sources.values.index_select(0, assignment_positions)
    summaries = geometry_schema.summary_rows(geometry)
    return RecoveredAudioChirpletFunctional(
        sample_counts=headers[:, 7],
        sample_rates=headers[:, 4],
        channel_counts=torch.div(
            summaries[:, geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN],
            2,
            rounding_mode="floor",
        ),
        root_epoch_samples=headers[:, 2],
        common_time_quantum_samples=headers[:, 3],
        window_family_ordinals=windows[:, 2],
        window_lengths=windows[:, 3],
        hop_lengths=windows[:, 4],
        window_law_identifiers=windows[:, 5],
        first_window_start_samples=windows[:, 6],
        window_document_offsets=exclusive_prefix_offsets(
            torch.bincount(window_documents, minlength=document_count)
        ),
        chirp_rate_ordinals=rates[:, 2],
        chirp_rates_q16=rates[:, 3],
        chirp_rate_document_offsets=exclusive_prefix_offsets(
            torch.bincount(rate_documents, minlength=document_count)
        ),
        chirp_rate_assignment_law_identifiers=assignments[:, 2],
        chirp_rate_assignment_phases=headers[:, 8],
        time_boundary_identifiers=boundaries[:, 2],
        frequency_boundary_identifiers=boundaries[:, 3],
    )


def _window_values_from_identifier(
    length: int,
    identifier: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    match identifier:
        case 1:
            return torch.ones(length, dtype=torch.float32, device=device)
        case 2:
            return torch.hann_window(
                length,
                periodic=True,
                dtype=torch.float32,
                device=device,
            ).sqrt()
        case unsupported:
            raise TypeError(
                f"unsupported recovered chirplet window law {unsupported!r}"
            )


def _window_relation(
    sample_count: torch.Tensor,
    *,
    length: int,
    hop: int,
    first_window_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    window_count = torch.div(
        sample_count - first_window_start + hop - 1,
        hop,
        rounding_mode="floor",
    )
    window_ordinals = torch.arange(
        int(window_count),
        dtype=torch.int64,
        device=sample_count.device,
    )
    local_samples = (
        first_window_start
        + window_ordinals[:, None] * hop
        + torch.arange(length, device=sample_count.device)[None, :]
    )
    live = (local_samples >= 0) & (local_samples < sample_count)
    return window_ordinals, local_samples, live


def synthesize_audio_chirplets(
    coefficient_rows: PackedBasisRows,
    recovered_geometry: PackedIntegerDescriptorRows,
) -> PackedAudioChirpletSynthesis:
    """Apply the canonical dual using only decoded synthesis operands."""

    rows = coefficient_rows
    functional = recovered_audio_chirplet_functional(recovered_geometry)
    output_offsets = exclusive_prefix_offsets(functional.sample_counts)
    channel_capacity = int(functional.channel_counts.max())
    output = torch.zeros(
        int(output_offsets[-1]),
        channel_capacity,
        dtype=torch.float32,
        device=rows.values.device,
    )
    denominator = torch.zeros(
        int(output_offsets[-1]),
        dtype=torch.float32,
        device=rows.values.device,
    )
    scalar_values = rows.values[:, : 2 * channel_capacity].to(
        torch.float32
    ).view(rows.values.shape[0], channel_capacity, 2)
    complex_values = torch.view_as_complex(scalar_values.contiguous())
    document_count = functional.sample_counts.shape[0]

    for document in range(document_count):
        match (
            int(functional.time_boundary_identifiers[document]),
            int(functional.frequency_boundary_identifiers[document]),
            int(
                functional.chirp_rate_assignment_law_identifiers[document]
            ),
        ):
            case (1, 2, 1):
                pass
            case unsupported:
                raise TypeError(
                    f"unsupported recovered chirplet boundary {unsupported!r}"
                )
        row_begin = int(rows.document_offsets[document])
        row_end = int(rows.document_offsets[document + 1])
        local_addresses = rows.addresses[row_begin:row_end]
        local_coefficients = complex_values[row_begin:row_end]
        window_begin = int(functional.window_document_offsets[document])
        window_end = int(functional.window_document_offsets[document + 1])
        rate_begin = int(functional.chirp_rate_document_offsets[document])
        rate_end = int(functional.chirp_rate_document_offsets[document + 1])
        rate_count = rate_end - rate_begin

        for window_position in range(window_begin, window_end):
            window_family = int(
                functional.window_family_ordinals[window_position]
            )
            length = int(functional.window_lengths[window_position])
            hop = int(functional.hop_lengths[window_position])
            first_window_start = int(
                functional.first_window_start_samples[window_position]
            )
            window_ordinals, local_samples, live = _window_relation(
                functional.sample_counts[document],
                length=length,
                hop=hop,
                first_window_start=first_window_start,
            )
            window = _window_values_from_identifier(
                length,
                int(functional.window_law_identifiers[window_position]),
                device=rows.values.device,
            )
            output_positions = (
                output_offsets[document]
                + local_samples.clamp_min(0).minimum(
                    functional.sample_counts[document] - 1
                )
            )
            denominator.index_add_(
                0,
                output_positions[live],
                window.square()[None, :].expand_as(live)[live],
            )
            assigned_rate_ordinals = audio_chirplet_assigned_rate_indices(
                functional.chirp_rate_assignment_phases[
                    document : document + 1
                ],
                torch.zeros_like(window_ordinals),
                window_family,
                window_ordinals,
                rate_count,
            )
            rate_ordinals = functional.chirp_rate_ordinals[
                rate_begin:rate_end
            ]
            rate_values = torch.zeros(
                rate_count,
                dtype=torch.float32,
                device=rows.values.device,
            ).scatter(
                0,
                rate_ordinals,
                functional.chirp_rates_q16[rate_begin:rate_end].to(
                    torch.float32
                )
                / float(1 << 16),
            )
            # Pyramid inverse replay (2026-08-28): transmitted rows are the
            # per-(epoch, family) butterfly-pyramid coefficients in emission
            # order; the layout replays from the recovered functional alone
            # and inverts through the one shared fold, recovering per-window
            # leaf spectra for the unchanged remodulation/overlap-add dual.
            selected = torch.nonzero(
                local_addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN].eq(
                    window_family
                )
            ).flatten()
            selected_addresses = local_addresses.index_select(0, selected)
            slot_ordinals = selected_addresses[
                :, WINDOW_ORDINAL_ADDRESS_COLUMN
            ]
            root_epoch_samples = int(
                functional.root_epoch_samples[document]
            )
            common_time_quantum = int(
                functional.common_time_quantum_samples[document]
            )
            time_stride = hop // common_time_quantum
            stride_bits = time_stride.bit_length() - 1
            root_time_extent = root_epoch_samples // common_time_quantum
            declared_time_width = max(
                root_time_extent - 1, 0
            ).bit_length()
            engaged_time_width = declared_time_width - stride_bits
            engaged_frequency_width = max(length - 1, 0).bit_length()
            availability = (
                first_window_start + window_ordinals * hop + length
            )
            window_epochs = torch.div(
                availability - 1,
                root_epoch_samples,
                rounding_mode="floor",
            )
            window_times = torch.div(
                availability - 1 - window_epochs * root_epoch_samples,
                common_time_quantum,
                rounding_mode="floor",
            )
            slot_total = window_ordinals.shape[0] * length
            dense_slots = torch.zeros(
                slot_total,
                channel_capacity,
                dtype=torch.complex64,
                device=rows.values.device,
            )
            dense_slots.index_add_(
                0,
                slot_ordinals,
                local_coefficients.index_select(0, selected),
            )
            dense = torch.zeros(
                window_ordinals.shape[0],
                length,
                channel_capacity,
                dtype=torch.complex64,
                device=rows.values.device,
            )
            epoch_values, epoch_counts = torch.unique_consecutive(
                window_epochs,
                return_counts=True,
            )
            slot_cursor = 0
            window_cursor = 0
            for epoch_count in epoch_counts.tolist():
                epoch_slot_count = epoch_count * length
                time_offset = int(window_times[window_cursor]) >> stride_bits
                dense[window_cursor : window_cursor + epoch_count] = (
                    coarse_to_fine_pyramid_inverse(
                        dense_slots[
                            slot_cursor : slot_cursor + epoch_slot_count
                        ],
                        torch.tensor(
                            (epoch_count, length),
                            dtype=torch.int64,
                            device=rows.values.device,
                        ),
                        [engaged_time_width, engaged_frequency_width],
                        torch.tensor(
                            (time_offset, 0),
                            dtype=torch.int64,
                            device=rows.values.device,
                        ),
                    )
                )
                slot_cursor += epoch_slot_count
                window_cursor += epoch_count
            remodulations = audio_chirplet_demodulations(
                length,
                rate_values.index_select(0, assigned_rate_ordinals),
                int(functional.sample_rates[document]),
                device=rows.values.device,
            ).conj()
            synthesized = (
                torch.fft.ifft(dense, dim=1, norm="ortho")
                * remodulations[:, :, None]
                * window[None, :, None]
            ).real
            output.index_add_(
                0,
                output_positions[live],
                synthesized[live],
            )

    output = output / denominator[:, None]
    return PackedAudioChirpletSynthesis(
        samples=PackedSampledFields(
            values=output,
            document_offsets=output_offsets,
            domain_extents=functional.sample_counts[:, None],
            runtime_scalar_counts=functional.channel_counts,
        ),
        sample_rates=functional.sample_rates,
    )


__all__ = [
    "PackedAudioChirpletSynthesis",
    "RecoveredAudioChirpletFunctional",
    "recovered_audio_chirplet_functional",
    "synthesize_audio_chirplets",
]
