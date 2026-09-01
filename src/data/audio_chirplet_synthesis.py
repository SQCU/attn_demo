"""Canonical-dual synthesis driven by the recovered audio header."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .audio_chirplet_frame import (
    AudioChirpletWindowSupport,
    compile_audio_chirplet_window_pyramid_structure,
    compile_audio_chirplet_window_support,
)
from .audio_chirplet_types import (
    CHIRPLET_BOUNDARY_RECORD,
    CHIRPLET_RATE_ASSIGNMENT_RECORD,
    CHIRPLET_RATE_RECORD,
    CHIRPLET_WINDOW_FAMILY_RECORD,
    SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
    audio_chirplet_demodulations,
    audio_chirplet_window_values,
    WINDOW_FAMILY_ADDRESS_COLUMN,
    WINDOW_ORDINAL_ADDRESS_COLUMN,
)
from .basis_rows import PackedBasisLayout
from .finite_product_chirplet import (
    apply_finite_product_pyramid_inverse_values,
)
from .sampled_fields import PackedSampledFieldGeometry, PackedSampledFields
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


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


class AudioChirpletSynthesisAccumulator(NamedTuple):
    """Mergeable exact-dual state for disjoint decoder-owned row spans.

    The numerator is the only value-dependent population.  The denominator
    and sampled-field geometry are fixed by the recovered source functional,
    so a decoder span contributes linearly without retaining a reconstructed
    coefficient population.
    """

    functional: RecoveredAudioChirpletFunctional
    sample_geometry: PackedSampledFieldGeometry
    numerator: torch.Tensor
    denominator: torch.Tensor


class _AudioChirpletWindowSynthesisOperands(NamedTuple):
    window_family: int
    length: int
    support: AudioChirpletWindowSupport
    window: torch.Tensor
    output_positions: torch.Tensor


def recovered_audio_chirplet_functional(
    geometry: PackedIntegerDescriptorRows,
) -> RecoveredAudioChirpletFunctional:
    """Decode every audio synthesis operand without target/config fallback."""

    sources = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD,
    )
    documents = packed_owner_ids(sources.document_row_offsets)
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


def _audio_chirplet_window_synthesis_operands(
    functional: RecoveredAudioChirpletFunctional,
    output_offsets: torch.Tensor,
    document: int,
    window_position: int,
    device: torch.device,
) -> _AudioChirpletWindowSynthesisOperands:
    """Realize the one shared analysis/dual window support construction."""

    window_family = int(functional.window_family_ordinals[window_position])
    length = int(functional.window_lengths[window_position])
    rate_count = int(
        functional.chirp_rate_document_offsets[document + 1]
        - functional.chirp_rate_document_offsets[document]
    )
    support = compile_audio_chirplet_window_support(
        PackedSampledFieldGeometry(
            document_offsets=functional.sample_counts.new_tensor(
                (0, int(functional.sample_counts[document]))
            ),
            domain_extents=functional.sample_counts[
                document : document + 1,
                None,
            ],
            runtime_scalar_counts=functional.channel_counts[
                document : document + 1
            ],
        ),
        functional.chirp_rate_assignment_phases[document : document + 1],
        window_family=window_family,
        length=length,
        hop=int(functional.hop_lengths[window_position]),
        first_window_start=int(
            functional.first_window_start_samples[window_position]
        ),
        window_law_identifier=int(
            functional.window_law_identifiers[window_position]
        ),
        rate_count=rate_count,
        root_epoch_samples=int(functional.root_epoch_samples[document]),
        common_time_quantum=int(
            functional.common_time_quantum_samples[document]
        ),
    )
    return _AudioChirpletWindowSynthesisOperands(
        window_family=window_family,
        length=length,
        support=support,
        window=audio_chirplet_window_values(
            length,
            support.window_law_identifier,
            device=device,
        ),
        output_positions=(
            output_offsets[document]
            + support.local_samples.clamp_min(0).minimum(
                functional.sample_counts[document] - 1
            )
        ),
    )


def allocate_audio_chirplet_synthesis_accumulator(
    recovered_geometry: PackedIntegerDescriptorRows,
) -> AudioChirpletSynthesisAccumulator:
    """Allocate geometry-owned dual state before decoder span consumption."""

    functional = recovered_audio_chirplet_functional(recovered_geometry)
    output_offsets = exclusive_prefix_offsets(functional.sample_counts)
    channel_capacity = int(functional.channel_counts.max())
    numerator = torch.zeros(
        int(output_offsets[-1]),
        channel_capacity,
        dtype=torch.float32,
        device=recovered_geometry.values.device,
    )
    denominator = torch.zeros(
        int(output_offsets[-1]),
        dtype=torch.float32,
        device=recovered_geometry.values.device,
    )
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
        window_begin = int(functional.window_document_offsets[document])
        window_end = int(functional.window_document_offsets[document + 1])
        for window_position in range(window_begin, window_end):
            operands = _audio_chirplet_window_synthesis_operands(
                functional,
                output_offsets,
                document,
                window_position,
                numerator.device,
            )
            denominator.index_add_(
                0,
                operands.output_positions[operands.support.source_live],
                operands.window.square()[None, :].expand_as(
                    operands.support.source_live
                )[operands.support.source_live],
            )

    return AudioChirpletSynthesisAccumulator(
        functional=functional,
        sample_geometry=PackedSampledFieldGeometry(
            document_offsets=output_offsets,
            domain_extents=functional.sample_counts[:, None],
            runtime_scalar_counts=functional.channel_counts,
        ),
        numerator=numerator,
        denominator=denominator,
    )


def accumulate_audio_chirplet_synthesis_span_(
    accumulator: AudioChirpletSynthesisAccumulator,
    values: torch.Tensor,
    layout: PackedBasisLayout,
) -> None:
    """Add one disjoint decoder span to the canonical-dual waveform state."""

    functional = accumulator.functional
    rows = layout.rows
    channel_capacity = accumulator.numerator.shape[1]
    scalar_values = values[:, : 2 * channel_capacity].to(torch.float32).view(
        values.shape[0],
        channel_capacity,
        2,
    )
    complex_values = torch.view_as_complex(scalar_values.contiguous())
    document_count = functional.sample_counts.shape[0]

    for document in range(document_count):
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
            operands = _audio_chirplet_window_synthesis_operands(
                functional,
                accumulator.sample_geometry.document_offsets,
                document,
                window_position,
                values.device,
            )
            selected = torch.nonzero(
                local_addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN].eq(
                    operands.window_family
                )
            ).flatten()
            match selected.shape[0]:
                case 0:
                    continue
                case _:
                    pass
            support = operands.support
            length = operands.length
            pyramid = compile_audio_chirplet_window_pyramid_structure(
                support,
                root_epoch_samples=int(
                    functional.root_epoch_samples[document]
                ),
                common_time_quantum=int(
                    functional.common_time_quantum_samples[document]
                ),
            )
            rate_ordinals = functional.chirp_rate_ordinals[
                rate_begin:rate_end
            ]
            rate_values = torch.zeros(
                rate_count,
                dtype=torch.float32,
                device=values.device,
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
            selected_addresses = local_addresses.index_select(0, selected)
            slot_ordinals = selected_addresses[
                :, WINDOW_ORDINAL_ADDRESS_COLUMN
            ]
            slot_total = support.window_ordinals.shape[0] * length
            dense_slots = torch.zeros(
                slot_total,
                channel_capacity,
                dtype=torch.complex64,
                device=values.device,
            )
            dense_slots.index_add_(
                0,
                slot_ordinals,
                local_coefficients.index_select(0, selected),
            )
            dense = torch.zeros(
                support.window_ordinals.shape[0],
                length,
                channel_capacity,
                dtype=torch.complex64,
                device=values.device,
            )
            slot_cursor = 0
            for generator in pyramid.generators:
                generator_slot_count = int(
                    torch.prod(generator.pyramid.root_extents)
                )
                dense.index_copy_(
                    0,
                    generator.coefficient_positions,
                    apply_finite_product_pyramid_inverse_values(
                        dense_slots[
                            slot_cursor : slot_cursor + generator_slot_count
                        ],
                        generator.pyramid,
                    ),
                )
                slot_cursor += generator_slot_count
            remodulations = audio_chirplet_demodulations(
                length,
                rate_values.index_select(0, support.assigned_rate_indices),
                int(functional.sample_rates[document]),
                device=values.device,
            ).conj()
            synthesized = (
                torch.fft.ifft(dense, dim=1, norm="ortho")
                * remodulations[:, :, None]
                * operands.window[None, :, None]
            ).real
            accumulator.numerator.index_add_(
                0,
                operands.output_positions[support.source_live],
                synthesized[support.source_live],
            )


def merge_audio_chirplet_synthesis_accumulator_(
    destination: AudioChirpletSynthesisAccumulator,
    source: AudioChirpletSynthesisAccumulator,
) -> None:
    """Merge disjoint decoder-span contributions without replaying rows."""

    destination.numerator.add_(source.numerator)


def finalize_audio_chirplet_synthesis_accumulator(
    accumulator: AudioChirpletSynthesisAccumulator,
) -> PackedAudioChirpletSynthesis:
    """Finalize the exact source form after all decoder spans are consumed."""

    return PackedAudioChirpletSynthesis(
        samples=PackedSampledFields(
            values=(
                accumulator.numerator / accumulator.denominator[:, None]
            ),
            geometry=accumulator.sample_geometry,
        ),
        sample_rates=accumulator.functional.sample_rates,
    )


__all__ = [
    "AudioChirpletSynthesisAccumulator",
    "PackedAudioChirpletSynthesis",
    "RecoveredAudioChirpletFunctional",
    "accumulate_audio_chirplet_synthesis_span_",
    "allocate_audio_chirplet_synthesis_accumulator",
    "finalize_audio_chirplet_synthesis_accumulator",
    "merge_audio_chirplet_synthesis_accumulator_",
    "recovered_audio_chirplet_functional",
]
