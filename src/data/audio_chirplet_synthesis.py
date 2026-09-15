"""Canonical-dual synthesis driven by the recovered audio header."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .audio_chirplet_frame import (
    audio_chirplet_root_time_extent,
    audio_window_pyramid_keys,
    audio_window_sample_positions,
    compile_audio_chirplet_window_support,
    compile_audio_window_plan,
)
from .audio_chirplet_types import (
    CHIRPLET_BOUNDARY_RECORD,
    CHIRPLET_RATE_ASSIGNMENT_RECORD,
    CHIRPLET_RATE_RECORD,
    CHIRPLET_WINDOW_FAMILY_RECORD,
    SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
    audio_chirplet_demodulations,
    audio_chirplet_window_values,
)
from .basis_rows import PackedBasisLayout
from .finite_product_chirplet import (
    PyramidInverse,
    PyramidInverseBlock,
    invert_pyramids,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
    packed_sampled_field_geometry,
)
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids
from .tensor_product import product_to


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


class _AudioChirpletOverlapAdd(NamedTuple):
    """Audio-terminal operands applied to shared restored window spectra."""

    leaf_begin: int
    leaf_end: int
    length: int
    window_count: int
    source_live: torch.Tensor
    output_positions: torch.Tensor
    dual_values: torch.Tensor


class AudioChirpletSynthesisAccumulator(NamedTuple):
    """Mergeable exact-dual state for disjoint decoder-owned row spans.

    Spans add only to the coefficient-slot arena. The fixed inverse plan,
    dual denominator, and sampled-field geometry are recovered once from the
    decoded header; synthesis executes once after every span has accumulated.
    """

    functional: RecoveredAudioChirpletFunctional
    sample_geometry: PackedSampledFieldGeometry
    denominator: torch.Tensor
    coefficient_slots: torch.Tensor
    inverse_plan: PyramidInverse
    document_slot_offsets: torch.Tensor
    overlap_adds: tuple[_AudioChirpletOverlapAdd, ...]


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


def allocate_audio_chirplet_synthesis_accumulator(
    recovered_geometry: PackedIntegerDescriptorRows,
) -> AudioChirpletSynthesisAccumulator:
    """Allocate geometry-owned dual state before decoder span consumption."""

    functional = recovered_audio_chirplet_functional(recovered_geometry)
    construction = product_to(functional, "cpu")
    output_offsets = exclusive_prefix_offsets(functional.sample_counts)
    channel_capacity = int(construction.channel_counts.max())
    denominator = torch.zeros(
        int(construction.sample_counts.sum()),
        dtype=torch.float32,
        device=recovered_geometry.values.device,
    )
    document_count = functional.sample_counts.shape[0]
    document_slot_counts: list[int] = []
    inverse_blocks: list[PyramidInverseBlock] = []
    pyramid_template_positions: dict[tuple[object, ...], int] = {}
    overlap_adds: list[_AudioChirpletOverlapAdd] = []
    coefficient_slot_count = 0
    leaf_count = 0

    for document in range(document_count):
        document_slot_begin = coefficient_slot_count
        match (
            int(construction.time_boundary_identifiers[document]),
            int(construction.frequency_boundary_identifiers[document]),
            int(
                construction.chirp_rate_assignment_law_identifiers[document]
            ),
        ):
            case (1, 2, 1):
                pass
            case unsupported:
                raise TypeError(
                    f"unsupported recovered chirplet boundary {unsupported!r}"
                )
        window_begin = int(construction.window_document_offsets[document])
        window_end = int(construction.window_document_offsets[document + 1])
        rate_begin = int(construction.chirp_rate_document_offsets[document])
        rate_end = int(construction.chirp_rate_document_offsets[document + 1])
        rate_count = rate_end - rate_begin
        rate_ordinals = functional.chirp_rate_ordinals[rate_begin:rate_end]
        rate_values = torch.zeros(
            rate_count,
            dtype=torch.float32,
            device=denominator.device,
        ).scatter(
            0,
            rate_ordinals,
            functional.chirp_rates_q16[rate_begin:rate_end].to(torch.float32)
            / float(1 << 16),
        )
        for window_position in range(window_begin, window_end):
            window_family = int(
                construction.window_family_ordinals[window_position]
            )
            length = int(construction.window_lengths[window_position])
            root_epoch_samples = int(
                construction.root_epoch_samples[document]
            )
            common_time_quantum = int(
                construction.common_time_quantum_samples[document]
            )
            cpu_support = compile_audio_chirplet_window_support(
                packed_sampled_field_geometry(
                    construction.sample_counts[
                        document : document + 1, None
                    ],
                    construction.channel_counts[document : document + 1],
                ),
                construction.chirp_rate_assignment_phases[
                    document : document + 1
                ],
                window_family=window_family,
                length=length,
                hop=int(construction.hop_lengths[window_position]),
                first_window_start=int(
                    construction.first_window_start_samples[window_position]
                ),
                window_law_identifier=int(
                    construction.window_law_identifiers[window_position]
                ),
                rate_count=rate_count,
                root_epoch_samples=root_epoch_samples,
                common_time_quantum=common_time_quantum,
            )
            cpu_pyramid = compile_audio_window_plan(
                cpu_support,
                rate_count=rate_count,
                root_epoch_samples=root_epoch_samples,
                common_time_quantum=common_time_quantum,
            )
            axis_widths = (
                max(
                    audio_chirplet_root_time_extent(
                        root_epoch_samples,
                        common_time_quantum,
                    )
                    - 1,
                    0,
                ).bit_length(),
                max(root_epoch_samples - 1, 0).bit_length(),
            )
            pyramid_keys = audio_window_pyramid_keys(
                cpu_pyramid,
                axis_widths,
                root_epoch_samples,
            )
            pyramid = product_to(cpu_pyramid, denominator.device)
            support = pyramid.support
            samples = audio_window_sample_positions(
                support,
                torch.arange(support.window_ordinals.shape[0], device=denominator.device),
                functional.sample_counts[document:document + 1],
            )
            window = audio_chirplet_window_values(
                length,
                support.window_law_identifier,
                device=denominator.device,
            )
            output_positions = (
                output_offsets[document]
                + samples.local_samples.clamp_min(0).minimum(
                    functional.sample_counts[document] - 1
                )
            )
            denominator.index_add_(
                0,
                output_positions[samples.source_live],
                window.square()[None, :].expand_as(samples.source_live)[
                    samples.source_live
                ],
            )
            for generator, pyramid_key in zip(
                pyramid.blocks, pyramid_keys, strict=True
            ):
                match pyramid_template_positions.get(pyramid_key):
                    case None:
                        pyramid_template_position = len(
                            pyramid_template_positions
                        )
                        pyramid_template_positions[pyramid_key] = (
                            pyramid_template_position
                        )
                    case pyramid_template_position:
                        pass
                inverse_blocks.append(
                    PyramidInverseBlock(
                        leaf_positions=(
                            leaf_count
                            + generator.coefficient_positions[:, None] * length
                            + generator.frequency_positions[None, :]
                        ).reshape(-1),
                        pyramid_template_position=pyramid_template_position,
                        pyramid=generator.pyramid,
                    )
                )
                coefficient_slot_count += (
                    generator.coefficient_positions.shape[0] * length
                )
            window_count = support.window_ordinals.shape[0]
            group_leaf_count = window_count * length
            overlap_adds.append(
                _AudioChirpletOverlapAdd(
                    leaf_begin=leaf_count,
                    leaf_end=leaf_count + group_leaf_count,
                    length=length,
                    window_count=window_count,
                    source_live=samples.source_live,
                    output_positions=output_positions,
                    dual_values=(
                        audio_chirplet_demodulations(
                            length,
                            rate_values.index_select(
                                0, support.assigned_rate_indices
                            ),
                            int(construction.sample_rates[document]),
                            device=denominator.device,
                        ).conj()
                        * window[None, :]
                    ),
                )
            )
            leaf_count += group_leaf_count
        document_slot_counts.append(coefficient_slot_count - document_slot_begin)

    return AudioChirpletSynthesisAccumulator(
        functional=functional,
        sample_geometry=packed_sampled_field_geometry(
            functional.sample_counts[:, None],
            functional.channel_counts,
        ),
        denominator=denominator,
        coefficient_slots=torch.zeros(
            coefficient_slot_count,
            channel_capacity,
            dtype=torch.complex64,
            device=denominator.device,
        ),
        inverse_plan=PyramidInverse(
            blocks=tuple(inverse_blocks),
            coefficient_slot_count=coefficient_slot_count,
            leaf_count=leaf_count,
            within_leaf_extents=(),
        ),
        document_slot_offsets=exclusive_prefix_offsets(torch.tensor(
            document_slot_counts,
            dtype=torch.int64,
            device=denominator.device,
        )),
        overlap_adds=tuple(overlap_adds),
    )


def accumulate_audio_chirplet_synthesis_span_(
    accumulator: AudioChirpletSynthesisAccumulator,
    values: torch.Tensor,
    layout: PackedBasisLayout,
) -> None:
    """Add one disjoint decoder span to the canonical-dual waveform state."""

    rows = layout.rows
    channel_capacity = accumulator.coefficient_slots.shape[1]
    scalar_values = values[:, : 2 * channel_capacity].to(torch.float32).view(
        values.shape[0],
        channel_capacity,
        2,
    )
    complex_values = torch.view_as_complex(scalar_values.contiguous())
    coefficient_slot_ordinals = (
        accumulator.document_slot_offsets.index_select(0, rows.document_ids)
        + rows.complete_row_positions
    )
    accumulator.coefficient_slots.index_add_(
        0,
        coefficient_slot_ordinals,
        complex_values,
    )


def finalize_audio_chirplet_synthesis_accumulator(
    accumulator: AudioChirpletSynthesisAccumulator,
) -> PackedAudioChirpletSynthesis:
    """Finalize the exact source form after all decoder spans are consumed."""

    leaves = invert_pyramids(
        accumulator.coefficient_slots,
        accumulator.inverse_plan,
    )
    numerator = torch.zeros(
        int(accumulator.sample_geometry.document_offsets[-1]),
        accumulator.coefficient_slots.shape[1],
        dtype=torch.float32,
        device=accumulator.coefficient_slots.device,
    )
    for overlap in accumulator.overlap_adds:
        spectra = leaves[overlap.leaf_begin : overlap.leaf_end].reshape(
            overlap.window_count,
            overlap.length,
            accumulator.coefficient_slots.shape[1],
        )
        synthesized = (
            torch.fft.ifft(spectra, dim=1, norm="ortho")
            * overlap.dual_values[:, :, None]
        ).real
        numerator.index_add_(
            0,
            overlap.output_positions[overlap.source_live],
            synthesized[overlap.source_live],
        )
    return PackedAudioChirpletSynthesis(
        samples=PackedSampledFields(
            values=(
                numerator / accumulator.denominator[:, None]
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
    "recovered_audio_chirplet_functional",
]
