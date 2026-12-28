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
    _complex_coefficient_rows,
    invert_pyramids,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
    packed_sampled_field_geometry,
    product_to,
)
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
    """Mergeable exact-dual state for disjoint decoder-owned row spans."""

    functional: RecoveredAudioChirpletFunctional
    sample_geometry: PackedSampledFieldGeometry
    denominator: torch.Tensor
    coefficient_slots: torch.Tensor
    inverse_plan: PyramidInverse
    document_slot_offsets: torch.Tensor
    overlap_adds: tuple[_AudioChirpletOverlapAdd, ...]


def recovered_audio_chirplet_functional(geometry: PackedIntegerDescriptorRows) -> RecoveredAudioChirpletFunctional:
    """Decode every audio synthesis operand without target/config fallback."""

    sources = geometry_schema.select_records(geometry, geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD)
    documents = packed_owner_ids(sources.document_row_offsets)
    tags = sources.values[:, geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN]
    doc_count = geometry.document_row_offsets.shape[0] - 1

    def _select(tag: int):
        pos = torch.nonzero(tags.eq(tag)).flatten()
        return sources.values.index_select(0, pos), documents.index_select(0, pos)

    headers, _ = _select(SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD)
    windows, window_docs = _select(CHIRPLET_WINDOW_FAMILY_RECORD)
    rates, rate_docs = _select(CHIRPLET_RATE_RECORD)
    boundaries, _ = _select(CHIRPLET_BOUNDARY_RECORD)
    assignments, _ = _select(CHIRPLET_RATE_ASSIGNMENT_RECORD)
    summaries = geometry_schema.summary_rows(geometry)
    return RecoveredAudioChirpletFunctional(
        sample_counts=headers[:, 7],
        sample_rates=headers[:, 4],
        channel_counts=torch.div(summaries[:, geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN], 2, rounding_mode="floor"),
        root_epoch_samples=headers[:, 2],
        common_time_quantum_samples=headers[:, 3],
        window_family_ordinals=windows[:, 2],
        window_lengths=windows[:, 3],
        hop_lengths=windows[:, 4],
        window_law_identifiers=windows[:, 5],
        first_window_start_samples=windows[:, 6],
        window_document_offsets=exclusive_prefix_offsets(torch.bincount(window_docs, minlength=doc_count)),
        chirp_rate_ordinals=rates[:, 2],
        chirp_rates_q16=rates[:, 3],
        chirp_rate_document_offsets=exclusive_prefix_offsets(torch.bincount(rate_docs, minlength=doc_count)),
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
    cpu = product_to(functional, "cpu")
    device = recovered_geometry.values.device
    output_offsets = exclusive_prefix_offsets(functional.sample_counts)
    denominator = torch.zeros(int(cpu.sample_counts.sum()), dtype=torch.float32, device=device)
    document_slot_counts: list[int] = []
    inverse_blocks: list[PyramidInverseBlock] = []
    template_positions: dict[tuple[object, ...], int] = {}
    overlap_adds: list[_AudioChirpletOverlapAdd] = []
    slot_count = leaf_count = 0

    for doc in range(functional.sample_counts.shape[0]):
        doc_slot_begin = slot_count
        boundary_key = (
            int(cpu.time_boundary_identifiers[doc]),
            int(cpu.frequency_boundary_identifiers[doc]),
            int(cpu.chirp_rate_assignment_law_identifiers[doc]),
        )
        if boundary_key != (1, 2, 1):
            raise TypeError(f"unsupported recovered chirplet boundary {boundary_key!r}")
        r0, r1 = int(cpu.chirp_rate_document_offsets[doc]), int(cpu.chirp_rate_document_offsets[doc + 1])
        rate_count = r1 - r0
        rate_values = torch.zeros(rate_count, dtype=torch.float32, device=device).scatter(
            0, functional.chirp_rate_ordinals[r0:r1], functional.chirp_rates_q16[r0:r1].to(torch.float32) / float(1 << 16),
        )
        root_epoch = int(cpu.root_epoch_samples[doc])
        quantum = int(cpu.common_time_quantum_samples[doc])
        axis_widths = (
            max(audio_chirplet_root_time_extent(root_epoch, quantum) - 1, 0).bit_length(),
            max(root_epoch - 1, 0).bit_length(),
        )
        for w in range(int(cpu.window_document_offsets[doc]), int(cpu.window_document_offsets[doc + 1])):
            length = int(cpu.window_lengths[w])
            cpu_support = compile_audio_chirplet_window_support(
                packed_sampled_field_geometry(cpu.sample_counts[doc : doc + 1, None], cpu.channel_counts[doc : doc + 1]),
                cpu.chirp_rate_assignment_phases[doc : doc + 1],
                window_family=int(cpu.window_family_ordinals[w]),
                length=length,
                hop=int(cpu.hop_lengths[w]),
                first_window_start=int(cpu.first_window_start_samples[w]),
                window_law_identifier=int(cpu.window_law_identifiers[w]),
                rate_count=rate_count,
                root_epoch_samples=root_epoch,
                common_time_quantum=quantum,
            )
            cpu_pyramid = compile_audio_window_plan(
                cpu_support, rate_count=rate_count, root_epoch_samples=root_epoch, common_time_quantum=quantum,
            )
            pyramid_keys = audio_window_pyramid_keys(cpu_pyramid, axis_widths, root_epoch)
            pyramid = product_to(cpu_pyramid, device)
            support = pyramid.support
            window_count = support.window_ordinals.shape[0]
            samples = audio_window_sample_positions(
                support, torch.arange(window_count, device=device), functional.sample_counts[doc : doc + 1],
            )
            window = audio_chirplet_window_values(length, support.window_law_identifier, device=device)
            output_positions = output_offsets[doc] + samples.local_samples.clamp_min(0).minimum(functional.sample_counts[doc] - 1)
            denominator.index_add_(0, output_positions[samples.source_live], window.square()[None, :].expand_as(samples.source_live)[samples.source_live])
            for generator, key in zip(pyramid.blocks, pyramid_keys, strict=True):
                tmpl_pos = template_positions.setdefault(key, len(template_positions))
                inverse_blocks.append(PyramidInverseBlock(
                    (leaf_count + generator.coefficient_positions[:, None] * length + generator.frequency_positions[None, :]).reshape(-1),
                    tmpl_pos, generator.pyramid,
                ))
                slot_count += generator.coefficient_positions.shape[0] * length
            group_leaves = window_count * length
            overlap_adds.append(_AudioChirpletOverlapAdd(
                leaf_count, leaf_count + group_leaves, length, window_count, samples.source_live, output_positions,
                audio_chirplet_demodulations(
                    length, rate_values.index_select(0, support.assigned_rate_indices), int(cpu.sample_rates[doc]), device=device,
                ).conj() * window[None, :],
            ))
            leaf_count += group_leaves
        document_slot_counts.append(slot_count - doc_slot_begin)

    return AudioChirpletSynthesisAccumulator(
        functional=functional,
        sample_geometry=packed_sampled_field_geometry(functional.sample_counts[:, None], functional.channel_counts),
        denominator=denominator,
        coefficient_slots=torch.zeros(slot_count, int(cpu.channel_counts.max()), dtype=torch.complex64, device=device),
        inverse_plan=PyramidInverse(tuple(inverse_blocks), slot_count, leaf_count, ()),
        document_slot_offsets=exclusive_prefix_offsets(torch.tensor(document_slot_counts, dtype=torch.int64, device=device)),
        overlap_adds=tuple(overlap_adds),
    )


def accumulate_audio_chirplet_synthesis_span_(
    accumulator: AudioChirpletSynthesisAccumulator,
    values: torch.Tensor,
    layout: PackedBasisLayout,
) -> None:
    """Add one disjoint decoder span to the canonical-dual waveform state."""

    rows = layout.rows
    accumulator.coefficient_slots.index_add_(
        0,
        accumulator.document_slot_offsets.index_select(0, rows.document_ids) + rows.complete_row_positions,
        _complex_coefficient_rows(values, accumulator.coefficient_slots.shape[1]),
    )


def finalize_audio_chirplet_synthesis_accumulator(
    accumulator: AudioChirpletSynthesisAccumulator,
) -> PackedAudioChirpletSynthesis:
    """Finalize the exact source form after all decoder spans are consumed."""

    leaves = invert_pyramids(accumulator.coefficient_slots, accumulator.inverse_plan)
    channels = accumulator.coefficient_slots.shape[1]
    numerator = torch.zeros(int(accumulator.sample_geometry.document_offsets[-1]), channels, dtype=torch.float32, device=accumulator.coefficient_slots.device)
    for overlap in accumulator.overlap_adds:
        spectra = leaves[overlap.leaf_begin : overlap.leaf_end].reshape(overlap.window_count, overlap.length, channels)
        synthesized = (torch.fft.ifft(spectra, dim=1, norm="ortho") * overlap.dual_values[:, :, None]).real
        numerator.index_add_(0, overlap.output_positions[overlap.source_live], synthesized[overlap.source_live])
    return PackedAudioChirpletSynthesis(
        PackedSampledFields(numerator / accumulator.denominator[:, None], accumulator.sample_geometry),
        accumulator.functional.sample_rates,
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
