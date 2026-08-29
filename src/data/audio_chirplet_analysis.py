"""Source-assigned multi-window chirplet analysis over ragged audio."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import reduce
import math
from typing import NamedTuple

import torch

from .audio_chirplet_types import AudioChirpletConfig, PackedAudioChirpletDocuments
from .audio_media import PackedAudioClips
from .basis_refinement_graph import refinement_graph
from .finite_product_chirplet import _pyramid_forward
from .chirplet_source_documents import (
    ExplicitChirpletCoefficientDocuments,
    PackedGeometryPayloadRows,
    lower_declared_chirplet_documents,
)
from .product_refinement import (
    PackedCausalRootSpans,
    dyadic_product_schedule,
    lexicographic_relation_order,
    refinement_schedule_event_rows,
)
from .source_sampling import (
    exclusive_prefix_offsets,
    mix_uint64,
    unsigned_remainder,
)


CHIRPLET_WINDOW_FAMILY_RECORD = 2
CHIRPLET_RATE_RECORD = 3
CHIRPLET_BOUNDARY_RECORD = 4
CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD = 5
SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD = 6
CHIRPLET_RATE_ASSIGNMENT_RECORD = 7
SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_ADDRESS_COLUMN_COUNT = 4

RECTANGULAR_WINDOW_IDENTIFIER = 1
SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER = 2
ZERO_EXTENSION_BOUNDARY_IDENTIFIER = 1
PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER = 2
SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER = 1


class _CompleteFrameRows(NamedTuple):
    values: torch.Tensor
    addresses: torch.Tensor
    refinement_coordinates: torch.Tensor
    root_epochs: torch.Tensor
    refinement_stages: torch.Tensor
    document_ids: torch.Tensor


class AudioCompleteFrameRowChunk(NamedTuple):
    """One source-assigned window-family coefficient row relation."""

    window_family: int
    values: torch.Tensor
    addresses: torch.Tensor
    refinement_coordinates: torch.Tensor
    root_epochs: torch.Tensor
    refinement_stages: torch.Tensor
    document_ids: torch.Tensor
    runtime_scalar_counts: torch.Tensor


class AnalyzedAudioChirpletDocuments(NamedTuple):
    """Complete documents plus the source generator-to-serialized swizzle."""

    documents: PackedAudioChirpletDocuments
    generator_to_serialized_row_positions: torch.Tensor


class _RootedCompleteFrameRows(NamedTuple):
    values: torch.Tensor
    addresses: torch.Tensor
    refinement_coordinates: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    root_spans: PackedCausalRootSpans
    generator_row_positions: torch.Tensor


def _window_values(
    length: int,
    law: str,
    *,
    device: torch.device,
) -> torch.Tensor:
    match law:
        case "rectangular_v1":
            return torch.ones(length, dtype=torch.float32, device=device)
        case "sqrt_hann_periodic_v1":
            return torch.hann_window(
                length,
                periodic=True,
                dtype=torch.float32,
                device=device,
            ).sqrt()
        case unsupported:
            raise TypeError(f"unsupported chirplet window law {unsupported!r}")


def _window_law_identifier(law: str) -> int:
    match law:
        case "rectangular_v1":
            return RECTANGULAR_WINDOW_IDENTIFIER
        case "sqrt_hann_periodic_v1":
            return SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER
        case unsupported:
            raise TypeError(f"unsupported chirplet window law {unsupported!r}")


def _first_window_start(length: int, law: str) -> int:
    """Declare the zero-extension origin needed by the selected frame law.

    A periodic square-root Hann window vanishes at local sample zero.  Starting
    that lattice at zero would therefore annihilate global sample zero in every
    atom.  The pre-roll origin makes every source sample lie under the interior
    of at least one overlapping window while leaving the established
    rectangular frame unchanged.
    """

    match law:
        case "rectangular_v1":
            return 0
        case "sqrt_hann_periodic_v1":
            return 1 - length
        case unsupported:
            raise TypeError(f"unsupported chirplet window law {unsupported!r}")


def _packed_windows(
    clips: PackedAudioClips,
    *,
    length: int,
    hop: int,
    first_window_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sample_counts = clips.document_offsets.diff()
    window_counts = torch.div(
        sample_counts - first_window_start + hop - 1,
        hop,
        rounding_mode="floor",
    )
    window_offsets = exclusive_prefix_offsets(window_counts)
    documents = torch.repeat_interleave(
        torch.arange(
            sample_counts.shape[0],
            dtype=torch.int64,
            device=clips.values.device,
        ),
        window_counts,
    )
    ordinals = (
        torch.arange(
            int(window_offsets[-1]),
            dtype=torch.int64,
            device=clips.values.device,
        )
        - window_offsets.index_select(0, documents)
    )
    local_samples = (
        first_window_start
        + ordinals[:, None] * hop
        + torch.arange(length, device=clips.values.device)[None, :]
    )
    live = (local_samples >= 0) & (
        local_samples < sample_counts.index_select(0, documents)[:, None]
    )
    source_positions = (
        clips.document_offsets.index_select(0, documents)[:, None]
        + local_samples.clamp_min(0).minimum(
            sample_counts.index_select(0, documents)[:, None] - 1
        )
    )
    gathered = clips.values.index_select(
        0,
        source_positions.reshape(-1),
    ).view(documents.shape[0], length, clips.values.shape[1])
    return (
        torch.where(live[..., None], gathered, torch.zeros_like(gathered)),
        documents,
        ordinals,
        window_counts,
    )


def audio_chirplet_demodulations(
    length: int,
    chirp_rates_hz_per_second: torch.Tensor,
    sample_rate: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    seconds = (
        torch.arange(length, dtype=torch.float32, device=device)
        - 0.5 * (length - 1)
    ) / sample_rate
    phase = (
        -2.0
        * math.pi
        * 0.5
        * chirp_rates_hz_per_second.to(torch.float32)[:, None]
        * seconds.square()[None, :]
    )
    return torch.polar(torch.ones_like(phase), phase)


def audio_chirplet_rate_assignment_phases(
    sample_ids: torch.Tensor,
    rate_count: int,
) -> torch.Tensor:
    """Derive each document's unsigned rate-population phase."""

    return unsigned_remainder(
        mix_uint64(sample_ids),
        torch.full_like(sample_ids, rate_count),
    )


def audio_chirplet_assigned_rate_indices(
    document_phases: torch.Tensor,
    window_documents: torch.Tensor,
    window_family: int,
    window_ordinals: torch.Tensor,
    rate_count: int,
) -> torch.Tensor:
    """Assign one allowed chirp-rate ordinal to every source window."""

    return torch.remainder(
        document_phases.index_select(0, window_documents)
        + window_family
        + window_ordinals,
        rate_count,
    )


def _signed_frequencies(length: int, *, device: torch.device) -> torch.Tensor:
    return torch.fft.fftfreq(length, d=1.0 / length, device=device).to(torch.int64)


def _frame_lattice(config: AudioChirpletConfig) -> tuple[int, int, int]:
    root_epoch_samples = max(config.window_lengths)
    common_time_quantum = reduce(
        math.gcd,
        config.window_lengths + config.hop_lengths,
    )
    root_time_extent = (root_epoch_samples + common_time_quantum - 1) // (
        common_time_quantum
    )
    return root_epoch_samples, common_time_quantum, root_time_extent


def _complete_frame_row_chunks(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    root_epoch_samples: int,
    common_time_quantum: int,
    root_time_extent: int,
) -> Iterator[AudioCompleteFrameRowChunk]:
    """Emit source-assigned rows after declaring epoch-buffered availability.

    The source buffers every complete-frame row whose window availability end
    lies in epoch ``e`` and emits that root as one unit at ``(e + 1)E``. Every
    coefficient is placed on the common finest time-frequency indexing lattice;
    incomparable window shapes therefore never become graph ancestors.
    """

    runtime_scalar_counts = clips.channel_counts.to(torch.int64) * 2
    rate_count = len(config.chirp_rates_hz_per_second)
    assignment_phases = audio_chirplet_rate_assignment_phases(
        clips.sample_ids,
        rate_count,
    )
    configured_rates = torch.tensor(
        config.chirp_rates_hz_per_second,
        dtype=torch.float32,
        device=clips.values.device,
    )
    refinement_stage = max(
        max(root_time_extent - 1, 0).bit_length(),
        max(root_epoch_samples - 1, 0).bit_length(),
    )

    for window_family, (length, hop) in enumerate(
        zip(config.window_lengths, config.hop_lengths)
    ):
        first_window_start = _first_window_start(length, config.window_law)
        windows, window_documents, window_ordinals, _ = _packed_windows(
            clips,
            length=length,
            hop=hop,
            first_window_start=first_window_start,
        )
        window = _window_values(length, config.window_law, device=clips.values.device)
        signed_frequencies = _signed_frequencies(length, device=clips.values.device)
        shifted_frequencies = signed_frequencies + length // 2
        frequency_coordinates = torch.div(
            shifted_frequencies * root_epoch_samples,
            length,
            rounding_mode="floor",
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
        assigned_rate_indices = audio_chirplet_assigned_rate_indices(
            assignment_phases,
            window_documents,
            window_family,
            window_ordinals,
            rate_count,
        )
        demodulations = audio_chirplet_demodulations(
            length,
            configured_rates.index_select(0, assigned_rate_indices),
            clips.sample_rate,
            device=clips.values.device,
        )
        coefficients = torch.fft.fft(
            windows.to(torch.complex64)
            * window[None, :, None]
            * demodulations[:, :, None],
            dim=1,
            norm="ortho",
        )
        # Per-root butterfly pyramid emission (2026-08-28): each
        # (document, epoch) window grid folds through the one shared
        # offset-aware pyramid, so audio rows occupy coefficient-bearing
        # coarse stages under the identical schema as every other source.
        # Time-axis folds act on spectra, so parents are longer-support
        # chirp-Fourier atoms (the FFT recursion); frequency-axis folds are
        # the wavelet pyramid over the declared non-temporal axis. Window
        # placement offsets fold digit-aligned via the shifted-index
        # identity prefix(o0 + i*2^b) = prefix(i + (o0 >> b)) at every
        # engaged cell size.
        time_stride = hop // common_time_quantum
        if time_stride & (time_stride - 1):
            raise TypeError(
                "audio pyramid requires power-of-two hop/quantum stride, "
                f"got {time_stride!r}"
            )
        stride_bits = time_stride.bit_length() - 1
        declared_time_width = max(root_time_extent - 1, 0).bit_length()
        engaged_time_width = declared_time_width - stride_bits
        engaged_frequency_width = max(length - 1, 0).bit_length()
        declared_frequency_width = max(
            root_epoch_samples - 1, 0
        ).bit_length()
        value_parts: list[torch.Tensor] = []
        address_parts: list[torch.Tensor] = []
        coordinate_parts: list[torch.Tensor] = []
        epoch_parts: list[torch.Tensor] = []
        stage_parts: list[torch.Tensor] = []
        document_parts: list[torch.Tensor] = []
        document_count = clips.document_offsets.shape[0] - 1
        for document in range(document_count):
            in_document = torch.nonzero(
                window_documents.eq(document)
            ).flatten()
            if in_document.shape[0] == 0:
                continue
            document_epochs = root_epochs.index_select(0, in_document)
            epoch_values, epoch_counts = torch.unique_consecutive(
                document_epochs,
                return_counts=True,
            )
            slot_base = 0
            epoch_start = int(in_document[0])
            for epoch_value, epoch_count in zip(
                epoch_values.tolist(), epoch_counts.tolist()
            ):
                positions = torch.arange(
                    epoch_start,
                    epoch_start + epoch_count,
                    device=coefficients.device,
                )
                epoch_start += epoch_count
                grid = coefficients.index_select(0, positions)
                local_times = time_coordinates.index_select(0, positions)
                time_offset = int(local_times[0]) >> stride_bits
                folded_values, folded_stages, folded_coordinates = (
                    _pyramid_forward(
                        grid,
                        torch.tensor(
                            (epoch_count, length),
                            dtype=torch.int64,
                            device=grid.device,
                        ),
                        [engaged_time_width, engaged_frequency_width],
                        torch.tensor(
                            (time_offset, 0),
                            dtype=torch.int64,
                            device=grid.device,
                        ),
                    )
                )
                representative_rate = assigned_rate_indices.index_select(
                    0, positions[:1]
                )
                for values_part, stages_part, coordinates_part in zip(
                    folded_values, folded_stages, folded_coordinates
                ):
                    stage = int(stages_part[0]) if stages_part.shape[0] else 0
                    time_column = coordinates_part[:, 0]
                    frequency_column = coordinates_part[:, 1]
                    if stage > engaged_time_width:
                        time_column = torch.bitwise_right_shift(
                            local_times.index_select(
                                0,
                                time_column - time_offset,
                            ),
                            declared_time_width - stage,
                        )
                    if stage > engaged_frequency_width:
                        frequency_column = torch.bitwise_left_shift(
                            frequency_column,
                            stage - engaged_frequency_width,
                        )
                    node_count = coordinates_part.shape[0]
                    value_parts.append(
                        torch.view_as_real(values_part).reshape(
                            node_count,
                            clips.values.shape[1] * 2,
                        )
                    )
                    address_parts.append(
                        torch.stack(
                            (
                                torch.full(
                                    (node_count,),
                                    window_family,
                                    dtype=torch.int64,
                                    device=grid.device,
                                ),
                                slot_base
                                + torch.arange(
                                    node_count,
                                    dtype=torch.int64,
                                    device=grid.device,
                                ),
                                frequency_column,
                                representative_rate.expand(node_count),
                            ),
                            dim=1,
                        )
                    )
                    coordinate_parts.append(
                        torch.stack(
                            (time_column, frequency_column),
                            dim=1,
                        )
                    )
                    epoch_parts.append(
                        torch.full(
                            (node_count,),
                            epoch_value,
                            dtype=torch.int64,
                            device=grid.device,
                        )
                    )
                    stage_parts.append(stages_part)
                    document_parts.append(
                        torch.full(
                            (node_count,),
                            document,
                            dtype=torch.int64,
                            device=grid.device,
                        )
                    )
                    slot_base += node_count
        yield AudioCompleteFrameRowChunk(
            window_family=window_family,
            values=torch.cat(value_parts),
            addresses=torch.cat(address_parts),
            refinement_coordinates=torch.cat(coordinate_parts),
            root_epochs=torch.cat(epoch_parts),
            refinement_stages=torch.cat(stage_parts),
            document_ids=torch.cat(document_parts),
            runtime_scalar_counts=runtime_scalar_counts,
        )
        del coefficients


def audio_complete_frame_row_chunks(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
) -> Iterator[AudioCompleteFrameRowChunk]:
    """Stream every source-assigned family row chunk without graph lowering."""

    return _complete_frame_row_chunks(clips, config, *_frame_lattice(config))


def _analyzed_complete_frame(
    chunks: Iterable[AudioCompleteFrameRowChunk],
) -> _CompleteFrameRows:
    value_parts: list[torch.Tensor] = []
    address_parts: list[torch.Tensor] = []
    coordinate_parts: list[torch.Tensor] = []
    epoch_parts: list[torch.Tensor] = []
    stage_parts: list[torch.Tensor] = []
    document_parts: list[torch.Tensor] = []
    for chunk in chunks:
        value_parts.append(chunk.values)
        address_parts.append(chunk.addresses)
        coordinate_parts.append(chunk.refinement_coordinates)
        epoch_parts.append(chunk.root_epochs)
        stage_parts.append(chunk.refinement_stages)
        document_parts.append(chunk.document_ids)

    return _CompleteFrameRows(
        values=torch.cat(value_parts),
        addresses=torch.cat(address_parts),
        refinement_coordinates=torch.cat(coordinate_parts),
        root_epochs=torch.cat(epoch_parts),
        refinement_stages=torch.cat(stage_parts),
        document_ids=torch.cat(document_parts),
    )


def _root_complete_frame_rows(
    analyzed: _CompleteFrameRows,
    document_count: int,
    root_epoch_samples: int,
) -> _RootedCompleteFrameRows:
    root_relation = torch.stack(
        (analyzed.document_ids, analyzed.root_epochs),
        dim=1,
    )
    unique_roots, inverse = torch.unique(
        root_relation,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    root_order = lexicographic_relation_order(unique_roots)
    old_to_new = torch.empty_like(root_order)
    old_to_new.scatter_(
        0,
        root_order,
        torch.arange(root_order.shape[0], device=root_order.device),
    )
    ordered_roots = unique_roots.index_select(0, root_order)
    row_root_positions = old_to_new.index_select(0, inverse)
    root_documents = ordered_roots[:, 0]
    root_epochs = ordered_roots[:, 1]
    root_offsets = exclusive_prefix_offsets(
        torch.bincount(root_documents, minlength=document_count)
    )
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=(root_epochs + 1) * root_epoch_samples,
        temporal_precedence_key_offsets=torch.arange(
            root_epochs.shape[0] + 1,
            dtype=torch.int64,
            device=root_epochs.device,
        ),
        source_root_ordinals=root_epochs,
        document_ids=root_documents,
        document_offsets=root_offsets,
    )
    row_order = torch.argsort(analyzed.document_ids, stable=True)
    ordered_documents = analyzed.document_ids.index_select(0, row_order)
    document_offsets = exclusive_prefix_offsets(
        torch.bincount(ordered_documents, minlength=document_count)
    )
    return _RootedCompleteFrameRows(
        values=analyzed.values.index_select(0, row_order),
        addresses=analyzed.addresses.index_select(0, row_order),
        refinement_coordinates=analyzed.refinement_coordinates.index_select(
            0,
            row_order,
        ),
        root_span_positions=row_root_positions.index_select(0, row_order),
        refinement_stages=analyzed.refinement_stages.index_select(0, row_order),
        document_ids=ordered_documents,
        document_offsets=document_offsets,
        root_spans=root_spans,
        generator_row_positions=row_order,
    )


def _axis_geometry(
    sample_counts: torch.Tensor,
    sample_rate: int,
    maximum_window_length: int,
    common_time_quantum: int,
    root_time_extent: int,
    axis_digit_counts: torch.Tensor,
) -> PackedGeometryPayloadRows:
    document_count = sample_counts.shape[0]
    time_extents = torch.div(
        sample_counts + common_time_quantum - 1,
        common_time_quantum,
        rounding_mode="floor",
    )
    time_axes = torch.stack(
        (
            torch.zeros_like(sample_counts),
            time_extents,
            torch.full_like(sample_counts, root_time_extent),
            torch.zeros_like(sample_counts),
            torch.ones_like(sample_counts),
            torch.full_like(sample_counts, common_time_quantum),
            torch.full_like(sample_counts, sample_rate),
            torch.full_like(sample_counts, ZERO_EXTENSION_BOUNDARY_IDENTIFIER),
            axis_digit_counts[0].expand_as(sample_counts),
        ),
        dim=1,
    )
    frequency_axes = torch.stack(
        (
            torch.ones_like(sample_counts),
            torch.full_like(sample_counts, maximum_window_length),
            torch.full_like(sample_counts, maximum_window_length),
            -torch.ones_like(sample_counts),
            torch.full_like(sample_counts, 2),
            torch.ones_like(sample_counts),
            torch.full_like(sample_counts, maximum_window_length),
            torch.full_like(
                sample_counts,
                PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER,
            ),
            axis_digit_counts[1].expand_as(sample_counts),
        ),
        dim=1,
    )
    values = torch.stack((time_axes, frequency_axes), dim=1).reshape(-1, 9)
    return PackedGeometryPayloadRows(
        values=values,
        document_offsets=torch.arange(
            0,
            2 * document_count + 1,
            2,
            dtype=torch.int64,
            device=sample_counts.device,
        ),
    )


def _source_geometry(
    sample_counts: torch.Tensor,
    sample_ids: torch.Tensor,
    sample_rate: int,
    root_epoch_samples: int,
    common_time_quantum: int,
    config: AudioChirpletConfig,
    device: torch.device,
) -> PackedGeometryPayloadRows:
    document_count = sample_counts.shape[0]
    rate_count = len(config.chirp_rates_hz_per_second)
    assignment_phases = audio_chirplet_rate_assignment_phases(
        sample_ids,
        rate_count,
    )
    row_width = 8
    header = torch.zeros(row_width, dtype=torch.int64, device=device)
    header[:] = header.new_tensor(
        (
            SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
            root_epoch_samples,
            common_time_quantum,
            sample_rate,
            len(config.window_lengths),
            rate_count,
            0,
            0,
        )
    )
    family_parts: list[torch.Tensor] = []
    for family, (length, hop) in enumerate(
        zip(config.window_lengths, config.hop_lengths)
    ):
        family_parts.append(
            header.new_tensor(
                (
                    CHIRPLET_WINDOW_FAMILY_RECORD,
                    family,
                    length,
                    hop,
                    _window_law_identifier(config.window_law),
                    _first_window_start(length, config.window_law),
                    0,
                    0,
                )
            )
        )
    rate_parts: list[torch.Tensor] = []
    for rate_index, chirp_rate in enumerate(
        config.chirp_rates_hz_per_second
    ):
        rate_parts.append(
            header.new_tensor(
                (
                    CHIRPLET_RATE_RECORD,
                    rate_index,
                    round(chirp_rate * (1 << 16)),
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            )
        )
    boundary = header.new_tensor(
        (
            CHIRPLET_BOUNDARY_RECORD,
            ZERO_EXTENSION_BOUNDARY_IDENTIFIER,
            PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER,
            0,
            0,
            0,
            0,
            0,
        )
    )
    epoch_buffer = header.new_tensor(
        (
            CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD,
            root_epoch_samples,
            -1,
            1,
            root_epoch_samples,
            0,
            0,
            0,
        )
    )
    rate_assignment = header.new_tensor(
        (
            CHIRPLET_RATE_ASSIGNMENT_RECORD,
            SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER,
            0,
            0,
            0,
            0,
            0,
            0,
        )
    )
    common_rows = torch.stack(
        (*family_parts, *rate_parts, boundary, epoch_buffer, rate_assignment)
    )
    row_count = common_rows.shape[0] + 1
    document_headers = header[None].repeat(document_count, 1)
    document_headers[:, 6] = sample_counts
    document_headers[:, 7] = assignment_phases
    values = torch.cat(
        tuple(
            torch.cat((document_headers[document : document + 1], common_rows))
            for document in range(document_count)
        )
    )
    return PackedGeometryPayloadRows(
        values=values,
        document_offsets=torch.arange(
            0,
            document_count * row_count + 1,
            row_count,
            dtype=torch.int64,
            device=device,
        ),
    )


def _source_order_values(
    serialized_values: torch.Tensor,
    serialized_source_positions: torch.Tensor,
) -> torch.Tensor:
    source_values = torch.empty_like(serialized_values)
    source_values.index_copy_(
        0,
        serialized_source_positions,
        serialized_values,
    )
    return source_values


def analyze_audio_chirplet_complete_frame(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    *,
    descriptor_width: int,
) -> AnalyzedAudioChirpletDocuments:
    """Emit the exact assigned frame, causal forest, and analysis row swizzle."""

    match (
        config.window_law,
        config.boundary_law,
        config.support_rms_law,
        config.chirp_rate_assignment_law,
    ):
        case (
            ("rectangular_v1" | "sqrt_hann_periodic_v1"),
            "zero_extension_v1",
            "document_coefficient_row_l2_rms_v1",
            "sample_identity_phase_window_round_robin_v1",
        ):
            pass
        case unsupported:
            raise TypeError(
                f"unsupported complete chirplet-frame functional {unsupported!r}"
            )

    sample_counts = clips.document_offsets.diff()
    document_count = sample_counts.shape[0]
    root_epoch_samples, common_time_quantum, root_time_extent = _frame_lattice(
        config
    )
    analyzed = _analyzed_complete_frame(
        _complete_frame_row_chunks(
            clips,
            config,
            root_epoch_samples,
            common_time_quantum,
            root_time_extent,
        )
    )
    rooted = _root_complete_frame_rows(
        analyzed,
        document_count,
        root_epoch_samples,
    )
    runtime_scalar_counts = clips.channel_counts.to(torch.int64) * 2
    row_live = (
        torch.arange(
            rooted.values.shape[1],
            dtype=torch.int64,
            device=rooted.values.device,
        )[None, :]
        < runtime_scalar_counts.index_select(0, rooted.document_ids)[:, None]
    )
    row_energy = (
        rooted.values.to(torch.float32).square() * row_live.to(torch.float32)
    ).sum(1)
    complete_energy = torch.zeros(
        document_count,
        dtype=torch.float32,
        device=rooted.values.device,
    ).index_add(0, rooted.document_ids, row_energy)
    complete_counts = rooted.document_offsets.diff()
    support_rms = torch.sqrt(
        complete_energy / complete_counts.to(torch.float32).clamp_min(1.0)
    ).clamp_min(torch.finfo(torch.float32).tiny)
    support_rms_log2_q16 = torch.round(
        torch.log2(support_rms) * (1 << 16)
    ).to(torch.int64)
    selected_schedule = dyadic_product_schedule(
        torch.tensor(
            (root_time_extent, root_epoch_samples),
            dtype=torch.int64,
            device=rooted.values.device,
        ),
        1,
    )
    refinement_event_rows = refinement_schedule_event_rows(selected_schedule)
    refinement_event_count = refinement_event_rows.shape[0]
    refinement_stage_count = selected_schedule.stage_event_offsets.shape[0] - 1
    refinement_stage_counts = torch.full(
        (document_count,),
        refinement_stage_count,
        dtype=torch.int64,
        device=rooted.values.device,
    )
    axis_digit_counts = torch.bincount(
        selected_schedule.stage_event_axis_ids,
        minlength=2,
    )
    refinement_schedule = PackedGeometryPayloadRows(
        values=refinement_event_rows.repeat(document_count, 1),
        document_offsets=torch.arange(
            0,
            document_count * refinement_event_count + 1,
            refinement_event_count,
            dtype=torch.int64,
            device=rooted.values.device,
        ),
    )

    prepared = lower_declared_chirplet_documents(
        ExplicitChirpletCoefficientDocuments(
            values=rooted.values,
            addresses=rooted.addresses,
            refinement_coordinate_values=(
                rooted.refinement_coordinates.reshape(-1)
            ),
            refinement_coordinate_offsets=torch.arange(
                0,
                rooted.refinement_coordinates.numel() + 1,
                rooted.refinement_coordinates.shape[1],
                dtype=torch.int64,
                device=rooted.refinement_coordinates.device,
            ),
            root_span_positions=rooted.root_span_positions,
            refinement_stages=rooted.refinement_stages,
            document_offsets=rooted.document_offsets,
            runtime_scalar_counts=runtime_scalar_counts,
            address_column_counts=torch.full(
                (document_count,),
                SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_ADDRESS_COLUMN_COUNT,
                dtype=torch.int64,
                device=rooted.values.device,
            ),
            support_rms_log2_q16=support_rms_log2_q16,
        ),
        rooted.root_spans,
        torch.ones(
            document_count,
            dtype=torch.int64,
            device=rooted.values.device,
        ),
        _axis_geometry(
            sample_counts,
            clips.sample_rate,
            root_epoch_samples,
            common_time_quantum,
            root_time_extent,
            axis_digit_counts,
        ),
        refinement_stage_counts,
        refinement_schedule,
        _source_geometry(
            sample_counts,
            clips.sample_ids,
            clips.sample_rate,
            root_epoch_samples,
            common_time_quantum,
            config,
            rooted.values.device,
        ),
        descriptor_width=descriptor_width,
    )

    rows = prepared.rows
    serialized_live = (
        torch.arange(
            rows.values.shape[1],
            dtype=torch.int64,
            device=rows.values.device,
        )[None, :]
        < rows.valid_counts[:, None]
    )
    serialized_row_energy = (
        rows.values.to(torch.float32).square()
        * serialized_live.to(torch.float32)
    ).sum(1)
    serialized_log_epsilon = torch.log(
        (
            serialized_row_energy.sqrt()
            / support_rms.index_select(0, rows.document_ids)
        ).clamp_min(torch.finfo(torch.float32).tiny)
    )
    source_log_epsilon = _source_order_values(
        serialized_log_epsilon,
        prepared.refinement_index.coefficient_row_positions,
    )
    intrinsic_graph = refinement_graph(
        index=prepared.refinement_index,
        coefficient_mandatory=torch.zeros_like(
            source_log_epsilon,
            dtype=torch.bool,
        ),
        coefficient_own_log_epsilon=source_log_epsilon,
        coefficient_child_log_priority=source_log_epsilon,
    )
    documents = PackedAudioChirpletDocuments(
        rows=rows,
        complete_rows=rows,
        geometry=prepared.geometry,
        intrinsic_graph=intrinsic_graph,
        realized_graph=intrinsic_graph,
        address_column_counts=torch.full(
            (document_count,),
            SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_ADDRESS_COLUMN_COUNT,
            dtype=torch.int64,
            device=rows.values.device,
        ),
        sample_counts=sample_counts,
        channel_counts=clips.channel_counts.to(torch.int64),
        channel_capacity=clips.values.shape[1],
        sample_rate=clips.sample_rate,
        window_lengths=config.window_lengths,
        hop_lengths=config.hop_lengths,
        window_start_samples=tuple(
            _first_window_start(length, config.window_law)
            for length in config.window_lengths
        ),
        chirp_rates_hz_per_second=config.chirp_rates_hz_per_second,
        window_law=config.window_law,
        boundary_law=config.boundary_law,
        root_epoch_samples=root_epoch_samples,
        common_time_quantum_samples=common_time_quantum,
        complete_coefficient_counts=complete_counts,
        complete_coefficient_energy=complete_energy,
        retained_coefficient_energy=complete_energy,
        support_rms=support_rms,
        sample_ids=clips.sample_ids,
        duration_indices=clips.duration_indices,
        media_indices=clips.media_indices,
        media_start_samples=clips.media_start_samples,
        artifact_ids=clips.artifact_ids,
    )
    serialized_generator_positions = rooted.generator_row_positions.index_select(
        0,
        prepared.serialized_input_row_positions,
    )
    generator_to_serialized = torch.empty_like(serialized_generator_positions)
    generator_to_serialized.scatter_(
        0,
        serialized_generator_positions,
        torch.arange(
            serialized_generator_positions.shape[0],
            dtype=torch.int64,
            device=serialized_generator_positions.device,
        ),
    )
    return AnalyzedAudioChirpletDocuments(
        documents,
        generator_to_serialized,
    )


def analyze_audio_chirplets(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    *,
    descriptor_width: int,
) -> PackedAudioChirpletDocuments:
    """Emit the exact complete frame and its shared 2D causal refinement forest."""

    return analyze_audio_chirplet_complete_frame(
        clips,
        config,
        descriptor_width=descriptor_width,
    ).documents


__all__ = [
    "AnalyzedAudioChirpletDocuments",
    "AudioCompleteFrameRowChunk",
    "analyze_audio_chirplet_complete_frame",
    "analyze_audio_chirplets",
    "audio_chirplet_assigned_rate_indices",
    "audio_chirplet_demodulations",
    "audio_chirplet_rate_assignment_phases",
    "audio_complete_frame_row_chunks",
]
