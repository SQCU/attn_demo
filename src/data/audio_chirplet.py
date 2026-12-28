"""Source-assigned audio chirplet types, frame, analysis, synthesis, rate authority, and autoencoding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import reduce
import math
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from src.literal_numeric import literal_integer, literal_real

from . import basis_geometry as geometry_schema
from .audio_media import (
    AudioMediaPopulation,
    PackedAudioClips,
    audio_clip_schedule_geometry,
    load_audio_media_population,
    pack_audio_clips,
)
from .audio_opus_donor import (
    AudioOpusDonorPopulation,
    AudioOpusDonorSourceSelection,
    audio_opus_donor_rate_selection,
    decode_audio_opus_donor_selection,
    open_audio_opus_donor_population,
    select_audio_opus_donor_tiles,
    select_audio_opus_source_schedule,
)
from .dataset_service import (
    DatasetDiscoveryConfig,
    dataset_discovery_config_from_mapping,
    read_dataset_position_rows,
)
from .header import (
    PackedBasisLayout,
    PackedCausalRootSpans,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    PackedGeometryPayloadRows,
    PackedSampledFieldGeometry,
    PackedSampledFields,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisDocumentLayoutTemplateKey,
    TaskBasisGeometryLayout,
    accumulate_rate_,
    byte_partitions,
    dyadic_product_schedule,
    exclusive_prefix_offsets,
    mix_uint64,
    open_rate_distortion_fold,
    packed_owner_ids,
    packed_sampled_field_geometry,
    packed_task_basis_geometry_layout,
    product_to,
    rate_distortion_pdf,
    row_routes,
    sampled_field_document_byte_counts,
    set_reference_,
    stacked_axis_records,
    sum_byte_terms,
    unsigned_remainder,
)
from .task_basis_types import exact_literal_str, namedtuple_from_exact_mapping

if TYPE_CHECKING:
    from .finite_product_chirplet import FiniteProductPyramidStructure, PyramidInverse
    from .header import (
        CompactFiniteProductLayout,
        FiniteProductBytePhases,
        FiniteProductSourcePlan,
        FiniteProductStructure,
        FiniteProductValuePlan,
        PackedBasisRowLayout,
    )


WINDOW_FAMILY_ADDRESS_COLUMN = 0

CHIRPLET_WINDOW_FAMILY_RECORD = 2
CHIRPLET_RATE_RECORD = 3
CHIRPLET_BOUNDARY_RECORD = 4
CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD = 5
SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD = 6
CHIRPLET_RATE_ASSIGNMENT_RECORD = 7
RECTANGULAR_WINDOW_IDENTIFIER = 1
SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER = 2

ZERO_EXTENSION_BOUNDARY_IDENTIFIER = 1
PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER = 2
SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER = 1

_CHIRPLET_RATE_AUTHORITY_CASE = "audio_chirplet_codec_rate_authority_v1"
_CHIRPLET_RATE_ASSIGNMENT_LAW = "sample_identity_phase_window_round_robin_v1"
_CHIRPLET_SUPPORT_RMS_LAW = "document_coefficient_row_l2_rms_v1"
_CHIRP_RATE_Q16_SCALE = 1 << 16


# --- Types and shared window/demodulation primitives ---


def audio_chirplet_window_values(
    length: int,
    identifier: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Construct the exact window shared by analysis and dual synthesis."""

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
                f"unsupported chirplet window identifier {unsupported!r}"
            )


def audio_chirplet_demodulations(
    length: int,
    chirp_rates_hz_per_second: torch.Tensor,
    sample_rate: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Construct the shared analysis/synthesis chirp demodulation table."""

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


class AudioChirpletConfig(NamedTuple):
    """One selected source-assigned multi-window chirplet frame."""

    window_lengths: tuple[int, ...]
    hop_lengths: tuple[int, ...]
    chirp_rates_hz_per_second: tuple[float, ...]
    chirp_rate_assignment_law: str
    window_law: str
    boundary_law: str
    support_rms_law: str


def audio_chirplet_config_from_mapping(
    values: Mapping[str, object],
) -> AudioChirpletConfig:
    def _list_of(raw: object, convert, label: str) -> tuple:
        if not isinstance(raw, list):
            raise TypeError(f"unsupported complete chirplet-frame configuration {values!r}")
        return tuple(convert(value, label) for value in raw)

    def _literal(expected: str):
        def _check(raw: object) -> str:
            if raw != expected:
                raise TypeError(f"unsupported complete chirplet-frame configuration {values!r}")
            return expected

        return _check

    return namedtuple_from_exact_mapping(
        AudioChirpletConfig,
        values,
        validators={
            "window_lengths": lambda raw: _list_of(raw, literal_integer, "audio window length"),
            "hop_lengths": lambda raw: _list_of(raw, literal_integer, "audio hop length"),
            "chirp_rates_hz_per_second": lambda raw: _list_of(raw, literal_real, "audio chirp rate"),
            "chirp_rate_assignment_law": _literal(_CHIRPLET_RATE_ASSIGNMENT_LAW),
            "window_law": lambda raw: exact_literal_str(raw, "audio window law"),
            "boundary_law": lambda raw: exact_literal_str(raw, "audio boundary law"),
            "support_rms_law": _literal(_CHIRPLET_SUPPORT_RMS_LAW),
        },
        scope="complete chirplet-frame configuration",
    )


# --- Value-free window support and pyramid structure ---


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


class AudioWindowPlan(NamedTuple):
    """Transient window support and its fixed-rate pyramid blocks."""

    support: AudioWindowSupport
    blocks: tuple[AudioWindowBlock, ...]
    document_offsets: torch.Tensor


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
                plan.support.time_coordinates.index_select(
                    0,
                    block.coefficient_positions,
                ).tolist()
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


def _audio_axis_widths(
    root_epoch_samples: int,
    root_time_extent: int,
) -> tuple[int, int]:
    return (
        max(root_time_extent - 1, 0).bit_length(),
        max(root_epoch_samples - 1, 0).bit_length(),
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

    from .finite_product_chirplet import compile_sparse_pyramid

    declared_time_width, declared_frequency_width = _audio_axis_widths(
        root_epoch_samples,
        audio_chirplet_root_time_extent(root_epoch_samples, common_time_quantum),
    )
    blocks: list[AudioWindowBlock] = []
    block_counts: list[int] = []
    pyramids: dict[tuple[int, ...], FiniteProductPyramidStructure] = {}
    document_count = support.window_offsets.shape[0] - 1
    device = support.window_documents.device
    frequency_indices = torch.arange(
        support.length,
        dtype=torch.int64,
        device=device,
    )
    frequency_positions = torch.fft.fftshift(frequency_indices)
    frequency_coordinates = torch.div(
        frequency_indices * root_epoch_samples,
        support.length,
        rounding_mode="floor",
    )
    for document in range(document_count):
        in_document = torch.nonzero(
            support.window_documents.eq(document)
        ).flatten()
        if in_document.shape[0] == 0:
            block_counts.append(0)
            continue
        document_block_count = 0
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


# --- Analysis over ragged audio ---


class _AudioCompleteFrameStructure(NamedTuple):
    """Frame-wide PCM-independent geometry and assignment operands."""

    geometry: PackedSampledFieldGeometry
    runtime_scalar_counts: torch.Tensor
    assignment_phases: torch.Tensor
    root_epoch_samples: int
    common_time_quantum: int
    root_time_extent: int


class _AudioRunProjection(NamedTuple):
    """Affine source axes aligned with shared finite-product run positions."""

    source_template_positions: torch.Tensor
    window_axes: torch.Tensor
    window_steps: torch.Tensor
    frequency_axes: torch.Tensor
    frequency_steps: torch.Tensor


class AudioWindowAnalysis(NamedTuple):
    """Source-owned window operands retained after shared row lowering."""

    structure: _AudioCompleteFrameStructure
    window_supports: tuple[AudioWindowSupport, ...]
    source_runs: _AudioRunProjection
    configured_rates: torch.Tensor


class _AudioBlockPlacement(NamedTuple):
    """Transient source placement consumed by affine-run compilation."""

    document: int
    source_template_position: int
    block_position: int
    local_block_position: int
    root_epoch: int
    complete_row_origin: int
    node_address_origin: int
    pyramid_template_position: int
    affine_run_position: int


class _AudioCompleteFrameCompilation(NamedTuple):
    """Transient source operands consumed exactly once by shared lowering."""

    analysis: AudioWindowAnalysis
    compact: FiniteProductStructure


class _AudioWindowTemplate(NamedTuple):
    """One phase-independent CPU window topology retained by the run cache."""

    plans: tuple[AudioWindowPlan, ...]
    window_counts: tuple[int, ...]
    pyramid_keys: tuple[tuple[tuple[object, ...], ...], ...]
    affine_run_positions: tuple[tuple[int, ...], ...]


class _PackedWindows(NamedTuple):
    """Selected window relations and their construction-owned foreign keys."""

    plans: tuple[AudioWindowPlan, ...]
    pyramid_template_positions: tuple[tuple[int, ...], ...]
    affine_run_positions: tuple[tuple[int, ...], ...]


class _PCMWindows(NamedTuple):
    """One window-family projection from packed generator leaves to PCM."""

    source_template_position: int
    leaf_positions: torch.Tensor
    window_positions: torch.Tensor
    window_live_positions: torch.Tensor
    leaf_window_positions: torch.Tensor
    leaf_frequencies: torch.Tensor
    source_value_begin: int
    source_value_end: int


class AudioPCMRequest(NamedTuple):
    """Packed immutable-corpus positions for one finite-product row request."""

    source_sample_positions: torch.Tensor
    windows: tuple[_PCMWindows, ...]
    coefficient_values: FiniteProductValuePlan


def _pack_audio_run_axes(axes: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return pad_sequence(axes, batch_first=True, padding_value=0)


def _window_law_spec(law: str, length: int = 0) -> tuple[int, int]:
    """Return ``(identifier, first_window_start)`` for the declared window law."""

    match law:
        case "rectangular_v1":
            return RECTANGULAR_WINDOW_IDENTIFIER, 0
        case "sqrt_hann_periodic_v1":
            return SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER, 1 - length
        case unsupported:
            raise TypeError(f"unsupported chirplet window law {unsupported!r}")


def _audio_axis_schedule(root_time_extent: int, root_epoch_samples: int, device: torch.device):
    schedule = dyadic_product_schedule(
        torch.tensor((root_time_extent, root_epoch_samples), dtype=torch.int64, device=device), 1,
    )
    return schedule, torch.bincount(schedule.stage_event_axis_ids, minlength=2)


def _audio_chirplet_window_spectra(
    source_values: torch.Tensor,
    source_value_positions: torch.Tensor,
    support: AudioWindowSupport,
    window_positions: torch.Tensor,
    window_live_positions: torch.Tensor,
    configured_rates: torch.Tensor,
    sample_rate: int,
) -> torch.Tensor:
    """Gather selected PCM support and apply the one chirplet FFT law."""

    gathered = source_values.new_zeros(window_positions.shape[0] * support.length, source_values.shape[1])
    gathered.index_copy_(0, window_live_positions, source_values.index_select(0, source_value_positions))
    window_values = audio_chirplet_window_values(support.length, support.window_law_identifier, device=source_values.device)
    demodulations = audio_chirplet_demodulations(
        support.length,
        configured_rates.index_select(0, support.assigned_rate_indices.index_select(0, window_positions)),
        sample_rate, device=source_values.device,
    )
    return torch.fft.fft(
        gathered.view(window_positions.shape[0], support.length, source_values.shape[1]).to(torch.complex64)
        * window_values[None, :, None] * demodulations[:, :, None],
        dim=1, norm="ortho",
    )


def audio_chirplet_rate_assignment_phases(sample_ids: torch.Tensor, rate_count: int) -> torch.Tensor:
    """Derive each document's unsigned rate-population phase."""

    return unsigned_remainder(mix_uint64(sample_ids), torch.full_like(sample_ids, rate_count))


def _frame_lattice(config: AudioChirpletConfig) -> tuple[int, int, int]:
    root_epoch_samples = max(config.window_lengths)
    common_time_quantum = reduce(math.gcd, config.window_lengths + config.hop_lengths)
    return root_epoch_samples, common_time_quantum, audio_chirplet_root_time_extent(root_epoch_samples, common_time_quantum)


def _audio_window_template_key(sample_count: int, config: AudioChirpletConfig) -> TaskBasisDocumentLayoutTemplateKey:
    law_id, _ = _window_law_spec(config.window_law)
    return TaskBasisDocumentLayoutTemplateKey(
        geometry=(SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD, sample_count, len(config.window_lengths), *config.window_lengths, *config.hop_lengths),
        refinement=(SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER, len(config.chirp_rates_hz_per_second)),
        boundary=(law_id, *(_window_law_spec(config.window_law, length)[1] for length in config.window_lengths)),
        device=torch.device("cpu"),
    )


def _affine_runs(plan: AudioWindowPlan, pyramid_keys: tuple[tuple[object, ...], ...]) -> tuple[int, ...]:
    """Assign maximal affine block runs from immutable CPU coordinates."""

    block_pos = tuple(tuple(int(v) for v in b.coefficient_positions) for b in plan.blocks)
    positions = [-1] * len(plan.blocks)
    run_pos = start = 0
    while start < len(plan.blocks):
        base = plan.blocks[start]
        base_pos = block_pos[start]
        positions[start] = run_pos
        limit = start + 1
        epoch_stride = 0
        pos_steps: tuple[int, ...] = ()
        while limit < len(plan.blocks):
            cand = plan.blocks[limit]
            if cand.rate_ordinal != base.rate_ordinal or pyramid_keys[limit] != pyramid_keys[start]:
                break
            step = limit - start
            if step == 1:
                if cand.root_epoch <= base.root_epoch:
                    break
                epoch_stride = cand.root_epoch - base.root_epoch
                pos_steps = tuple(r - l for l, r in zip(base_pos, block_pos[limit], strict=True))
            elif (
                cand.root_epoch != base.root_epoch + step * epoch_stride
                or block_pos[limit] != tuple(b + step * s for b, s in zip(base_pos, pos_steps, strict=True))
            ):
                break
            positions[limit] = run_pos
            limit += 1
        start = limit
        run_pos += 1
    return tuple(positions)


def _audio_block_order(plan, pyramid_keys, phase, rate_count) -> tuple[int, ...]:
    """Place equal affine templates together before run compression."""

    return tuple(sorted(range(len(plan.blocks)), key=lambda i: (
        (plan.blocks[i].rate_ordinal + phase) % rate_count, pyramid_keys[i], plan.blocks[i].root_epoch,
    )))


def _compile_audio_window_template(sample_count: int, config: AudioChirpletConfig) -> _AudioWindowTemplate:
    """Compile every window family once on CPU for one declared shape."""

    root_epoch_samples, common_time_quantum, root_time_extent = _frame_lattice(config)
    rate_count = len(config.chirp_rates_hz_per_second)
    geometry = PackedSampledFieldGeometry(
        torch.tensor((0, sample_count), dtype=torch.int64),
        torch.tensor(((sample_count,),), dtype=torch.int64),
        torch.tensor((1,), dtype=torch.int64),
    )
    plans = []
    window_counts = []
    for family, (length, hop) in enumerate(zip(config.window_lengths, config.hop_lengths, strict=True)):
        law_id, first_start = _window_law_spec(config.window_law, length)
        support = compile_audio_chirplet_window_support(
            geometry, torch.zeros(1, dtype=torch.int64), window_family=family, length=length, hop=hop,
            first_window_start=first_start, window_law_identifier=law_id, rate_count=rate_count,
            root_epoch_samples=root_epoch_samples, common_time_quantum=common_time_quantum,
        )
        plans.append(compile_audio_window_plan(
            support, rate_count=rate_count, root_epoch_samples=root_epoch_samples, common_time_quantum=common_time_quantum,
        ))
        window_counts.append((sample_count - first_start + hop - 1) // hop)
    axis_widths = _audio_axis_widths(root_epoch_samples, root_time_extent)
    raw_keys = tuple(audio_window_pyramid_keys(plan, axis_widths, root_epoch_samples) for plan in plans)
    orders = tuple(_audio_block_order(plan, keys, 0, rate_count) for plan, keys in zip(plans, raw_keys, strict=True))
    ordered_plans = tuple(plan._replace(blocks=tuple(plan.blocks[i] for i in order)) for plan, order in zip(plans, orders, strict=True))
    ordered_keys = tuple(tuple(keys[i] for i in order) for keys, order in zip(raw_keys, orders, strict=True))
    return _AudioWindowTemplate(
        ordered_plans, tuple(window_counts), ordered_keys,
        tuple(_affine_runs(plan, keys) for plan, keys in zip(ordered_plans, ordered_keys, strict=True)),
    )


def _pack_audio_window_plans(selections: tuple[tuple[_AudioWindowTemplate, int], ...], rate_count: int) -> _PackedWindows:
    """Bind phases and pack selected CPU window relations exactly once."""

    if not selections:
        raise ValueError("at least one audio window template is required")
    packed_plans, packed_pyramids, packed_runs = [], [], []
    pyramid_templates: dict[tuple[object, ...], tuple[int, object]] = {}
    next_run = 0
    for family in range(len(selections[0][0].plans)):
        plans = tuple(t.plans[family] for t, _ in selections)
        supports = tuple(p.support for p in plans)
        w_counts = tuple(t.window_counts[family] for t, _ in selections)
        dev = supports[0].window_ordinals.device
        w_counts_t = torch.tensor(w_counts, dtype=torch.int64, device=dev)
        w_bases = exclusive_prefix_offsets(w_counts_t).tolist()[:-1]
        support = supports[0]._replace(
            window_offsets=exclusive_prefix_offsets(w_counts_t),
            window_documents=torch.arange(len(selections), dtype=torch.int64, device=dev).repeat_interleave(w_counts_t, output_size=sum(w_counts)),
            window_ordinals=torch.cat(tuple(s.window_ordinals for s in supports)),
            root_epochs=torch.cat(tuple(s.root_epochs for s in supports)),
            time_coordinates=torch.cat(tuple(s.time_coordinates for s in supports)),
            assigned_rate_indices=torch.cat(tuple(
                torch.remainder(s.assigned_rate_indices + phase, rate_count)
                for s, (_, phase) in zip(supports, selections, strict=True)
            )),
        )
        blocks, pyramid_pos_list, run_pos_list, block_counts = [], [], [], []
        for plan, w_base, (tmpl, phase) in zip(plans, w_bases, selections, strict=True):
            order = _audio_block_order(plan, tmpl.pyramid_keys[family], phase, rate_count)
            local_runs: dict[int, int] = {}
            block_counts.append(len(order))
            for src_idx in order:
                block = plan.blocks[src_idx]
                pkey = tmpl.pyramid_keys[family][src_idx]
                if pkey not in pyramid_templates:
                    pyramid_templates[pkey] = (len(pyramid_templates), block.pyramid)
                tmpl_pos, pyramid = pyramid_templates[pkey]
                src_run = tmpl.affine_run_positions[family][src_idx]
                if src_run not in local_runs:
                    local_runs[src_run] = next_run
                    next_run += 1
                blocks.append(block._replace(
                    rate_ordinal=(block.rate_ordinal + phase) % rate_count,
                    coefficient_positions=block.coefficient_positions + w_base,
                    pyramid=pyramid,
                ))
                pyramid_pos_list.append(tmpl_pos)
                run_pos_list.append(local_runs[src_run])
        packed_plans.append(AudioWindowPlan(support, tuple(blocks), exclusive_prefix_offsets(torch.tensor(block_counts, dtype=torch.int64, device=dev))))
        packed_pyramids.append(tuple(pyramid_pos_list))
        packed_runs.append(tuple(run_pos_list))
    return _PackedWindows(tuple(packed_plans), tuple(packed_pyramids), tuple(packed_runs))


def _audio_window_plans(
    declarations: tuple[tuple[int, int], ...],
    config: AudioChirpletConfig,
    template_cache: TaskBasisDocumentLayoutTemplateCache,
) -> _PackedWindows:
    selections = []
    for sample_count, phase in declarations:
        key = _audio_window_template_key(sample_count, config)
        tmpl = template_cache.find(key, _AudioWindowTemplate)
        if tmpl is None:
            tmpl = template_cache.retain(key, _compile_audio_window_template(sample_count, config))
        selections.append((tmpl, phase))
    return _pack_audio_window_plans(tuple(selections), len(config.chirp_rates_hz_per_second))


def _placement_run_info(
    placements: list[_AudioBlockPlacement],
    window_structures: tuple[AudioWindowPlan, ...],
    root_positions: list[int],
    start: int,
    row_count: int,
) -> tuple[int, int, tuple[torch.Tensor, torch.Tensor]]:
    base = placements[start]
    base_gen = window_structures[base.source_template_position].blocks[base.block_position]
    zero_steps = (torch.zeros_like(base_gen.coefficient_positions), torch.zeros_like(base_gen.frequency_positions))
    repeat = 1
    root_stride = 1
    epoch_stride = 1
    steps = zero_steps
    while start + repeat < len(placements):
        cand = placements[start + repeat]
        if (
            cand.document != base.document
            or cand.source_template_position != base.source_template_position
            or cand.affine_run_position != base.affine_run_position
            or cand.complete_row_origin != base.complete_row_origin + repeat * row_count
            or cand.node_address_origin != base.node_address_origin + repeat * row_count
        ):
            break
        if repeat == 1:
            if cand.root_epoch <= base.root_epoch:
                break
            epoch_stride = cand.root_epoch - base.root_epoch
            root_stride = root_positions[start + 1] - root_positions[start]
            next_gen = window_structures[cand.source_template_position].blocks[cand.block_position]
            steps = (next_gen.coefficient_positions - base_gen.coefficient_positions, next_gen.frequency_positions - base_gen.frequency_positions)
        elif cand.root_epoch != base.root_epoch + repeat * epoch_stride or root_positions[start + repeat] != root_positions[start] + repeat * root_stride:
            break
        repeat += 1
    return repeat, root_stride, steps


def compile_audio_frame(
    geometry: PackedSampledFieldGeometry,
    sample_ids: torch.Tensor,
    config: AudioChirpletConfig,
    template_cache: TaskBasisDocumentLayoutTemplateCache,
    *,
    device: torch.device,
) -> _AudioCompleteFrameCompilation:
    """Pack cached window plans into shared emissions without reading PCM."""

    from .header import AffineGeneratorRun, FiniteProductEmission, FiniteProductStructure

    geometry = geometry._replace(
        document_offsets=geometry.document_offsets.to(device="cpu"),
        domain_extents=geometry.domain_extents.to(device="cpu"),
        runtime_scalar_counts=geometry.runtime_scalar_counts.to(device="cpu"),
    )
    dev = geometry.domain_extents.device
    phases = audio_chirplet_rate_assignment_phases(sample_ids.to(device="cpu"), len(config.chirp_rates_hz_per_second))
    root_epoch, quantum, root_time_extent = _frame_lattice(config)
    structure = _AudioCompleteFrameStructure(
        geometry, geometry.runtime_scalar_counts.to(torch.int64) * 2, phases, root_epoch, quantum, root_time_extent,
    )
    packed_windows = _audio_window_plans(tuple(zip(geometry.domain_extents[:, 0].tolist(), phases.tolist(), strict=True)), config, template_cache)
    window_structures = packed_windows.plans
    doc_count = geometry.domain_extents.shape[0]
    _, axis_digit_counts = _audio_axis_schedule(root_time_extent, root_epoch, dev)

    placements: list[_AudioBlockPlacement] = []
    for doc in range(doc_count):
        doc_rows = local_block = 0
        for src_pos, plan in enumerate(window_structures):
            slot_base = 0
            for block_pos in range(int(plan.document_offsets[doc]), int(plan.document_offsets[doc + 1])):
                row_count = math.prod(int(v) for v in plan.blocks[block_pos].pyramid.leaf_extents)
                placements.append(_AudioBlockPlacement(
                    doc, src_pos, block_pos, local_block, plan.blocks[block_pos].root_epoch, doc_rows, slot_base,
                    packed_windows.pyramid_template_positions[src_pos][block_pos],
                    packed_windows.affine_run_positions[src_pos][block_pos],
                ))
                slot_base += row_count
                doc_rows += row_count
                local_block += 1

    present_keys, placement_roots_t = torch.unique(
        torch.tensor(tuple((p.document, p.root_epoch) for p in placements), dtype=torch.int64, device=dev).reshape(-1, 2),
        dim=0, sorted=True, return_inverse=True,
    )
    placement_roots = placement_roots_t.tolist()
    root_docs, root_epochs = present_keys[:, 0], present_keys[:, 1]
    root_spans = PackedCausalRootSpans(
        (root_epochs + 1) * root_epoch,
        torch.arange(root_epochs.shape[0] + 1, dtype=torch.int64, device=dev),
        root_epochs, root_docs, exclusive_prefix_offsets(torch.bincount(root_docs, minlength=doc_count)),
    )

    emissions: list[FiniteProductEmission] = []
    document_groups: list[list[AffineGeneratorRun]] = [[] for _ in range(doc_count)]
    run_src_tmpls: list[int] = []
    run_win_axes: list[torch.Tensor] = []
    run_win_steps: list[torch.Tensor] = []
    run_freq_axes: list[torch.Tensor] = []
    run_freq_steps: list[torch.Tensor] = []
    empty_extents = torch.empty(0, dtype=torch.int64, device=dev)
    pos = 0
    while pos < len(placements):
        p = placements[pos]
        win_struct = window_structures[p.source_template_position]
        support = win_struct.support
        gen = win_struct.blocks[p.block_position]
        row_count = math.prod(int(v) for v in gen.pyramid.leaf_extents)
        repeat, root_stride, (win_step, freq_step) = _placement_run_info(placements, window_structures, placement_roots, pos, row_count)
        emission_begin = len(emissions)
        gen_row_origin = 0
        window_ordinals = support.window_ordinals.index_select(0, gen.coefficient_positions)
        signed_freqs = torch.fft.fftfreq(support.length, d=1.0 / support.length, device=dev).to(torch.int64).index_select(0, gen.frequency_positions)
        node_addr = torch.tensor((support.window_family, 0, 0, gen.rate_ordinal), dtype=torch.int64, device=dev)
        for em in gen.pyramid.emissions:
            freq_axis = signed_freqs.index_select(0, em.leaf_position_axes[1])
            emissions.append(FiniteProductEmission(
                gen_row_origin, gen_row_origin, em.stage, axis_digit_counts, em.coordinate_axes,
                (window_ordinals.index_select(0, em.leaf_position_axes[0]), freq_axis),
                (win_step.index_select(0, em.leaf_position_axes[0]), torch.zeros_like(freq_axis)),
                node_addr, -1, (1, 2), 0, empty_extents, 1,
            ))
            gen_row_origin += math.prod(a.shape[0] for a in em.coordinate_axes)
        document_groups[p.document].append(AffineGeneratorRun(
            p.document, p.local_block_position, placement_roots[pos], repeat, root_stride,
            p.complete_row_origin, gen_row_origin, p.node_address_origin, gen_row_origin,
            emission_begin, len(emissions), p.pyramid_template_position, gen.pyramid,
        ))
        run_src_tmpls.append(p.source_template_position)
        run_win_axes.append(gen.coefficient_positions)
        run_win_steps.append(win_step)
        run_freq_axes.append(gen.frequency_positions)
        run_freq_steps.append(freq_step)
        pos += repeat

    analysis = AudioWindowAnalysis(
        structure,
        tuple(w.support for w in window_structures),
        _AudioRunProjection(
            torch.tensor(run_src_tmpls, dtype=torch.int64, device=dev),
            _pack_audio_run_axes(tuple(run_win_axes)),
            _pack_audio_run_axes(tuple(run_win_steps)),
            _pack_audio_run_axes(tuple(run_freq_axes)),
            _pack_audio_run_axes(tuple(run_freq_steps)),
        ),
        torch.tensor(config.chirp_rates_hz_per_second, dtype=torch.float32, device=dev),
    )
    return product_to(
        _AudioCompleteFrameCompilation(analysis, FiniteProductStructure(analysis, root_spans, tuple(map(tuple, document_groups)), tuple(emissions))),
        torch.device(device),
    )


def _audio_analysis(compact: FiniteProductStructure) -> AudioWindowAnalysis:
    match compact.analysis_plan:
        case AudioWindowAnalysis() as plan:
            return plan
        case unsupported:
            raise TypeError(f"unsupported audio analysis {unsupported!r}")


def compile_audio_pcm_request(
    compact: FiniteProductStructure,
    coefficient_layout: CompactFiniteProductLayout,
    document_source_sample_starts: torch.Tensor,
    complete_row_storage_positions: torch.Tensor,
) -> AudioPCMRequest:
    """Compile stable complete-row positions into exact source PCM positions."""

    from .header import compile_finite_product_value_plan, unrank_finite_product_rows

    plan = _audio_analysis(compact)
    unranked = unrank_finite_product_rows(coefficient_layout, complete_row_storage_positions)
    value_plan = compile_finite_product_value_plan(
        coefficient_layout.value_index, unranked.run_indices,
        unranked.coefficient_values.repeat_positions, unranked.coefficient_values.generator_row_positions, 1,
    )
    dev = unranked.document_ids.device
    del unranked
    doc_starts = document_source_sample_starts.to(dtype=torch.int64, device=dev)
    runs = plan.source_runs
    gen_runs, gen_repeats = value_plan.generator_run_positions, value_plan.generator_repeat_positions
    gen_templates = runs.source_template_positions.index_select(0, gen_runs)

    # Compile the present template/batch join once without empty Boolean masks.
    batch_count = len(value_plan.pyramid_batches)
    gen_batches = torch.empty_like(gen_runs)
    for b_pos, batch in enumerate(value_plan.pyramid_batches):
        gen_batches.index_fill_(0, batch.generator_positions, b_pos)
    pair_keys = gen_templates * batch_count + gen_batches
    pair_order = torch.argsort(pair_keys, stable=True)
    active_pairs, pair_counts = torch.unique_consecutive(pair_keys.index_select(0, pair_order), return_counts=True)
    pair_offsets = exclusive_prefix_offsets(pair_counts)
    template_batches: list[list[tuple[int, int, int]]] = [[] for _ in plan.window_supports]
    for pair, begin, end in torch.stack((active_pairs, pair_offsets[:-1], pair_offsets[1:]), dim=1).to(device="cpu").tolist():
        src_pos, b_pos = divmod(pair, batch_count)
        template_batches[src_pos].append((b_pos, begin, end))

    windows: list[_PCMWindows] = []
    source_parts: list[torch.Tensor] = []
    cursor = 0
    for src_pos, support in enumerate(plan.window_supports):
        if not template_batches[src_pos]:
            continue
        leaf_parts, win_parts, freq_parts = [], [], []
        for b_pos, begin, end in template_batches[src_pos]:
            batch = value_plan.pyramid_batches[b_pos]
            gens = pair_order[begin:end]
            w_count, f_count = (a.shape[0] for a in batch.pyramid.source_leaf_axes)
            sel_runs = gen_runs.index_select(0, gens)
            sel_reps = gen_repeats.index_select(0, gens)[:, None]
            src_wins = runs.window_axes.index_select(0, sel_runs)[:, :w_count] + sel_reps * runs.window_steps.index_select(0, sel_runs)[:, :w_count]
            src_freqs = runs.frequency_axes.index_select(0, sel_runs)[:, :f_count] + sel_reps * runs.frequency_steps.index_select(0, sel_runs)[:, :f_count]
            leaf_parts.append((value_plan.generator_leaf_offsets.index_select(0, gens)[:, None] + torch.arange(w_count * f_count, dtype=torch.int64, device=dev)[None]).reshape(-1))
            win_parts.append(src_wins[:, :, None].expand(-1, -1, f_count).reshape(-1))
            freq_parts.append(src_freqs[:, None].expand(-1, w_count, -1).reshape(-1))
        window_positions, leaf_win_pos = torch.unique(torch.cat(win_parts), sorted=True, return_inverse=True)
        samples = audio_window_sample_positions(support, window_positions, plan.structure.geometry.domain_extents[:, 0])
        live_pos = torch.nonzero(samples.source_live.reshape(-1)).flatten()
        sample_pos = (
            doc_starts.index_select(0, support.window_documents.index_select(0, window_positions)).repeat_interleave(support.length)
            + samples.local_samples.reshape(-1)
        ).index_select(0, live_pos)
        end_cursor = cursor + sample_pos.shape[0]
        source_parts.append(sample_pos)
        windows.append(_PCMWindows(
            src_pos, torch.cat(leaf_parts), window_positions, live_pos, leaf_win_pos, torch.cat(freq_parts), cursor, end_cursor,
        ))
        cursor = end_cursor
    return AudioPCMRequest(torch.cat(source_parts) if source_parts else gen_runs.new_empty(0), tuple(windows), value_plan)


def analyze_audio_rows(
    source: tuple[torch.Tensor, torch.Tensor],
    sample_rate: int,
    compact: FiniteProductStructure,
    request_plan: AudioPCMRequest,
) -> torch.Tensor:
    """Analyze only the pre-read request plan and return request-order rows."""

    from .header import evaluate_finite_product_value_plan

    plan = _audio_analysis(compact)
    source_values, source_req_pos = source
    leaf_count = sum(b.generator_positions.shape[0] * math.prod(a.shape[0] for a in b.pyramid.source_leaf_axes) for b in request_plan.coefficient_values.pyramid_batches)
    leaf_values = torch.empty((leaf_count, 1, source_values.shape[1]), dtype=torch.complex64, device=source_values.device)
    for w in request_plan.windows:
        spectra = _audio_chirplet_window_spectra(
            source_values, source_req_pos[w.source_value_begin : w.source_value_end],
            plan.window_supports[w.source_template_position], w.window_positions,
            w.window_live_positions, plan.configured_rates, sample_rate,
        )
        leaf_values.index_copy_(0, w.leaf_positions, spectra[w.leaf_window_positions, w.leaf_frequencies][:, None, :])
    return evaluate_finite_product_value_plan(leaf_values, request_plan.coefficient_values)


def _axis_geometry(
    sample_counts: torch.Tensor,
    sample_rate: int,
    maximum_window_length: int,
    common_time_quantum: int,
    root_time_extent: int,
    axis_digit_counts: torch.Tensor,
) -> PackedGeometryPayloadRows:
    doc_count = sample_counts.shape[0]
    time_extents = torch.div(sample_counts + common_time_quantum - 1, common_time_quantum, rounding_mode="floor")
    zeros, ones = torch.zeros_like(sample_counts), torch.ones_like(sample_counts)
    time_axes = stacked_axis_records((
        zeros, time_extents, torch.full_like(sample_counts, root_time_extent), zeros, ones,
        torch.full_like(sample_counts, common_time_quantum), torch.full_like(sample_counts, sample_rate),
        torch.full_like(sample_counts, ZERO_EXTENSION_BOUNDARY_IDENTIFIER), axis_digit_counts[0].expand_as(sample_counts),
    ))
    freq_axes = stacked_axis_records((
        ones, torch.full_like(sample_counts, maximum_window_length), torch.full_like(sample_counts, maximum_window_length),
        -ones, torch.full_like(sample_counts, 2), ones, torch.full_like(sample_counts, maximum_window_length),
        torch.full_like(sample_counts, PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER), axis_digit_counts[1].expand_as(sample_counts),
    ))
    return PackedGeometryPayloadRows(
        torch.stack((time_axes, freq_axes), dim=1).reshape(-1, 9),
        torch.arange(0, 2 * doc_count + 1, 2, dtype=torch.int64, device=sample_counts.device),
    )


def _source_geometry(
    sample_counts: torch.Tensor,
    assignment_phases: torch.Tensor,
    sample_rate: int,
    root_epoch_samples: int,
    common_time_quantum: int,
    window_supports: tuple[AudioWindowSupport, ...],
    chirp_rates_hz_per_second: tuple[float, ...],
    device: torch.device,
) -> PackedGeometryPayloadRows:
    def _row(*vals: int) -> tuple[int, ...]:
        return vals + (0,) * (8 - len(vals))

    doc_count = sample_counts.shape[0]
    header = torch.tensor(
        _row(SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD, root_epoch_samples, common_time_quantum, sample_rate, len(window_supports), len(chirp_rates_hz_per_second)),
        dtype=torch.int64, device=device,
    )
    common_rows = torch.tensor((
        *(_row(CHIRPLET_WINDOW_FAMILY_RECORD, s.window_family, s.length, s.hop, s.window_law_identifier, s.first_window_start) for s in window_supports),
        *(_row(CHIRPLET_RATE_RECORD, i, round(rate * _CHIRP_RATE_Q16_SCALE)) for i, rate in enumerate(chirp_rates_hz_per_second)),
        _row(CHIRPLET_BOUNDARY_RECORD, ZERO_EXTENSION_BOUNDARY_IDENTIFIER, PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER),
        _row(CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD, root_epoch_samples, -1, 1, root_epoch_samples),
        _row(CHIRPLET_RATE_ASSIGNMENT_RECORD, SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER),
    ), dtype=torch.int64, device=device)
    doc_headers = header[None].repeat(doc_count, 1)
    doc_headers[:, 6] = sample_counts
    doc_headers[:, 7] = assignment_phases
    row_count = common_rows.shape[0] + 1
    return PackedGeometryPayloadRows(
        torch.cat((doc_headers[:, None, :], common_rows[None].expand(doc_count, -1, -1)), dim=1).reshape(-1, 8),
        torch.arange(0, doc_count * row_count + 1, row_count, dtype=torch.int64, device=device),
    )


def _audio_task_basis_geometry_layout(
    config: AudioChirpletConfig,
    compilation: _AudioCompleteFrameCompilation,
    *,
    sample_rate: int,
    descriptor_width: int,
) -> TaskBasisGeometryLayout:
    match (config.window_law, config.boundary_law, config.support_rms_law, config.chirp_rate_assignment_law):
        case (
            "rectangular_v1" | "sqrt_hann_periodic_v1",
            "zero_extension_v1",
            str() as rms_law,
            str() as assignment_law,
        ) if (
            rms_law == _CHIRPLET_SUPPORT_RMS_LAW
            and assignment_law == _CHIRPLET_RATE_ASSIGNMENT_LAW
        ):
            pass
        case unsupported:
            raise TypeError(f"unsupported complete chirplet-frame functional {unsupported!r}")
    structure = compilation.analysis.structure
    sample_counts = structure.geometry.domain_extents[:, 0]
    dev = structure.geometry.domain_extents.device
    schedule, axis_digit_counts = _audio_axis_schedule(structure.root_time_extent, structure.root_epoch_samples, dev)
    return packed_task_basis_geometry_layout(
        temporal_axis_counts=torch.ones(sample_counts.shape[0], dtype=torch.int64, device=dev),
        axis_geometry=_axis_geometry(
            sample_counts, sample_rate, structure.root_epoch_samples, structure.common_time_quantum,
            structure.root_time_extent, axis_digit_counts,
        ),
        schedules=(schedule,) * sample_counts.shape[0],
        source_geometry=_source_geometry(
            sample_counts, structure.assignment_phases, sample_rate, structure.root_epoch_samples,
            structure.common_time_quantum, compilation.analysis.window_supports,
            config.chirp_rates_hz_per_second, dev,
        ),
        descriptor_width=descriptor_width,
    )


def compile_audio_compact_frame_document_layout(
    config: AudioChirpletConfig,
    compilation: _AudioCompleteFrameCompilation,
    *,
    sample_rate: int,
    descriptor_width: int,
) -> CompactFiniteProductLayout:
    """Retain audio emission spans without complete coefficient lowering."""

    from .header import compile_compact_finite_product_emission_layout

    return compile_compact_finite_product_emission_layout(
        compilation.compact,
        _audio_task_basis_geometry_layout(config, compilation, sample_rate=sample_rate, descriptor_width=descriptor_width),
        compilation.analysis.structure.runtime_scalar_counts,
    )


# --- Canonical-dual synthesis ---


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

    from .finite_product_chirplet import PyramidInverse, PyramidInverseBlock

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
    expected_boundary = (
        ZERO_EXTENSION_BOUNDARY_IDENTIFIER,
        PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER,
        SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER,
    )

    for doc in range(functional.sample_counts.shape[0]):
        doc_slot_begin = slot_count
        boundary_key = (
            int(cpu.time_boundary_identifiers[doc]),
            int(cpu.frequency_boundary_identifiers[doc]),
            int(cpu.chirp_rate_assignment_law_identifiers[doc]),
        )
        if boundary_key != expected_boundary:
            raise TypeError(f"unsupported recovered chirplet boundary {boundary_key!r}")
        r0, r1 = int(cpu.chirp_rate_document_offsets[doc]), int(cpu.chirp_rate_document_offsets[doc + 1])
        rate_count = r1 - r0
        rate_values = torch.zeros(rate_count, dtype=torch.float32, device=device).scatter(
            0, functional.chirp_rate_ordinals[r0:r1], functional.chirp_rates_q16[r0:r1].to(torch.float32) / float(_CHIRP_RATE_Q16_SCALE),
        )
        root_epoch = int(cpu.root_epoch_samples[doc])
        quantum = int(cpu.common_time_quantum_samples[doc])
        axis_widths = _audio_axis_widths(
            root_epoch,
            audio_chirplet_root_time_extent(root_epoch, quantum),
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

    from .finite_product_chirplet import _complex_coefficient_rows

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

    from .finite_product_chirplet import invert_pyramids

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


# --- Codec-rate authority and lower-rate audio conditioning ---


class OpusDonorConfig(NamedTuple):
    packet_manifest_blob: str
    packet_blob: str
    donor_discovery: DatasetDiscoveryConfig
    duration_classes_seconds: tuple[int, ...]
    configured_bitrates: tuple[int, ...]
    sampling_seed: int
    decoder_timeout_seconds: float


class AudioRatePopulation(NamedTuple):
    media: AudioMediaPopulation
    donor: AudioOpusDonorPopulation
    config: OpusDonorConfig


class AudioRateSelection(NamedTuple):
    """One source-owned schedule selected from the immutable donor catalog."""

    media: AudioMediaPopulation
    donor_source: AudioOpusDonorSourceSelection


def audio_chirplet_rate_authority_from_source_configuration(
    values: Mapping[str, object],
) -> OpusDonorConfig:
    """Select an actual codec donor only through the explicit source case."""

    match values:
        case {
            "case": str() as source_case,
            "rate_authority": {
                "case": "opus_packet_reanalysis_v1",
                "packet_manifest_blob": str() as packet_manifest_blob,
                "packet_blob": str() as packet_blob,
                "donor_discovery": Mapping() as donor_discovery,
                "duration_classes_seconds": list() as duration_classes,
                "configured_bitrates_bits_per_second": list() as bitrates,
                "sampling_seed": sampling_seed_value,
                "decoder_timeout_seconds": decoder_timeout_seconds_value,
                **remaining_rate_authority,
            },
        } if source_case == _CHIRPLET_RATE_AUTHORITY_CASE:
            match tuple(remaining_rate_authority):
                case ():
                    configured_bitrates = tuple(
                        literal_integer(value, "configured Opus bitrate")
                        for value in bitrates
                    )
                    if (
                        not configured_bitrates
                        or configured_bitrates[0] <= 0
                        or any(
                            right <= left
                            for left, right in zip(
                                configured_bitrates,
                                configured_bitrates[1:],
                            )
                        )
                    ):
                        raise TypeError(
                            "configured Opus bitrates must be positive and "
                            "strictly increasing"
                        )
                    return OpusDonorConfig(
                        packet_manifest_blob,
                        packet_blob,
                        dataset_discovery_config_from_mapping(donor_discovery),
                        tuple(
                            literal_integer(value, "Opus duration class")
                            for value in duration_classes
                        ),
                        configured_bitrates,
                        literal_integer(sampling_seed_value, "Opus sampling seed"),
                        literal_real(
                            decoder_timeout_seconds_value,
                            "Opus decoder timeout",
                        ),
                    )
                case unsupported:
                    raise TypeError(
                        "unsupported audio codec rate authority operands "
                        f"{unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                f"unconfigured audio codec rate authority {unsupported!r}"
            )


def open_audio_chirplet_rate_authority(
    media: AudioMediaPopulation,
    donor_dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> AudioRatePopulation:
    """Open PCM and the source-owned immutable donor interval catalog."""

    config = audio_chirplet_rate_authority_from_source_configuration(
        source_configuration
    )
    donor = open_audio_opus_donor_population(
        donor_dataset_configuration,
        media,
        manifest_blob=config.packet_manifest_blob,
        packet_blob=config.packet_blob,
        discovery_configuration=config.donor_discovery,
        decoder_timeout_seconds=config.decoder_timeout_seconds,
    )
    return AudioRatePopulation(media, donor, config)


def select_audio_chirplet_rate_authority(
    population: AudioRatePopulation,
    sample_ids: Sequence[int] | torch.Tensor,
) -> AudioRateSelection:
    """Select source intervals from the source-owned donor interval catalog."""

    config = population.config
    donor_source = select_audio_opus_source_schedule(
        population.donor,
        sample_ids,
        duration_classes_seconds=config.duration_classes_seconds,
        sampling_seed=config.sampling_seed,
    )
    return AudioRateSelection(population.media, donor_source)


def sample_audio_chirplet_source_clips(
    selected: AudioRateSelection,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Stream original PCM from one already-selected source interval."""

    return pack_audio_clips(
        selected.media,
        selected.donor_source.schedule,
        device=device,
    )


def _analyze_clip_rows(
    clips: PackedSampledFields,
    sample_rate: int,
    compact: FiniteProductStructure,
    request: AudioPCMRequest,
    source_positions: torch.Tensor,
    source_request_positions: torch.Tensor,
) -> torch.Tensor:
    return analyze_audio_rows(
        (clips.values.index_select(0, source_positions), source_request_positions),
        sample_rate,
        compact,
        request,
    )


def _cover_widths(
    layout: CompactFiniteProductLayout,
    documents: torch.Tensor,
) -> torch.Tensor:
    return layout.runtime_scalar_counts.index_select(0, documents)


def _audio_rate_interval(
    selected: AudioRateSelection,
    interval: tuple[int, int],
) -> AudioRateSelection:
    """Project one bounded document interval without transcribing its schedule."""

    begin, limit = interval
    span = slice(begin, limit)
    source = selected.donor_source
    return selected._replace(
        donor_source=source._replace(
            schedule=source.schedule._make(
                value[span] for value in source.schedule
            ),
            tile_identities=source.tile_identities[span],
        )
    )


def _opus_prior_document_byte_counts(
    population: AudioRatePopulation,
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
) -> torch.Tensor:
    """Bound the larger of donor decode and coefficient-analysis residency."""

    selected = planned.source_authority
    donor = select_audio_opus_donor_tiles(
        population.donor,
        selected.donor_source,
        configured_bitrates=population.config.configured_bitrates,
    )
    document_count = selected.donor_source.schedule.sample_ids.shape[0]
    bitrate_count = len(population.config.configured_bitrates)
    container_bytes = torch.tensor(
        tuple(
            population.donor.manifest.tiles[int(position)].container_byte_length
            for position in donor.record_positions
        ),
        dtype=torch.int64,
        device=planned.acquisition_byte_counts.device,
    ).reshape(bitrate_count, document_count).max(0).values
    sampled_field_bytes = sampled_field_document_byte_counts(
        planned.field_geometry,
        torch.float32,
    )
    donor_source_peak = torch.maximum(
        2 * container_bytes + 3 * sampled_field_bytes,
        container_bytes + 3 * sampled_field_bytes,
    )
    retained_reference_results = (
        planned.task_basis.coefficient_layout.document_row_offsets.diff()
        * planned.task_basis.coefficient_layout.runtime_scalar_counts
        * torch.float32.itemsize
    )
    return torch.maximum(
        2 * sampled_field_bytes + donor_source_peak,
        2 * sampled_field_bytes + retained_reference_results + planned.acquisition_byte_counts,
    )


def audio_chirplet_prior(
    population: AudioRatePopulation,
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
    *,
    device: torch.device | str,
    maximum_rows_per_cover: int,
    value_acquisition_byte_capacity: int,
) -> torch.Tensor:
    """Stream an immutable Opus telescope to one complete-row PDF operand."""

    compact_layout = planned.task_basis.coefficient_layout
    compact = planned.task_basis.analysis_plan
    selected = planned.source_authority
    donor_population = population.donor
    document_count = compact_layout.document_row_offsets.shape[0] - 1
    row_count = compact_layout.row_index.row_count
    target_device = compact_layout.document_row_offsets.device
    row_documents = packed_owner_ids(compact_layout.document_row_offsets)
    bitrate_count = len(population.config.configured_bitrates)
    rate_coordinates = torch.tensor(
        population.config.configured_bitrates,
        dtype=torch.int64,
        device=target_device,
    )[:, None].expand(bitrate_count, document_count)
    fold = open_rate_distortion_fold(
        row_count,
        rate_coordinates,
    )
    route = row_routes(
        byte_partitions(
            (_opus_prior_document_byte_counts(population, planned),),
            value_acquisition_byte_capacity,
            target_device,
        ),
        (compact_layout.document_row_offsets,),
    )[0]
    for document_begin, document_limit in route.partition.document_intervals:
        row_begin = route.row_offsets[document_begin]
        row_limit = route.row_offsets[document_limit]
        interval_source = _audio_rate_interval(
            selected,
            (document_begin, document_limit),
        )
        selection = select_audio_opus_donor_tiles(
            donor_population,
            interval_source.donor_source,
            configured_bitrates=population.config.configured_bitrates,
        )
        reference = sample_audio_chirplet_source_clips(
            interval_source,
            device=device,
        )
        document_source_starts = torch.zeros(
            document_count,
            dtype=torch.int64,
            device=target_device,
        )
        document_source_starts[document_begin:document_limit] = (
            reference.samples.geometry.document_offsets[:-1]
        )
        for rate_position in range(bitrate_count):
            reconstruction = decode_audio_opus_donor_selection(
                donor_population,
                audio_opus_donor_rate_selection(selection, rate_position),
                device=device,
            )
            for begin in range(row_begin, row_limit, maximum_rows_per_cover):
                limit = min(begin + maximum_rows_per_cover, row_limit)
                positions = torch.arange(
                    begin,
                    limit,
                    dtype=torch.int64,
                    device=target_device,
                )
                document_positions = row_documents[begin:limit]
                request = compile_audio_pcm_request(
                    compact,
                    compact_layout,
                    document_source_starts,
                    positions,
                )
                source_positions, source_request_positions = torch.unique(
                    request.source_sample_positions,
                    sorted=True,
                    return_inverse=True,
                )
                reference_values = _analyze_clip_rows(
                    reference.samples,
                    reference.sample_rate,
                    compact,
                    request,
                    source_positions,
                    source_request_positions,
                )
                widths = _cover_widths(
                    compact_layout,
                    document_positions,
                )
                match rate_position:
                    case 0:
                        set_reference_(
                            fold,
                            positions,
                            reference_values,
                            widths,
                        )
                    case _:
                        pass
                reconstruction_values = _analyze_clip_rows(
                    reconstruction.samples,
                    reconstruction.sample_rate,
                    compact,
                    request,
                    source_positions,
                    source_request_positions,
                )
                accumulate_rate_(
                    fold,
                    rate_position,
                    positions,
                    document_positions,
                    reference_values,
                    reconstruction_values,
                    widths,
                )
                del (
                    positions,
                    document_positions,
                    request,
                    source_positions,
                    source_request_positions,
                    reference_values,
                    reconstruction_values,
                    widths,
                )
            del reconstruction
        del (
            interval_source,
            selection,
            reference,
            document_source_starts,
        )

    return rate_distortion_pdf(
        fold,
        row_documents,
        document_count,
    )


# --- Autoencoding source boundary ---


def audio_chirplet_coefficient_row_boundary(
    rows: PackedBasisRowLayout,
) -> PackedCoefficientRowBoundary:
    """Declare audio window-family population bands on the shared row path."""

    window_families = rows.addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN].to(
        torch.int64
    )
    return PackedCoefficientRowBoundary(
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=torch.zeros_like(window_families),
            resolution_band_ids=window_families,
        ),
        scale_covariant_factors=torch.ones_like(
            window_families,
            dtype=torch.float64,
        ),
    )


def open_audio_chirplet_source(
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
):
    """Open the configured content-addressed audio population."""

    match (source_configuration, dataset_configuration):
        case (
            {"case": str() as source_case},
            {
                "case": "audio_chirplet_rate_authority_datasets_v1",
                "media": Mapping() as media_dataset,
                "donor": Mapping() as donor_dataset,
            },
        ) if source_case == _CHIRPLET_RATE_AUTHORITY_CASE:
            return open_audio_chirplet_rate_authority(
                load_audio_media_population(
                    media_dataset,
                    source_configuration,
                ),
                donor_dataset,
                source_configuration,
            )
        case values:
            raise TypeError(f"unsupported audio source configuration {values!r}")


def _audio_source_evaluation_byte_counts(
    field_geometry: PackedSampledFieldGeometry,
    coefficient_layout: CompactFiniteProductLayout,
    analysis: AudioWindowAnalysis,
    common: FiniteProductBytePhases,
) -> tuple[torch.Tensor, ...]:
    """Compose actual audio compiler, read, FFT, and pyramid byte phases."""

    sampled_rows = field_geometry.document_offsets.diff()
    runtime_scalar_counts = field_geometry.runtime_scalar_counts.to(torch.int64)
    coefficient_rows = coefficient_layout.document_row_offsets.diff()
    document_count = sampled_rows.shape[0]
    requested_window_samples = sampled_rows.new_zeros(document_count)
    maximum_family_window_samples = sampled_rows.new_zeros(document_count)
    window_counts = sampled_rows.new_zeros(document_count)
    maximum_family_window_counts = sampled_rows.new_zeros(document_count)
    for support in analysis.window_supports:
        window_documents = support.window_documents.to(
            dtype=torch.int64,
            device=sampled_rows.device,
        )
        family_window_counts = sampled_rows.new_zeros(document_count).index_add_(
            0, window_documents, torch.ones_like(window_documents)
        )
        window_counts += family_window_counts
        maximum_family_window_counts = torch.maximum(
            maximum_family_window_counts, family_window_counts
        )
        family_window_samples = sampled_rows.new_zeros(document_count).index_add_(
            0, window_documents, torch.full_like(window_documents, support.length)
        )
        requested_window_samples += family_window_samples
        maximum_family_window_samples = torch.maximum(
            maximum_family_window_samples, family_window_samples
        )
    maximum_family_pcm_scalars = maximum_family_window_samples * runtime_scalar_counts
    complete_pcm_scalars = sampled_rows * runtime_scalar_counts
    base_retained = common.retained_value_request + sum_byte_terms(
        sampled_rows,
        (
            (requested_window_samples, torch.int64, 2),
            (coefficient_rows, torch.int64, 3),
            (window_counts, torch.int64),
        ),
    )
    request_compiler_peak = base_retained + sum_byte_terms(
        sampled_rows,
        (
            (coefficient_rows, torch.int64, 18),
            (coefficient_rows, torch.bool),
            (maximum_family_window_samples, torch.int64, 3),
            (maximum_family_window_samples, torch.bool),
            (maximum_family_window_counts, torch.int64),
            (requested_window_samples, torch.int64),
        ),
    )
    dataset_read_peak = base_retained + sum_byte_terms(
        sampled_rows,
        (
            (sampled_rows, torch.int64, 10),
            (sampled_rows, torch.bool),
            (complete_pcm_scalars, torch.float32, 2),
            (requested_window_samples, torch.int64, 3),
        ),
    )
    fft_peak = base_retained + sum_byte_terms(
        sampled_rows,
        (
            (sampled_rows, torch.int64),
            (complete_pcm_scalars, torch.float32),
            (requested_window_samples, torch.int64),
            (maximum_family_pcm_scalars, torch.float32),
            (maximum_family_pcm_scalars, torch.complex64, 3),
            (maximum_family_window_samples, torch.float32, 3),
            (maximum_family_window_counts, torch.int64),
            (maximum_family_window_counts, torch.float32),
            (maximum_family_window_samples, torch.complex64),
            (coefficient_rows * runtime_scalar_counts, torch.complex64),
        ),
    )
    pyramid_peak = (
        base_retained
        + common.pyramid_execution
        + sum_byte_terms(
            sampled_rows,
            (
                (sampled_rows, torch.int64),
                (complete_pcm_scalars, torch.float32),
                (requested_window_samples, torch.int64),
            ),
        )
    )
    return request_compiler_peak, dataset_read_peak, fft_peak, pyramid_peak


def plan_audio_chirplet_source(
    population,
    chirplet: AudioChirpletConfig,
    descriptor_width: int,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
) -> FiniteProductSourcePlan[
    AudioRateSelection,
    FiniteProductStructure,
]:
    """Compile immutable coefficient geometry without reading source PCM."""

    from .header import (
        FiniteProductPlan,
        FiniteProductSourcePlan,
        finite_product_acquisition_byte_counts,
        finite_product_byte_phases,
    )

    match source_configuration, population:
        case (
            {"case": str() as source_case},
            AudioRatePopulation() as authority,
        ) if source_case == _CHIRPLET_RATE_AUTHORITY_CASE:
            selected = select_audio_chirplet_rate_authority(
                authority,
                sample_ids,
            )
        case values:
            raise TypeError(f"unsupported audio rate preparation {values!r}")
    schedule = selected.donor_source.schedule
    compilation = compile_audio_frame(
        audio_clip_schedule_geometry(
            selected.media,
            schedule,
            device="cpu",
        ),
        schedule.sample_ids,
        chirplet,
        layout_template_cache,
        device=device,
    )
    layout_operands = {
        "sample_rate": selected.media.sample_rate,
        "descriptor_width": descriptor_width,
    }
    coefficient_layout = compile_audio_compact_frame_document_layout(
        chirplet, compilation, **layout_operands
    )
    byte_phases = finite_product_byte_phases(
        compilation.analysis.structure.geometry,
        coefficient_layout,
    )
    return FiniteProductSourcePlan(
        source_authority=selected,
        field_geometry=compilation.analysis.structure.geometry,
        task_basis=FiniteProductPlan(
            analysis_plan=compilation.compact,
            coefficient_layout=coefficient_layout,
        ),
        source_identities=selected.donor_source.schedule.sample_ids.to(
            device=device
        ),
        value_scalar_capacity=selected.media.channel_count * 2,
        acquisition_byte_counts=finite_product_acquisition_byte_counts(
            byte_phases.value_compiler,
            *_audio_source_evaluation_byte_counts(
                compilation.analysis.structure.geometry,
                coefficient_layout,
                compilation.analysis,
                byte_phases,
            ),
        ),
    )


def materialize_audio_source_rows(
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
    complete_row_storage_positions: torch.Tensor,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Compile, read, and analyze the selected source rows."""

    requested = compile_audio_pcm_request(
        planned.task_basis.analysis_plan,
        planned.task_basis.coefficient_layout,
        planned.source_authority.donor_source.schedule.corpus_start_samples,
        complete_row_storage_positions,
    )
    source = read_dataset_position_rows(
        planned.source_authority.media.dataset,
        planned.source_authority.media.corpus_blob,
        requested.source_sample_positions,
        row_scalar_count=planned.source_authority.media.channel_count,
        scalar_dtype=torch.float32,
        device=device,
    )
    return analyze_audio_rows(
        source,
        planned.source_authority.media.sample_rate,
        planned.task_basis.analysis_plan,
        requested,
    )


def materialize_audio_clip_rows(
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
    complete_row_storage_positions: torch.Tensor,
    clips: PackedSampledFields,
) -> torch.Tensor:
    """Analyze requested rows from the evaluation-retained PCM target."""

    requested = compile_audio_pcm_request(
        planned.task_basis.analysis_plan,
        planned.task_basis.coefficient_layout,
        clips.geometry.document_offsets[:-1],
        complete_row_storage_positions,
    )
    source_positions, source_request_positions = torch.unique(
        requested.source_sample_positions,
        sorted=True,
        return_inverse=True,
    )
    return _analyze_clip_rows(
        clips,
        planned.source_authority.media.sample_rate,
        planned.task_basis.analysis_plan,
        requested,
        source_positions,
        source_request_positions,
    )


__all__ = [
    "AudioChirpletConfig",
    "AudioChirpletSynthesisAccumulator",
    "AudioPCMRequest",
    "AudioRatePopulation",
    "AudioRateSelection",
    "CHIRPLET_BOUNDARY_RECORD",
    "CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD",
    "CHIRPLET_RATE_ASSIGNMENT_RECORD",
    "CHIRPLET_RATE_RECORD",
    "CHIRPLET_WINDOW_FAMILY_RECORD",
    "OpusDonorConfig",
    "PackedAudioChirpletSynthesis",
    "RECTANGULAR_WINDOW_IDENTIFIER",
    "RecoveredAudioChirpletFunctional",
    "SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD",
    "SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER",
    "WINDOW_FAMILY_ADDRESS_COLUMN",
    "accumulate_audio_chirplet_synthesis_span_",
    "allocate_audio_chirplet_synthesis_accumulator",
    "analyze_audio_rows",
    "audio_chirplet_assigned_rate_indices",
    "audio_chirplet_coefficient_row_boundary",
    "audio_chirplet_config_from_mapping",
    "audio_chirplet_demodulations",
    "audio_chirplet_prior",
    "audio_chirplet_rate_authority_from_source_configuration",
    "audio_chirplet_root_time_extent",
    "audio_chirplet_window_values",
    "audio_window_pyramid_keys",
    "audio_window_sample_positions",
    "compile_audio_chirplet_window_support",
    "compile_audio_compact_frame_document_layout",
    "compile_audio_frame",
    "compile_audio_pcm_request",
    "compile_audio_window_plan",
    "finalize_audio_chirplet_synthesis_accumulator",
    "materialize_audio_clip_rows",
    "materialize_audio_source_rows",
    "open_audio_chirplet_rate_authority",
    "open_audio_chirplet_source",
    "plan_audio_chirplet_source",
    "recovered_audio_chirplet_functional",
    "sample_audio_chirplet_source_clips",
    "select_audio_chirplet_rate_authority",
]
