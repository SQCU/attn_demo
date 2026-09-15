"""Source-assigned multi-window chirplet analysis over ragged audio."""

from __future__ import annotations

from functools import reduce
import math
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from .audio_chirplet_types import (
    AudioChirpletConfig,
    CHIRPLET_BOUNDARY_RECORD,
    CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD,
    CHIRPLET_RATE_ASSIGNMENT_RECORD,
    CHIRPLET_RATE_RECORD,
    CHIRPLET_WINDOW_FAMILY_RECORD,
    RECTANGULAR_WINDOW_IDENTIFIER,
    SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER,
    SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
    audio_chirplet_demodulations,
    audio_chirplet_window_values,
)
from .audio_chirplet_frame import (
    AudioWindowPlan,
    AudioWindowSupport,
    audio_chirplet_root_time_extent,
    audio_window_pyramid_keys,
    audio_window_sample_positions,
    compile_audio_chirplet_window_support,
    compile_audio_window_plan,
)
from .header import (
    FiniteProductStructure,
    FiniteProductEmission,
    FiniteProductValuePlan,
    AffineGeneratorRun,
    PackedCausalRootSpans,
    PackedGeometryPayloadRows,
    CompactFiniteProductLayout,
    PackedSampledFieldGeometry,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisDocumentLayoutTemplateKey,
    TaskBasisGeometryLayout,
    compile_finite_product_value_plan,
    compile_compact_finite_product_emission_layout,
    dyadic_product_schedule,
    evaluate_finite_product_value_plan,
    exclusive_prefix_offsets,
    mix_uint64,
    product_to,
    refinement_schedule_event_rows,
    stacked_axis_records,
    unsigned_remainder,
    unrank_finite_product_rows,
)


ZERO_EXTENSION_BOUNDARY_IDENTIFIER = 1
PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER = 2
SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER = 1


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
    """Source-owned window operands retained after shared row lowering.

    Overlapping variable-length support, hop, window law, and PCM alignment
    define audio acquisition.  This product owns no coefficient layout,
    serialization, selection, or model operand; those live in the shared
    finite-product task-basis relation.
    """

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
    """Packed immutable-corpus positions for one finite-product row request.

    This product ends at PCM acquisition: it maps requested shared rows to the
    exact overlapping source windows needed for their FFT values.  It is not a
    second coefficient request or layout authority.
    """

    source_sample_positions: torch.Tensor
    windows: tuple[_PCMWindows, ...]
    coefficient_values: FiniteProductValuePlan


def _pack_audio_run_axes(axes: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Pack one ragged affine axis once at source-plan construction."""

    return pad_sequence(axes, batch_first=True, padding_value=0)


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

    gathered = source_values.new_zeros(
        window_positions.shape[0] * support.length,
        source_values.shape[1],
    )
    gathered.index_copy_(
        0,
        window_live_positions,
        source_values.index_select(0, source_value_positions),
    )
    gathered = gathered.view(
        window_positions.shape[0],
        support.length,
        source_values.shape[1],
    )
    window_values = audio_chirplet_window_values(
        support.length,
        support.window_law_identifier,
        device=source_values.device,
    )
    demodulations = audio_chirplet_demodulations(
        support.length,
        configured_rates.index_select(
            0,
            support.assigned_rate_indices.index_select(
                0,
                window_positions,
            ),
        ),
        sample_rate,
        device=source_values.device,
    )
    return torch.fft.fft(
        gathered.to(torch.complex64)
        * window_values[None, :, None]
        * demodulations[:, :, None],
        dim=1,
        norm="ortho",
    )


def audio_chirplet_rate_assignment_phases(
    sample_ids: torch.Tensor,
    rate_count: int,
) -> torch.Tensor:
    """Derive each document's unsigned rate-population phase."""

    return unsigned_remainder(
        mix_uint64(sample_ids),
        torch.full_like(sample_ids, rate_count),
    )


def _frame_lattice(config: AudioChirpletConfig) -> tuple[int, int, int]:
    root_epoch_samples = max(config.window_lengths)
    common_time_quantum = reduce(
        math.gcd,
        config.window_lengths + config.hop_lengths,
    )
    root_time_extent = audio_chirplet_root_time_extent(
        root_epoch_samples,
        common_time_quantum,
    )
    return root_epoch_samples, common_time_quantum, root_time_extent


def _compile_complete_frame_structure(
    geometry: PackedSampledFieldGeometry,
    assignment_phases: torch.Tensor,
    config: AudioChirpletConfig,
) -> _AudioCompleteFrameStructure:
    """Compile frame-wide operands without reading PCM."""

    root_epoch_samples, common_time_quantum, root_time_extent = _frame_lattice(
        config
    )
    return _AudioCompleteFrameStructure(
        geometry=geometry,
        runtime_scalar_counts=(
            geometry.runtime_scalar_counts.to(torch.int64) * 2
        ),
        assignment_phases=assignment_phases,
        root_epoch_samples=root_epoch_samples,
        common_time_quantum=common_time_quantum,
        root_time_extent=root_time_extent,
    )


def _audio_window_template_key(
    sample_count: int,
    config: AudioChirpletConfig,
) -> TaskBasisDocumentLayoutTemplateKey:
    """Name one audio window declaration without an identity projection."""

    return TaskBasisDocumentLayoutTemplateKey(
        geometry=(
            SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
            sample_count,
            len(config.window_lengths),
            *config.window_lengths,
            *config.hop_lengths,
        ),
        refinement=(
            SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER,
            len(config.chirp_rates_hz_per_second),
        ),
        boundary=(
            _window_law_identifier(config.window_law),
            *tuple(
                _first_window_start(length, config.window_law)
                for length in config.window_lengths
            ),
        ),
        device=torch.device("cpu"),
    )


def _affine_runs(
    plan: AudioWindowPlan,
    pyramid_keys: tuple[tuple[object, ...], ...],
) -> tuple[int, ...]:
    """Assign maximal affine block runs from immutable CPU coordinates."""

    block_positions = tuple(
        tuple(int(value) for value in block.coefficient_positions)
        for block in plan.blocks
    )
    positions = [-1] * len(plan.blocks)
    run_position = 0
    block_position = 0
    while block_position < len(plan.blocks):
        positions[block_position] = run_position
        run_limit = block_position + 1
        if run_limit < len(plan.blocks):
            block = plan.blocks[block_position]
            candidate = plan.blocks[run_limit]
            if (
                candidate.rate_ordinal == block.rate_ordinal
                and pyramid_keys[run_limit] == pyramid_keys[block_position]
                and candidate.root_epoch > block.root_epoch
            ):
                epoch_stride = candidate.root_epoch - block.root_epoch
                position_steps = tuple(
                    right_value - left_value
                    for left_value, right_value in zip(
                        block_positions[block_position],
                        block_positions[run_limit],
                        strict=True,
                    )
                )
                positions[run_limit] = run_position
                run_limit += 1
                while run_limit < len(plan.blocks):
                    candidate = plan.blocks[run_limit]
                    if (
                        candidate.rate_ordinal != block.rate_ordinal
                        or pyramid_keys[run_limit] != pyramid_keys[block_position]
                        or candidate.root_epoch
                        != block.root_epoch
                        + (run_limit - block_position) * epoch_stride
                        or block_positions[run_limit]
                        != tuple(
                            base_value
                            + (run_limit - block_position) * step_value
                            for base_value, step_value in zip(
                                block_positions[block_position],
                                position_steps,
                                strict=True,
                            )
                        )
                    ):
                        break
                    positions[run_limit] = run_position
                    run_limit += 1
        block_position = run_limit
        run_position += 1
    return tuple(positions)


def _audio_block_order(plan, pyramid_keys, phase, rate_count) -> tuple[int, ...]:
    """Place equal affine templates together before run compression.

    This orders source storage, not the neural sequence. Root epochs and
    coefficient coordinates still feed the shared causal ordering reduction.
    """

    return tuple(sorted(range(len(plan.blocks)), key=lambda position: (
        (plan.blocks[position].rate_ordinal + phase) % rate_count,
        pyramid_keys[position],
        plan.blocks[position].root_epoch,
    )))


def _compile_audio_window_template(
    sample_count: int,
    config: AudioChirpletConfig,
) -> _AudioWindowTemplate:
    """Compile every window family once on CPU for one declared shape."""

    root_epoch_samples, common_time_quantum, root_time_extent = _frame_lattice(
        config
    )
    geometry = PackedSampledFieldGeometry(
        document_offsets=torch.tensor(
            (0, sample_count), dtype=torch.int64
        ),
        domain_extents=torch.tensor(
            ((sample_count,),), dtype=torch.int64
        ),
        runtime_scalar_counts=torch.tensor(
            (1,), dtype=torch.int64
        ),
    )
    plans = tuple(
        compile_audio_window_plan(
            support,
            rate_count=len(config.chirp_rates_hz_per_second),
            root_epoch_samples=root_epoch_samples,
            common_time_quantum=common_time_quantum,
        )
        for window_family, (length, hop) in enumerate(
            zip(config.window_lengths, config.hop_lengths, strict=True)
        )
        for support in (
            compile_audio_chirplet_window_support(
                geometry,
                torch.zeros(1, dtype=torch.int64),
                window_family=window_family,
                length=length,
                hop=hop,
                first_window_start=_first_window_start(
                    length,
                    config.window_law,
                ),
                window_law_identifier=_window_law_identifier(
                    config.window_law,
                ),
                rate_count=len(config.chirp_rates_hz_per_second),
                root_epoch_samples=root_epoch_samples,
                common_time_quantum=common_time_quantum,
            ),
        )
    )
    axis_widths = (
        max(root_time_extent - 1, 0).bit_length(),
        max(root_epoch_samples - 1, 0).bit_length(),
    )
    pyramid_keys = tuple(
        audio_window_pyramid_keys(plan, axis_widths, root_epoch_samples)
        for plan in plans
    )
    orders = tuple(
        _audio_block_order(plan, keys, 0, len(config.chirp_rates_hz_per_second))
        for plan, keys in zip(plans, pyramid_keys, strict=True)
    )
    plans = tuple(
        plan._replace(blocks=tuple(plan.blocks[position] for position in order))
        for plan, order in zip(plans, orders, strict=True)
    )
    pyramid_keys = tuple(
        tuple(keys[position] for position in order)
        for keys, order in zip(pyramid_keys, orders, strict=True)
    )
    return _AudioWindowTemplate(
        plans=plans,
        window_counts=tuple(
            (sample_count - first_window_start + hop - 1) // hop
            for length, hop in zip(
                config.window_lengths,
                config.hop_lengths,
                strict=True,
            )
            for first_window_start in (
                _first_window_start(length, config.window_law),
            )
        ),
        pyramid_keys=pyramid_keys,
        affine_run_positions=tuple(
            _affine_runs(plan, keys)
            for plan, keys in zip(plans, pyramid_keys, strict=True)
        ),
    )


def _pack_audio_window_plans(
    selections: tuple[tuple[_AudioWindowTemplate, int], ...],
    rate_count: int,
) -> _PackedWindows:
    """Bind phases and pack selected CPU window relations exactly once."""

    if not selections:
        raise ValueError("at least one audio window template is required")
    family_count = len(selections[0][0].plans)
    packed_plans = []
    packed_pyramid_positions = []
    packed_run_positions = []
    pyramid_templates: dict[
        tuple[object, ...],
        tuple[int, object],
    ] = {}
    next_affine_run_position = 0
    for family_position in range(family_count):
        plans = tuple(
            template.plans[family_position] for template, _phase in selections
        )
        supports = tuple(plan.support for plan in plans)
        window_counts = tuple(
            template.window_counts[family_position]
            for template, _phase in selections
        )
        device = supports[0].window_ordinals.device
        window_count_tensor = torch.tensor(
            window_counts, dtype=torch.int64, device=device
        )
        window_bases = []
        window_cursor = 0
        for count in window_counts:
            window_bases.append(window_cursor)
            window_cursor += count
        support = supports[0]._replace(
            window_offsets=exclusive_prefix_offsets(window_count_tensor),
            window_documents=torch.arange(
                len(selections), dtype=torch.int64, device=device
            ).repeat_interleave(
                window_count_tensor,
                output_size=window_cursor,
            ),
            window_ordinals=torch.cat(
                tuple(item.window_ordinals for item in supports)
            ),
            root_epochs=torch.cat(
                tuple(item.root_epochs for item in supports)
            ),
            time_coordinates=torch.cat(
                tuple(item.time_coordinates for item in supports)
            ),
            assigned_rate_indices=torch.cat(
                tuple(
                    torch.remainder(
                        item.assigned_rate_indices + phase,
                        rate_count,
                    )
                    for item, (_template, phase) in zip(
                        supports,
                        selections,
                        strict=True,
                    )
                )
            ),
        )
        blocks = []
        pyramid_template_positions = []
        affine_run_positions = []
        block_counts = []
        for plan, window_base, (template, phase) in zip(
            plans,
            window_bases,
            selections,
            strict=True,
        ):
            source_block_positions = _audio_block_order(
                plan, template.pyramid_keys[family_position], phase, rate_count,
            )
            local_run_positions: dict[int, int] = {}
            block_counts.append(len(source_block_positions))
            for source_block_position in source_block_positions:
                block = plan.blocks[source_block_position]
                pyramid_key = template.pyramid_keys[family_position][
                    source_block_position
                ]
                match pyramid_templates.get(pyramid_key):
                    case (pyramid_template_position, pyramid):
                        pass
                    case None:
                        pyramid_template_position = len(pyramid_templates)
                        pyramid = block.pyramid
                        pyramid_templates[pyramid_key] = (
                            pyramid_template_position,
                            pyramid,
                        )
                source_run_position = template.affine_run_positions[
                    family_position
                ][source_block_position]
                match local_run_positions.get(source_run_position):
                    case int() as affine_run_position:
                        pass
                    case None:
                        affine_run_position = next_affine_run_position
                        next_affine_run_position += 1
                        local_run_positions[source_run_position] = (
                            affine_run_position
                        )
                blocks.append(
                    block._replace(
                        rate_ordinal=(block.rate_ordinal + phase) % rate_count,
                        coefficient_positions=(
                            block.coefficient_positions + window_base
                        ),
                        pyramid=pyramid,
                    )
                )
                pyramid_template_positions.append(pyramid_template_position)
                affine_run_positions.append(affine_run_position)
        packed_plans.append(
            AudioWindowPlan(
                support=support,
                blocks=tuple(blocks),
                document_offsets=exclusive_prefix_offsets(
                    torch.tensor(
                        block_counts, dtype=torch.int64, device=device
                    )
                ),
            )
        )
        packed_pyramid_positions.append(tuple(pyramid_template_positions))
        packed_run_positions.append(tuple(affine_run_positions))
    return _PackedWindows(
        plans=tuple(packed_plans),
        pyramid_template_positions=tuple(packed_pyramid_positions),
        affine_run_positions=tuple(packed_run_positions),
    )


def _audio_window_plans(
    declarations: tuple[tuple[int, int], ...],
    config: AudioChirpletConfig,
    template_cache: TaskBasisDocumentLayoutTemplateCache,
) -> _PackedWindows:
    """Resolve each document's immutable windows through the run cache."""

    selections = []
    for sample_count, assignment_phase in declarations:
        key = _audio_window_template_key(
            sample_count,
            config,
        )
        match template_cache.find(key, _AudioWindowTemplate):
            case _AudioWindowTemplate() as template:
                pass
            case None:
                template = template_cache.retain(
                    key,
                    _compile_audio_window_template(
                        sample_count,
                        config,
                    ),
                )
            case unsupported:
                raise TypeError(
                    f"unsupported cached audio window template {unsupported!r}"
                )
        selections.append((template, assignment_phase))
    return _pack_audio_window_plans(
        tuple(selections),
        len(config.chirp_rates_hz_per_second),
    )


def compile_audio_frame(
    geometry: PackedSampledFieldGeometry,
    sample_ids: torch.Tensor,
    config: AudioChirpletConfig,
    template_cache: TaskBasisDocumentLayoutTemplateCache,
    *,
    device: torch.device,
) -> _AudioCompleteFrameCompilation:
    """Pack cached window plans into shared emissions without reading PCM."""

    target_device = torch.device(device)
    geometry = geometry._replace(
        document_offsets=geometry.document_offsets.to(device="cpu"),
        domain_extents=geometry.domain_extents.to(device="cpu"),
        runtime_scalar_counts=geometry.runtime_scalar_counts.to(device="cpu"),
    )
    sample_counts = geometry.domain_extents[:, 0].tolist()
    assignment_phases = audio_chirplet_rate_assignment_phases(
        sample_ids.to(device="cpu"),
        len(config.chirp_rates_hz_per_second),
    )
    declarations = tuple(zip(
        sample_counts,
        assignment_phases.tolist(),
        strict=True,
    ))
    structure = _compile_complete_frame_structure(
        geometry,
        assignment_phases,
        config,
    )
    packed_windows = _audio_window_plans(
        declarations,
        config,
        template_cache,
    )
    window_structures = packed_windows.plans
    placements: list[_AudioBlockPlacement] = []
    document_count = geometry.domain_extents.shape[0]
    selected_schedule = dyadic_product_schedule(
        torch.tensor(
            (structure.root_time_extent, structure.root_epoch_samples),
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        ),
        1,
    )
    axis_digit_counts = torch.bincount(
        selected_schedule.stage_event_axis_ids, minlength=2
    )
    for document in range(document_count):
        document_row_count = 0
        local_block_position = 0
        for window_structure_position, pyramid in enumerate(window_structures):
            window = pyramid.support
            generator_begin = int(
                pyramid.document_offsets[document]
            )
            generator_end = int(
                pyramid.document_offsets[document + 1]
            )
            slot_base = 0
            for window_block_position in range(
                generator_begin,
                generator_end,
            ):
                generator = pyramid.blocks[window_block_position]
                row_count = math.prod(
                    int(value) for value in generator.pyramid.leaf_extents
                )
                placements.append(
                    _AudioBlockPlacement(
                        document=document,
                        source_template_position=window_structure_position,
                        block_position=window_block_position,
                        local_block_position=local_block_position,
                        root_epoch=generator.root_epoch,
                        complete_row_origin=document_row_count,
                        node_address_origin=slot_base,
                        pyramid_template_position=(
                            packed_windows.pyramid_template_positions[
                                window_structure_position
                            ][window_block_position]
                        ),
                        affine_run_position=(
                            packed_windows.affine_run_positions[
                                window_structure_position
                            ][window_block_position]
                        ),
                    )
                )
                slot_base += row_count
                document_row_count += row_count
                local_block_position += 1
    present_root_keys, placement_root_positions = torch.unique(
        torch.tensor(
            tuple(
                (placement.document, placement.root_epoch)
                for placement in placements
            ),
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        ).reshape(-1, 2),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    root_documents = present_root_keys[:, 0]
    root_epochs = present_root_keys[:, 1]
    root_offsets = exclusive_prefix_offsets(
        torch.bincount(root_documents, minlength=document_count)
    )
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=(
            (root_epochs + 1) * structure.root_epoch_samples
        ),
        temporal_precedence_key_offsets=torch.arange(
            root_epochs.shape[0] + 1,
            dtype=torch.int64,
            device=root_epochs.device,
        ),
        source_root_ordinals=root_epochs,
        document_ids=root_documents,
        document_offsets=root_offsets,
    )
    emissions: list[FiniteProductEmission] = []
    document_groups: list[list[AffineGeneratorRun]] = [
        [] for _ in range(document_count)
    ]
    run_source_templates: list[list[int]] = [
        [] for _ in range(document_count)
    ]
    run_window_axes: list[list[torch.Tensor]] = [
        [] for _ in range(document_count)
    ]
    run_window_steps: list[list[torch.Tensor]] = [
        [] for _ in range(document_count)
    ]
    run_frequency_axes: list[list[torch.Tensor]] = [
        [] for _ in range(document_count)
    ]
    run_frequency_steps: list[list[torch.Tensor]] = [
        [] for _ in range(document_count)
    ]
    placement_position = 0
    while placement_position < len(placements):
        placement = placements[placement_position]
        window_structure = window_structures[placement.source_template_position]
        support = window_structure.support
        generator = window_structure.blocks[placement.block_position]
        row_count = math.prod(
            int(value) for value in generator.pyramid.leaf_extents
        )
        root_position = int(placement_root_positions[placement_position])
        repeat_count = 1
        root_stride = 1
        epoch_stride = 1
        source_leaf_steps = tuple(
            torch.zeros_like(axis)
            for axis in (
                generator.coefficient_positions,
                generator.frequency_positions,
            )
        )
        if placement_position + 1 < len(placements):
            next_placement = placements[placement_position + 1]
            next_structure = window_structures[
                next_placement.source_template_position
            ]
            next_generator = next_structure.blocks[
                next_placement.block_position
            ]
            if (
                next_placement.document == placement.document
                and next_placement.source_template_position
                == placement.source_template_position
                and next_placement.affine_run_position
                == placement.affine_run_position
                and next_placement.complete_row_origin
                == placement.complete_row_origin + row_count
                and next_placement.node_address_origin
                == placement.node_address_origin + row_count
                and next_placement.root_epoch > placement.root_epoch
            ):
                epoch_stride = (
                    next_placement.root_epoch - placement.root_epoch
                )
                root_stride = int(
                    placement_root_positions[placement_position + 1]
                    - placement_root_positions[placement_position]
                )
                source_leaf_steps = tuple(
                    right - left
                    for left, right in zip(
                        (
                            generator.coefficient_positions,
                            generator.frequency_positions,
                        ),
                        (
                            next_generator.coefficient_positions,
                            next_generator.frequency_positions,
                        ),
                        strict=True,
                    )
                )
                repeat_count = 2
                while placement_position + repeat_count < len(placements):
                    candidate_placement = placements[
                        placement_position + repeat_count
                    ]
                    if (
                        candidate_placement.document != placement.document
                        or candidate_placement.source_template_position
                        != placement.source_template_position
                        or candidate_placement.affine_run_position
                        != placement.affine_run_position
                    ):
                        break
                    if (
                        candidate_placement.root_epoch
                        != placement.root_epoch + repeat_count * epoch_stride
                        or int(
                            placement_root_positions[
                                placement_position + repeat_count
                            ]
                        )
                        != root_position + repeat_count * root_stride
                        or candidate_placement.complete_row_origin
                        != placement.complete_row_origin + repeat_count * row_count
                        or candidate_placement.node_address_origin
                        != placement.node_address_origin + repeat_count * row_count
                    ):
                        break
                    repeat_count += 1
        emission_begin = len(emissions)
        generator_row_origin = 0
        window_ordinals = support.window_ordinals.index_select(
            0, generator.coefficient_positions
        )
        signed_frequencies = torch.fft.fftfreq(
            support.length,
            d=1.0 / support.length,
            device=geometry.domain_extents.device,
        ).to(torch.int64).index_select(0, generator.frequency_positions)
        for emission in generator.pyramid.emissions:
            node_count = math.prod(
                axis.shape[0] for axis in emission.coordinate_axes
            )
            address_axes = (
                window_ordinals.index_select(
                    0, emission.leaf_position_axes[0]
                ),
                signed_frequencies.index_select(
                    0, emission.leaf_position_axes[1]
                ),
            )
            emissions.append(
                FiniteProductEmission(
                    generator_row_origin=generator_row_origin,
                    node_address_origin=generator_row_origin,
                    stage=emission.stage,
                    axis_digit_counts=axis_digit_counts,
                    coordinate_axes=emission.coordinate_axes,
                    address_axes=address_axes,
                    address_axis_steps=(
                        source_leaf_steps[0].index_select(
                            0, emission.leaf_position_axes[0]
                        ),
                        torch.zeros_like(address_axes[1]),
                    ),
                    node_address=torch.tensor(
                        (
                            support.window_family,
                            0,
                            0,
                            generator.rate_ordinal,
                        ),
                        dtype=torch.int64,
                        device=geometry.domain_extents.device,
                    ),
                    node_ordinal_address_column=-1,
                    coordinate_address_columns=(1, 2),
                    within_node_address_column=0,
                    within_node_address_extents=torch.empty(
                        0,
                        dtype=torch.int64,
                        device=geometry.domain_extents.device,
                    ),
                    within_node_row_count=1,
                )
            )
            generator_row_origin += node_count
        document_groups[placement.document].append(
            AffineGeneratorRun(
                document_position=placement.document,
                generator_origin=placement.local_block_position,
                root_span_origin=root_position,
                repeat_count=repeat_count,
                root_span_stride=root_stride,
                complete_row_origin=placement.complete_row_origin,
                row_count_per_root=generator_row_origin,
                node_address_origin=placement.node_address_origin,
                node_count_per_root=generator_row_origin,
                emission_begin=emission_begin,
                emission_limit=len(emissions),
                pyramid_template_position=(
                    placement.pyramid_template_position
                ),
                pyramid=generator.pyramid,
            )
        )
        run_source_templates[placement.document].append(
            placement.source_template_position
        )
        run_window_axes[placement.document].append(
            generator.coefficient_positions
        )
        run_window_steps[placement.document].append(source_leaf_steps[0])
        run_frequency_axes[placement.document].append(
            generator.frequency_positions
        )
        run_frequency_steps[placement.document].append(source_leaf_steps[1])
        placement_position += repeat_count
    flattened_run_source_templates = tuple(
        position
        for document_positions in run_source_templates
        for position in document_positions
    )
    flattened_run_window_axes = tuple(
        axis for document_axes in run_window_axes for axis in document_axes
    )
    flattened_run_window_steps = tuple(
        axis for document_axes in run_window_steps for axis in document_axes
    )
    flattened_run_frequency_axes = tuple(
        axis for document_axes in run_frequency_axes for axis in document_axes
    )
    flattened_run_frequency_steps = tuple(
        axis for document_axes in run_frequency_steps for axis in document_axes
    )
    analysis = AudioWindowAnalysis(
        structure=structure,
        window_supports=tuple(
            window_structure.support
            for window_structure in window_structures
        ),
        source_runs=_AudioRunProjection(
            source_template_positions=torch.tensor(
                flattened_run_source_templates,
                dtype=torch.int64,
                device=geometry.domain_extents.device,
            ),
            window_axes=_pack_audio_run_axes(flattened_run_window_axes),
            window_steps=_pack_audio_run_axes(flattened_run_window_steps),
            frequency_axes=_pack_audio_run_axes(flattened_run_frequency_axes),
            frequency_steps=_pack_audio_run_axes(
                flattened_run_frequency_steps
            ),
        ),
        configured_rates=torch.tensor(
            config.chirp_rates_hz_per_second,
            dtype=torch.float32,
            device=geometry.domain_extents.device,
        ),
    )
    compilation = _AudioCompleteFrameCompilation(
        analysis=analysis,
        compact=FiniteProductStructure(
            analysis_plan=analysis,
            root_spans=root_spans,
            document_groups=tuple(map(tuple, document_groups)),
            emissions=tuple(emissions),
        ),
    )
    return product_to(compilation, target_device)


def compile_audio_pcm_request(
    compact: FiniteProductStructure,
    coefficient_layout: CompactFiniteProductLayout,
    document_source_sample_starts: torch.Tensor,
    complete_row_storage_positions: torch.Tensor,
) -> AudioPCMRequest:
    """Compile stable complete-row positions into exact source PCM positions.

    Compact positions name the immutable source-row ordinal. Repeated
    positions remain repeated coefficient requests. The returned source
    positions name rows of the supplied PCM relation, either an immutable
    corpus blob or a decoded donor pack; zero-extension positions are absent
    from acquisition.

    The shared finite-product value plan owns active generators, distinct
    pyramid batches, and caller-order coefficient projection. Audio contributes
    only the affine map from those packed generator leaves to source windows and
    PCM samples. No complete coefficient tensor or PCM value is formed.
    """

    match compact.analysis_plan:
        case AudioWindowAnalysis() as plan:
            pass
        case unsupported:
            raise TypeError(f"unsupported audio analysis {unsupported!r}")
    unranked = unrank_finite_product_rows(
        coefficient_layout,
        complete_row_storage_positions,
    )
    value_plan = compile_finite_product_value_plan(
        coefficient_layout.value_index,
        unranked.run_indices,
        unranked.coefficient_values.repeat_positions,
        unranked.coefficient_values.generator_row_positions,
        1,
    )
    request_device = unranked.document_ids.device
    del unranked
    document_source_sample_starts = document_source_sample_starts.to(
        dtype=torch.int64,
        device=request_device,
    )
    source_runs = plan.source_runs
    generator_runs = value_plan.generator_run_positions
    generator_repeats = value_plan.generator_repeat_positions
    generator_source_templates = (
        source_runs.source_template_positions.index_select(0, generator_runs)
    )

    # Compile the present template/batch join once. Scanning their Cartesian
    # product with Boolean indexing synchronizes even for empty intersections.
    batch_count = len(value_plan.pyramid_batches)
    generator_batches = torch.empty_like(generator_runs)
    for batch_position, batch in enumerate(value_plan.pyramid_batches):
        generator_batches.index_fill_(0, batch.generator_positions, batch_position)
    pair_keys = generator_source_templates * batch_count + generator_batches
    pair_order = torch.argsort(pair_keys, stable=True)
    active_pairs, pair_counts = torch.unique_consecutive(
        pair_keys.index_select(0, pair_order), return_counts=True,
    )
    pair_offsets = exclusive_prefix_offsets(pair_counts)
    pair_spans = torch.stack(
        (active_pairs, pair_offsets[:-1], pair_offsets[1:]), dim=1,
    ).to(device="cpu").tolist()
    template_batches = [[] for _ in plan.window_supports]
    for pair, begin, end in pair_spans:
        source_template_position, batch_position = divmod(pair, batch_count)
        template_batches[source_template_position].append((batch_position, begin, end))

    windows: list[_PCMWindows] = []
    source_position_parts: list[torch.Tensor] = []
    source_value_cursor = 0
    for source_template_position, support in enumerate(plan.window_supports):
        leaf_position_parts = []
        source_window_parts = []
        source_frequency_parts = []
        for batch_position, begin, end in template_batches[source_template_position]:
            batch = value_plan.pyramid_batches[batch_position]
            generators = pair_order[begin:end]
            window_count, frequency_count = (
                axis.shape[0] for axis in batch.pyramid.source_leaf_axes
            )
            local_leaf_positions = torch.arange(
                window_count * frequency_count,
                dtype=torch.int64,
                device=generator_runs.device,
            )
            selected_runs = generator_runs.index_select(0, generators)
            selected_repeats = generator_repeats.index_select(
                0, generators
            )[:, None]
            source_windows = (
                source_runs.window_axes.index_select(0, selected_runs)[
                    :, :window_count
                ]
                + selected_repeats
                * source_runs.window_steps.index_select(0, selected_runs)[
                    :, :window_count
                ]
            )
            source_frequencies = (
                source_runs.frequency_axes.index_select(0, selected_runs)[
                    :, :frequency_count
                ]
                + selected_repeats
                * source_runs.frequency_steps.index_select(0, selected_runs)[
                    :, :frequency_count
                ]
            )
            leaf_position_parts.append(
                (
                    value_plan.generator_leaf_offsets.index_select(
                        0, generators
                    )[:, None]
                    + local_leaf_positions[None]
                ).reshape(-1)
            )
            source_window_parts.append(
                source_windows[:, :, None]
                .expand(-1, -1, frequency_count)
                .reshape(-1)
            )
            source_frequency_parts.append(
                source_frequencies[:, None]
                .expand(-1, window_count, -1)
                .reshape(-1)
            )
        if not leaf_position_parts:
            continue
        leaf_positions = torch.cat(tuple(leaf_position_parts))
        source_windows = torch.cat(tuple(source_window_parts))
        source_frequencies = torch.cat(tuple(source_frequency_parts))
        window_positions, leaf_window_positions = torch.unique(
            source_windows,
            sorted=True,
            return_inverse=True,
        )
        samples = audio_window_sample_positions(
            support,
            window_positions,
            plan.structure.geometry.domain_extents[:, 0],
        )
        window_live_positions = torch.nonzero(samples.source_live.reshape(-1)).flatten()
        local_samples = samples.local_samples.reshape(-1)
        window_documents = support.window_documents.index_select(
            0, window_positions
        )
        source_sample_positions = (
            document_source_sample_starts.index_select(
                0, window_documents
            ).repeat_interleave(support.length)
            + local_samples
        ).index_select(
            0, window_live_positions
        )
        source_value_end = (
            source_value_cursor + source_sample_positions.shape[0]
        )
        source_position_parts.append(source_sample_positions)
        windows.append(
            _PCMWindows(
                source_template_position=source_template_position,
                leaf_positions=leaf_positions,
                window_positions=window_positions,
                window_live_positions=window_live_positions,
                leaf_window_positions=leaf_window_positions,
                leaf_frequencies=source_frequencies,
                source_value_begin=source_value_cursor,
                source_value_end=source_value_end,
            )
        )
        source_value_cursor = source_value_end
    return AudioPCMRequest(
        source_sample_positions=(
            torch.cat(source_position_parts)
            if source_position_parts else generator_runs.new_empty(0)
        ),
        windows=tuple(windows),
        coefficient_values=value_plan,
    )


def analyze_audio_rows(
    source: tuple[torch.Tensor, torch.Tensor],
    sample_rate: int,
    compact: FiniteProductStructure,
    request_plan: AudioPCMRequest,
) -> torch.Tensor:
    """Analyze only the pre-read request plan and return request-order rows.

    ``source`` is the direct result of the dataset service's position-row
    acquisition over ``request_plan.source_sample_positions``. Only requested
    source windows are transformed and only the request-local finite-product
    exact dual is reduced. Duplicate coefficient requests and caller order are
    preserved.

    This primitive does not compute ``support_rms``: the current support law is
    defined over the complete coefficient population and must arrive through a
    separate compact source authority. The Opus telescope is already an
    external plan-aligned PDF and therefore does not enter this target read.
    """

    match compact.analysis_plan:
        case AudioWindowAnalysis() as plan:
            pass
        case unsupported:
            raise TypeError(f"unsupported audio analysis {unsupported!r}")
    source_values, source_request_positions = source
    leaf_count = sum(
        batch.generator_positions.shape[0]
        * math.prod(axis.shape[0] for axis in batch.pyramid.source_leaf_axes)
        for batch in request_plan.coefficient_values.pyramid_batches
    )
    leaf_values = torch.empty(
        (leaf_count, 1, source_values.shape[1]),
        dtype=torch.complex64,
        device=source_values.device,
    )
    for windows in request_plan.windows:
        support = plan.window_supports[windows.source_template_position]
        window_spectra = _audio_chirplet_window_spectra(
            source_values,
            source_request_positions[
                windows.source_value_begin : windows.source_value_end
            ],
            support,
            windows.window_positions,
            windows.window_live_positions,
            plan.configured_rates,
            sample_rate,
        )
        leaf_values.index_copy_(
            0,
            windows.leaf_positions,
            window_spectra[
                windows.leaf_window_positions,
                windows.leaf_frequencies,
            ][:, None, :],
        )
    return evaluate_finite_product_value_plan(
        leaf_values,
        request_plan.coefficient_values,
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
    time_axes = stacked_axis_records(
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
        )
    )
    frequency_axes = stacked_axis_records(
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
        )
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
    assignment_phases: torch.Tensor,
    sample_rate: int,
    root_epoch_samples: int,
    common_time_quantum: int,
    window_supports: tuple[AudioWindowSupport, ...],
    chirp_rates_hz_per_second: tuple[float, ...],
    device: torch.device,
) -> PackedGeometryPayloadRows:
    document_count = sample_counts.shape[0]
    rate_count = len(chirp_rates_hz_per_second)
    row_width = 8
    header = torch.zeros(row_width, dtype=torch.int64, device=device)
    header[:] = header.new_tensor(
        (
            SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
            root_epoch_samples,
            common_time_quantum,
            sample_rate,
            len(window_supports),
            rate_count,
            0,
            0,
        )
    )
    family_parts: list[torch.Tensor] = []
    for support in window_supports:
        family_parts.append(
            header.new_tensor(
                (
                    CHIRPLET_WINDOW_FAMILY_RECORD,
                    support.window_family,
                    support.length,
                    support.hop,
                    support.window_law_identifier,
                    support.first_window_start,
                    0,
                    0,
                )
            )
        )
    rate_parts: list[torch.Tensor] = []
    for rate_index, chirp_rate in enumerate(chirp_rates_hz_per_second):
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


def _audio_task_basis_geometry_layout(
    config: AudioChirpletConfig,
    compilation: _AudioCompleteFrameCompilation,
    *,
    sample_rate: int,
    descriptor_width: int,
) -> TaskBasisGeometryLayout:
    """Compile the literal frame metadata once for either layout extent."""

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

    plan = compilation.analysis
    structure = plan.structure
    sample_counts = structure.geometry.domain_extents[:, 0]
    document_count = sample_counts.shape[0]
    root_epoch_samples = structure.root_epoch_samples
    common_time_quantum = structure.common_time_quantum
    root_time_extent = structure.root_time_extent
    device = structure.geometry.domain_extents.device
    selected_schedule = dyadic_product_schedule(
        torch.tensor(
            (root_time_extent, root_epoch_samples),
            dtype=torch.int64,
            device=device,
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
        device=device,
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
            device=device,
        ),
    )
    return TaskBasisGeometryLayout(
        temporal_axis_counts=torch.ones(
            document_count,
            dtype=torch.int64,
            device=device,
        ),
        axis_geometry=_axis_geometry(
            sample_counts,
            sample_rate,
            root_epoch_samples,
            common_time_quantum,
            root_time_extent,
            axis_digit_counts,
        ),
        refinement_stage_counts=refinement_stage_counts,
        refinement_schedule=refinement_schedule,
        source_geometry=_source_geometry(
            sample_counts,
            structure.assignment_phases,
            sample_rate,
            root_epoch_samples,
            common_time_quantum,
            plan.window_supports,
            config.chirp_rates_hz_per_second,
            device,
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

    return compile_compact_finite_product_emission_layout(
        compilation.compact,
        _audio_task_basis_geometry_layout(
            config,
            compilation,
            sample_rate=sample_rate,
            descriptor_width=descriptor_width,
        ),
        compilation.analysis.structure.runtime_scalar_counts,
    )


__all__ = [
    "AudioPCMRequest",
    "compile_audio_pcm_request",
    "compile_audio_frame",
    "compile_audio_compact_frame_document_layout",
    "analyze_audio_rows",
]
