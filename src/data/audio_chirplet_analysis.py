"""Source-assigned multi-window chirplet analysis over ragged audio."""

from __future__ import annotations

from functools import reduce
import math
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from .audio_chirplet_frame import (
    AudioWindowPlan,
    AudioWindowSupport,
    audio_chirplet_root_time_extent,
    audio_window_pyramid_keys,
    audio_window_sample_positions,
    compile_audio_chirplet_window_support,
    compile_audio_window_plan,
)
from .audio_chirplet_types import (
    AudioChirpletConfig,
    CHIRPLET_BOUNDARY_RECORD,
    CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD,
    CHIRPLET_RATE_ASSIGNMENT_RECORD,
    CHIRPLET_RATE_RECORD,
    CHIRPLET_WINDOW_FAMILY_RECORD,
    RECTANGULAR_WINDOW_IDENTIFIER,
    SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
    SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER,
    audio_chirplet_demodulations,
    audio_chirplet_window_values,
)
from .header import (
    AffineGeneratorRun,
    CompactFiniteProductLayout,
    FiniteProductEmission,
    FiniteProductStructure,
    FiniteProductValuePlan,
    PackedCausalRootSpans,
    PackedGeometryPayloadRows,
    PackedSampledFieldGeometry,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisDocumentLayoutTemplateKey,
    TaskBasisGeometryLayout,
    compile_compact_finite_product_emission_layout,
    compile_finite_product_value_plan,
    dyadic_product_schedule,
    evaluate_finite_product_value_plan,
    exclusive_prefix_offsets,
    mix_uint64,
    packed_task_basis_geometry_layout,
    product_to,
    stacked_axis_records,
    unrank_finite_product_rows,
    unsigned_remainder,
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
    axis_widths = (max(root_time_extent - 1, 0).bit_length(), max(root_epoch_samples - 1, 0).bit_length())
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
        *(_row(CHIRPLET_RATE_RECORD, i, round(rate * (1 << 16))) for i, rate in enumerate(chirp_rates_hz_per_second)),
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
            "document_coefficient_row_l2_rms_v1",
            "sample_identity_phase_window_round_robin_v1",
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

    return compile_compact_finite_product_emission_layout(
        compilation.compact,
        _audio_task_basis_geometry_layout(config, compilation, sample_rate=sample_rate, descriptor_width=descriptor_width),
        compilation.analysis.structure.runtime_scalar_counts,
    )


__all__ = [
    "AudioPCMRequest",
    "compile_audio_pcm_request",
    "compile_audio_frame",
    "compile_audio_compact_frame_document_layout",
    "analyze_audio_rows",
]
