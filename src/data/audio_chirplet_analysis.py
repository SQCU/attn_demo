"""Block-causal chirp-gauged lifting over ragged audio documents."""

from __future__ import annotations

import math

import torch

from .audio_chirplet_types import AudioChirpletConfig, PackedAudioChirpletDocuments
from .audio_media import PackedAudioClips
from .basis_refinement_graph import (
    induced_refinement_graph,
    refinement_graph,
    select_refinement_nodes,
)
from .basis_rows import BasisRejectionPolicy, PackedBasisRows
from .chirp_gauged_lifting import analyze_chirp_gauged
from .source_sampling import exclusive_prefix_offsets


def audio_root_span_samples(
    sample_rate: int,
    maximum_root_span_milliseconds: int,
) -> int:
    """Largest power-of-two span within the declared block-causal cap."""

    bound = sample_rate * maximum_root_span_milliseconds
    samples = 1
    while samples * 2 * 1000 <= bound:
        samples *= 2
    return samples


def _serialize_span(
    span: torch.Tensor,
    span_ordinal: int,
    refinement_depth: int,
    gauge_bin_count: int,
    tree_base: int,
    row_base: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    pyramid = analyze_chirp_gauged(
        span,
        refinement_depth,
        gauge_bin_count,
    )
    approximation = pyramid.approximation
    approximation_count = approximation.shape[0]
    device = span.device
    approximation_ordinals = torch.arange(
        approximation_count,
        dtype=torch.int64,
        device=device,
    )
    values = [approximation]
    addresses = [
        torch.stack(
            (
                torch.full_like(approximation_ordinals, span_ordinal),
                torch.zeros_like(approximation_ordinals),
                approximation_ordinals,
                torch.zeros_like(approximation_ordinals),
            ),
            dim=1,
        )
    ]
    tree_ids = [tree_base + approximation_ordinals]
    codes = [torch.zeros_like(approximation_ordinals)]
    depths = [torch.zeros_like(approximation_ordinals)]
    arities = [torch.zeros_like(approximation_ordinals)]
    mandatory = [torch.ones_like(approximation_ordinals, dtype=torch.bool)]
    parents = [torch.full_like(approximation_ordinals, -1)]
    slots = [torch.full_like(approximation_ordinals, -1)]
    previous_level_offset = row_base + approximation_count
    current_offset = previous_level_offset
    for depth, (detail, gauge_ordinals) in enumerate(
        reversed(
            tuple(
                zip(
                    pyramid.details,
                    pyramid.gauge_ordinals,
                    strict=True,
                )
            )
        )
    ):
        level_offset = current_offset
        time_ordinals = torch.arange(
            detail.shape[0],
            dtype=torch.int64,
            device=device,
        )
        root_ordinals = torch.bitwise_right_shift(time_ordinals, depth)
        path_codes = torch.bitwise_and(time_ordinals, (1 << depth) - 1)
        values.append(detail)
        addresses.append(
            torch.stack(
                (
                    torch.full_like(time_ordinals, span_ordinal),
                    torch.full_like(time_ordinals, depth + 1),
                    time_ordinals,
                    gauge_ordinals,
                ),
                dim=1,
            )
        )
        tree_ids.append(
            tree_base + approximation_count + root_ordinals
        )
        codes.append(path_codes)
        depths.append(torch.full_like(time_ordinals, depth))
        arities.append(
            torch.full_like(
                time_ordinals,
                2 if depth + 1 < refinement_depth else 0,
            )
        )
        mandatory.append(torch.zeros_like(time_ordinals, dtype=torch.bool))
        match depth:
            case 0:
                parents.append(torch.full_like(time_ordinals, -1))
                slots.append(torch.full_like(time_ordinals, -1))
            case _:
                parents.append(
                    previous_level_offset
                    + torch.div(time_ordinals, 2, rounding_mode="floor")
                )
                slots.append(torch.remainder(time_ordinals, 2))
        previous_level_offset = level_offset
        current_offset += detail.shape[0]
    return (
        torch.cat(values),
        torch.cat(addresses),
        torch.cat(tree_ids),
        torch.cat(codes),
        torch.cat(depths),
        torch.cat(arities),
        torch.cat(mandatory),
        torch.cat(parents),
        torch.cat(slots),
    )


def complete_audio_chirplet_relation(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
) -> tuple[
    PackedBasisRows,
    object,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    root_span_samples = audio_root_span_samples(
        clips.sample_rate,
        config.maximum_root_span_milliseconds,
    )
    sample_counts = clips.document_offsets.diff()
    span_counts = torch.div(
        sample_counts + root_span_samples - 1,
        root_span_samples,
        rounding_mode="floor",
    )
    values_by_document = []
    addresses_by_document = []
    trees_by_document = []
    codes_by_document = []
    depths_by_document = []
    arities_by_document = []
    mandatory_by_document = []
    parents_by_document = []
    slots_by_document = []
    documents_by_document = []
    energies = []
    rms_values = []
    row_counts = []
    global_row_offset = 0
    for document in range(sample_counts.shape[0]):
        source_begin = int(clips.document_offsets[document].to("cpu"))
        source_end = int(clips.document_offsets[document + 1].to("cpu"))
        source = clips.values[source_begin:source_end]
        document_values = []
        document_addresses = []
        document_trees = []
        document_codes = []
        document_depths = []
        document_arities = []
        document_mandatory = []
        document_parents = []
        document_slots = []
        local_row_offset = 0
        approximation_count = root_span_samples >> config.refinement_depth
        trees_per_span = approximation_count * 2
        for span_ordinal in range(int(span_counts[document].to("cpu"))):
            begin = span_ordinal * root_span_samples
            end = min(begin + root_span_samples, source.shape[0])
            span = source.new_zeros(root_span_samples, source.shape[1])
            span[: end - begin] = source[begin:end]
            (
                values,
                addresses,
                trees,
                codes,
                depths,
                arities,
                mandatory,
                parents,
                slots,
            ) = (
                _serialize_span(
                    span,
                    span_ordinal,
                    config.refinement_depth,
                    config.gauge_bin_count,
                    span_ordinal * trees_per_span,
                    global_row_offset + local_row_offset,
                )
            )
            document_values.append(values)
            document_addresses.append(addresses)
            document_trees.append(trees)
            document_codes.append(codes)
            document_depths.append(depths)
            document_arities.append(arities)
            document_mandatory.append(mandatory)
            document_parents.append(parents)
            document_slots.append(slots)
            local_row_offset += values.shape[0]
        values = torch.cat(document_values)
        addresses = torch.cat(document_addresses)
        tree_ids = torch.cat(document_trees)
        codes = torch.cat(document_codes)
        depths = torch.cat(document_depths)
        arities = torch.cat(document_arities)
        mandatory = torch.cat(document_mandatory)
        parents = torch.cat(document_parents)
        slots = torch.cat(document_slots)
        energy = values.to(torch.float32).square().sum()
        rms = torch.sqrt(
            energy / (values.shape[0] * source.shape[1])
        ).clamp_min(torch.finfo(torch.float32).tiny)
        values_by_document.append(values)
        addresses_by_document.append(addresses)
        trees_by_document.append(tree_ids)
        codes_by_document.append(codes)
        depths_by_document.append(depths)
        arities_by_document.append(arities)
        mandatory_by_document.append(mandatory)
        parents_by_document.append(parents)
        slots_by_document.append(slots)
        documents_by_document.append(torch.full_like(codes, document))
        energies.append(energy)
        rms_values.append(rms)
        row_counts.append(values.shape[0])
        global_row_offset += values.shape[0]
    values = torch.cat(values_by_document)
    addresses = torch.cat(addresses_by_document)
    tree_ids = torch.cat(trees_by_document)
    codes = torch.cat(codes_by_document)
    depths = torch.cat(depths_by_document)
    arities = torch.cat(arities_by_document)
    mandatory = torch.cat(mandatory_by_document)
    parents = torch.cat(parents_by_document)
    slots = torch.cat(slots_by_document)
    document_ids = torch.cat(documents_by_document)
    channel_counts = clips.channel_counts.to(torch.int64)
    row_offsets = exclusive_prefix_offsets(
        torch.tensor(row_counts, dtype=torch.int64, device=values.device)
    )
    rows = PackedBasisRows(
        values=values,
        addresses=addresses,
        tree_ids=tree_ids,
        refinement_codes=codes,
        refinement_depths=depths,
        valid_counts=channel_counts.index_select(0, document_ids),
        document_ids=document_ids,
        document_offsets=row_offsets,
    )
    rms_tensor = torch.stack(rms_values)
    own_log_epsilon = torch.log(
        (
            values.to(torch.float32).square().sum(1).sqrt()
            / rms_tensor.index_select(0, document_ids)
        ).clamp_min(torch.finfo(torch.float32).tiny)
    )
    graph = refinement_graph(
        node_tree_ids=tree_ids,
        node_codes=codes,
        node_depths=depths,
        node_arities=arities,
        node_mandatory=mandatory,
        node_document_ids=document_ids,
        parent_positions=parents,
        child_slots=slots,
        own_log_epsilon=own_log_epsilon,
        document_count=sample_counts.shape[0],
    )
    return rows, graph, span_counts, torch.stack(energies), rms_tensor


def analyze_audio_chirplets(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    policy: BasisRejectionPolicy,
) -> PackedAudioChirpletDocuments:
    """Analyze audio into a critically sampled chirp-gauged forest."""

    complete, intrinsic_graph, span_counts, complete_energy, rms = (
        complete_audio_chirplet_relation(clips, config)
    )
    selected = select_refinement_nodes(
        intrinsic_graph,
        critical_epsilon=policy.critical_epsilon,
        child_logit_tail_mass=policy.child_logit_tail_mass,
    )
    document_count = clips.document_offsets.shape[0] - 1
    documents = complete.document_ids.index_select(0, selected)
    selected_rows = PackedBasisRows(
        values=complete.values.index_select(0, selected),
        addresses=complete.addresses.index_select(0, selected),
        tree_ids=complete.tree_ids.index_select(0, selected),
        refinement_codes=complete.refinement_codes.index_select(0, selected),
        refinement_depths=complete.refinement_depths.index_select(0, selected),
        valid_counts=complete.valid_counts.index_select(0, selected),
        document_ids=documents,
        document_offsets=exclusive_prefix_offsets(
            torch.bincount(documents, minlength=document_count)
        ),
    )
    retained_energy = complete_energy.new_zeros(document_count)
    retained_energy.index_add_(
        0,
        documents,
        selected_rows.values.to(torch.float32).square().sum(1),
    )
    root_span_samples = audio_root_span_samples(
        clips.sample_rate,
        config.maximum_root_span_milliseconds,
    )
    return PackedAudioChirpletDocuments(
        rows=selected_rows,
        complete_rows=complete,
        intrinsic_graph=intrinsic_graph,
        realized_graph=induced_refinement_graph(intrinsic_graph, selected),
        sample_counts=clips.document_offsets.diff(),
        channel_counts=clips.channel_counts.to(torch.int64),
        channel_capacity=clips.values.shape[1],
        sample_rate=clips.sample_rate,
        root_span_samples=root_span_samples,
        span_counts=span_counts,
        refinement_depth=config.refinement_depth,
        gauge_bin_count=config.gauge_bin_count,
        complete_coefficient_counts=complete.document_offsets.diff(),
        complete_coefficient_energy=complete_energy,
        retained_coefficient_energy=retained_energy,
        coefficient_rms=rms,
        sample_ids=clips.sample_ids,
        duration_indices=clips.duration_indices,
        media_indices=clips.media_indices,
        media_start_samples=clips.media_start_samples,
        artifact_ids=clips.artifact_ids,
    )


__all__ = [
    "analyze_audio_chirplets",
    "audio_root_span_samples",
    "complete_audio_chirplet_relation",
]
