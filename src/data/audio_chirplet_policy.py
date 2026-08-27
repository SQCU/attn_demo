"""Rate-policy realization over a complete audio chirplet support forest."""

from __future__ import annotations

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .audio_chirplet_types import PackedAudioChirpletDocuments
from .basis_refinement_graph import (
    induced_refinement_graph,
    select_refinement_nodes,
)
from .basis_rows import BasisRejectionPolicy, PackedBasisRows


def _exclusive_offsets(counts: torch.Tensor) -> torch.Tensor:
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def reject_audio_chirplet_coefficients(
    complete_documents: PackedAudioChirpletDocuments,
    policy: BasisRejectionPolicy,
) -> PackedAudioChirpletDocuments:
    """Apply one graph policy after complete source analysis and lowering."""

    complete = complete_documents.complete_rows
    selected = select_refinement_nodes(
        complete_documents.intrinsic_graph,
        critical_epsilon=policy.critical_epsilon,
        child_logit_tail_mass=policy.child_logit_tail_mass,
    )
    coefficient_positions = selected.coefficient_positions
    realized_graph = induced_refinement_graph(
        complete_documents.intrinsic_graph,
        selected,
    )
    selected_documents = complete.document_ids.index_select(
        0,
        coefficient_positions,
    )
    document_count = complete_documents.sample_counts.shape[0]
    document_counts = torch.bincount(
        selected_documents,
        minlength=document_count,
    )
    nodes = realized_graph.index.coefficient_node_positions
    rows = PackedBasisRows(
        values=complete.values.index_select(0, coefficient_positions),
        addresses=complete.addresses.index_select(0, coefficient_positions),
        root_span_positions=(
            realized_graph.index.node_root_span_positions.index_select(0, nodes)
        ),
        refinement_stages=realized_graph.index.node_stages.index_select(
            0,
            nodes,
        ),
        refinement_node_positions=nodes,
        valid_counts=complete.valid_counts.index_select(
            0,
            coefficient_positions,
        ),
        document_ids=selected_documents,
        document_offsets=_exclusive_offsets(document_counts),
    )
    retained_energy = complete_documents.complete_coefficient_energy.new_zeros(
        document_count
    )
    retained_energy.index_add_(
        0,
        selected_documents,
        (
            rows.values.to(torch.float32).square()
            * (
                torch.arange(
                    rows.values.shape[1],
                    dtype=torch.int64,
                    device=rows.values.device,
                )[None, :]
                < rows.valid_counts[:, None]
            ).to(torch.float32)
        ).sum(1),
    )
    geometry_values = complete_documents.geometry.values.clone()
    geometry_values[
        complete_documents.geometry.document_row_offsets[:-1],
        geometry_schema.SUMMARY_BODY_ROW_COUNT_COLUMN,
    ] = document_counts
    return PackedAudioChirpletDocuments(
        rows=rows,
        complete_rows=complete,
        geometry=PackedIntegerDescriptorRows(
            values=geometry_values,
            document_row_offsets=(
                complete_documents.geometry.document_row_offsets
            ),
        ),
        intrinsic_graph=complete_documents.intrinsic_graph,
        realized_graph=realized_graph,
        sample_counts=complete_documents.sample_counts,
        channel_counts=complete_documents.channel_counts,
        channel_capacity=complete_documents.channel_capacity,
        sample_rate=complete_documents.sample_rate,
        window_lengths=complete_documents.window_lengths,
        hop_lengths=complete_documents.hop_lengths,
        chirp_rates_hz_per_second=(
            complete_documents.chirp_rates_hz_per_second
        ),
        window_law=complete_documents.window_law,
        boundary_law=complete_documents.boundary_law,
        root_epoch_samples=complete_documents.root_epoch_samples,
        common_time_quantum_samples=(
            complete_documents.common_time_quantum_samples
        ),
        complete_coefficient_counts=(
            complete_documents.complete_coefficient_counts
        ),
        complete_coefficient_energy=(
            complete_documents.complete_coefficient_energy
        ),
        retained_coefficient_energy=retained_energy,
        coefficient_rms=complete_documents.coefficient_rms,
        sample_ids=complete_documents.sample_ids,
        duration_indices=complete_documents.duration_indices,
        media_indices=complete_documents.media_indices,
        media_start_samples=complete_documents.media_start_samples,
        artifact_ids=complete_documents.artifact_ids,
    )


__all__ = ["reject_audio_chirplet_coefficients"]
