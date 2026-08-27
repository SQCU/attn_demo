"""Rate-policy realization over a complete audio chirplet support forest."""

from __future__ import annotations

from .basis_geometry import basis_geometry_with_body_row_counts
from .basis_refinement_graph import (
    refinement_graph_with_coefficient_child_log_priority,
    select_finest_lattice_nodes_by_coefficient_row_budget,
    select_refinement_nodes,
)
from .basis_rejection import (
    RealizedBasisRejection,
    realize_basis_rejection,
    realize_basis_selection,
)
from .audio_chirplet_types import PackedAudioChirpletDocuments
from .basis_rows import BasisRejectionPolicy


def audio_chirplet_policy_row_budgets(
    complete_documents: PackedAudioChirpletDocuments,
    policy: BasisRejectionPolicy,
):
    """Lower one shared graph policy to attainable rows per document."""

    selected = select_refinement_nodes(
        complete_documents.intrinsic_graph,
        critical_epsilon=policy.critical_epsilon,
        child_logit_tail_mass=policy.child_logit_tail_mass,
    )
    selected_documents = complete_documents.complete_rows.document_ids.index_select(
        0,
        selected.coefficient_positions,
    )
    document_count = complete_documents.complete_rows.document_offsets.shape[0] - 1
    return selected_documents.bincount(minlength=document_count)


def _audio_documents_from_realized_selection(
    complete_documents: PackedAudioChirpletDocuments,
    intrinsic_graph,
    realized: RealizedBasisRejection,
) -> PackedAudioChirpletDocuments:
    return PackedAudioChirpletDocuments(
        rows=realized.rows,
        complete_rows=complete_documents.complete_rows,
        geometry=basis_geometry_with_body_row_counts(
            complete_documents.geometry,
            realized.document_row_counts,
        ),
        intrinsic_graph=intrinsic_graph,
        realized_graph=realized.graph,
        address_column_counts=complete_documents.address_column_counts,
        sample_counts=complete_documents.sample_counts,
        channel_counts=complete_documents.channel_counts,
        channel_capacity=complete_documents.channel_capacity,
        sample_rate=complete_documents.sample_rate,
        window_lengths=complete_documents.window_lengths,
        hop_lengths=complete_documents.hop_lengths,
        window_start_samples=complete_documents.window_start_samples,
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
        retained_coefficient_energy=realized.retained_coefficient_energy,
        coefficient_rms=complete_documents.coefficient_rms,
        sample_ids=complete_documents.sample_ids,
        duration_indices=complete_documents.duration_indices,
        media_indices=complete_documents.media_indices,
        media_start_samples=complete_documents.media_start_samples,
        artifact_ids=complete_documents.artifact_ids,
    )


def reject_audio_chirplet_coefficients(
    complete_documents: PackedAudioChirpletDocuments,
    policy: BasisRejectionPolicy,
) -> PackedAudioChirpletDocuments:
    """Apply one graph policy after complete source analysis and lowering."""

    realized = realize_basis_rejection(
        complete_documents.complete_rows,
        complete_documents.intrinsic_graph,
        complete_documents.complete_coefficient_energy,
        policy,
    )
    return _audio_documents_from_realized_selection(
        complete_documents,
        complete_documents.intrinsic_graph,
        realized,
    )


def select_audio_chirplet_conditioning(
    complete_documents: PackedAudioChirpletDocuments,
    coefficient_child_log_priority,
    row_budgets,
) -> PackedAudioChirpletDocuments:
    """Select C_R by source rate while retaining complete C as layout authority."""

    prioritized_graph = refinement_graph_with_coefficient_child_log_priority(
        complete_documents.intrinsic_graph,
        coefficient_child_log_priority,
    )
    realized = realize_basis_selection(
        complete_documents.complete_rows,
        prioritized_graph,
        complete_documents.complete_coefficient_energy,
        select_finest_lattice_nodes_by_coefficient_row_budget(
            prioritized_graph,
            row_budgets,
        ),
    )
    return _audio_documents_from_realized_selection(
        complete_documents,
        prioritized_graph,
        realized,
    )


__all__ = [
    "audio_chirplet_policy_row_budgets",
    "reject_audio_chirplet_coefficients",
    "select_audio_chirplet_conditioning",
]
