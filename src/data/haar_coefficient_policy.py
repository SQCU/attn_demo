"""One semantic-forest rejection functional for Haar coefficients."""

from __future__ import annotations

import torch

from .basis_refinement_graph import (
    induced_refinement_graph,
    select_refinement_nodes,
)
from .basis_rows import BasisRejectionPolicy, PackedBasisRows
from .haar_coefficient_types import HaarCoefficientRelation, PackedHaarDocuments
from .source_sampling import exclusive_prefix_offsets


def reject_haar_coefficients(
    relation: HaarCoefficientRelation,
    policy: BasisRejectionPolicy,
) -> PackedHaarDocuments:
    """Select semantic subtrees without censoring the intrinsic field."""

    complete = relation.rows
    selected = select_refinement_nodes(
        relation.graph,
        critical_epsilon=policy.critical_epsilon,
        child_logit_tail_mass=policy.child_logit_tail_mass,
    )
    document_count = relation.heights.shape[0]
    selected_documents = complete.document_ids.index_select(0, selected)
    retained_energy = relation.coefficient_energy.new_zeros(document_count)
    retained_energy.index_add_(
        0,
        selected_documents,
        complete.values.index_select(0, selected).to(torch.float32).square().sum(1),
    )
    rows = PackedBasisRows(
        values=complete.values.index_select(0, selected),
        addresses=complete.addresses.index_select(0, selected),
        tree_ids=complete.tree_ids.index_select(0, selected),
        refinement_codes=complete.refinement_codes.index_select(0, selected),
        refinement_depths=complete.refinement_depths.index_select(0, selected),
        valid_counts=complete.valid_counts.index_select(0, selected),
        document_ids=selected_documents,
        document_offsets=exclusive_prefix_offsets(
            torch.bincount(selected_documents, minlength=document_count)
        ),
    )
    return PackedHaarDocuments(
        rows=rows,
        complete_rows=complete,
        intrinsic_graph=relation.graph,
        realized_graph=induced_refinement_graph(relation.graph, selected),
        heights=relation.heights,
        widths=relation.widths,
        channel_counts=relation.channel_counts,
        channel_capacity=relation.channel_capacity,
        levels=relation.levels,
        complete_coefficient_counts=complete.document_offsets.diff(),
        complete_coefficient_energy=relation.coefficient_energy,
        retained_coefficient_energy=retained_energy,
        coefficient_rms=relation.coefficient_rms,
        sample_ids=relation.sample_ids,
    )


__all__ = ["reject_haar_coefficients"]
