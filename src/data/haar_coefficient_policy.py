"""One rejection functional over every source-authored Haar relation."""

from __future__ import annotations

import math

import torch

from .basis_refinement_graph import (
    child_logit_tail_selection,
    realized_refinement_graph,
)
from .basis_rows import BasisRejectionPolicy
from .haar_coefficient_types import HaarCoefficientRelation, PackedHaarDocuments
from .source_sampling import exclusive_prefix_offsets


def reject_haar_coefficients(
    relation: HaarCoefficientRelation,
    policy: BasisRejectionPolicy,
) -> PackedHaarDocuments:
    """Apply epsilon and child-tail coordinates without reopening the source."""

    complete = relation.rows
    log_epsilon = relation.critical_log_epsilon
    intrinsic = log_epsilon >= math.log(
        policy.intrinsic_critical_epsilon_minimum
    )
    eligible = torch.nonzero(
        log_epsilon >= math.log(policy.critical_epsilon)
    ).flatten()
    keep = torch.zeros_like(log_epsilon, dtype=torch.bool)
    keep[eligible] = child_logit_tail_selection(
        complete.document_ids.index_select(0, eligible),
        complete.morton_codes.index_select(0, eligible),
        complete.morton_depths.index_select(0, eligible),
        log_epsilon.index_select(0, eligible),
        policy.child_logit_tail_mass,
    )
    selected = torch.nonzero(keep).flatten()
    document_count = relation.heights.shape[0]
    selected_documents = complete.document_ids.index_select(0, selected)
    retained_energy = relation.coefficient_energy.new_zeros(document_count)
    retained_energy.index_add_(
        0,
        selected_documents,
        complete.values.index_select(0, selected).to(torch.float32).square().sum(1),
    )
    rows = complete._replace(
        values=complete.values.index_select(0, selected),
        addresses=complete.addresses.index_select(0, selected),
        morton_codes=complete.morton_codes.index_select(0, selected),
        morton_depths=complete.morton_depths.index_select(0, selected),
        valid_counts=complete.valid_counts.index_select(0, selected),
        document_ids=selected_documents,
        document_offsets=exclusive_prefix_offsets(
            torch.bincount(selected_documents, minlength=document_count)
        ),
    )
    return PackedHaarDocuments(
        rows=rows,
        complete_rows=complete,
        intrinsic_graph=realized_refinement_graph(
            document_ids=complete.document_ids[intrinsic],
            leaf_codes=complete.morton_codes[intrinsic],
            leaf_depths=complete.morton_depths[intrinsic],
            leaf_log_epsilon=log_epsilon[intrinsic],
            document_count=document_count,
        ),
        realized_graph=realized_refinement_graph(
            document_ids=rows.document_ids,
            leaf_codes=rows.morton_codes,
            leaf_depths=rows.morton_depths,
            leaf_log_epsilon=log_epsilon.index_select(0, selected),
            document_count=document_count,
        ),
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
