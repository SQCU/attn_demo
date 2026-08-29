"""Shared semantic-forest rejection for complete Haar documents."""

from __future__ import annotations

from . import basis_geometry as geometry_schema
from .basis_rejection import realize_task_basis_selection
from .basis_rows import BasisRejectionPolicy
from .haar_coefficient_types import HaarCoefficientRelation, PackedHaarDocuments
from .haar_coefficient_source import haar_geometry_with_policy


def reject_haar_coefficients(
    relation: HaarCoefficientRelation,
    policy: BasisRejectionPolicy,
) -> PackedHaarDocuments:
    """Select Haar subtrees with the basis-generic rejection reduction."""

    selected = realize_task_basis_selection(
        relation.rows,
        relation.graph,
        relation.coefficient_energy,
        policy,
    )
    return PackedHaarDocuments(
        rows=selected.rows,
        complete_rows=relation.rows,
        intrinsic_graph=relation.graph,
        realized_graph=selected.graph,
        geometry=geometry_schema.basis_geometry_with_body_row_counts(
            haar_geometry_with_policy(relation.geometry, policy),
            selected.document_row_counts,
        ),
        address_column_counts=relation.address_column_counts,
        heights=relation.heights,
        widths=relation.widths,
        channel_counts=relation.channel_counts,
        channel_capacity=relation.channel_capacity,
        levels=relation.levels,
        complete_coefficient_counts=relation.rows.document_offsets.diff(),
        complete_coefficient_energy=relation.coefficient_energy,
        retained_coefficient_energy=selected.retained_coefficient_energy,
        support_rms=relation.support_rms,
        sample_ids=relation.sample_ids,
    )


__all__ = ["reject_haar_coefficients"]
