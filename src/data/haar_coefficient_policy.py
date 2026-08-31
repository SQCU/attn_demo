"""Shared semantic-forest rejection for complete Haar documents."""

from __future__ import annotations

from . import basis_geometry as geometry_schema
from .header import (
    document_coefficient_row_budgets,
    realize_uniform_coefficient_row_budget,
)
from .haar_coefficient_types import HaarCoefficientRelation, PackedHaarDocuments
from .task_basis_types import UniformCoefficientRowPDFPreparation


def reject_haar_coefficients(
    relation: HaarCoefficientRelation,
    selection_preparation: UniformCoefficientRowPDFPreparation,
) -> PackedHaarDocuments:
    """Select Haar conditioning rows from the uniform complete-row PDF."""

    budgets = document_coefficient_row_budgets(
        relation.sample_ids,
        selection_preparation.coefficient_row_budget,
        replay_seed=selection_preparation.replay_seed,
        device=relation.rows.values.device,
    )
    selected = realize_uniform_coefficient_row_budget(
        relation.rows,
        relation.graph,
        relation.coefficient_energy,
        budgets,
        relation.sample_ids,
        replay_seed=selection_preparation.replay_seed,
    )
    return PackedHaarDocuments(
        rows=selected.rows,
        complete_rows=relation.rows,
        intrinsic_graph=relation.graph,
        realized_graph=selected.graph,
        geometry=geometry_schema.basis_geometry_with_body_row_counts(
            relation.geometry,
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
