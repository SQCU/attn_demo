"""One graph-policy realization for every coefficient basis."""

from typing import NamedTuple

import torch

from .basis_refinement_graph import (
    induced_refinement_graph,
    select_refinement_nodes,
)
from .basis_rows import (
    BasisRejectionPolicy,
    BasisRefinementSelection,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)


class RealizedBasisRejection(NamedTuple):
    rows: PackedBasisRows
    graph: PackedBasisRefinementGraph
    retained_coefficient_energy: torch.Tensor
    document_row_counts: torch.Tensor


def basis_policy_row_budgets(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    policy: BasisRejectionPolicy,
) -> torch.Tensor:
    """Lower one shared graph policy to a row ceiling per document."""

    selected = select_refinement_nodes(
        intrinsic_graph,
        critical_epsilon=policy.critical_epsilon,
        child_logit_tail_mass=policy.child_logit_tail_mass,
    )
    selected_documents = complete.document_ids.index_select(
        0,
        selected.coefficient_positions,
    )
    return selected_documents.bincount(
        minlength=complete.document_offsets.shape[0] - 1
    )


def realize_basis_selection(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    complete_coefficient_energy: torch.Tensor,
    selected: BasisRefinementSelection,
) -> RealizedBasisRejection:
    """Restrict complete rows by one already-realized graph selection."""

    coefficient_positions = selected.coefficient_positions
    graph = induced_refinement_graph(intrinsic_graph, selected)
    documents = complete.document_ids.index_select(0, coefficient_positions)
    document_count = complete.document_offsets.shape[0] - 1
    document_counts = torch.bincount(documents, minlength=document_count)
    nodes = graph.index.coefficient_node_positions
    rows = PackedBasisRows(
        values=complete.values.index_select(0, coefficient_positions),
        addresses=complete.addresses.index_select(0, coefficient_positions),
        root_span_positions=graph.index.node_root_span_positions.index_select(
            0,
            nodes,
        ),
        refinement_stages=graph.index.node_stages.index_select(0, nodes),
        refinement_node_positions=nodes,
        complete_row_positions=complete.complete_row_positions.index_select(
            0,
            coefficient_positions,
        ),
        valid_counts=complete.valid_counts.index_select(
            0,
            coefficient_positions,
        ),
        document_ids=documents,
        document_offsets=torch.cat(
            (document_counts.new_zeros(1), document_counts.cumsum(0))
        ),
    )
    retained_energy = complete_coefficient_energy.new_zeros(document_count)
    retained_energy.index_add_(
        0,
        documents,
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
    return RealizedBasisRejection(
        rows=rows,
        graph=graph,
        retained_coefficient_energy=retained_energy,
        document_row_counts=document_counts,
    )


def realize_basis_rejection(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    complete_coefficient_energy: torch.Tensor,
    policy: BasisRejectionPolicy,
) -> RealizedBasisRejection:
    """Restrict one complete coefficient relation by its declared graph policy."""

    return realize_basis_selection(
        complete,
        intrinsic_graph,
        complete_coefficient_energy,
        select_refinement_nodes(
            intrinsic_graph,
            critical_epsilon=policy.critical_epsilon,
            child_logit_tail_mass=policy.child_logit_tail_mass,
        ),
    )


__all__ = [
    "RealizedBasisRejection",
    "basis_policy_row_budgets",
    "realize_basis_rejection",
    "realize_basis_selection",
]
