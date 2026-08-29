"""One graph-policy realization for every coefficient basis."""

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .basis_refinement_graph import (
    close_refinement_node_mask,
    induced_refinement_graph,
    select_refinement_nodes,
    select_refinement_nodes_from_node_mask,
)
from .basis_rows import (
    BasisRejectionPolicy,
    BasisRefinementSelection,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)
from .refinement_rejection_pdfs import (
    cap_refinement_mask_to_row_budgets,
    refinement_rejection_log_density_from_mapping,
    sample_refinement_rejection_mask,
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


def sample_basis_rejection(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    complete_coefficient_energy: torch.Tensor,
    rejection_sampling: Mapping[str, object],
) -> RealizedBasisRejection:
    """Sample one sparsification from the declared composed density.

    The third rejection rule beside epsilon-threshold and child-logit tail
    selection: the declared configuration composes literal per-node
    log-density fields, ONE sampler draws a replayable retained mask from
    that composition, and the shared node-mask closure realizes it. Distinct
    ``sampling_seed`` values yield distinct ancestor-closed sparsifications
    of the same signal — a distribution, not a gate. Optional per-document
    ``coefficient_row_budget`` is a declared operand; nothing is inferred.

    Fragment shape:

        {"density": {"components": [...]},
         "sampling_seed": 7,
         "coefficient_row_budget": 4096}   # optional
    """

    row_energy = (
        complete.values.to(torch.float32).square()
        * (
            torch.arange(
                complete.values.shape[1],
                dtype=torch.int64,
                device=complete.values.device,
            )[None, :]
            < complete.valid_counts[:, None]
        ).to(torch.float32)
    ).sum(1)
    log_density = refinement_rejection_log_density_from_mapping(
        intrinsic_graph,
        row_energy,
        rejection_sampling["density"],
    )
    retained = close_refinement_node_mask(
        intrinsic_graph,
        sample_refinement_rejection_mask(
            intrinsic_graph,
            log_density,
            sampling_seed=int(rejection_sampling["sampling_seed"]),
        ),
    )
    match rejection_sampling:
        case {"coefficient_row_budget": (int() | float()) as budget}:
            document_count = complete.document_offsets.shape[0] - 1
            retained = cap_refinement_mask_to_row_budgets(
                intrinsic_graph,
                retained,
                log_density,
                torch.full(
                    (document_count,),
                    int(budget),
                    dtype=torch.int64,
                ),
            )
        case _:
            pass
    return realize_basis_selection(
        complete,
        intrinsic_graph,
        complete_coefficient_energy,
        select_refinement_nodes_from_node_mask(intrinsic_graph, retained),
    )


__all__ = [
    "RealizedBasisRejection",
    "basis_policy_row_budgets",
    "realize_basis_rejection",
    "realize_basis_selection",
    "sample_basis_rejection",
]
