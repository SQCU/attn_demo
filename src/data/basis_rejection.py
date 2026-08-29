"""One graph-policy realization for every coefficient basis."""

from collections.abc import Mapping
from typing import NamedTuple, TypeAlias

import torch

from .basis_refinement_graph import (
    close_refinement_node_mask,
    induced_refinement_graph,
    select_refinement_nodes,
    select_refinement_nodes_from_node_mask,
)
from .basis_rows import (
    live_row_energy,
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


TaskBasisSelection: TypeAlias = "BasisRejectionPolicy | Mapping[str, object]"


class RealizedBasisRejection(NamedTuple):
    rows: PackedBasisRows
    graph: PackedBasisRefinementGraph
    retained_coefficient_energy: torch.Tensor
    document_row_counts: torch.Tensor


def basis_policy_row_budgets(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    policy: TaskBasisSelection,
) -> torch.Tensor:
    """Lower one shared selection law to a row ceiling per document."""

    document_count = complete.document_offsets.shape[0] - 1
    match policy:
        case BasisRejectionPolicy():
            selected = select_refinement_nodes(
                intrinsic_graph,
                critical_epsilon=policy.critical_epsilon,
                child_logit_tail_mass=policy.child_logit_tail_mass,
            )
            selected_documents = complete.document_ids.index_select(
                0,
                selected.coefficient_positions,
            )
            return selected_documents.bincount(minlength=document_count)
        case {"coefficient_row_budget": (int() | float()) as budget}:
            return torch.full(
                (document_count,),
                int(budget),
                dtype=torch.int64,
                device=complete.document_offsets.device,
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis selection law {unsupported!r}"
            )


def selection_epsilon_and_tail(
    selection: TaskBasisSelection,
) -> tuple[float, float]:
    """The declared (epsilon, tail-mass) coordinates of one selection law.

    Under the sampling law the epsilon coordinate is the own-magnitude
    component's declared critical-epsilon location — the family's one
    epsilon operand; tail mass is not a sampling-law coordinate and is
    recorded as zero.
    """

    match selection:
        case BasisRejectionPolicy():
            return float(selection.critical_epsilon), float(
                selection.child_logit_tail_mass
            )
        case {"density": {"components": [*components]}}:
            for component in components:
                match component:
                    case {
                        "density": "own_magnitude_v1",
                        "critical_epsilon": (int() | float()) as epsilon,
                    }:
                        return float(epsilon), 0.0
                    case _:
                        pass
            raise ValueError(
                "sampling selection declares no own-magnitude epsilon "
                "location"
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis selection law {unsupported!r}"
            )


def realize_task_basis_selection(
    complete: PackedBasisRows,
    intrinsic_graph: PackedBasisRefinementGraph,
    complete_coefficient_energy: torch.Tensor,
    selection: TaskBasisSelection,
) -> RealizedBasisRejection:
    """Realize the ONE declared selection law shared by every source.

    A mapping declares the universal composed-PDF rejection sampler with
    its budget (`sample_basis_rejection`): fine-to-coarse, ancestor-closed,
    scale-free — coarse content survives whenever anything survives. The
    threshold policy is the deterministic large-weight limit of the same
    family, retained for identity-policy evaluation replays.
    """

    match selection:
        case BasisRejectionPolicy():
            return realize_basis_rejection(
                complete,
                intrinsic_graph,
                complete_coefficient_energy,
                selection,
            )
        case Mapping():
            return sample_basis_rejection(
                complete,
                intrinsic_graph,
                complete_coefficient_energy,
                selection,
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis selection law {unsupported!r}"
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
        live_row_energy(rows.values, rows.valid_counts),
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

    row_energy = live_row_energy(
        complete.values,
        complete.valid_counts,
    )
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
                    device=complete.document_offsets.device,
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
    "TaskBasisSelection",
    "realize_task_basis_selection",
    "selection_epsilon_and_tail",
    "basis_policy_row_budgets",
    "realize_basis_rejection",
    "realize_basis_selection",
    "sample_basis_rejection",
]
