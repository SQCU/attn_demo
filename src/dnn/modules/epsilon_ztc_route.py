"""Shared A/B field sampling over an existing coefficient carrier."""

from __future__ import annotations

from typing import NamedTuple

import torch
from quack.sparse_tree_policy import sample_sparse_tree_policy_masks_out

from src.data.sparse_multilod import SparseTreeExecution, SparseTreeRoute

from .counted_epsilon_ztc_route_selected import publish_counted_selected_route
from .counted_epsilon_ztc_route_supervision import counted_route_supervision
from .counted_epsilon_ztc_route_workspace import (
    CountedEpsilonZTCRouteWorkspace,
)
from .epsilon_ztc_field_types import ContinuousEpsilonZTCField
from .epsilon_ztc_sample_weighting import EpsilonZTCSampleWeighting


class CountedEpsilonZTCRoute(NamedTuple):
    """One carrier-bounded sampled route and its direct field supervision."""

    route: SparseTreeRoute
    execution: SparseTreeExecution
    nll_sum: torch.Tensor | None
    correct_count: torch.Tensor | None
    supervised_count: torch.Tensor | None


def counted_route_from_workspace(
    workspace: CountedEpsilonZTCRouteWorkspace,
    *,
    document_count: int,
    scale_count: int,
    nll_sum: torch.Tensor | None,
    correct_count: torch.Tensor | None,
    supervised_count: torch.Tensor | None,
) -> CountedEpsilonZTCRoute:
    """Expose one already-published route without changing its semantics."""

    route = SparseTreeRoute(
        successor_masks=workspace.route_successor_masks[: workspace.row_capacity],
        document_ids=workspace.route_document_ids[: workspace.row_capacity],
        scale_ids=workspace.route_scale_ids[: workspace.row_capacity],
        ordinals=workspace.route_ordinals[: workspace.row_capacity],
        logical_row_count=workspace.logical_row_count,
        scale_offsets=workspace.scale_offsets[: scale_count + 1],
        scale_document_offsets=workspace.scale_document_offsets[
            :scale_count, : document_count + 1
        ],
        root_capacities=workspace.root_capacities[:document_count],
    )
    execution = SparseTreeExecution(
        document_ids=workspace.route_document_ids[: workspace.row_capacity],
        scale_ids=workspace.route_scale_ids[: workspace.row_capacity],
        ordinals=workspace.route_ordinals[: workspace.row_capacity],
        logical_row_count=workspace.logical_row_count,
        scale_offsets=workspace.scale_offsets[: scale_count + 1],
        scale_document_offsets=workspace.scale_document_offsets[
            :scale_count, : document_count + 1
        ],
        content_document_offsets=workspace.content_document_offsets[
            : document_count + 1
        ],
        source_to_sequence=workspace.source_to_sequence,
        sequence_index_base=0,
        sequence_scale_ids=workspace.sequence_scale_ids,
        sequence_ordinals=workspace.sequence_ordinals,
    )
    return CountedEpsilonZTCRoute(
        route=route,
        execution=execution,
        nll_sum=nll_sum,
        correct_count=correct_count,
        supervised_count=supervised_count,
    )


def _sample_carrier_program(
    *,
    sample_weighting: EpsilonZTCSampleWeighting,
    workspace: CountedEpsilonZTCRouteWorkspace,
    supervision_field: ContinuousEpsilonZTCField,
    log_relative_epsilon: torch.Tensor,
    target_documents: torch.Tensor,
    target_scales: torch.Tensor,
    target_ordinals: torch.Tensor,
    target_successor_masks: torch.Tensor,
    target_source_to_sequence: torch.Tensor,
    selected_successor_masks: torch.Tensor,
    target_count: torch.Tensor,
    root_capacities: torch.Tensor,
    estimator_selections: torch.Tensor,
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    rejection_budget: torch.Tensor,
    rejection_rng_state: torch.Tensor,
    active_scale_count: torch.Tensor,
    minimum_threshold_scale: torch.Tensor,
    budget_minimum_scale: torch.Tensor,
    scale_count: int,
) -> None:
    """The host-scheduled sampling program: writes caller-owned route storage."""

    with torch.no_grad():
        document_count = estimator_selections.shape[0]
        workspace.publication.active_document_count.fill_(document_count)
        active_documents = workspace.publication.active_documents[
            :document_count
        ]
        published_budgets = workspace.publication.rejection_budget[
            :document_count
        ]
        sample_weighting.publish_document_budgets(
            active_documents=active_documents,
            supplied_budgets=rejection_budget,
            minimum_scale=budget_minimum_scale,
            root_capacities=root_capacities,
            document_count=workspace.publication.active_document_count,
            rng_state=rejection_rng_state,
            output_budgets=published_budgets,
        )
        sample_sparse_tree_policy_masks_out(
            sample_weighting.tree_function,
            sample_weighting.tree_operands(
                field=supervision_field,
                source_to_sequence=target_source_to_sequence,
                estimator_selections=estimator_selections,
                active_documents=active_documents,
                document_log_epsilon=log_relative_epsilon,
                w_own=rejection_w_own,
                w_sibling_deviation=rejection_w_sibling_deviation,
                w_concentration=rejection_w_concentration,
                minimum_threshold_scale=minimum_threshold_scale,
                published_budgets=published_budgets,
                budget_minimum_scale=budget_minimum_scale,
            ),
            target_scales,
            target_documents,
            target_ordinals,
            target_successor_masks,
            target_count,
            document_count,
            rejection_rng_state,
            active_scale_count,
            selected_successor_masks,
            workspace.rejection_candidate_counts,
        )
        publish_counted_selected_route(
            workspace,
            source_document_ids=target_documents,
            source_scale_ids=target_scales,
            source_ordinals=target_ordinals,
            source_logical_row_count=target_count,
            selected_successor_masks=(
                selected_successor_masks
            ),
            document_count=estimator_selections.shape[0],
            scale_count=scale_count,
        )


# ---------------------------------------------------------------------------
# Compile-visible boundary for the sampling program.
#
# The program is a host-scheduled sequence of cute-compiled policy kernels and
# Triton publications that write caller-owned route storage under no_grad.
# Under torch.compile it is one opaque mutating custom op over the flattened
# tensor leaves of its operands; non-tensor operands (the weighting function,
# capacities, structure) are captured in a context registry keyed by an
# integer handle that dynamo guards on.  Everything after it (the route views)
# is ordinary traced code, so the whole forward can be captured without a
# graph break.
# ---------------------------------------------------------------------------

_SAMPLER_CONTEXTS: dict[int, tuple[object, list[object], list[bool]]] = {}
_SAMPLER_HANDLES: dict[tuple[object, ...], int] = {}


def _sampler_key(value: object) -> object:
    """Structural key of one sampler operand tree, traceable by dynamo.

    Tensors contribute only their presence; NamedTuples, tuples, lists and
    dicts their shape; primitives their value; other objects (the weighting
    function, the field) their identity.  No ``TreeSpec`` is stringified, so
    strict export traces this as plain Python.
    """

    if isinstance(value, torch.Tensor):
        return "T"
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_sampler_key(item) for item in value))
    if isinstance(value, dict):
        return ("dict", tuple((name, _sampler_key(item)) for name, item in value.items()))
    if isinstance(value, (int, float, bool, str, type(None))):
        return value
    return id(value)


def _sampler_flatten(arguments: dict[str, object]) -> tuple[list[torch.Tensor], int]:
    from torch.utils import _pytree as pytree

    key = _sampler_key(arguments)
    handle = _SAMPLER_HANDLES.get(key)
    if handle is None:
        leaves, spec = pytree.tree_flatten(arguments)
        is_tensor = [isinstance(leaf, torch.Tensor) for leaf in leaves]
        constants = [leaf for leaf in leaves if not isinstance(leaf, torch.Tensor)]
        handle = len(_SAMPLER_HANDLES)
        _SAMPLER_HANDLES[key] = handle
        _SAMPLER_CONTEXTS[handle] = (spec, constants, is_tensor)
    tensors = [leaf for leaf in pytree.tree_leaves(arguments) if isinstance(leaf, torch.Tensor)]
    return tensors, handle


def _sampler_unflatten(tensors: list[torch.Tensor], handle: int) -> dict[str, object]:
    from torch.utils import _pytree as pytree

    spec, constants, is_tensor = _SAMPLER_CONTEXTS[handle]
    tensor_iter = iter(tensors)
    constant_iter = iter(constants)
    leaves = [next(tensor_iter) if flag else next(constant_iter) for flag in is_tensor]
    return pytree.tree_unflatten(leaves, spec)


@torch.library.custom_op(
    "attn_demo_route::sample_carrier_program", mutates_args=("tensors",)
)
def _op_sample_carrier_program(tensors: list[torch.Tensor], handle: int) -> None:
    _sample_carrier_program(**_sampler_unflatten(tensors, handle))


@_op_sample_carrier_program.register_fake
def _(tensors, handle) -> None:
    return None


def sample_counted_epsilon_ztc_carrier(
    *,
    sample_weighting: EpsilonZTCSampleWeighting,
    workspace: CountedEpsilonZTCRouteWorkspace,
    supervision_field: ContinuousEpsilonZTCField,
    log_relative_epsilon: torch.Tensor,
    target_route: SparseTreeRoute,
    target_execution: SparseTreeExecution,
    target_log_critical_epsilon: torch.Tensor,
    estimator_selections: torch.Tensor,
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    rejection_budget: torch.Tensor,
    rejection_rng_state: torch.Tensor,
    active_scale_count: torch.Tensor,
    minimum_threshold_scale: torch.Tensor,
    budget_minimum_scale: torch.Tensor,
    scale_count: int,
) -> CountedEpsilonZTCRoute:
    """Evaluate supervision, sample its PDF, then compact the input carrier.

    This is the complete shared A/B operation.  It cannot invent a Morton
    address, load another coefficient, grow a frontier, or choose a workspace.
    The estimator returns the field; the staged task operands control sampling;
    publication only removes rows from ``target_route``.
    """

    carrier_capacity = min(
        workspace.source_row_capacity,
        target_route.document_ids.shape[0],
        target_route.scale_ids.shape[0],
        target_route.ordinals.shape[0],
        target_route.successor_masks.shape[0],
        target_execution.source_to_sequence.shape[0],
        target_log_critical_epsilon.shape[0],
    )
    target_documents = target_route.document_ids[:carrier_capacity]
    target_scales = target_route.scale_ids[:carrier_capacity]
    target_ordinals = target_route.ordinals[:carrier_capacity]
    target_successor_masks = target_route.successor_masks[:carrier_capacity]
    target_source_to_sequence = target_execution.source_to_sequence[
        :carrier_capacity
    ]
    selected_successor_masks = workspace.selected_scale_major_masks[
        :carrier_capacity
    ]
    target_log_critical_epsilon = target_log_critical_epsilon[
        :carrier_capacity
    ]
    target_count = target_route.logical_row_count
    nll_sum, correct_count, supervised_count = counted_route_supervision(
        supervision_field.log_critical_epsilon,
        supervision_field.precision,
        target_source_to_sequence,
        log_relative_epsilon,
        target_documents,
        target_log_critical_epsilon,
        target_count,
        workspace.mask,
    )
    program_arguments = dict(
        sample_weighting=sample_weighting,
        workspace=workspace,
        supervision_field=supervision_field,
        log_relative_epsilon=log_relative_epsilon,
        target_documents=target_documents,
        target_scales=target_scales,
        target_ordinals=target_ordinals,
        target_successor_masks=target_successor_masks,
        target_source_to_sequence=target_source_to_sequence,
        selected_successor_masks=selected_successor_masks,
        target_count=target_count,
        root_capacities=target_route.root_capacities,
        estimator_selections=estimator_selections,
        rejection_w_own=rejection_w_own,
        rejection_w_sibling_deviation=rejection_w_sibling_deviation,
        rejection_w_concentration=rejection_w_concentration,
        rejection_budget=rejection_budget,
        rejection_rng_state=rejection_rng_state,
        active_scale_count=active_scale_count,
        minimum_threshold_scale=minimum_threshold_scale,
        budget_minimum_scale=budget_minimum_scale,
        scale_count=scale_count,
    )
    # Registering the context eagerly means the traced path only performs a
    # dictionary lookup on constants.
    tensors, handle = _sampler_flatten(program_arguments)
    if torch.compiler.is_compiling():
        torch.ops.attn_demo_route.sample_carrier_program(tensors, handle)
    else:
        _sample_carrier_program(**program_arguments)
    return counted_route_from_workspace(
        workspace,
        document_count=estimator_selections.shape[0],
        scale_count=scale_count,
        nll_sum=nll_sum,
        correct_count=correct_count,
        supervised_count=supervised_count,
    )


def epsilon_ztc_field_positions(
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact scale/Morton coordinates independent of route density."""

    return scale_ids, ordinals


__all__ = [
    "CountedEpsilonZTCRoute",
    "counted_route_from_workspace",
    "epsilon_ztc_field_positions",
    "sample_counted_epsilon_ztc_carrier",
]
