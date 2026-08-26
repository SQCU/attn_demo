"""Arena binding and asynchronous publication for the analytic source."""

from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

import torch

from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
    PackedSparseHaarWorkspace,
    allocate_sparse_haar_workspace,
    bind_sparse_haar_producer_arena,
)
from .analytic_sparse_haar_triton import produce_analytic_sparse_haar_candidates
from .counted_capacity import reserve_counted_capacity
from .sparse_coefficient_rejection import (
    ground_truth_epsilon_measure,
    reject_sparse_coefficients,
    sampled_epsilon_threshold_predicate,
)
from .sparse_coefficient_rejection_kernels import (
    SampledEpsilonPublicationArena,
    compact_sampled_epsilon_publication,
    reserve_sampled_epsilon_publication_arena,
)
from .sparse_haar_ztc_stream import stream_sparse_haar_ground_truth_ztc
from .tree_expansion_sampling import (
    budgeted_rotated_morton_predicate,
    dyadic_tree_position_measure,
)


class Arena(NamedTuple):
    """One mutually consistent workspace, output view, and sampled arena."""

    workspace: PackedSparseHaarWorkspace
    coefficients: PackedSparseHaarCoefficients
    sampled: SampledEpsilonPublicationArena


class Lifecycle(NamedTuple):
    """The source transaction effects bound to one authoring definition."""

    acquire: Callable[[SimpleNamespace, int], tuple[SimpleNamespace, object]]
    stage: Callable[
        [SimpleNamespace, object, int], tuple[SimpleNamespace, object]
    ]
    retire: Callable[
        [SimpleNamespace, object],
        tuple[SimpleNamespace, PackedSparseHaarCoefficients],
    ]
    release: Callable[
        [SimpleNamespace, object, torch.cuda.Stream], SimpleNamespace
    ]


def allocate(
    source: SimpleNamespace,
    *,
    row_capacity: int,
    work_capacity: int,
    text_tile_capacity: int,
    text_point_capacity: int,
    document_capacity: int,
    scale_capacity: int,
) -> PackedSparseHaarWorkspace:
    """Allocate the sole counted Haar arena owned by one source slot."""

    return allocate_sparse_haar_workspace(
        source.artifact_float_values,
        row_capacity=row_capacity,
        work_capacity=work_capacity,
        text_tile_capacity=text_tile_capacity,
        text_point_capacity=text_point_capacity,
        document_capacity=document_capacity,
        maximum_scale_count=scale_capacity,
        physical_row_width=3 * source.channels * source.cells_per_brick,
        cells_per_brick=source.cells_per_brick,
    )


def bind(
    source: SimpleNamespace,
    slot: SimpleNamespace,
    staged: object,
    geometry: PackedAnalyticFieldGeometry,
    workspace: PackedSparseHaarWorkspace,
) -> Arena:
    """Return all views whose capacities must agree with one workspace."""

    count = staged.document_count
    coefficients = bind_sparse_haar_producer_arena(
        geometry,
        workspace,
        rejection_w_own=slot.device_rejection_w_own[:count],
        rejection_w_sibling_deviation=(
            slot.device_rejection_w_sibling_deviation[:count]
        ),
        rejection_w_concentration=slot.device_rejection_w_concentration[:count],
        rejection_budget=slot.device_rejection_budget[:count],
        rejection_tiebreak_seed=slot.device_rejection_tiebreak_seed[:count],
        rejection_minimum_threshold_scale=(
            source.rejection_family.minimum_threshold_scale
        ),
        rejection_budget_minimum_scale=(
            source.rejection_family.budget_minimum_scale
        ),
    )
    sampled = reserve_sampled_epsilon_publication_arena(
        slot.sampled,
        workspace.values,
        row_capacity=workspace.row_capacity,
        scale_capacity=workspace.maximum_scale_count,
        document_capacity=slot.document_capacity,
    )
    return Arena(workspace, coefficients, sampled)


def install(
    slot: SimpleNamespace,
    staged: object,
    arena: Arena,
) -> None:
    """Publish one arena product as the complete slot-capacity transition."""

    match arena:
        case Arena(workspace, coefficients, sampled):
            slot.workspace = workspace
            slot.sampled = sampled
            staged.coefficients = coefficients
            staged.coefficient_workspace = workspace
            staged.coefficient_document_count = staged.document_count
            staged.coefficient_scale_count = staged.maximum_scale_count


def run(
    source: SimpleNamespace,
    staged: object,
    slot: SimpleNamespace,
    workspace: PackedSparseHaarWorkspace,
    produce_candidates: Callable[[PackedSparseHaarWorkspace], None],
) -> PackedSparseHaarCoefficients:
    """Compose candidate production, ground truth ZTC, and sampled rejection."""

    coefficients = stream_sparse_haar_ground_truth_ztc(
        produce_candidates,
        staged.haar_operands.geometry,
        staged.coefficients,
        workspace,
    )
    return reject_sparse_coefficients(
        coefficients,
        ground_truth_epsilon_measure,
        sampled_epsilon_threshold_predicate,
        slot.sampled,
        row_count=workspace.row_capacity,
        document_count=staged.document_count,
        scale_count=staged.maximum_scale_count,
        minimum_threshold_scale=(
            source.rejection_family.minimum_threshold_scale
        ),
    )


def publish(
    source: SimpleNamespace,
    staged: object,
) -> None:
    """Replay one captured candidate→ZTC→rejection composition."""

    slot = source.slots[staged.slot_index]
    workspace = slot.workspace
    produce_candidates = partial(
        produce_analytic_sparse_haar_candidates,
        staged.haar_operands,
        expansion_measure=dyadic_tree_position_measure,
        expansion_predicate=budgeted_rotated_morton_predicate,
    )
    body = partial(
        run,
        source,
        staged,
        slot,
        workspace,
        produce_candidates,
    )
    signature = (
        id(workspace),
        slot.sampled.values.data_ptr(),
        slot.device_source_bytes.data_ptr(),
        slot.device_integer_values.data_ptr(),
        staged.document_count,
        staged.maximum_scale_count,
    )

    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        if slot.production_graph_signature != signature:
            body()
            source.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                stream=source.stream,
                capture_error_mode="thread_local",
            ):
                graph_output = body()
            slot.production_graph = graph
            slot.production_graph_output = graph_output
            slot.production_graph_signature = signature
        else:
            slot.production_graph.replay()
        staged.coefficients = slot.production_graph_output
        slot.host_status.copy_(workspace.status, non_blocking=True)
        slot.host_logical_row_count.copy_(
            staged.coefficients.logical_row_count, non_blocking=True
        )
        slot.host_required_row_capacity.copy_(
            workspace.required_row_capacity, non_blocking=True
        )
        slot.host_required_work_capacity.copy_(
            workspace.required_work_capacity, non_blocking=True
        )
        slot.host_required_text_tile_capacity.copy_(
            workspace.required_text_tile_capacity, non_blocking=True
        )
        slot.host_required_text_point_capacity.copy_(
            workspace.required_text_point_capacity, non_blocking=True
        )
        slot.status_event.record(source.stream)


def compose(
    allocate_slot: Callable[[SimpleNamespace, int], SimpleNamespace],
    author: Callable[[SimpleNamespace, object], bool],
    grow: Callable[[SimpleNamespace, object], None],
) -> Lifecycle:
    """Bind one authoring definition to the shared asynchronous transaction."""

    def reserve_documents(
        source: SimpleNamespace,
        slot_index: int,
        count: int,
    ) -> SimpleNamespace:
        slot = source.slots[slot_index]
        if count <= slot.document_capacity:
            return slot
        capacity = max(count, slot.document_capacity * 2)
        with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
            grown = allocate_slot(source, capacity)
        source.slots[slot_index] = grown
        source.stages[slot_index].sample_ids = grown.sample_ids
        return grown

    def author_until_ready(source: SimpleNamespace, staged: object) -> None:
        while not author(source, staged):
            grow(source, staged)

    def acquire(
        source: SimpleNamespace,
        document_count: int,
    ) -> tuple[SimpleNamespace, object]:
        index = source.next_slot
        slot = source.slots[index]
        reusing_slot = slot.acquired
        if reusing_slot:
            if document_count > slot.document_capacity:
                slot.reuse_event.synchronize()
            else:
                source.stream.wait_event(slot.reuse_event)
        slot = reserve_documents(source, index, document_count)
        slot.acquired = True
        source.next_slot = (index + 1) % len(source.slots)
        staged = source.stages[index]
        staged.sample_ids = slot.sample_ids[:document_count]
        staged.document_count = document_count
        staged.maximum_scale_count = 0
        staged.pattern_scene = None
        staged.pattern_continuation = None
        staged.haar_operands = None
        staged.coefficients = None
        staged.pages = None
        staged.reusing_slot = reusing_slot
        return source, staged

    def stage(
        source: SimpleNamespace,
        staged: object,
        maximum_scale_count: int,
    ) -> tuple[SimpleNamespace, object]:
        staged.maximum_scale_count = maximum_scale_count
        slot = source.slots[staged.slot_index]
        if (
            maximum_scale_count > slot.workspace.maximum_scale_count
            or staged.document_count > slot.workspace.document_capacity
        ):
            if staged.reusing_slot:
                slot.reuse_event.synchronize()
            with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
                slot.workspace = allocate(
                    source,
                    row_capacity=slot.workspace.row_capacity,
                    work_capacity=slot.workspace.work_capacity,
                    text_tile_capacity=slot.workspace.text_tile_capacity,
                    text_point_capacity=slot.workspace.text_point_capacity,
                    document_capacity=max(
                        staged.document_count,
                        slot.workspace.document_capacity * 2,
                    ),
                    scale_capacity=max(
                        maximum_scale_count,
                        slot.workspace.maximum_scale_count * 2,
                    ),
                )
        author_until_ready(source, staged)
        publish(source, staged)
        return source, staged

    def retire(
        source: SimpleNamespace,
        staged: object,
    ) -> tuple[SimpleNamespace, PackedSparseHaarCoefficients]:
        slot = source.slots[staged.slot_index]
        while True:
            slot.status_event.synchronize()
            status = int(slot.host_status)
            match status:
                case 0:
                    row_count = int(slot.host_logical_row_count)
                    staged.coefficients = compact_sampled_epsilon_publication(
                        staged.coefficients, row_count
                    )
                    return source, staged.coefficients
                case _ if status & 128:
                    with torch.cuda.device(source.device), torch.cuda.stream(
                        source.stream
                    ):
                        slot.integer_capacity = max(
                            2, slot.integer_capacity * 2
                        )
                        slot.device_integer_values = torch.empty(
                            slot.integer_capacity,
                            dtype=torch.int64,
                            device=source.device,
                        )
                    author_until_ready(source, staged)
                    publish(source, staged)
                case _ if status & 2:
                    raise RuntimeError(
                        "analytic source program contains an unknown kind"
                    )
                case _ if status & 4:
                    raise RuntimeError(
                        "analytic source partition stack is shallower than geometry"
                    )
                case _:
                    current = slot.workspace
                    with torch.cuda.device(source.device), torch.cuda.stream(
                        source.stream
                    ):
                        replacement = allocate(
                            source,
                            row_capacity=(
                                reserve_counted_capacity(
                                    int(slot.host_required_row_capacity)
                                )
                                if status & 16
                                else current.row_capacity
                            ),
                            work_capacity=(
                                reserve_counted_capacity(
                                    int(slot.host_required_work_capacity)
                                )
                                if status & (1 | 32)
                                else current.work_capacity
                            ),
                            text_tile_capacity=(
                                reserve_counted_capacity(
                                    int(slot.host_required_text_tile_capacity)
                                )
                                if status & 8
                                else current.text_tile_capacity
                            ),
                            text_point_capacity=(
                                reserve_counted_capacity(
                                    int(slot.host_required_text_point_capacity)
                                )
                                if status & 64
                                else current.text_point_capacity
                            ),
                            document_capacity=current.document_capacity,
                            scale_capacity=current.maximum_scale_count,
                        )
                    install(
                        slot,
                        staged,
                        bind(
                            source,
                            slot,
                            staged,
                            staged.haar_operands.geometry,
                            replacement,
                        ),
                    )
                    publish(source, staged)

    def release(
        source: SimpleNamespace,
        staged: object,
        consumer_stream: torch.cuda.Stream,
    ) -> SimpleNamespace:
        source.slots[staged.slot_index].reuse_event.record(consumer_stream)
        return source

    return Lifecycle(acquire, stage, retire, release)


__all__ = [
    "Arena",
    "Lifecycle",
    "allocate",
    "bind",
    "compose",
    "install",
    "publish",
]
