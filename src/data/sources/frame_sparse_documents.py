"""Encoded-video source using DLPack surfaces and shared sparse Haar."""

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
import math
from threading import Event
from types import SimpleNamespace

import torch

from src.data.analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
    PackedSparseHaarWorkspace,
    allocate_sparse_haar_workspace,
    bind_sparse_haar_producer_arena,
)
from src.data.counted_capacity import reserve_counted_capacity
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.raster_child_moments_cute import (
    allocate_raster_child_moment_workspace,
)
from src.data.source_epsilon_sampling_triton import (
    fill_source_epsilon_schedule,
)
from src.data.sparse_coefficient_rejection import (
    compile_ground_truth_epsilon_rejection,
    reject_sparse_coefficients,
)
from src.data.sparse_frame_transcoder import (
    RasterSparseHaarSourceOperands,
    MomentSparseHaarTransformOperands,
    prepare_raster_sparse_haar_source,
    produce_moment_sparse_haar_candidates,
)
from src.data.sparse_haar_retention import (
    allocate_retained_sparse_haar_coefficients,
    retain_sparse_haar_coefficients,
)
from src.data.sparse_raster_work_relation import (
    compile_raster_work_relation,
)
from src.data.sparse_haar_ztc_stream import (
    CompiledSparseHaarTransform,
    SparseHaarZTCInputStream,
    stream_sparse_haar_ground_truth_ztc,
)
from src.data.sparse_haar_moment_relation import (
    HaarCoefficientMomentContinuation,
    HaarCoefficientMomentRelation,
)
from src.data.video_device_transport import (
    decode_device_video_batch,
    open_device_video_transport,
    plan_device_video_transport,
    release_device_video_batch,
    scheduled_video_batch_ordinal,
)
from src.data.video_manifest import load_video_population
from src.data.sparse_coefficient_rejection_kernels import (
    RejectionFamilyConfiguration,
    allocate_sampled_epsilon_publication_arena,
    compact_sampled_epsilon_publication,
    draw_rejection_operands,
    reserve_sampled_epsilon_publication_arena,
)


FRAME_KIND = 3
PROVENANCE_WIDTH = 16


_FrameSlot = SimpleNamespace


class StagedFrameSparseBatch:
    def __init__(
        self,
        slot_index: int,
        sample_ids: torch.Tensor,
        document_count: int,
    ) -> None:
        self.slot_index = slot_index
        self.sample_ids = sample_ids
        self.document_count = document_count
        self.maximum_scale_count = 0
        self.haar_stream: SparseHaarZTCInputStream | None = None
        self.haar_relation: HaarCoefficientMomentRelation | None = None
        self.haar_continuation: HaarCoefficientMomentContinuation | None = None
        self.coefficients: PackedSparseHaarCoefficients | None = None
        self.reusing_slot = False
        self.decode_future = None
        self.decode_ordinal = -1
        self.frame_surfaces: tuple[torch.Tensor, ...] = ()
        self.prefetch_ordinal = -1
        self.retained_slot = None
        self.retained_future = None


FrameSparseDocumentsSource = SimpleNamespace


def statistics(
    source: FrameSparseDocumentsSource,
    coefficients: PackedSparseHaarCoefficients,
    document_row_counts: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {
        "frame_document_sparse_rows": document_row_counts,
        "frame_mean_sparse_rows": document_row_counts.to(
            torch.float32
        ).mean(),
    }


def _mapping(values: object) -> Mapping[str, object]:
    return values if isinstance(values, Mapping) else vars(values)


def _empty_slot(
    source: FrameSparseDocumentsSource,
    document_capacity: int | None = None,
) -> _FrameSlot:
    device = source.device
    stream = source.transform_stream
    documents = document_capacity or source.initial_document_capacity
    scales = source.initial_scale_capacity
    row_width = 3 * source.channels * source.cells_per_brick
    reference = torch.empty(0, dtype=source.dtype, device=device)
    workspace = allocate_sparse_haar_workspace(
        reference,
        row_capacity=source.initial_row_capacity,
        work_capacity=source.initial_work_capacity,
        text_tile_capacity=1,
        text_point_capacity=1,
        document_capacity=documents,
        maximum_scale_count=scales,
        physical_row_width=row_width,
        cells_per_brick=source.cells_per_brick,
    )
    host_i64 = dict(dtype=torch.int64, device="cpu", pin_memory=True)
    released = Event()
    released.set()
    return _FrameSlot(
        stream=stream,
        sample_ids=torch.empty(documents, **host_i64),
        host_source_artifact_ids=torch.empty(documents, **host_i64),
        host_raster_pointers=torch.empty(documents, **host_i64),
        host_image_sizes=torch.empty(documents, 2, **host_i64),
        host_levels=torch.empty(documents, **host_i64),
        raster_pointers=torch.empty(documents, dtype=torch.int64, device=device),
        image_sizes=torch.empty(documents, 2, dtype=torch.int64, device=device),
        levels=torch.empty(documents, dtype=torch.int64, device=device),
        active_document_count=torch.zeros((), dtype=torch.int64, device=device),
        active_scale_count=torch.zeros((), dtype=torch.int64, device=device),
        device_sample_ids=torch.empty(documents, dtype=torch.int64, device=device),
        relative_epsilon=torch.empty(documents, dtype=torch.float32, device=device),
        analysis_relative_epsilon=torch.empty(
            documents, dtype=torch.float32, device=device
        ),
        log_relative_epsilon=torch.empty(documents, dtype=torch.float32, device=device),
        rejection_w_own=torch.empty(documents, dtype=torch.float32, device=device),
        rejection_w_sibling_deviation=torch.empty(
            documents, dtype=torch.float32, device=device
        ),
        rejection_w_concentration=torch.empty(
            documents, dtype=torch.float32, device=device
        ),
        rejection_budget=torch.empty(documents, dtype=torch.int64, device=device),
        rejection_tiebreak_seed=torch.empty(
            documents, dtype=torch.int64, device=device
        ),
        source_artifact_ids=torch.empty(documents, dtype=torch.int64, device=device),
        provenance=torch.empty(documents, 2, dtype=torch.int64, device=device),
        provenance_offsets=(
            torch.arange(documents + 1, dtype=torch.int64, device=device)
            * PROVENANCE_WIDTH
        ),
        support_document_ids=torch.arange(
            documents, dtype=torch.int64, device=device
        ),
        support_bounds=torch.zeros(
            documents, 4, dtype=torch.int64, device=device
        ),
        source_kind_ids=torch.full(
            (documents,), FRAME_KIND, dtype=torch.int64, device=device
        ),
        work_group_ids=torch.empty(0, dtype=torch.int64, device=device),
        work_local_units=torch.empty(0, dtype=torch.int64, device=device),
        work_group_offsets=torch.empty(1, dtype=torch.int64, device=device),
        moments=allocate_raster_child_moment_workspace(
            reference,
            brick_capacity=1,
            cells_per_brick=source.cells_per_brick,
            channels=source.channels,
            document_capacity=documents,
        ),
        work_relation_scale_count=-1,
        workspace=workspace,
        sampled=allocate_sampled_epsilon_publication_arena(
            workspace.values,
            row_capacity=source.initial_row_capacity,
            scale_capacity=scales,
            document_capacity=documents,
        ),
        host_status=torch.empty((), dtype=torch.int32, pin_memory=True),
        host_logical_row_count=torch.empty((), dtype=torch.int64, pin_memory=True),
        host_required_row_capacity=torch.empty(
            (), dtype=torch.int64, pin_memory=True
        ),
        host_required_work_capacity=torch.empty(
            (), dtype=torch.int64, pin_memory=True
        ),
        completion=torch.cuda.Event(blocking=False),
        reuse=torch.cuda.Event(blocking=False),
        released=released,
        document_capacity=documents,
        acquired=False,
    )


def _retained_row_capacity(source: FrameSparseDocumentsSource) -> int:
    bounds = source.rejection_family.budget_bounds
    if bounds is None:
        return source.initial_row_capacity
    return max(
        source.initial_row_capacity,
        source.initial_document_capacity * max(int(bounds[1]), 1),
    )


def _empty_retained_slot(source: FrameSparseDocumentsSource):
    publication = allocate_retained_sparse_haar_coefficients(
        torch.empty(0, dtype=source.dtype, device=source.device),
        row_capacity=_retained_row_capacity(source),
        row_width=3 * source.channels * source.cells_per_brick,
        document_capacity=source.initial_document_capacity,
        scale_capacity=source.initial_scale_capacity,
        source_parameter_byte_capacity=(
            source.initial_document_capacity * PROVENANCE_WIDTH
        ),
        channels=source.channels,
        cells_per_brick=source.cells_per_brick,
        rejection_minimum_threshold_scale=(
            source.rejection_family.minimum_threshold_scale
        ),
        rejection_budget_minimum_scale=(
            source.rejection_family.budget_minimum_scale
        ),
    )
    released = Event()
    released.set()
    return SimpleNamespace(
        publication=publication,
        ready=torch.cuda.Event(blocking=False),
        reuse=torch.cuda.Event(blocking=False),
        released=released,
        acquired=False,
        ordinal=-1,
    )


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    rejection_configuration: RejectionFamilyConfiguration,
) -> FrameSparseDocumentsSource:
    values = _mapping(config)
    workspace = _mapping(values["workspace"])
    depth = _mapping(values["scale_depth"])
    schedule = _mapping(values["relative_epsilon_schedule"])
    anchors = tuple(float(value) for value in schedule["anchors"])
    populations = tuple(
        load_video_population(
            str(_mapping(population)["manifest"]),
            str(_mapping(population)["media_root"]),
        )
        for population in values["video_populations"]
    )
    source = FrameSparseDocumentsSource(
        device=device,
        transform_stream=torch.cuda.Stream(device=device),
        slots=(),
        stages=(),
        video_transport=open_device_video_transport(
            device=device,
            populations=populations,
            population_stride=int(values["population_stride"]),
            decode_span=int(values["decode_span"]),
            decoder_cache_size=int(values["decoder_cache_size"]),
            decode_worker_count=int(values["decode_worker_count"]),
            decode_batch_group_size=int(values["decode_batch_group_size"]),
            sampling_seed=int(values["video_sampling_seed"]),
        ),
        target_coarsest_dimension=int(depth["target_coarsest_dimension"]),
        minimum_levels=int(depth["minimum_levels"]),
        channels=int(values["channels"]),
        cells_per_brick=serialization.cells_per_brick,
        dtype=getattr(torch, str(values["dtype"])),
        input_scale=float(values["input_scale"]),
        epsilon_sampling_seed=int(schedule["sampling_seed"]),
        epsilon_anchor_probability=float(schedule["anchor_probability"]),
        epsilon_minimum_log2=math.log2(float(schedule["minimum"])),
        epsilon_maximum_log2=math.log2(float(schedule["maximum"])),
        epsilon_anchors=torch.tensor(anchors, dtype=torch.float32, device=device),
        rejection_family=rejection_configuration,
        initial_row_capacity=int(workspace["initial_row_capacity"]),
        initial_work_capacity=int(workspace["initial_work_capacity"]),
        initial_document_capacity=int(workspace["initial_document_capacity"]),
        initial_scale_capacity=int(workspace["initial_scale_capacity"]),
    )
    source.slots = (_empty_slot(source), _empty_slot(source))
    source.stages = tuple(
        StagedFrameSparseBatch(index, slot.sample_ids[:0], 0)
        for index, slot in enumerate(source.slots)
    )
    host_i64 = dict(dtype=torch.int64, device="cpu", pin_memory=True)
    source.consumer_stages = tuple(
        StagedFrameSparseBatch(
            index,
            torch.empty(source.initial_document_capacity, **host_i64)[:0],
            0,
        )
        for index in range(2)
    )
    source.next_consumer_slot = 0
    source.prefetch_ring_size = (
        len(source.video_transport.workers)
        * source.video_transport.decode_batch_group_size
    )
    source.retained_slots = tuple(
        _empty_retained_slot(source)
        for _index in range(source.prefetch_ring_size)
    )
    source.prefetch_executor = ThreadPoolExecutor(
        max_workers=2,
        thread_name_prefix="sparse-frame-transcode",
    )
    source.prefetch_futures = [None] * source.prefetch_ring_size
    source.prefetch_ordinals = [-1] * source.prefetch_ring_size
    source.prefetch_batch_count = 0
    source.prefetch_scale_count = 0
    current = torch.cuda.current_stream(device)
    for slot in source.slots:
        slot.stream.wait_stream(current)
    return source


def _acquire_transform_batch(
    source: FrameSparseDocumentsSource,
    document_count: int,
    slot_index: int,
) -> StagedFrameSparseBatch:
    slot = source.slots[slot_index]
    slot.released.wait()
    slot.released.clear()
    reusing = slot.acquired
    if reusing:
        slot.stream.wait_event(slot.reuse)
    if document_count > slot.document_capacity:
        if reusing:
            slot.reuse.synchronize()
        capacity = max(document_count, slot.document_capacity * 2)
        replacement = _empty_slot(source, capacity)
        slots = list(source.slots)
        slots[slot_index] = replacement
        source.slots = tuple(slots)
        slot = replacement
        slot.released.clear()
        reusing = False
        slot.stream.wait_stream(torch.cuda.current_stream(source.device))
    slot.acquired = True
    staged = source.stages[slot_index]
    staged.sample_ids = slot.sample_ids[:document_count]
    staged.document_count = document_count
    staged.maximum_scale_count = 0
    staged.haar_stream = None
    staged.haar_relation = None
    staged.haar_continuation = None
    staged.coefficients = None
    staged.reusing_slot = reusing
    staged.decode_future = None
    staged.decode_ordinal = -1
    staged.frame_surfaces = ()
    staged.prefetch_ordinal = -1
    staged.retained_slot = None
    staged.retained_future = None
    return staged


def acquire_batch(
    source: FrameSparseDocumentsSource, document_count: int
) -> StagedFrameSparseBatch:
    """Borrow one consumer slot backed by a retained coefficient future."""

    index = source.next_consumer_slot
    source.next_consumer_slot = (index + 1) % len(source.consumer_stages)
    staged = source.consumer_stages[index]
    if document_count > staged.sample_ids.shape[0]:
        staged.sample_ids = torch.empty(
            document_count,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
    staged.sample_ids = staged.sample_ids[:document_count]
    staged.document_count = document_count
    staged.maximum_scale_count = 0
    staged.coefficients = None
    staged.prefetch_ordinal = -1
    staged.retained_slot = None
    staged.retained_future = None
    return staged


def plan_sample_ids(
    source: FrameSparseDocumentsSource,
    sample_ids: torch.Tensor,
    maximum_scale_count: int,
) -> None:
    """Compile identities and begin bounded coefficient transcoding."""

    for future in source.prefetch_futures:
        if future is not None:
            future.result()
    for retained in source.retained_slots:
        retained.acquired = False
        retained.released.set()
    plan_device_video_transport(source.video_transport, sample_ids)
    source.prefetch_scale_count = maximum_scale_count
    source.prefetch_batch_count = sample_ids.shape[0]
    source.prefetch_futures[:] = [None] * source.prefetch_ring_size
    source.prefetch_ordinals[:] = [-1] * source.prefetch_ring_size
    for ordinal in range(
        min(source.prefetch_ring_size, source.prefetch_batch_count)
    ):
        _submit_retained_batch(source, ordinal)


def _decode_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    slot: _FrameSlot,
) -> None:
    decoded = decode_device_video_batch(
        source.video_transport,
        staged.sample_ids,
    )
    staged.decode_ordinal = decoded.ordinal
    frames = decoded.frames
    artifact_ids = decoded.artifact_ids
    staged.frame_surfaces = frames
    for document, (frame, artifact_id) in enumerate(
        zip(frames, artifact_ids, strict=True)
    ):
        height, width, channels = frame.shape
        slot.host_raster_pointers[document] = frame.data_ptr()
        slot.host_image_sizes[document, 0] = height
        slot.host_image_sizes[document, 1] = width
        ratio = max(min(height, width) // source.target_coarsest_dimension, 1)
        slot.host_levels[document] = max(
            source.minimum_levels, ratio.bit_length() - 1
        )
        slot.host_source_artifact_ids[document] = artifact_id
    with torch.cuda.device(source.device), torch.cuda.stream(slot.stream):
        slot.stream.wait_event(decoded.ready)
        count = staged.document_count
        slot.raster_pointers[:count].copy_(
            slot.host_raster_pointers[:count], non_blocking=True
        )
        slot.image_sizes[:count].copy_(
            slot.host_image_sizes[:count], non_blocking=True
        )
        slot.levels[:count].copy_(slot.host_levels[:count], non_blocking=True)
        slot.device_sample_ids[:count].copy_(
            staged.sample_ids[:count], non_blocking=True
        )
        slot.active_document_count.fill_(count)
        slot.source_artifact_ids[:count].copy_(
            slot.host_source_artifact_ids[:count], non_blocking=True
        )
        slot.provenance[:count, 0].copy_(slot.source_artifact_ids[:count])
        slot.provenance[:count, 1].copy_(slot.device_sample_ids[:count])
        slot.support_bounds[:count, 2:].copy_(slot.image_sizes[:count])


def _reserve_workspace(
    source: FrameSparseDocumentsSource,
    slot: _FrameSlot,
    *,
    row_capacity: int,
    work_capacity: int,
    scale_capacity: int,
    wait_for_reuse: bool,
) -> None:
    current = slot.workspace
    rows = current.row_capacity
    work = current.work_capacity
    scales = current.maximum_scale_count
    if row_capacity > rows:
        rows = reserve_counted_capacity(row_capacity)
    if work_capacity > work:
        work = reserve_counted_capacity(work_capacity)
    if scale_capacity > scales:
        scales = max(scale_capacity, 2 * scales)
    if (
        rows == current.row_capacity
        and work == current.work_capacity
        and scales == current.maximum_scale_count
    ):
        return
    if wait_for_reuse:
        slot.reuse.synchronize()
    reference = torch.empty(0, dtype=source.dtype, device=source.device)
    slot.workspace = allocate_sparse_haar_workspace(
        reference,
        row_capacity=rows,
        work_capacity=work,
        text_tile_capacity=1,
        text_point_capacity=1,
        document_capacity=slot.document_capacity,
        maximum_scale_count=scales,
        physical_row_width=3 * source.channels * source.cells_per_brick,
        cells_per_brick=source.cells_per_brick,
    )
    slot.stream.wait_stream(torch.cuda.current_stream(source.device))


def _select_work_relation(
    source: FrameSparseDocumentsSource,
    slot: _FrameSlot,
    scale_count: int,
) -> None:
    if slot.work_relation_scale_count == scale_count:
        return
    relation = compile_raster_work_relation(
        source.video_transport.catalog.image_sizes,
        document_capacity=slot.document_capacity,
        scale_capacity=scale_count,
        target_coarsest_dimension=source.target_coarsest_dimension,
        minimum_levels=source.minimum_levels,
        cells_per_brick=source.cells_per_brick,
        device=source.device,
    )
    slot.work_group_ids = relation.group_ids
    slot.work_local_units = relation.local_units
    slot.work_group_offsets = relation.group_offsets
    slot.moments = allocate_raster_child_moment_workspace(
        slot.workspace.values,
        brick_capacity=relation.group_ids.shape[0],
        cells_per_brick=source.cells_per_brick,
        channels=source.channels,
        document_capacity=slot.document_capacity,
    )
    slot.work_relation_scale_count = scale_count
    slot.stream.wait_stream(torch.cuda.current_stream(source.device))


def _raster_source_operands(
    source: FrameSparseDocumentsSource,
    slot: _FrameSlot,
) -> RasterSparseHaarSourceOperands:
    return RasterSparseHaarSourceOperands(
        raster_pointers=slot.raster_pointers,
        image_sizes=slot.image_sizes,
        levels=slot.levels,
        document_count=slot.active_document_count,
        active_scale_count=slot.active_scale_count,
        work_group_ids=slot.work_group_ids,
        work_local_units=slot.work_local_units,
        work_group_offsets=slot.work_group_offsets,
        moments=slot.moments,
        input_scale=source.input_scale,
        channels=source.channels,
    )


def _raster_transform_operands(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    slot: _FrameSlot,
    coefficient_relation: HaarCoefficientMomentRelation,
) -> MomentSparseHaarTransformOperands:
    return MomentSparseHaarTransformOperands(
        image_sizes=slot.image_sizes,
        levels=slot.levels,
        document_count=slot.active_document_count,
        active_scale_count=slot.active_scale_count,
        analysis_relative_epsilon=slot.analysis_relative_epsilon,
        work_group_ids=slot.work_group_ids,
        work_local_units=slot.work_local_units,
        work_group_offsets=slot.work_group_offsets,
        coefficient_relation=coefficient_relation,
        maximum_scale_count=staged.maximum_scale_count,
    )


def _bind_and_launch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    slot: _FrameSlot,
    coefficient_relation: HaarCoefficientMomentRelation,
) -> None:
    count = staged.document_count
    scales = staged.maximum_scale_count
    slot.sampled = reserve_sampled_epsilon_publication_arena(
        slot.sampled,
        slot.workspace.values,
        row_capacity=slot.workspace.row_capacity,
        scale_capacity=slot.workspace.maximum_scale_count,
        document_capacity=slot.document_capacity,
    )
    with torch.cuda.device(source.device), torch.cuda.stream(slot.stream):
        fill_source_epsilon_schedule(
            slot.device_sample_ids[:count],
            source.epsilon_anchors,
            slot.relative_epsilon[:count],
            slot.log_relative_epsilon[:count],
            sampling_seed=source.epsilon_sampling_seed,
            anchor_probability=source.epsilon_anchor_probability,
            minimum_log2=source.epsilon_minimum_log2,
            maximum_log2=source.epsilon_maximum_log2,
        )
        slot.analysis_relative_epsilon[:count].fill_(
            2.0**source.epsilon_minimum_log2
        )
        rejection = source.rejection_family
        draws = draw_rejection_operands(
            slot.device_sample_ids[:count],
            sampling_seed=rejection.sampling_seed,
            w_own_bounds=rejection.w_own_bounds,
            w_sibling_deviation_bounds=rejection.w_sibling_deviation_bounds,
            w_concentration_bounds=rejection.w_concentration_bounds,
            budget_bounds=rejection.budget_bounds,
        )
        slot.rejection_w_own[:count].copy_(draws[0])
        slot.rejection_w_sibling_deviation[:count].copy_(draws[1])
        slot.rejection_w_concentration[:count].copy_(draws[2])
        slot.rejection_budget[:count].copy_(draws[3])
        slot.rejection_tiebreak_seed[:count].copy_(draws[4])
        slot.active_scale_count.fill_(scales)
        geometry = PackedAnalyticFieldGeometry(
            image_sizes=slot.image_sizes[:count],
            levels=slot.levels[:count],
            relative_epsilon=slot.relative_epsilon[:count],
            analysis_relative_epsilon=slot.analysis_relative_epsilon[:count],
            log_relative_epsilon=slot.log_relative_epsilon[:count],
            support_document_ids=slot.support_document_ids[:count],
            support_bounds=slot.support_bounds[:count],
            source_kind_ids=slot.source_kind_ids[:count],
            source_artifact_ids=slot.source_artifact_ids[:count],
            source_parameter_bytes=slot.provenance[:count].view(torch.uint8).reshape(-1),
            source_parameter_offsets=slot.provenance_offsets[: count + 1],
            maximum_scale_count=scales,
            maximum_morton_bit_count=31,
            maximum_root_row_count=(
                4
                * source.target_coarsest_dimension
                * source.target_coarsest_dimension
                + source.cells_per_brick
                - 1
            )
            // source.cells_per_brick,
            channels=source.channels,
            cells_per_brick=source.cells_per_brick,
        )
        staged.coefficients = bind_sparse_haar_producer_arena(
            geometry,
            slot.workspace,
            rejection_w_own=slot.rejection_w_own[:count],
            rejection_w_sibling_deviation=(
                slot.rejection_w_sibling_deviation[:count]
            ),
            rejection_w_concentration=slot.rejection_w_concentration[:count],
            rejection_budget=slot.rejection_budget[:count],
            rejection_tiebreak_seed=slot.rejection_tiebreak_seed[:count],
            rejection_minimum_threshold_scale=(
                rejection.minimum_threshold_scale
            ),
            rejection_budget_minimum_scale=rejection.budget_minimum_scale,
        )
        input_stream = SparseHaarZTCInputStream(
            transform=CompiledSparseHaarTransform(
                function=produce_moment_sparse_haar_candidates,
                operands=_raster_transform_operands(
                    source, staged, slot, coefficient_relation
                ),
            ),
            geometry=geometry,
            output=staged.coefficients,
        )
        staged.haar_stream = input_stream
        staged.coefficients, _continuation = (
            stream_sparse_haar_ground_truth_ztc(
                input_stream,
                slot.workspace,
            )
        )
        staged.coefficients, _rejection_continuation = reject_sparse_coefficients(
            staged.coefficients,
            compile_ground_truth_epsilon_rejection(
                row_count=slot.workspace.row_capacity,
                document_count=count,
                scale_count=scales,
                minimum_threshold_scale=(
                    source.rejection_family.minimum_threshold_scale
                ),
            ),
            slot.sampled,
        )
        slot.host_status.copy_(slot.workspace.status, non_blocking=True)
        slot.host_logical_row_count.copy_(
            staged.coefficients.logical_row_count, non_blocking=True
        )
        slot.host_required_row_capacity.copy_(
            slot.workspace.required_row_capacity, non_blocking=True
        )
        slot.host_required_work_capacity.copy_(
            slot.workspace.required_work_capacity, non_blocking=True
        )
        slot.completion.record(slot.stream)


def _stage_transform_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    maximum_scale_count: int,
) -> None:
    staged.maximum_scale_count = maximum_scale_count
    slot = source.slots[staged.slot_index]
    _reserve_workspace(
        source,
        slot,
        row_capacity=slot.workspace.row_capacity,
        work_capacity=slot.workspace.work_capacity,
        scale_capacity=maximum_scale_count,
        wait_for_reuse=staged.reusing_slot,
    )
    _select_work_relation(source, slot, maximum_scale_count)
    staged.decode_future = source.video_transport.executor.submit(
        _decode_and_launch,
        source,
        staged,
        slot,
    )


def _decode_and_launch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    slot: _FrameSlot,
) -> None:
    _decode_batch(source, staged, slot)
    with torch.cuda.device(source.device), torch.cuda.stream(slot.stream):
        slot.active_scale_count.fill_(staged.maximum_scale_count)
        staged.haar_relation, staged.haar_continuation = (
            prepare_raster_sparse_haar_source(
                _raster_source_operands(source, slot)
            )
        )
    _bind_and_launch(source, staged, slot, staged.haar_relation)


def _retire_transform_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
) -> PackedSparseHaarCoefficients:
    slot = source.slots[staged.slot_index]
    staged.decode_future.result()
    while True:
        slot.completion.synchronize()
        if int(slot.host_status) == 0:
            break
        required_rows = int(slot.host_required_row_capacity)
        required_work = int(slot.host_required_work_capacity)
        if (
            required_rows <= slot.workspace.row_capacity
            and required_work <= slot.workspace.work_capacity
        ):
            raise RuntimeError(
                "sparse frame publication failed without a larger "
                f"operand-derived capacity: status={int(slot.host_status)}"
            )
        _reserve_workspace(
            source,
            slot,
            row_capacity=max(required_rows, slot.workspace.row_capacity),
            work_capacity=max(required_work, slot.workspace.work_capacity),
            scale_capacity=staged.maximum_scale_count,
            wait_for_reuse=False,
        )
        _bind_and_launch(source, staged, slot, staged.haar_relation)
    row_count = int(slot.host_logical_row_count)
    release_device_video_batch(
        source.video_transport,
        staged.decode_ordinal,
    )
    coefficients = compact_sampled_epsilon_publication(
        staged.coefficients,
        row_count,
    )
    staged.coefficients = coefficients
    return coefficients


def _release_transform_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    consumer_stream: torch.cuda.Stream,
) -> None:
    source.slots[staged.slot_index].reuse.record(consumer_stream)


def _ensure_retained_capacity(
    source: FrameSparseDocumentsSource,
    retained,
    coefficients: PackedSparseHaarCoefficients,
) -> None:
    publication = retained.publication
    rows = coefficients.values.shape[0]
    documents = coefficients.document_scale_counts.shape[0]
    scales = coefficients.scale_count
    source_bytes = coefficients.source_parameter_bytes.shape[0]
    if (
        rows <= publication.values.shape[0]
        and documents <= publication.document_scale_counts.shape[0]
        and scales <= publication.scale_count
        and source_bytes <= publication.source_parameter_bytes.shape[0]
    ):
        return
    if retained.acquired:
        retained.reuse.synchronize()
    retained.publication = allocate_retained_sparse_haar_coefficients(
        coefficients.values,
        row_capacity=max(rows, publication.values.shape[0] * 2),
        row_width=coefficients.values.shape[1],
        document_capacity=max(
            documents, publication.document_scale_counts.shape[0] * 2
        ),
        scale_capacity=max(scales, publication.scale_count * 2),
        source_parameter_byte_capacity=max(
            source_bytes, publication.source_parameter_bytes.shape[0] * 2
        ),
        channels=source.channels,
        cells_per_brick=source.cells_per_brick,
        rejection_minimum_threshold_scale=(
            source.rejection_family.minimum_threshold_scale
        ),
        rejection_budget_minimum_scale=(
            source.rejection_family.budget_minimum_scale
        ),
    )


def _produce_retained_batch(
    source: FrameSparseDocumentsSource,
    ordinal: int,
):
    retained = source.retained_slots[ordinal % source.prefetch_ring_size]
    retained.released.wait()
    retained.released.clear()
    schedule = source.video_transport.schedule
    begin = int(schedule.batch_offsets[ordinal])
    end = int(schedule.batch_offsets[ordinal + 1])
    transform_slot_index = ordinal % len(source.slots)
    staged = _acquire_transform_batch(
        source,
        end - begin,
        transform_slot_index,
    )
    staged.sample_ids.copy_(schedule.sample_ids[begin:end])
    _stage_transform_batch(source, staged, source.prefetch_scale_count)
    coefficients = _retire_transform_batch(source, staged)
    _ensure_retained_capacity(source, retained, coefficients)
    slot = source.slots[transform_slot_index]
    with torch.cuda.device(source.device), torch.cuda.stream(slot.stream):
        if retained.acquired:
            slot.stream.wait_event(retained.reuse)
        publication = retain_sparse_haar_coefficients(
            coefficients,
            retained.publication,
        )
        retained.ready.record(slot.stream)
        _release_transform_batch(source, staged, slot.stream)
    source.slots[transform_slot_index].released.set()
    staged.frame_surfaces = ()
    retained.acquired = True
    retained.ordinal = ordinal
    return SimpleNamespace(
        coefficients=publication,
        ready=retained.ready,
        retained=retained,
    )


def _submit_retained_batch(
    source: FrameSparseDocumentsSource,
    ordinal: int,
) -> None:
    if ordinal >= source.prefetch_batch_count:
        return
    index = ordinal % source.prefetch_ring_size
    source.prefetch_ordinals[index] = ordinal
    source.prefetch_futures[index] = source.prefetch_executor.submit(
        _produce_retained_batch,
        source,
        ordinal,
    )


def stage_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    maximum_scale_count: int,
) -> None:
    """Bind one planned retained coefficient future to the consumer slot."""

    staged.maximum_scale_count = maximum_scale_count
    ordinal = scheduled_video_batch_ordinal(
        source.video_transport,
        staged.sample_ids,
    )
    index = ordinal % source.prefetch_ring_size
    if source.prefetch_ordinals[index] != ordinal:
        raise RuntimeError("retained coefficient horizon was consumed out of order")
    staged.prefetch_ordinal = ordinal
    staged.retained_slot = source.retained_slots[index]
    staged.retained_future = source.prefetch_futures[index]
    if staged.retained_future is None:
        raise RuntimeError("retained coefficient batch was not scheduled")


def retire_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
) -> PackedSparseHaarCoefficients:
    """Return the already-transcoded coefficient relation."""

    retained = staged.retained_future.result()
    torch.cuda.current_stream(source.device).wait_event(retained.ready)
    staged.coefficients = retained.coefficients
    return retained.coefficients


def release_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    consumer_stream: torch.cuda.Stream,
) -> None:
    retained = staged.retained_slot
    retained.reuse.record(consumer_stream)
    retained.released.set()
    _submit_retained_batch(
        source,
        staged.prefetch_ordinal + source.prefetch_ring_size,
    )


__all__ = [
    "FrameSparseDocumentsSource",
    "StagedFrameSparseBatch",
    "acquire_batch",
    "open_source",
    "plan_sample_ids",
    "release_batch",
    "retire_batch",
    "stage_batch",
    "statistics",
]
