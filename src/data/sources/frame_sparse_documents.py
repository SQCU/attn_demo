"""Ragged decoded-frame source using the shared sparse Haar transcoder.

Files are decoded into one source-owned, double-buffered raster publication.
The raster never crosses the data-module boundary.  One CuTe transform emits
only analysis-floor coefficient keys and retained values; the source-neutral
Haar/ZTC functional owns every subsequent operation.
"""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math

import torch
from torchvision.io import ImageReadMode, decode_image, read_file

from src.data.analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
    PackedSparseHaarWorkspace,
    allocate_sparse_haar_workspace,
    bind_sparse_haar_publication,
)
from src.data.frame_manifest import load_frame_manifest_paths
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.source_epsilon_sampling_triton import (
    fill_source_epsilon_schedule,
)
from src.data.sparse_frame_transcoder import execute_raster_haar_ingress
from src.data.ztc_publication import (
    RejectionFamilyConfiguration,
    SampledEpsilonPublicationArena,
    draw_rejection_operands,
    publish_sampled_epsilon_support,
)


FRAME_KIND = 3
PROVENANCE_WIDTH = 16


@dataclass(slots=True)
class _FrameSlot:
    sample_ids: torch.Tensor
    host_source_artifact_ids: torch.Tensor
    host_raster_values: torch.Tensor
    host_raster_offsets: torch.Tensor
    host_image_sizes: torch.Tensor
    host_levels: torch.Tensor
    raster_values: torch.Tensor
    raster_offsets: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor
    device_sample_ids: torch.Tensor
    relative_epsilon: torch.Tensor
    analysis_relative_epsilon: torch.Tensor
    log_relative_epsilon: torch.Tensor
    rejection_w_own: torch.Tensor
    rejection_w_sibling_deviation: torch.Tensor
    rejection_w_concentration: torch.Tensor
    rejection_budget: torch.Tensor
    rejection_tiebreak_seed: torch.Tensor
    source_artifact_ids: torch.Tensor
    provenance: torch.Tensor
    provenance_offsets: torch.Tensor
    support_document_ids: torch.Tensor
    support_bounds: torch.Tensor
    source_kind_ids: torch.Tensor
    work_group_counts: torch.Tensor
    work_group_offsets: torch.Tensor
    active_group_control: torch.Tensor
    workspace: PackedSparseHaarWorkspace
    sampled: SampledEpsilonPublicationArena
    host_status: torch.Tensor
    host_logical_row_count: torch.Tensor
    host_required_row_capacity: torch.Tensor
    host_required_work_capacity: torch.Tensor
    completion: torch.cuda.Event
    reuse: torch.cuda.Event
    document_capacity: int
    raster_capacity: int
    acquired: bool


@dataclass(slots=True)
class StagedFrameSparseBatch:
    slot_index: int
    sample_ids: torch.Tensor
    document_count: int
    maximum_scale_count: int = 0
    coefficients: PackedSparseHaarCoefficients | None = None
    reusing_slot: bool = False


@dataclass(slots=True)
class FrameSparseDocumentsSource:
    device: torch.device
    stream: torch.cuda.Stream
    slots: tuple[_FrameSlot, _FrameSlot]
    stages: tuple[StagedFrameSparseBatch, StagedFrameSparseBatch]
    next_slot: int
    decoder_pool: ThreadPoolExecutor
    frame_paths: tuple[str, ...]
    target_coarsest_dimension: int
    minimum_levels: int
    channels: int
    cells_per_brick: int
    dtype: torch.dtype
    input_scale: float
    epsilon_sampling_seed: int
    epsilon_anchor_probability: float
    epsilon_minimum_log2: float
    epsilon_maximum_log2: float
    epsilon_anchors: torch.Tensor
    rejection_family: RejectionFamilyConfiguration
    initial_row_capacity: int
    initial_work_capacity: int
    initial_document_capacity: int
    initial_scale_capacity: int
    initial_raster_value_capacity: int

    def acquire_batch(self, document_count: int) -> StagedFrameSparseBatch:
        return acquire_batch(self, document_count)

    def stage_batch(
        self, staged: StagedFrameSparseBatch, maximum_scale_count: int
    ) -> None:
        stage_batch(self, staged, maximum_scale_count)

    def retire_batch(
        self, staged: StagedFrameSparseBatch
    ) -> PackedSparseHaarCoefficients:
        return retire_batch(self, staged)

    def release_batch(
        self,
        staged: StagedFrameSparseBatch,
        consumer_stream: torch.cuda.Stream,
    ) -> None:
        release_batch(self, staged, consumer_stream)

    def statistics(
        self,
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


def _decode_native_frame(path: str) -> torch.Tensor:
    """Decode one complete frame without imposing a training geometry."""

    return (
        decode_image(
            read_file(path),
            mode=ImageReadMode.RGB,
            apply_exif_orientation=True,
        )
        .permute(1, 2, 0)
        .contiguous()
    )


def _allocate_sampled_arena(
    device: torch.device,
    dtype: torch.dtype,
    row_capacity: int,
    row_width: int,
    scale_capacity: int,
    document_capacity: int,
) -> SampledEpsilonPublicationArena:
    return SampledEpsilonPublicationArena(
        values=torch.empty(
            row_capacity + 1, row_width, dtype=dtype, device=device
        ),
        document_ids=torch.empty(
            row_capacity + 1, dtype=torch.int64, device=device
        ),
        scale_ids=torch.empty(
            row_capacity + 1, dtype=torch.int64, device=device
        ),
        ordinals=torch.empty(
            row_capacity + 1, dtype=torch.int64, device=device
        ),
        valid_counts=torch.empty(
            row_capacity + 1, dtype=torch.int32, device=device
        ),
        significant=torch.empty(
            row_capacity + 1, dtype=torch.bool, device=device
        ),
        successor_masks=torch.empty(
            row_capacity + 1, dtype=torch.uint8, device=device
        ),
        log_critical_epsilon=torch.empty(
            row_capacity + 1, 4, dtype=torch.float32, device=device
        ),
        logical_row_count=torch.zeros((), dtype=torch.int64, device=device),
        scale_offsets=torch.zeros(
            scale_capacity + 1, dtype=torch.int64, device=device
        ),
        scale_document_offsets=torch.zeros(
            scale_capacity,
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
    )


def _empty_slot(
    source: FrameSparseDocumentsSource,
    document_capacity: int | None = None,
) -> _FrameSlot:
    device = source.device
    documents = document_capacity or source.initial_document_capacity
    scales = source.initial_scale_capacity
    row_width = 3 * source.channels * source.cells_per_brick
    reference = torch.empty(0, dtype=source.dtype, device=device)
    workspace = allocate_sparse_haar_workspace(
        reference,
        row_capacity=source.initial_row_capacity,
        work_capacity=source.initial_work_capacity,
        document_capacity=documents,
        maximum_scale_count=scales,
        physical_row_width=row_width,
        cells_per_brick=source.cells_per_brick,
    )
    host_i64 = dict(dtype=torch.int64, device="cpu", pin_memory=True)
    return _FrameSlot(
        sample_ids=torch.empty(documents, **host_i64),
        host_source_artifact_ids=torch.empty(documents, **host_i64),
        host_raster_values=torch.empty(
            source.initial_raster_value_capacity,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        ),
        host_raster_offsets=torch.empty(documents + 1, **host_i64),
        host_image_sizes=torch.empty(documents, 2, **host_i64),
        host_levels=torch.empty(documents, **host_i64),
        raster_values=torch.empty(
            source.initial_raster_value_capacity,
            dtype=torch.uint8,
            device=device,
        ),
        raster_offsets=torch.empty(documents + 1, dtype=torch.int64, device=device),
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
        work_group_counts=torch.empty(
            scales, documents, dtype=torch.int64, device=device
        ),
        work_group_offsets=torch.empty(
            scales * documents + 1, dtype=torch.int64, device=device
        ),
        active_group_control=torch.empty(2, dtype=torch.int64, device=device),
        workspace=workspace,
        sampled=_allocate_sampled_arena(
            device,
            source.dtype,
            source.initial_row_capacity,
            row_width,
            scales,
            documents,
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
        document_capacity=documents,
        raster_capacity=source.initial_raster_value_capacity,
        acquired=False,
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
    source = FrameSparseDocumentsSource(
        device=device,
        stream=torch.cuda.Stream(device=device),
        slots=(),
        stages=(),
        next_slot=0,
        decoder_pool=ThreadPoolExecutor(
            max_workers=int(values["decode_worker_count"]),
            thread_name_prefix="sparse-frame-decode",
        ),
        frame_paths=load_frame_manifest_paths(str(values["frames_manifest"])),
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
        initial_raster_value_capacity=int(
            workspace["initial_raster_value_capacity"]
        ),
    )
    source.slots = (_empty_slot(source), _empty_slot(source))
    source.stages = tuple(
        StagedFrameSparseBatch(index, slot.sample_ids[:0], 0)
        for index, slot in enumerate(source.slots)
    )
    source.stream.wait_stream(torch.cuda.current_stream(device))
    return source


def acquire_batch(
    source: FrameSparseDocumentsSource, document_count: int
) -> StagedFrameSparseBatch:
    index = source.next_slot
    slot = source.slots[index]
    reusing = slot.acquired
    if reusing:
        source.stream.wait_event(slot.reuse)
    if document_count > slot.document_capacity:
        if reusing:
            slot.reuse.synchronize()
        capacity = max(document_count, slot.document_capacity * 2)
        replacement = _empty_slot(source, capacity)
        slots = list(source.slots)
        slots[index] = replacement
        source.slots = tuple(slots)
        slot = replacement
        reusing = False
        source.stream.wait_stream(torch.cuda.current_stream(source.device))
    slot.acquired = True
    source.next_slot = (index + 1) % len(source.slots)
    staged = source.stages[index]
    staged.sample_ids = slot.sample_ids[:document_count]
    staged.document_count = document_count
    staged.maximum_scale_count = 0
    staged.coefficients = None
    staged.reusing_slot = reusing
    return staged


def _reserve_raster(
    source: FrameSparseDocumentsSource,
    slot: _FrameSlot,
    scalar_count: int,
    wait_for_reuse: bool,
) -> None:
    if scalar_count <= slot.raster_capacity:
        return
    if wait_for_reuse:
        slot.reuse.synchronize()
    capacity = max(scalar_count, slot.raster_capacity * 2)
    slot.host_raster_values = torch.empty(
        capacity, dtype=torch.uint8, device="cpu", pin_memory=True
    )
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        slot.raster_values = torch.empty(
            capacity, dtype=torch.uint8, device=source.device
        )
    slot.raster_capacity = capacity


def _decode_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    slot: _FrameSlot,
) -> None:
    keys = tuple(int(value) for value in staged.sample_ids.tolist())
    frame_indices = tuple(key % len(source.frame_paths) for key in keys)
    frames = tuple(
        source.decoder_pool.map(
            _decode_native_frame,
            (source.frame_paths[index] for index in frame_indices),
        )
    )
    scalar_counts = tuple(frame.numel() for frame in frames)
    total = sum(scalar_counts)
    _reserve_raster(source, slot, total, staged.reusing_slot)
    offset = 0
    slot.host_raster_offsets[0] = 0
    for document, (frame, scalar_count) in enumerate(zip(frames, scalar_counts)):
        height, width, channels = frame.shape
        slot.host_raster_values[offset : offset + scalar_count].copy_(
            frame.reshape(-1)
        )
        offset += scalar_count
        slot.host_raster_offsets[document + 1] = offset
        slot.host_image_sizes[document, 0] = height
        slot.host_image_sizes[document, 1] = width
        ratio = max(min(height, width) // source.target_coarsest_dimension, 1)
        slot.host_levels[document] = max(
            source.minimum_levels, ratio.bit_length() - 1
        )
        slot.host_source_artifact_ids[document] = frame_indices[document]
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        count = staged.document_count
        slot.raster_values[:total].copy_(
            slot.host_raster_values[:total], non_blocking=True
        )
        slot.raster_offsets[: count + 1].copy_(
            slot.host_raster_offsets[: count + 1], non_blocking=True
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
    scale_capacity: int,
    wait_for_reuse: bool,
) -> None:
    current = slot.workspace
    rows = max(row_capacity, current.row_capacity)
    scales = max(scale_capacity, current.maximum_scale_count)
    if rows == current.row_capacity and scales == current.maximum_scale_count:
        return
    if wait_for_reuse:
        slot.reuse.synchronize()
    reference = torch.empty(0, dtype=source.dtype, device=source.device)
    slot.workspace = allocate_sparse_haar_workspace(
        reference,
        row_capacity=rows,
        work_capacity=max(current.work_capacity, rows),
        document_capacity=slot.document_capacity,
        maximum_scale_count=scales,
        physical_row_width=3 * source.channels * source.cells_per_brick,
        cells_per_brick=source.cells_per_brick,
    )
    slot.work_group_counts = torch.empty(
        scales, slot.document_capacity, dtype=torch.int64, device=source.device
    )
    slot.work_group_offsets = torch.empty(
        scales * slot.document_capacity + 1,
        dtype=torch.int64,
        device=source.device,
    )


def _reserve_sampled_arena(
    source: FrameSparseDocumentsSource,
    slot: _FrameSlot,
    row_count: int,
) -> None:
    required_rows = row_count + 1
    sampled = slot.sampled
    if (
        sampled.values.shape[0] >= required_rows
        and sampled.scale_offsets.shape[0]
        >= slot.workspace.maximum_scale_count + 1
        and sampled.scale_document_offsets.shape[1]
        >= slot.document_capacity + 1
    ):
        return
    slot.sampled = _allocate_sampled_arena(
        source.device,
        source.dtype,
        row_count,
        3 * source.channels * source.cells_per_brick,
        slot.workspace.maximum_scale_count,
        slot.document_capacity,
    )


def _bind_and_launch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    slot: _FrameSlot,
) -> None:
    count = staged.document_count
    scales = staged.maximum_scale_count
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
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
        staged.coefficients = bind_sparse_haar_publication(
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
        execute_raster_haar_ingress(
            slot.raster_values,
            slot.raster_offsets,
            slot.image_sizes,
            slot.levels,
            slot.active_document_count,
            slot.active_scale_count,
            slot.analysis_relative_epsilon,
            slot.work_group_counts,
            slot.work_group_offsets,
            slot.active_group_control,
            slot.workspace,
            input_scale=source.input_scale,
            maximum_scale_count=scales,
            channels=source.channels,
            cells_per_brick=source.cells_per_brick,
        )
        slot.host_status.copy_(slot.workspace.status, non_blocking=True)
        slot.host_logical_row_count.copy_(
            slot.workspace.logical_row_count, non_blocking=True
        )
        slot.host_required_row_capacity.copy_(
            slot.workspace.required_row_capacity, non_blocking=True
        )
        slot.host_required_work_capacity.copy_(
            slot.workspace.required_work_capacity, non_blocking=True
        )
        slot.completion.record(source.stream)


def stage_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    maximum_scale_count: int,
) -> None:
    staged.maximum_scale_count = maximum_scale_count
    slot = source.slots[staged.slot_index]
    _decode_batch(source, staged, slot)
    _reserve_workspace(
        source,
        slot,
        row_capacity=slot.workspace.row_capacity,
        scale_capacity=maximum_scale_count,
        wait_for_reuse=staged.reusing_slot,
    )
    _bind_and_launch(source, staged, slot)


def retire_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
) -> PackedSparseHaarCoefficients:
    slot = source.slots[staged.slot_index]
    while True:
        slot.completion.synchronize()
        if int(slot.host_status) == 0:
            break
        required = max(
            int(slot.host_required_row_capacity),
            int(slot.host_required_work_capacity),
        )
        if required <= slot.workspace.row_capacity:
            raise RuntimeError(
                "sparse frame publication failed without a larger "
                f"operand-derived capacity: status={int(slot.host_status)}"
            )
        _reserve_workspace(
            source,
            slot,
            row_capacity=required,
            scale_capacity=staged.maximum_scale_count,
            wait_for_reuse=False,
        )
        _bind_and_launch(source, staged, slot)
    row_count = int(slot.host_logical_row_count)
    coefficients = staged.coefficients
    if row_count > 0:
        _reserve_sampled_arena(source, slot, row_count)
        with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
            coefficients = publish_sampled_epsilon_support(
                coefficients,
                slot.sampled,
                row_count=row_count,
                document_count=staged.document_count,
                scale_count=staged.maximum_scale_count,
                minimum_threshold_scale=(
                    source.rejection_family.minimum_threshold_scale
                ),
            )
            slot.completion.record(source.stream)
        torch.cuda.current_stream(source.device).wait_event(slot.completion)
    staged.coefficients = coefficients
    return coefficients


def release_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    consumer_stream: torch.cuda.Stream,
) -> None:
    source.slots[staged.slot_index].reuse.record(consumer_stream)


__all__ = [
    "FrameSparseDocumentsSource",
    "StagedFrameSparseBatch",
    "acquire_batch",
    "open_source",
    "release_batch",
    "retire_batch",
    "stage_batch",
]
