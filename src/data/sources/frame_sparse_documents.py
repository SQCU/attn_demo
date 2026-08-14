"""Evaluation-only sparse multi-LOD source over decoded still frames.

Turns manifest-listed decoded frames (for example the sakugabooru arm)
into ``PackedSparseHaarCoefficients`` so the sparse multi-LOD checkpoint
evaluator can score an open-depth checkpoint on real frames without
training.  Each document is one deterministically selected frame:
cover-resize, center crop, full multilevel orthonormal Haar analysis to
the coarsest root, epsilon zero-tree closure, Morton-brick row packing.
The raster exists only transiently inside this source; only
ancestor-closed sparse coefficient documents cross the data-module
boundary, and the source is reachable only through an explicitly
configured ``data_configuration``.

The coefficient, significance, closure, successor-mask, and
critical-edge *measurement* rules mirror the analytic sparse production
kernels in ``src/data/sparse_haar_functional.py``
(``_scatter_sparse_point_haar_kernel``, ``_epsilon_support_kernel``,
``_scatter_ztc_closure_kernel``,
``_measure_sparse_ztc_critical_edges_kernel``,
``_finalize_sparse_ztc_rows_kernel``) in plain torch ops: the visited
ancestor-closed tree is built and measured at the analysis floor (the
epsilon-schedule minimum).  Which of those measured rows become model
input is not decided here: the sampled-epsilon publication semantics
(survival, successor masks, compaction, offsets) live only in
``src.data.ztc_publication`` and this source calls that shared
functional over its packed floor arena, exactly like the analytic
production source.  Because this producer is host-driven and knows the
exact measured row count before publication, capacity overflow
degenerates to grow-then-write at the outer staging boundary: the slot
arena doubles and the batch is packed once, never truncated.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import glob as globlib
import math
from pathlib import Path

import torch

from src.data.analytic_sparse_haar import PackedSparseHaarCoefficients
from src.data.configuration import (
    RejectionFamilyConfiguration,
    parse_rejection_family,
)
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sources.frame_directory import (
    _decode_cover_crop,
    _manifest_frame_paths,
)
from src.data.ztc_publication import (
    draw_rejection_operands,
    plan_sampled_epsilon_publication,
)


FRAME_KIND = 3
PROVENANCE_WIDTH = 16
_MASK64 = (1 << 64) - 1
_EPSILON_SELECTOR_STREAM = 0x243F6A8885A308D3
_EPSILON_PAYLOAD_STREAM = 0x13198A2E03707344
_FLOAT32_TINY = torch.finfo(torch.float32).tiny


@dataclass(slots=True)
class StagedFrameSparseBatch:
    """One borrowed source slot from identity fill through consumer release."""

    slot_index: int
    sample_ids: torch.Tensor
    document_count: int
    maximum_scale_count: int = 0
    reusing_slot: bool = False
    coefficients: PackedSparseHaarCoefficients | None = None


@dataclass(slots=True)
class _FrameSparseSlot:
    sample_ids: torch.Tensor
    completion: torch.cuda.Event
    reuse: torch.cuda.Event
    row_capacity: int
    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    log_critical_epsilon: torch.Tensor
    logical_row_count: torch.Tensor
    status: torch.Tensor
    required_row_capacity: torch.Tensor
    required_work_capacity: torch.Tensor
    acquired: bool = False


@dataclass(slots=True)
class FrameSparseDocumentsSource:
    """Two-slot device producer of ancestor-closed frame coefficient rows."""

    device: torch.device
    stream: torch.cuda.Stream
    slots: tuple[_FrameSparseSlot, _FrameSparseSlot]
    stages: tuple[StagedFrameSparseBatch, StagedFrameSparseBatch]
    next_slot: int
    frame_paths: tuple[str, ...]
    height: int
    width: int
    channels: int
    levels: int
    minimum_levels: int
    target_coarsest_dimension: int
    cells_per_brick: int
    dtype: torch.dtype
    minimum_embedded_scales: int
    rejection_family: RejectionFamilyConfiguration
    epsilon_sampling_seed: int
    epsilon_anchor_probability: float
    epsilon_minimum_log2: float
    epsilon_maximum_log2: float
    epsilon_anchors: torch.Tensor
    morton_orders: dict[int, torch.Tensor]
    initial_row_capacity: int

    def acquire_batch(
        self, document_count: int
    ) -> StagedFrameSparseBatch:
        return acquire_batch(self, document_count)

    def stage_batch(
        self,
        staged: StagedFrameSparseBatch,
        maximum_scale_count: int,
    ) -> None:
        stage_batch(self, staged, maximum_scale_count)

    def retire_batch(
        self, staged: StagedFrameSparseBatch
    ) -> PackedSparseHaarCoefficients | None:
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
        """Publish per-document retained-row occupancy at report boundaries."""

        return {
            "frame_document_sparse_rows": document_row_counts,
            "frame_mean_sparse_rows": (
                document_row_counts.to(torch.float32).mean()
            ),
        }


def _mapping(values: object) -> Mapping[str, object]:
    return values if isinstance(values, Mapping) else vars(values)


def _mix_u64(value: int) -> int:
    """Exact CPU mirror of ``_mix_u64`` in source_epsilon_sampling_triton."""

    value &= _MASK64
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & _MASK64
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & _MASK64
    value ^= value >> 31
    return value


def _compact_morton_order(
    height: int, width: int, device: torch.device
) -> torch.Tensor:
    """Rank->row-major-cell permutation of the compact Morton traversal.

    Vectorized mirror of ``_compact_rectangular_morton_rank`` in
    ``src/data/sparse_haar_functional.py``; extra high bits are identity
    steps, so any sufficiently large bit count yields identical ranks.
    """

    total = height * width
    row = torch.arange(
        height, dtype=torch.int64, device=device
    ).repeat_interleave(width)
    column = torch.arange(
        width, dtype=torch.int64, device=device
    ).repeat(height)
    rank = torch.zeros(total, dtype=torch.int64, device=device)
    local_height = torch.full(
        (total,), height, dtype=torch.int64, device=device
    )
    local_width = torch.full(
        (total,), width, dtype=torch.int64, device=device
    )
    zero = torch.zeros((), dtype=torch.int64, device=device)
    top_bit = max(int(max(height, width) - 1).bit_length() - 1, 0)
    for bit in range(top_bit, -1, -1):
        half = 1 << bit
        upper = local_height.clamp(0, half)
        lower = (local_height - half).clamp(0, half)
        left = local_width.clamp(0, half)
        right = (local_width - half).clamp(0, half)
        down = row >= half
        rightward = column >= half
        rank = rank + torch.where(down | rightward, upper * left, zero)
        rank = rank + torch.where(down, upper * right, zero)
        rank = rank + torch.where(down & rightward, lower * left, zero)
        row = torch.where(down, row - half, row)
        column = torch.where(rightward, column - half, column)
        local_height = torch.where(down, lower, upper)
        local_width = torch.where(rightward, right, left)
    return rank.argsort()


def _scale_exponent(scale: int, level: int) -> int:
    return level if scale <= 1 else level - scale + 1


def _morton_order_for_exponent(
    source: FrameSparseDocumentsSource, exponent: int
) -> torch.Tensor:
    order = source.morton_orders.get(exponent)
    if order is None:
        order = _compact_morton_order(
            source.height >> exponent,
            source.width >> exponent,
            source.device,
        )
        source.morton_orders[exponent] = order
    return order


def _analyze_frame_haar(
    raster: torch.Tensor,
    level: int,
    orders: tuple[torch.Tensor, ...],
    cells_per_brick: int,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Dense multilevel Haar analysis into Morton-ranked physical brick rows.

    Mirrors ``_scatter_sparse_point_haar_kernel``: scale 0 carries the
    approximation (block sum / span), scales 1..level carry the (column,
    row, diagonal) oriented differences at 1/span with scale 1 sharing
    the root span; row layout is orientation-major, channel-major,
    Morton-cell-minor.  Returns per-scale ``[bricks, 3*C*B]`` rows and
    the Parseval document RMS.
    """

    channels = raster.shape[0]
    brick = cells_per_brick
    width3 = 3 * channels * brick
    pyramid = [raster]
    for _ in range(level):
        tail = pyramid[-1]
        c, h, w = tail.shape
        pyramid.append(
            tail.reshape(c, h // 2, 2, w // 2, 2).sum(dim=(2, 4))
        )
    rms = raster.square().mean().sqrt()
    row_values = []
    approximation = pyramid[level] * (1.0 / float(1 << level))
    cells = approximation.reshape(channels, -1).index_select(1, orders[0])
    bricks = (
        cells.reshape(channels, -1, brick)
        .permute(1, 0, 2)
        .reshape(-1, channels * brick)
    )
    padded = torch.zeros(
        bricks.shape[0], width3, dtype=raster.dtype, device=raster.device
    )
    padded[:, : channels * brick] = bricks
    row_values.append(padded)
    for scale in range(1, level + 1):
        child = pyramid[level - scale]
        inverse_span = 1.0 / float(1 << _scale_exponent(scale, level))
        ul = child[:, 0::2, 0::2]
        ur = child[:, 0::2, 1::2]
        ll = child[:, 1::2, 0::2]
        lr = child[:, 1::2, 1::2]
        details = torch.stack((
            ul - ur + ll - lr,
            ul + ur - ll - lr,
            ul - ur - ll + lr,
        )) * inverse_span
        cells = details.reshape(3, channels, -1).index_select(
            2, orders[scale]
        )
        row_values.append(
            cells.reshape(3, channels, -1, brick)
            .permute(2, 0, 1, 3)
            .reshape(-1, width3)
        )
    return row_values, rms


def _sample_relative_epsilons(
    source: FrameSparseDocumentsSource,
    keys: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic per-sample epsilon schedule.

    Exact mirror of ``_fill_source_epsilon_kernel``
    (src/data/source_epsilon_sampling_triton.py): the integer mixing runs
    in exact Python uint64 arithmetic and the continuous branch runs in
    float32 torch ops to match the kernel's register precision.
    """

    device = source.device
    seed = source.epsilon_sampling_seed & _MASK64
    selector_bits = []
    payload_bits = []
    anchor_indices = []
    anchor_count = int(source.epsilon_anchors.shape[0])
    for key in keys:
        base = (key & _MASK64) ^ seed
        selector = _mix_u64(base ^ _EPSILON_SELECTOR_STREAM)
        payload = _mix_u64(base ^ _EPSILON_PAYLOAD_STREAM)
        selector_bits.append((selector >> 40) & 0xFFFFFF)
        payload_bits.append((payload >> 40) & 0xFFFFFF)
        anchor_indices.append(payload % anchor_count)
    scale = 1.0 / 16777216.0
    selector_uniform = (
        torch.tensor(selector_bits, dtype=torch.float32, device=device)
        * scale
    )
    payload_uniform = (
        torch.tensor(payload_bits, dtype=torch.float32, device=device)
        * scale
    )
    minimum = torch.tensor(
        source.epsilon_minimum_log2, dtype=torch.float32, device=device
    )
    maximum = torch.tensor(
        source.epsilon_maximum_log2, dtype=torch.float32, device=device
    )
    continuous = torch.exp2(minimum + payload_uniform * (maximum - minimum))
    anchors = source.epsilon_anchors.index_select(
        0,
        torch.tensor(anchor_indices, dtype=torch.int64, device=device),
    )
    probability = torch.tensor(
        source.epsilon_anchor_probability,
        dtype=torch.float32,
        device=device,
    )
    epsilon = torch.where(selector_uniform < probability, anchors, continuous)
    return epsilon, epsilon.log()


def _allocate_row_arena(
    slot: _FrameSparseSlot,
    capacity: int,
    physical_row_width: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    slot.row_capacity = capacity
    slot.values = torch.empty(
        capacity, physical_row_width, dtype=dtype, device=device
    )
    slot.document_ids = torch.empty(
        capacity, dtype=torch.int64, device=device
    )
    slot.scale_ids = torch.empty(capacity, dtype=torch.int64, device=device)
    slot.ordinals = torch.empty(capacity, dtype=torch.int64, device=device)
    slot.valid_counts = torch.empty(
        capacity, dtype=torch.int32, device=device
    )
    slot.significant = torch.empty(
        capacity, dtype=torch.bool, device=device
    )
    slot.successor_masks = torch.empty(
        capacity, dtype=torch.uint8, device=device
    )
    slot.log_critical_epsilon = torch.empty(
        capacity, 4, dtype=torch.float32, device=device
    )


def _empty_slot(
    device: torch.device,
    dtype: torch.dtype,
    document_capacity: int,
    row_capacity: int,
    physical_row_width: int,
) -> _FrameSparseSlot:
    slot = _FrameSparseSlot(
        sample_ids=torch.empty(
            document_capacity,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        ),
        completion=torch.cuda.Event(blocking=False),
        reuse=torch.cuda.Event(blocking=False),
        row_capacity=0,
        values=torch.empty(0),
        document_ids=torch.empty(0),
        scale_ids=torch.empty(0),
        ordinals=torch.empty(0),
        valid_counts=torch.empty(0),
        significant=torch.empty(0),
        successor_masks=torch.empty(0),
        log_critical_epsilon=torch.empty(0),
        logical_row_count=torch.zeros((), dtype=torch.int64, device=device),
        status=torch.zeros((), dtype=torch.int32, device=device),
        required_row_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        required_work_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
    )
    _allocate_row_arena(
        slot, row_capacity, physical_row_width, dtype, device
    )
    return slot


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
) -> FrameSparseDocumentsSource:
    """Open the configured frame list once and allocate two live slots."""

    values = _mapping(config)
    if serialization.transform != "haar":
        raise ValueError(
            "the frame sparse source analyzes an orthonormal Haar basis; "
            f"the model serialization declares {serialization.transform!r}"
        )
    if serialization.ordering != "scale_major_morton_minor":
        raise ValueError(
            "the frame sparse source packs scale-major, Morton-minor "
            "physical bricks; the model serialization declares "
            f"{serialization.ordering!r}"
        )
    height = int(values["height"])
    width = int(values["width"])
    channels = int(values["channels"])
    if height <= 0 or width <= 0 or channels <= 0:
        raise ValueError("frame sparse geometry must be positive")
    scale_depth = _mapping(values["scale_depth"])
    target = int(scale_depth["target_coarsest_dimension"])
    minimum_levels = int(scale_depth["minimum_levels"])
    short = min(height, width)
    if target <= 0 or short % target != 0:
        raise ValueError(
            "target_coarsest_dimension must divide min(height, width)"
        )
    ratio = short // target
    if ratio & (ratio - 1):
        raise ValueError(
            "min(height, width) / target_coarsest_dimension must be a "
            "power of two so the Haar tree closes to a coarsest root"
        )
    levels = ratio.bit_length() - 1
    span = 1 << levels
    if height % span or width % span:
        raise ValueError(
            "height and width must be dyadic multiples of the coarsest "
            f"root span {span}"
        )
    if minimum_levels < 0 or minimum_levels > levels:
        raise ValueError(
            f"minimum_levels {minimum_levels} exceeds the {levels} levels "
            "determined by the fixed crop and target_coarsest_dimension"
        )
    root_cells = (height >> levels) * (width >> levels)
    if root_cells % serialization.cells_per_brick:
        raise ValueError(
            "the coarsest root cell count must be a whole number of "
            "physical bricks so every scale keeps the four-child brick law"
        )
    schedule = _mapping(values["relative_epsilon_schedule"])
    anchors = tuple(float(value) for value in schedule["anchors"])
    minimum = float(schedule["minimum"])
    maximum = float(schedule["maximum"])
    anchor_probability = float(schedule["anchor_probability"])
    if not anchors or any(value <= 0.0 for value in anchors):
        raise ValueError("relative-epsilon anchors must be positive")
    if minimum <= 0.0 or maximum < minimum:
        raise ValueError("relative-epsilon continuous bounds are invalid")
    if not 0.0 <= anchor_probability <= 1.0:
        raise ValueError("relative-epsilon anchor probability is invalid")
    minimum_embedded_scales = int(values["minimum_embedded_scales"])
    if minimum_embedded_scales < 1:
        raise ValueError(
            "minimum_embedded_scales must be at least 1 (the "
            "approximation scale is always embedded)"
        )
    rejection_family = parse_rejection_family(values["rejection_family"])
    if "frames_manifest" in values:
        frame_paths = _manifest_frame_paths(
            Path(str(values["frames_manifest"]))
        )
    else:
        frame_paths = tuple(sorted(globlib.glob(str(values["frames_glob"]))))
    if not frame_paths:
        raise ValueError("frame sparse source resolved zero frames")
    workspace = _mapping(values["workspace"])
    initial_row_capacity = int(workspace["initial_row_capacity"])
    document_capacity = int(workspace["initial_document_capacity"])
    dtype = getattr(torch, str(values["dtype"]))
    physical_row_width = 3 * channels * serialization.cells_per_brick
    slots = tuple(
        _empty_slot(
            device,
            dtype,
            document_capacity,
            initial_row_capacity,
            physical_row_width,
        )
        for _ in range(2)
    )
    stages = tuple(
        StagedFrameSparseBatch(
            slot_index=index,
            sample_ids=slots[index].sample_ids[:0],
            document_count=0,
        )
        for index in range(2)
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    return FrameSparseDocumentsSource(
        device=device,
        stream=stream,
        slots=slots,
        stages=stages,
        next_slot=0,
        frame_paths=frame_paths,
        height=height,
        width=width,
        channels=channels,
        levels=levels,
        minimum_levels=minimum_levels,
        target_coarsest_dimension=target,
        cells_per_brick=serialization.cells_per_brick,
        dtype=dtype,
        minimum_embedded_scales=minimum_embedded_scales,
        rejection_family=rejection_family,
        epsilon_sampling_seed=int(schedule["sampling_seed"]),
        epsilon_anchor_probability=anchor_probability,
        epsilon_minimum_log2=math.log2(minimum),
        epsilon_maximum_log2=math.log2(maximum),
        epsilon_anchors=torch.tensor(
            anchors, dtype=torch.float32, device=device
        ),
        morton_orders={},
        initial_row_capacity=initial_row_capacity,
    )


def acquire_batch(
    source: FrameSparseDocumentsSource,
    document_count: int,
) -> StagedFrameSparseBatch:
    """Acquire a free slot and publish its source-owned sample-id arena."""

    index = source.next_slot
    slot = source.slots[index]
    reusing_slot = slot.acquired
    if reusing_slot:
        source.stream.wait_event(slot.reuse)
    if document_count > slot.sample_ids.shape[0]:
        if reusing_slot:
            slot.reuse.synchronize()
        slot.sample_ids = torch.empty(
            document_count,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
    slot.acquired = True
    source.next_slot = (index + 1) % len(source.slots)
    staged = source.stages[index]
    staged.sample_ids = slot.sample_ids[:document_count]
    staged.document_count = document_count
    staged.maximum_scale_count = 0
    staged.reusing_slot = reusing_slot
    staged.coefficients = None
    return staged


def stage_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    maximum_scale_count: int,
) -> None:
    """Decode, analyze, and measure at the floor; publish at sampled epsilon.

    The visited tree is closed and measured at the analysis floor, then
    the shared publication functional (``src.data.ztc_publication``)
    decides the sampled-epsilon subtree that is packed as model input.
    The source configuration is authoritative for every sampling
    dimension; the boundary cannot express a per-call override.
    """

    staged.maximum_scale_count = maximum_scale_count
    level = min(source.levels, maximum_scale_count - 1)
    if level < source.minimum_levels:
        raise ValueError(
            f"maximum_scale_count {maximum_scale_count} admits only "
            f"{level} Haar levels, below the configured minimum_levels "
            f"{source.minimum_levels}"
        )
    slot = source.slots[staged.slot_index]
    device = source.device
    count = staged.document_count
    scale_count = maximum_scale_count
    channels = source.channels
    brick = source.cells_per_brick
    keys = [int(value) for value in staged.sample_ids[:count].tolist()]
    frame_indices = [key % len(source.frame_paths) for key in keys]
    with torch.cuda.device(device), torch.cuda.stream(source.stream):
        exponents = [
            _scale_exponent(scale, level) for scale in range(level + 1)
        ]
        orders = tuple(
            _morton_order_for_exponent(source, exponent)
            for exponent in exponents
        )
        analysis_epsilon = torch.tensor(
            2.0**source.epsilon_minimum_log2,
            dtype=torch.float32,
            device=device,
        )
        _, log_relative_epsilon = _sample_relative_epsilons(source, keys)
        device_sample_ids = torch.tensor(
            keys, dtype=torch.int64, device=device
        )
        rejection = source.rejection_family
        (
            rejection_w_own,
            rejection_w_sibling_deviation,
            rejection_w_concentration,
            rejection_budget,
            rejection_tiebreak_seed,
        ) = draw_rejection_operands(
            device_sample_ids,
            sampling_seed=rejection.sampling_seed,
            w_own_bounds=rejection.w_own_bounds,
            w_sibling_deviation_bounds=(
                rejection.w_sibling_deviation_bounds
            ),
            w_concentration_bounds=rejection.w_concentration_bounds,
            budget_bounds=rejection.budget_bounds,
        )
        # analytic_sparse_haar rejection-parameter column order:
        # log-epsilon, w_own, w_sibling_deviation, w_concentration,
        # budget-as-float (-1.0 = no budget).
        rejection_parameters = torch.stack(
            (
                log_relative_epsilon,
                rejection_w_own,
                rejection_w_sibling_deviation,
                rejection_w_concentration,
                rejection_budget.to(torch.float32),
            ),
            dim=1,
        )
        per_scale_values = [[] for _ in range(level + 1)]
        per_scale_ordinals = [[] for _ in range(level + 1)]
        per_scale_documents = [[] for _ in range(level + 1)]
        per_scale_significant = [[] for _ in range(level + 1)]
        per_scale_masks = [[] for _ in range(level + 1)]
        per_scale_log_epsilon = [[] for _ in range(level + 1)]
        counts_host = [
            [0] * count for _ in range(scale_count)
        ]
        squared_sums = torch.zeros(
            count, scale_count, dtype=torch.float32, device=device
        )
        nonzero_counts = torch.zeros(
            count, scale_count, dtype=torch.int64, device=device
        )
        document_rms = torch.zeros(
            count, dtype=torch.float32, device=device
        )
        mask_weights = torch.tensor(
            (1, 2, 4, 8), dtype=torch.int32, device=device
        )
        for document in range(count):
            raster = (
                _decode_cover_crop(
                    source.frame_paths[frame_indices[document]],
                    source.height,
                    source.width,
                )
                .to(device)
                .to(torch.float32)
                .mul_(1.0 / 255.0)
                .view(source.height, source.width, channels)
                .permute(2, 0, 1)
                .contiguous()
            )
            row_values, rms = _analyze_frame_haar(
                raster, level, orders, brick
            )
            document_rms[document] = rms
            threshold = rms * analysis_epsilon
            magnitudes = [rows.abs().amax(dim=1) for rows in row_values]
            significant = [None] * (level + 1)
            descend = [None] * (level + 1)
            subtree_max = [None] * (level + 1)
            for scale in range(level, 0, -1):
                flags = magnitudes[scale] > threshold
                significant[scale] = flags
                if scale < level:
                    descend[scale] = flags | (
                        descend[scale + 1].view(-1, 4).any(dim=1)
                    )
                    subtree_max[scale] = torch.maximum(
                        magnitudes[scale],
                        subtree_max[scale + 1].view(-1, 4).amax(dim=1),
                    )
                else:
                    descend[scale] = flags
                    subtree_max[scale] = magnitudes[scale]
            safe_rms = torch.clamp(rms, min=_FLOAT32_TINY)
            for scale in range(level + 1):
                if scale == 0:
                    row_count = row_values[0].shape[0]
                    ordinals = torch.arange(
                        row_count, dtype=torch.int64, device=device
                    )
                    rows = row_values[0]
                    significant_rows = torch.ones(
                        row_count, dtype=torch.bool, device=device
                    )
                    edges = torch.zeros(
                        row_count, 4, dtype=torch.float32, device=device
                    )
                    if level >= 1:
                        masks = descend[1].to(torch.uint8)
                        edges[:, 0] = subtree_max[1]
                    else:
                        masks = torch.zeros(
                            row_count, dtype=torch.uint8, device=device
                        )
                else:
                    ordinals = torch.nonzero(descend[scale]).view(-1)
                    row_count = ordinals.shape[0]
                    rows = row_values[scale].index_select(0, ordinals)
                    significant_rows = significant[scale].index_select(
                        0, ordinals
                    )
                    if scale < level:
                        masks = (
                            (
                                descend[scale + 1]
                                .view(-1, 4)
                                .index_select(0, ordinals)
                                .to(torch.int32)
                                * mask_weights
                            )
                            .sum(dim=1)
                            .to(torch.uint8)
                        )
                        edges = (
                            subtree_max[scale + 1]
                            .view(-1, 4)
                            .index_select(0, ordinals)
                        )
                    else:
                        masks = torch.zeros(
                            row_count, dtype=torch.uint8, device=device
                        )
                        edges = torch.zeros(
                            row_count, 4, dtype=torch.float32, device=device
                        )
                per_scale_values[scale].append(rows)
                per_scale_ordinals[scale].append(ordinals)
                per_scale_documents[scale].append(
                    torch.full(
                        (row_count,),
                        document,
                        dtype=torch.int64,
                        device=device,
                    )
                )
                per_scale_significant[scale].append(significant_rows)
                per_scale_masks[scale].append(masks)
                per_scale_log_epsilon[scale].append(
                    torch.log(
                        torch.clamp(edges / safe_rms, min=_FLOAT32_TINY)
                    )
                )
                counts_host[scale][document] = row_count
                squared_sums[document, scale] = rows.square().sum()
                nonzero_counts[document, scale] = rows.ne(0.0).sum()
        total_rows = sum(sum(row) for row in counts_host)
        if total_rows + 1 > slot.row_capacity:
            if staged.reusing_slot:
                slot.reuse.synchronize()
            _allocate_row_arena(
                slot,
                max(total_rows + 1, slot.row_capacity * 2),
                3 * channels * brick,
                source.dtype,
                device,
            )
        def flat(blocks: list[list[torch.Tensor]]) -> list[torch.Tensor]:
            return [
                tensor
                for scale in range(level + 1)
                for tensor in blocks[scale]
            ]

        floor_values = torch.cat(flat(per_scale_values)).to(source.dtype)
        floor_document_ids = torch.cat(flat(per_scale_documents))
        floor_scale_ids = torch.cat([
            torch.full(
                (counts_host[scale][document],),
                scale,
                dtype=torch.int64,
                device=device,
            )
            for scale in range(level + 1)
            for document in range(count)
        ])
        floor_ordinals = torch.cat(flat(per_scale_ordinals))
        floor_valid_counts = torch.cat([
            torch.full(
                (counts_host[scale][document],),
                brick * (channels if scale == 0 else 3 * channels),
                dtype=torch.int32,
                device=device,
            )
            for scale in range(level + 1)
            for document in range(count)
        ])
        floor_significant = torch.cat(flat(per_scale_significant))
        floor_masks = torch.cat(flat(per_scale_masks))
        floor_edges = torch.cat(flat(per_scale_log_epsilon))
        if total_rows > 0:
            plan = plan_sampled_epsilon_publication(
                document_ids=floor_document_ids,
                scale_ids=floor_scale_ids,
                ordinals=floor_ordinals,
                log_critical_epsilon=floor_edges,
                successor_masks=floor_masks,
                log_relative_epsilon=log_relative_epsilon,
                w_own=rejection_w_own,
                w_sibling_deviation=rejection_w_sibling_deviation,
                w_concentration=rejection_w_concentration,
                budget=rejection_budget,
                tiebreak_seed=rejection_tiebreak_seed,
                minimum_embedded_scales=source.minimum_embedded_scales,
                document_count=count,
                scale_count=scale_count,
            )
            destinations = plan.destinations
            slot.values[: total_rows + 1].index_copy_(
                0, destinations, floor_values
            )
            slot.document_ids[: total_rows + 1].index_copy_(
                0, destinations, floor_document_ids
            )
            slot.scale_ids[: total_rows + 1].index_copy_(
                0, destinations, floor_scale_ids
            )
            slot.ordinals[: total_rows + 1].index_copy_(
                0, destinations, floor_ordinals
            )
            slot.valid_counts[: total_rows + 1].index_copy_(
                0, destinations, floor_valid_counts
            )
            slot.significant[: total_rows + 1].index_copy_(
                0, destinations, floor_significant
            )
            slot.successor_masks[: total_rows + 1].index_copy_(
                0, destinations, plan.successor_masks
            )
            slot.log_critical_epsilon[: total_rows + 1].index_copy_(
                0, destinations, floor_edges
            )
            slot.logical_row_count.copy_(plan.logical_row_count)
            scale_offsets = plan.scale_offsets
            scale_document_offsets = plan.scale_document_offsets
        else:
            slot.logical_row_count.zero_()
            scale_offsets = torch.zeros(
                scale_count + 1, dtype=torch.int64, device=device
            )
            scale_document_offsets = torch.zeros(
                scale_count, count + 1, dtype=torch.int64, device=device
            )
        slot.status.zero_()
        slot.required_row_capacity.fill_(total_rows)
        slot.required_work_capacity.zero_()
        cell_counts = [
            (source.height >> exponent) * (source.width >> exponent)
            for exponent in exponents
        ]
        dense_valid = [
            cell_counts[scale] * (channels if scale == 0 else 3 * channels)
            for scale in range(level + 1)
        ] + [0] * (scale_count - level - 1)
        brick_capacities = [
            cell_counts[scale] // brick for scale in range(level + 1)
        ] + [0] * (scale_count - level - 1)
        ground_truth_scale_valid_counts = (
            torch.tensor(dense_valid, dtype=torch.int64, device=device)
            .expand(count, scale_count)
            .clone()
        )
        scale_capacities = (
            torch.tensor(brick_capacities, dtype=torch.int64, device=device)
            .expand(count, scale_count)
            .clone()
        )
        field_geometry = (
            torch.tensor(
                [[
                    source.height,
                    source.width,
                    level,
                    brick,
                    level + 1,
                ]],
                dtype=torch.int64,
                device=device,
            )
            .expand(count, 5)
            .clone()
        )
        coefficient_layout_geometry = (
            torch.tensor(
                [[
                    source.height,
                    source.width,
                    level,
                    brick,
                    channels,
                ]],
                dtype=torch.int64,
                device=device,
            )
            .expand(count, 5)
            .clone()
        )
        provenance = torch.tensor(
            [
                [frame_indices[document], keys[document]]
                for document in range(count)
            ],
            dtype=torch.int64,
        ).to(device)
        staged.coefficients = PackedSparseHaarCoefficients(
            values=slot.values[:total_rows],
            document_ids=slot.document_ids[:total_rows],
            scale_ids=slot.scale_ids[:total_rows],
            ordinals=slot.ordinals[:total_rows],
            valid_counts=slot.valid_counts[:total_rows],
            significant=slot.significant[:total_rows],
            successor_masks=slot.successor_masks[:total_rows],
            log_critical_epsilon=slot.log_critical_epsilon[:total_rows],
            logical_row_count=slot.logical_row_count,
            status=slot.status,
            required_row_capacity=slot.required_row_capacity,
            required_work_capacity=slot.required_work_capacity,
            scale_offsets=scale_offsets,
            scale_document_offsets=scale_document_offsets,
            scale_capacities=scale_capacities,
            document_scale_counts=torch.full(
                (count,), level + 1, dtype=torch.int64, device=device
            ),
            field_geometry=field_geometry,
            document_rms=document_rms,
            ground_truth_scale_squared_sums=squared_sums,
            ground_truth_scale_valid_counts=(
                ground_truth_scale_valid_counts
            ),
            ground_truth_scale_nonzero_counts=nonzero_counts,
            log_relative_epsilon=log_relative_epsilon,
            rejection_parameters=rejection_parameters,
            coefficient_layout_geometry=coefficient_layout_geometry,
            source_kind_ids=torch.full(
                (count,), FRAME_KIND, dtype=torch.int64, device=device
            ),
            source_artifact_ids=torch.tensor(
                frame_indices, dtype=torch.int64, device=device
            ),
            source_parameter_bytes=provenance.view(torch.uint8).reshape(-1),
            source_parameter_offsets=(
                torch.arange(
                    count + 1, dtype=torch.int64, device=device
                )
                * PROVENANCE_WIDTH
            ),
            channels=channels,
            cells_per_brick=brick,
            scale_count=scale_count,
        )
        slot.completion.record(source.stream)


def retire_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
) -> PackedSparseHaarCoefficients | None:
    """Publish the staged batch; growth already happened at staging.

    The physical rows span the measured floor arena; the device logical
    row count bounds the surviving sampled-epsilon publication, exactly
    like the analytic production path.
    """

    source.slots[staged.slot_index].completion.synchronize()
    return staged.coefficients


def release_batch(
    source: FrameSparseDocumentsSource,
    staged: StagedFrameSparseBatch,
    consumer_stream: torch.cuda.Stream,
) -> None:
    """Transfer slot-reuse authority only after all consumers completed."""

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
