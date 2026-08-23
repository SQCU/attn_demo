"""Spinner checkerboard boards as module-true sparse coefficient documents.

The board math (the 2026-08-20 rotation/shear schedules) is the only
content-side code here. Every coefficient, statistic, and row of the
published documents comes from the repository's shared sparse
ground-truth chain: ``haar_coefficients_from_child_moments`` forms the
orthonormal coefficients from exact child sums, ``plane_inverse``
supplies compact Morton ranks, ``sparse_parseval_rms`` the document
RMS, ``stream_sparse_haar_ground_truth_ztc`` the support threshold,
ancestor closure, continuous critical-epsilon field, and counted
publication, and ``reject_sparse_coefficients`` the ground-truth
epsilon rejection — the same calls the analytic dragon source makes.
"""

from collections.abc import Mapping
import math

import torch

from src.data.analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarWorkspace,
    PackedSourceMetadataProgram,
    allocate_sparse_haar_workspace,
    bind_sparse_haar_producer_arena,
)
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.morton import plane_inverse
from src.data.sparse_coefficient_rejection import (
    compile_ground_truth_epsilon_rejection,
    reject_sparse_coefficients,
)
from src.data.sparse_coefficient_rejection_kernels import (
    allocate_sampled_epsilon_publication_arena,
)
from src.data.sparse_haar_functional import (
    haar_coefficients_from_child_moments,
    sparse_parseval_rms,
)
from src.data.sparse_haar_ztc_stream import (
    CompiledSparseHaarTransform,
    SparseHaarZTCInputStream,
    stream_sparse_haar_ground_truth_ztc,
)
from src.data.ztc_rejection import (
    RejectionFamilyConfiguration,
    draw_rejection_operands,
)


_ISO_COLOR_A = (0.75, 0.35, 0.55)
_ISO_COLOR_B = (0.35, 0.5537, 0.55)
_SPINNER_GAUGE_PROGRAM_ROW_TAG = 4100
_SPINNER_GAUGE_PROGRAM_FRACTIONAL_BITS = 8


def _render_board_pooled(
    size: int,
    pose: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Render one board from its source-owned public pose program."""

    theta, shear = pose.unbind(0)
    supersize = size * 2
    coordinates = torch.linspace(
        -1.0, 1.0, supersize, dtype=torch.float64, device=device
    )
    grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    cos_t = torch.cos(-theta)
    sin_t = torch.sin(-theta)
    rotated_x = cos_t * grid_x - sin_t * grid_y
    rotated_y = sin_t * grid_x + cos_t * grid_y
    board_x = rotated_x - shear * rotated_y
    board_y = rotated_y
    frequency = 4.0
    parity = (
        torch.floor(board_x * frequency) + torch.floor(board_y * frequency)
    ).remainder(2.0)
    pooled = parity.view(size, 2, size, 2).mean(dim=(1, 3))
    return pooled


def _render_frame(
    size: int,
    board: str,
    pose: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    pooled = _render_board_pooled(
        size, pose, device
    )
    if board == "gray":
        frame = pooled[..., None].expand(size, size, 3)
    else:
        color_a = torch.tensor(_ISO_COLOR_A, dtype=torch.float64, device=device)
        color_b = torch.tensor(_ISO_COLOR_B, dtype=torch.float64, device=device)
        frame = pooled[..., None] * color_a + (1.0 - pooled[..., None]) * color_b
        if board == "iso_swapped":
            frame = frame[..., [2, 0, 1]]
    return frame.to(torch.float32)


class _SpinnerSlot:
    def __init__(
        self,
        *,
        device: torch.device,
        document_capacity: int,
        workspace: PackedSparseHaarWorkspace,
    ) -> None:
        self.sample_ids = torch.empty(
            document_capacity, dtype=torch.int64, device="cpu", pin_memory=True
        )
        self.device_sample_ids = torch.empty(
            document_capacity, dtype=torch.int64, device=device
        )
        self.workspace = workspace
        self.sampled = None
        self.completion = torch.cuda.Event(blocking=False)
        self.reuse = torch.cuda.Event(blocking=False)
        self.acquired = False


class StagedSpinnerBatch:
    def __init__(self, slot_index: int) -> None:
        self.slot_index = slot_index
        self.sample_ids: torch.Tensor | None = None
        self.document_count = 0
        self.maximum_scale_count = 0
        self.coefficients = None


class SpinnerBoardSource:
    """Two-slot device producer of spinner-board sparse documents."""

    def __init__(
        self,
        *,
        device: torch.device,
        stream: torch.cuda.Stream,
        slots: tuple[_SpinnerSlot, _SpinnerSlot],
        size: int,
        levels: int,
        frames: int,
        board: str,
        channels: int,
        cells_per_brick: int,
        scalar_order: str,
        relative_epsilon: float,
        rejection_family: RejectionFamilyConfiguration,
        dtype: torch.dtype,
    ) -> None:
        self.device = device
        self.stream = stream
        self.slots = slots
        self.next_slot = 0
        self.size = size
        self.levels = levels
        self.frames = frames
        self.board = board
        self.channels = channels
        self.cells_per_brick = cells_per_brick
        self.scalar_order = scalar_order
        self.relative_epsilon = relative_epsilon
        self.rejection_family = rejection_family
        self.dtype = dtype
        self.morton_orders = {}

    def morton_order(self, grid: int) -> torch.Tensor:
        if grid not in self.morton_orders:
            ranks = plane_inverse(grid, grid, device=self.device)
            self.morton_orders[grid] = torch.argsort(ranks)
        return self.morton_orders[grid]


def rows_per_document(size: int, levels: int, cells_per_brick: int) -> int:
    coarse = size >> levels
    total = -(-(coarse * coarse) // cells_per_brick)
    for scale in range(1, levels + 1):
        grid = size >> (levels - scale + 1)
        total += -(-(grid * grid) // cells_per_brick)
    return total


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    rejection_configuration: RejectionFamilyConfiguration,
) -> SpinnerBoardSource:
    values = config if isinstance(config, Mapping) else vars(config)
    size = int(values["size"])
    levels = int(values["levels"])
    frames = int(values["frames"])
    board = str(values["board"])
    channels = int(values["channels"])
    cells_per_brick = int(serialization.cells_per_brick)
    document_capacity = int(values["initial_document_capacity"])
    per_document = rows_per_document(size, levels, cells_per_brick)
    row_capacity = document_capacity * (per_document + 64)
    reference = torch.empty(0, dtype=torch.float32, device=device)
    slots = tuple(
        _SpinnerSlot(
            device=device,
            document_capacity=document_capacity,
            workspace=allocate_sparse_haar_workspace(
                reference,
                row_capacity=row_capacity,
                work_capacity=row_capacity * 8,
                text_tile_capacity=1,
                text_point_capacity=1,
                document_capacity=document_capacity,
                maximum_scale_count=levels + 1,
                physical_row_width=3 * channels * cells_per_brick,
                cells_per_brick=cells_per_brick,
            ),
        )
        for _ in range(2)
    )
    return SpinnerBoardSource(
        device=device,
        stream=torch.cuda.Stream(device=device),
        slots=slots,
        size=size,
        levels=levels,
        frames=frames,
        board=board,
        channels=channels,
        cells_per_brick=cells_per_brick,
        scalar_order=serialization.scalar_order,
        relative_epsilon=float(values["relative_epsilon"]),
        rejection_family=rejection_configuration,
        dtype=getattr(torch, str(values["dtype"])),
    )


def acquire_batch(
    source: SpinnerBoardSource, document_count: int
) -> StagedSpinnerBatch:
    index = source.next_slot
    slot = source.slots[index]
    if slot.acquired:
        source.stream.wait_event(slot.reuse)
    slot.acquired = True
    source.next_slot = (index + 1) % 2
    staged = StagedSpinnerBatch(index)
    staged.sample_ids = slot.sample_ids[:document_count]
    staged.document_count = document_count
    return staged


def _fill_candidates(operands, workspace: PackedSparseHaarWorkspace) -> None:
    """Fill candidate coefficient rows for one staged spinner batch.

    Coefficients are formed by ``haar_coefficients_from_child_moments``
    on exact child sums of the rendered board; Morton brick order comes
    from ``plane_inverse``; everything after the candidate arrays is
    the shared ground-truth ZTC stream.
    """

    source, staged, image_sizes, public_metadata_values = operands
    device = source.device
    size = source.size
    levels = source.levels
    channels = source.channels
    cpb = source.cells_per_brick
    count = staged.document_count
    width = 3 * channels * cpb

    frames = []
    for document in range(count):
        frame = _render_frame(
            size,
            source.board,
            public_metadata_values[document],
            device,
        )
        frames.append(frame)
    raster = torch.stack(frames, dim=0)  # [D, H, W, C] float32

    # Exact child-sum pyramid: sums[e] holds cell sums at span 2**e.
    sums = [raster.permute(0, 3, 1, 2)]  # [D, C, H, W] span-1 sums
    for _ in range(levels):
        previous = sums[-1]
        pooled = previous.view(
            previous.shape[0],
            previous.shape[1],
            previous.shape[2] // 2,
            2,
            previous.shape[3] // 2,
            2,
        ).sum(dim=(3, 5))
        sums.append(pooled)

    rows_values = []
    rows_documents = []
    rows_scales = []
    rows_ordinals = []
    documents = torch.arange(count, dtype=torch.int64, device=device)

    # Scale 0: approximation at the coarsest span.
    coarse_grid = size >> levels
    span = 1 << levels
    coarse = sums[levels] / span  # orthonormal approximation [D, C, g, g]
    order = source.morton_order(coarse_grid)
    coarse_cells = coarse.reshape(count, channels, coarse_grid * coarse_grid)
    coarse_cells = coarse_cells[:, :, order]  # morton cell order
    bricks0 = -(-(coarse_grid * coarse_grid) // cpb)
    coarse_rows = coarse_cells.reshape(count, channels, bricks0, cpb)
    coarse_rows = (
        coarse_rows.permute(0, 2, 3, 1)
        if source.scalar_order == "cell_major_component_minor"
        else coarse_rows.permute(0, 2, 1, 3)
    ).reshape(count * bricks0, channels * cpb)
    padded = torch.zeros(
        count * bricks0, width, dtype=torch.float32, device=device
    )
    padded[:, : channels * cpb] = coarse_rows
    rows_values.append(padded)
    rows_documents.append(documents.repeat_interleave(bricks0))
    rows_scales.append(
        torch.zeros(count * bricks0, dtype=torch.int64, device=device)
    )
    rows_ordinals.append(
        torch.arange(bricks0, dtype=torch.int64, device=device).repeat(count)
    )

    # Detail scales 1..levels.
    for scale in range(1, levels + 1):
        exponent = levels - scale + 1
        span = 1 << exponent
        grid = size >> exponent
        finer = sums[exponent - 1]  # [D, C, 2g, 2g] child sums
        quads = finer.view(count, channels, grid, 2, grid, 2)
        ul = quads[:, :, :, 0, :, 0]
        ur = quads[:, :, :, 0, :, 1]
        ll = quads[:, :, :, 1, :, 0]
        lr = quads[:, :, :, 1, :, 1]
        child_sums = torch.stack((ul, ur, ll, lr), dim=2)  # [D, C, 4, g, g]
        child_sums = child_sums.permute(0, 3, 4, 2, 1).reshape(
            count * grid * grid, 4, channels
        )
        spans = torch.full(
            (count * grid * grid,), span, dtype=torch.float32, device=device
        )
        approximation = torch.empty(
            count * grid * grid, channels, dtype=torch.float32, device=device
        )
        details = torch.empty(
            count * grid * grid, 3, channels, dtype=torch.float32, device=device
        )
        haar_coefficients_from_child_moments(
            child_sums.to(torch.float32),
            spans,
            approximation,
            details,
        )
        order = source.morton_order(grid)
        node_details = details.view(count, grid * grid, 3, channels)
        node_details = node_details[:, order]
        bricks = -(-(grid * grid) // cpb)
        brick_rows = node_details.view(count, bricks, cpb, 3, channels)
        brick_rows = (
            brick_rows.permute(0, 1, 2, 3, 4)
            if source.scalar_order == "cell_major_component_minor"
            else brick_rows.permute(0, 1, 3, 4, 2)
        ).reshape(count * bricks, width)
        rows_values.append(brick_rows)
        rows_documents.append(documents.repeat_interleave(bricks))
        rows_scales.append(
            torch.full(
                (count * bricks,), scale, dtype=torch.int64, device=device
            )
        )
        rows_ordinals.append(
            torch.arange(bricks, dtype=torch.int64, device=device).repeat(
                count
            )
        )

    values = torch.cat(rows_values, dim=0)
    document_ids = torch.cat(rows_documents, dim=0)
    scale_ids = torch.cat(rows_scales, dim=0)
    ordinals = torch.cat(rows_ordinals, dim=0)
    total = values.shape[0]

    workspace.candidate_values[:total].copy_(values)
    workspace.candidate_document_ids[:total].copy_(document_ids)
    workspace.candidate_scale_ids[:total].copy_(scale_ids)
    workspace.candidate_ordinals[:total].copy_(ordinals)
    workspace.candidate_count.fill_(total)

    sparse_parseval_rms(
        workspace.candidate_document_ids,
        workspace.candidate_values,
        workspace.candidate_count,
        image_sizes[:count],
        workspace.document_square_sums,
        workspace.document_rms,
        channels=channels,
    )


def stage_batch(
    source: SpinnerBoardSource,
    staged: StagedSpinnerBatch,
    maximum_scale_count: int,
) -> None:
    staged.maximum_scale_count = maximum_scale_count
    scale_count = source.levels + 1
    if maximum_scale_count != scale_count:
        raise ValueError(
            "the spinner source is an exact full-depth operand: requested "
            f"{maximum_scale_count} scales for a {scale_count}-scale board"
        )
    slot = source.slots[staged.slot_index]
    count = staged.document_count
    workspace = slot.workspace
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        device_sample_ids = slot.device_sample_ids[:count]
        device_sample_ids.copy_(staged.sample_ids, non_blocking=True)

        image_sizes = torch.full(
            (count, 2), source.size, dtype=torch.int64, device=source.device
        )
        levels_tensor = torch.full(
            (count,), source.levels, dtype=torch.int64, device=source.device
        )
        relative = torch.full(
            (count,),
            source.relative_epsilon,
            dtype=torch.float32,
            device=source.device,
        )
        provenance = torch.tensor(
            tuple(b"spinner-board-v1"),
            dtype=torch.uint8,
            device=source.device,
        ).repeat(count)
        provenance_offsets = (
            torch.arange(
                count + 1, dtype=torch.int64, device=source.device
            )
            * 16
        )
        progress = device_sample_ids.remainder(source.frames).to(
            torch.float64
        ) / source.frames
        public_metadata_values = (
            torch.stack(
                (
                    2.0 * math.pi * progress,
                    0.6 * torch.sin(2.0 * math.pi * 3.0 * progress),
                ),
                dim=1,
            )
            * (1 << _SPINNER_GAUGE_PROGRAM_FRACTIONAL_BITS)
        ).round().to(torch.int64)
        public_metadata_program = PackedSourceMetadataProgram(
            row_tags=torch.full(
                (count,),
                _SPINNER_GAUGE_PROGRAM_ROW_TAG,
                dtype=torch.int64,
                device=source.device,
            ),
            values=public_metadata_values,
            document_row_offsets=torch.arange(
                count + 1, dtype=torch.int64, device=source.device
            ),
            residual_flags=torch.ones(
                count, dtype=torch.bool, device=source.device
            ),
        )
        coarse_grid = source.size >> source.levels
        geometry = PackedAnalyticFieldGeometry(
            image_sizes=image_sizes,
            levels=levels_tensor,
            relative_epsilon=relative,
            analysis_relative_epsilon=relative,
            log_relative_epsilon=relative.log(),
            support_document_ids=torch.arange(
                count, dtype=torch.int64, device=source.device
            ),
            support_bounds=torch.zeros(
                count, 4, dtype=torch.int64, device=source.device
            ),
            source_kind_ids=torch.zeros(
                count, dtype=torch.int64, device=source.device
            ),
            source_artifact_ids=torch.zeros(
                count, dtype=torch.int64, device=source.device
            ),
            source_parameter_bytes=provenance,
            source_parameter_offsets=provenance_offsets,
            public_metadata_program=public_metadata_program,
            maximum_scale_count=scale_count,
            maximum_morton_bit_count=(
                (coarse_grid - 1).bit_length() + max(scale_count - 2, 0)
            ),
            maximum_root_row_count=-(
                -(coarse_grid * coarse_grid) // source.cells_per_brick
            ),
            channels=source.channels,
            cells_per_brick=source.cells_per_brick,
        )
        w_own, w_sibling, w_concentration, budget, seed = (
            draw_rejection_operands(
                device_sample_ids,
                sampling_seed=source.rejection_family.sampling_seed,
                w_own_bounds=source.rejection_family.w_own_bounds,
                w_sibling_deviation_bounds=(
                    source.rejection_family.w_sibling_deviation_bounds
                ),
                w_concentration_bounds=(
                    source.rejection_family.w_concentration_bounds
                ),
                budget_bounds=source.rejection_family.budget_bounds,
            )
        )
        output = bind_sparse_haar_producer_arena(
            geometry,
            workspace,
            rejection_w_own=w_own,
            rejection_w_sibling_deviation=w_sibling,
            rejection_w_concentration=w_concentration,
            rejection_budget=budget,
            rejection_tiebreak_seed=seed,
            rejection_minimum_threshold_scale=(
                source.rejection_family.minimum_threshold_scale
            ),
            rejection_budget_minimum_scale=(
                source.rejection_family.budget_minimum_scale
            ),
        )
        input_stream = SparseHaarZTCInputStream(
            transform=CompiledSparseHaarTransform(
                function=_fill_candidates,
                operands=(
                    source,
                    staged,
                    image_sizes,
                    public_metadata_program.values.to(torch.float64)
                    / (1 << _SPINNER_GAUGE_PROGRAM_FRACTIONAL_BITS),
                ),
            ),
            geometry=geometry,
            output=output,
        )
        coefficients, _continuation = stream_sparse_haar_ground_truth_ztc(
            input_stream, workspace
        )
        if slot.sampled is None:
            slot.sampled = allocate_sampled_epsilon_publication_arena(
                workspace.values,
                row_capacity=workspace.row_capacity,
                scale_capacity=workspace.maximum_scale_count,
                document_capacity=count,
            )
        selected, _rejection = reject_sparse_coefficients(
            coefficients,
            compile_ground_truth_epsilon_rejection(
                row_count=workspace.row_capacity,
                document_count=count,
                scale_count=scale_count,
                minimum_threshold_scale=(
                    source.rejection_family.minimum_threshold_scale
                ),
            ),
            slot.sampled,
        )
        staged.coefficients = selected
        slot.completion.record(source.stream)


def retire_batch(source: SpinnerBoardSource, staged: StagedSpinnerBatch):
    torch.cuda.current_stream(source.device).wait_event(
        source.slots[staged.slot_index].completion
    )
    return staged.coefficients


def release_batch(
    source: SpinnerBoardSource,
    staged: StagedSpinnerBatch,
    consumer_stream: torch.cuda.Stream,
) -> None:
    source.slots[staged.slot_index].reuse.record(consumer_stream)


def statistics(source: SpinnerBoardSource) -> dict[str, torch.Tensor]:
    return {}


def plan_sample_ids(
    source: SpinnerBoardSource,
    sample_ids: torch.Tensor,
    maximum_scale_count: int,
) -> None:
    del source, sample_ids, maximum_scale_count


__all__ = [
    "SpinnerBoardSource",
    "StagedSpinnerBatch",
    "acquire_batch",
    "open_source",
    "plan_sample_ids",
    "release_batch",
    "retire_batch",
    "stage_batch",
    "statistics",
]
