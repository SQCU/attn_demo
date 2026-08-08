"""Autograd-safe scale-major to causal scatter with fused index rebasing."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_rows_kernel(
    source,
    global_indices,
    destination,
    index_base,
    row_count,
    width,
    source_row_stride,
    source_column_stride,
    destination_row_stride,
    destination_column_stride,
    ROWS: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.program_id(1) * COLUMNS + tl.arange(0, COLUMNS)
    row_live = rows < row_count
    column_live = columns < width
    destination_rows = tl.load(
        global_indices + rows,
        mask=row_live,
        other=index_base,
    ).to(tl.int64) - index_base
    values = tl.load(
        source
        + rows[:, None] * source_row_stride
        + columns[None, :] * source_column_stride,
        mask=row_live[:, None] & column_live[None, :],
        other=0.0,
    )
    tl.store(
        destination
        + destination_rows[:, None] * destination_row_stride
        + columns[None, :] * destination_column_stride,
        values,
        mask=row_live[:, None] & column_live[None, :],
    )


@triton.jit
def _gather_rows_kernel(
    source,
    global_indices,
    destination,
    index_base,
    row_count,
    width,
    source_row_stride,
    source_column_stride,
    destination_row_stride,
    destination_column_stride,
    ROWS: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.program_id(1) * COLUMNS + tl.arange(0, COLUMNS)
    row_live = rows < row_count
    column_live = columns < width
    source_rows = tl.load(
        global_indices + rows,
        mask=row_live,
        other=index_base,
    ).to(tl.int64) - index_base
    values = tl.load(
        source
        + source_rows[:, None] * source_row_stride
        + columns[None, :] * source_column_stride,
        mask=row_live[:, None] & column_live[None, :],
        other=0.0,
    )
    tl.store(
        destination
        + rows[:, None] * destination_row_stride
        + columns[None, :] * destination_column_stride,
        values,
        mask=row_live[:, None] & column_live[None, :],
    )


def _launch_scatter(
    source: torch.Tensor,
    indices: torch.Tensor,
    destination: torch.Tensor,
    index_base: int,
) -> None:
    rows, width = source.shape
    grid = (triton.cdiv(rows, 8), triton.cdiv(width, 128))
    _scatter_rows_kernel[grid](
        source,
        indices,
        destination,
        index_base,
        rows,
        width,
        source.stride(0),
        source.stride(1),
        destination.stride(0),
        destination.stride(1),
        ROWS=8,
        COLUMNS=128,
    )


def _launch_gather(
    source: torch.Tensor,
    indices: torch.Tensor,
    destination: torch.Tensor,
    index_base: int,
) -> None:
    rows, width = destination.shape
    grid = (triton.cdiv(rows, 8), triton.cdiv(width, 128))
    _gather_rows_kernel[grid](
        source,
        indices,
        destination,
        index_base,
        rows,
        width,
        source.stride(0),
        source.stride(1),
        destination.stride(0),
        destination.stride(1),
        ROWS=8,
        COLUMNS=128,
    )


class _ScaleMajorCausalScatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output_rows, index_base, *operands):
        scale_count = len(operands) // 2
        projected = operands[:scale_count]
        indices = operands[scale_count:]
        if not projected or len(indices) != scale_count:
            raise ValueError("scatter requires paired scale values and indices")
        if any(not value.is_cuda for value in (*projected, *indices)):
            raise ValueError("sparse causal scatter requires CUDA tensors")
        width = projected[0].shape[1]
        output = projected[0].new_empty(output_rows, width)
        for values, positions in zip(projected, indices, strict=True):
            _launch_scatter(values, positions, output, index_base)
        ctx.save_for_backward(*indices)
        ctx.projected_metadata = tuple(
            (value.shape, value.dtype, value.device) for value in projected
        )
        ctx.index_base = index_base
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        gradients = []
        for positions, (shape, dtype, device) in zip(
            ctx.saved_tensors,
            ctx.projected_metadata,
            strict=True,
        ):
            gradient = torch.empty(shape, dtype=dtype, device=device)
            _launch_gather(
                output_gradient,
                positions,
                gradient,
                ctx.index_base,
            )
            gradients.append(gradient)
        return (None, None, *gradients, *(None for _ in ctx.saved_tensors))


def scatter_scale_major_to_causal(
    projected_scales: tuple[torch.Tensor, ...],
    global_sequence_indices: tuple[torch.Tensor, ...],
    *,
    index_base: int,
    output_rows: int,
) -> torch.Tensor:
    """Scatter projected scales without concatenation or rebased indices."""

    if len(projected_scales) != len(global_sequence_indices):
        raise ValueError("every projected scale requires one causal index")
    return _ScaleMajorCausalScatter.apply(
        output_rows,
        index_base,
        *projected_scales,
        *global_sequence_indices,
    )


__all__ = ["scatter_scale_major_to_causal"]
