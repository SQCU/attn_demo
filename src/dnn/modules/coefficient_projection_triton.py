"""Packed row-family affine execution without host-visible row compaction."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["row_count"])
def _row_affine_kernel(
    values, families, affines, intercept_gains, output, row_count,
    LANES: tl.constexpr, TRANSPOSE: tl.constexpr,
    ROWS: tl.constexpr, COLUMNS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.program_id(1) * COLUMNS + tl.arange(0, COLUMNS)
    live = (rows[:, None] < row_count) & (columns[None, :] < LANES)
    family = tl.load(families + rows, rows < row_count, other=0)
    base = family[:, None] * LANES * (LANES + 1)
    accumulator = tl.full((ROWS, COLUMNS), 0, tl.float32)
    for lane in range(LANES):
        value = tl.load(values + rows * LANES + lane, rows < row_count, other=0)
        if TRANSPOSE:
            address = base + lane * (LANES + 1) + columns[None, :]
        else:
            address = base + columns[None, :] * (LANES + 1) + lane
        weight = tl.load(affines + address, live, other=0).to(tl.float32)
        accumulator += value[:, None].to(tl.float32) * weight
    if not TRANSPOSE:
        intercept = tl.load(
            affines + base + columns[None, :] * (LANES + 1) + LANES,
            live, other=0,
        ).to(tl.float32)
        accumulator += intercept * tl.load(intercept_gains + rows, rows < row_count, other=0)[:, None]
    tl.store(output + rows[:, None] * LANES + columns[None, :], accumulator, live)


@triton.jit(do_not_specialize=["row_count"])
def _row_affine_parameter_gradient_kernel(
    values, families, intercept_gains, output_gradient, affine_gradient, row_count,
    LANES: tl.constexpr, ROWS: tl.constexpr, PARAMETERS: tl.constexpr,
):
    """Reduce disjoint packed row tiles into the small FP32 affine gradient."""

    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    parameters = tl.program_id(1) * PARAMETERS + tl.arange(0, PARAMETERS)
    family = tl.program_id(2)
    row_family = tl.load(families + rows, rows < row_count, other=-1)
    live_rows = (rows < row_count) & (row_family == family)
    output_lane = parameters // (LANES + 1)
    input_lane = parameters % (LANES + 1)
    live = live_rows[:, None] & (output_lane[None, :] < LANES)
    value = tl.load(
        values + rows[:, None] * LANES + input_lane[None, :],
        live & (input_lane[None, :] < LANES), other=0,
    ).to(tl.float32)
    gain = tl.load(intercept_gains + rows, live_rows, other=0)
    value = tl.where(input_lane[None, :] == LANES, gain[:, None], value)
    gradient = tl.load(
        output_gradient + rows[:, None] * LANES + output_lane[None, :],
        live, other=0,
    ).to(tl.float32)
    reduced = tl.sum(value * gradient, axis=0)
    tl.atomic_add(
        affine_gradient + family * LANES * (LANES + 1) + parameters,
        reduced, parameters < LANES * (LANES + 1), sem="relaxed",
    )


class _RowAffines(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, families, affines, intercept_gains):
        rows, lanes = values.shape
        output = torch.empty_like(values)
        if rows:
            _row_affine_kernel[(triton.cdiv(rows, 128), triton.cdiv(lanes, 16))](
                values, families, affines, intercept_gains, output, rows,
                LANES=lanes, TRANSPOSE=False, ROWS=128, COLUMNS=16,
            )
        ctx.save_for_backward(values, families, affines, intercept_gains)
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        values, families, affines, intercept_gains = ctx.saved_tensors
        rows, lanes = values.shape
        output_gradient = output_gradient.contiguous()
        values_gradient = None
        affine_gradient = None
        if ctx.needs_input_grad[0]:
            values_gradient = torch.empty_like(values)
            if rows:
                _row_affine_kernel[(triton.cdiv(rows, 128), triton.cdiv(lanes, 16))](
                    output_gradient, families, affines, intercept_gains, values_gradient, rows,
                    LANES=lanes, TRANSPOSE=True, ROWS=128, COLUMNS=16,
                )
        if ctx.needs_input_grad[2]:
            affine_gradient = torch.zeros_like(affines, dtype=torch.float32)
            if rows:
                _row_affine_parameter_gradient_kernel[(
                    triton.cdiv(rows, 256), triton.cdiv(lanes * (lanes + 1), 16),
                    affines.shape[0],
                )](
                    values, families, intercept_gains, output_gradient, affine_gradient, rows,
                    LANES=lanes, ROWS=256, PARAMETERS=16,
                )
            affine_gradient = affine_gradient.to(affines.dtype)
        return values_gradient, None, affine_gradient, None


def apply_coefficient_row_affines(
    values: torch.Tensor,
    projection_family_ids: torch.Tensor,
    affines: torch.Tensor,
    intercept_gains: torch.Tensor,
) -> torch.Tensor:
    """Apply the realized per-family C-by-(C+1) product to each packed row.

    Family IDs are the existing foreign keys into the production affine pair.
    Kernel launch geometry depends only on physical tensor shapes; neither
    forward nor backward builds a selected-family row list. Parameter-gradient
    tiles accumulate in FP32 before returning the affine product's dtype.
    """

    return _RowAffines.apply(
        values.contiguous(), projection_family_ids.contiguous(), affines.contiguous(), intercept_gains.contiguous(),
    )
