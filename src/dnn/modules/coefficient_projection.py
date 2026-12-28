"""Compact Torch-BF16 execution of the production coefficient affines."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from de_fault_transformer.factorized_projection import ConfiguredProjection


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


def coefficient_projection_gain(
    input_lane_counts: torch.Tensor,
    parameter_lane_count: int,
    exponent: float,
) -> torch.Tensor:
    """One declared lane gain, with opposite exponents on the affine pair."""

    return (parameter_lane_count / input_lane_counts.to(torch.float32)).pow(exponent)


@torch.compile(fullgraph=True, dynamic=True)
def scale_coefficient_projection(
    values: torch.Tensor,
    input_lane_counts: torch.Tensor,
    parameter_lane_count: int,
    exponent: float,
) -> torch.Tensor:
    """Scale the compact affine boundary without changing population units."""

    gains = coefficient_projection_gain(input_lane_counts, parameter_lane_count, exponent)
    return (values.float() * gains[:, None]).to(values.dtype)


class CoefficientPatchProjection(ConfiguredProjection):
    """Production affine over only the live input/output rectangle.

    H is parameter capacity, not an instruction to allocate zero carrier
    lanes. Calling the module retains ordinary hooks and parameter ownership.
    """

    def forward(self, values: torch.Tensor, output_lane_count: int) -> torch.Tensor:
        return F.linear(
            values, self.weight[:output_lane_count, :values.shape[1]],
            None if self.bias is None else self.bias[:output_lane_count],
        )


def initialize_coefficient_projection_biases_(
    *projections: ConfiguredProjection,
) -> None:
    """Start learned coefficient affines without a synthetic DC signal."""

    with torch.no_grad():
        for projection in projections:
            match projection.bias:
                case None:
                    pass
                case bias:
                    bias.zero_()


def _torch_bf16_autoembedding_affine(
    lane_count: int,
    embedding: ConfiguredProjection,
    unembedding: ConfiguredProjection,
) -> torch.Tensor:
    """Compose the live rectangle of one Torch-BF16 affine pair."""

    embedding_weight = embedding.weight[:, :lane_count]
    unembedding_weight = unembedding.weight[:lane_count, :]
    weight = torch.matmul(
        unembedding_weight,
        embedding_weight,
    )
    match embedding.bias, unembedding.bias:
        case None, None:
            intercept = weight.new_zeros(lane_count)
        case None, output_bias:
            intercept = output_bias[:lane_count]
        case input_bias, None:
            intercept = F.linear(input_bias, unembedding_weight)
        case input_bias, output_bias:
            intercept = F.linear(
                input_bias,
                unembedding_weight,
                output_bias[:lane_count],
            )
    return torch.cat((weight, intercept[:, None]), dim=1)


def autoembed_coefficient_row_live_prefixes(
    values: torch.Tensor,
    projection_family_ids: torch.Tensor,
    input_lane_counts: torch.Tensor,
    coarsest_embedding: ConfiguredProjection,
    refined_embedding: ConfiguredProjection,
    coarsest_unembedding: ConfiguredProjection,
    refined_unembedding: ConfiguredProjection,
    gain_exponent: float,
) -> torch.Tensor:
    """Apply Torch-BF16 production affine parameters without H-wide rows.

    Standalone autoembedding admits only the ``torch_bf16`` coefficient
    backend. Its two configured projections are ordinary affine maps, so the
    live input columns and output rows determine the composed ``K*C -> K*C`` map.
    This is the same learned parameterization without an alternate projection
    bank or an ``N x H`` zero-extended data carrier. Input-quantizing backends
    are deliberately outside this functional's domain because their response
    cannot be reconstructed by an affine composition.
    """

    affines = torch.stack((
        _torch_bf16_autoembedding_affine(
            values.shape[1], coarsest_embedding, coarsest_unembedding,
        ),
        _torch_bf16_autoembedding_affine(
            values.shape[1], refined_embedding, refined_unembedding,
        ),
    ))
    # Reciprocal gains cancel on the linear part: (B A (g x) + B a + b)/g.
    # Only the affine intercept needs its row gain; do not stream x twice.
    return apply_coefficient_row_affines(
        values, projection_family_ids, affines,
        coefficient_projection_gain(input_lane_counts, coarsest_embedding.weight.shape[1], -gain_exponent),
    )


__all__ = [
    "CoefficientPatchProjection",
    "scale_coefficient_projection",
    "autoembed_coefficient_row_live_prefixes",
    "initialize_coefficient_projection_biases_",
]
