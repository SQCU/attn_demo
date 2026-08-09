"""Purpose-built sparse incremental epsilon-ZTC RVQ tensor operations."""

import torch
import triton
import triton.language as tl


@triton.jit
def _radix_embedding_forward_kernel(
    positions,
    weight,
    terminal_offsets,
    output,
    row_capacity,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    RADIX_COUNT: tl.constexpr,
    TERMINAL_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    live_rows = tl.load(terminal_offsets + TERMINAL_COUNT - 1)
    if row >= live_rows:
        return
    dimensions = tl.arange(0, LATENT_BLOCK)
    live_dimensions = dimensions < LATENT_DIM
    position = tl.load(positions + row).to(tl.int64)
    value = tl.zeros((LATENT_BLOCK,), tl.float32)
    for radix in tl.static_range(RADIX_COUNT):
        digit = ((position >> (8 * radix)) & 255) + 256 * radix
        value += tl.load(
            weight + digit * LATENT_DIM + dimensions,
            mask=live_dimensions,
            other=0.0,
        ).to(tl.float32)
    value *= RADIX_COUNT ** -0.5
    tl.store(
        output + row * LATENT_DIM + dimensions,
        value,
        mask=live_dimensions,
    )


@triton.jit
def _radix_embedding_backward_kernel(
    output_gradient,
    positions,
    terminal_offsets,
    weight_gradient,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    RADIX_COUNT: tl.constexpr,
    TERMINAL_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    live_rows = tl.load(terminal_offsets + TERMINAL_COUNT - 1)
    if row >= live_rows:
        return
    dimensions = tl.arange(0, LATENT_BLOCK)
    live_dimensions = dimensions < LATENT_DIM
    position = tl.load(positions + row).to(tl.int64)
    gradient = tl.load(
        output_gradient + row * LATENT_DIM + dimensions,
        mask=live_dimensions,
        other=0.0,
    ).to(tl.float32) * (RADIX_COUNT ** -0.5)
    for radix in tl.static_range(RADIX_COUNT):
        digit = ((position >> (8 * radix)) & 255) + 256 * radix
        tl.atomic_add(
            weight_gradient + digit * LATENT_DIM + dimensions,
            gradient,
            mask=live_dimensions,
        )


@triton.jit
def _live_silu_forward_kernel(
    values,
    terminal_offsets,
    output,
    row_capacity,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    TERMINAL_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    live_rows = tl.load(terminal_offsets + TERMINAL_COUNT - 1)
    if row >= live_rows:
        return
    columns = tl.arange(0, BLOCK)
    live = columns < width
    value = tl.load(values + row * width + columns, mask=live, other=0.0)
    tl.store(output + row * width + columns, value * tl.sigmoid(value), mask=live)


@triton.jit
def _live_silu_backward_kernel(
    output_gradient,
    values,
    terminal_offsets,
    input_gradient,
    row_capacity,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    TERMINAL_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    live_rows = tl.load(terminal_offsets + TERMINAL_COUNT - 1)
    if row >= live_rows:
        return
    columns = tl.arange(0, BLOCK)
    live = columns < width
    value = tl.load(values + row * width + columns, mask=live, other=0.0)
    gradient = tl.load(
        output_gradient + row * width + columns,
        mask=live,
        other=0.0,
    )
    sigmoid = tl.sigmoid(value)
    tl.store(
        input_gradient + row * width + columns,
        gradient * sigmoid * (1.0 + value * (1.0 - sigmoid)),
        mask=live,
    )


class _RadixEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, weight, terminal_offsets, radix_count):
        rows = positions.shape[0]
        latent_dim = weight.shape[1]
        output = torch.empty(
            rows, latent_dim, dtype=weight.dtype, device=weight.device
        )
        _radix_embedding_forward_kernel[(rows,)](
            positions,
            weight,
            terminal_offsets,
            output,
            rows,
            LATENT_DIM=latent_dim,
            LATENT_BLOCK=triton.next_power_of_2(latent_dim),
            RADIX_COUNT=radix_count,
            TERMINAL_COUNT=terminal_offsets.shape[0],
            num_warps=4,
        )
        ctx.save_for_backward(positions, terminal_offsets)
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.radix_count = radix_count
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        positions, terminal_offsets = ctx.saved_tensors
        weight_gradient = torch.zeros(
            ctx.weight_shape,
            dtype=ctx.weight_dtype,
            device=positions.device,
        )
        _radix_embedding_backward_kernel[(positions.shape[0],)](
            output_gradient.contiguous(),
            positions,
            terminal_offsets,
            weight_gradient,
            LATENT_DIM=ctx.weight_shape[1],
            LATENT_BLOCK=triton.next_power_of_2(ctx.weight_shape[1]),
            RADIX_COUNT=ctx.radix_count,
            TERMINAL_COUNT=terminal_offsets.shape[0],
            num_warps=4,
        )
        return None, weight_gradient, None, None


class _LiveSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, terminal_offsets):
        output = torch.empty_like(values)
        _live_silu_forward_kernel[(values.shape[0],)](
            values,
            terminal_offsets,
            output,
            values.shape[0],
            width=values.shape[1],
            BLOCK=triton.next_power_of_2(values.shape[1]),
            TERMINAL_COUNT=terminal_offsets.shape[0],
            num_warps=4,
        )
        ctx.save_for_backward(values, terminal_offsets)
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        values, terminal_offsets = ctx.saved_tensors
        input_gradient = torch.empty_like(values)
        _live_silu_backward_kernel[(values.shape[0],)](
            output_gradient.contiguous(),
            values,
            terminal_offsets,
            input_gradient,
            values.shape[0],
            width=values.shape[1],
            BLOCK=triton.next_power_of_2(values.shape[1]),
            TERMINAL_COUNT=terminal_offsets.shape[0],
            num_warps=4,
        )
        return input_gradient, None


@triton.jit
def _document_moment_kernel(
    source,
    features,
    document_offsets,
    prior_moments,
    source_weight,
    output,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    dimensions = tl.arange(0, LATENT_BLOCK)
    dimension_live = dimensions < LATENT_DIM
    start = tl.load(document_offsets + document).to(tl.int64)
    stop = tl.load(document_offsets + document + 1).to(tl.int64)
    moment = tl.load(
        prior_moments + document * LATENT_DIM + dimensions,
        mask=dimension_live,
        other=0.0,
    ).to(tl.float32)
    for row_start in range(start, stop, ROW_BLOCK):
        rows = row_start + tl.arange(0, ROW_BLOCK)
        row_live = rows < stop
        projected = tl.zeros((ROW_BLOCK, LATENT_BLOCK), tl.float32)
        for coordinate in tl.static_range(8):
            values = tl.load(
                source + rows * 8 + coordinate,
                mask=row_live,
                other=0.0,
            ).to(tl.float32)
            weights = tl.load(
                source_weight + dimensions * 8 + coordinate,
                mask=dimension_live,
                other=0.0,
            ).to(tl.float32)
            projected += values[:, None] * weights[None, :]
        spatial = tl.load(
            features + rows[:, None] * LATENT_DIM + dimensions[None, :],
            mask=row_live[:, None] & dimension_live[None, :],
            other=0.0,
        ).to(tl.float32)
        moment += tl.sum(projected * spatial, axis=0)
    tl.store(
        output + document * LATENT_DIM + dimensions,
        moment,
        mask=dimension_live,
    )


@triton.jit
def _decode_forward_kernel(
    features,
    document_ids,
    document_offsets,
    stage_ids,
    atom_codes,
    atom_biases,
    base_field,
    output,
    row_count,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    DOCUMENT_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    coordinate = tl.program_id(1)
    live_rows = tl.load(document_offsets + DOCUMENT_COUNT)
    if row >= live_rows:
        return
    dimensions = tl.arange(0, LATENT_BLOCK)
    dimension_live = dimensions < LATENT_DIM
    document = tl.load(document_ids + row).to(tl.int64)
    feature = tl.load(
        features + row * LATENT_DIM + dimensions,
        mask=dimension_live,
        other=0.0,
    ).to(tl.float32)
    value = tl.load(base_field + coordinate).to(tl.float32)
    for stage in tl.static_range(STAGE_COUNT):
        code = tl.load(
            stage_ids + document * STAGE_COUNT + stage
        ).to(tl.int64)
        atom_offset = (
            ((stage * CODEBOOK_SIZE + code) * 8 + coordinate) * LATENT_DIM
        )
        atom = tl.load(
            atom_codes + atom_offset + dimensions,
            mask=dimension_live,
            other=0.0,
        ).to(tl.float32)
        value += tl.sum(feature * atom, axis=0)
        value += tl.load(
            atom_biases + (stage * CODEBOOK_SIZE + code) * 8 + coordinate
        ).to(tl.float32)
    tl.store(output + row * 8 + coordinate, value, mask=row < row_count)


@triton.jit
def _decode_feature_backward_kernel(
    output_gradient,
    document_ids,
    document_offsets,
    stage_ids,
    atom_codes,
    feature_gradient,
    row_count,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    DOCUMENT_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    live_rows = tl.load(document_offsets + DOCUMENT_COUNT)
    if row >= live_rows:
        return
    dimensions = tl.arange(0, LATENT_BLOCK)
    dimension_live = dimensions < LATENT_DIM
    document = tl.load(document_ids + row).to(tl.int64)
    gradient = tl.zeros((LATENT_BLOCK,), tl.float32)
    for stage in tl.static_range(STAGE_COUNT):
        code = tl.load(
            stage_ids + document * STAGE_COUNT + stage
        ).to(tl.int64)
        for coordinate in tl.static_range(8):
            output_value_gradient = tl.load(
                output_gradient + row * 8 + coordinate
            ).to(tl.float32)
            atom_offset = (
                ((stage * CODEBOOK_SIZE + code) * 8 + coordinate)
                * LATENT_DIM
            )
            atom = tl.load(
                atom_codes + atom_offset + dimensions,
                mask=dimension_live,
                other=0.0,
            ).to(tl.float32)
            gradient += output_value_gradient * atom
    tl.store(
        feature_gradient + row * LATENT_DIM + dimensions,
        gradient,
        mask=(row < row_count) & dimension_live,
    )


@triton.jit
def _decode_parameter_backward_kernel(
    output_gradient,
    features,
    document_offsets,
    stage_ids,
    atom_gradient,
    bias_gradient,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
):
    document = tl.program_id(0)
    stage = tl.program_id(1)
    coordinate = tl.program_id(2)
    dimensions = tl.arange(0, LATENT_BLOCK)
    dimension_live = dimensions < LATENT_DIM
    start = tl.load(document_offsets + document).to(tl.int64)
    stop = tl.load(document_offsets + document + 1).to(tl.int64)
    atom_value_gradient = tl.zeros((LATENT_BLOCK,), tl.float32)
    bias_value_gradient = 0.0
    for row_start in range(start, stop, ROW_BLOCK):
        rows = row_start + tl.arange(0, ROW_BLOCK)
        row_live = rows < stop
        gradient = tl.load(
            output_gradient + rows * 8 + coordinate,
            mask=row_live,
            other=0.0,
        ).to(tl.float32)
        feature = tl.load(
            features + rows[:, None] * LATENT_DIM + dimensions[None, :],
            mask=row_live[:, None] & dimension_live[None, :],
            other=0.0,
        ).to(tl.float32)
        atom_value_gradient += tl.sum(
            gradient[:, None] * feature,
            axis=0,
        )
        bias_value_gradient += tl.sum(gradient, axis=0)
    code = tl.load(
        stage_ids + document * STAGE_COUNT + stage
    ).to(tl.int64)
    parameter = (stage * CODEBOOK_SIZE + code) * 8 + coordinate
    tl.atomic_add(bias_gradient + parameter, bias_value_gradient)
    tl.atomic_add(
        atom_gradient + parameter * LATENT_DIM + dimensions,
        atom_value_gradient,
        mask=dimension_live,
    )


@triton.jit
def _decode_base_backward_kernel(
    output_gradient,
    base_gradient,
    row_count,
    ROW_BLOCK: tl.constexpr,
):
    coordinate = tl.program_id(0)
    value = 0.0
    for row_start in range(0, row_count, ROW_BLOCK):
        rows = row_start + tl.arange(0, ROW_BLOCK)
        value += tl.sum(tl.load(
            output_gradient + rows * 8 + coordinate,
            mask=rows < row_count,
            other=0.0,
        ).to(tl.float32), axis=0)
    tl.store(base_gradient + coordinate, value)


class _DecodeStraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        source: torch.Tensor,
        features: torch.Tensor,
        document_ids: torch.Tensor,
        document_offsets: torch.Tensor,
        stage_ids: torch.Tensor,
        atom_codes: torch.Tensor,
        atom_biases: torch.Tensor,
        base_field: torch.Tensor,
    ) -> torch.Tensor:
        row_count = source.shape[0]
        latent_dim = features.shape[1]
        stage_count, codebook_size = atom_codes.shape[:2]
        output = torch.zeros_like(source, dtype=torch.float32)
        _decode_forward_kernel[(row_count, 8)](
            features,
            document_ids,
            document_offsets,
            stage_ids,
            atom_codes,
            atom_biases,
            base_field,
            output,
            row_count,
            LATENT_DIM=latent_dim,
            LATENT_BLOCK=triton.next_power_of_2(latent_dim),
            STAGE_COUNT=stage_count,
            CODEBOOK_SIZE=codebook_size,
            DOCUMENT_COUNT=document_offsets.shape[0] - 1,
            num_warps=1,
        )
        ctx.save_for_backward(
            features,
            document_ids,
            document_offsets,
            stage_ids,
            atom_codes,
        )
        ctx.source_dtype = source.dtype
        ctx.stage_count = stage_count
        ctx.codebook_size = codebook_size
        return output

    @staticmethod
    def backward(ctx, output_gradient: torch.Tensor):
        (
            features,
            document_ids,
            document_offsets,
            stage_ids,
            atom_codes,
        ) = ctx.saved_tensors
        row_count, latent_dim = features.shape
        latent_block = triton.next_power_of_2(latent_dim)
        output_gradient = output_gradient.contiguous()
        feature_gradient = torch.zeros_like(features)
        atom_gradient = torch.zeros_like(atom_codes)
        bias_gradient = torch.zeros(
            ctx.stage_count,
            ctx.codebook_size,
            8,
            dtype=torch.float32,
            device=features.device,
        )
        base_gradient = torch.zeros(
            8, dtype=torch.float32, device=features.device
        )
        _decode_feature_backward_kernel[(row_count,)](
            output_gradient,
            document_ids,
            document_offsets,
            stage_ids,
            atom_codes,
            feature_gradient,
            row_count,
            LATENT_DIM=latent_dim,
            LATENT_BLOCK=latent_block,
            STAGE_COUNT=ctx.stage_count,
            CODEBOOK_SIZE=ctx.codebook_size,
            DOCUMENT_COUNT=document_offsets.shape[0] - 1,
            num_warps=4,
        )
        _decode_parameter_backward_kernel[(
            document_offsets.shape[0] - 1,
            ctx.stage_count,
            8,
        )](
            output_gradient,
            features,
            document_offsets,
            stage_ids,
            atom_gradient,
            bias_gradient,
            LATENT_DIM=latent_dim,
            LATENT_BLOCK=latent_block,
            ROW_BLOCK=16,
            STAGE_COUNT=ctx.stage_count,
            CODEBOOK_SIZE=ctx.codebook_size,
            num_warps=4,
        )
        _decode_base_backward_kernel[(8,)](
            output_gradient,
            base_gradient,
            row_count,
            ROW_BLOCK=128,
            num_warps=4,
        )
        return (
            output_gradient.to(ctx.source_dtype),
            feature_gradient,
            None,
            None,
            None,
            atom_gradient,
            bias_gradient,
            base_gradient,
        )


def incremental_document_moment_sums(
    source: torch.Tensor,
    features: torch.Tensor,
    document_offsets: torch.Tensor,
    prior_moments: torch.Tensor,
    source_weight: torch.Tensor,
) -> torch.Tensor:
    """Update detached document moments without row-sized intermediates."""

    document_count, latent_dim = prior_moments.shape
    output = torch.empty_like(prior_moments)
    _document_moment_kernel[(document_count,)](
        source.detach(),
        features.detach(),
        document_offsets,
        prior_moments,
        source_weight.detach(),
        output,
        LATENT_DIM=latent_dim,
        LATENT_BLOCK=triton.next_power_of_2(latent_dim),
        ROW_BLOCK=16,
        num_warps=4,
    )
    return output


def decode_incremental_straight_through(
    source: torch.Tensor,
    features: torch.Tensor,
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    stage_ids: torch.Tensor,
    atom_codes: torch.Tensor,
    atom_biases: torch.Tensor,
    base_field: torch.Tensor,
) -> torch.Tensor:
    """Decode current hard routes with the exact straight-through gradient."""

    return _DecodeStraightThrough.apply(
        source,
        features,
        document_ids,
        document_offsets,
        stage_ids,
        atom_codes,
        atom_biases,
        base_field,
    )


def live_radix_position_embedding(
    positions: torch.Tensor,
    weight: torch.Tensor,
    terminal_offsets: torch.Tensor,
    radix_count: int,
) -> torch.Tensor:
    """Sum byte-radix embeddings without reading inactive capacity rows."""

    return _RadixEmbedding.apply(
        positions, weight, terminal_offsets, radix_count
    )


def live_silu(
    values: torch.Tensor,
    terminal_offsets: torch.Tensor,
) -> torch.Tensor:
    """Apply SiLU only to the device-selected live prefix."""

    return _LiveSiLU.apply(values, terminal_offsets)


__all__ = [
    "decode_incremental_straight_through",
    "incremental_document_moment_sums",
    "live_radix_position_embedding",
    "live_silu",
]
