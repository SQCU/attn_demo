"""Purpose-built sparse incremental epsilon-ZTC RVQ tensor operations."""

import torch
import triton
import triton.language as tl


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
):
    row = tl.program_id(0)
    coordinate = tl.program_id(1)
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
    stage_ids,
    atom_codes,
    feature_gradient,
    row_count,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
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
        output = torch.empty_like(source, dtype=torch.float32)
        _decode_forward_kernel[(row_count, 8)](
            features,
            document_ids,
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
        feature_gradient = torch.empty_like(features)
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
            stage_ids,
            atom_codes,
            feature_gradient,
            row_count,
            LATENT_DIM=latent_dim,
            LATENT_BLOCK=latent_block,
            STAGE_COUNT=ctx.stage_count,
            CODEBOOK_SIZE=ctx.codebook_size,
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


__all__ = [
    "decode_incremental_straight_through",
    "incremental_document_moment_sums",
]
