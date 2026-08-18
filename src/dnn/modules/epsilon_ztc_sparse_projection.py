"""Bounded sparse projection for document-global epsilon-ZTC programs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _program_forward_kernel(
    features,
    document_ids,
    row_base,
    stage_ids,
    token_document_offsets,
    active_stage_counts,
    atom_codes,
    atom_biases,
    logical_row_count,
    output,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    coordinate = tl.program_id(1)
    dimensions = tl.arange(0, LATENT_BLOCK)
    dimension_live = dimensions < LATENT_DIM
    live = row < tl.load(logical_row_count)
    base = tl.load(row_base)
    document = tl.load(document_ids + base + row, mask=live, other=0).to(
        tl.int64
    )
    active_stages = tl.load(
        active_stage_counts + document, mask=live, other=0
    ).to(tl.int32)
    token_start = tl.load(
        token_document_offsets + document, mask=live, other=0
    ).to(tl.int64)
    feature = tl.load(
        features + row * LATENT_DIM + dimensions,
        mask=live & dimension_live,
        other=0.0,
    ).to(tl.float32)
    value = 0.0
    for stage in tl.static_range(STAGE_COUNT):
        stage_live = live & (stage < active_stages)
        code = tl.load(
            stage_ids + token_start + stage,
            mask=stage_live,
            other=0,
        ).to(tl.int64)
        atom_offset = (
            ((stage * CODEBOOK_SIZE + code) * 8 + coordinate) * LATENT_DIM
        )
        atom = tl.load(
            atom_codes + atom_offset + dimensions,
            mask=stage_live & dimension_live,
            other=0.0,
        ).to(tl.float32)
        contribution = tl.sum(feature * atom, axis=0)
        contribution += tl.load(
            atom_biases + (stage * CODEBOOK_SIZE + code) * 8 + coordinate,
            mask=stage_live,
            other=0.0,
        ).to(tl.float32)
        value += contribution
    tl.store(output + row * 8 + coordinate, tl.where(live, value, 0.0))


@triton.jit
def _program_feature_backward_kernel(
    output_gradient,
    document_ids,
    row_base,
    stage_ids,
    token_document_offsets,
    active_stage_counts,
    atom_codes,
    logical_row_count,
    feature_gradient,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    dimensions = tl.arange(0, LATENT_BLOCK)
    dimension_live = dimensions < LATENT_DIM
    live = row < tl.load(logical_row_count)
    base = tl.load(row_base)
    document = tl.load(document_ids + base + row, mask=live, other=0).to(
        tl.int64
    )
    active_stages = tl.load(
        active_stage_counts + document, mask=live, other=0
    ).to(tl.int32)
    token_start = tl.load(
        token_document_offsets + document, mask=live, other=0
    ).to(tl.int64)
    gradient = tl.zeros((LATENT_BLOCK,), tl.float32)
    for stage in tl.static_range(STAGE_COUNT):
        stage_live = live & (stage < active_stages)
        code = tl.load(
            stage_ids + token_start + stage,
            mask=stage_live,
            other=0,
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
                mask=stage_live & dimension_live,
                other=0.0,
            ).to(tl.float32)
            gradient += output_value_gradient * atom
    tl.store(
        feature_gradient + row * LATENT_DIM + dimensions,
        tl.where(live, gradient, 0.0),
        mask=dimension_live,
    )


@triton.jit
def _program_parameter_backward_kernel(
    output_gradient,
    features,
    document_offsets,
    row_base,
    stage_ids,
    token_document_offsets,
    active_stage_counts,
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
    base = tl.load(row_base)
    start = tl.load(document_offsets + document).to(tl.int64) - base
    stop = tl.load(document_offsets + document + 1).to(tl.int64) - base
    active_stages = tl.load(active_stage_counts + document).to(tl.int32)
    token_start = tl.load(token_document_offsets + document).to(tl.int64)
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
        gradient = tl.where(stage < active_stages, gradient, 0.0)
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
        stage_ids + token_start + stage,
        mask=stage < active_stages,
        other=0,
    ).to(tl.int64)
    parameter = (stage * CODEBOOK_SIZE + code) * 8 + coordinate
    tl.atomic_add(bias_gradient + parameter, bias_value_gradient)
    tl.atomic_add(
        atom_gradient + parameter * LATENT_DIM + dimensions,
        atom_value_gradient,
        mask=dimension_live,
    )


class _SparseProgramProjection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        features: torch.Tensor,
        document_ids: torch.Tensor,
        document_offsets: torch.Tensor,
        row_base: torch.Tensor,
        stage_ids: torch.Tensor,
        token_document_offsets: torch.Tensor,
        active_stage_counts: torch.Tensor,
        atom_codes: torch.Tensor,
        atom_biases: torch.Tensor,
        logical_row_count: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        row_count, latent_dim = features.shape
        stage_count, codebook_size = atom_codes.shape[:2]
        _program_forward_kernel[(row_count, 8)](
            features,
            document_ids,
            row_base,
            stage_ids,
            token_document_offsets,
            active_stage_counts,
            atom_codes,
            atom_biases,
            logical_row_count,
            output,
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
            row_base,
            stage_ids,
            token_document_offsets,
            active_stage_counts,
            atom_codes,
            logical_row_count,
        )
        ctx.stage_count = stage_count
        ctx.codebook_size = codebook_size
        return output

    @staticmethod
    def backward(ctx, output_gradient: torch.Tensor):
        (
            features,
            document_ids,
            document_offsets,
            row_base,
            stage_ids,
            token_document_offsets,
            active_stage_counts,
            atom_codes,
            logical_row_count,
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
        _program_feature_backward_kernel[(row_count,)](
            output_gradient,
            document_ids,
            row_base,
            stage_ids,
            token_document_offsets,
            active_stage_counts,
            atom_codes,
            logical_row_count,
            feature_gradient,
            LATENT_DIM=latent_dim,
            LATENT_BLOCK=latent_block,
            STAGE_COUNT=ctx.stage_count,
            CODEBOOK_SIZE=ctx.codebook_size,
            num_warps=4,
        )
        _program_parameter_backward_kernel[(
            document_offsets.shape[0] - 1,
            ctx.stage_count,
            8,
        )](
            output_gradient,
            features,
            document_offsets,
            row_base,
            stage_ids,
            token_document_offsets,
            active_stage_counts,
            atom_gradient,
            bias_gradient,
            LATENT_DIM=latent_dim,
            LATENT_BLOCK=latent_block,
            ROW_BLOCK=16,
            STAGE_COUNT=ctx.stage_count,
            CODEBOOK_SIZE=ctx.codebook_size,
            num_warps=4,
        )
        return (
            feature_gradient,
            None,
            None,
            None,
            None,
            None,
            None,
            atom_gradient,
            bias_gradient,
            None,
            None,
        )


def sparse_epsilon_ztc_program_contributions(
    features: torch.Tensor,
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    row_base: torch.Tensor,
    stage_ids: torch.Tensor,
    token_document_offsets: torch.Tensor,
    active_stage_counts: torch.Tensor,
    atom_codes: torch.Tensor,
    atom_biases: torch.Tensor,
    logical_row_count: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project selected document programs over retained rows in one launch."""

    if features.shape[0] == 0:
        return features.new_empty((0, 8), dtype=torch.float32)
    if logical_row_count is None:
        logical_row_count = document_offsets[-1]
    if output is None:
        output = torch.empty(
            (features.shape[0], 8),
            dtype=torch.float32,
            device=features.device,
        )
    elif torch.compiler.is_compiling():
        # Compile-visible path: the forward kernel writes rows
        # [0, features.shape[0]) of the caller-owned workspace arena; under
        # Inductor a mutated arena (or slice) operand is materialized and
        # cloned over the arena's storage, so publish a fresh tensor of the
        # arena's geometry instead and return that.  zeros_like keeps any
        # tail rows past the launch grid defined.  Eager keeps writing into
        # the caller's buffer unchanged.
        output = torch.zeros_like(output)
    return _SparseProgramProjection.apply(
        features,
        document_ids,
        document_offsets,
        row_base,
        stage_ids,
        token_document_offsets,
        active_stage_counts,
        atom_codes,
        atom_biases,
        logical_row_count,
        output,
    )


__all__ = ["sparse_epsilon_ztc_program_contributions"]
