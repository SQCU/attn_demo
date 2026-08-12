"""Counted, stable-capacity reductions for epsilon-ZTC field RVQ."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


_RVQ_MAX_PROGRAMS = 128
_POSITION_MAX_RADICES = 8


def _rvq_program_count(row_capacity: int, block_rows: int) -> int:
    return max(
        1,
        min(
            _RVQ_MAX_PROGRAMS,
            triton.cdiv(row_capacity, block_rows),
        ),
    )


@dataclass(slots=True)
class CountedEpsilonZTCFieldRVQWorkspace:
    """Caller-owned arenas for one differentiable field-program encode.

    A and B must receive distinct workspaces until their shared backward has
    completed.  Physical capacity is storage only; ``logical_row_count`` is
    the sole row-presence authority used by every operation below.
    """

    row_capacity: int
    document_capacity: int
    latent_dim: int
    stage_count: int
    codebook_size: int
    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    source_vectors: torch.Tensor
    source_projection_input: torch.Tensor
    position_embeddings: torch.Tensor
    position_features: torch.Tensor
    document_moment_sums: torch.Tensor
    program_contributions: torch.Tensor
    reconstructed_vectors: torch.Tensor
    public_vectors: torch.Tensor
    public_precision: torch.Tensor
    fit_statistics: torch.Tensor
    fit_loss: torch.Tensor
    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    entropy_counts: torch.Tensor
    entropy_bits_per_document: torch.Tensor
    field_location_gradient: torch.Tensor
    field_precision_gradient: torch.Tensor
    position_weight_gradient: torch.Tensor
    position_feature_gradient: torch.Tensor
    source_projection_input_gradient: torch.Tensor
    document_source_gradient: torch.Tensor
    document_feature_gradient: torch.Tensor
    reconstruction_contribution_gradient: torch.Tensor
    reconstruction_source_gradient: torch.Tensor
    reconstruction_base_gradient: torch.Tensor
    public_vector_gradient: torch.Tensor
    fit_source_gradient: torch.Tensor
    fit_reconstructed_gradient: torch.Tensor


def allocate_counted_epsilon_ztc_field_rvq_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    document_capacity: int,
    latent_dim: int,
    stage_count: int,
    codebook_size: int,
    feature_dtype: torch.dtype,
) -> CountedEpsilonZTCFieldRVQWorkspace:
    """Allocate one stable RVQ encode arena outside the model forward."""

    device = reference.device
    return CountedEpsilonZTCFieldRVQWorkspace(
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        latent_dim=latent_dim,
        stage_count=stage_count,
        codebook_size=codebook_size,
        document_offsets=torch.empty(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        document_ids=torch.empty(
            row_capacity, dtype=torch.int64, device=device
        ),
        source_vectors=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        source_projection_input=torch.empty(
            row_capacity, 8, dtype=feature_dtype, device=device
        ),
        position_embeddings=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        position_features=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        document_moment_sums=torch.empty(
            document_capacity,
            latent_dim,
            dtype=torch.float32,
            device=device,
        ),
        program_contributions=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        reconstructed_vectors=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        public_vectors=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        public_precision=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        fit_statistics=torch.empty(
            _RVQ_MAX_PROGRAMS,
            2,
            dtype=torch.float32,
            device=device,
        ),
        fit_loss=torch.empty((), dtype=torch.float32, device=device),
        token_ids=torch.empty(
            document_capacity * stage_count, dtype=torch.int64, device=device
        ),
        token_document_offsets=torch.empty(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        entropy_counts=torch.empty(
            stage_count, codebook_size, dtype=torch.float32, device=device
        ),
        entropy_bits_per_document=torch.empty(
            (), dtype=torch.float32, device=device
        ),
        field_location_gradient=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        field_precision_gradient=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        position_weight_gradient=torch.empty(
            2 * _POSITION_MAX_RADICES * 256,
            latent_dim,
            dtype=feature_dtype,
            device=device,
        ),
        position_feature_gradient=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        source_projection_input_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        document_source_gradient=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        document_feature_gradient=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        reconstruction_contribution_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        reconstruction_source_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        reconstruction_base_gradient=torch.empty(
            8, dtype=torch.float32, device=device
        ),
        public_vector_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        fit_source_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        fit_reconstructed_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
    )


@triton.jit
def _bound_document_offsets_kernel(
    source_offsets,
    logical_row_count,
    destination_offsets,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    index_start = tl.program_id(0) * BLOCK
    index_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while index_start <= DOCUMENTS:
        indices = index_start + lanes
        live = indices <= DOCUMENTS
        offsets = tl.load(source_offsets + indices, mask=live, other=0)
        offsets = tl.maximum(0, tl.minimum(offsets, terminal))
        tl.store(destination_offsets + indices, offsets, mask=live)
        index_start += index_step


@triton.jit
def _document_ids_kernel(
    document_offsets,
    logical_row_count,
    document_ids,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        lower = tl.zeros(rows.shape, tl.int64)
        upper = DOCUMENTS + tl.zeros(rows.shape, tl.int64)
        for _ in range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            probe = middle < upper
            stop = tl.load(
                document_offsets + middle + 1,
                mask=live & probe,
                other=terminal,
            )
            before_stop = rows < stop
            upper = tl.where(live & probe & before_stop, middle, upper)
            lower = tl.where(live & probe & ~before_stop, middle + 1, lower)
        tl.store(document_ids + rows, lower, mask=live)
        row_start += row_step


def prepare_counted_epsilon_ztc_documents(
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    document_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish bounded offsets and row document IDs without expansion."""

    document_count = document_offsets.shape[0] - 1
    if document_count > workspace.document_capacity:
        raise ValueError(
            "epsilon-ZTC RVQ document count exceeds workspace capacity"
        )
    _bound_document_offsets_kernel[
        (_rvq_program_count(document_count + 1, 128),)
    ](
        document_offsets,
        logical_row_count,
        workspace.document_offsets,
        DOCUMENTS=document_count,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )
    _document_ids_kernel[
        (_rvq_program_count(workspace.row_capacity, 128),)
    ](
        workspace.document_offsets,
        logical_row_count,
        workspace.document_ids,
        DOCUMENTS=document_count,
        ROW_CAPACITY=workspace.row_capacity,
        SEARCH_STEPS=max(1, document_count.bit_length()),
        BLOCK=128,
    )
    return (
        workspace.document_offsets[: document_count + 1],
        workspace.document_ids,
    )


@triton.jit
def _initialize_program_statistics_kernel(
    entropy_counts,
    entropy_bits,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    item_count = tl.maximum(DOCUMENTS + 1, STAGES * CODEBOOK_SIZE)
    index_start = tl.program_id(0) * BLOCK
    index_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while index_start < item_count:
        indices = index_start + lanes
        tl.store(
            entropy_counts + indices,
            0.0,
            mask=indices < STAGES * CODEBOOK_SIZE,
        )
        tl.store(entropy_bits + indices, 0.0, mask=indices == 0)
        index_start += index_step


@triton.jit
def _program_token_offsets_kernel(
    active_stage_counts,
    token_offsets,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    count = tl.load(
        active_stage_counts + document,
        mask=document < DOCUMENTS,
        other=0,
    ).to(tl.int64)
    inclusive = tl.cumsum(count, axis=0)
    tl.store(
        token_offsets + document,
        inclusive - count,
        mask=document <= DOCUMENTS,
    )


@triton.jit
def _pack_program_ids_kernel(
    stage_ids,
    active_stage_counts,
    token_offsets,
    token_ids,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    stage = tl.arange(0, BLOCK)
    active = tl.load(active_stage_counts + document).to(tl.int32)
    live = (document < DOCUMENTS) & (stage < STAGES) & (stage < active)
    source = tl.load(
        stage_ids + document * STAGES + stage,
        mask=live,
        other=0,
    )
    destination = tl.load(token_offsets + document).to(tl.int64)
    tl.store(token_ids + destination + stage, source, mask=live)


@triton.jit
def _count_program_ids_kernel(
    stage_ids,
    active_stage_counts,
    entropy_counts,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
):
    document = tl.program_id(0)
    stage = tl.program_id(1)
    document_step = tl.num_programs(0)
    while document < DOCUMENTS:
        code = tl.load(stage_ids + document * STAGES + stage).to(tl.int64)
        active = stage < tl.load(active_stage_counts + document)
        tl.atomic_add(
            entropy_counts + stage * CODEBOOK_SIZE + code,
            1.0,
            mask=(stage < STAGES) & active,
        )
        document += document_step


@triton.jit
def _program_entropy_kernel(
    entropy_counts,
    entropy_bits,
    DOCUMENTS: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    stage = tl.program_id(0)
    codes = tl.arange(0, BLOCK)
    live = codes < CODEBOOK_SIZE
    count = tl.load(
        entropy_counts + stage * CODEBOOK_SIZE + codes,
        mask=live,
        other=0.0,
    ).to(tl.float32)
    denominator = tl.sum(tl.where(live, count, 0.0), axis=0)
    denominator = tl.maximum(denominator, 1.0)
    probability = count / denominator
    contribution = tl.where(
        probability > 0.0,
        -probability * tl.log2(probability),
        0.0,
    )
    tl.atomic_add(entropy_bits, tl.sum(contribution, axis=0))


def publish_counted_epsilon_ztc_program_statistics(
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    stage_ids: torch.Tensor,
    active_stage_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Publish active-prefix token offsets and entropy without transients."""

    document_count = stage_ids.shape[0]
    item_count = max(
        document_count + 1,
        workspace.stage_count * workspace.codebook_size,
    )
    _initialize_program_statistics_kernel[
        (_rvq_program_count(item_count, 128),)
    ](
        workspace.entropy_counts,
        workspace.entropy_bits_per_document,
        DOCUMENTS=document_count,
        STAGES=workspace.stage_count,
        CODEBOOK_SIZE=workspace.codebook_size,
        BLOCK=128,
    )
    _program_token_offsets_kernel[(1,)](
        active_stage_counts,
        workspace.token_document_offsets,
        DOCUMENTS=document_count,
        BLOCK=triton.next_power_of_2(document_count + 1),
    )
    _pack_program_ids_kernel[(document_count,)](
        stage_ids,
        active_stage_counts,
        workspace.token_document_offsets,
        workspace.token_ids,
        DOCUMENTS=document_count,
        STAGES=workspace.stage_count,
        BLOCK=triton.next_power_of_2(workspace.stage_count),
    )
    _count_program_ids_kernel[
        (
            _rvq_program_count(document_count, 1),
            workspace.stage_count,
        )
    ](
        stage_ids,
        active_stage_counts,
        workspace.entropy_counts,
        DOCUMENTS=document_count,
        STAGES=workspace.stage_count,
        CODEBOOK_SIZE=workspace.codebook_size,
    )
    _program_entropy_kernel[(workspace.stage_count,)](
        workspace.entropy_counts,
        workspace.entropy_bits_per_document,
        DOCUMENTS=document_count,
        CODEBOOK_SIZE=workspace.codebook_size,
        BLOCK=triton.next_power_of_2(workspace.codebook_size),
    )
    return (
        workspace.token_ids[: document_count * workspace.stage_count],
        workspace.token_document_offsets[: document_count + 1],
        workspace.entropy_bits_per_document,
    )


@triton.jit
def _field_vectors_forward_kernel(
    location,
    precision,
    logical_row_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        for coordinate in range(4):
            value = tl.load(
                location + rows * 4 + coordinate, mask=live, other=0.0
            ).to(tl.float32)
            tl.store(output + rows * 8 + coordinate, value, mask=live)
            positive = tl.load(
                precision + rows * 4 + coordinate, mask=live, other=1.0
            ).to(tl.float32)
            tl.store(
                output + rows * 8 + 4 + coordinate,
                tl.log(positive),
                mask=live,
            )
        row_start += row_step


@triton.jit
def _field_vectors_backward_kernel(
    output_gradient,
    precision,
    logical_row_count,
    location_gradient,
    precision_gradient,
    ROW_CAPACITY: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        for coordinate in range(4):
            location_value = tl.load(
                output_gradient
                + rows * GRADIENT_ROW_STRIDE
                + coordinate * GRADIENT_COLUMN_STRIDE,
                mask=live,
                other=0.0,
            )
            precision_value = tl.load(
                precision + rows * 4 + coordinate,
                mask=live,
                other=1.0,
            ).to(tl.float32)
            precision_value_gradient = tl.load(
                output_gradient
                + rows * GRADIENT_ROW_STRIDE
                + (4 + coordinate) * GRADIENT_COLUMN_STRIDE,
                mask=live,
                other=0.0,
            ).to(tl.float32) / precision_value
            tl.store(
                location_gradient + rows * 4 + coordinate,
                location_value,
                mask=live,
            )
            tl.store(
                precision_gradient + rows * 4 + coordinate,
                precision_value_gradient,
                mask=live,
            )
        row_start += row_step


class _CountedFieldVectors(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        location,
        precision,
        logical_row_count,
        workspace,
    ):
        output = workspace.source_vectors
        _field_vectors_forward_kernel[
            (_rvq_program_count(output.shape[0], 128),)
        ](
            location,
            precision,
            logical_row_count,
            output,
            ROW_CAPACITY=output.shape[0],
            BLOCK=128,
        )
        ctx.save_for_backward(
            precision,
            logical_row_count,
        )
        ctx.workspace = workspace
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        precision, logical_row_count = ctx.saved_tensors
        location_gradient = ctx.workspace.field_location_gradient
        precision_gradient = ctx.workspace.field_precision_gradient
        location_gradient.zero_()
        precision_gradient.zero_()
        _field_vectors_backward_kernel[
            (_rvq_program_count(precision.shape[0], 128),)
        ](
            output_gradient,
            precision,
            logical_row_count,
            location_gradient,
            precision_gradient,
            ROW_CAPACITY=precision.shape[0],
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK=128,
        )
        return (
            location_gradient,
            precision_gradient,
            None,
            None,
        )


def counted_epsilon_ztc_field_vectors(
    location: torch.Tensor,
    precision: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
) -> torch.Tensor:
    """Form the eight codec coordinates for only device-published rows."""

    return _CountedFieldVectors.apply(
        location,
        precision,
        logical_row_count,
        workspace,
    )


@triton.jit
def _position_embedding_forward_kernel(
    scale_ids,
    ordinals,
    address_row_base,
    weight,
    logical_row_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    RADICES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    base = tl.load(address_row_base)
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_live = columns < WIDTH
    while row < terminal:
        accum = tl.zeros((BLOCK,), tl.float32)
        for coordinate in range(2):
            coordinate_values = scale_ids if coordinate == 0 else ordinals
            value = tl.load(coordinate_values + base + row)
            value = value.to(tl.int64)
            for radix in range(RADICES):
                digit = (value >> (8 * radix)) & 255
                index = coordinate * RADICES * 256 + radix * 256 + digit
                accum += tl.load(
                    weight + index * WIDTH + columns,
                    mask=column_live,
                    other=0.0,
                )
        tl.store(
            output + row * WIDTH + columns,
            accum * (2 * RADICES) ** -0.5,
            mask=column_live,
        )
        row += row_step


@triton.jit
def _position_embedding_backward_kernel(
    scale_ids,
    ordinals,
    address_row_base,
    output_gradient,
    logical_row_count,
    weight_gradient,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    RADICES: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    base = tl.load(address_row_base)
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_live = columns < WIDTH
    while row < terminal:
        gradient = tl.load(
            output_gradient
            + row * GRADIENT_ROW_STRIDE
            + columns * GRADIENT_COLUMN_STRIDE,
            mask=column_live,
            other=0.0,
        ).to(tl.float32) * (2 * RADICES) ** -0.5
        for coordinate in range(2):
            coordinate_values = scale_ids if coordinate == 0 else ordinals
            value = tl.load(coordinate_values + base + row)
            value = value.to(tl.int64)
            for radix in range(RADICES):
                digit = (value >> (8 * radix)) & 255
                index = coordinate * RADICES * 256 + radix * 256 + digit
                tl.atomic_add(
                    weight_gradient + index * WIDTH + columns,
                    gradient,
                    mask=column_live,
                )
        row += row_step


class _CountedPositionEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        scale_ids,
        ordinals,
        address_row_base,
        weight,
        logical_row_count,
        workspace,
        radix_count,
    ):
        output = workspace.position_embeddings
        weight_gradient = workspace.position_weight_gradient
        width = weight.shape[1]
        block = min(256, triton.next_power_of_2(width))
        _position_embedding_forward_kernel[
            (
                _rvq_program_count(output.shape[0], 1),
                triton.cdiv(width, block),
            )
        ](
            scale_ids,
            ordinals,
            address_row_base,
            weight,
            logical_row_count,
            output,
            ROW_CAPACITY=output.shape[0],
            WIDTH=width,
            RADICES=radix_count,
            BLOCK=block,
        )
        ctx.save_for_backward(
            scale_ids,
            ordinals,
            address_row_base,
            logical_row_count,
            weight_gradient,
        )
        ctx.weight_shape = weight.shape
        ctx.radix_count = radix_count
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            scale_ids,
            ordinals,
            address_row_base,
            logical_row_count,
            weight_gradient,
        ) = ctx.saved_tensors
        width = ctx.weight_shape[1]
        block = min(256, triton.next_power_of_2(width))
        weight_gradient = weight_gradient[: ctx.weight_shape[0]]
        weight_gradient.zero_()
        _position_embedding_backward_kernel[
            (
                _rvq_program_count(scale_ids.shape[0], 1),
                triton.cdiv(width, block),
            )
        ](
            scale_ids,
            ordinals,
            address_row_base,
            output_gradient,
            logical_row_count,
            weight_gradient,
            ROW_CAPACITY=scale_ids.shape[0],
            WIDTH=width,
            RADICES=ctx.radix_count,
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK=block,
        )
        return None, None, None, weight_gradient, None, None, None


def counted_epsilon_ztc_field_position_embedding(
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    address_row_base: torch.Tensor,
    weight: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    *,
    radix_count: int,
) -> torch.Tensor:
    """Embed exact scale/Morton pairs without reading the Kcap tail."""

    return _CountedPositionEmbedding.apply(
        scale_ids,
        ordinals,
        address_row_base,
        weight,
        logical_row_count,
        workspace,
        radix_count,
    )


@triton.jit
def _copy_counted_forward_kernel(
    source,
    logical_row_count,
    destination,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    while row_start < terminal:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        value = tl.load(
            source + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        )
        tl.store(
            destination + rows[:, None] * WIDTH + columns[None, :],
            value,
            mask=live[:, None] & (columns[None, :] < WIDTH),
        )
        row_start += row_step


@triton.jit
def _copy_counted_backward_kernel(
    output_gradient,
    logical_row_count,
    input_gradient,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    while row_start < ROW_CAPACITY:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        resident = rows < ROW_CAPACITY
        live = resident & (rows < terminal)
        value = tl.load(
            output_gradient
            + rows[:, None] * GRADIENT_ROW_STRIDE
            + columns[None, :] * GRADIENT_COLUMN_STRIDE,
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        )
        tl.store(
            input_gradient + rows[:, None] * WIDTH + columns[None, :],
            tl.where(live[:, None], value, 0.0),
            mask=resident[:, None] & (columns[None, :] < WIDTH),
        )
        row_start += row_step


class _CopyCounted(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        source,
        logical_row_count,
        destination,
        input_gradient,
    ):
        grid = (
            _rvq_program_count(source.shape[0], 16),
            triton.cdiv(source.shape[1], 64),
        )
        _copy_counted_forward_kernel[grid](
            source,
            logical_row_count,
            destination,
            ROW_CAPACITY=source.shape[0],
            WIDTH=source.shape[1],
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=64,
        )
        ctx.mark_dirty(destination)
        ctx.save_for_backward(logical_row_count, input_gradient)
        ctx.shape = source.shape
        return destination

    @staticmethod
    def backward(ctx, output_gradient):
        logical_row_count, input_gradient = ctx.saved_tensors
        input_gradient.zero_()
        _copy_counted_backward_kernel[(
            _rvq_program_count(ctx.shape[0], 16),
            triton.cdiv(ctx.shape[1], 64),
        )](
            output_gradient,
            logical_row_count,
            input_gradient,
            ROW_CAPACITY=ctx.shape[0],
            WIDTH=ctx.shape[1],
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=64,
        )
        return input_gradient, None, None, None


def copy_counted_epsilon_ztc_features(
    source: torch.Tensor,
    logical_row_count: torch.Tensor,
    destination: torch.Tensor,
    input_gradient: torch.Tensor,
) -> torch.Tensor:
    """Publish a differentiable counted result in caller-owned storage."""

    destination.detach_()
    return _CopyCounted.apply(
        source,
        logical_row_count,
        destination,
        input_gradient,
    )


@triton.jit
def _zero_moments_kernel(
    output,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    document_step = tl.num_programs(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    while document < DOCUMENTS:
        tl.store(
            output + document * WIDTH + columns,
            0.0,
            mask=(document < DOCUMENT_CAPACITY) & (columns < WIDTH),
        )
        document += document_step


@triton.jit
def _document_moments_forward_kernel(
    source,
    features,
    document_ids,
    logical_row_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    while row_start < terminal:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        document = tl.load(document_ids + rows, mask=live, other=0)
        source_value = tl.load(
            source + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        ).to(tl.float32)
        feature_value = tl.load(
            features + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        ).to(tl.float32)
        tl.atomic_add(
            output + document[:, None] * WIDTH + columns[None, :],
            source_value * feature_value,
            mask=(
                live[:, None]
                & (document[:, None] < DOCUMENTS)
                & (columns[None, :] < WIDTH)
            ),
        )
        row_start += row_step


@triton.jit
def _document_moments_backward_kernel(
    output_gradient,
    source,
    features,
    document_ids,
    logical_row_count,
    source_gradient,
    feature_gradient,
    ROW_CAPACITY: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    WIDTH: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    while row_start < terminal:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        document = tl.load(document_ids + rows, mask=live, other=0)
        gradient = tl.load(
            output_gradient
            + document[:, None] * GRADIENT_ROW_STRIDE
            + columns[None, :] * GRADIENT_COLUMN_STRIDE,
            mask=(
                live[:, None]
                & (document[:, None] < DOCUMENTS)
                & (columns[None, :] < WIDTH)
            ),
            other=0.0,
        ).to(tl.float32)
        source_value = tl.load(
            source + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        ).to(tl.float32)
        feature_value = tl.load(
            features + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        ).to(tl.float32)
        tl.store(
            source_gradient + rows[:, None] * WIDTH + columns[None, :],
            gradient * feature_value,
            mask=live[:, None] & (columns[None, :] < WIDTH),
        )
        tl.store(
            feature_gradient + rows[:, None] * WIDTH + columns[None, :],
            gradient * source_value,
            mask=live[:, None] & (columns[None, :] < WIDTH),
        )
        row_start += row_step


class _CountedDocumentMoments(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        source,
        features,
        document_ids,
        logical_row_count,
        workspace,
        document_count,
    ):
        output = workspace.document_moment_sums
        source_gradient = workspace.document_source_gradient
        feature_gradient = workspace.document_feature_gradient
        width = source.shape[1]
        _zero_moments_kernel[
            (
                _rvq_program_count(document_count, 1),
                triton.cdiv(width, 64),
            )
        ](
            output,
            DOCUMENTS=document_count,
            DOCUMENT_CAPACITY=output.shape[0],
            WIDTH=width,
            BLOCK=64,
        )
        _document_moments_forward_kernel[
            (
                _rvq_program_count(source.shape[0], 8),
                triton.cdiv(width, 32),
            )
        ](
            source,
            features,
            document_ids,
            logical_row_count,
            output,
            ROW_CAPACITY=source.shape[0],
            DOCUMENTS=document_count,
            WIDTH=width,
            BLOCK_ROWS=8,
            BLOCK_COLUMNS=32,
        )
        ctx.save_for_backward(
            source,
            features,
            document_ids,
            logical_row_count,
        )
        ctx.workspace = workspace
        ctx.document_count = document_count
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            source,
            features,
            document_ids,
            logical_row_count,
        ) = ctx.saved_tensors
        source_gradient = ctx.workspace.document_source_gradient
        feature_gradient = ctx.workspace.document_feature_gradient
        width = source.shape[1]
        source_gradient.zero_()
        feature_gradient.zero_()
        _document_moments_backward_kernel[
            (
                _rvq_program_count(source.shape[0], 8),
                triton.cdiv(width, 32),
            )
        ](
            output_gradient,
            source,
            features,
            document_ids,
            logical_row_count,
            source_gradient,
            feature_gradient,
            ROW_CAPACITY=source.shape[0],
            DOCUMENTS=ctx.document_count,
            WIDTH=width,
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK_ROWS=8,
            BLOCK_COLUMNS=32,
        )
        return (
            source_gradient,
            feature_gradient,
            None,
            None,
            None,
            None,
        )


def counted_epsilon_ztc_document_moments(
    source: torch.Tensor,
    features: torch.Tensor,
    document_ids: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    *,
    document_count: int,
) -> torch.Tensor:
    """Reduce live row moments while preserving both operand gradients."""

    moments = _CountedDocumentMoments.apply(
        source,
        features,
        document_ids,
        logical_row_count,
        workspace,
        document_count,
    )
    return moments[:document_count]


@triton.jit
def _reconstruction_forward_kernel(
    contributions,
    base_field,
    logical_row_count,
    reconstructed,
    public,
    ROW_CAPACITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    coordinates = tl.arange(0, 8)
    while row_start < terminal:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        value = tl.load(
            contributions + rows[:, None] * 8 + coordinates[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32) + tl.load(base_field + coordinates)[None, :]
        tl.store(
            reconstructed + rows[:, None] * 8 + coordinates[None, :],
            value,
            mask=live[:, None],
        )
        tl.store(
            public + rows[:, None] * 8 + coordinates[None, :],
            value,
            mask=live[:, None],
        )
        row_start += row_step


@triton.jit
def _reconstruction_backward_kernel(
    reconstructed_gradient,
    public_gradient,
    logical_row_count,
    contribution_gradient,
    source_gradient,
    base_gradient,
    ROW_CAPACITY: tl.constexpr,
    RECONSTRUCTED_ROW_STRIDE: tl.constexpr,
    RECONSTRUCTED_COLUMN_STRIDE: tl.constexpr,
    PUBLIC_ROW_STRIDE: tl.constexpr,
    PUBLIC_COLUMN_STRIDE: tl.constexpr,
    HAS_RECONSTRUCTED_GRADIENT: tl.constexpr,
    HAS_PUBLIC_GRADIENT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    coordinates = tl.arange(0, 8)
    while row_start < terminal:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        if HAS_RECONSTRUCTED_GRADIENT:
            fit_gradient = tl.load(
                reconstructed_gradient
                + rows[:, None] * RECONSTRUCTED_ROW_STRIDE
                + coordinates[None, :] * RECONSTRUCTED_COLUMN_STRIDE,
                mask=live[:, None],
                other=0.0,
            ).to(tl.float32)
            tl.store(
                contribution_gradient
                + rows[:, None] * 8
                + coordinates[None, :],
                fit_gradient,
                mask=live[:, None],
            )
            tl.atomic_add(
                base_gradient + coordinates,
                tl.sum(tl.where(live[:, None], fit_gradient, 0.0), axis=0),
            )
        if HAS_PUBLIC_GRADIENT:
            policy_gradient = tl.load(
                public_gradient
                + rows[:, None] * PUBLIC_ROW_STRIDE
                + coordinates[None, :] * PUBLIC_COLUMN_STRIDE,
                mask=live[:, None],
                other=0.0,
            ).to(tl.float32)
            tl.store(
                source_gradient + rows[:, None] * 8 + coordinates[None, :],
                policy_gradient,
                mask=live[:, None],
            )
        row_start += row_step


class _CountedReconstruction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        contributions,
        base_field,
        source,
        logical_row_count,
        workspace,
    ):
        reconstructed = workspace.reconstructed_vectors
        public = workspace.public_vectors
        contribution_gradient = workspace.reconstruction_contribution_gradient
        source_gradient = workspace.reconstruction_source_gradient
        base_gradient = workspace.reconstruction_base_gradient
        _reconstruction_forward_kernel[
            (_rvq_program_count(contributions.shape[0], 32),)
        ](
            contributions,
            base_field,
            logical_row_count,
            reconstructed,
            public,
            ROW_CAPACITY=contributions.shape[0],
            BLOCK_ROWS=32,
        )
        ctx.save_for_backward(
            logical_row_count,
        )
        ctx.workspace = workspace
        ctx.shape = contributions.shape
        return reconstructed, public

    @staticmethod
    def backward(ctx, reconstructed_gradient, public_gradient):
        (logical_row_count,) = ctx.saved_tensors
        workspace = ctx.workspace
        contribution_gradient = workspace.reconstruction_contribution_gradient
        source_gradient = workspace.reconstruction_source_gradient
        base_gradient = workspace.reconstruction_base_gradient
        if reconstructed_gradient is None and public_gradient is None:
            return (None,) * 5
        base_gradient.zero_()
        contribution_gradient.zero_()
        source_gradient.zero_()
        reconstructed_operand = (
            reconstructed_gradient
            if reconstructed_gradient is not None
            else contribution_gradient
        )
        public_operand = (
            public_gradient if public_gradient is not None else source_gradient
        )
        _reconstruction_backward_kernel[
            (_rvq_program_count(ctx.shape[0], 32),)
        ](
            reconstructed_operand,
            public_operand,
            logical_row_count,
            contribution_gradient,
            source_gradient,
            base_gradient,
            ROW_CAPACITY=ctx.shape[0],
            RECONSTRUCTED_ROW_STRIDE=(
                reconstructed_gradient.stride(0)
                if reconstructed_gradient is not None
                else 0
            ),
            RECONSTRUCTED_COLUMN_STRIDE=(
                reconstructed_gradient.stride(1)
                if reconstructed_gradient is not None
                else 0
            ),
            PUBLIC_ROW_STRIDE=(
                public_gradient.stride(0)
                if public_gradient is not None
                else 0
            ),
            PUBLIC_COLUMN_STRIDE=(
                public_gradient.stride(1)
                if public_gradient is not None
                else 0
            ),
            HAS_RECONSTRUCTED_GRADIENT=reconstructed_gradient is not None,
            HAS_PUBLIC_GRADIENT=public_gradient is not None,
            BLOCK_ROWS=32,
        )
        return (
            (
                contribution_gradient
                if reconstructed_gradient is not None
                else None
            ),
            base_gradient if reconstructed_gradient is not None else None,
            source_gradient if public_gradient is not None else None,
            None,
            None,
        )


def counted_epsilon_ztc_reconstruction(
    contributions: torch.Tensor,
    base_field: torch.Tensor,
    source: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish codec fit and direct-policy views with distinct gradients."""

    return _CountedReconstruction.apply(
        contributions,
        base_field,
        source,
        logical_row_count,
        workspace,
    )


@triton.jit
def _public_precision_forward_kernel(
    vectors,
    logical_row_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        for coordinate in range(4):
            value = tl.load(
                vectors + rows * 8 + 4 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            tl.store(
                output + rows * 4 + coordinate,
                tl.exp(tl.maximum(-8.0, tl.minimum(value, 8.0))),
                mask=live,
            )
        row_start += row_step


@triton.jit
def _public_precision_backward_kernel(
    vectors,
    output,
    output_gradient,
    logical_row_count,
    vectors_gradient,
    ROW_CAPACITY: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        for coordinate in range(4):
            value = tl.load(
                vectors + rows * 8 + 4 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            precision = tl.load(
                output + rows * 4 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            gradient = tl.load(
                output_gradient
                + rows * GRADIENT_ROW_STRIDE
                + coordinate * GRADIENT_COLUMN_STRIDE,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            in_range = (value >= -8.0) & (value <= 8.0)
            tl.store(
                vectors_gradient + rows * 8 + coordinate,
                0.0,
                mask=live,
            )
            tl.store(
                vectors_gradient + rows * 8 + 4 + coordinate,
                tl.where(in_range, gradient * precision, 0.0),
                mask=live,
            )
        row_start += row_step


class _CountedPublicPrecision(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vectors, logical_row_count, workspace):
        output = workspace.public_precision
        vectors_gradient = workspace.public_vector_gradient
        _public_precision_forward_kernel[
            (_rvq_program_count(vectors.shape[0], 128),)
        ](
            vectors,
            logical_row_count,
            output,
            ROW_CAPACITY=vectors.shape[0],
            BLOCK=128,
        )
        ctx.save_for_backward(
            vectors,
            output,
            logical_row_count,
        )
        ctx.workspace = workspace
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        vectors, output, logical_row_count = ctx.saved_tensors
        vectors_gradient = ctx.workspace.public_vector_gradient
        vectors_gradient.zero_()
        _public_precision_backward_kernel[
            (_rvq_program_count(vectors.shape[0], 128),)
        ](
            vectors,
            output,
            output_gradient,
            logical_row_count,
            vectors_gradient,
            ROW_CAPACITY=vectors.shape[0],
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK=128,
        )
        # The location half receives its independent gradient through the
        # public-vector view; this operation owns only the log-precision half.
        return vectors_gradient, None, None


def counted_epsilon_ztc_public_precision(
    vectors: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
) -> torch.Tensor:
    """Exponentiate only live public log-precision coordinates."""

    return _CountedPublicPrecision.apply(
        vectors,
        logical_row_count,
        workspace,
    )


@triton.jit
def _fit_statistics_kernel(
    source,
    reconstructed,
    logical_row_count,
    statistics,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    source_total = 0.0
    error_total = 0.0
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        source_square = tl.zeros(rows.shape, tl.float32)
        error_square = tl.zeros(rows.shape, tl.float32)
        for coordinate in range(8):
            source_value = tl.load(
                source + rows * 8 + coordinate, mask=live, other=0.0
            ).to(tl.float32)
            reconstructed_value = tl.load(
                reconstructed + rows * 8 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            source_square += source_value * source_value
            difference = reconstructed_value - source_value
            error_square += difference * difference
        source_total += tl.sum(source_square, axis=0)
        error_total += tl.sum(error_square, axis=0)
        row_start += row_step
    block = tl.program_id(0)
    tl.store(statistics + block * 2, source_total)
    tl.store(statistics + block * 2 + 1, error_total)


@triton.jit
def _document_fit_kernel(
    source_locations,
    source_precisions,
    reconstructed_locations,
    reconstructed_precisions,
    document_offsets,
    logical_row_count,
    output,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    terminal = tl.load(logical_row_count).to(tl.int64)
    start = tl.minimum(tl.load(document_offsets + document), terminal)
    stop = tl.minimum(tl.load(document_offsets + document + 1), terminal)
    source_total = 0.0
    error_total = 0.0
    for row_start in tl.range(start, stop, BLOCK):
        rows = row_start + lanes
        live = rows < stop
        for coordinate in tl.static_range(8):
            field_coordinate = coordinate % 4
            if coordinate < 4:
                source_pointer = source_locations + rows * 4 + field_coordinate
                reconstructed_pointer = (
                    reconstructed_locations + rows * 4 + field_coordinate
                )
            else:
                source_pointer = source_precisions + rows * 4 + field_coordinate
                reconstructed_pointer = (
                    reconstructed_precisions + rows * 4 + field_coordinate
                )
            source_value = tl.load(source_pointer, mask=live, other=0.0).to(
                tl.float32
            )
            reconstructed_value = tl.load(
                reconstructed_pointer, mask=live, other=0.0
            ).to(tl.float32)
            source_total += tl.sum(
                tl.where(live, source_value * source_value, 0.0)
            )
            difference = reconstructed_value - source_value
            error_total += tl.sum(tl.where(live, difference * difference, 0.0))
    elements = tl.maximum((stop - start) * 8, 1).to(tl.float32)
    scale = tl.maximum(source_total / elements, 1.0)
    tl.store(output + document, 1.25 * error_total / elements / scale)


@triton.jit
def _finalize_fit_kernel(
    logical_row_count,
    statistics,
    output,
    ROW_CAPACITY: tl.constexpr,
    STATISTIC_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    blocks = tl.arange(0, BLOCK)
    live = blocks < STATISTIC_BLOCKS
    source_square = tl.sum(tl.load(
        statistics + blocks * 2, mask=live, other=0.0
    ), axis=0)
    error_square = tl.sum(tl.load(
        statistics + blocks * 2 + 1, mask=live, other=0.0
    ), axis=0)
    rows = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    elements = tl.maximum(rows * 8, 1).to(tl.float32)
    scale = tl.maximum(source_square / elements, 1.0)
    tl.store(statistics, source_square)
    tl.store(statistics + 1, error_square)
    tl.store(output, 1.25 * error_square / elements / scale)


@triton.jit
def _fit_backward_kernel(
    source,
    reconstructed,
    logical_row_count,
    statistics,
    output_gradient,
    source_gradient,
    reconstructed_gradient,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    elements = tl.maximum(terminal * 8, 1).to(tl.float32)
    scale = tl.maximum(tl.load(statistics) / elements, 1.0)
    outer = tl.load(output_gradient).to(tl.float32) / elements / scale
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        for coordinate in range(8):
            source_value = tl.load(
                source + rows * 8 + coordinate, mask=live, other=0.0
            ).to(tl.float32)
            reconstructed_value = tl.load(
                reconstructed + rows * 8 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            difference = reconstructed_value - source_value
            tl.store(
                reconstructed_gradient + rows * 8 + coordinate,
                2.0 * difference * outer,
                mask=live,
            )
            tl.store(
                source_gradient + rows * 8 + coordinate,
                -0.5 * difference * outer,
                mask=live,
            )
        row_start += row_step


class _CountedFieldFitLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        source,
        reconstructed,
        logical_row_count,
        workspace,
    ):
        statistics = workspace.fit_statistics
        output = workspace.fit_loss
        source_gradient = workspace.fit_source_gradient
        reconstructed_gradient = workspace.fit_reconstructed_gradient
        statistic_blocks = _rvq_program_count(source.shape[0], 128)
        _fit_statistics_kernel[(statistic_blocks,)](
            source,
            reconstructed,
            logical_row_count,
            statistics,
            ROW_CAPACITY=source.shape[0],
            BLOCK=128,
        )
        _finalize_fit_kernel[(1,)](
            logical_row_count,
            statistics,
            output,
            ROW_CAPACITY=source.shape[0],
            STATISTIC_BLOCKS=statistic_blocks,
            BLOCK=triton.next_power_of_2(statistic_blocks),
        )
        ctx.save_for_backward(
            source,
            reconstructed,
            logical_row_count,
            statistics,
        )
        ctx.workspace = workspace
        return output, statistics

    @staticmethod
    def backward(ctx, output_gradient, _statistics_gradient):
        (
            source,
            reconstructed,
            logical_row_count,
            statistics,
        ) = ctx.saved_tensors
        source_gradient = ctx.workspace.fit_source_gradient
        reconstructed_gradient = ctx.workspace.fit_reconstructed_gradient
        source_gradient.zero_()
        reconstructed_gradient.zero_()
        _fit_backward_kernel[
            (_rvq_program_count(source.shape[0], 128),)
        ](
            source,
            reconstructed,
            logical_row_count,
            statistics,
            output_gradient,
            source_gradient,
            reconstructed_gradient,
            ROW_CAPACITY=source.shape[0],
            BLOCK=128,
        )
        return (
            source_gradient,
            reconstructed_gradient,
            None,
            None,
        )


def counted_epsilon_ztc_field_fit_loss(
    source: torch.Tensor,
    reconstructed: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
) -> torch.Tensor:
    """Score only live field rows with the original codec/commit gradients."""

    fit_loss, _statistics = _CountedFieldFitLoss.apply(
        source,
        reconstructed,
        logical_row_count,
        workspace,
    )
    return fit_loss


def counted_epsilon_ztc_document_field_fit(
    source_locations: torch.Tensor,
    source_precisions: torch.Tensor,
    reconstructed_locations: torch.Tensor,
    reconstructed_precisions: torch.Tensor,
    document_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Publish one RVQ field distortion per sparse document for telemetry."""

    documents = document_offsets.shape[0] - 1
    _document_fit_kernel[(documents,)](
        source_locations,
        source_precisions,
        reconstructed_locations,
        reconstructed_precisions,
        document_offsets,
        logical_row_count,
        output,
        DOCUMENTS=documents,
        BLOCK=128,
    )
    return output[:documents]


__all__ = [
    "CountedEpsilonZTCFieldRVQWorkspace",
    "allocate_counted_epsilon_ztc_field_rvq_workspace",
    "copy_counted_epsilon_ztc_features",
    "counted_epsilon_ztc_document_moments",
    "counted_epsilon_ztc_field_fit_loss",
    "counted_epsilon_ztc_document_field_fit",
    "counted_epsilon_ztc_field_position_embedding",
    "counted_epsilon_ztc_field_vectors",
    "counted_epsilon_ztc_public_precision",
    "counted_epsilon_ztc_reconstruction",
    "prepare_counted_epsilon_ztc_documents",
    "publish_counted_epsilon_ztc_program_statistics",
]
