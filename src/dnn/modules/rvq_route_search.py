"""One-launch residual-VQ route search over document-sized latents."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mix_u64(value):
    value ^= value >> 30
    value *= tl.full(value.shape, 0xBF58476D1CE4E5B9, tl.uint64)
    value ^= value >> 27
    value *= tl.full(value.shape, 0x94D049BB133111EB, tl.uint64)
    value ^= value >> 31
    return value


@triton.jit
def _gumbel(value):
    mixed = _mix_u64(value)
    uniform = (
        ((mixed >> 40) & 0xFFFFFF).to(tl.float32) + 0.5
    ) * (1.0 / 16777216.0)
    return -tl.log(-tl.log(uniform))


@triton.jit
def _residual_vq_route_search_kernel(
    latents,
    codebooks,
    sampling_temperatures,
    route_ids,
    document_count,
    rng_state,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    CODE_BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    dimensions = tl.arange(0, LATENT_BLOCK)
    dimension_live = dimensions < LATENT_DIM
    residual = tl.load(
        latents + document * LATENT_DIM + dimensions,
        mask=(document < document_count) & dimension_live,
        other=0.0,
    ).to(tl.float32)
    candidates = tl.arange(0, CODE_BLOCK)
    temperature = tl.load(
        sampling_temperatures + document,
        mask=document < document_count,
        other=0.0,
    ).to(tl.float32)
    rng_counter = tl.load(rng_state).to(tl.uint64)
    rng_seed = tl.load(rng_state + 1).to(tl.uint64)

    for stage in tl.static_range(STAGE_COUNT):
        best_score = -float("inf")
        best_id = 0
        for start in tl.static_range(0, CODEBOOK_SIZE, CODE_BLOCK):
            candidate_ids = start + candidates
            candidate_live = candidate_ids < CODEBOOK_SIZE
            code = tl.load(
                codebooks
                + stage * CODEBOOK_SIZE * LATENT_DIM
                + candidate_ids[:, None] * LATENT_DIM
                + dimensions[None, :],
                mask=candidate_live[:, None] & dimension_live[None, :],
                other=0.0,
            ).to(tl.float32)
            scores = (
                2.0 * tl.sum(code * residual[None, :], axis=1)
                - tl.sum(code * code, axis=1)
            )
            random_address = (
                candidate_ids.to(tl.uint64)
                ^ (document.to(tl.uint64) << 32)
                ^ (stage * 0x9E3779B9)
                ^ (candidate_ids * 0 + rng_counter).to(tl.uint64)
                ^ (candidate_ids * 0 + rng_seed).to(tl.uint64)
            )
            scores += temperature * _gumbel(random_address)
            scores = tl.where(candidate_live, scores, -float("inf"))
            tile_index = tl.argmax(scores, axis=0)
            tile_score = tl.max(scores, axis=0)
            replace = tile_score > best_score
            best_score = tl.where(replace, tile_score, best_score)
            best_id = tl.where(replace, start + tile_index, best_id)

        tl.store(
            route_ids + document * STAGE_COUNT + stage,
            best_id,
            mask=document < document_count,
        )
        selected = tl.load(
            codebooks
            + stage * CODEBOOK_SIZE * LATENT_DIM
            + best_id * LATENT_DIM
            + dimensions,
            mask=(document < document_count) & dimension_live,
            other=0.0,
        ).to(tl.float32)
        residual -= selected


def residual_vq_route_ids(
    latents: torch.Tensor,
    codebooks: torch.Tensor,
    sampling_temperatures: torch.Tensor | None = None,
    *,
    rng_state: torch.Tensor,
) -> torch.Tensor:
    """Sample learned residual-VQ scores; zero temperature is exact greedy."""

    if not latents.is_cuda or not codebooks.is_cuda:
        raise ValueError("residual RVQ route search requires CUDA tensors")
    if latents.ndim != 2 or codebooks.ndim != 3:
        raise ValueError("RVQ search expects [documents, D] and [stages, K, D]")
    if latents.shape[1] != codebooks.shape[2]:
        raise ValueError("RVQ latent and codebook dimensions must match")
    document_count, latent_dim = latents.shape
    stage_count, codebook_size, _ = codebooks.shape
    if latent_dim > 256:
        raise ValueError("fused RVQ search supports latent widths through 256")
    route_ids = torch.empty(
        (document_count, stage_count),
        dtype=torch.int64,
        device=latents.device,
    )
    if sampling_temperatures is None:
        sampling_temperatures = torch.zeros(
            document_count,
            dtype=torch.float32,
            device=latents.device,
        )
    _residual_vq_route_search_kernel[(document_count,)](
        latents.detach(),
        codebooks.detach(),
        sampling_temperatures,
        route_ids,
        document_count,
        rng_state,
        LATENT_DIM=latent_dim,
        LATENT_BLOCK=triton.next_power_of_2(latent_dim),
        STAGE_COUNT=stage_count,
        CODEBOOK_SIZE=codebook_size,
        CODE_BLOCK=min(64, triton.next_power_of_2(codebook_size)),
        num_warps=4,
    )
    return route_ids


@triton.jit
def _finite_scalar_residual_route_kernel(
    latents,
    codebooks,
    sampling_temperatures,
    route_ids,
    document_count,
    rng_state,
    LATENT_DIM: tl.constexpr,
    LATENT_BLOCK: tl.constexpr,
    STAGE_COUNT: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    INDEX_BITS: tl.constexpr,
):
    document = tl.program_id(0)
    dimensions = tl.arange(0, LATENT_BLOCK)
    live_dimensions = dimensions < LATENT_DIM
    residual = tl.load(
        latents + document * LATENT_DIM + dimensions,
        mask=(document < document_count) & live_dimensions,
        other=0.0,
    ).to(tl.float32)
    temperature = tl.load(
        sampling_temperatures + document,
        mask=document < document_count,
        other=0.0,
    ).to(tl.float32)
    rng_counter = tl.load(rng_state).to(tl.uint64)
    rng_seed = tl.load(rng_state + 1).to(tl.uint64)
    for stage in tl.static_range(STAGE_COUNT):
        code = tl.zeros((), tl.int64)
        # Residual magnitude decays geometrically across stages while the
        # sampled temperature is a per-document constant, so raw logistic
        # noise dominates deep-stage sign logits exactly as the code
        # improves.  Scaling the noise by the stage residual RMS keeps the
        # flip probability scale-invariant; zero temperature remains exact
        # greedy.
        residual_rms = tl.sqrt(
            tl.sum(residual * residual, axis=0) / LATENT_DIM
        )
        for bit in tl.static_range(INDEX_BITS):
            coordinate = (stage * INDEX_BITS + bit) % LATENT_DIM
            logit = tl.sum(
                tl.where(dimensions == coordinate, residual, 0.0), axis=0
            )
            random_address = (
                document.to(tl.uint64)
                ^ (stage * 0x9E3779B9)
                ^ (bit * 0x85EBCA6B)
                ^ (document * 0 + rng_counter).to(tl.uint64)
                ^ (document * 0 + rng_seed).to(tl.uint64)
            )
            mixed = _mix_u64(random_address)
            uniform = (
                ((mixed >> 40) & 0xFFFFFF).to(tl.float32) + 0.5
            ) * (1.0 / 16777216.0)
            logistic = tl.log(uniform) - tl.log(1.0 - uniform)
            # The temperature schedule was calibrated for token-level
            # sampling (one perturbed choice per stage).  Independent
            # per-bit flips compound across INDEX_BITS decisions, so the
            # per-bit noise is scaled down by the bit count to keep the
            # per-stage program perturbation at the calibrated level.
            enabled = (
                logit
                + temperature * residual_rms * logistic / INDEX_BITS
            ) >= 0.0
            code |= enabled.to(tl.int64) << bit
        tl.store(
            route_ids + document * STAGE_COUNT + stage,
            code,
            mask=document < document_count,
        )
        selected = tl.load(
            codebooks
            + stage * CODEBOOK_SIZE * LATENT_DIM
            + code * LATENT_DIM
            + dimensions,
            mask=(document < document_count) & live_dimensions,
            other=0.0,
        ).to(tl.float32)
        residual -= selected


def finite_scalar_residual_route_ids(
    latents: torch.Tensor,
    codebooks: torch.Tensor,
    sampling_temperatures: torch.Tensor | None = None,
    *,
    rng_state: torch.Tensor,
) -> torch.Tensor:
    """Sample fixed scalar coordinates while retaining learned decoder atoms."""

    if not latents.is_cuda or not codebooks.is_cuda:
        raise ValueError("finite-scalar residual routes require CUDA tensors")
    document_count, latent_dim = latents.shape
    stage_count, codebook_size, code_dim = codebooks.shape
    if code_dim != latent_dim or codebook_size <= 1:
        raise ValueError("finite-scalar route geometry disagrees with its codebook")
    index_bits = (codebook_size - 1).bit_length()
    if 1 << index_bits != codebook_size:
        raise ValueError("finite-scalar route codebook size must be a power of two")
    if sampling_temperatures is None:
        sampling_temperatures = torch.zeros(
            document_count, dtype=torch.float32, device=latents.device
        )
    route_ids = torch.empty(
        document_count,
        stage_count,
        dtype=torch.int64,
        device=latents.device,
    )
    _finite_scalar_residual_route_kernel[(document_count,)](
        latents.detach(),
        codebooks.detach(),
        sampling_temperatures,
        route_ids,
        document_count,
        rng_state,
        LATENT_DIM=latent_dim,
        LATENT_BLOCK=triton.next_power_of_2(latent_dim),
        STAGE_COUNT=stage_count,
        CODEBOOK_SIZE=codebook_size,
        INDEX_BITS=index_bits,
        num_warps=4,
    )
    return route_ids


__all__ = ["finite_scalar_residual_route_ids", "residual_vq_route_ids"]
