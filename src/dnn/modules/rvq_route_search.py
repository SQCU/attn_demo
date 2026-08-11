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
    rng_counter,
    rng_seed,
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
                ^ rng_counter.to(tl.uint64)
                ^ rng_seed.to(tl.uint64)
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
    rng_counter: int = 0,
    rng_seed: int = 0,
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
        rng_counter,
        rng_seed,
        LATENT_DIM=latent_dim,
        LATENT_BLOCK=triton.next_power_of_2(latent_dim),
        STAGE_COUNT=stage_count,
        CODEBOOK_SIZE=codebook_size,
        CODE_BLOCK=min(64, triton.next_power_of_2(codebook_size)),
        num_warps=4,
    )
    return route_ids


__all__ = ["residual_vq_route_ids"]
