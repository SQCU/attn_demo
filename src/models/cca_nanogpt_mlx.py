"""Authentic nanogptspeedrun -> nanochat autoregressive decoder on MLX Metal 4 GPU.

Implements:
  - Token embedding + configurable Dual / Dual-Mixed Gated Engram Memory:
      * Serial 3-gram Engram (S): hashes (id_t, id_{t-1}, id_{t-2}) with doc-start lag 0
      * Closure-Enclosure Engram (E): hashes (id_t, pre_action_scope_t)
      * Mixed 4-head Engram (M): hashes (scope_t, id_{t-2}, id_t) when engram_mode == "dual_mixed"
  - Alternating SWA (window=256) + Global Causal Attention with 3:1 GQA and QK-RMSNorm
    using native `mx.fast.scaled_dot_product_attention`
  - ReLU^2 MLP (4 * d_model, zero bias)
  - U-Net Speedrun residual skip connections (`lambda_skip`) from encoder half to decoder half
  - Logit softcap (`30.0 * tanh(logits / 30.0)`)
  - Pure `bfloat16` compute on Metal 4 GPU (`mx.default_device() == mx.gpu`)
  - Muon (5-step BF16 Newton-Schulz, Nesterov 0.95) + AdamW (betas=(0.8, 0.95)) with
    trapezoidal LR schedule (5% warmup, constant, 40% linear warmdown)
  - Strict multi-GPU distributed guard (`world_size >= 2` AND `mx.gpu` — zero silent fallbacks)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mutils


# ---------------------------------------------------------------------------
# Pure Immutable Configuration & Runtime Products (NamedTuple Only)
# ---------------------------------------------------------------------------

class CCANanoGPTConfig(NamedTuple):
    vocab_size: int = 8192
    d_model: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int = 4
    mlp_mult: int = 4
    max_seq_len: int = 1024
    swa_window: int = 256
    pos_encoding: str = "rope"       # "rope" | "nope"
    rope_base: float = 10000.0
    engram_mode: str = "dual"        # "none" | "serial" | "dual" | "dual_mixed"
    memory_rows: int = 65536
    memory_dim: int = 128
    engram_heads: int = 4
    logit_softcap: float = 30.0
    rms_norm_eps: float = 1e-6
    unet_skip: bool = True
    dtype: str = "bfloat16"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CCANanoGPTConfig:
        defaults = cls()._asdict()
        merged = {k: raw[k] if k in raw else v for k, v in defaults.items()}
        cfg = cls(**merged)
        if cfg.d_model % cfg.n_head != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_head ({cfg.n_head})")
        if cfg.n_head % cfg.n_kv_head != 0:
            raise ValueError(f"n_head ({cfg.n_head}) must be divisible by n_kv_head ({cfg.n_kv_head})")
        if cfg.engram_mode not in ("none", "serial", "dual", "dual_mixed"):
            raise ValueError(f"unsupported engram_mode: {cfg.engram_mode!r}")
        if cfg.pos_encoding not in ("rope", "nope"):
            raise ValueError(f"unsupported pos_encoding: {cfg.pos_encoding!r}")
        if cfg.memory_rows <= 0 or (cfg.memory_rows & (cfg.memory_rows - 1)) != 0:
            raise ValueError(f"memory_rows ({cfg.memory_rows}) must be a power of 2")
        if cfg.engram_mode == "dual_mixed" and cfg.memory_dim % cfg.engram_heads != 0:
            raise ValueError(
                f"memory_dim ({cfg.memory_dim}) must be divisible by engram_heads ({cfg.engram_heads})"
            )
        return cfg


class OptimizerConfig(NamedTuple):
    muon_lr: float = 0.025
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_weight_decay: float = 0.01
    adam_embed_lr: float = 0.008
    adam_head_lr: float = 0.004
    adam_engram_lr: float = 0.012
    adam_scalar_lr: float = 0.01
    adam_beta1: float = 0.8
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    adam_weight_decay: float = 0.01
    warmup_frac: float = 0.05
    warmdown_frac: float = 0.40
    min_lr_frac: float = 0.05
    grad_clip: float = 1.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OptimizerConfig:
        defaults = cls()._asdict()
        return cls(**{k: raw[k] if k in raw else v for k, v in defaults.items()})


class KVCacheLayer(NamedTuple):
    k: mx.array   # (B, n_kv_head, T_kv, head_dim)
    v: mx.array   # (B, n_kv_head, T_kv, head_dim)


class DistributedContext(NamedTuple):
    group: Any
    rank: int
    world_size: int
    backend: str


class RolloutSample(NamedTuple):
    prompt_ids: tuple[int, ...]
    prompt_scopes: tuple[int, ...]
    gen_ids: tuple[int, ...]
    gen_scopes: tuple[int, ...]
    behavior_logps: tuple[float, ...]


# ---------------------------------------------------------------------------
# Strict Multi-GPU Distributed Guard & Collectives
# ---------------------------------------------------------------------------

def init_distributed_gpu(
    backend: str = "ring",
    expected_world_size: int | None = None,
) -> DistributedContext:
    """Initialize MLX distributed backend with hard multi-GPU Metal 4 assertions.

    Never silently falls back to `world_size == 1` or CPU.
    """
    dev = mx.default_device()
    if dev != mx.gpu:
        raise RuntimeError(
            f"Metal 4 GPU required: mx.default_device() is {dev!r}, expected mx.gpu"
        )
    if backend not in ("ring", "jaccl", "mpi", "any"):
        raise ValueError(f"unsupported MLX distributed backend: {backend!r}")
    if backend != "any" and not mx.distributed.is_available(backend):
        raise RuntimeError(
            f"MLX distributed backend {backend!r} is unavailable on this host"
        )
    group = mx.distributed.init(strict=True, backend=backend)
    world_size = int(group.size())
    rank = int(group.rank())
    if world_size < 2:
        raise RuntimeError(
            f"Multi-GPU distributed execution required (world_size >= 2), got world_size={world_size}"
        )
    if expected_world_size is not None and world_size != expected_world_size:
        raise RuntimeError(
            f"Expected world_size={expected_world_size}, got world_size={world_size} (rank={rank})"
        )
    return DistributedContext(group=group, rank=rank, world_size=world_size, backend=backend)


def all_reduce_sum(x: mx.array, dist_ctx: DistributedContext) -> mx.array:
    return mx.distributed.all_sum(x, group=dist_ctx.group)


def all_reduce_mean(x: mx.array, dist_ctx: DistributedContext) -> mx.array:
    return mx.distributed.all_sum(x, group=dist_ctx.group) * (1.0 / float(dist_ctx.world_size))


def all_reduce_scalar(value: float, dist_ctx: DistributedContext, mean: bool = False) -> float:
    arr = mx.array(float(value), dtype=mx.float32)
    red = mx.distributed.all_sum(arr, group=dist_ctx.group)
    mx.eval(red)
    out = float(red.item())
    return out / float(dist_ctx.world_size) if mean else out


def broadcast_model_from_rank0(model: nn.Module, dist_ctx: DistributedContext) -> None:
    """Broadcast all parameters from rank 0 so every rank starts bit-identical."""
    flat = mutils.tree_flatten(model.parameters())
    synced: list[tuple[str, mx.array]] = []
    for name, param in flat:
        src = param if dist_ctx.rank == 0 else mx.zeros_like(param)
        bcast = mx.distributed.all_sum(src, group=dist_ctx.group).astype(param.dtype)
        synced.append((name, bcast))
    model.update(mutils.tree_unflatten(synced))
    mx.eval(model.parameters())


def barrier(dist_ctx: DistributedContext) -> None:
    token = mx.distributed.all_sum(mx.array(1, dtype=mx.int32), group=dist_ctx.group)
    mx.eval(token)


# ---------------------------------------------------------------------------
# Fast Metal 4 GPU Hashing & Gated Engram Memory
# ---------------------------------------------------------------------------

def _u32(val: int) -> mx.array:
    return mx.array(val, dtype=mx.uint32)


def _hash_mix3(a: mx.array, b: mx.array, c: mx.array, mask: mx.array, seed: int = 0) -> mx.array:
    h = (
        (a * _u32(2654435761))
        ^ (b * _u32(2246822519))
        ^ (c * _u32(3266489917))
        ^ _u32((seed * 668265263) & 0xFFFFFFFF)
    )
    h = (h ^ (h >> _u32(16))) * _u32(2246822519)
    h = (h ^ (h >> _u32(13))) * _u32(3266489917)
    return (h ^ (h >> _u32(16))) & mask


def _hash_mix2(a: mx.array, b: mx.array, mask: mx.array) -> mx.array:
    h = (a * _u32(2654435761)) ^ (b * _u32(374761393))
    h = (h ^ (h >> _u32(16))) * _u32(3266489917)
    h = (h ^ (h >> _u32(13))) * _u32(2246822519)
    return (h ^ (h >> _u32(16))) & mask


def _compute_doc_lags(
    token_ids: mx.array,
    doc_ids: mx.array | None,
    prev1_ids: mx.array | None = None,
    prev2_ids: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute lag-disambiguated (x0, x1, x2) in uint32 with 0 outside doc start.

    Token IDs are shifted by +1 so literal token 0 is distinct from out-of-doc 0.
    Supports both sequence training (T >= 1) and incremental KV decode (T == 1).
    """
    bsz, seq_len = token_ids.shape
    one = _u32(1)
    zero = _u32(0)
    x0 = token_ids.astype(mx.uint32) + one

    if prev1_ids is not None and prev2_ids is not None:
        return x0, prev1_ids.astype(mx.uint32), prev2_ids.astype(mx.uint32)

    z1 = mx.zeros((bsz, 1), dtype=mx.uint32)
    if seq_len == 1:
        return x0, z1, z1

    x1 = mx.concatenate([z1, x0[:, :-1]], axis=1)
    if seq_len >= 2:
        z2 = mx.zeros((bsz, 2), dtype=mx.uint32)
        x2 = mx.concatenate([z2, x0[:, :-2]], axis=1)
    else:
        x2 = z1

    if doc_ids is not None:
        same1 = mx.concatenate(
            [mx.zeros((bsz, 1), dtype=mx.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]],
            axis=1,
        )
        x1 = mx.where(same1, x1, zero)
        if seq_len >= 2:
            same2 = mx.concatenate(
                [mx.zeros((bsz, 2), dtype=mx.bool_), doc_ids[:, 2:] == doc_ids[:, :-2]],
                axis=1,
            )
            x2 = mx.where(same2, x2, zero)
    return x0, x1, x2


class _EngramBranch(nn.Module):
    """Single RMSNorm-gated Engram lookup branch: sigmoid(rms(x) . rms(k) / sqrt(d)) * v."""

    def __init__(
        self,
        memory_rows: int,
        memory_dim: int,
        d_model: int,
        rms_norm_eps: float,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.rms_norm_eps = rms_norm_eps
        self.inv_sqrt_d = float(d_model) ** -0.5
        self.table = (
            mx.random.normal((memory_rows, memory_dim)) * (memory_dim ** -0.5)
        ).astype(dtype)
        self.proj_k = nn.Linear(memory_dim, d_model, bias=False)
        self.proj_v = nn.Linear(memory_dim, d_model, bias=False)
        # Small non-zero proj_v init ensures immediate smooth residual blend and live K/V gradients.
        self.proj_k.weight = (
            mx.random.normal((d_model, memory_dim)) * (memory_dim ** -0.5)
        ).astype(dtype)
        self.proj_v.weight = (
            mx.random.normal((d_model, memory_dim)) * (0.02 * (memory_dim ** -0.5))
        ).astype(dtype)

    def __call__(self, x_norm: mx.array, indices: mx.array) -> mx.array:
        mem = self.table[indices]
        k = mx.fast.rms_norm(self.proj_k(mem), None, self.rms_norm_eps)
        v = self.proj_v(mem)
        # Dot product in fp32 for sharp, numerically stable sigmoid gating.
        dot = mx.sum(
            x_norm.astype(mx.float32) * k.astype(mx.float32),
            axis=-1,
            keepdims=True,
        ) * self.inv_sqrt_d
        gate = mx.sigmoid(dot).astype(v.dtype)
        return gate * v


class _MixedEngramBranch(nn.Module):
    """4-head mixed (scope_t, id_{t-2}, id_t) Engram lookup with RMSNorm gating."""

    def __init__(
        self,
        memory_rows: int,
        memory_dim: int,
        engram_heads: int,
        d_model: int,
        rms_norm_eps: float,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.engram_heads = engram_heads
        self.head_dim = memory_dim // engram_heads
        self.rms_norm_eps = rms_norm_eps
        self.inv_sqrt_d = float(d_model) ** -0.5
        self.tables = [
            (mx.random.normal((memory_rows, self.head_dim)) * (self.head_dim ** -0.5)).astype(dtype)
            for _ in range(engram_heads)
        ]
        self.proj_k = nn.Linear(memory_dim, d_model, bias=False)
        self.proj_v = nn.Linear(memory_dim, d_model, bias=False)
        self.proj_k.weight = (
            mx.random.normal((d_model, memory_dim)) * (memory_dim ** -0.5)
        ).astype(dtype)
        self.proj_v.weight = (
            mx.random.normal((d_model, memory_dim)) * (0.02 * (memory_dim ** -0.5))
        ).astype(dtype)

    def __call__(
        self,
        x_norm: mx.array,
        scopes_u32: mx.array,
        x2: mx.array,
        x0: mx.array,
        row_mask: mx.array,
    ) -> mx.array:
        parts = [
            self.tables[h][_hash_mix3(scopes_u32, x2, x0, row_mask, seed=h + 1)]
            for h in range(self.engram_heads)
        ]
        mem = mx.concatenate(parts, axis=-1)
        k = mx.fast.rms_norm(self.proj_k(mem), None, self.rms_norm_eps)
        v = self.proj_v(mem)
        dot = mx.sum(
            x_norm.astype(mx.float32) * k.astype(mx.float32),
            axis=-1,
            keepdims=True,
        ) * self.inv_sqrt_d
        gate = mx.sigmoid(dot).astype(v.dtype)
        return gate * v


class GatedEngramMemory(nn.Module):
    """Configurable Dual / Dual-Mixed Gated Engram Memory (S, E, optional 4-head M)."""

    def __init__(self, cfg: CCANanoGPTConfig, dtype: mx.Dtype) -> None:
        super().__init__()
        self.mode = cfg.engram_mode
        self.row_mask_int = cfg.memory_rows - 1
        self.rms_norm_eps = cfg.rms_norm_eps

        match self.mode:
            case "none":
                self.serial = None
                self.enclosure = None
                self.mixed = None
            case "serial":
                self.serial = _EngramBranch(
                    cfg.memory_rows, cfg.memory_dim, cfg.d_model, cfg.rms_norm_eps, dtype
                )
                self.enclosure = None
                self.mixed = None
            case "dual":
                self.serial = _EngramBranch(
                    cfg.memory_rows, cfg.memory_dim, cfg.d_model, cfg.rms_norm_eps, dtype
                )
                self.enclosure = _EngramBranch(
                    cfg.memory_rows, cfg.memory_dim, cfg.d_model, cfg.rms_norm_eps, dtype
                )
                self.mixed = None
            case "dual_mixed":
                self.serial = _EngramBranch(
                    cfg.memory_rows, cfg.memory_dim, cfg.d_model, cfg.rms_norm_eps, dtype
                )
                self.enclosure = _EngramBranch(
                    cfg.memory_rows, cfg.memory_dim, cfg.d_model, cfg.rms_norm_eps, dtype
                )
                self.mixed = _MixedEngramBranch(
                    cfg.memory_rows,
                    cfg.memory_dim,
                    cfg.engram_heads,
                    cfg.d_model,
                    cfg.rms_norm_eps,
                    dtype,
                )
            case _:
                raise ValueError(f"unsupported engram_mode: {self.mode!r}")

    def __call__(
        self,
        x: mx.array,
        token_ids: mx.array,
        scopes: mx.array | None,
        doc_ids: mx.array | None,
        prev1_ids: mx.array | None = None,
        prev2_ids: mx.array | None = None,
    ) -> mx.array:
        if self.mode == "none":
            return x
        row_mask = _u32(self.row_mask_int)
        x_norm = mx.fast.rms_norm(x, None, self.rms_norm_eps)
        x0, x1, x2 = _compute_doc_lags(token_ids, doc_ids, prev1_ids=prev1_ids, prev2_ids=prev2_ids)

        delta = self.serial(x_norm, _hash_mix3(x0, x1, x2, row_mask, seed=0))

        if self.enclosure is not None:
            sc_u32 = (
                mx.zeros_like(x0)
                if scopes is None
                else scopes.astype(mx.uint32) + _u32(1)
            )
            delta = delta + self.enclosure(x_norm, _hash_mix2(x0, sc_u32, row_mask))
            if self.mixed is not None:
                delta = delta + self.mixed(x_norm, sc_u32, x2, x0, row_mask)
        return x + delta


# ---------------------------------------------------------------------------
# Speedrun Transformer Block: 3:1 GQA + Alternating SWA/Global + QK-RMSNorm + ReLU^2
# ---------------------------------------------------------------------------

class SpeedrunAttention(nn.Module):
    def __init__(self, cfg: CCANanoGPTConfig, is_swa: bool, dtype: mx.Dtype) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.scale = float(self.head_dim) ** -0.5
        self.is_swa = is_swa
        self.swa_window = cfg.swa_window
        self.pos_encoding = cfg.pos_encoding
        self.rope_base = cfg.rope_base
        self.rms_norm_eps = cfg.rms_norm_eps

        q_dim = self.n_head * self.head_dim
        kv_dim = self.n_kv_head * self.head_dim
        std = float(cfg.d_model) ** -0.5

        self.wq = nn.Linear(cfg.d_model, q_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wo = nn.Linear(q_dim, cfg.d_model, bias=False)

        self.wq.weight = (mx.random.normal((q_dim, cfg.d_model)) * std).astype(dtype)
        self.wk.weight = (mx.random.normal((kv_dim, cfg.d_model)) * std).astype(dtype)
        self.wv.weight = (mx.random.normal((kv_dim, cfg.d_model)) * std).astype(dtype)
        # Residual output projection scaled by 1 / sqrt(2 * n_layer).
        self.wo.weight = (
            mx.random.normal((cfg.d_model, q_dim)) * (std / math.sqrt(2.0 * cfg.n_layer))
        ).astype(dtype)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None,
        cache: KVCacheLayer | None = None,
        rope_offset: int = 0,
    ) -> tuple[mx.array, KVCacheLayer | None]:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)

        # QK-RMSNorm stabilizes high-LR Muon training and prevents attention logit drift.
        q = mx.fast.rms_norm(q, None, self.rms_norm_eps)
        k = mx.fast.rms_norm(k, None, self.rms_norm_eps)

        if self.pos_encoding == "rope":
            q = mx.fast.rope(
                q, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=rope_offset
            )
            k = mx.fast.rope(
                k, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=rope_offset
            )

        new_cache: KVCacheLayer | None = None
        if cache is not None:
            k_full = mx.concatenate([cache.k, k], axis=2)
            v_full = mx.concatenate([cache.v, v], axis=2)
            if self.is_swa and k_full.shape[2] > self.swa_window:
                k_keep = k_full[:, :, -self.swa_window :, :]
                v_keep = v_full[:, :, -self.swa_window :, :]
            else:
                k_keep = k_full
                v_keep = v_full
            if self.is_swa and seq_len == 1 and k_full.shape[2] > self.swa_window:
                k_attn = k_keep
                v_attn = v_keep
            else:
                k_attn = k_full
                v_attn = v_full
            new_cache = KVCacheLayer(k=k_keep, v=v_keep)
            out = mx.fast.scaled_dot_product_attention(
                q, k_attn, v_attn, scale=self.scale, mask=mask
            )
        else:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask
            )

        out = out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.d_model)
        return self.wo(out), new_cache


class ReLUSquaredMLP(nn.Module):
    def __init__(self, cfg: CCANanoGPTConfig, dtype: mx.Dtype) -> None:
        super().__init__()
        hidden = cfg.d_model * cfg.mlp_mult
        std = float(cfg.d_model) ** -0.5
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.d_model, bias=False)
        self.fc1.weight = (mx.random.normal((hidden, cfg.d_model)) * std).astype(dtype)
        self.fc2.weight = (
            mx.random.normal((cfg.d_model, hidden)) * ((float(hidden) ** -0.5) / math.sqrt(2.0 * cfg.n_layer))
        ).astype(dtype)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.maximum(self.fc1(x), mx.array(0.0, dtype=x.dtype))
        return self.fc2(h * h)


class SpeedrunBlock(nn.Module):
    def __init__(self, cfg: CCANanoGPTConfig, is_swa: bool, dtype: mx.Dtype) -> None:
        super().__init__()
        self.rms_norm_eps = cfg.rms_norm_eps
        self.is_swa = is_swa
        self.attn = SpeedrunAttention(cfg, is_swa=is_swa, dtype=dtype)
        self.mlp = ReLUSquaredMLP(cfg, dtype=dtype)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None,
        cache: KVCacheLayer | None = None,
        rope_offset: int = 0,
    ) -> tuple[mx.array, KVCacheLayer | None]:
        attn_out, new_cache = self.attn(
            mx.fast.rms_norm(x, None, self.rms_norm_eps),
            mask=mask,
            cache=cache,
            rope_offset=rope_offset,
        )
        x = x + attn_out
        x = x + self.mlp(mx.fast.rms_norm(x, None, self.rms_norm_eps))
        return x, new_cache


# ---------------------------------------------------------------------------
# Full CCANanoGPT Autoregressive Model
# ---------------------------------------------------------------------------

def _resolve_dtype(name: str) -> mx.Dtype:
    match name:
        case "bfloat16":
            return mx.bfloat16
        case "float16":
            return mx.float16
        case "float32":
            return mx.float32
        case _:
            raise ValueError(f"unsupported dtype: {name!r}")


def build_attention_masks(
    seq_len: int,
    swa_window: int,
    doc_ids: mx.array | None = None,
) -> tuple[mx.array | str, mx.array]:
    """Build (global_mask, swa_mask) for ragged document-boundary-respecting attention.

    Returns boolean masks `[B, 1, T, T]` when `doc_ids` is provided so packed
    documents in `(B, T)` never cross-attend across document boundaries.
    """
    pos = mx.arange(seq_len, dtype=mx.int32)
    diff = pos[:, None] - pos[None, :]
    causal = diff >= 0
    swa_base = causal & (diff < swa_window)

    if doc_ids is None:
        return "causal", swa_base[None, None, :, :]

    same_doc = doc_ids[:, None, :, None] == doc_ids[:, None, None, :]
    global_mask = same_doc & causal[None, None, :, :]
    swa_mask = same_doc & swa_base[None, None, :, :]
    return global_mask, swa_mask


class CCANanoGPT(nn.Module):
    def __init__(self, cfg: CCANanoGPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = _resolve_dtype(cfg.dtype)
        self.rms_norm_eps = cfg.rms_norm_eps
        self.logit_softcap = float(cfg.logit_softcap)
        self.n_half = cfg.n_layer // 2

        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wte.weight = (mx.random.normal((cfg.vocab_size, cfg.d_model)) * 0.02).astype(
            self.compute_dtype
        )

        self.engram = GatedEngramMemory(cfg, dtype=self.compute_dtype)

        # Alternating SWA (even layers) + Global Causal (odd layers); final layer is always Global.
        self.blocks = [
            SpeedrunBlock(
                cfg,
                is_swa=((i % 2 == 0) and (i != cfg.n_layer - 1)),
                dtype=self.compute_dtype,
            )
            for i in range(cfg.n_layer)
        ]

        # U-Net Speedrun skip mixing scalars (encoder layer n_half - 1 - j -> decoder layer n_half + j).
        # Use compute_dtype (bfloat16) to match all other params so nn.average_gradients keeps 32 MiB ring fusion.
        if cfg.unet_skip and self.n_half > 0:
            self.lambda_skip = mx.zeros((self.n_half,), dtype=self.compute_dtype)
        else:
            self.lambda_skip = None

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Zero-init lm_head (modded-nanogpt speedrun convention: exact uniform initial entropy ln(V)).
        self.lm_head.weight = mx.zeros((cfg.vocab_size, cfg.d_model), dtype=self.compute_dtype)

    def __call__(
        self,
        token_ids: mx.array,
        scopes: mx.array | None = None,
        doc_ids: mx.array | None = None,
    ) -> mx.array:
        _, seq_len = token_ids.shape
        global_mask, swa_mask = build_attention_masks(
            seq_len, self.cfg.swa_window, doc_ids=doc_ids
        )

        x = self.wte(token_ids.astype(mx.int32))
        x = mx.fast.rms_norm(x, None, self.rms_norm_eps)
        x = self.engram(x, token_ids=token_ids, scopes=scopes, doc_ids=doc_ids)

        skips: list[mx.array] = []
        for idx, block in enumerate(self.blocks):
            if self.lambda_skip is not None and idx >= self.n_half and (idx - self.n_half) < self.n_half:
                skip_j = idx - self.n_half
                lam = self.lambda_skip[skip_j].astype(x.dtype)
                x = x + lam * skips[self.n_half - 1 - skip_j]

            mask = swa_mask if block.is_swa else global_mask
            x, _ = block(x, mask=mask, cache=None, rope_offset=0)

            if self.lambda_skip is not None and idx < self.n_half:
                skips.append(x)

        x = mx.fast.rms_norm(x, None, self.rms_norm_eps)
        logits = self.lm_head(x).astype(mx.float32)
        if self.logit_softcap > 0.0:
            logits = self.logit_softcap * mx.tanh(logits / self.logit_softcap)
        return logits

    def forward_with_cache(
        self,
        token_ids: mx.array,
        scopes: mx.array | None,
        caches: list[KVCacheLayer] | None,
        rope_offset: int,
        prev1_ids: mx.array | None = None,
        prev2_ids: mx.array | None = None,
    ) -> tuple[mx.array, list[KVCacheLayer]]:
        """Prefill (caches=None) or single/multi-token KV-cached decode for unconstrained rollouts."""
        _, seq_len = token_ids.shape
        prev_kv = 0 if caches is None else max((int(c.k.shape[2]) for c in caches), default=0)
        if prev_kv == 0 and seq_len > 1:
            global_mask, swa_mask = build_attention_masks(seq_len, self.cfg.swa_window, doc_ids=None)
        elif seq_len == 1:
            global_mask = None
            swa_mask = None
        else:
            q_pos = mx.arange(prev_kv, prev_kv + seq_len, dtype=mx.int32)[:, None]
            k_pos = mx.arange(0, prev_kv + seq_len, dtype=mx.int32)[None, :]
            diff = q_pos - k_pos
            causal = diff >= 0
            global_mask = causal[None, None, :, :]
            swa_mask = (causal & (diff < self.cfg.swa_window))[None, None, :, :]

        x = self.wte(token_ids.astype(mx.int32))
        x = mx.fast.rms_norm(x, None, self.rms_norm_eps)
        x = self.engram(
            x,
            token_ids=token_ids,
            scopes=scopes,
            doc_ids=None,
            prev1_ids=prev1_ids,
            prev2_ids=prev2_ids,
        )

        skips: list[mx.array] = []
        new_caches: list[KVCacheLayer] = []
        for idx, block in enumerate(self.blocks):
            if self.lambda_skip is not None and idx >= self.n_half and (idx - self.n_half) < self.n_half:
                skip_j = idx - self.n_half
                lam = self.lambda_skip[skip_j].astype(x.dtype)
                x = x + lam * skips[self.n_half - 1 - skip_j]

            layer_cache = None if caches is None else caches[idx]
            mask = swa_mask if block.is_swa else global_mask
            x, out_cache = block(
                x,
                mask=mask,
                cache=layer_cache,
                rope_offset=rope_offset,
            )
            if out_cache is None:
                # Prefill path: initialize KV cache directly from block projections.
                raise RuntimeError("forward_with_cache expects initialized cache handling")
            new_caches.append(out_cache)

            if self.lambda_skip is not None and idx < self.n_half:
                skips.append(x)

        x = mx.fast.rms_norm(x, None, self.rms_norm_eps)
        logits = self.lm_head(x).astype(mx.float32)
        if self.logit_softcap > 0.0:
            logits = self.logit_softcap * mx.tanh(logits / self.logit_softcap)
        return logits, new_caches

    def init_empty_kv_cache(self, batch_size: int) -> list[KVCacheLayer]:
        head_dim = self.cfg.d_model // self.cfg.n_head
        empty_shape = (batch_size, self.cfg.n_kv_head, 0, head_dim)
        return [
            KVCacheLayer(
                k=mx.zeros(empty_shape, dtype=self.compute_dtype),
                v=mx.zeros(empty_shape, dtype=self.compute_dtype),
            )
            for _ in range(self.cfg.n_layer)
        ]

    def param_summary(self) -> dict[str, int]:
        flat = mutils.tree_flatten(self.parameters())
        total = 0
        transformer = 0
        engram_tables = 0
        engram_proj = 0
        embed_head = 0
        for name, p in flat:
            n = int(p.size)
            total += n
            if name.startswith("blocks."):
                transformer += n
            elif name.startswith("engram.") and ("table" in name):
                engram_tables += n
            elif name.startswith("engram."):
                engram_proj += n
            else:
                embed_head += n
        return {
            "total": total,
            "active_non_table": total - engram_tables,
            "transformer": transformer,
            "engram_tables": engram_tables,
            "engram_proj": engram_proj,
            "embed_head": embed_head,
        }

    def estimate_train_flops_per_token(self, seq_len: int) -> float:
        """Exact 6*P_active + 12*L*d*avg_window training FLOPs per token for MFU telemetry."""
        counts = self.param_summary()
        p_active = float(counts["active_non_table"])
        swa_layers = sum(1 for b in self.blocks if b.is_swa)
        glob_layers = self.cfg.n_layer - swa_layers
        # Average causal keys per token in a length-T sequence:
        avg_glob = 0.5 * float(seq_len)
        w = min(float(self.cfg.swa_window), float(seq_len))
        avg_swa = w - (w * w) / (2.0 * float(seq_len))
        # Forward attn = 4 * d * avg_keys per layer; fwd+bwd = 3x => 12 * d * avg_keys.
        attn_flops = 12.0 * float(self.cfg.d_model) * (glob_layers * avg_glob + swa_layers * avg_swa)
        return 6.0 * p_active + attn_flops


# ---------------------------------------------------------------------------
# Muon (5-Step BF16 Newton-Schulz) + AdamW Speedrun Optimizer
# ---------------------------------------------------------------------------

def zeropower_via_newtonschulz5(g: mx.array, steps: int = 5, eps: float = 1e-7) -> mx.array:
    """5-step Newton-Schulz matrix orthogonalization in bfloat16 on Metal 4 GPU."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(mx.bfloat16)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = mx.linalg.norm(x.astype(mx.float32)).astype(mx.bfloat16)
    x = x / (norm + mx.array(eps, dtype=mx.bfloat16))
    for _ in range(steps):
        aa = x @ x.T
        bb = mx.array(b, dtype=mx.bfloat16) * aa + mx.array(c, dtype=mx.bfloat16) * (aa @ aa)
        x = mx.array(a, dtype=mx.bfloat16) * x + bb @ x
    if transposed:
        x = x.T
    return x


def trapezoidal_lr_mult(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.05,
    warmdown_frac: float = 0.40,
    min_lr_frac: float = 0.05,
) -> float:
    """Trapezoidal speedrun LR multiplier: 5% warmup, constant plateau, 40% linear warmdown."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    warmdown_steps = max(1, int(round(total_steps * warmdown_frac)))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_start = max(warmup_steps, total_steps - warmdown_steps)
    if step >= decay_start:
        rem = max(0, total_steps - 1 - step)
        frac = float(rem) / float(max(1, warmdown_steps))
        return min_lr_frac + (1.0 - min_lr_frac) * frac
    return 1.0


def _classify_param(name: str, param: mx.array) -> str:
    if name.startswith("blocks.") and param.ndim == 2:
        return "muon"
    if name.startswith("wte."):
        return "embed"
    if name.startswith("lm_head."):
        return "head"
    if name.startswith("engram.") and ("table" in name):
        return "engram_table"
    if name.startswith("engram."):
        return "engram"
    return "scalar"


class MuonAdamW:
    """Speedrun Muon + AdamW optimizer with FP32 master copies and trapezoidal LR schedule."""

    def __init__(
        self,
        model: CCANanoGPT,
        cfg: OptimizerConfig,
        total_steps: int,
        lr_scale: float = 1.0,
    ) -> None:
        self.cfg = cfg
        self.total_steps = max(1, int(total_steps))
        self.lr_scale = float(lr_scale)
        self.step_count = 0

        self.groups: dict[str, str] = {}
        self.master: dict[str, mx.array] = {}
        self.muon_buf: dict[str, mx.array] = {}
        self.adam_m: dict[str, mx.array] = {}
        self.adam_v: dict[str, mx.array] = {}

        for name, param in mutils.tree_flatten(model.parameters()):
            grp = _classify_param(name, param)
            self.groups[name] = grp
            self.master[name] = param.astype(mx.float32)
            if grp == "muon":
                self.muon_buf[name] = mx.zeros(param.shape, dtype=mx.float32)
            else:
                self.adam_m[name] = mx.zeros(param.shape, dtype=mx.float32)
                self.adam_v[name] = mx.zeros(param.shape, dtype=mx.float32)
        mx.eval(
            list(self.master.values())
            + list(self.muon_buf.values())
            + list(self.adam_m.values())
            + list(self.adam_v.values())
        )

    def current_lr_mult(self) -> float:
        return trapezoidal_lr_mult(
            self.step_count,
            self.total_steps,
            warmup_frac=self.cfg.warmup_frac,
            warmdown_frac=self.cfg.warmdown_frac,
            min_lr_frac=self.cfg.min_lr_frac,
        ) * self.lr_scale

    def step(self, model: CCANanoGPT, grads: dict[str, Any]) -> tuple[float, float]:
        """Apply one Muon+AdamW update; returns (lr_mult, global_grad_norm)."""
        lr_mult = self.current_lr_mult()
        self.step_count += 1
        t = self.step_count

        flat_grads = dict(mutils.tree_flatten(grads))
        flat_params = mutils.tree_flatten(model.parameters())

        # Global L2 grad norm in FP32.
        sq_norms = [
            mx.sum(flat_grads[name].astype(mx.float32) ** 2)
            for name, _ in flat_params
            if name in flat_grads
        ]
        total_sq = sq_norms[0]
        for s in sq_norms[1:]:
            total_sq = total_sq + s
        grad_norm = mx.sqrt(total_sq)
        clip_coef = mx.minimum(
            mx.array(1.0, dtype=mx.float32),
            mx.array(self.cfg.grad_clip, dtype=mx.float32) / (grad_norm + mx.array(1e-6, dtype=mx.float32)),
        )
        mx.eval(grad_norm, clip_coef)

        b1 = self.cfg.adam_beta1
        b2 = self.cfg.adam_beta2
        bc1 = 1.0 - (b1 ** t)
        bc2 = 1.0 - (b2 ** t)
        muon_beta = self.cfg.muon_momentum

        updated: list[tuple[str, mx.array]] = []
        chunk_eval: list[mx.array] = []

        for idx, (name, param) in enumerate(flat_params):
            if name not in flat_grads:
                updated.append((name, param))
                continue
            g = flat_grads[name].astype(mx.float32) * clip_coef
            w = self.master[name]
            grp = self.groups[name]

            if grp == "muon":
                lr = self.cfg.muon_lr * lr_mult
                wd = self.cfg.muon_weight_decay
                buf = muon_beta * self.muon_buf[name] + g
                self.muon_buf[name] = buf
                nesterov_g = g + muon_beta * buf
                ortho = zeropower_via_newtonschulz5(
                    nesterov_g, steps=self.cfg.muon_ns_steps
                ).astype(mx.float32)
                aspect_scale = math.sqrt(max(1.0, float(w.shape[0]) / float(w.shape[1])))
                w_new = w * (1.0 - lr * wd) - (lr * aspect_scale) * ortho
                self.master[name] = w_new
                chunk_eval.extend([buf, w_new])
            else:
                match grp:
                    case "embed":
                        lr = self.cfg.adam_embed_lr * lr_mult
                        wd = self.cfg.adam_weight_decay
                    case "head":
                        lr = self.cfg.adam_head_lr * lr_mult
                        wd = self.cfg.adam_weight_decay
                    case "engram_table":
                        # Never weight-decay sparse Engram lookup tables so untouched Zipfian tail rows are preserved.
                        lr = self.cfg.adam_engram_lr * lr_mult
                        wd = 0.0
                    case "engram":
                        lr = self.cfg.adam_engram_lr * lr_mult
                        wd = self.cfg.adam_weight_decay
                    case _:
                        lr = self.cfg.adam_scalar_lr * lr_mult
                        wd = 0.0
                m = b1 * self.adam_m[name] + (1.0 - b1) * g
                v = b2 * self.adam_v[name] + (1.0 - b2) * (g * g)
                self.adam_m[name] = m
                self.adam_v[name] = v
                m_hat = m / bc1
                v_hat = v / bc2
                step_delta = m_hat / (mx.sqrt(v_hat) + self.cfg.adam_eps)
                w_base = w * (1.0 - lr * wd) if wd > 0.0 else w
                w_new = w_base - lr * step_delta
                self.master[name] = w_new
                chunk_eval.extend([m, v, w_new])

            p_cast = w_new.astype(param.dtype)
            updated.append((name, p_cast))
            chunk_eval.append(p_cast)
            if (idx + 1) % 8 == 0 and chunk_eval:
                mx.eval(*chunk_eval)
                chunk_eval.clear()

        if chunk_eval:
            mx.eval(*chunk_eval)
        model.update(mutils.tree_unflatten(updated))
        mx.eval(model.parameters())
        return lr_mult, float(grad_norm.item())


# ---------------------------------------------------------------------------
# Checkpoint Save / Load (Safetensors + JSON Config Sidecar)
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    model: CCANanoGPT,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    weights_path = path.with_suffix(".safetensors")
    meta_path = path.with_suffix(".json")
    flat = dict(mutils.tree_flatten(model.parameters()))
    mx.save_safetensors(str(weights_path), flat)
    payload = {
        "model_config": model.cfg._asdict(),
        "extra": extra_meta or {},
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_checkpoint(
    path: Path,
    model: CCANanoGPT | None = None,
) -> tuple[CCANanoGPT, dict[str, Any]]:
    weights_path = path.with_suffix(".safetensors")
    meta_path = path.with_suffix(".json")
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = CCANanoGPTConfig.from_dict(payload["model_config"])
    if model is None:
        model = CCANanoGPT(cfg)
    loaded = mx.load(str(weights_path))
    model.update(mutils.tree_unflatten(list(loaded.items())))
    mx.eval(model.parameters())
    return model, payload.get("extra", {})


# ---------------------------------------------------------------------------
# Genuine Unconstrained Autoregressive Sampler (NO Constrained Grammar!)
# ---------------------------------------------------------------------------

def nucleus_log_probs(
    logits: mx.array,
    temperature: float,
    top_p: float,
) -> mx.array:
    """Single shared unconstrained temperature + nucleus top-p log-probability law.

    Used identically by both autoregressive sampling and token-in-token-out replay
    so `exp(logp_replay - logp_behavior) == 1.0` holds exactly even under ties.
    """
    scaled = logits.astype(mx.float32) / max(float(temperature), 1e-6)
    log_probs = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    if top_p >= 1.0:
        return log_probs

    probs = mx.exp(mx.stop_gradient(log_probs))
    order = mx.argsort(-probs, axis=-1)
    sorted_probs = mx.take_along_axis(probs, order, axis=-1)
    cum_probs = mx.cumsum(sorted_probs, axis=-1)
    keep_sorted = (cum_probs - sorted_probs) <= top_p
    inv_order = mx.argsort(order, axis=-1)
    in_nucleus = mx.stop_gradient(mx.take_along_axis(keep_sorted, inv_order, axis=-1))
    masked_logits = mx.where(in_nucleus, scaled, mx.array(-1e9, dtype=mx.float32))
    return masked_logits - mx.logsumexp(masked_logits, axis=-1, keepdims=True)


def _sample_top_p_token(
    logits_1d: mx.array,
    temperature: float,
    top_p: float,
) -> tuple[int, float]:
    """Unconstrained temperature + nucleus top-p sampling over the FULL vocabulary."""
    log_probs = nucleus_log_probs(logits_1d, temperature=temperature, top_p=top_p)
    tok = int(mx.random.categorical(log_probs).item())
    beh_logp = float(log_probs[tok].item())
    return tok, beh_logp


def sample_unconstrained(
    model: CCANanoGPT,
    prompt_ids: list[int],
    prompt_scopes: list[int],
    max_new_tokens: int,
    temperature: float = 0.9,
    top_p: float = 0.95,
    scope_stepper: Callable[[int], int] | None = None,
) -> RolloutSample:
    """Generate a genuine unconstrained autoregressive continuation using KV caching.

    - NO constrained grammar sampler or mask is ever applied.
    - Tracks exact lag-disambiguated (prev1, prev2) and causal `pre_action_scope_t`
      for Dual/Dual-Mixed Engram parity with full-sequence replay.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    max_ctx = model.cfg.max_seq_len
    if len(prompt_ids) + max_new_tokens > max_ctx:
        keep_prompt = max(1, max_ctx - max_new_tokens)
        prompt_ids = prompt_ids[-keep_prompt:]
        prompt_scopes = prompt_scopes[-keep_prompt:]

    caches = model.init_empty_kv_cache(batch_size=1)
    p_ids_arr = mx.array([prompt_ids], dtype=mx.uint16)
    p_sc_arr = mx.array([prompt_scopes], dtype=mx.uint16)

    logits, caches = model.forward_with_cache(
        token_ids=p_ids_arr,
        scopes=p_sc_arr,
        caches=caches,
        rope_offset=0,
    )
    mx.eval(logits)

    # Track lag-disambiguated shifted uint32 IDs (token_id + 1, 0 outside doc start).
    prev1 = int(prompt_ids[-1]) + 1
    prev2 = (int(prompt_ids[-2]) + 1) if len(prompt_ids) >= 2 else 0
    cur_offset = len(prompt_ids)

    gen_ids: list[int] = []
    gen_scopes: list[int] = []
    beh_logps: list[float] = []

    next_logits = logits[0, -1, :]
    last_scope = int(prompt_scopes[-1])

    for _ in range(max_new_tokens):
        tok, beh_logp = _sample_top_p_token(next_logits, temperature=temperature, top_p=top_p)
        # Pre-action scope for the newly generated token before advancing transducer with tok.
        if scope_stepper is not None:
            sc = int(scope_stepper(tok))
        else:
            sc = last_scope
        gen_ids.append(tok)
        gen_scopes.append(sc)
        beh_logps.append(beh_logp)
        last_scope = sc

        if len(gen_ids) >= max_new_tokens:
            break

        step_ids = mx.array([[tok]], dtype=mx.uint16)
        step_sc = mx.array([[sc]], dtype=mx.uint16)
        step_p1 = mx.array([[prev1]], dtype=mx.uint32)
        step_p2 = mx.array([[prev2]], dtype=mx.uint32)

        step_logits, caches = model.forward_with_cache(
            token_ids=step_ids,
            scopes=step_sc,
            caches=caches,
            rope_offset=cur_offset,
            prev1_ids=step_p1,
            prev2_ids=step_p2,
        )
        mx.eval(step_logits)
        next_logits = step_logits[0, 0, :]
        prev2 = prev1
        prev1 = tok + 1
        cur_offset += 1

    return RolloutSample(
        prompt_ids=tuple(int(x) for x in prompt_ids),
        prompt_scopes=tuple(int(x) for x in prompt_scopes),
        gen_ids=tuple(gen_ids),
        gen_scopes=tuple(gen_scopes),
        behavior_logps=tuple(beh_logps),
    )


def compute_top_p_logp_for_sequence(
    logits: mx.array,
    targets: mx.array,
    temperature: float,
    top_p: float,
) -> mx.array:
    """Compute exact per-token log-prob of recorded `targets` under the sampling law.

    Used for exact token-in-token-out replay (`r_{it} == 1.0` check) and
    differentiable on-policy Bricken-Beam policy gradient updates.
    """
    nuc_log_probs = nucleus_log_probs(logits, temperature=temperature, top_p=top_p)
    idx = targets.astype(mx.int32)[..., None]
    return mx.take_along_axis(nuc_log_probs, idx, axis=-1).squeeze(-1)
