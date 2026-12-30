"""Speedrun-inspired nanochat autoregressive decoder on MLX Metal 4 GPU.

Implements:
  - Token embedding + configurable Dual / Dual-Mixed Gated Engram Memory:
      * Serial 3-gram Engram (S): hashes (id_t, id_{t-1}, id_{t-2}) with doc-start lag 0
      * Closure-Enclosure Engram (E): hashes (id_t, pre_action_scope_t)
      * Mixed 4-head Engram (M): hashes (scope_t, id_{t-2}, id_t) when engram_mode == "dual_mixed"
  - Alternating SWA (window=256) + Global Causal Attention with 3:1 GQA and QK-RMSNorm
    using native `mx.fast.scaled_dot_product_attention`
  - ReLU^2 MLP (4 * d_model, zero bias)
  - Per-layer mixing of the residual stream and Engram-enriched input x0
  - Shared Engram values with per-KV-head gates on global layers
  - U-Net Speedrun residual skip connections (`lambda_skip`) from encoder half to decoder half
  - Logit softcap (`30.0 * tanh(logits / 30.0)`)
  - BF16 supervised compute and FP32 policy replay on Metal GPU
  - Muon (5-step BF16 Newton-Schulz, Nesterov 0.85 to 0.95) + AdamW (betas=(0.8, 0.95)) with
    trapezoidal LR schedule (5% warmup, constant, 40% linear warmdown)
  - Strict multi-GPU distributed guard (`world_size >= 2` AND `mx.gpu` — zero silent fallbacks)
"""
from __future__ import annotations

import atexit
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mutils

from src.artifact_publication import atomic_path_publication, write_json_atomic


# ---------------------------------------------------------------------------
# Pure Immutable Configuration & Runtime Products (NamedTuple Only)
# ---------------------------------------------------------------------------

class CCANanoGPTConfig(NamedTuple):
    vocab_size: int = 768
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
        cfg = cls(**raw)
        if cfg.swa_window < 0:
            raise ValueError("swa_window must be zero (global) or positive")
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
        if cfg.engram_heads <= 0 or cfg.memory_dim % cfg.engram_heads != 0:
            raise ValueError(
                f"memory_dim ({cfg.memory_dim}) must be divisible by engram_heads ({cfg.engram_heads})"
            )
        return cfg


class OptimizerConfig(NamedTuple):
    muon_lr: float = 0.025
    muon_momentum: float = 0.95
    muon_momentum_start: float = 0.85
    muon_momentum_warmup_steps: int = 40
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
        return cls(**raw)


class KVCacheLayer(NamedTuple):
    k: mx.array   # (B, n_kv_head, T_kv, head_dim)
    v: mx.array   # (B, n_kv_head, T_kv, head_dim)
    history: mx.array | None = None  # Shifted Engram lags, stored once in layer zero.


class AttentionTile(NamedTuple):
    q_start: int
    q_end: int
    k_start: int
    k_end: int
    mask: mx.array | str | None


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

_TB5_TUNNEL_PROC: subprocess.Popen[str] | None = None


def _run_tb5_tunnel_child(spec_json: str) -> None:
    cfg = json.loads(spec_json)
    my_rank = int(cfg["my_rank"])
    conns = int(cfg["conns"])
    local_base = int(cfg["local_base"])
    tb5_base = int(cfg["tb5_base"])
    peers: dict[str, dict[str, str]] = cfg["peers"]

    def _tune(sock: socket.socket) -> None:
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            try:
                sock.setsockopt(socket.SOL_SOCKET, opt, 4_194_304)
            except OSError:
                pass

    def _pump(src: socket.socket, dst: socket.socket) -> None:
        mv = memoryview(bytearray(1_048_576))
        try:
            while True:
                n = src.recv_into(mv)
                if not n:
                    break
                dst.sendall(mv[:n])
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def _bridge(a: socket.socket, b: socket.socket) -> None:
        _tune(a); _tune(b)
        threading.Thread(target=_pump, args=(a, b), daemon=True).start()
        threading.Thread(target=_pump, args=(b, a), daemon=True).start()

    for peer_s, link in peers.items():
        peer = int(peer_s)
        for c in range(conns):
            tb_in_port = tb5_base + 100 * my_rank + 16 * peer + c
            mlx_my_port = local_base + 16 * my_rank + c
            ai_in = socket.getaddrinfo(str(link["local_addr"]), tb_in_port, socket.AF_INET6, socket.SOCK_STREAM)[0]
            s_in = socket.socket(ai_in[0], ai_in[1], ai_in[2])
            s_in.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            _tune(s_in); s_in.bind(ai_in[4]); s_in.listen(8)

            def _accept_tb(srv: socket.socket = s_in, dst_port: int = mlx_my_port) -> None:
                while True:
                    try:
                        tb_c, _ = srv.accept()
                    except OSError:
                        return
                    deadline = time.perf_counter() + 30.0
                    while True:
                        try:
                            loc_c = socket.create_connection(("127.0.0.1", dst_port), timeout=5.0)
                            _bridge(tb_c, loc_c); break
                        except OSError:
                            if time.perf_counter() >= deadline:
                                tb_c.close(); break
                            time.sleep(0.005)

            threading.Thread(target=_accept_tb, daemon=True).start()

            mlx_peer_port = local_base + 16 * peer + c
            tb_peer_port = tb5_base + 100 * peer + 16 * my_rank + c
            peer_addr = str(link["peer_addr"])
            s_out = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s_out.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            _tune(s_out); s_out.bind(("127.0.0.1", mlx_peer_port)); s_out.listen(8)

            def _accept_loc(srv: socket.socket = s_out, p_addr: str = peer_addr, p_port: int = tb_peer_port) -> None:
                ai_out = socket.getaddrinfo(p_addr, p_port, socket.AF_INET6, socket.SOCK_STREAM)[0]
                while True:
                    try:
                        loc_c, _ = srv.accept()
                    except OSError:
                        return
                    deadline = time.perf_counter() + 30.0
                    while True:
                        tb_c = socket.socket(ai_out[0], ai_out[1], ai_out[2])
                        _tune(tb_c)
                        try:
                            tb_c.settimeout(5.0); tb_c.connect(ai_out[4]); tb_c.settimeout(None)
                            _bridge(loc_c, tb_c); break
                        except OSError:
                            tb_c.close()
                            if time.perf_counter() >= deadline:
                                loc_c.close(); break
                            time.sleep(0.01)

            threading.Thread(target=_accept_loc, daemon=True).start()

    sys.stdout.write("READY\n")
    sys.stdout.flush()
    sys.stdin.read()
    os._exit(0)


def start_tb5_ipv6_ring_tunnel(cluster_cfg: dict[str, Any]) -> None:
    """Spawn independent-GIL Thunderbolt 5 IPv6 ring sidecar process before C++ mx.distributed.init."""
    global _TB5_TUNNEL_PROC
    ring_spec = cluster_cfg.get("tb5_ipv6_ring")
    if not ring_spec or "MLX_RANK" not in os.environ:
        return
    my_rank = int(os.environ["MLX_RANK"])
    world_size = int(cluster_cfg["expected_world_size"])
    conns = max(1, int(cluster_cfg.get("connections_per_ip", 2)))
    local_base = int(cluster_cfg.get("tb5_local_base_port", 34100))
    tb5_base = int(cluster_cfg.get("tb5_wire_base_port", 35100))
    entry = next((e for e in ring_spec if int(e["rank"]) == my_rank), None)
    if entry is None:
        raise ValueError(f"Missing tb5_ipv6_ring entry for rank {my_rank}")
    spec_s = json.dumps({
        "my_rank": my_rank, "conns": conns, "local_base": local_base,
        "tb5_base": tb5_base, "peers": entry["peers"],
    })
    cmd = [
        sys.executable, "-u", "-c",
        "import sys; from src.models.cca_nanogpt_mlx import _run_tb5_tunnel_child; _run_tb5_tunnel_child(sys.argv[1])",
        spec_s,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    line = proc.stdout.readline().strip() if proc.stdout is not None else ""
    if line != "READY":
        proc.kill()
        raise RuntimeError(f"TB5 IPv6 ring tunnel failed to start on rank {my_rank}: {line!r}")
    _TB5_TUNNEL_PROC = proc
    atexit.register(lambda: proc.kill() if proc.poll() is None else None)
    loop_hosts = [[f"127.0.0.1:{local_base + 16 * r + c}" for c in range(conns)] for r in range(world_size)]
    hf_local = Path(f"/tmp/mlx_tb5_loopback_r{my_rank}.json")
    hf_local.write_text(json.dumps(loop_hosts), encoding="utf-8")
    os.environ["MLX_HOSTFILE"] = str(hf_local)


def init_distributed_gpu(
    backend: str = "ring",
    expected_world_size: int | None = None,
    cluster_cfg: dict[str, Any] | None = None,
) -> DistributedContext:
    """Initialize MLX distributed backend with hard multi-GPU Metal 4 assertions.

    Never silently falls back to `world_size == 1` or CPU.
    """
    if cluster_cfg is not None and backend == "ring":
        start_tb5_ipv6_ring_tunnel(cluster_cfg)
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


def broadcast_model_from_rank0(model: nn.Module, dist_ctx: DistributedContext) -> None:
    """Broadcast all parameters from rank 0 so every rank starts bit-identical."""
    cstream = mx.cpu if dist_ctx.backend == "ring" else None
    mx.eval(model.parameters())
    flat = mutils.tree_flatten(model.parameters())
    synced: list[tuple[str, mx.array]] = []
    for name, param in flat:
        src = param if dist_ctx.rank == 0 else mx.zeros_like(param)
        mx.eval(src)
        bcast = mx.distributed.all_sum(src, group=dist_ctx.group, stream=cstream).astype(param.dtype)
        mx.eval(bcast)
        synced.append((name, bcast))
    model.update(mutils.tree_unflatten(synced))
    mx.eval(model.parameters())


def barrier(dist_ctx: DistributedContext) -> None:
    cstream = mx.cpu if dist_ctx.backend == "ring" else None
    token = mx.distributed.all_sum(mx.array(1, dtype=mx.int32), group=dist_ctx.group, stream=cstream)
    mx.eval(token)


# ---------------------------------------------------------------------------
# Fast Metal 4 GPU Hashing & Gated Engram Memory
# ---------------------------------------------------------------------------

def _u32(val: int) -> mx.array:
    return mx.array(val, dtype=mx.uint32)


def _addresses(rows: int, heads: int, *operands: mx.array) -> mx.array:
    """Disjoint head banks. Salt before mixing each operand so collisions can separate."""
    lane = mx.arange(heads, dtype=mx.uint32)
    h = (lane + _u32(1)) * _u32(2654435761)
    for x in operands:
        h = (h ^ x[..., None]) * _u32(2246822519)
        h = h ^ (h >> _u32(13))
    h = h * _u32(3266489917)
    return lane * _u32(rows) + ((h ^ (h >> _u32(16))) & _u32(rows - 1))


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
    bsz, _ = token_ids.shape
    one = _u32(1)
    zero = _u32(0)
    x0 = token_ids.astype(mx.uint32) + one

    pad = mx.zeros((bsz, 1), dtype=mx.uint32)
    history = mx.concatenate([
        pad if prev2_ids is None else prev2_ids,
        pad if prev1_ids is None else prev1_ids,
        x0,
    ], axis=1)
    x1, x2 = history[:, 1:-1], history[:, :-2]
    if doc_ids is not None:
        same = mx.concatenate([pad.astype(mx.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]], axis=1)
        x1 = mx.where(same, x1, zero)
        x2 = mx.where(same & mx.concatenate([pad.astype(mx.bool_), same[:, :-1]], axis=1), x2, zero)
    return x0, x1, x2


def _normal_init(shape: tuple[int, ...], std: float, dtype: mx.Dtype) -> mx.array:
    return (mx.random.normal(shape) * std).astype(dtype)


class _EngramBranch(nn.Module):
    """One gather and K/V projection per branch, with constant total table capacity."""

    def __init__(self, cfg: CCANanoGPTConfig, dtype: mx.Dtype) -> None:
        super().__init__()
        self.rows = cfg.memory_rows
        self.heads = cfg.engram_heads
        self.eps = cfg.rms_norm_eps
        d, m = cfg.d_model, cfg.memory_dim
        self.table = _normal_init((self.rows * self.heads, m // self.heads), m**-0.5, dtype)
        self.proj = nn.Linear(m, 2 * d, bias=False)
        self.proj.weight = _normal_init((2 * d, m), m**-0.5, dtype)

    def __call__(self, x_norm: mx.array, *operands: mx.array) -> mx.array:
        indices = _addresses(self.rows, self.heads, *operands)
        mem = self.table[indices].flatten(start_axis=-2)
        k, v = mx.split(self.proj(mem), 2, axis=-1)
        k = mx.fast.rms_norm(k, None, self.eps)
        dot = mx.sum(x_norm.astype(mx.float32) * k.astype(mx.float32), axis=-1, keepdims=True)
        gate = mx.sigmoid(dot * (k.shape[-1] ** -0.5))
        return gate.astype(v.dtype) * v


class GatedEngramMemory(nn.Module):
    """Share the gated S/E/M features across depth without replicating lookup tables."""

    def __init__(self, cfg: CCANanoGPTConfig, dtype: mx.Dtype) -> None:
        super().__init__()
        self.serial = _EngramBranch(cfg, dtype) if cfg.engram_mode != "none" else None
        self.enclosure = _EngramBranch(cfg, dtype) if cfg.engram_mode in ("dual", "dual_mixed") else None
        self.mixed = _EngramBranch(cfg, dtype) if cfg.engram_mode == "dual_mixed" else None
        self.scale = max(1, sum(b is not None for b in (self.serial, self.enclosure, self.mixed))) ** -0.5
        if self.serial is not None:
            self.kv_width = cfg.d_model // cfg.n_head * cfg.n_kv_head
            self.value = nn.Linear(cfg.d_model, self.kv_width, bias=False)
            self.value.weight = self.value.weight.astype(dtype)

    def __call__(
        self,
        x: mx.array,
        token_ids: mx.array,
        scopes: mx.array | None,
        doc_ids: mx.array | None,
        prev1_ids: mx.array | None = None,
        prev2_ids: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        if self.serial is None:
            return x, None
        x0, x1, x2 = _compute_doc_lags(token_ids, doc_ids, prev1_ids, prev2_ids)
        delta = self.serial(x, x0, x1, x2)
        if self.enclosure is not None:
            sc = mx.zeros_like(x0) if scopes is None else scopes.astype(mx.uint32) + _u32(1)
            delta = delta + self.enclosure(x, x0, sc)
            if self.mixed is not None:
                delta = delta + self.mixed(x, sc, x2, x0)
        delta = self.scale * delta
        return x + delta, self.value(delta)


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
        self.value_gate = None
        if not is_swa and cfg.engram_mode != "none":
            # Zero gate logits start at half strength, with a live derivative.
            self.value_gate = nn.Linear(min(32, cfg.d_model), cfg.n_kv_head, bias=False)
            self.value_gate.weight = mx.zeros_like(self.value_gate.weight).astype(dtype)

        self.wq.weight = _normal_init((q_dim, cfg.d_model), std, dtype)
        self.wk.weight = _normal_init((kv_dim, cfg.d_model), std, dtype)
        self.wv.weight = _normal_init((kv_dim, cfg.d_model), std, dtype)
        # Residual output projection scaled by 1 / sqrt(2 * n_layer).
        self.wo.weight = _normal_init(
            (cfg.d_model, q_dim), std / math.sqrt(2.0 * cfg.n_layer), dtype
        )

    def __call__(
        self,
        x: mx.array,
        tiles: tuple[AttentionTile, ...],
        memory_value: mx.array | None,
        cache: KVCacheLayer | None = None,
        rope_offset: int = 0,
    ) -> tuple[mx.array, KVCacheLayer | None]:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(bsz, seq_len, self.n_kv_head, self.head_dim)
        if self.value_gate is not None:
            gate = mx.sigmoid(self.value_gate(x[..., :32]))
            v = v + gate[..., None] * memory_value.reshape(v.shape)
        v = v.transpose(0, 2, 1, 3)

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

        new_cache = None
        if cache is not None:
            if cache.k.shape[2]:
                k = mx.concatenate([cache.k, k], axis=2)
                v = mx.concatenate([cache.v, v], axis=2)
            if self.is_swa and k.shape[2] > self.swa_window:
                new_cache = KVCacheLayer(mx.contiguous(k[:, :, -self.swa_window:]),
                                         mx.contiguous(v[:, :, -self.swa_window:]))
            else:
                new_cache = KVCacheLayer(k, v)

        # A boolean local mask alone still computes T x T scores in MLX's training VJP.
        outputs = [
            mx.fast.scaled_dot_product_attention(
                q[:, :, lo:hi], k[:, :, left:right], v[:, :, left:right],
                scale=self.scale, mask=mask,
            )
            for lo, hi, left, right, mask in tiles
        ]
        out = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.d_model)
        return self.wo(out), new_cache


class ReLUSquaredMLP(nn.Module):
    def __init__(self, cfg: CCANanoGPTConfig, dtype: mx.Dtype) -> None:
        super().__init__()
        hidden = cfg.d_model * cfg.mlp_mult
        std = float(cfg.d_model) ** -0.5
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.d_model, bias=False)
        self.fc1.weight = _normal_init((hidden, cfg.d_model), std, dtype)
        self.fc2.weight = _normal_init(
            (cfg.d_model, hidden),
            (float(hidden) ** -0.5) / math.sqrt(2.0 * cfg.n_layer),
            dtype,
        )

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
        tiles: tuple[AttentionTile, ...],
        memory_value: mx.array | None,
        cache: KVCacheLayer | None = None,
        rope_offset: int = 0,
    ) -> tuple[mx.array, KVCacheLayer | None]:
        attn_out, new_cache = self.attn(
            mx.fast.rms_norm(x, None, self.rms_norm_eps),
            tiles=tiles,
            memory_value=memory_value,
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


def _attention_tiles(
    length: int, past: int, window: int, doc_ids: mx.array | None,
) -> tuple[AttentionTile, ...]:
    """Align queries to each layer's actual retained keys. Zero window means global."""
    tiles = []
    stride = window or length
    for lo in range(0, length, stride):
        hi = min(length, lo + stride)
        left = max(0, past + lo + 1 - window) if window else 0
        right = past + hi
        if doc_ids is None and (not window or right - left <= window):
            mask = None if hi - lo == 1 else "causal"
        else:
            q = mx.arange(past + lo, right, dtype=mx.int32)
            k = mx.arange(left, right, dtype=mx.int32)
            diff = q[:, None] - k[None, :]
            mask = diff >= 0
            if window:
                mask = mask & (diff < window)
            if doc_ids is not None:
                mask = mask & (doc_ids[:, None, lo:hi, None] == doc_ids[:, None, None, left:right])
        tiles.append(AttentionTile(lo, hi, left, right, mask))
    return tuple(tiles)


class CCANanoGPT(nn.Module):
    def __init__(self, cfg: CCANanoGPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = _resolve_dtype(cfg.dtype)
        self.rms_norm_eps = cfg.rms_norm_eps
        self.logit_softcap = float(cfg.logit_softcap)
        self.n_half = cfg.n_layer // 2

        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wte.weight = _normal_init(
            (cfg.vocab_size, cfg.d_model), 0.02, self.compute_dtype
        )

        self.engram = GatedEngramMemory(cfg, dtype=self.compute_dtype)

        # Alternating SWA (even layers) + Global Causal (odd layers); final layer is always Global.
        self.blocks = [
            SpeedrunBlock(
                cfg,
                is_swa=(cfg.swa_window > 0 and i % 2 == 0 and i != cfg.n_layer - 1),
                dtype=self.compute_dtype,
            )
            for i in range(cfg.n_layer)
        ]

        # Reinject the same gated memory at every depth without additional table reads.
        self.resid_lambdas = mx.linspace(1.15, 1.05, cfg.n_layer).astype(self.compute_dtype)
        self.x0_lambdas = mx.linspace(0.20, 0.05, cfg.n_layer).astype(self.compute_dtype)
        if cfg.unet_skip and self.n_half > 0:
            self.lambda_skip = mx.zeros((self.n_half,), dtype=self.compute_dtype)
        else:
            self.lambda_skip = None

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # A zero head cuts off all first-step gradients to the trunk and memory.
        self.lm_head.weight = _normal_init(
            (cfg.vocab_size, cfg.d_model), 0.001, self.compute_dtype
        )

    def __call__(
        self,
        token_ids: mx.array,
        scopes: mx.array | None = None,
        doc_ids: mx.array | None = None,
        *,
        logit_start: int = 0,
    ) -> mx.array:
        logits, _ = self._forward(token_ids, scopes, doc_ids, None, 0, logit_start)
        return logits

    def forward_with_cache(
        self,
        token_ids: mx.array,
        scopes: mx.array | None,
        caches: list[KVCacheLayer] | None = None,
        rope_offset: int | None = None,
        *,
        logit_start: int = 0,
    ) -> tuple[mx.array, list[KVCacheLayer]]:
        """Single-document prefill or chunked decode. The final layer is always global."""
        if caches is None:
            caches = self.init_empty_kv_cache(token_ids.shape[0])
        offset = caches[-1].k.shape[2] if rope_offset is None else rope_offset
        return self._forward(token_ids, scopes, None, caches, offset, logit_start)

    def _forward(self, token_ids, scopes, doc_ids, caches, rope_offset, logit_start):
        bsz, length = token_ids.shape
        past = caches[-1].k.shape[2] if caches is not None else 0
        w = self.cfg.swa_window
        global_tiles = _attention_tiles(length, past, 0, doc_ids)
        local_tiles = global_tiles if not w or past + length <= w else _attention_tiles(
            length, min(past, w), w, doc_ids
        )
        history = caches[0].history if caches is not None else None
        x = mx.fast.rms_norm(self.wte(token_ids.astype(mx.int32)), None, self.rms_norm_eps)
        x0, memory_value = self.engram(
            x, token_ids, scopes, doc_ids,
            None if history is None else history[:, 1:],
            None if history is None else history[:, :1],
        )
        x = x0
        skips, new_caches = [], []
        for idx, block in enumerate(self.blocks):
            x = self.resid_lambdas[idx] * x + self.x0_lambdas[idx] * x0
            skip_j = idx - (self.cfg.n_layer - self.n_half)
            if self.lambda_skip is not None and skip_j >= 0:
                x = x + self.lambda_skip[skip_j] * skips.pop()
            x, updated = block(
                x, local_tiles if block.is_swa else global_tiles, memory_value,
                None if caches is None else caches[idx], rope_offset,
            )
            if updated is not None:
                new_caches.append(updated)
            if self.lambda_skip is not None and idx < self.n_half:
                skips.append(x)

        if new_caches and self.cfg.engram_mode != "none":
            if history is None:
                history = mx.zeros((bsz, 2), dtype=mx.uint32)
            history = mx.concatenate([history, token_ids.astype(mx.uint32) + _u32(1)], axis=1)
            new_caches[0] = new_caches[0]._replace(history=history[:, -2:])

        x = mx.fast.rms_norm(x[:, logit_start:], None, self.rms_norm_eps)
        logits = self.lm_head(x).astype(mx.float32)
        if self.logit_softcap > 0.0:
            logits = self.logit_softcap * mx.tanh(logits / self.logit_softcap)
        return logits, new_caches

    def init_empty_kv_cache(self, batch_size: int) -> list[KVCacheLayer]:
        head_dim = self.cfg.d_model // self.cfg.n_head
        empty_shape = (batch_size, self.cfg.n_kv_head, 0, head_dim)
        return [
            KVCacheLayer(
                k=mx.zeros(empty_shape, dtype=self.wte.weight.dtype),
                v=mx.zeros(empty_shape, dtype=self.wte.weight.dtype),
            )
            for _ in range(self.cfg.n_layer)
        ]

    def param_summary(self) -> dict[str, int]:
        counts = {
            "transformer": 0,
            "engram_tables": 0,
            "engram_proj": 0,
            "embed_head": 0,
        }
        total = 0
        for name, p in mutils.tree_flatten(self.parameters()):
            n = int(p.size)
            total += n
            counts[_param_summary_group(name)] += n
        return {
            "total": total,
            "active_non_table": total - counts["engram_tables"],
            **counts,
        }

    def estimate_train_flops_per_token(self, seq_len: int) -> float:
        """Nominal dense projection and causal pair FLOPs, before document cuts."""
        counts = self.param_summary()
        p_active = float(counts["transformer"] + counts["engram_proj"] + self.lm_head.weight.size)
        swa_layers = sum(1 for b in self.blocks if b.is_swa)
        glob_layers = self.cfg.n_layer - swa_layers
        # Average causal keys per token in a length-T sequence:
        avg_glob = 0.5 * (seq_len + 1)
        w = min(float(self.cfg.swa_window), float(seq_len))
        avg_swa = w - (w * (w - 1)) / (2.0 * float(seq_len))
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


def _param_summary_group(name: str) -> str:
    if name.startswith("blocks."):
        return "transformer"
    if name.startswith("engram."):
        return "engram_tables" if "table" in name else "engram_proj"
    return "embed_head"


def _classify_param(name: str, param: mx.array) -> str:
    if name.endswith(".value_gate.weight"):
        return "scalar"
    match _param_summary_group(name):
        case "transformer":
            return "muon" if param.ndim == 2 else "scalar"
        case "engram_tables":
            return "engram_table"
        case "engram_proj":
            return "engram"
        case _:
            if name.startswith("wte."):
                return "embed"
            if name.startswith("lm_head."):
                return "head"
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

        b1 = self.cfg.adam_beta1
        b2 = self.cfg.adam_beta2
        bc1 = 1.0 - (b1 ** t)
        bc2 = 1.0 - (b2 ** t)
        warmup = self.cfg.muon_momentum_warmup_steps
        frac = min(1.0, (t - 1) / warmup) if warmup > 0 else 1.0
        muon_beta = (1.0 - frac) * self.cfg.muon_momentum_start + frac * self.cfg.muon_momentum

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
                buf = muon_beta * self.muon_buf[name] + (1.0 - muon_beta) * g
                self.muon_buf[name] = buf
                nesterov_g = (1.0 - muon_beta) * g + muon_beta * buf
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

        model.update(mutils.tree_unflatten(updated))
        if chunk_eval:
            mx.eval(grad_norm, *chunk_eval)
        else:
            mx.eval(grad_norm)
        return lr_mult, float(grad_norm.item())


# ---------------------------------------------------------------------------
# Checkpoint Save / Load (Safetensors + JSON Config Sidecar)
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    model: CCANanoGPT,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    weights_path = path.with_suffix(".safetensors")
    meta_path = path.with_suffix(".json")
    flat = dict(mutils.tree_flatten(model.parameters()))
    with atomic_path_publication(weights_path) as pending:
        mx.save_safetensors(str(pending), flat)
    payload = {
        "model_config": model.cfg._asdict(),
        "extra": extra_meta or {},
    }
    write_json_atomic(meta_path, payload, indent=2)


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
    with the same tie ordering. Cached/full numerical drift is measured at replay.
    """
    if temperature <= 0.0 or not 0.0 < top_p <= 1.0:
        raise ValueError("Sampling requires positive temperature and top_p in (0, 1]")
    scaled = logits.astype(mx.float32) / float(temperature)
    log_probs = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    if top_p >= 1.0:
        return log_probs

    probs = mx.exp(mx.stop_gradient(log_probs))
    order = mx.argsort(-probs, axis=-1)
    sorted_probs = mx.take_along_axis(probs, order, axis=-1)
    cum_probs = mx.cumsum(sorted_probs, axis=-1)
    keep_sorted = (cum_probs - sorted_probs) < top_p
    inv_order = mx.argsort(order, axis=-1)
    in_nucleus = mx.stop_gradient(mx.take_along_axis(keep_sorted, inv_order, axis=-1))
    masked_logits = mx.where(in_nucleus, scaled, mx.array(-math.inf, dtype=mx.float32))
    return masked_logits - mx.logsumexp(masked_logits, axis=-1, keepdims=True)


def _sample_top_p_token(
    logits_1d: mx.array,
    temperature: float,
    top_p: float,
) -> tuple[int, float]:
    """Unconstrained temperature + nucleus top-p sampling over the FULL vocabulary."""
    log_probs = nucleus_log_probs(logits_1d, temperature=temperature, top_p=top_p)
    tok = mx.random.categorical(log_probs)
    result = mx.stack([tok.astype(mx.float32), log_probs[tok]]).tolist()
    return int(result[0]), float(result[1])


def sample_unconstrained(
    model: CCANanoGPT,
    prompt_ids: list[int],
    prompt_scopes: list[int],
    max_new_tokens: int,
    temperature: float = 0.9,
    top_p: float = 0.95,
    scope_stepper: Callable[[int], int] | None = None,
    *,
    prefill: tuple[mx.array, list[KVCacheLayer]] | None = None,
) -> RolloutSample:
    """Generate a genuine unconstrained autoregressive continuation using KV caching.

    - NO constrained grammar sampler or mask is ever applied.
    - Tracks exact lag-disambiguated (prev1, prev2) and causal `pre_action_scope_t`
      for Dual/Dual-Mixed Engram parity with full-sequence replay.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if len(prompt_ids) != len(prompt_scopes) or len(prompt_ids) + max_new_tokens > model.cfg.max_seq_len:
        raise ValueError("Sample and scope tracker must use the same in-context prompt")
    if model.cfg.engram_mode in ("dual", "dual_mixed") and scope_stepper is None:
        raise ValueError("Enclosure memory requires a live pre-action scope tracker")

    if prefill is None:
        prefill = model.forward_with_cache(
            mx.array([prompt_ids], dtype=mx.uint16),
            mx.array([prompt_scopes], dtype=mx.uint16),
            logit_start=-1,
        )
    logits, caches = prefill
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
        step_logits, caches = model.forward_with_cache(step_ids, step_sc, caches)
        next_logits = step_logits[0, 0, :]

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
