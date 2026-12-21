"""Ragged causal GPT and a fixed-active-budget sparse allocation on MLX.

The memory block uses the single-stream gate and dilated depthwise filter
of chirplet_engram.py. Only the row addresses depend on the chosen
neighborhood. No per-modality neural modules or target-specific heads.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

HEADS = {
    "serial":   ("S2", "S2", "S2", "S2", "S3", "S3", "S3", "S3"),
    "closure":  ("E2", "E2", "E2", "E2", "E3", "E3", "E3", "E3"),
    "additive": ("S2", "S2", "E2", "E2", "S3", "S3", "E3", "E3"),
    "mixed":    ("S2", "S2", "E2", "E2", "S3", "M3", "M3", "E3"),
}


class Allocation(NamedTuple):
    kind: str
    percent: float
    shared: tuple[int, ...]
    experts: tuple[int, ...]
    slots: int
    inactive_experts: int
    inactive_rows: int
    active_rows: int


def exact(n, d):
    count, residual = divmod(n, d)
    if residual:
        raise ValueError(f"nonintegral allocation of {n} over {d}")
    return int(count)


def distribute(total, layers):
    return tuple((i+1)*total//layers - i*total//layers for i in range(layers))


def allocate(cfg, kind, percent):
    """Count per-token reads, router, projection, RMS and convolution costs.

    Width-h projections with no bias. One active expert contributes 3hw.
    Removing one expert also removes h *active* router weights. Trade those
    against shared SwiGLU widths. The inactive pool excludes each read row.
    """
    h, layers = cfg["hidden_dim"], cfg["layers"]
    k, w = cfg["top_k"], cfg["expert_width"]
    e = k+cfg["inactive_experts"]
    all_idle = layers*(e-k)
    active = layers * (3*(cfg["shared_width"]+k*w)+e)
    if kind in ("dense_active", "dense_total"):
        width = exact(active, 3) + (all_idle*w if kind == "dense_total" else 0)
        return Allocation(kind, 0, distribute(width, layers), (0,)*layers, 0, 0, 0, 0)
    if kind == "moe":
        return Allocation(kind, 0, (cfg["shared_width"],)*layers, (e,)*layers,
                          0, all_idle*3*h*w, 0, 0)
    if not 0 < percent <= 100:
        raise ValueError("memory allocation must be in (0, 100]")
    displaced = exact(all_idle*percent, 100)
    experts = distribute(layers*e-displaced, layers)
    taps = len(cfg["engram_layers"])
    r = cfg["memory_head_dim"]*len(HEADS[kind])
    # Two r -> h projections, three normalizers, four channelwise taps, r reads.
    memory_active = taps*(2*r*h+7*h+r)
    shared = exact(h*(active-sum(experts)-layers*3*k*w)-memory_active, 3*h)
    inactive_rows = displaced*3*h*w
    n = 1 + exact(inactive_rows, taps*r)
    return Allocation(kind, percent, distribute(shared, layers), experts, n,
                      (all_idle-displaced)*3*h*w, inactive_rows, taps*r)


def row_operands(ids, position, parent, role, sentinel):
    """Only consumed IDs and the next public question are admissible here."""
    z = np.asarray(ids, np.uint32)
    lag = []
    for i in (1, 2):
        previous = np.roll(z, i)
        previous[position < i] = sentinel
        lag.append(previous)
    one, two = lag
    return {
        "S2": (one, z), "S3": (two, one, z),
        "E2": (parent, role), "E3": (parent, role, z),
        "M3": (parent, one, z),
    }


def hash_rows(operands, heads, slots, layer):
    """Independent deterministic integer hashes, disjoint row ranges.

    Use a tagged order, position salts, and a uint32 finalizer before
    reduction. The same function operates on a single generated prefix.
    """
    output = np.empty((len(operands["S2"][0]), len(heads)), np.uint32)
    for lane, name in enumerate(heads):
        salt = 1+layer*len(heads)+lane
        value = np.full(len(output), (salt*0x9e3779b1) & 0xffffffff, np.uint32)
        for j, x in enumerate(operands[name]):
            value ^= np.asarray(x, np.uint32) * np.uint32(1000003+4096*salt+30*j)
            value *= np.uint32(16777619)
        value ^= value >> 16
        value *= np.uint32(0x7feb352d)
        value ^= value >> 15
        value *= np.uint32(0x846ca68b)
        value ^= value >> 16
        output[:, lane] = value % slots + lane*slots
    return output


def addresses(ids, position, binding, vocab, arm, layers):
    if not arm.slots:
        return ()
    operands = row_operands(ids, position, binding[:, 0], binding[:, 1], vocab)
    return tuple(hash_rows(operands, HEADS[arm.kind], arm.slots, l) for l in layers)


def linear(fan_in, fan_out):
    return nn.Linear(fan_in, fan_out, bias=False)


class ConditionalMemory(nn.Module):
    def __init__(self, cfg, arm):
        super().__init__()
        h, d = cfg["hidden_dim"], cfg["memory_head_dim"]
        heads = len(HEADS[arm.kind])
        self.rows = mx.random.normal((heads*arm.slots, d))*0.02
        self.key = linear(heads*d, h)
        self.value = linear(heads*d, h)
        self.query_norm = nn.RMSNorm(h)
        self.key_norm = nn.RMSNorm(h)
        self.conv_norm = nn.RMSNorm(h)
        self.taps = mx.random.normal((4, h))*0.02

    def __call__(self, x, indices, position, cache=None):
        # Each projection is the sum of the column blocks belonging to its
        # serial, closure and (optionally) mixed lookups, with one common gate.
        e = self.rows[indices].reshape(x.shape[0], -1)
        similarity = mx.sum(self.query_norm(x)*self.key_norm(self.key(e)), axis=-1, keepdims=True)
        weight = mx.sigmoid(similarity * x.shape[-1]**-0.5)
        v = weight*self.value(e)
        y = self.conv_norm(v)
        z = y*self.taps[0]
        if cache is not None:
            if "taps" in cache:
                y = mx.concatenate([cache["taps"], y])
            cache["taps"] = y[-9:]
        for i in range(1, 4):
            distance = 3*i
            if distance < y.shape[0]:
                past = mx.pad(y[:-distance], ((distance, 0), (0, 0)))
                z = z + mx.where(position[:, None] >= distance, past[-x.shape[0]:], 0)*self.taps[i]
        return x + v + nn.silu(z), mx.mean(weight)


class FeedForward(nn.Module):
    def __init__(self, cfg, arm, layer):
        super().__init__()
        h, s = cfg["hidden_dim"], arm.shared[layer]
        e, w = arm.experts[layer], cfg["expert_width"]
        self.up = linear(h, 2*s)
        self.down = linear(s, h)
        self.k = cfg["top_k"]
        self.e = e
        if e:
            self.router = linear(h, e)
            self.first = mx.random.uniform(-h**-0.5, h**-0.5, (e, 2*w, h))
            self.second = mx.random.uniform(-w**-0.5, w**-0.5, (e, h, w))

    def __call__(self, x, bias):
        a, b = mx.split(self.up(x), 2, -1)
        shared = self.down(nn.silu(a)*b)
        if not self.e:
            return shared, None
        affinity = mx.sigmoid(self.router(x))
        indices = mx.stop_gradient(mx.argpartition(-(affinity + bias), self.k-1, axis=-1)[:, :self.k])
        weight = mx.take_along_axis(affinity, indices, axis=-1)
        weight = weight / weight.sum(axis=-1, keepdims=True)
        # Sort token-expert pairs, gather only the selected experts. Retain
        # the sorted routing permutation for the inverse reduction.
        flat = indices.flatten()
        order = mx.argsort(flat)
        sorted_ids = flat[order]
        inp = x[order//self.k][:, None, :]
        def grouped(y, w):
            return mx.gather_mm(y, w.swapaxes(-1, -2), rhs_indices=sorted_ids, sorted_indices=True)
        u, v = mx.split(grouped(inp, self.first), 2, -1)
        y = grouped(nn.silu(u)*v, self.second)
        undo = mx.put_along_axis(mx.zeros_like(order), order, mx.arange(order.size, dtype=order.dtype), 0)
        routed = y[undo].reshape(x.shape[0], self.k, -1)
        load = mx.zeros((self.e,)).at[flat].add(mx.ones((flat.size,)))
        return shared + (routed*weight[..., None]).sum(axis=1), load


class Block(nn.Module):
    def __init__(self, cfg, arm, layer, seed):
        super().__init__()
        h = cfg["hidden_dim"]
        self.heads = cfg["heads"]
        self.window = cfg["window"]
        self.norm = nn.RMSNorm(h)
        self.query = nn.RMSNorm(h//self.heads)
        self.key = nn.RMSNorm(h//self.heads)
        self.qkv = linear(h, h*3)
        self.out = linear(h, h)
        self.mlp_norm = nn.RMSNorm(h)
        mx.random.seed(seed+1)
        self.ff = FeedForward(cfg, arm, layer)
        if arm.slots and layer in cfg["engram_layers"]:
            mx.random.seed(seed+2)
            self.memory = ConditionalMemory(cfg, arm)
            self.bank = cfg["engram_layers"].index(layer)
        else:
            self.bank = -1

    def attention(self, x, stops, cache):
        t, h = x.shape
        d = h//self.heads
        q, k, v = self.qkv(self.norm(x)).reshape(t, 3, self.heads, d).transpose(1, 2, 0, 3)
        # A common RoPE phase shift cancels within each document. There is
        # no T x T block mask and no padded residual or FFN computation.
        qk = mx.stack([self.query(q), self.key(k)])
        offset = 0 if cache is None else cache.get("position", 0)
        qk = mx.fast.rope(qk, d, traditional=False, base=10000., scale=1., offset=offset)
        if cache is not None:
            kv = mx.concatenate([qk[1:2], v[None]], axis=0)
            if "kv" in cache:
                kv = mx.concatenate([cache["kv"], kv], axis=2)
            cache["kv"] = kv[:, :, -(self.window-1):]
            cache["position"] = offset+t
            limit = self.window if kv.shape[2] > self.window else -1
            local = mx.fast.scaled_dot_product_attention(
                qk[:1], kv[:1], kv[1:], scale=d**-0.5, mask="causal", window_size=limit)
            return self.out(local[0].transpose(1, 0, 2).reshape(t, h))
        pack = mx.concatenate([qk, v[None]], axis=0)
        local = mx.split(pack, stops, axis=2) if stops else [pack]
        parts = []
        for doc in local:
            window = self.window if doc.shape[2] > self.window else -1
            parts.append(mx.fast.scaled_dot_product_attention(
                doc[0:1], doc[1:2], doc[2:3], scale=d**-0.5, mask="causal", window_size=window))
        return self.out(mx.concatenate(parts, axis=2)[0].transpose(1, 0, 2).reshape(t, h))

    def __call__(self, x, stops, position, rows, bias, cache=None):
        gate = None
        if self.bank >= 0:
            x, gate = self.memory(x, rows[self.bank], position, cache)
        x = x + self.attention(x, stops, cache)
        update, count = self.ff(self.mlp_norm(x), bias)
        return x + update, count, gate


class StreamGPT(nn.Module):
    """One shared decoder, complete-document causal attention, untied head."""
    def __init__(self, cfg, arm, vocab, seed):
        super().__init__()
        h = cfg["hidden_dim"]
        mx.random.seed(seed)
        self.token = nn.Embedding(vocab, h)
        self.token.weight = mx.random.normal((vocab, h))*0.02
        self.head = linear(h, vocab)
        self.final_norm = nn.RMSNorm(h)
        blocks = []
        for i in range(cfg["layers"]):
            layer_seed = seed+32*(i+1)
            mx.random.seed(layer_seed)
            blocks.append(Block(cfg, arm, i, layer_seed))
        self.blocks = blocks

    def __call__(self, ids, stops, position, rows, biases, cache=None):
        x = self.token(ids)
        loads, gates = [], []
        if cache is not None and stops:
            raise ValueError("a continuation cache belongs to one document")
        for i, (b, bias) in enumerate(zip(self.blocks, biases, strict=True)):
            state = None if cache is None else cache[i]
            x, load, gate = b(x, stops, position, rows, bias, state)
            if load is not None:
                loads.append(load)
            if gate is not None:
                gates.append(gate)
        return self.head(self.final_norm(x)), loads, gates

    def inventory(self, arm):
        sizes = {k: v.size for k, v in tree_flatten(self.trainable_parameters())}
        vocabulary = sizes["token.weight"]+sizes["head.weight"]
        total = sum(sizes.values())-vocabulary
        tables = sum(n for k, n in sizes.items() if k.endswith(".rows"))
        experts = sum(n for k, n in sizes.items() if k.endswith((".first", ".second")))
        return dict(total=total, vocabulary=vocabulary, tables=tables, experts=experts,
                    active=total-arm.inactive_experts-tables+arm.active_rows,
                    measured_inactive_rows=tables-arm.active_rows)
