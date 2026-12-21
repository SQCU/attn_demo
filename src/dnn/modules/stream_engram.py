"""Matched inactive capacity and prefix-derived, tensor-sharded Engram lookups."""
from __future__ import annotations

from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn

from .ordered_lookup import lookup

HEADS = {
    "serial": ("S2","S3")*6,
    "closure": ("E2","E3")*6,
    "additive": ("S2","S3","E2","E3")*3,
    "mixed": ("S2","S3","E2","E3","M3","M3")*2,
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


def configured_allocation(cfg):
    """The shared-width model can carry lookup memory without retired experts."""
    kind = cfg["allocation"]
    if cfg["top_k"] or kind == "dense_active":
        return allocate(cfg,kind,0 if kind == "dense_active" else cfg["memory_percent"])
    slots = cfg["memory_slots"]
    reads = cfg["memory_head_dim"]*len(HEADS[kind])*len(cfg["engram_layers"])
    n = cfg["layers"]
    return Allocation(kind,0,(cfg["shared_width"],)*n,(0,)*n,slots,0,(slots-1)*reads,reads)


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


def _mix(xs, salt, slots):
    value = mx.array(salt*0x9e3779b1 & 0xffffffff,dtype=mx.uint32)
    for j,x in enumerate(xs):
        value = value ^ (x*mx.array(1000003+4096*salt+30*j,dtype=mx.uint32))
        value = value*mx.array(16777619,dtype=mx.uint32)
    value = (value ^ (value >> 16))*mx.array(0x7feb352d,dtype=mx.uint32)
    value = (value ^ (value >> 15))*mx.array(0x846ca68b,dtype=mx.uint32)
    return (value ^ (value >> 16))%slots


def addresses(ids, position, binding, vocab, arm, layers, fabric, history=None):
    """One address per local lane and token, computed only for this pack."""
    if not arm.slots:
        return ()
    def lag(distance):
        seq = ids if history is None else mx.concatenate([history,ids])
        return mx.where(position >= distance,mx.roll(seq,distance)[-ids.size:],vocab)
    one,two = lag(1),lag(2)
    parent,role = binding[:,0],binding[:,1]
    heads = HEADS[arm.kind]
    operands = dict(S2=(one,ids),S3=(two,one,ids),E2=(parent,role),
                    E3=(parent,role,ids),M3=(parent,one,ids))
    lanes = range(fabric.rank,len(heads),fabric.size)
    return tuple(mx.stack([_mix(operands[heads[i]],1+l*len(heads)+i,arm.slots)
                           +j*arm.slots for j,i in enumerate(lanes)],axis=-1) for l in layers)


def matrix(fan_in, shape):
    z = fan_in**-0.5
    return mx.random.uniform(-z,z,shape,dtype=mx.bfloat16)


def project(x, w):
    return (x.astype(mx.bfloat16)@w.astype(mx.bfloat16).T).astype(mx.float32)


class ConditionalMemory(nn.Module):
    def __init__(self, cfg, arm, fabric, seed):
        super().__init__()
        self.fabric = fabric
        h,d = cfg["hidden_dim"],cfg["memory_head_dim"]
        total = len(HEADS[arm.kind])
        n = exact(total,fabric.size)
        mx.random.seed(seed+65537*fabric.rank)
        self.rows = mx.random.normal((n*arm.slots,d))*0.02
        self.projection = matrix(total*d,(2*h,n*d))
        mx.random.seed(seed+1)
        self.query_norm = nn.RMSNorm(h)
        self.key_norm = nn.RMSNorm(h)
        self.conv_norm = nn.RMSNorm(h)
        self.taps = mx.random.normal((4,h))*0.02
        self.row_gain,self.tap_gain = cfg["memory_gains"]

    def __call__(self, x, indices, position, cache=None):
        # Enforce the same collective order even for different local hashes.
        e = lookup(self.rows,indices).reshape(x.shape[0],-1)
        part = project(e*self.row_gain,self.projection)
        part, = mx.depends([part],[x])
        k,value = mx.split(self.fabric.combine(part),2,-1)
        similarity = mx.sum(self.query_norm(x)*self.key_norm(k),axis=-1,keepdims=True)
        weight = mx.sigmoid(similarity*x.shape[-1]**-0.5)
        v = weight*value
        y = self.conv_norm(v)
        z = y*self.taps[0]
        if cache is not None:
            if "taps" in cache:
                y = mx.concatenate([cache["taps"],y])
            cache["taps"] = y[-9:]
        for i in range(1,4):
            distance = 3*i
            if distance < y.shape[0]:
                past = mx.pad(y[:-distance],((distance,0),(0,0)))
                z = z+mx.where(position[:,None]>=distance,past[-x.shape[0]:],0)*self.taps[i]
        return x+v+nn.silu(z*self.tap_gain),mx.mean(weight)
