"""Sequence-sharded FP32 master weights and moments for a feature shard."""
from __future__ import annotations

import math

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from .packed_stream_transformer import partitioned


@mx.compile
def _adam(p, m, v, g, clip, rate, b1, b2, c1, c2, decay):
    g = g*clip
    m = b1*m+(1-b1)*g
    v = b2*v+(1-b2)*g*g
    change = (m*c1)/(mx.sqrt(v*c2)+1e-8)+decay*p
    return p-rate*change,m,v


def _bucket(path):
    if ".memory." in path:
        return "tables" if path.endswith(".rows") else "memory"
    if ".ff." in path:
        return "ffn"
    if ".attn." in path:
        return "attention"
    return "other"


class ShardAdam:
    """Reduce the two local covers once, directly into optimizer ownership.

    Each of three sequence partitions holds a disjoint third of this feature
    rank's optimizer state. Accumulation, clipping and AdamW use the effective
    weight coordinates, including the fixed NVFP4 fan-in multiplier.
    """
    def __init__(self, runtime, output):
        self.cfg = runtime.config["training"]
        self.model,self.grid = runtime.model,runtime.grid
        self.parts = self.grid.sequences
        self.scale = {f"blocks.{i}.ff.{name}.weight":block.ff[name].scale
                      for i,block in enumerate(self.model.blocks) for name in ("gate","up","down")}
        self.path = output/"optimizer"
        self.path.mkdir(exist_ok=True)
        self.state = {}
        self.pending = {}
        self.buckets = ["tables","memory","ffn","attention","other"]

    def accept(self, path, summed):
        flat = summed.reshape(-1)
        pad = -flat.size%self.parts
        if pad:
            flat = mx.pad(flat,(0,pad))
        factor = self.parts*self.cfg["covers"]*self.scale.get(path,1.)
        shard = self.grid.replicas.scatter(flat)/factor
        mx.eval(shard)
        self.pending[path] = shard

    def _norms(self, terms):
        # A replicated weight has the same derivative on four feature ranks.
        # Every rank still owns its distinct interval along the sequence axis.
        grouped = {name:mx.array(0.) for name in self.buckets}
        for k,n in terms.items():
            if not self.grid.features.rank or partitioned(k):
                grouped[_bucket(k)] += n
        squares = self.grid.global_group.combine(mx.stack(list(grouped.values())))
        return {name:math.sqrt(x) for name,x in zip(grouped,squares.tolist())}

    def _read(self, step, path, local):
        if step == 1:
            return local,mx.zeros_like(local),mx.zeros_like(local)
        if self.cfg["optimizer_store"] == "safetensors":
            record = mx.load(str(self.path/(path+".safetensors")))
            return record["param"],record["mean"],record["variance"]
        return self.state.pop(path)

    def _write(self, path, values):
        if self.cfg["optimizer_store"] == "safetensors":
            target = self.path/(path+".safetensors")
            tmp = target.with_suffix(".next.safetensors")
            mx.save_safetensors(str(tmp),dict(zip(("param","mean","variance"),values)))
            tmp.replace(target)
        else:
            self.state[path] = values

    def step(self, step):
        cfg = self.cfg
        norms = self._norms({k:mx.sum(mx.square(x)) for k,x in self.pending.items()})
        norm = math.hypot(*norms.values())
        clip = 1. if cfg["clip_norm"] is None else min(1.,cfg["clip_norm"]/max(1e-12,norm))
        b1,b2 = cfg["betas"]
        c1,c2 = 1/(1-b1**step),1/(1-b2**step)
        warm = math.ceil(cfg["updates"]*cfg["warm_fraction"])
        fraction = max(0.,step-warm)/max(1,cfg["updates"]-warm)
        factor = min(1.,step/max(1,warm))*(1-(1-cfg["tail_factor"])*0.5*(1-math.cos(math.pi*fraction)))
        deltas,weights = {},{}
        size = 0
        for k,w in tree_flatten(self.model.trainable_parameters()):
            grad = self.pending.pop(k)
            a = self.grid.sequence*grad.size
            scale = self.scale.get(k,1.)
            local = w.reshape(-1)[a:a+grad.size].astype(mx.float32)*scale
            if local.size<grad.size:
                local = mx.pad(local,(0,grad.size-local.size))
            values = self._read(step,k,local)
            rate = factor*cfg["memory_lr" if k.endswith(".rows") else "lr"]
            decay = cfg["weight_decay"] if w.ndim>1 else 0.
            result = _adam(*values,grad,clip,rate,b1,b2,c1,c2,decay)
            new = (result[0]/scale).astype(w.dtype).astype(mx.float32)
            deltas[k] = mx.sum(mx.square(new*scale-local))
            flat = self.grid.replicas.gather(new)
            weights[k] = flat[:w.size].reshape(w.shape).astype(w.dtype)
            mx.eval(weights[k],deltas[k],result)
            self._write(k,result)
            size += sum(v.nbytes for v in result)
        self.model.update(tree_unflatten(list(weights.items())))
        steps = self._norms(deltas)
        return dict(gradient_l2=norm,gradient_by_group=norms,clip_multiplier=clip,
                    delta_l2=math.hypot(*steps.values()),delta_by_group=steps,
                    lr=cfg["lr"]*factor,memory_lr=cfg["memory_lr"]*factor,optimizer_bytes=size)
