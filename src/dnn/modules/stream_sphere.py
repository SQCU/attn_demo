"""Post-update unit projection of logical vectors in a tensor-parallel model."""
from __future__ import annotations

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def weight_geometry(runtime):
    kind = runtime.config["training"]["weight_normalization"]
    return {"unit_rows_after_update":WeightSphere}[kind](runtime.model)


class WeightSphere:
    """Rows of linear maps and embeddings, columns of depthwise time taps.

    Reassemble the sequence-sharded Adam result before computing any norm.
    The remaining feature split is along the vector only for row-parallel
    maps. Separate codebook lookups and attention heads have separate rows.
    """
    def __init__(self, model):
        self.model = model
        self.features = model.fabric
        self.scale = {f"blocks.{i}.ff.{name}.weight":block.ff[name].scale
                      for i,block in enumerate(model.blocks) for name in ("gate","up","down")}
        self.errors = []

    def project(self, key, p, dtype):
        if p.ndim==1:  # RMSNorm's trainable per-coordinate gains.
            return p,p.astype(dtype)
        axis = 0 if key.endswith(".memory.taps") else -1
        split = key.endswith((".attn.out",".ff.down.weight",".ff.second",".memory.projection"))
        def length2(v):
            return mx.sum(v*v,axis=axis,keepdims=True)
        squares = length2(p)
        if split:
            squares = self.features.combine(squares)
        unit = p*mx.rsqrt(squares)
        scale = self.scale.get(key,1.)
        storage = (unit/scale).astype(dtype)
        rounded = storage.astype(mx.float32)*scale
        norms2 = mx.stack([length2(unit).reshape(-1),length2(rounded).reshape(-1)])
        if split:
            norms2 = self.features.combine(norms2)
        error = mx.max(mx.abs(mx.sqrt(norms2)-1),axis=1)
        mx.eval(unit,storage,error)
        self.errors.append(error)
        return unit,storage

    def measure(self, grid):
        peak = mx.max(mx.stack(self.errors),axis=0)
        fp32,storage = map(max,zip(*grid.ranks(peak.tolist())))
        self.errors.clear()
        return dict(max_master_norm_error=fp32,max_storage_norm_error=storage,**self.refresh(grid))

    def refresh(self, grid):
        maxima = []
        for block in self.model.blocks:
            for name in ("gate","up","down"):
                maxima.append(block.ff[name].refresh(self.features if name=="down" else None))
        peak = mx.max(mx.stack(maxima),axis=0)
        raw,corrected = map(max,zip(*grid.ranks(peak.tolist())))
        return dict(max_raw_nvfp4_norm_error=raw,max_corrected_nvfp4_norm_error=corrected)

    def initialize(self, grid, remember=None):
        params = []
        for k,w in tree_flatten(self.model.trainable_parameters()):
            p,stored = self.project(k,w.astype(mx.float32),w.dtype)
            if remember is not None:
                remember(k,p)
            params.append((k,stored))
        self.model.update(tree_unflatten(params))
        return self.measure(grid)
