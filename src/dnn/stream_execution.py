"""Runtime, sampling and synchronized cost measurements for one MLX model."""
from __future__ import annotations

import math
from pathlib import Path
import resource
from statistics import median
import time
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import torch

from codec.repository_paths import repository_revision
from src.data.dataset_service import cpu_tensor_byte_view, dataset_client_metrics
from src.data.enclosure_documents import Corpus, Span
from src.data.header import LIVE_VOCABULARY
from src.dnn.modules.stream_engram import configured_allocation
from src.dnn.modules.packed_stream_transformer import StreamGPT
from src.dnn.modules.tensor_fabric import TensorGrid
from src.dnn.modules.stream_sphere import weight_geometry


class Inputs(NamedTuple):
    ids: mx.array
    stops: list
    position: mx.array
    binding: mx.array


class Batch(NamedTuple):
    inputs: Inputs
    target: mx.array
    scoring: mx.array


def present(pack):
    view = cpu_tensor_byte_view(pack.values)
    data = mx.array(view.view.cast("H"),dtype=mx.uint32).reshape(-1,8)
    pos = mx.array(cpu_tensor_byte_view(pack.position).view.cast("i"),dtype=mx.int32)
    stops = pack.documents.document_offsets.tolist()[1:-1]
    return Batch(Inputs(data[:,0],stops,pos,data[:,2:4]),data[:,1],data[:,4:])


def memory():
    return dict(rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                mlx_peak=mx.get_peak_memory(),mlx_active=mx.get_active_memory(),cache=mx.get_cache_memory())


def synchronize(grid, key, run, repetitions, warmups, flops=0):
    for _ in range(warmups):
        mx.eval(run())
    times = []
    for _ in range(repetitions):
        grid.barrier()
        start = time.perf_counter_ns()
        y = run()
        mx.eval(y)
        elapsed = time.perf_counter_ns()-start
        times.append(elapsed*1e-9)
        del y
    ranks = grid.ranks(times)
    spans = list(map(max,zip(*ranks)))
    seconds = median(spans)
    result = dict(seconds=seconds,slowest=spans,rank_seconds=ranks,flops=flops,
                  aggregate_tflops=flops*1e-12/seconds)
    if not grid.rank:
        print(f"{key:22} {seconds*1000:8.3f} ms {result['aggregate_tflops']:7.2f} TFLOP/s",flush=True)
    return result


class Execution:
    def __init__(self, configuration, links, rank, descriptor):
        self.config = configuration
        setup = configuration["fabric"]
        torch.set_num_threads(1)
        mx.set_cache_limit(setup["cache_mib"]<<20)
        mx.set_memory_limit(setup["memory_mib"]<<20)
        self.grid = TensorGrid(links,setup,rank)
        self.corpus = Corpus(descriptor,configuration)
        source = configuration["corpus"]
        if self.corpus.digest != source["digest"]:
            raise ValueError("the configured dataset digest differs from the replica")
        self.train,self.held = [],[]
        for d in self.corpus.select(source["view"],["train"]):
            hold = d.episode%source["holdout_modulus"] == source["holdout_remainder"]
            (self.held if hold else self.train).append(d)
        cfg = configuration["model"]
        self.seed = configuration["training"]["seeds"][0]
        self.arm = configured_allocation(cfg)
        self.model = StreamGPT(cfg,self.arm,LIVE_VOCABULARY,self.seed,self.grid.features)
        self.biases = [mx.zeros((e,)) for e in self.arm.experts]
        mx.eval(self.model.parameters(),self.biases)
        self.inventory = self.model.inventory()
        self.code = repository_revision()
        if not rank:
            print("model",self.inventory,"memory",memory(),flush=True)

    def read(self, spans):
        return present(self.corpus.pack(spans))

    def restore(self, checkpoint):
        """The first sequence owns one checkpoint file per feature rank."""
        grid = self.grid
        path = checkpoint/f"feature-{grid.features.rank}.safetensors"
        source = mx.load(str(path)) if grid.sequence==0 else {}
        updated = []
        for key,local in tree_flatten(self.model.trainable_parameters()):
            part = source.pop(key) if grid.sequence==0 else mx.zeros_like(local)
            value = grid.replicas.combine(part).astype(local.dtype)
            mx.eval(value)
            updated.append((key,value))
        self.model.update(tree_unflatten(updated))
        return weight_geometry(self).refresh(grid)

    def observations(self, lengths):
        group = self.grid.sequence
        windows = []
        for j,n in enumerate(lengths):
            d = self.held[(group+j*self.grid.sequences)%len(self.held)]
            start = (d.end_i,d.query,d.end_m-n,0)[j%4]
            windows.append(Span(d,min(start,d.ids-n),n))
        return windows

    def receipt(self):
        return dict(code=self.code,rank=self.grid.rank,sequence=self.grid.sequence,
                    feature=self.grid.features.rank,traffic=self.grid.traffic(),
                    inventory=self.inventory,source=self.corpus.digest,memory=memory(),
                    data_metrics=dataset_client_metrics(self.corpus.client))


def product_work(cfg, arm, spans, partitions):
    """Useful dot products, including causal pairs. Count one FMA as two.

    Exclude reductions, hash arithmetic, nonlinearities and repeated copies
    of the same output classifier on feature ranks.
    """
    width = cfg["hidden_dim"]
    d = cfg["head_dim"]*cfg["heads"]
    tokens = sum(spans)
    pairs = 0
    for n in spans:
        k = min(n,cfg["window"])
        pairs += k*(k+1)//2+(n-k)*k
    weights = 4*width*d*cfg["layers"] + LIVE_VOCABULARY*width
    weights += width*(3*sum(arm.shared)+sum(arm.experts))
    weights += 3*width*cfg["expert_width"]*cfg["top_k"]*sum(e>0 for e in arm.experts)
    weights += 2*width*arm.active_rows
    return partitions*(2*tokens*weights+4*d*cfg["layers"]*pairs)


def profile(runtime, out, checkpoint=None):
    """Trace the first FFN on its own real post-attention residual stream."""
    from src.artifact_publication import write_json_atomic
    model,grid = runtime.model,runtime.grid
    initial = weight_geometry(runtime).initialize(grid) if checkpoint is None else runtime.restore(checkpoint)
    cfg,ev = runtime.config["model"],runtime.config["evaluation"]
    block = model.blocks[0]
    ff = block.ff
    measured = {}
    def record(key,run,work):
        measured[key] = synchronize(grid,key,run,ev["repetitions"],ev["warmups"],work)

    m = runtime.config["training"]["rows_per_partition"]
    for n in ev["module_rows"]:
        lengths = [m]*(n//m)+([n%m] if n%m else [])
        batch = runtime.read(runtime.observations(lengths))
        ids,stops,pos,binding = batch.inputs
        embedded,rows = model.embed(ids,pos,binding)
        residual,gate = block.attend(embedded,stops,pos,rows)
        x = block.mlp_norm(residual)
        z = x.astype(mx.bfloat16)
        mx.eval(x,z,gate)
        flops = 2*grid.sequences*n*cfg["hidden_dim"]*runtime.arm.shared[0]
        record(f"gate_{n}",lambda:ff.gate(z),flops)
        if n == m:
            record("up",lambda:ff.up(z),flops)
            v = nn.silu(ff.gate(z))*ff.up(z)
            mx.eval(v)
            record("down",lambda:ff.down(v),flops)
            del v
            record("local_swiglu",lambda:ff.local(z),3*flops)
            record("feature_sum",lambda:grid.features.combine(x),0)
            record("ffn",lambda:ff(x,runtime.biases[0])[0],3*flops)
            other = runtime.read(runtime.observations(ev["spans"][-1]))
            b = other.inputs
            h,indices = model.embed(b.ids,b.position,b.binding)
            y = block.mlp_norm(block.attend(h,b.stops,b.position,indices)[0])
            mx.eval(y)
            def serial():
                a = ff(x,runtime.biases[0])[0]
                mx.eval(a)
                return a,ff(y,runtime.biases[0])[0]
            record("serial_pair",serial,6*flops)
            record("queued_pair",lambda:ff.covers((x,y),runtime.biases[0]),6*flops)
            del h,indices,y,b,other
            record("sequence_gradient_sum",lambda:grid.replicas.combine(x),0)
        if n == ev["wide_rows"]:
            record(f"local_swiglu_{n}",lambda:ff.local(z),3*flops)
            record(f"ffn_{n}",lambda:ff(x,runtime.biases[0])[0],3*flops)
        del x,z,residual,gate,rows,embedded,batch
    for lengths in ev["spans"]:
        spans = runtime.observations(lengths)
        batch = runtime.read(spans)
        mx.eval(batch.inputs.ids,batch.inputs.position,batch.inputs.binding,batch.target)
        work = product_work(cfg,runtime.arm,lengths,grid.sequences)
        label = f"forward_{len(lengths)}"
        record(label,lambda:model(*batch.inputs,runtime.biases),work)
        logits,_,gates = model(*batch.inputs,runtime.biases)
        loss = mx.logsumexp(logits,axis=-1)-mx.take_along_axis(logits,batch.target[:,None],axis=1)[:,0]
        bits = loss.mean()/math.log(2.)
        mx.eval(bits,gates)
        measured[label].update(spans=lengths,rank_bits=grid.ranks([float(bits),*map(float,gates)]))
        del logits,loss,gates
    result = runtime.receipt()
    if grid.rank==0:
        result.update(timings=measured,config=runtime.config,sphere=initial,
                      checkpoint=checkpoint.name if checkpoint else None)
    write_json_atomic(Path(out)/f"profile-{grid.rank}.json",result)
