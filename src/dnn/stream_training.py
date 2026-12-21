"""Next-ID learning and held-out scores on one 2D stream grid."""
from __future__ import annotations

import math
import hashlib
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from src.artifact_publication import write_json_atomic
from src.data.enclosure_documents import REGIONS, WindowSampler
from src.dnn.modules.stream_adam import ShardAdam
from src.dnn.modules.stream_engram import distribute
from src.dnn.stream_execution import memory, product_work


def _reverse(module, params, apply, inputs, cotangent):
    """Rematerialize a single stage and then detach its tracer parameters."""
    keys,leaves = zip(*tree_flatten(params))
    def run(*args):
        module.update(tree_unflatten(list(zip(keys,args))))
        return apply(*args[len(keys):])
    try:
        out,grads = mx.vjp(run,[*leaves,*inputs],[cotangent])
    finally:
        module.update(params)
    return out[0],dict(zip(keys,grads)),grads[len(keys):]


def _backward(runtime, optimizer, batches, tape, rows, step, cuts=None, observe=None):
    model = runtime.model
    dy = [[] for _ in batches]
    losses = []
    for i in reversed(range(-1,len(model.blocks)+1)):
        sums = {}
        for j,batch in enumerate(batches):
            # Fix stochastic rounding by update, feature, layer and cover.
            # Contents and sizes of later documents never advance this key.
            mx.random.seed(runtime.seed+7919*step+101*runtime.grid.features.rank+17*(i+1)+j)
            b = batch.inputs
            if i == len(model.blocks):
                def readout(x):
                    return nn.losses.cross_entropy(model.readout(x),batch.target)
                params = dict(head=model.head,final_norm=model.final_norm.parameters())
                grad = mx.full((b.ids.size,),1./runtime.config["training"]["rows_per_partition"])
                if cuts is not None:
                    grad = mx.where(mx.arange(b.ids.size)<cuts[j],grad,0)
                loss,update,dy[j] = _reverse(model,params,readout,[tape[j].pop()],grad)
                losses.append(loss)
                prefix = ""
            elif i >= 0:
                block = model.blocks[i]
                def layer(x):
                    return block(x,b.stops,b.position,rows[j],runtime.biases[i],None)[0]
                _,update,dy[j] = _reverse(block,block.trainable_parameters(),layer,
                                          [tape[j].pop()],dy[j][0])
                prefix = f"blocks.{i}."
            else:
                token = model.token
                _,update,dy[j] = _reverse(token,token.trainable_parameters(),
                                          lambda:token(b.ids),[],dy[j][0])
                prefix = "token."
            for k,v in update.items():
                key = prefix+k
                sums[key] = v.astype(mx.float32)+sums.get(key,0.)
            mx.eval(sums,dy[j],losses)
            if observe is not None and dy[j]:
                observe(i,j,dy[j][0])
            del update
        for k in list(sums):
            optimizer.accept(k,sums.pop(k))
    return losses


def _summary(batches, losses, grid):
    """Raw next-token scores with a breakdown by source region and ID role."""
    size = len(REGIONS)
    data = mx.zeros((2*size,2))
    for b,loss in zip(batches,losses,strict=True):
        region = b.scoring[:,2]+size*b.scoring[:,3]
        measure = mx.stack((mx.ones_like(loss),loss/math.log(2.)),axis=-1)
        data = data.at[region].add(measure)
    values = grid.replicas.combine(data).tolist()
    def score(rows):
        total = sum(n for n,_ in rows)
        bits = sum(v for _,v in rows)/total if total else None
        return dict(count=int(total),bits=bits,perplexity=2.**bits if total else None)
    return dict(**score(values),metadata=score(values[:size]),values=score(values[size:]),
                regions={r:score(values[i::size]) for i,r in enumerate(REGIONS)})


def _evaluate(runtime, batches):
    raw,conditional,gates = [],[],[]
    for b in batches:
        y,_,weights = runtime.model(*b.inputs,runtime.biases)
        loss = nn.losses.cross_entropy(y,b.target)
        # Legality is an auxiliary score. The training loss sees all IDs.
        first,count = b.scoring[:,:2].T
        offset = mx.arange(256,dtype=mx.uint32)[None,:]
        choices = first[:,None]+mx.minimum(offset,count[:,None]-1)
        allowed = mx.take_along_axis(y,choices,axis=1)
        normalizer = mx.logsumexp(mx.where(offset<count[:,None],allowed,-mx.inf),axis=1)
        local = normalizer-mx.take_along_axis(y,b.target[:,None],axis=1)[:,0]
        mx.eval(loss,local,weights)
        gates.append(mx.stack(weights))
        raw.append(loss)
        conditional.append(local)
    grid = runtime.grid
    report = _summary(batches,raw,grid)
    report["legal"] = _summary(batches,conditional,grid)
    report["rank_bits"] = grid.ranks([float(mx.mean(mx.concatenate(raw))/math.log(2.))])
    report["engram_gate"] = (grid.replicas.combine(mx.mean(mx.stack(gates),axis=0))/grid.sequences).tolist()
    return report


def windows(runtime, source, step):
    cfg,grid = runtime.config["training"],runtime.grid
    count = distribute(cfg["document_count"],grid.sequences)[grid.sequence]
    return [source.sample(runtime.seed+(step*cfg["covers"]+j)*grid.sequences+grid.sequence,
                          count,cfg["rows_per_partition"]) for j in range(cfg["covers"])]


def train(runtime, output: Path):
    grid = runtime.grid
    config = runtime.config
    cfg = config["training"]
    grid.barrier()
    started = time.perf_counter()
    mix = config["corpus"]["window_anchors"]
    training = WindowSampler(runtime.corpus,runtime.train,mix)
    held = WindowSampler(runtime.corpus,runtime.held,mix)
    optimizer = {"adamw":ShardAdam}[cfg["optimizer"]](runtime,output)
    validation = [runtime.read(spans) for spans in windows(runtime,held,0)]
    curve = []
    def report(step):
        metrics = _evaluate(runtime,validation)
        point = dict(step=step,held=metrics)
        if step in (0,cfg["updates"]):
            long_form = [runtime.read(runtime.observations(ns)) for ns in config["evaluation"]["spans"]]
            point["context"] = _evaluate(runtime,long_form)
        curve.append(point)
        if grid.rank==0:
            print(f"held {step} bits {metrics['bits']:.5f} legal {metrics['legal']['bits']:.5f}",
                  memory(),flush=True)
    report(0)
    times = []
    for step in range(1,cfg["updates"]+1):
        grid.barrier()
        start = time.perf_counter()
        spans = windows(runtime,training,step)
        work = sum(product_work(config["model"],runtime.arm,[s.length for s in cover],1)
                   for cover in spans)
        batches = [runtime.read(s) for s in spans]
        mx.eval([(b.inputs.ids,b.inputs.position,b.inputs.binding,b.target,b.scoring) for b in batches])
        read = time.perf_counter()
        tape,rows = runtime.model.checkpoints([b.inputs for b in batches],runtime.biases)
        mid = time.perf_counter()
        loss = _backward(runtime,optimizer,batches,tape,rows,step)
        end = time.perf_counter()
        update = optimizer.step(step)
        done = time.perf_counter()
        timings = grid.ranks([read-start,mid-read,end-mid,done-end,done-start,work*1e-12])
        elapsed = max(t[4] for t in timings)
        total = sum(t[5] for t in timings)/grid.features.size
        metrics = _summary(batches,loss,grid)
        costs = dict(step=step,train=metrics,seconds=elapsed,rank_seconds=timings,
                     ids_s=metrics["count"]/elapsed,useful_tflops=3*total/elapsed,
                     documents=cfg["document_count"]*cfg["covers"],**update)
        times.append(costs)
        if grid.rank==0:
            print(f"step {step} bits {metrics['bits']:.5f} norm {update['gradient_l2']:.6g}"
                  f" delta {update['delta_l2']:.6g} {elapsed:.3f}s",memory(),flush=True)
        if step%cfg["report_updates"]==0 or step==cfg["updates"]:
            report(step)
        receipt = runtime.receipt()
        if not grid.rank:
            receipt.update(config=config,updates=times,curve=curve,initial_sphere=optimizer.initial,
                           train_episodes=[d.episode for d in runtime.train],
                           held_episodes=[d.episode for d in runtime.held])
        write_json_atomic(output/f"train-{grid.rank}.json",receipt)
    if grid.sequence==0:
        path = output/f"feature-{grid.features.rank}.safetensors"
        runtime.model.save_weights(str(path))
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle,"sha256").hexdigest()
        write_json_atomic(path.with_suffix(".json"),dict(path=path.name,bytes=path.stat().st_size,
                          sha256=digest,code=runtime.code,source=runtime.corpus.digest,rank=grid.rank,
                          feature=grid.features.rank,updates=cfg["updates"]))
    grid.barrier()
    if not grid.rank:
        print(f"finished {len(times)} updates in {time.perf_counter()-started:.2f}s",flush=True)
