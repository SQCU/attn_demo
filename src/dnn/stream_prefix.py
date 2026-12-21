"""Empirical prefix sensitivity of a deployed tensor-parallel checkpoint.

Measure logits and adjoints on actual PAL windows. The control is a repeated
ordinary pass. No optimizer updates occur between the three observations.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx

from src.artifact_publication import write_json_atomic
from src.data.enclosure_documents import Span, WindowSampler
from src.data.header import VolumeReader
from src.dnn.modules.stream_adam import _bucket
from src.dnn.modules.stream_sphere import weight_geometry
from src.dnn.stream_training import _backward, _evaluate, windows


def _intervention(runtime, packs):
    cut = runtime.config["evaluation"]["prefix_rows"]
    n = runtime.config["training"]["rows_per_partition"]
    doc = runtime.held[runtime.grid.sequence]
    program = runtime.read([Span(doc,0,n)])
    # Start with the identical header and byte supports. Change only legal
    # P2 values. Regenerate the causal bindings after every substituted byte.
    reader = VolumeReader()
    for i,token in enumerate(program.target.tolist()):
        if i>=cut and reader.pending.value:
            domain = reader.legal()
            token = domain[(token-domain.start+117)%len(domain)]
        reader.push(token)
    inputs = program.inputs._replace(ids=mx.array(reader.tokens[:-1].tolist(),mx.uint32),
                                   binding=mx.array(reader.features[:n],mx.uint32)[:,:2])
    alternate = program._replace(inputs=inputs,target=mx.array(reader.tokens[1:].tolist(),mx.uint32))

    # Keep document extents fixed. Swap whole later documents, including
    # their targets and prefix metadata, on the second cover.
    batch = runtime.read(packs[1])
    edge = min(batch.inputs.stops,key=lambda x:abs(x-cut))
    spans = []
    cursor = 0
    for span in packs[1]:
        if cursor>=edge:
            index = runtime.held.index(span.document)
            d = runtime.held[(index+1)%len(runtime.held)]
            span = Span(d,min(span.start,d.ids-span.length),span.length)
        spans.append(span)
        cursor += span.length
    return [program,batch],[alternate,runtime.read(spans)],[cut,edge]


class Sensitivity:
    """Stream one tensor at a time. Retain summary moments, not per-ID traces."""
    def __init__(self, folder, cuts, reference):
        self.folder,self.cuts,self.reference = folder,cuts,reference
        self.stats = defaultdict(list)
        self.tail = []
        self.nonfinite = {}

    def inspect(self, name, x):
        count = int(mx.sum(~mx.isfinite(x)))
        if count:
            self.nonfinite[name] = count
            print("nonfinite",name,count,"of",x.size,flush=True)

    def record(self, group, name, value):
        path = self.folder/(name+".safetensors")
        self.inspect(name,value)
        if self.reference:
            mx.save_safetensors(str(path),{"x":value})
            return
        original = mx.load(str(path))["x"].astype(mx.float32)
        diff = value.astype(mx.float32)-original
        moments = mx.stack([mx.max(mx.abs(diff)),mx.sum(diff*diff),mx.sum(original*original)])
        mx.eval(moments)
        self.stats[group].append((value.size,*moments.tolist()))

    def accept(self, key, gradient):
        # Before clipping, Adam, or summation with other sequence ranks.
        self.record("gradient_"+_bucket(key),key,gradient)

    def adjoint(self, i, j, gradient):
        n = self.cuts[j]
        self.record("prefix_cotangent",f"dx-{i}-{j}",gradient[:n])
        self.inspect(f"tail-{i}-{j}",gradient[n:])
        self.tail.append(mx.max(mx.abs(gradient[n:])).item())

    def report(self):
        result = dict(suffix_cotangent_max=max(self.tail) if not self.nonfinite else None,
                      nonfinite=self.nonfinite)
        for group,rows in self.stats.items():
            sizes,maximum,distance,reference = zip(*rows)
            def statistic(x):
                return x if math.isfinite(x) else None
            result[group] = dict(elements=sum(sizes),max_abs=statistic(max(maximum)),
                                 delta_l2=statistic(math.sqrt(sum(distance))),
                                 reference_l2=statistic(math.sqrt(sum(reference))))
        return result


def prefix(runtime, output, checkpoint):
    grid,model = runtime.grid,runtime.model
    runtime.restore(checkpoint)
    mix = runtime.config["corpus"]["window_anchors"]
    held = WindowSampler(runtime.corpus,runtime.held,mix)
    packs = windows(runtime,held,0)
    restored = _evaluate(runtime,[runtime.read(p) for p in packs])
    baseline,changed,cuts = _intervention(runtime,packs)
    pairs = list(zip(baseline,changed))
    counts = [int(mx.sum(a.inputs.ids!=b.inputs.ids)) for a,b in pairs]
    receipt = dict(cuts=cuts,changed_inputs=counts,restored=restored,
                   nvfp4_error=weight_geometry(runtime).forward_error(grid),
                   checkpoint=checkpoint.name)
    if not grid.rank:
        print("restored bits",restored["bits"],"NVFP4 norm drift",receipt["nvfp4_error"],flush=True)
    with TemporaryDirectory(dir=output) as temp:
        for phase,batches in (("original",baseline),("repeat",baseline),("other_suffix",changed)):
            meter = Sensitivity(Path(temp),cuts,phase=="original")
            tape,rows = model.checkpoints([batch.inputs for batch in batches],runtime.biases)
            for j,history in enumerate(tape):
                n = cuts[j]
                logits = model.readout(history[-1])
                meter.record("prefix_logits",f"logits-{j}",logits[:n])
                meter.record("suffix_logits",f"later-{j}",logits[n:])
                for i,x in enumerate(history):
                    meter.record("prefix_residual",f"x-{i}-{j}",x[:n])
            del history,logits,x
            _backward(runtime,meter,batches,tape,rows,0,cuts,meter.adjoint)
            receipt[phase] = meter.report()
            if grid.rank==0:
                print(phase,"suffix cotangent",receipt[phase]["suffix_cotangent_max"],
                      "prefix logits",receipt[phase].get("prefix_logits"),flush=True)
    receipt.update(runtime.receipt())
    write_json_atomic(output/f"prefix-{grid.rank}.json",receipt)
    grid.barrier()
