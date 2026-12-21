"""Frozen-model cross entropy. The sampling unit for uncertainty is a program."""
from __future__ import annotations

from collections import defaultdict
import math
from random import Random
import time

import mlx.core as mx

from src.artifact_publication import write_json_atomic
from src.data.enclosure_documents import REGIONS, Span, WindowSampler
from src.dnn.modules.stream_engram import distribute
from src.dnn.stream_training import event_losses


def independent(runtime, output, checkpoint):
    runtime.restore(checkpoint)
    grid,cfg = runtime.grid,runtime.config
    policy = cfg["evaluation"]["independent"]
    training = cfg["training"]
    width = training["rows_per_partition"]
    docs = runtime.corpus.select(cfg["corpus"]["view"],["iid"])
    local = docs[grid.sequence::grid.sequences]
    source = WindowSampler(runtime.corpus,docs,cfg["corpus"]["window_anchors"])
    count = distribute(training["document_count"],grid.sequences)[grid.sequence]
    seed = policy["seed"]
    covers = (source.sample(seed+i*grid.sequences+grid.sequence,count,width)
              for i in range(policy["covers"]))
    crops = ([Span(d,Random(seed+grid.sequences*policy["covers"]+d.episode).randrange(d.ids-width+1),
                   width)] for d in local)
    grid.barrier()
    start = time.perf_counter()
    scores = {}
    for name,groups in (("mixture",covers),("uniform_window",crops)):
        programs = defaultdict(lambda: [0,0.,0.,0.])
        totals = defaultdict(lambda: [0,0.,0.,0.])
        for k,spans in enumerate(groups):
            b = runtime.read(spans)
            logits,_,_ = runtime.model(*b.inputs,runtime.biases)
            raw,legal = event_losses(logits,b)
            bits = mx.stack([raw,legal],axis=-1)/math.log(2.)
            mx.eval(bits)
            if not grid.features.rank:
                rows = iter(zip(bits.tolist(),b.scoring.tolist(),strict=True))
                for span in spans:
                    doc = programs[span.document.episode]
                    for _ in range(span.length):
                        (p,q),(_,size,region,value) = next(rows)
                        for cells in (doc,totals[REGIONS[region]],totals["values" if value else "metadata"]):
                            cells[0] += 1
                            cells[1] += p
                            cells[2] += q
                            cells[3] += math.log2(size)
                if not k%8:
                    n,p,q,_ = map(sum,zip(*programs.values()))
                    print(name,k+1,n,round(p/n,5),round(q/n,5),round(time.perf_counter()-start,2),flush=True)
            del logits,b,raw,legal,bits
        scores[name] = dict(programs=dict(programs),groups=dict(totals))
    grid.barrier()
    write_json_atomic(output/f"iid-{grid.rank}.json",dict(**runtime.receipt(),
        checkpoint=checkpoint.name,policy=policy,programs=len(docs),seconds=time.perf_counter()-start,
        columns=["ids","full_bits","legal_bits","uniform_legal_bits"],scores=scores))
