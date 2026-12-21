"""Reacquire the training windows from the immutable store and shared sampler."""
from __future__ import annotations

import hashlib
import math
from collections import Counter

import mlx.core as mx

from src.artifact_publication import write_json_atomic, write_bytes_atomic
from src.data.dataset_service import cpu_tensor_byte_view
from src.data.enclosure_documents import WindowSampler, REGIONS
from src.dnn.modules.stream_sphere import weight_geometry
from src.dnn.stream_execution import present
from src.dnn.stream_training import windows, event_losses, _summary


def exposure(runtime, out, checkpoint):
    cfg,grid = runtime.config,runtime.grid
    source = WindowSampler(runtime.corpus,runtime.train,cfg["corpus"]["window_anchors"])
    batches = []
    details = []
    steps = []
    for step in range(1,1+cfg["training"]["updates"]):
        counts = Counter()
        histogram = []
        digest = hashlib.sha256()
        for j,spans in enumerate(windows(runtime,source,step)):
            p = runtime.corpus.pack(spans)
            data = cpu_tensor_byte_view(p.values)
            digest.update(data.view)
            offsets = p.documents.document_offsets.tolist()
            if step==1:
                batches.append(present(p))
                if grid.features.rank==0:
                    write_bytes_atomic(out/f"pack-{grid.sequence}-{j}.bin",bytes(data.view))
            for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
                span = spans[i]
                histogram.append((j,i,a,span.document.episode,span.start,b-a))
            for region,value in p.values[:,6:].tolist():
                counts[REGIONS[region]] += 1
                counts["values" if value else "metadata"] += 1
        steps.append(dict(step=step,counts=counts,sha256=digest.hexdigest()))
        details.extend((step,*row) for row in histogram)
    for version in ("before","after"):
        if version=="before":
            weight_geometry(runtime).initialize(grid)
        else:
            runtime.restore(checkpoint)
        tape,_ = runtime.model.checkpoints([b.inputs for b in batches],runtime.biases)
        losses = [event_losses(runtime.model.readout(h[-1]),b)[0] for h,b in zip(tape,batches)]
        scores = _summary(batches,losses,grid)
        if not grid.features.rank:
            for j,loss in enumerate(losses):
                from array import array
                bits = array("f",(loss/math.log(2.)).tolist())
                write_bytes_atomic(out/f"{version}-{grid.sequence}-{j}.f32",bits.tobytes())
        if version=="before":
            initial = scores
        print(version,scores["bits"],flush=True)
        del tape,losses
    report = dict(**runtime.receipt(),steps=steps,before=initial,after=scores)
    if not grid.features.rank:
        report["span_columns"] = ["step","cover","slot","local_row","episode","start","length"]
        report["spans"] = details
    write_json_atomic(out/f"exposure-{grid.rank}.json",report)
    grid.barrier()
