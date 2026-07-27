import math

import torch

from .masks import PAD_DOC, doc_bidirectional, doc_causal, pad_to
from .pyramid import Pyramid


def draw_budget(total, gen):
    u = float(torch.rand((), generator=gen))
    return max(1, min(total, int(round(math.exp(u * math.log(total))))))


def draw_stages(total, gen, keep_all):
    if float(torch.rand((), generator=gen)) < keep_all:
        return total
    return int(torch.randint(1, total + 1, (1,), generator=gen))


class Batch:
    def __init__(self, pyramids, chunks, doc, n, bidi, causal, budgets):
        self.pyramids = pyramids
        self.chunks = chunks
        self.doc = doc
        self.n = n
        self.bidi = bidi
        self.causal = causal
        self.budgets = budgets


class Batcher:
    def __init__(self, planes, spec, target_nodes, seed):
        self.planes = planes
        self.spec = spec
        self.target = target_nodes
        self.gen = torch.Generator().manual_seed(seed)
        self.order = None
        self.at = 0
        self._reshuffle()

    def _reshuffle(self):
        self.order = torch.randperm(len(self.planes), generator=self.gen)
        self.at = 0

    def __call__(self):
        pyramids, chunks, doc, budgets, total = [], [], [], [], 0
        while total < self.target:
            if self.at >= len(self.order):
                self._reshuffle()
            plane = self.planes[int(self.order[self.at])]
            self.at += 1
            c, h, w = plane.shape
            py = Pyramid(c, h, w, self.spec.field.levels, self.spec.width.chunk,
                         plane.device)
            pyramids.append(py)
            chunks.append(py.gather(plane))
            doc.append(torch.full((py.total,), len(pyramids) - 1, dtype=torch.int64,
                                  device=plane.device))
            budgets.append(draw_budget(py.total, self.gen))
            total += py.total
        chunks = torch.cat(chunks)
        doc = torch.cat(doc)
        n = int(doc.shape[0])
        chunks, _ = pad_to(chunks, self.spec.mask.block)
        doc, _ = pad_to(doc, self.spec.mask.block, value=PAD_DOC)
        return Batch(pyramids, chunks, doc, n,
                     doc_bidirectional(doc, self.spec),
                     doc_causal(doc, self.spec), budgets)


def keep_mask(codec, ids, batch):
    keep = torch.zeros(batch.doc.shape[0], dtype=torch.bool, device=ids.device)
    at = 0
    for py, budget in zip(batch.pyramids, batch.budgets):
        keep[at:at + py.total] = codec.stream_keep(ids[at:at + py.total], py, budget)
        at += py.total
    return keep


def valid_mask(batch, like):
    valid = torch.zeros_like(like, dtype=torch.bool)
    at = 0
    for py in batch.pyramids:
        valid[at:at + py.total] = torch.cat(py.valid).view(py.total, -1)
        at += py.total
    return valid


def step(codec, prior, batch, spec, gen, lam):
    stages = draw_stages(spec.codebook.stages, gen, spec.dropout.keep_all)
    query = codec.analyse(batch.chunks, batch.bidi)
    ids, quantized = codec.book.residual(query, stages)
    keep = keep_mask(codec, ids, batch)
    rec = codec.synthesise(quantized * keep.to(quantized.dtype)[:, None], batch.bidi)
    valid = valid_mask(batch, rec)
    d = ((rec - batch.chunks) * valid).pow(2).sum() / valid.sum().clamp(min=1)
    r, ntok = prior(quantized, ids[:, 0], batch.causal, batch.doc)
    return d + lam * r, d, r, stages, keep, ntok
