import math

import torch

from .blocks import block, norm
from .masks import PAD_DOC


class Prior(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.lift = torch.nn.Linear(spec.codebook.dim, spec.width.model, bias=False)
        self.blocks = torch.nn.ModuleList([block(spec) for _ in range(spec.prior.depth)])
        self.norm = norm(spec)
        self.head = torch.nn.Linear(spec.width.model, spec.codebook.entries, bias=False)

    def logits(self, vectors, mask):
        h = self.lift(vectors).unsqueeze(0)
        for b in self.blocks:
            h = b(h, block_mask=mask)
        return self.head(self.norm(h.squeeze(0))).float()

    def forward(self, vectors, ids, mask, doc):
        lg = self.logits(vectors, mask)
        tgt = torch.full_like(ids, self.spec.k.ignore)
        tgt[:-1] = torch.where((doc[1:] == doc[:-1]) & (doc[:-1] != PAD_DOC), ids[1:],
                               torch.full_like(ids[:-1], self.spec.k.ignore))
        nats = torch.nn.functional.cross_entropy(
            lg, tgt, ignore_index=self.spec.k.ignore, reduction="sum")
        n = (tgt != self.spec.k.ignore).sum().clamp(min=1)
        return nats / n / math.log(2.0), n
