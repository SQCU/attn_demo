import torch

from .blocks import block, norm
from .codebook import Codebook


class Codec(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.lift = torch.nn.Linear(spec.width.chunk, spec.width.model, bias=False)
        self.enc = torch.nn.ModuleList([block(spec) for _ in range(spec.depth.encoder)])
        self.to_code = torch.nn.Linear(spec.width.model, spec.codebook.dim, bias=False)
        self.book = Codebook(spec)
        self.from_code = torch.nn.Linear(spec.codebook.dim, spec.width.model, bias=False)
        self.dec = torch.nn.ModuleList([block(spec) for _ in range(spec.depth.decoder)])
        self.norm = norm(spec)
        self.emit = torch.nn.Linear(spec.width.model, spec.width.chunk, bias=False)

    def analyse(self, chunks, mask):
        h = self.lift(chunks).unsqueeze(0)
        for b in self.enc:
            h = b(h, block_mask=mask)
        return self.to_code(h.squeeze(0))

    def synthesise(self, vectors, mask):
        h = self.from_code(vectors).unsqueeze(0)
        for b in self.dec:
            h = b(h, block_mask=mask)
        return self.emit(self.norm(h.squeeze(0)))

    def stream_keep(self, ids, pyramid, budget):
        first = ids[:, 0]
        alive = pyramid.survives(first == self.spec.reserved.prune)
        stop = (first == self.spec.reserved.stop).nonzero()
        cut = int(stop[0]) if stop.numel() else pyramid.total
        cut = min(cut, budget)
        return alive & (torch.arange(pyramid.total, device=ids.device) < cut)

    def forward(self, pyramid, plane, mask, budget=None):
        chunks = pyramid.gather(plane)
        query = self.analyse(chunks, mask)
        ids, quantized = self.book.residual(query, self.spec.codebook.stages)
        keep = self.stream_keep(ids, pyramid, pyramid.total if budget is None else budget)
        rec = self.synthesise(quantized * keep.to(quantized.dtype)[:, None], mask)
        valid = torch.cat(pyramid.valid).view_as(rec)
        d = ((rec - chunks) * valid).pow(2).sum() / valid.sum().clamp(min=1)
        return ids, keep, rec, d, self.book.content_prob(query)

    def tokens(self, pyramid, plane, mask, budget=None):
        with torch.no_grad():
            ids, keep, _, _, _ = self.forward(pyramid, plane, mask, budget)
            return ids[keep], keep

    def from_tokens(self, pyramid, ids, keep, mask):
        with torch.no_grad():
            full = torch.zeros(pyramid.total, ids.shape[-1], dtype=ids.dtype,
                               device=ids.device)
            full[keep] = ids
            v = self.book.synthesis(full).sum(dim=-2) * keep.to(self.lift.weight.dtype)[:, None]
            return pyramid.scatter(self.synthesise(v, mask))
