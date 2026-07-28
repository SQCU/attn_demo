import torch

from .blocks import block, cross_attention, norm
from .query import OrdinalQuery


class Encoder(torch.nn.Module):
    def __init__(self, spec, k):
        super().__init__()
        self.spec = spec
        self.value = torch.nn.Linear(spec.width.brick, spec.width.model, bias=False)
        self.pos = OrdinalQuery(spec, k)
        self.trunk = torch.nn.ModuleList(
            [block(spec) for _ in range(spec.depth.encoder)])
        self.slots = torch.nn.Parameter(
            torch.randn(spec.codebook.tokens, spec.width.model) * spec.init.std)
        self.bottleneck = cross_attention(spec)
        self.norm = norm(spec)
        self.to_code = torch.nn.Linear(spec.width.model, spec.codebook.dim, bias=False)

    def forward(self, bricks, ordinals, mask, budget=None):
        h = self.value(bricks.flatten(1)) + self.pos(ordinals)
        h = h.unsqueeze(0)
        for b in self.trunk:
            h = b(h, block_mask=mask)
        t = self.slots if budget is None else self.slots[:budget]
        z = self.bottleneck(x=t.unsqueeze(0), kv_input=h)
        return self.to_code(self.norm(z.squeeze(0)))
