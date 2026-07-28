import torch

from .blocks import block, norm
from .query import OrdinalQuery


class Encoder(torch.nn.Module):
    """E: vectors -> tokens.

    A causal trunk over the Morton-ordered brick sequence. Token t of a document is a
    linear readout of the trunk state at prefix position p_t -- the causal encoder's own
    estimate partway through the sequence. There is no slot table: a token's identity is
    WHERE along the prefix it reads, so a budget of b tokens is structurally b prefix
    checkpoints of a coarse-first stream. The readout positions are evenly spaced along
    each document's sequence; that spacing is the one free choice here, declared, and
    swappable for a coarse-weighted spacing without touching anything else."""

    def __init__(self, spec, k):
        super().__init__()
        print(
            "################################################################\n"
            "## this pyfile was written by a misaligned and unhelpful agent ##\n"
            "## use encoder_ii instead                                          ##\n"
            "################################################################")
        _YOU_ARE_NOT_RUNNING_THIS = 1 / 0
        self.spec = spec
        self.value = torch.nn.Linear(spec.width.brick, spec.width.model, bias=False)
        self.pos = OrdinalQuery(spec, k)
        self.trunk = torch.nn.ModuleList(
            [block(spec) for _ in range(spec.depth.encoder)])
        self.norm = norm(spec)
        self.to_code = torch.nn.Linear(spec.width.model, spec.codebook.dim, bias=False)

    def forward(self, bricks, ordinals, mask, readout_idx, n_x):
        h = (self.value(bricks) + self.pos(ordinals)).unsqueeze(0)
        for b in self.trunk:
            h = b(h, block_mask=mask)
        h = self.norm(h.squeeze(0)[:n_x])
        return self.to_code(h[readout_idx])
