import torch

from .blocks import block, norm
from .query import OrdinalQuery


class Encoder(torch.nn.Module):
    """E: R^{N x m} -> R^{T x d}.

    embed    h0_n = V x_n + P(o_n): affine lift of the brick coefficients plus the
             ordinal name's signed-bit expansion through a learned matrix. Linear in
             both arguments; the name is a coordinate convention, P gives it a geometry.
    mix      composed causally-and-doc-masked imported blocks. The mask is lower
             triangular and block diagonal; a composition of prefix-measurable maps is
             prefix-measurable, so h_n = f(x_1..x_n) -- the filtering estimate partway
             through the Morton sequence.
    readout  z_t = C h_{p_t} at T designated prefix positions per document. A token's
             identity is WHERE it reads -- there is no slot table, so no parameter
             exists whose job is to be a token-identity constant. The tokens are codes
             of T nested prefixes of a coarse-first stream; truncation to b tokens is
             structurally b coarse-first checkpoints. The spacing of p_t is the one
             free choice here: even along the document, swappable for coarse-weighted
             spacing without touching anything else."""

    def __init__(self, spec, k):
        super().__init__()
        self.spec = spec
        self.value = torch.nn.Linear(spec.width.brick, spec.width.model, bias=False)
        self.pos = OrdinalQuery(spec, k)
        self.trunk = torch.nn.ModuleList(
            [block(spec) for _ in range(spec.depth.encoder)])
        self.norm = norm(spec)
        self.to_code = torch.nn.Linear(spec.width.model, spec.codebook.dim, bias=False)

    def forward(self, bricks, ordinals, mask, readout_idx, n_x):
        h = (self.value(bricks) + self.pos(ordinals)).unsqueeze(0)
        # RoPE positions: the flat packed index. RoPE is relative, and the doc
        # mask admits only same-document pairs, whose flat difference equals
        # their within-document difference -- so one arange serves every doc.
        rp = [torch.arange(h.shape[1], device=h.device)]
        for b in self.trunk:
            h = b(h, block_mask=mask, positions=rp)
        h = self.norm(h.squeeze(0)[:n_x])
        q = self.to_code(h[readout_idx])
        # FIXED, NON-AFFINE RMS anchor: E's codomain is the unit-RMS sphere. This
        # breaks the gauge (q -> a q, reparam -> a W, z_up -> z_up / a) that left ids
        # and reconstruction invariant while cb -> a^2 cb -- the measured blow-up
        # episodes. No learnable gain here: a gain would reopen the gauge.
        return torch.nn.functional.rms_norm(q, (q.shape[-1],), eps=self.spec.norm.eps)


def readout_positions(x_starts, x_lengths, tokens):
    """the declared free choice: p_t = start + ceil((t+1) * n / T) - 1, evenly spaced
    along each document's Morton sequence. Host arithmetic; returns a flat index.
    Integer ceil, reviewed: the floor form drifted below the declaration and, for
    n < T, indexed start-1 -- a cross-document read the mask never sees."""
    idx = []
    for s, n in zip(x_starts, x_lengths):
        idx.extend(s + (((t + 1) * n - 1) // tokens) for t in range(tokens))
    return torch.tensor(idx, dtype=torch.int64)
