import math

import torch

from .blocks import block, cross_attention, norm
from .codebook import Codebook
from .query import OrdinalQuery

LOG2 = math.log(2.0)
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def gaussian_bits(pred, target):
    """pred = (mu | log_sigma) on the last axis -> codelength in BITS per coefficient,
    elementwise. Fixed sigma reduces to MSE up to an affine map; predicted sigma makes
    the bits adaptive."""
    mu, ls = pred.chunk(2, dim=-1)
    nats = 0.5 * ((target - mu) * torch.exp(-ls)).pow(2) + ls + HALF_LOG_2PI
    return nats / LOG2


class Codec(torch.nn.Module):
    """the three-GPT codec of docs/causal-encoder-innovations.md.

    encoder trunk: causal GPT over the brick stream [x]; per-position innovation head
    (L_E) plus a T-slot cross-attention read-out into the quantizer.
    decoder (bits): causal GPT over [z ; x], likelihood head on x positions (L_D).
    render: z-only conditional mean -- ordinal queries cross-attend the token stream.
    All transformer blocks are imported (de-fault-transformer / dc-attention)."""

    def __init__(self, spec, k):
        super().__init__()
        self.spec = spec
        brick = spec.width.brick
        self.value = torch.nn.Linear(brick, spec.width.model, bias=False)
        self.pos = OrdinalQuery(spec, k)
        self.enc = torch.nn.ModuleList([block(spec) for _ in range(spec.depth.encoder)])
        self.enc_norm = norm(spec)
        self.innovation = torch.nn.Linear(spec.width.model, brick * 2, bias=False)
        self.slots = torch.nn.Parameter(
            torch.randn(spec.codebook.tokens, spec.width.model) * spec.init.std)
        self.read = cross_attention(spec)
        self.to_code = torch.nn.Linear(spec.width.model, spec.codebook.dim, bias=False)
        self.book = Codebook(spec)
        self.z_up = torch.nn.Linear(spec.codebook.dim, spec.width.model, bias=False)
        self.dec = torch.nn.ModuleList([block(spec) for _ in range(spec.depth.decoder)])
        self.dec_norm = norm(spec)
        self.bits_head = torch.nn.Linear(spec.width.model, brick * 2, bias=False)
        self.render = cross_attention(spec)
        self.render_norm = norm(spec)
        self.render_head = torch.nn.Linear(spec.width.model, brick, bias=False)

    def embed_x(self, bricks, ordinals):
        return self.value(bricks) + self.pos(ordinals)

    def encode(self, x_emb, mask):
        h = x_emb.unsqueeze(0)
        for b in self.enc:
            h = b(h, block_mask=mask)
        return self.enc_norm(h.squeeze(0))

    def read_tokens(self, h, slot_q, cross_mask):
        z = self.read(x=slot_q.unsqueeze(0), kv_input=h.unsqueeze(0),
                      block_mask=cross_mask)
        return self.to_code(z.squeeze(0))

    def decode_bits(self, seq, mask):
        h = seq.unsqueeze(0)
        for b in self.dec:
            h = b(h, block_mask=mask)
        return self.bits_head(self.dec_norm(h.squeeze(0)))

    def render_mu(self, queries, z_vec, cross_mask):
        h = self.render(x=queries.unsqueeze(0), kv_input=z_vec.unsqueeze(0),
                        block_mask=cross_mask)
        return self.render_head(self.render_norm(h.squeeze(0)))
