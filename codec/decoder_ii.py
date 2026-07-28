import torch

from .blocks import block, cross_attention, norm
from .query import OrdinalQuery


class Decoder(torch.nn.Module):
    """D: R^{T x d} -> R^{N x m}.

    embed  u_t = U z_t: tokens lifted to model width. Token position is carried by RoPE
           inside the imported blocks -- relative, no table.
    mix    causally-and-doc-masked imported blocks over the decoder's OWN sequence, the
           tokens: g_t = f(z_{<=t}). Per-position-so-far mixing over tokens' ->
           embeddings', never over x. Whether a token-prefix's state is a sensible
           partial estimate is MEASURED by the eval's budget curves; no training-time
           truncation exists (the one that stood here was an uninstructed import of
           the eval demonstration into the loss, and it starved the token channel).
    read   x_n = O sum_t alpha_{n,t} W_v g_t with alpha = softmax_t <W_q P'(o_n),
           W_k g_t>: every output vector is an ordinal-addressed convex combination
           over token states. N and T are unrelated by construction; absence is the
           mask; truncation is fewer checkpoints attended."""

    def __init__(self, spec, k):
        super().__init__()
        self.spec = spec
        self.z_up = torch.nn.Linear(spec.codebook.dim, spec.width.model, bias=False)
        self.trunk = torch.nn.ModuleList(
            [block(spec) for _ in range(spec.depth.decoder)])
        self.z_norm = norm(spec)
        self.pos = OrdinalQuery(spec, k)
        self.read = cross_attention(spec)
        self.out_norm = norm(spec)
        self.out = torch.nn.Linear(spec.width.model, spec.width.brick, bias=False)

    def forward(self, tokens_p, m_z, ordinals_p, m_cross, n_x):
        h = self.z_up(tokens_p).unsqueeze(0)
        # RoPE positions for the token trunk (reviewed: the docstring claimed
        # RoPE while no position ever reached the layer -- the trunk was
        # position-blind). Flat packed index; relative differences within a
        # document are what RoPE sees, and the mask admits nothing else.
        rp = [torch.arange(h.shape[1], device=h.device)]
        for b in self.trunk:
            h = b(h, block_mask=m_z, positions=rp)
        h = self.z_norm(h.squeeze(0))
        q = self.read(x=self.pos(ordinals_p).unsqueeze(0), kv_input=h.unsqueeze(0),
                      block_mask=m_cross)
        return self.out(self.out_norm(q.squeeze(0)[:n_x]))
