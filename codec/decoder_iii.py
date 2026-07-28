import torch

from .blocks import block, norm


class Decoder(torch.nn.Module):
    """D: R^{T x d} -> R^{T x F}. An embedding layer, self attention and depth,
    and an unembedding layer.

    embed    u_t = W_in z_t.
    mix      causally-and-doc-masked imported blocks: g_t = f(z_{<=t}). Position
             is relative RoPE inside the blocks.
    unembed  row t of (G W_out^T) is the whole-field estimate given z_{<=t}: one
             matmul reads the estimate after every prefix. The decoder never sees
             x, and never sees names."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.embed = torch.nn.Linear(spec.codebook.dim, spec.width.model, bias=False)
        self.trunk = torch.nn.ModuleList(
            [block(spec) for _ in range(spec.depth.decoder)])
        self.norm = norm(spec)
        self.unembed = torch.nn.Linear(
            spec.width.model, spec.field.bricks * spec.width.brick, bias=False)

    def forward(self, tokens_p, m_z, n_z):
        h = self.embed(tokens_p).unsqueeze(0)
        rp = [torch.arange(h.shape[1], device=h.device)]
        for b in self.trunk:
            h = b(h, block_mask=m_z, positions=rp)
        return self.unembed(self.norm(h.squeeze(0)[:n_z]))
