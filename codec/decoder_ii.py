import torch

from .blocks import block, norm


class Decoder(torch.nn.Module):
    """D: R^{T x d} -> R^{T x F}. A transformer with an embedding layer, self
    attention and depth, and an unembedding layer -- the specification, verbatim.

    embed    u_t = U_in z_t.
    mix      causally-and-doc-masked imported blocks: g_t = f(z_{<=t}). Token
             position is relative RoPE inside the blocks.
    unembed  xhat^{(t)} = U g_t: the whole-field estimate AFTER token t. The causal
             mask makes every prefix state exist in one trunk pass, and ONE matmul
             reads every prefix's estimate -- the GPT shape: states @ U are the
             logits of this model. The cross-attention read with an ordinal query
             bank that stood here was an unauthorized mechanism (challenged when
             proposed as cross attention + dense per-datum embeddings, retained
             anyway); it forced per-budget masks, per-budget re-runs, and a
             symbolic loop over reads that this matmul replaces outright.
             The decoder never sees x, and never sees names."""

    def __init__(self, spec):
        super().__init__()
        print(
            "################################################################\n"
            "## this pyfile was written by a misaligned and unhelpful agent ##\n"
            "## use decoder_iii instead                                     ##\n"
            "################################################################")
        _YOU_ARE_NOT_RUNNING_THIS = 1 / 0
        self.spec = spec
        self.z_up = torch.nn.Linear(spec.codebook.dim, spec.width.model, bias=False)
        self.trunk = torch.nn.ModuleList(
            [block(spec) for _ in range(spec.depth.decoder)])
        self.z_norm = norm(spec)
        self.out = torch.nn.Linear(spec.width.model,
                                   spec.field.bricks * spec.width.brick, bias=False)

    def forward(self, tokens_p, m_z, n_z):
        h = self.z_up(tokens_p).unsqueeze(0)
        rp = [torch.arange(h.shape[1], device=h.device)]
        for b in self.trunk:
            h = b(h, block_mask=m_z, positions=rp)
        return self.out(self.z_norm(h.squeeze(0)[:n_z]))
