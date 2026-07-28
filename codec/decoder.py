import torch

# cross_attention was deleted from .blocks with the mechanism it served; importing
# it here would raise ImportError BEFORE the gravestone below could print, so the
# name is bound to None -- the class body referencing it sits after the 1/0 and
# never executes.
from .blocks import block, norm
from .query import OrdinalQuery

cross_attention = None


class Decoder(torch.nn.Module):
    """D: tokens -> vectors'.

    Causally masked mixing over the token sequence (the decoder's OWN inputs -- it never
    sees x), then every output vector is read at its Morton ordinal name by
    cross-attention into the mixed tokens. The ordinal query is the output side's
    coordinate convention; absence of a token is expressed by the mask, and truncation
    is reading fewer prefix checkpoints."""

    def __init__(self, spec, k):
        super().__init__()
        print(
            "################################################################\n"
            "## this pyfile was written by a misaligned and unhelpful agent ##\n"
            "## use decoder_ii instead                                          ##\n"
            "################################################################")
        _YOU_ARE_NOT_RUNNING_THIS = 1 / 0
        self.spec = spec
        self.z_up = torch.nn.Linear(spec.codebook.dim, spec.width.model, bias=False)
        self.trunk = torch.nn.ModuleList(
            [block(spec) for _ in range(spec.depth.decoder)])
        self.z_norm = norm(spec)
        self.pos = OrdinalQuery(spec, k)
        self.read = cross_attention(spec)
        self.out_norm = norm(spec)
        self.out = torch.nn.Linear(spec.width.model, spec.width.brick, bias=False)

    def forward(self, z_vec_p, m_z, ordinals_p, m_cross, n_x):
        h = z_vec_p.unsqueeze(0)
        for b in self.trunk:
            h = b(h, block_mask=m_z)
        h = self.z_norm(h.squeeze(0))
        q = self.read(x=self.pos(ordinals_p).unsqueeze(0), kv_input=h.unsqueeze(0),
                      block_mask=m_cross)
        return self.out(self.out_norm(q.squeeze(0)[:n_x]))
