import torch


class Codebook(torch.nn.Module):
    """the coding scheme: R^d <-> {1..K}^S, an analysis/synthesis adjoint pair.

    table     SimVQ: frozen seeded random F in R^{K x d}, learned linear W; the family
              is F @ W, so learning moves every atom together as a basis change. No EMA,
              no dead-code restart, no commitment term.
    analysis  scores(q) = -||q - table_k|| row-wise: a query against the atom family.
    select    argmax of the scores -- the ONLY lossy step, a metric space onto a
              nominal set.
    synthesis id -> its atom.
    residual  r0 = q; id_s = select(r^{s-1}); r^s = r^{s-1} - synthesis(id_s); output
              sum_s synthesis(id_s), straight-through (forward the quantized sum,
              backward the identity), plus the codebook term
              sum_s ||sg(r^{s-1}) - synthesis(id_s)||^2 -- the only gradient path into
              W; measured: without it W never moves. The stage count at call time is
              the trainer's dropout choice, a property of the call, not the scheme."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        g = torch.Generator().manual_seed(spec.codebook.seed)
        self.register_buffer(
            "frozen",
            torch.randn(spec.codebook.entries, spec.codebook.dim, generator=g)
            * spec.init.std)
        self.reparam = torch.nn.Linear(spec.codebook.dim, spec.codebook.dim, bias=False)

    def table(self):
        return self.reparam(self.frozen)

    def analysis(self, query):
        return -torch.cdist(query, self.table())

    def select(self, query):
        return self.analysis(query).argmax(dim=-1)

    def synthesis(self, ids):
        return torch.nn.functional.embedding(ids, self.table())

    def residual(self, query, stages):
        r = query
        ids = []
        out = torch.zeros_like(query)
        cb = query.new_zeros(())
        for _ in range(stages):
            i = self.select(r)
            atom = self.synthesis(i)
            ids.append(i)
            out = out + atom
            cb = cb + torch.nn.functional.mse_loss(atom, r.detach())
            r = r - atom.detach()
        passthrough = query + (out - query).detach()
        return torch.stack(ids, dim=-1), passthrough, cb / stages
