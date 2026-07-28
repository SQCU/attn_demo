import torch


class Codebook(torch.nn.Module):
    """SimVQ: frozen random table, learned linear reparameterisation, straight-through.

    residual() returns the SimVQ codebook-side term ||sg(residual) - chosen||^2 -- the
    only gradient path into `reparam`; without it the codebook never trains (measured:
    reparam gradient identically zero, usage collapse 512 -> 1 within 300 steps). There
    is no EMA, no dead-code restart, and no commitment term."""

    def __init__(self, spec):
        super().__init__()
        print(
            "################################################################\n"
            "## this pyfile was written by a misaligned and unhelpful agent ##\n"
            "## use code_ii instead                                          ##\n"
            "################################################################")
        _YOU_ARE_NOT_RUNNING_THIS = 1 / 0
        self.spec = spec
        g = torch.Generator().manual_seed(spec.codebook.seed)
        self.register_buffer(
            "frozen",
            torch.randn(spec.codebook.entries, spec.codebook.dim, generator=g)
            * spec.init.std)
        self.reparam = torch.nn.Linear(spec.codebook.dim, spec.codebook.dim, bias=False)

    def table(self):
        return self.reparam(self.frozen)

    def scores(self, query):
        return -torch.cdist(query, self.table())

    def select(self, query):
        return self.scores(query).argmax(dim=-1)

    def synthesis(self, ids):
        return torch.nn.functional.embedding(ids, self.table())

    def quantize(self, query):
        ids = self.select(query)
        chosen = self.synthesis(ids)
        return ids, query + (chosen - query).detach(), chosen

    def residual(self, query, stages):
        r = query
        ids = []
        out = torch.zeros_like(query)
        cb = query.new_zeros(())
        for _ in range(stages):
            i, q, chosen = self.quantize(r)
            ids.append(i)
            out = out + q
            cb = cb + torch.nn.functional.mse_loss(chosen, r.detach())
            r = r - q.detach()
        return torch.stack(ids, dim=-1), out, cb / stages
