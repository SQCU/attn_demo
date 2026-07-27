import torch


class Codebook(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        g = torch.Generator().manual_seed(spec.codebook.seed)
        self.register_buffer(
            "frozen",
            torch.randn(spec.codebook.entries, spec.codebook.dim, generator=g) * spec.init.std)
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
        return ids, query + (chosen - query).detach()

    def residual(self, query, stages):
        r = query
        ids = []
        out = torch.zeros_like(query)
        for _ in range(stages):
            i, q = self.quantize(r)
            ids.append(i)
            out = out + q
            r = r - q.detach()
        return torch.stack(ids, dim=-1), out

    def content_prob(self, query):
        p = torch.softmax(self.scores(query), dim=-1)
        return p[..., self.spec.reserved.content:].sum(dim=-1)
