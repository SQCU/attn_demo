# the scoped model file. every scalar comes off `spec`; nothing is written here.
import torch

from .ops import attend, residual_subtract


class Encoder(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.queries = torch.nn.Parameter(
            torch.empty(spec.stream.max_tokens, spec.width.model))
        self.proj = torch.nn.Linear(spec.width.model, spec.width.code)

    def forward(self, ctx, mask):
        # the token count is spec.stream.max_tokens, NOT a function of any page raster
        q = self.queries
        h = attend(self.proj(q), ctx, ctx, self.spec.axis.feature)
        return residual_subtract(ctx, h)
