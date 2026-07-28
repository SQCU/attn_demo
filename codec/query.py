import torch

import mortcoder


class OrdinalQuery(torch.nn.Module):
    def __init__(self, spec, k):
        super().__init__()
        self.bits = mortcoder.bits_per_axis(k) * k
        self.w = torch.nn.Parameter(torch.randn(self.bits, spec.width.model)
                                    * spec.init.std)

    def forward(self, ordinals):
        b = torch.arange(self.bits, device=ordinals.device)
        sign = ((ordinals[:, None] >> b[None, :]) & 1).to(self.w.dtype) * 2.0 - 1.0
        return sign @ self.w
