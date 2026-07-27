import torch

import mortcoder


class MortonTreePosition(torch.nn.Module):
    """Scale-weighted bit features for a Morton ordinal.

    Within each document the coarsest active Morton bit group has unit gain and
    each successively finer group has half the gain. This makes tree scale an
    explicit feature instead of asking uniformly weighted ordinal bits to infer it.
    """

    def __init__(self, k, width, init_std):
        super().__init__()
        if k not in mortcoder.K_SUPPORTED:
            raise ValueError(f"k={k} unsupported; expected {mortcoder.K_SUPPORTED}")
        self.k = int(k)
        self.level_capacity = mortcoder.bits_per_axis(k)
        self.bits = self.level_capacity * self.k
        self.weight = torch.nn.Parameter(
            torch.randn(self.bits, width) * float(init_std))

    def forward(self, ordinals, tree_levels):
        if ordinals.ndim != 1 or tree_levels.shape != ordinals.shape:
            raise ValueError("ordinals and tree_levels must be matching rank-one tensors")

        bit_index = torch.arange(self.bits, device=ordinals.device)
        level = torch.div(bit_index, self.k, rounding_mode="floor")
        active = level[None, :] < tree_levels[:, None]
        bits = ((ordinals[:, None] >> bit_index[None, :]) & 1).to(self.weight.dtype)
        sign = bits.mul(2.0).sub(1.0)
        exponent = level[None, :] - (tree_levels[:, None] - 1)
        gain = torch.exp2(exponent.to(self.weight.dtype))
        features = torch.where(active, sign * gain, torch.zeros_like(sign))
        return features @ self.weight
