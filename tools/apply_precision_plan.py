"""Apply an inferred precision plan to a live module tree.

General applier: a plan entry addresses ``owner Class`` + ``self.<attr>``
(from its site and statement); every instance of that class in the model
whose ``<attr>`` is an ``nn.Linear`` is replaced according to the rung:

* ``fp8_e4m3`` — rowwise-scaled fp8 GEMM via ``torch._scaled_mm``:
  weights pre-quantized with per-output-channel scales (static range
  witness), activations quantized per-row with dynamic scales (the
  runtime witness), fp32 accumulation, output cast back to the incoming
  dtype (``cutile_kernels.fp8_rowwise_forward``, the unified numerics).
* ``nvfp4`` — falls back to fp8 until the tile-stage lowerer supplies a
  block-scaled kernel (its swap row reads ``[fp8_rowwise]``).
* ``bf16`` / ``bf16_unknown`` — left untouched.

Returns the list of swapped module paths so measurement rows can record
exactly what changed. Certified-but-unapplied work rides the same list
as sentinel rows (see ``apply_plan``) so plan coverage is never silent.
"""

from __future__ import annotations

import torch
import torch.nn as nn

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from cutile_kernels import (  # single authority for tile/format numerics
    FP8_RUNGS,
    cutile_linear_gelu_forward,
    fp8_rowwise_forward,
    quantize_rowwise_fp8,
    tile_eligible,
)
from pair_analysis_common import SELF_ATTR, site_owner  # plan-site grammar authority


class Fp8RowwiseLinear(nn.Module):
    """Buffer holder over ``cutile_kernels`` fp8 rowwise numerics."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        w8, scale = quantize_rowwise_fp8(linear.weight.data)
        self.register_buffer("weight_fp8", w8)
        self.register_buffer("weight_scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.data.clone())
        else:
            self.bias = None
        self.out_features = linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Out-dtype divergence with the old inline body is resolved inside
        # fp8_rowwise_forward (casts back to x.dtype, the live round path).
        return fp8_rowwise_forward(x, self.weight_fp8, self.weight_scale, self.bias)


class CuTileLinearGelu(nn.Module):
    """One tile-stage region kernel: Linear + GELU epilogue, bf16, fp32 acc.

    Thin buffer holder over ``cutile_kernels.cutile_linear_gelu_forward``,
    which owns the row padding, launch, slice, and the one lazy kernel
    cache (the per-file ``_CUTILE_KERNEL`` cache this module used to keep
    is gone).
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.register_buffer("weight_t", linear.weight.data.t().contiguous().to(torch.bfloat16))
        if linear.bias is not None:
            self.register_buffer("bias_2d", linear.bias.data.to(torch.bfloat16).reshape(1, -1).contiguous())
        else:
            self.bias_2d = None
        self.out_features = linear.out_features
        self.in_features = linear.in_features

    @staticmethod
    def eligible(linear: nn.Linear) -> bool:
        return tile_eligible(linear.in_features, linear.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Out-dtype divergence with the old inline body is resolved inside
        # cutile_linear_gelu_forward (casts back to x.dtype, the live path).
        return cutile_linear_gelu_forward(x, self.weight_t, self.bias_2d)


def apply_plan(model: nn.Module, plan: dict) -> list[str]:
    """Swap certified sites; return the module paths swapped.

    Certified-but-unapplied work is returned in the same list as sentinel
    rows — the caller-compatible honest channel (one list of strings):

    * ``plan:<site>[unaddressable:no_self_attr_receiver]`` — an fp8 plan
      entry whose statement has no ``self.<attr>(...)`` receiver, so no
      module attribute can be addressed;
    * ``<path>.<attr>[skipped:not_tile_divisible]`` — a chain-certified
      Linear that fails tile eligibility (it may still be swapped to fp8
      below if the site also carries an fp8 rung).
    """

    swapped: list[str] = []
    fp8_targets: set[tuple[str, str]] = set()
    for entry in plan.get("plan", []):
        if entry.get("rung") not in FP8_RUNGS:
            continue
        owner = site_owner(entry.get("site", ""))
        match = SELF_ATTR.search(entry.get("statement", ""))
        if owner and match:
            fp8_targets.add((owner, match.group(1)))
        else:
            # certified rung the applier cannot address: recorded, not silent
            swapped.append(f"plan:{entry.get('site', '?')}[unaddressable:no_self_attr_receiver]")
    # Fused chains take precedence over unfused fp8 on the same site: the
    # composed policy prefers the region kernel where a chain is proven.
    fused_targets: dict[tuple[str, str], dict] = {}
    for chain in plan.get("fused_chains", []):
        if chain.get("activation") in ("gelu", "quickgelu"):
            fused_targets[(chain["owner"], chain["linear_attr"])] = chain
    for path, module in model.named_modules():
        owner = type(module).__qualname__
        for (target_owner, attribute), chain in list(fused_targets.items()):
            linear = getattr(module, attribute, None)
            if owner == target_owner and isinstance(linear, nn.Linear):
                if not tile_eligible(linear.in_features, linear.out_features):
                    # chain certified, kernel shape misfit: leave the Linear
                    # in place (fp8 may still claim it) but record the miss
                    swapped.append(f"{path}.{attribute}[skipped:not_tile_divisible]")
                    continue
                setattr(module, attribute, CuTileLinearGelu(linear))
                act_attr = chain.get("activation_attr")
                if act_attr and hasattr(module, act_attr):
                    setattr(module, act_attr, nn.Identity())
                swapped.append(f"{path}.{attribute}[cutile_gelu]")
        for target_owner, attribute in fp8_targets:
            if owner == target_owner and isinstance(getattr(module, attribute, None), nn.Linear):
                setattr(module, attribute, Fp8RowwiseLinear(getattr(module, attribute)))
                swapped.append(f"{path}.{attribute}[fp8_rowwise]")
    return swapped
