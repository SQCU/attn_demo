"""Apply an inferred precision plan to a live module tree.

General applier: a plan entry addresses ``owner Class`` + ``self.<attr>``
(from its site and statement); every instance of that class in the model
whose ``<attr>`` is an ``nn.Linear`` is replaced according to the rung:

* ``fp8_e4m3`` — rowwise-scaled fp8 GEMM via ``torch._scaled_mm``:
  weights pre-quantized with per-output-channel scales (static range
  witness), activations quantized per-row with dynamic scales (the
  runtime witness), fp32 accumulation, output in the incoming dtype.
* ``nvfp4`` — falls back to fp8 until the tile-stage lowerer supplies a
  block-scaled kernel; flagged in the report.
* ``bf16`` / ``bf16_unknown`` — left untouched.

Returns the list of swapped module paths so measurement rows can record
exactly what changed.
"""

from __future__ import annotations

import re

import torch
import torch.nn as nn

FP8_MAX = 448.0
SELF_ATTR = re.compile(r"self\.([A-Za-z_][A-Za-z_0-9]*)\(")


class Fp8RowwiseLinear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        weight = linear.weight.data
        amax = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8).float()
        scale = amax / FP8_MAX
        self.register_buffer("weight_fp8", (weight / scale).to(torch.float8_e4m3fn))
        self.register_buffer("weight_scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.data.clone())
        else:
            self.bias = None
        self.out_features = linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-6).float()
        scale = amax / FP8_MAX
        quant = (flat / scale.to(flat.dtype)).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            quant,
            self.weight_fp8.t(),
            scale_a=scale,
            scale_b=self.weight_scale.t(),
            out_dtype=x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
        )
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*shape[:-1], self.out_features)


def apply_plan(model: nn.Module, plan: dict) -> list[str]:
    """Swap certified sites; return the module paths swapped."""

    targets: set[tuple[str, str]] = set()
    for entry in plan.get("plan", []):
        if entry.get("rung") not in ("fp8_e4m3", "nvfp4"):
            continue
        owner = entry.get("site", "").split(":")[-1].split(".")[0]
        match = SELF_ATTR.search(entry.get("statement", ""))
        if owner and match:
            targets.add((owner, match.group(1)))
    swapped: list[str] = []
    for path, module in model.named_modules():
        owner = type(module).__qualname__
        for target_owner, attribute in targets:
            if owner == target_owner and isinstance(getattr(module, attribute, None), nn.Linear):
                setattr(module, attribute, Fp8RowwiseLinear(getattr(module, attribute)))
                swapped.append(f"{path}.{attribute}")
    return swapped
