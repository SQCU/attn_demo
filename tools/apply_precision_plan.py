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


_CUTILE_KERNEL = None


def _cutile_kernel():
    """Compile the fused GEMM+GELU tile kernel once (bf16 in/out, fp32 acc)."""

    global _CUTILE_KERNEL
    if _CUTILE_KERNEL is None:
        import cuda.tile as ct

        @ct.kernel
        def gemm_gelu(A, B, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
            bi = ct.bid(0)
            bj = ct.bid(1)
            acc = ct.zeros((tm, tn), dtype=ct.float32)
            for k in range(ct.num_tiles(A, axis=1, shape=(tm, tk))):
                a = ct.load(A, index=(bi, k), shape=(tm, tk))
                b = ct.load(B, index=(k, bj), shape=(tk, tn))
                acc = ct.mma(a, b, acc)
            x = ct.astype(acc, ct.float32)
            g = 0.5 * x * (1.0 + ct.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
            ct.store(C, index=(bi, bj), tile=ct.astype(g, ct.bfloat16))

        @ct.kernel
        def gemm_bias_gelu(A, B, Bias, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
            bi = ct.bid(0)
            bj = ct.bid(1)
            acc = ct.zeros((tm, tn), dtype=ct.float32)
            for k in range(ct.num_tiles(A, axis=1, shape=(tm, tk))):
                a = ct.load(A, index=(bi, k), shape=(tm, tk))
                b = ct.load(B, index=(k, bj), shape=(tk, tn))
                acc = ct.mma(a, b, acc)
            bias = ct.astype(ct.load(Bias, index=(0, bj), shape=(1, tn)), ct.float32)
            x = ct.astype(acc, ct.float32) + bias
            g = 0.5 * x * (1.0 + ct.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
            ct.store(C, index=(bi, bj), tile=ct.astype(g, ct.bfloat16))

        _CUTILE_KERNEL = (ct, gemm_gelu, gemm_bias_gelu)
    return _CUTILE_KERNEL


class CuTileLinearGelu(nn.Module):
    """One tile-stage region kernel: Linear + GELU epilogue, bf16, fp32 acc.

    Capacity discipline at the row axis: M pads up to the tile multiple,
    the dead tail is sliced off after the kernel (rows are independent).
    """

    TM, TN, TK = 128, 128, 64

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.register_buffer("weight_t", linear.weight.data.t().contiguous().to(torch.bfloat16))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.data.to(torch.bfloat16))
            self.register_buffer("bias_2d", linear.bias.data.to(torch.bfloat16).reshape(1, -1).contiguous())
        else:
            self.bias = None
        self.out_features = linear.out_features
        self.in_features = linear.in_features

    @staticmethod
    def eligible(linear: nn.Linear) -> bool:
        return (
            linear.in_features % CuTileLinearGelu.TK == 0
            and linear.out_features % CuTileLinearGelu.TN == 0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ct, kernel, bias_kernel = _cutile_kernel()
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).to(torch.bfloat16)
        rows = flat.shape[0]
        padded = (rows + self.TM - 1) // self.TM * self.TM
        if padded != rows:
            buffer = flat.new_zeros((padded, flat.shape[1]))
            buffer[:rows] = flat
            flat = buffer
        out = torch.empty((padded, self.out_features), device=flat.device, dtype=torch.bfloat16)
        grid = (padded // self.TM, self.out_features // self.TN, 1)
        if self.bias is None:
            ct.launch(torch.cuda.current_stream(), grid, kernel, (flat, self.weight_t, out, self.TM, self.TN, self.TK))
        else:
            ct.launch(
                torch.cuda.current_stream(), grid, bias_kernel,
                (flat, self.weight_t, self.bias_2d, out, self.TM, self.TN, self.TK),
            )
        out = out[:rows]
        return out.reshape(*shape[:-1], self.out_features)


def apply_plan(model: nn.Module, plan: dict) -> list[str]:
    """Swap certified sites; return the module paths swapped."""

    fp8_targets: set[tuple[str, str]] = set()
    for entry in plan.get("plan", []):
        if entry.get("rung") not in ("fp8_e4m3", "nvfp4"):
            continue
        owner = entry.get("site", "").split(":")[-1].split(".")[0]
        match = SELF_ATTR.search(entry.get("statement", ""))
        if owner and match:
            fp8_targets.add((owner, match.group(1)))
    # Fused chains take precedence over unfused fp8 on the same site: the
    # composed policy prefers the region kernel where a chain is proven.
    fused_targets: dict[tuple[str, str], dict] = {}
    for chain in plan.get("fused_chains", []):
        if chain.get("activation") in ("gelu", "quickgelu"):
            fused_targets[(chain["owner"], chain["linear_attr"])] = chain
    swapped: list[str] = []
    for path, module in model.named_modules():
        owner = type(module).__qualname__
        for (target_owner, attribute), chain in list(fused_targets.items()):
            linear = getattr(module, attribute, None)
            if owner == target_owner and isinstance(linear, nn.Linear):
                if CuTileLinearGelu.eligible(linear):
                    setattr(module, attribute, CuTileLinearGelu(linear))
                else:
                    continue
                act_attr = chain.get("activation_attr")
                if act_attr and hasattr(module, act_attr):
                    setattr(module, act_attr, nn.Identity())
                swapped.append(f"{path}.{attribute}[cutile_gelu]")
        for target_owner, attribute in fp8_targets:
            if owner == target_owner and isinstance(getattr(module, attribute, None), nn.Linear):
                setattr(module, attribute, Fp8RowwiseLinear(getattr(module, attribute)))
                swapped.append(f"{path}.{attribute}[fp8_rowwise]")
    return swapped
