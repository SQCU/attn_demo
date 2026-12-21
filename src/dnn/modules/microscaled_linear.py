"""Forward NVFP4 on a full local shard, with MXFP8 products in the VJP."""
from __future__ import annotations

from functools import cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


@cache
def _quantizer():
    return mx.fast.metal_kernel(name="reblock_mx8",
        input_names=["values","seed"],output_names=["codes","scales"],
        source=Path(__file__).with_name("metal").joinpath("mx_transpose.metal").read_text())


def _reverse_factor(a):
    # Recover what participated in forward *before* changing the reduction
    # direction. Original FP32/BF16 values cannot substitute for that operand.
    pair = mx.quantize(a,mode="nvfp4")
    effective = mx.dequantize(*pair,mode="nvfp4",dtype=mx.bfloat16)
    n,k = effective.shape
    seed = mx.random.randint(0,1<<30,(1,),dtype=mx.uint32)
    codes,scales = _quantizer()(inputs=[effective.T,seed],
        grid=(n*k,1,1),threadgroup=(256,1,1),
        output_shapes=[(k,n),(k,n//32)],output_dtypes=[mx.uint8,mx.uint8])
    return codes.view(mx.uint32),scales


@mx.custom_function
def nv_product(x, weight):
    return mx.qqmm(x,weight,mode="nvfp4")


@nv_product.vjp
def _adjoint(primals, cotangent, _):
    x,w = primals
    g = cotangent.astype(mx.bfloat16)
    # The gradient operand is dynamically quantized in the current direction.
    dx = mx.qqmm(g,*_reverse_factor(w),mode="mxfp8")
    dw = mx.qqmm(g.T,*_reverse_factor(x),mode="mxfp8")
    return dx,dw


class MicroscaledLinear(nn.Module):
    """Store unit-scale master operands and apply the global fan-in separately."""
    def __init__(self, fan_in, local_in, local_out):
        super().__init__()
        self.weight = mx.random.uniform(-1.,1.,(local_out,local_in),dtype=mx.bfloat16)
        self.scale = fan_in**-0.5

    def product(self, x):
        return nv_product(x.astype(mx.bfloat16),self.weight)

    def __call__(self, x):
        return self.product(x)*self.scale


@mx.compile
def swiglu_epilogue(gate, up, scale):
    """Share the pointwise pass over both unit-scale accumulator tiles."""
    return nn.silu(gate*scale)*(up*scale)
