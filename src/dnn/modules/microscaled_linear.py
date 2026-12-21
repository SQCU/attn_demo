"""Forward NVFP4 on a full local shard, with MXFP8 products in the VJP."""
from __future__ import annotations

from functools import cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


@cache
def _quantizer():
    return mx.fast.metal_kernel(name="feature_mx8",
        input_names=["values","seed"],output_names=["codes","scales"],
        source=Path(__file__).with_name("metal").joinpath("mx_features.metal").read_text())


def nv_operand(a):
    return mx.dequantize(*mx.quantize(a,group_size=16,mode="nvfp4"),
                         mode="nvfp4",dtype=mx.bfloat16)


def _reverse_factor(a):
    # Recover what participated in forward before changing the reduction
    # direction. Original FP32/BF16 values cannot substitute for that operand.
    effective = nv_operand(a)
    n,k = effective.shape
    seed = mx.random.randint(0,1<<30,(1,),dtype=mx.uint32)
    codes,scales = _quantizer()(inputs=[effective,seed],
        grid=(n*k,1,1),threadgroup=(256,1,1),
        output_shapes=[(n,k),(n,k//32)],output_dtypes=[mx.uint8,mx.uint8])
    return codes.view(mx.uint32),scales


@mx.custom_function
def nv_product(x, weight):
    # No tensor-wide amax. The last axis is local input features on both sides.
    return mx.qqmm(x,weight,group_size=16,mode="nvfp4")


@nv_product.vjp
def _adjoint(primals, cotangent, _):
    x,w = primals
    # The output cotangent has rows (token, output features). Freeze its
    # MXFP8 rounding before transposing. Requantizing g.T or x.T would let
    # unscored tokens set the scale for an earlier outer product.
    packed = mx.quantize(cotangent.astype(mx.bfloat16),group_size=32,mode="mxfp8")
    g = mx.dequantize(*packed,mode="mxfp8",dtype=mx.bfloat16)
    dx = mx.quantized_matmul(g,*_reverse_factor(w),transpose=False,mode="mxfp8")
    dw = mx.quantized_matmul(g.T,*_reverse_factor(x),transpose=False,mode="mxfp8")
    return dx,dw


class MicroscaledLinear(nn.Module):
    """Store unit-scale master operands and apply the global fan-in separately."""
    def __init__(self, fan_in, local_in, local_out):
        super().__init__()
        self.weight = mx.random.uniform(-1.,1.,(local_out,local_in),dtype=mx.bfloat16)
        self.scale = fan_in**-0.5

    def product(self, x):
        return nv_product(x.astype(mx.bfloat16),self.weight)

    def refresh(self, split=None):
        """Once per weight version. No input activation enters the gain."""
        w = nv_operand(self.weight).astype(mx.float32)*self.scale
        n = mx.sum(mx.square(w),axis=-1)
        length = mx.sqrt(n if split is None else split.combine(n))
        self._gain = mx.stop_gradient(self.scale/length)
        errors = mx.stack([mx.max(mx.abs(length-1)),
                           mx.max(mx.abs((length/self.scale)*self._gain-1))])
        mx.eval(self._gain,errors)
        return errors

    @property
    def gain(self):
        return self._gain

    def __call__(self, x):
        return self.product(x)*self.gain


@mx.compile
def swiglu_epilogue(gate, up, gate_gain, up_gain):
    """Share the pointwise pass over both unit-scale accumulator tiles."""
    return nn.silu(gate*gate_gain)*(up*up_gain)
