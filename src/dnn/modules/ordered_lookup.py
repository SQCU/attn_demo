"""Table lookup with deterministic adjoints at repeated and colliding keys."""
from functools import cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


@cache
def _kernel():
    return mx.fast.metal_kernel(name="lookup_reverse",input_names=["ids","order","updates"],
        output_names=["sums"],source=Path(__file__).with_name("metal").joinpath("lookup_reverse.metal").read_text())


def lookup(weights, indices):
    @mx.custom_function
    def select(w):
        return w[indices]

    @select.vjp
    def reverse(w,dy,_):
        rows,d = w.shape
        n = indices.size
        dtype = mx.uint32 if rows*n <= 1<<32 else mx.uint64
        ids = indices.reshape(-1)
        order = mx.argsort(ids.astype(dtype)*n+mx.arange(n,dtype=dtype))
        return _kernel()(inputs=[ids,order,dy],template=[("D",d)],init_value=0.,
                         grid=(d,n,1),threadgroup=(min(256,d),1,1),
                         output_shapes=[w.shape],output_dtypes=[w.dtype])[0]
    return select(weights)


class TokenTable(nn.Embedding):
    def __call__(self, ids):
        return lookup(self.weight,ids)
