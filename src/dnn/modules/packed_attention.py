"""SIMD row attention for ragged training packs, with no square workspace."""
from functools import cache
from pathlib import Path

import mlx.core as mx


@cache
def _kernel(reverse):
    name = "packed_attend_reverse" if reverse else "packed_attend"
    inputs = ["qkv","edges"]+(["state","dy"] if reverse else [])
    return mx.fast.metal_kernel(name=name,input_names=inputs,
        output_names=["result" if reverse else "state"],
        source=Path(__file__).with_name("metal").joinpath(name+".metal").read_text())


def attend(qkv, position, stops, window):
    _,heads,n,d = qkv.shape
    index = mx.arange(n,dtype=mx.int32)
    begin = mx.maximum(index-position,index-window+1)
    stop = mx.array([*stops,n])[mx.cumsum((position==0).astype(mx.int32))-1]
    edges = mx.stack([begin,mx.minimum(stop,index+window)],axis=-1)
    launch = dict(grid=(n*heads*32,1,1),threadgroup=(256,1,1),
                  template=[("H",heads),("D",d)])

    @mx.custom_function
    def forward(x):
        return _kernel(False)(inputs=[x,edges],output_shapes=[(heads,n,d+1)],
                              output_dtypes=[mx.float32],**launch)[0]

    @forward.vjp
    def reverse(x,dy,state):
        return _kernel(True)(inputs=[x,edges,state,dy],output_shapes=[x.shape],
                             output_dtypes=[x.dtype],**launch)[0]

    return forward(qkv)[None,:,:,:d].astype(qkv.dtype)
