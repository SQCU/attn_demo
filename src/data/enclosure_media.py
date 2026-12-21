"""JPEG source interpretation. The file library exposes sparse, quantized
DCT rows. Block positions are anchors. The two spectral axes refine.
"""
from __future__ import annotations
from typing import NamedTuple

from .enclosure import native
from .enclosure_order import Axis, Product
from .jpeg_defaults import ORDER, BODIES


def jpeg_defaults(order):
    """Insertion of an APP or COM field leaves unrelated defaults in scope."""
    by_tag = {}
    for tag,body in zip(ORDER,BODIES):
        by_tag.setdefault(tag,[]).append(body)
    used, fields = {}, []
    for tag in order:
        n = used.get(tag,0)
        prior = by_tag.get(tag,())
        fields.append(prior[n] if n < len(prior) else b"")
        used[tag] = n+1
    return tuple(fields)+(b"",)*(1+2*order.count(b"\xda"))


class DCT(NamedTuple):
    height: int
    width: int
    planes: tuple

    @classmethod
    def layout(cls, order, fields):
        h,w,planes = native().jpeg_geometry(order,fields)
        return cls(h,w,tuple(planes))

    def products(self):
        for i,(h,w) in enumerate(self.planes):
            axes = (Axis.fixed("block_y",h),Axis.fixed("block_x",w),
                    Axis.spectral("v",8),Axis.spectral("u",8))
            yield Product("DCT",axes,1,("real",),(32767,32768),instance=i)
