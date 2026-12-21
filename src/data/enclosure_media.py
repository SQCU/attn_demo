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


def display_scan(markers,fields):
    """A display container for *edited* 8-bit quantized DCT coefficients.

    A source-optimized Huffman table can lack a newly introduced symbol.
    Keep frame dimensions, sampling, quantizers and color interpretation.
    Use the public sequential tables for the new scan. This changes no
    input header binding, coefficient, rank or token.
    """
    tags,segments = bytearray(),[]
    for tag,body in zip(markers,fields):
        if tag==0xdb or 0xe0<=tag<=0xef or tag==0xfe:
            tags.append(tag)
            segments.append(body)
        if tag in (0xc0,0xc1,0xc2):
            frame = body
    if frame[0]!=8:
        raise ValueError("display scan requires eight-bit components")
    components = frame[5]
    selectors = b"".join(bytes((frame[6+3*j],0x11 if j else 0)) for j in range(components))
    scan = bytes((components,))+selectors+b"\x00\x3f\x00"
    tags.extend((0xc0,0xc4,0xc4,0xc4,0xc4,0xda,0xd9))
    return bytes(tags),(*segments,frame,*BODIES[4:8],scan,b"",b"",b"",b"")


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
