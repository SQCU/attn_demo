"""Interpret already quantized DCT blocks and finite chirplet parameter tables."""
from __future__ import annotations
from math import prod
from typing import NamedTuple

import torch

from .dataset_service import cpu_tensor_byte_view
from .parametric_chirplet_codec import CHIRPLET_HEADER, ChirpletParameterFields, chirplet_field_widths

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


class AtomTable(NamedTuple):
    """A finite chart with frozen slot names and two nested precision passes.

    Slot identity is the source position. No continuous refit, energy sort,
    inferred spatial containment, or extra atom bitmap is involved.
    """
    rank: int
    channels: int
    count: int

    @staticmethod
    def defaults():
        return bytes(2),CHIRPLET_HEADER.pack(b"CHP1",1,1,8,0,1,0.125,0.)

    @classmethod
    def read(cls,layout):
        (temporal,law),header = layout
        tag,r,c,bits,residual,count,_,_ = CHIRPLET_HEADER.unpack(header)
        if tag!=b"CHP1" or not r or not c or bits!=8 or residual:
            raise ValueError("expected an 8-bit CHP1 table without a residual quantizer")
        if temporal>r or law not in (0,1) or (law and temporal):
            raise ValueError("inconsistent CHP1 presentation")
        return cls(r,c,count)

    @property
    def widths(self):
        return chirplet_field_widths(self.rank,self.channels)

    @property
    def sizes(self):
        bounds = 4*sum(self.widths)
        return 4*self.rank,bounds,bounds

    def products(self):
        if not self.count:
            return
        axes = Axis.linked("nibble",(-1,0)),Axis.fixed("slot",self.count)
        for k,width in enumerate(self.widths[:-2]):
            if width:
                field = Axis.fixed(ChirpletParameterFields._fields[k],width)
                yield Product("CHP",(*axes,field),1,("parameter",),(15,0),instance=k)
        yield Product("CHP",axes,self.channels,("real","imag"),(15,0),instance=5)

    def transfer(self,cursor,raw=None):
        """Read or write bounded strips of the existing scalar table."""
        width = sum(self.widths)
        if not cursor.reading and len(raw)!=width*self.count:
            raise ValueError("incorrect CHP1 parameter count")
        if not self.count:
            return b""
        data = (torch.zeros((self.count,width),dtype=torch.uint8) if cursor.reading
                else torch.frombuffer(bytearray(raw),dtype=torch.uint8).view(self.count,width))
        products = tuple(self.products())
        limit = max(1,(1<<16)//width)
        for start in range(0,self.count,limit):
            rows = data[start:start+limit]
            offset = 0
            for p in products:
                tail = p.storage[2:]
                size = rows.size(0)
                stop = offset+prod(tail)
                values = rows[:,offset:stop].view(1,size,*tail)
                for stage,shift in enumerate((4,0)):
                    origin = (stage,start)+(0,)*(len(p.axes)-2)
                    if cursor.reading:
                        digits = torch.zeros(values.shape,dtype=torch.int64)
                        cursor.strip(p,origin,digits)
                        values.bitwise_or_((digits<<shift).byte())
                    else:
                        digits = ((values>>shift)&15).long().contiguous()
                        cursor.strip(p,origin,digits)
                offset = stop
        if cursor.reading:
            return bytes(cpu_tensor_byte_view(data).view)
