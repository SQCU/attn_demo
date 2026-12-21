"""Source-side transforms. Only the nondefault ordinal/value pairs cross
into the shared grammar. No learned fit or sample selection happens here.
"""
from __future__ import annotations

from functools import lru_cache
from bisect import bisect_right
from itertools import accumulate
from math import prod
from typing import NamedTuple

import torch

from .enclosure import native
from .dataset_service import cpu_tensor_byte_view
from .finite_schedule import ScheduleCursor, dyadic_product_schedule, schedule_morton_ranks
from .jpeg_defaults import ORDER, BODIES


def pairs(rows):
    if not len(rows):
        return torch.empty((0,2),dtype=torch.int64)
    return torch.frombuffer(rows.packed(),dtype=torch.int64).view(-1,2)


def relation(rows):
    data = rows.to(dtype=torch.int64,device="cpu").contiguous()
    return native().Relation(cpu_tensor_byte_view(data).view)


def ordered(rows):
    return relation(rows[torch.argsort(rows[:,0])])


def partition(rows, edges):
    """Emit ascending nonempty ordinals relative to each public interval."""
    rows = rows[torch.argsort(rows[:,0])]
    splits = torch.searchsorted(rows[:,0].contiguous(),torch.tensor(edges)).tolist()
    out = []
    for start,i,j in zip(edges,splits,splits[1:]):
        part = rows[i:j]
        part[:,0] -= start
        out.append(relation(part))
    return tuple(out)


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


@lru_cache(maxsize=32)
def spatial_schedule(extents):
    return dyadic_product_schedule(torch.tensor(extents,dtype=torch.int64),0)


def morton_blocks(blocks, shape, inverse=False):
    """Only distinct present blocks enter the product schedule."""
    distinct,index = torch.unique_consecutive(blocks,return_inverse=True)
    schedule = spatial_schedule(shape)
    if inverse:
        y,x = ScheduleCursor(schedule).coordinates(distinct).unbind(1)
        return (y*shape[1]+x)[index]
    coords = torch.stack((distinct//shape[1],distinct%shape[1]),dim=1)
    return schedule_morton_ranks(coords,schedule)[index]


@lru_cache(maxsize=1)
def dct_order():
    indices = morton_blocks(torch.arange(64),(8,8))
    return indices,torch.argsort(indices)


class DCT(NamedTuple):
    height: int
    width: int
    planes: tuple

    @classmethod
    def layout(cls, order, fields):
        h,w,planes = native().jpeg_geometry(order,fields)
        return cls(h,w,tuple(planes))

    @property
    def roots(self):
        return tuple(accumulate(map(prod,self.planes),initial=0))

    @property
    def edges(self):
        # MSB-first product ranks 0, 0..3, 0..15 and 0..63 cover the
        # nested low-frequency squares in every quantized DCT block.
        return tuple(self.roots[-1]*i for i in (0,1,4,16,64))

    @property
    def shape(self):
        edges = self.edges
        return tuple((b-a,32767,32768) for a,b in zip(edges,edges[1:]))

    def analyze(self, coefficients):
        order,_ = dct_order()
        chunks = []
        for start,plane,rows in zip(self.roots,self.planes,coefficients):
            idx,value = pairs(rows).unbind(1)
            block = start+morton_blocks(idx//64,plane)
            pos = order[idx%64]*self.roots[-1]+block
            chunks.append(torch.stack((pos,value),dim=1))
        return partition(torch.cat(chunks),self.edges)

    def address(self,depth,site):
        orientation,block = divmod(self.edges[depth]+site,self.roots[-1])
        channel = bisect_right(self.roots,block)-1
        shape = self.planes[channel]
        xy = ScheduleCursor(spatial_schedule(shape)).coordinate(block-self.roots[channel])
        vu = ScheduleCursor(spatial_schedule((8,8))).coordinate(orientation)
        return f"JPEG component {channel} block(y,x)={xy} DCT(v,u)={vu}"

    def synthesize(self, sections):
        _,orientation = dct_order()
        chunks = []
        for start,section in zip(self.edges,sections):
            chunk = pairs(section)
            chunk[:,0] += start
            chunks.append(chunk)
        index,values = torch.cat(chunks).unbind(1)
        roots = self.roots
        block = index%roots[-1]
        coeff = orientation[index//roots[-1]]
        result = []
        for begin,end,plane in zip(roots,roots[1:],self.planes):
            take = (block >= begin) & (block < end)
            b = morton_blocks(block[take]-begin,plane,True)
            pos = 64*b+coeff[take]
            result.append(ordered(torch.stack((pos,values[take]),dim=1)))
        return result


def signed_bytes(data, stride):
    if not data:
        return ()
    x = torch.frombuffer(bytearray(data),dtype=torch.uint8)
    if stride:
        x[stride:] ^= x[:-stride].clone()
    live = x.nonzero().flatten()
    values = x.view(torch.int8)[live]
    return (relation(torch.stack((live,values),dim=1)),)


def restore_bytes(rows, count, stride):
    if not count:
        return b""
    pos,value = pairs(rows[0]).unbind(1)
    x = torch.zeros(count,dtype=torch.int8)
    x[pos] = value.to(torch.int8)
    gap = stride
    while 0 < gap < count:
        x[gap:] ^= x[:-gap].clone()
        gap *= 2
    return bytes(cpu_tensor_byte_view(x).view)
