"""Contract a finite Haar product at a requested set of supports.

Subtrees whose internal details cannot reach the requested row set need
only their scaling coefficient. Compute its numerator exactly from RGB
before the first rounding. This is a pruned evaluation of the transform.
"""
from __future__ import annotations

import ctypes as ct
from functools import cache, lru_cache
from pathlib import Path

import torch

from .finite_axes import butterfly_fold, butterfly_unfold


class Axis:
    def __init__(self, order, base, depth, focus, tile):
        # Each retained split contributes one detail to the packed axis.
        # The leftmost leaf stores the parent, the right child the detail.
        edge = 1 << order
        unit = edge >> focus
        lo, hi = tile*unit, (tile+1)*unit
        starts = {0, edge}
        active = []
        for level in range(1, depth+1):
            span = edge >> (level-1)
            a,b = (0, edge) if level <= base else (lo, hi)
            active.append(tuple(range(a//span*span, b, span)))
            starts.update(i+span//2 for i in active[-1])
        self.edges = torch.tensor(sorted(starts), dtype=torch.int32)
        leaf = {x:i for i,x in enumerate(sorted(starts))}
        storage, ids = [0], [0]
        self.bands = [(0,)]
        self.fold = []
        for level, start in enumerate(active):
            span = edge >> level
            right = [leaf[i+span//2] for i in start]
            self.fold.append((torch.tensor([leaf[i] for i in start]), torch.tensor(right)))
            storage.extend(right)
            detail = tuple((1 << level)+i//span for i in start)
            self.bands.append(detail)
            ids.extend(detail)
        self.ordinal = tuple(ids)
        self.packed = {x:i for i,x in enumerate(ids)}
        self.read = torch.tensor(storage)
        self.write = self.read.argsort()
        self.length = self.edges.diff().long()

    def forward(self, z, axis):
        for i,j in reversed(self.fold):
            smooth, detail = butterfly_fold(z.index_select(axis, i), z.index_select(axis, j))
            z.index_copy_(axis, i, smooth)
            z.index_copy_(axis, j, detail)
        return z.index_select(axis, self.read)

    def inverse(self, z, axis):
        z = z.index_select(axis, self.write)
        for i,j in self.fold:
            left, right = butterfly_unfold(z.index_select(axis, i), z.index_select(axis, j))
            z.index_copy_(axis, i, left)
            z.index_copy_(axis, j, right)
        return z

    def observed(self, length):
        return self.edges.clamp_max(length).diff().long()


@lru_cache(64)
def axis_plan(order, base, depth, focus, tile):
    return Axis(order, base, depth, focus, tile)


@cache
def _kernel():
    path = Path(__file__).with_name("live_guest")/"build"/"haar_pixels.so"
    op = ct.CDLL(str(path)).haar_numerators
    op.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
    op.restype = None
    return op


class Cover:
    """A finite union of requested products. No other temporal frames are cached."""
    def __init__(self, shape):
        self.shape = shape
        self.y, self.x = shape.axes()
        self.lengths = self.y.observed(shape.height), self.x.observed(shape.width)
        self.counts = torch.outer(*self.lengths).unsqueeze(-1)
        self.scale = torch.outer(self.y.length, self.x.length).double().sqrt_().unsqueeze(-1)

    def project(self, frames):
        # Consume the actual native pixels immediately, before the next draw.
        raw = torch.empty((self.shape.samples,*self.scale.shape[:2],4), dtype=torch.int64)
        for out, rgba in zip(raw, frames, strict=True):
            h,w,channels = rgba.shape
            if (h,w,channels) != (self.shape.height, self.shape.width, 4):
                raise ValueError("unexpected framebuffer extent")
            address = rgba.data_ptr() if isinstance(rgba,torch.Tensor) else rgba.ctypes.data
            _kernel()(address, w,h, self.y.edges.data_ptr(),out.shape[0],
                      self.x.edges.data_ptr(),out.shape[1],out.data_ptr())
        self.moments = raw
        rgb = (raw[..., :3]-128*self.counts)/self.scale
        r,g,b = rgb.unbind(-1)
        y = (r+2*g+b)*0.25
        signal = torch.stack((y, (r-b)*0.5, g-y), -1)
        return self.x.forward(self.y.forward(signal,1),2)

    def inverse(self, z):
        signal = self.y.inverse(self.x.inverse(z,2),1)/self.scale
        y,co,cg = signal.unbind(-1)
        return (torch.stack((y-cg+co,y+cg,y-cg-co),-1)+128).clamp_(0,255)

    def frames(self, rgb):
        for frame in rgb:
            for dim,length in enumerate(self.lengths):
                frame = torch.repeat_interleave(frame,length,dim=dim)
            yield frame

    def sse(self, rgb):
        """Exact evaluation over the whole unpadded field for a leafwise inverse."""
        terms = rgb*(rgb*self.counts - 2*self.moments[..., :3])
        return float(terms.sum()+self.moments[..., 3].sum())
