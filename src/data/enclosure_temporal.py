"""Finite chirplet analysis and synthesis for a declared time axis.

The support of an atom is a dyadic region of windows and its frequency
is a separate signed bin. A ragged last window contributes only the bins
it actually has. No ordering or rank arithmetic is done by the transform.
"""
from __future__ import annotations

from functools import lru_cache
from math import isqrt, sqrt
from typing import NamedTuple

from .finite_axes import (CHIRP_RATE_Q16_DENOMINATOR, analyze_blocks, synthesize_blocks,
                          synthesize_time_at, fold_windows, unfold_windows)
from .enclosure_order import Axis, Product, signed_bin

MOTION_RATE = CHIRP_RATE_Q16_DENOMINATOR
AUDIO_RATE = CHIRP_RATE_Q16_DENOMINATOR//2


@lru_cache(maxsize=32)
def _bins(n):
    # Signed zero, -1, +1, ... . This is the local Fourier chart only.
    import torch
    return torch.tensor([signed_bin(i)%n for i in range(n)])


@lru_cache(maxsize=32)
def _options(n,rate):
    import torch
    return torch.tensor([n]),rate,1


@lru_cache(maxsize=32)
def _carrier(n,rate):
    import torch
    ones = torch.ones((1,n,1),dtype=torch.float64)
    return analyze_blocks(ones,*_options(n,rate),centered=False)[0,:,0]


class Lattice(NamedTuple):
    length: int
    rate: int

    @property
    def span(self):
        # Balance time and frequency depths. Keep the existing 256-sample
        # ceiling on the local FFT, never on the time hierarchy or release.
        n = self.length
        return min(n,256,1<<(((n-1).bit_length()+1)//2))

    @property
    def windows(self):
        return (self.length+self.span-1)//self.span

    @property
    def scale(self):
        # Unitary local inverse followed by a row of the window inverse.
        return 1<<isqrt(2*self.span*self.windows).bit_length()

    def groups(self):
        full,tail = divmod(self.length,self.span)
        yield 0,full,self.span
        if tail:
            yield full,1,tail

    def bands(self):
        """Rectangles whose union has exactly length temporal locations."""
        full,tail = divmod(self.length,self.span)
        if tail:
            yield full+1,0,tail
        yield full,tail,self.span

    def products(self,family,space,channels,cap,*,carrier=False):
        f = Axis.centered(self.span)
        bounds = cap,cap
        for count,lo,hi in self.bands():
            t = Axis.folded("time",count)
            if carrier and lo==0:
                # The smooth real pivot is already the appearance. There
                # is no site, zero or filler for it in the motion domain.
                center = f._replace(stop=1)
                if count>1:
                    yield Product(family,(t._replace(first=1),center,*space),
                                  channels,("real",),bounds,1)
                yield Product(family,(t,center,*space),channels,("imag",),bounds,1)
                lo = 1
            if lo<hi:
                yield Product(family,(t,f._replace(first=lo,stop=hi),*space),
                              channels,("real","imag"),bounds,1)

    def analyze(self,x,carrier):
        # Transform strips have shape (time, *support, channel). The local
        # dense FFT is bounded by the analysis strip, never a mask of sites.
        import torch
        pieces = []
        for first,count,n in self.groups():
            s = x.narrow(0,first*self.span,count*n).reshape(count,n,-1)
            spectrum = analyze_blocks(s,*_options(n,self.rate),centered=False)
            if carrier:
                g = _carrier(n,self.rate)
                a = spectrum[:,0].real/g[0].real
                spectrum -= g[None,:,None]*a[:,None,:]
                spectrum[:,0].real.copy_(a)
            pieces.append(spectrum.index_select(1,_bins(n)))
        for count,lo,hi in self.bands():
            local = [s[:,lo:hi] for s in pieces if s.size(1)>=hi]
            z = fold_windows(local[0] if len(local)==1 else torch.cat(local))
            q = torch.view_as_real(z.reshape(count,hi-lo,*x.shape[1:])).transpose(-1,-2)
            yield lo,q

    def write(self,transfer,products,start,samples,scale,appearance=None):
        for lo,q in self.analyze(samples,appearance is not None):
            if appearance is not None and not lo:
                # Normalize the smooth pivot back into the units of a still
                # image, so repeating it for any duration keeps that field.
                image,unit = appearance
                store(transfer,image,start,q[0,0,...,:1,:]/sqrt(self.windows),unit)
            for p in products:
                t,f = p.axes[:2]
                if not lo<=f.first<lo+q.size(1):
                    continue
                v = q[t.first:,f.first-lo:f.last-lo]
                if len(p.components)==1:
                    i = int(p.components[0]=="imag")
                    v = v[...,i:i+1,:]
                store(transfer,p,(t.first,f.first,*start),v,scale)

    def read(self,transfer,products,start,shape,scale,base=None,positions=None):
        import torch
        pieces = []
        for count,lo,hi in self.bands():
            strip = torch.zeros((count,hi-lo,*shape[:-1],2,shape[-1]),dtype=torch.int64)
            for p in products:
                t,f = p.axes[:2]
                if not lo<=f.first<hi or not transfer.occupied(p):
                    continue
                target = strip[t.first:,f.first-lo:f.last-lo]
                if len(p.components)==1:
                    i = int(p.components[0]=="imag")
                    target = target[...,i:i+1,:]
                data = target if target.is_contiguous() else torch.zeros_like(target,memory_format=torch.contiguous_format)
                transfer.strip(p,(t.first,f.first,*start),data)
                if data is not target:
                    target.copy_(data)
            values = strip.double()/scale
            if base is not None and lo==0:
                values[0,0,...,0,:] = base*sqrt(self.windows)
            z = torch.complex(values[...,0,:],values[...,1,:])
            pieces.append(unfold_windows(z.reshape(count,hi-lo,-1)))
        result = torch.empty((self.length if positions is None else len(positions),*shape),
                             dtype=torch.float64)
        for first,count,n in self.groups():
            ranks = [v.narrow(0,first,count) for v in pieces if v.size(0)>first]
            ordered = ranks[0] if len(ranks)==1 else torch.cat(ranks,1)
            spectrum = torch.empty_like(ordered)
            spectrum.index_copy_(1,_bins(n),ordered)
            offset = 0
            if base is not None:
                offset = spectrum[:,:1].real.clone()
                spectrum[:,0].real.zero_()
            if positions is None:
                y = synthesize_blocks(spectrum,*_options(n,self.rate),centered=False)
                result.narrow(0,first*self.span,count*n).copy_((y+offset).reshape(-1,*shape))
            else:
                # Positions are output requests. They are never an encoding
                # clock or an availability key. Continue the first/last
                # local series for requests outside the observation.
                spectrum = torch.fft.fftshift(spectrum,dim=1)
                blocks = (positions//self.span).long().clamp(0,self.windows-1)
                for j in range(count):
                    take = blocks==first+j
                    t = positions[take]-(first+j)*self.span
                    if len(t):
                        y = synthesize_time_at(spectrum[j],t,self.rate)
                        result[take] = (y+offset[j]).reshape(-1,*shape)
        return result


def store(transfer,product,origin,value,scale):
    import torch
    q = (value*scale).round().to(torch.int64).contiguous()
    transfer.strip(product,origin,q)
