"""Finite chirplet analysis and synthesis for a declared time axis.

The support of an atom is a dyadic region of windows and its frequency
is a separate signed bin. A ragged last window contributes only the bins
it actually has. No ordering or rank arithmetic is done by the transform.
"""
from __future__ import annotations

from functools import lru_cache
from math import isqrt, prod, sqrt
from typing import NamedTuple

from .finite_axes import (CHIRP_RATE_Q16_DENOMINATOR, analyze_blocks, synthesize_blocks,
                          synthesize_time_at, INVERSE_SQRT2)
from .enclosure_order import Axis, Product, signed_bin, native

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


@lru_cache(maxsize=128)
def _band(count,lo,hi,shape,planar):
    bins = _bins(hi).tolist() if planar else ()
    return native().WindowBand(count,lo,hi,prod(shape),shape[-1],INVERSE_SQRT2,bins)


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

    def _short(self,data,pieces,inverse):
        """Lower local DFTs through width four straight into the declared bands."""
        from .dataset_service import cpu_tensor_byte_view
        from .finite_axes import _one_window
        for first,count,n in self.groups():
            strip = data.narrow(0,first*self.span,count*n).contiguous()
            carrier = _carrier(n,self.rate).contiguous()
            phase = _one_window(n,self.rate,data.dtype,data.device,1 if inverse else -1)
            bins = _bins(n).tolist()
            bands = [(cpu_tensor_byte_view(piece).view,bins[lo:hi])
                     for piece,(_,lo,hi) in zip(pieces,self.bands(),strict=True) if hi<=n]
            native().short_window(cpu_tensor_byte_view(strip).view,cpu_tensor_byte_view(phase).view,
                                  cpu_tensor_byte_view(carrier).view,count,first,bands,inverse)

    def spectra(self,x,carrier,pcm,planar):
        # Transform strips have shape (time, *support, channel). The local
        # dense FFT is bounded by the analysis strip, never a mask of sites.
        import torch
        pieces = []
        for first,count,n in self.groups():
            if pcm is None:
                s = x.narrow(0,first*self.span,count*n).reshape(count,n,-1)
                spectrum = analyze_blocks(s,*_options(n,self.rate),centered=False)
            else:
                z = torch.empty((count,pcm.channels,n),dtype=torch.complex128)
                pcm.mix(x,first*self.span,z,False)
                spectrum = torch.fft.fft(z,norm="ortho")
                if planar:
                    pieces.append(spectrum)
                    continue
                spectrum = spectrum.transpose(1,2)
            if carrier:
                g = _carrier(n,self.rate)
                a = spectrum[:,0].real/g[0].real
                spectrum -= g[None,:,None]*a[:,None,:]
                spectrum[:,0].real.copy_(a)
            pieces.append(spectrum.index_select(1,_bins(n)))
        return pieces

    def write(self,transfer,products,start,samples,scale,appearance=None,*,pcm=None):
        import torch
        from .dataset_service import cpu_tensor_byte_view
        shape = samples.shape[1:] if pcm is None else (pcm.channels,)
        planar = pcm is not None and self.length%self.span==0
        short = appearance is not None and self.span<=4
        if short:
            pieces = [torch.empty((count,hi-lo,prod(shape)),dtype=torch.complex128)
                      for count,lo,hi in self.bands()]
            self._short(samples,pieces,False)
        else:
            pieces = self.spectra(samples,appearance is not None,pcm,planar)
        for j,(count,lo,hi) in enumerate(self.bands()):
            if short or planar:
                z = pieces[j]
            else:
                local = [s[:,lo:hi] for s in pieces if s.size(1)>=hi]
                z = local[0].contiguous() if len(local)==1 else torch.cat(local)
            view = cpu_tensor_byte_view(z)
            band = _band(count,lo,hi,shape,planar)
            band.rotate(view.view,False)
            if appearance is not None and not lo:
                # Row zero is the smooth pivot in both physical and logical order.
                image,unit = appearance
                base = z[0,0].real.reshape(shape).unsqueeze(-2)
                store(transfer,image,start,base/sqrt(self.windows),unit)
            for p in products:
                if lo<=p.axes[1].first<hi:
                    transfer.window(band,p,start,shape,view.view,scale)

    def read(self,transfer,products,start,shape,scale,base=None,positions=None,*,pcm=None):
        import torch
        from .dataset_service import cpu_tensor_byte_view
        planar = pcm is not None and self.length%self.span==0
        pieces = []
        for count,lo,hi in self.bands():
            dims = (count,prod(shape),hi) if planar else (count,hi-lo,prod(shape))
            z = torch.zeros(dims,dtype=torch.complex128)
            view = cpu_tensor_byte_view(z)
            band = _band(count,lo,hi,shape,planar)
            for p in products:
                if lo<=p.axes[1].first<hi and transfer.occupied(p):
                    transfer.window(band,p,start,shape,view.view,scale)
            if base is not None and lo==0:
                z[0,0].real.copy_(base.reshape(-1)*sqrt(self.windows))
            band.rotate(view.view,True)
            pieces.append(z)
        if pcm is None:
            result = torch.empty((self.length if positions is None else len(positions),*shape),
                                 dtype=torch.float64)
        else:
            result = bytearray(self.length*pcm.stride)
            if planar:
                pcm.mix(result,0,torch.fft.ifft(pieces[0],norm="ortho"),True)
                return bytes(result)
        if positions is None and base is not None and self.span<=4:
            self._short(result,pieces,True)
            return result
        for first,count,n in self.groups():
            ranks = [v.narrow(0,first,count) for v in pieces if v.size(0)>first]
            ordered = ranks[0] if len(ranks)==1 else torch.cat(ranks,1)
            if pcm is not None:
                index = _bins(n)
                spectrum = torch.empty((count,pcm.channels,n),dtype=torch.complex128)
                spectrum.transpose(1,2).index_copy_(1,index,ordered)
                pcm.mix(result,first*self.span,torch.fft.ifft(spectrum,norm="ortho"),True)
                continue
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
        return result if pcm is None else bytes(result)


def store(transfer,product,origin,value,scale):
    import torch
    q = (value*scale).round().to(torch.int64).contiguous()
    transfer.strip(product,origin,q)
