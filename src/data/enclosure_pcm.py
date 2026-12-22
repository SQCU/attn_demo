"""Integer PCM observations through the shared finite temporal chirplet basis."""
from __future__ import annotations

from struct import Struct, unpack_from
from typing import NamedTuple

from .enclosure_order import native
from .enclosure_temporal import AUDIO_RATE, Lattice

FMT = Struct("<HHIIHH")
LE32 = Struct("<I")
PCM_GUID = bytes.fromhex("0100000000001000800000aa00389b71")


class PCM(NamedTuple):
    frames: int
    channels: int = 1
    bits: int = 16
    rate: int = 44100

    def layout(self):
        return tuple(LE32.pack(k) for k in self)

    @classmethod
    def read(cls,layout):
        frames,channels,bits,rate = (LE32.unpack(x)[0] for x in layout)
        return integer_pcm(frames,channels,bits,rate)

    @property
    def stride(self):
        return (self.bits//8)*self.channels

    @property
    def samples(self):
        return self.frames*self.channels

    @property
    def time(self):
        return Lattice(self.frames,AUDIO_RATE)

    def products(self):
        if not self.frames:
            return ()
        radius = (1 << (self.bits-1))*self.time.scale**2
        return tuple(self.time.products("A",(),self.channels,radius))

    def defaults(self):
        size = self.frames*self.stride
        fmt = FMT.pack(1,self.channels,self.rate,self.rate*self.stride,self.stride,self.bits)
        return LE32.pack(36+size+(size&1)), b"", fmt, b"", LE32.pack(size), bytes(size&1)

    def mix(self,raw,offset,z,inverse):
        import torch
        from .dataset_service import cpu_tensor_byte_view
        from .finite_axes import _one_window

        phase = _one_window(z.size(2),self.time.rate,torch.float64,z.device,1 if inverse else -1)
        pos = offset*self.stride
        view = memoryview(raw)[pos:pos+z.numel()*(self.bits//8)]
        native().pcm_window(view,self.channels,self.bits,cpu_tensor_byte_view(phase).view,
                            cpu_tensor_byte_view(z).view,inverse)

    def analyze(self,data,transfer):
        if not self.frames:
            return
        if native().constant_bytes(data,128 if self.bits==8 else 0):
            return
        self.time.write(transfer,self.products(),(),data,self.time.scale,pcm=self)

    def synthesize(self,transfer):
        if not self.frames:
            return b""
        if not any(transfer.occupied(p) for p in self.products()):
            return bytes((128 if self.bits==8 else 0,))*(self.stride*self.frames)
        return self.time.read(transfer,self.products(),(),(self.channels,),self.time.scale,pcm=self)


def integer_pcm(frames,channels,bits,rate):
    if bits not in (8,16,24,32) or not 0 < channels or rate <= 0:
        raise ValueError("PCM requires a sample width, positive channel count and rate")
    return PCM(frames,channels,bits,rate)


def raw_pcm(data,channels,bits,rate):
    layout = integer_pcm(0,channels,bits,rate)
    n,remainder = divmod(len(data),layout.stride)
    if remainder:
        raise ValueError("partial interleaved sample frame")
    return layout._replace(frames=n)


def wave_parts(data):
    """Preserve ancillary chunks, noncanonical length words and padding literally."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("expected a RIFF WAVE file")
    i,fmt = 12,None
    while i+8 <= len(data):
        tag,n = unpack_from("<4sI",data,i)
        if tag == b"fmt ":
            before = data[12:i]
            fmt = data[i+8:i+8+n]
            end = i+8+n
        if tag == b"data" and fmt is not None:
            code,channels,rate,_,stride,bits = FMT.unpack_from(fmt)
            if code != 1 and not (code == 0xfffe and fmt[24:40] == PCM_GUID):
                raise ValueError("WAVE is not integer PCM")
            raw = memoryview(data)[i+8:i+8+n]
            info = raw_pcm(raw,channels,bits,rate)
            if info.stride != stride or (len(raw) < n and n != 0xffffffff):
                raise ValueError("invalid PCM extent")
            fields = data[4:8],before,fmt,data[end:i],data[i+4:i+8],data[i+8+n:]
            return info,tuple(map(bytes,fields)),raw
        i += 8+n+(n&1)
    raise ValueError("missing WAVE format or data chunk")


def wave_bytes(fields,pcm):
    size,before,fmt,between,count,after = fields
    return (b"RIFF"+size+b"WAVE"+before+b"fmt "+LE32.pack(len(fmt))+fmt+between+
            b"data"+count+pcm+after)
