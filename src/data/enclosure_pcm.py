"""Integer PCM observations through the shared finite temporal chirplet basis."""
from __future__ import annotations

from struct import Struct, unpack_from
from typing import NamedTuple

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

    def samples_from(self,data):
        import torch
        if self.bits == 24:
            x = torch.frombuffer(bytearray(data),dtype=torch.uint8).view(-1,3).to(torch.int32)
            a,b,c = x.unbind(1)
            raw = (a | (b<<8) | (c<<16))<<8>>8
        else:
            dtype = {8:torch.uint8,16:torch.int16,32:torch.int32}[self.bits]
            raw = torch.frombuffer(bytearray(data),dtype=dtype)
        samples = raw.view(self.frames,self.channels).to(torch.float64)
        return samples-128 if self.bits == 8 else samples

    def sample_bytes(self,samples):
        import torch
        from .dataset_service import cpu_tensor_byte_view
        q = samples.round().to(torch.int64)
        if self.bits == 24:
            raw = (q[...,None]>>torch.tensor((0,8,16))).to(torch.uint8)
        elif self.bits == 8:
            raw = (q+128).to(torch.uint8)
        else:
            raw = q.to({16:torch.int16,32:torch.int32}[self.bits])
        raw = raw.contiguous()
        return bytes(cpu_tensor_byte_view(raw).view)

    def analyze(self,data,transfer):
        if not self.frames:
            return
        if isinstance(data,(bytes,bytearray)) and data.count(128 if self.bits==8 else 0)==len(data):
            return
        self.time.write(transfer,self.products(),(),self.samples_from(data),self.time.scale)

    def synthesize(self,transfer):
        if not self.frames:
            return b""
        if not any(transfer.occupied(p) for p in self.products()):
            return bytes((128 if self.bits==8 else 0,))*(self.stride*self.frames)
        values = self.time.read(transfer,self.products(),(),(self.channels,),self.time.scale)
        return self.sample_bytes(values)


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
            raw = data[i+8:i+8+n]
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
