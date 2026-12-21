"""Integer PCM observations through the shared finite temporal chirplet basis."""
from __future__ import annotations

from struct import Struct, unpack_from
from typing import NamedTuple

import torch

from .dataset_service import cpu_tensor_byte_view
from .enclosure_media import pairs, partition
from .field_volume import AUDIO_RATE
from .finite_axes import analyze_blocks, synthesize_blocks

BLOCK = 256
SCALE = 32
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

    def groups(self):
        # Each input is independent. The last block keeps its actual extent.
        full,tail = divmod(self.frames,BLOCK)
        if full:
            yield 0,full,BLOCK
        if tail:
            yield full,1,tail

    @property
    def edges(self):
        full,tail = divmod(self.frames,BLOCK)
        n = min(self.frames,BLOCK)
        bounds = [0]+[1<<i for i in range((n-1).bit_length())] if n else []
        return tuple(2*self.channels*(k*full+min(k,tail)) for k in bounds+[n])

    @property
    def shape(self):
        # Cauchy-Schwarz bound per real/imaginary lane before rounding.
        radius = (1 << (self.bits-1))*16*SCALE
        edges = self.edges
        return tuple((b-a,radius,radius) for a,b in zip(edges,edges[1:]))

    def defaults(self):
        size = self.frames*self.stride
        fmt = FMT.pack(1,self.channels,self.rate,self.rate*self.stride,self.stride,self.bits)
        return LE32.pack(36+size+(size&1)), b"", fmt, b"", LE32.pack(size), bytes(size&1)

    def samples_from(self,data):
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
        q = samples.round().to(torch.int64)
        if self.bits == 24:
            raw = (q[...,None]>>torch.tensor((0,8,16))).to(torch.uint8)
        elif self.bits == 8:
            raw = (q+128).to(torch.uint8)
        else:
            raw = q.to({16:torch.int16,32:torch.int32}[self.bits])
        raw = raw.contiguous()
        return bytes(cpu_tensor_byte_view(raw).view)

    def analyze(self,data):
        if not self.frames:
            return ()
        samples = self.samples_from(data)
        full,tail = divmod(self.frames,BLOCK)
        rows = []
        for first,count,n in self.groups():
            blocks = samples.narrow(0,first*BLOCK,count*n).view(count,n,self.channels)
            coefficients = analyze_blocks(blocks,torch.tensor([n]),rates(count),1)
            q = (torch.view_as_real(coefficients)*SCALE).round().to(torch.int64)
            t,k,c,z = q.nonzero(as_tuple=True)
            d = k-n//2
            rank = 2*d.abs()-(d<0).long()
            index = full*rank+rank.clamp_max(tail)+first+t
            pos = 2*(self.channels*index+c)+z
            rows.append(torch.stack((pos,q[t,k,c,z]),dim=1))
        return partition(torch.cat(rows),self.edges)

    def address(self,ordinal):
        """Recover block, signed frequency and real/imaginary channel lane."""
        full,tail = divmod(self.frames,BLOCK)
        index,lane = ordinal//(2*self.channels),ordinal%(2*self.channels)
        last = (full+1)*tail
        after = index >= last
        width = full+1-after.long()
        local = index-after.long()*last
        t = local % width
        rank = local//width + after.long()*tail
        frequency = torch.where(rank%2 == 1,-((rank+1)//2),rank//2)
        return t,frequency,lane

    def label(self,depth,site):
        t,f,lane = self.address(torch.tensor([self.edges[depth]+site]))
        channel,z = divmod(int(lane.item()),2)
        part = ("real","imag")[z]
        return f"audio block {t.item()} channel {channel} bin {f.item()} {part}"

    def synthesize(self,sections):
        if not self.frames:
            return b""
        # Dense samples are requested only at the inverse boundary.
        spectrum = torch.zeros((self.frames,self.channels,2),dtype=torch.float64)
        full,tail = divmod(self.frames,BLOCK)
        for start,section in zip(self.edges,sections):
            pos,value = pairs(section).unbind(1)
            t,frequency,lane = self.address(pos+start)
            mid = torch.where(t == full,tail//2,BLOCK//2)
            spectrum[t*BLOCK+mid+frequency,lane//2,lane%2] = value.double()/SCALE
        frames = []
        for first,count,n in self.groups():
            block = spectrum.narrow(0,first*BLOCK,count*n).view(count,n,self.channels,2)
            x = synthesize_blocks(torch.view_as_complex(block),torch.tensor([n]),rates(count),1)
            frames.append(x.reshape(-1,self.channels))
        return self.sample_bytes(torch.cat(frames))


def rates(count):
    return torch.full((count,1),AUDIO_RATE,dtype=torch.int64)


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
            return info,fields,raw
        i += 8+n+(n&1)
    raise ValueError("missing WAVE format or data chunk")


def wave_bytes(fields,pcm):
    size,before,fmt,between,count,after = fields
    return (b"RIFF"+size+b"WAVE"+before+b"fmt "+LE32.pack(len(fmt))+fmt+between+
            b"data"+count+pcm+after)
