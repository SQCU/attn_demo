"""A released interval of full-resolution image planes and optional integer PCM."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import isqrt
from typing import NamedTuple

import torch

from .enclosure_media import data_view, morton_blocks, ordered, pairs
from .enclosure_pcm import LE32, PCM, raw_pcm
from .field_volume import MOTION_RATE, split_motion, motion_spectrum, moving_rows
from .finite_axes import analyze_blocks, synthesize_blocks, synthesize_time_at


def _growth(n):
    widths = [n]
    while n > 1:
        n = (n+1)//2
        widths.append(n)
    return widths[::-1]


class Tile(NamedTuple):
    y: int
    x: int
    height: int
    width: int

    @property
    def size(self):
        return self.height*self.width


@lru_cache(maxsize=32)
def layers(height,width):
    """Mallat prefixes for the actual lengths, including unpaired samples."""
    ys,xs = _growth(height),_growth(width)
    out = [(Tile(0,0,1,1),)]
    a = b = 1
    for depth in range(1,max(len(ys),len(xs))):
        h,w = ys[min(depth,len(ys)-1)],xs[min(depth,len(xs)-1)]
        candidates = Tile(0,b,a,w-b),Tile(a,0,h-a,b),Tile(a,b,h-a,w-b)
        out.append(tuple(t for t in candidates if t.size))
        a,b = h,w
    return tuple(out)


def pack_layer(samples,tiles,scale):
    rows,start = [],0
    lanes = samples.shape[2]
    for y,x,h,w in tiles:
        data = (samples[y:y+h,x:x+w]*scale).round().to(torch.int64)
        i,j,lane = data.nonzero(as_tuple=True)
        ordinal = morton_blocks(i*w+j,(h,w))
        rows.append(torch.stack(((ordinal+start)*lanes+lane,data[i,j,lane]),dim=1))
        start += h*w
    return ordered(torch.cat(rows))


def expand_layer(rows,tiles,lanes):
    """Sparse indices only. The last component names the coefficient lane."""
    pos,value = pairs(rows).unbind(1)
    location = pos//lanes
    lower = 0
    for y,x,h,w in tiles:
        take = (location>=lower) & (location<lower+h*w)
        ordinal = morton_blocks(location[take]-lower,(h,w),True)
        yield y+ordinal//w,x+ordinal%w,pos[take]%lanes,value[take]
        lower += h*w


class Video(NamedTuple):
    frames: int = 1
    height: int = 0
    width: int = 0
    lanes: int = 3
    hz: int = 50
    denominator: int = 1
    audio_frames: int = 0

    def layout(self):
        return tuple(LE32.pack(k) for k in self)

    @classmethod
    def read(cls,layout):
        return cls(*(LE32.unpack(x)[0] for x in layout))

    @property
    def pixels(self):
        return self.frames*self.height*self.width*self.lanes

    @property
    def scale(self):
        # The tensor-product inverse Haar row has l1 norm < 6. The real
        # temporal inverse has row l2 norm <= 1. See the error derivation.
        limit = 6 if self.frames == 1 else 6*(2+isqrt(2*self.frames-1))
        return 1 << limit.bit_length()

    def axes(self,count):
        return torch.tensor((self.height,self.width)),torch.zeros(count,2,dtype=torch.int64),0

    def audio(self,fields):
        return PCM.read((LE32.pack(self.audio_frames),*fields)) if self.audio_frames else PCM(0)

    def schedule(self,sound):
        # Each I and M pair uses precisely the same spatial basis and extent.
        spatial = layers(self.height,self.width)
        audio = sound.shape
        cap = 640*self.scale*(1+isqrt(self.frames*self.width*self.height))
        for depth in range(max(len(spatial),len(audio))):
            if depth < len(spatial):
                n = sum(t.size for t in spatial[depth])*self.lanes
                yield "I",depth,(n,cap,cap)
                if self.frames > 1:
                    yield "M",depth,(n*(2*self.frames-1),cap,cap)
            if depth < len(audio):
                yield "A",depth,audio[depth]

    def analyze(self,images,pcm,sound):
        samples = torch.frombuffer(bytearray(images),dtype=torch.uint8).reshape(
            self.frames,self.height,self.width,self.lanes)
        spatial = analyze_blocks(samples.double()-128,*self.axes(self.frames)).real
        if self.frames == 1:
            image,motion = spatial[0],None
        else:
            image,motion = split_motion(spatial)
        del spatial
        spectral = sound.analyze(pcm)
        hierarchy = layers(self.height,self.width)
        rows = []
        for name,d,_ in self.schedule(sound):
            if name == "A":
                rows.append(spectral[d])
            else:
                rows.append(pack_layer(image if name == "I" else motion,hierarchy[d],self.scale))
        return tuple(rows)

    def parts(self,sections,sound):
        base = torch.zeros(self.height,self.width,self.lanes,dtype=torch.float64)
        detail = (torch.zeros(self.height,self.width,self.lanes*(2*self.frames-1),
                              dtype=torch.float64) if self.frames > 1 else None)
        audio = []
        hierarchy = layers(self.height,self.width)
        for rows,(name,d,_) in zip(sections,self.schedule(sound)):
            if name == "A":
                audio.append(rows)
                continue
            target = base if name == "I" else detail
            for y,x,lane,value in expand_layer(rows,hierarchy[d],target.shape[2]):
                target[y,x,lane] = value.double()/self.scale
        return base,detail,audio

    def synthesize(self,sections,sound,positions=None):
        base,detail,audio = self.parts(sections,sound)
        if detail is None:
            spatial = base[None]
        else:
            residual = motion_spectrum(base,detail,self.frames)
            if positions is None:
                spatial = moving_rows(base,residual)
            else:
                spatial = base+synthesize_time_at(residual,positions,MOTION_RATE)
        samples = synthesize_blocks(spatial,*self.axes(len(spatial)))
        raw = (samples+128).round().clamp_(0,255).to(torch.uint8).contiguous()
        return bytes(data_view(raw)),sound.synthesize(audio)


def video_parts(data,height,width,lanes,frames,fps,channels,bits,rate):
    frequency = Fraction(fps)
    if min(width,height,lanes) < 1 or frames < 0 or frequency <= 0:
        raise ValueError("video needs positive dimensions, lane count and frame rate")
    if not frames:
        frames,r = divmod(len(data),width*height*lanes)
        if r:
            raise ValueError("supply the number of images before any interleaved PCM")
    n = height*width*lanes*frames
    if not frames or n > len(data):
        raise ValueError("partial or empty image release")
    pcm = data[n:]
    sound = raw_pcm(pcm,channels,bits,rate)
    info = Video(frames,height,width,lanes,frequency.numerator,frequency.denominator,sound.frames)
    fields = sound.layout()[1:] if pcm else ()
    return info,fields,info.analyze(data[:n],pcm,sound)
