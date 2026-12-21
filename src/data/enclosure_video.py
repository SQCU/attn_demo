"""A released interval of full-resolution image planes and optional integer PCM."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import isqrt
from typing import NamedTuple

import torch

from .enclosure import native
from .dataset_service import cpu_tensor_byte_view
from .enclosure_media import morton_blocks, pairs, spatial_schedule
from .finite_schedule import ScheduleCursor
from .enclosure_pcm import LE32, PCM, raw_pcm
from .field_volume import MOTION_RATE, split_motion, motion_spectrum, moving_rows
from .finite_axes import analyze_spatial_axes, synthesize_spatial_axes, synthesize_time_at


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


# Four MiB of real lanes per working strip. No effect on rank, grouping,
# numerical precision, release boundaries or the extent of a temporal basis.
WORK = (4<<20)//8
SPATIAL_AXES = range(1,3)


def windows(tiles,columns):
    """A bounded cover of source sites in exact rank order."""
    count = max(1,WORK//columns)
    start = 0
    for t in tiles:
        cursor = ScheduleCursor(spatial_schedule((t.height,t.width)))
        for i in range(0,t.size,count):
            ranks = torch.arange(i,min(i+count,t.size))
            y,x = cursor.coordinates(ranks).unbind(1)
            yield start+i,t.y+y,t.x+x
        start += t.size


def append(collector,start,values,scale):
    q = (values*scale).round().to(torch.int64).contiguous()
    collector.append(start*q.shape[-1],cpu_tensor_byte_view(q).view)


def window(rows,start,count,width,scale):
    if rows is not None and len(rows):
        data = rows.window(start*width,count*width)
        if data:
            return torch.frombuffer(data,dtype=torch.int64).view(1,count,width).double()/scale
    return None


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
        info = cls(*(LE32.unpack(x)[0] for x in layout))
        if min(info[:-1]) < 1:
            raise ValueError("video needs positive dimensions, frame count and frame rate")
        return info

    @property
    def pixels(self):
        return self.frames*self.height*self.width*self.lanes

    @property
    def scale(self):
        # The tensor-product inverse Haar row has l1 norm < 6. The real
        # temporal inverse has row l2 norm <= 1. See the error derivation.
        limit = 6 if self.frames == 1 else 6*(2+isqrt(2*self.frames-1))
        return 1 << limit.bit_length()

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
        # A constant time series has exactly zero residual by construction.
        if self.frames > 1 and torch.equal(samples[1:],samples[:-1]):
            samples = samples[:1]
        n = len(samples)
        strip = max(1,WORK//(self.height*self.width*self.lanes))
        spatial = torch.empty(samples.shape,dtype=torch.float64)
        for dest,src in zip(spatial.split(strip),samples.split(strip)):
            dest.copy_(analyze_spatial_axes(src.double()-128,SPATIAL_AXES))
        del samples
        values = {("A",d):a for d,a in enumerate(sound.analyze(pcm))}
        for d,tiles in enumerate(layers(self.height,self.width)):
            image,motion = native().Collector(),native().Collector()
            for start,y,x in windows(tiles,n*self.lanes):
                current = spatial[:,None,y,x,:]
                if n == 1 or torch.equal(current[1:],current[:-1]):
                    base = current[0]
                else:
                    base,change = split_motion(current)
                    append(motion,start,change,self.scale)
                append(image,start,base,self.scale)
            values["I",d] = image.finish()
            values["M",d] = motion.finish()
        return tuple(values[k,d] for k,d,_ in self.schedule(sound))

    def address(self,name,depth,site):
        width = self.lanes if name == "I" else self.lanes*(2*self.frames-1)
        block,lane = divmod(site,width)
        for tile in layers(self.height,self.width)[depth]:
            if block < tile.size:
                cursor = ScheduleCursor(spatial_schedule((tile.height,tile.width)))
                y,x = cursor.coordinate(block)
                break
            block -= tile.size
        label = f"Haar(y,x)=({tile.y+y},{tile.x+x}) channel {lane%self.lanes}"
        if name == "I":
            return "image "+label
        pivot = self.frames//2
        if lane >= 2*self.lanes*pivot:
            lane += self.lanes
        k,quadrature = divmod(lane//self.lanes,2)
        part = ("real","imag")[quadrature]
        return f"motion {label} bin {k-pivot} {part}"

    def synthesize(self,sections,sound,positions=None):
        values = {(k,d):r for r,(k,d,_) in zip(sections,self.schedule(sound))}
        audio = sound.synthesize(tuple(values["A",d] for d in range(len(sound.shape))))
        moving = any(k=="M" and len(r) for (k,_),r in values.items())
        instants = self.frames if positions is None else len(positions)
        n = instants if moving else 1
        spatial = torch.zeros((n,self.height,self.width,self.lanes),dtype=torch.float64)
        for d,tiles in enumerate(layers(self.height,self.width)):
            image,change = values["I",d],values.get(("M",d))
            if not image and not change:
                continue
            for start,y,x in windows(tiles,max(self.frames if change else 1,n)*self.lanes):
                base = window(image,start,len(y),self.lanes,self.scale)
                delta = window(change,start,len(y),self.lanes*(2*self.frames-1),self.scale)
                if delta is None:
                    if base is not None:
                        spatial[:,y,x,:] = base
                    continue
                if base is None:
                    base = torch.zeros(1,len(y),self.lanes,dtype=torch.float64)
                residual = motion_spectrum(base,delta,self.frames)
                if positions is None:
                    current = moving_rows(base,residual)
                else:
                    current = base+synthesize_time_at(residual,positions,MOTION_RATE)
                spatial[:,y,x,:] = current[:,0]
        pixels = bytearray()
        strip = max(1,WORK//(self.height*self.width*self.lanes))
        for chunk in spatial.split(strip):
            samples = synthesize_spatial_axes(chunk,SPATIAL_AXES)
            raw = (samples+128).round().clamp_(0,255).to(torch.uint8).contiguous()
            pixels.extend(cpu_tensor_byte_view(raw).view)
        return bytes(pixels)*(1 if moving else instants),audio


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
