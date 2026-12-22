"""A measured interval of full-resolution image planes with optional PCM.

Spatial and temporal transforms declare their operands to the same order.
A camera instant, a temporal window and a release are different quantities.
"""
from __future__ import annotations
from fractions import Fraction
from math import isqrt
from typing import NamedTuple

from .enclosure_order import Axis, Product, native
from .enclosure_pcm import LE32, PCM, raw_pcm
from .enclosure_temporal import Lattice, MOTION_RATE, store
from .finite_axes import INVERSE_SQRT2

# Bound transient time-frequency planes by source elements. A whole
# strip in y keeps the t,f,y,x frontier in canonical order on input.
WORK = (32<<20)//8
IMAGE_SCALE = 16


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
        values = tuple(LE32.unpack(x)[0] for x in layout)
        info = cls(1,*values) if len(values)==3 else cls(*values)
        if min(info[:-1]) < 1:
            raise ValueError("video needs positive dimensions, frame count and frame rate")
        return info

    @property
    def pixels(self):
        return self.frames*self.height*self.width*self.lanes

    @property
    def time(self):
        return Lattice(self.frames,MOTION_RATE)

    @property
    def scale(self):
        # The quadratures have inverse row sum <= sqrt(2*span*windows).
        # Allow another sqrt(windows) for pivot contrasts. See the file note
        # for the separate still-image contribution and spatial bound.
        return IMAGE_SCALE*self.time.scale

    def audio(self,fields):
        return PCM.read((LE32.pack(self.audio_frames),*fields)) if self.audio_frames else PCM(0)

    def products(self):
        axes = (Axis.folded("y",self.height),Axis.folded("x",self.width))
        radius = 128*IMAGE_SCALE*(1+isqrt(self.width*self.height))
        yield Product("I",axes,self.lanes,("real",),(radius,radius))
        if self.frames>1:
            cap = 256*self.scale*(1+isqrt(self.time.span*self.time.windows*self.width*self.height))
            yield from self.time.products("M",axes,self.lanes,cap,carrier=True)

    def strips(self,instants):
        # Acquisition memory never changes the public support or cuts.
        step = max(1,WORK//(self.width*self.lanes*instants))
        for start in range(0,self.height,step):
            yield start,min(self.height-start,step)

    def analyze(self,images,transfer):
        import torch
        from .dataset_service import cpu_tensor_byte_view
        dims = self.height,self.width,self.lanes
        pitch = self.height*self.width*self.lanes
        static = self.frames==1 or native().constant_frames(images,pitch)
        n = 1 if static else self.frames
        spatial = torch.empty((n,*dims),dtype=torch.float64)
        native().spatial(memoryview(images)[:n*pitch],cpu_tensor_byte_view(spatial).view,
                         *dims,INVERSE_SQRT2)
        image,*motion = self.products()
        for y,h in self.strips(n):
            rows = spatial.narrow(1,y,h)
            if n==1:
                store(transfer,image,(y,0),rows[0].unsqueeze(-2),IMAGE_SCALE)
            else:
                self.time.write(transfer,motion,(y,0),rows,self.scale,(image,IMAGE_SCALE))

    def synthesize(self,transfer,positions=None):
        import torch
        from .dataset_service import cpu_tensor_byte_view
        image,*motion = self.products()
        moving = any(transfer.occupied(p) for p in motion)
        if positions is not None:
            positions = torch.as_tensor(positions,dtype=torch.float64)
        instants = self.frames if positions is None else len(positions)
        n = instants if moving else 1
        spatial = torch.empty((n,self.height,self.width,self.lanes),dtype=torch.float64)
        for y,h in self.strips(max(n,self.frames) if moving else 1):
            q = torch.zeros((h,self.width,1,self.lanes),dtype=torch.int64)
            transfer.strip(image,(y,0),q)
            base = q.squeeze(-2).double()/IMAGE_SCALE
            spatial[:,y:y+h] = (self.time.read(transfer,motion,(y,0),base.shape,self.scale,
                                              base,positions) if moving else base)
        pixels = native().image_bytes(cpu_tensor_byte_view(spatial).view,self.height,self.width,
                                      self.lanes,INVERSE_SQRT2)
        return pixels*(1 if moving else instants)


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
    return info,fields,sound
