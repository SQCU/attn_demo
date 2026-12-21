"""Pull an observation back to products of intervals in the public plan."""
from typing import NamedTuple
import torch

from .enclosure_files import integer
from .enclosure_media import DCT
from .enclosure_pcm import PCM
from .enclosure_video import Video


class Beam(NamedTuple):
    """Half-open regions in the observation, local to its release.

    A motion request accepts (first,stop) or (first,stop,y0,x0,y1,x1).
    Frequency requests use (window,signed start,signed stop).
    """
    rectangles: tuple = ()
    motion: tuple = ()
    sound: tuple = ()
    bands: tuple = ()
    text: tuple = ()
    snapshots: tuple = ()


def haar_support(coordinates,n):
    """Packed detail i combines two adjacent live children. An odd tail
    carries its old support until the first fold in which it is paired.
    """
    lower = torch.zeros_like(coordinates)
    upper = torch.full_like(coordinates,n)
    span,extent = 2,n
    while extent > 1:
        mid = (extent+1)//2
        inside = (coordinates>=mid) & (coordinates<extent)
        left = (coordinates-mid)*span
        lower = torch.where(inside,left,lower)
        upper = torch.where(inside,(left+span).clamp_max(n),upper)
        span,extent = 2*span,mid
    return lower,upper


def _region(p,**limits):
    return tuple(limits.get(a.name,((a.first,a.last),)) for a in p.axes)


def _space(p,rect):
    y,x = p.axes[-2:]
    a,b,c,d = rect
    return dict(y=y.intersecting(a,c),x=x.intersecting(b,d))


def _time(p,clock,start,stop):
    t = p.axes[0]
    return t.intersecting(start//clock.span,(stop+clock.span-1)//clock.span)


def _requests(p,info,beam):
    """Source semantics stop here. Only interval products reach the walk."""
    match p.family:
        case "I" | "M":
            for rect in beam.rectangles:
                yield _region(p,**_space(p,rect))
            for lo,hi,*rect in beam.motion:
                if hi<=max(0,lo) or lo>=info.frames:
                    continue
                limits = _space(p,rect) if rect else {}
                if p.family=="M":
                    limits["time"] = _time(p,info.time,lo,hi)
                yield _region(p,**limits)
        case "DCT":
            # Chroma reconstruction can also use the adjacent sample.
            h,w = info.planes[p.instance]
            sy = max(a for a,_ in info.planes)//h
            sx = max(b for _,b in info.planes)//w
            dy,dx = sy if sy>1 else 0,sx if sx>1 else 0
            for a,b,c,d in beam.rectangles:
                yield _region(p,block_y=(((a-dy)//(8*sy) if a>=dy else 0,
                                          (c+dy+8*sy-1)//(8*sy)),),
                                block_x=(((b-dx)//(8*sx) if b>=dx else 0,
                                          (d+dx+8*sx-1)//(8*sx)),))
        case "A":
            for lo,hi in beam.sound:
                if hi>max(0,lo) and lo<info.frames:
                    yield _region(p,time=_time(p,info.time,lo,hi))
            for window,lo,hi in beam.bands:
                t,f = p.axes
                ranks = {i for i in range(f.ends[-1]) if lo<=f.display(i)<hi}
                for i in tuple(ranks):
                    while i:
                        i = f.parent(i)
                        ranks.add(i)
                yield _region(p,time=t.intersecting(window,window+1),
                              bin=tuple((i,i+1) for i in sorted(ranks)))
        case "stack":
            for frame,byte in beam.snapshots:
                if 0<=byte<info:
                    yield _region(p,site=tuple((j,j+1) for j in
                        range(byte,min((frame+1)*info,p.axes[0].last),info)))
        case "bytes":
            yield _region(p,site=beam.text)


def restrict_file(doc,beam,*,base=0,drop=None):
    """Take the union with the shared coarse cut. Only occupied sites are visited."""
    if drop is not None and drop<0:
        raise ValueError("negative precision reduction")
    sound = info = None
    match doc.kind:
        case "jpeg":
            info = DCT.layout(*doc.layout,doc.fields)
        case "pcm" | "wav":
            sound = PCM.read(doc.layout)
        case "image" | "video":
            info = Video.read(doc.layout)
            sound = info.audio(doc.fields)
        case "stack":
            info = integer(doc.layout[1])
        case "bytes":
            pass
        case _:
            raise ValueError("a field or byte history is required")
    rows = []
    for s,r in zip(doc.plan.sections,doc.payload,strict=True):
        if not r or (s.depth<=base and s.family not in ("stack","bytes")):
            rows.append(r)
        else:
            requests = tuple(_requests(s.product,sound if s.family=="A" else info,beam))
            rows.append(s.frontier.project(r,requests,64 if drop is None else min(64,drop)))
    return doc._replace(payload=tuple(rows))
