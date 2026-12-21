"""Projection of a finite description onto a Bricken beam.

Only occupied ordinals are visited. The ordinary inverse needs no mask
or reference image. A requested sample interval keeps its whole support.
"""
import torch

from .enclosure_files import integer
from .enclosure_media import DCT, morton_blocks, pairs, relation
from .enclosure_pcm import BLOCK, PCM
from .enclosure_video import Video, expand_layer, layers


def _retain(rows, protected, drop):
    if drop is None:
        return relation(rows[protected])
    value = rows[:,1]
    reduced = value.sign()*((value.abs() >> drop) << drop)
    value.copy_(torch.where(protected,value,reduced))
    return relation(rows[value != 0])


def _rectangles(y0,x0,y1,x1,beam):
    mask = torch.zeros_like(y0,dtype=torch.bool)
    for a,b,c,d in beam.rectangles:
        mask |= (y0 < c) & (x0 < d) & (y1 > a) & (x1 > b)
    return mask


def _haar_support(coordinates,n):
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


def _visual(rows,info,depth,lanes,beam,drop):
    masks = []
    for y,x,_,_ in expand_layer(rows,layers(info.height,info.width)[depth],lanes):
        y0,y1 = _haar_support(y,info.height)
        x0,x1 = _haar_support(x,info.width)
        masks.append(_rectangles(y0,x0,y1,x1,beam))
    return _retain(pairs(rows),torch.cat(masks),drop)


def _jpeg(rows,info,depth,beam,drop):
    table = pairs(rows)
    roots = info.roots
    block = (table[:,0]+info.edges[depth])%roots[-1]
    height = max(h for h,_ in info.planes)
    width = max(w for _,w in info.planes)
    keep = torch.zeros_like(block,dtype=torch.bool)
    for start,end,plane in zip(roots,roots[1:],info.planes):
        h,w = plane
        selected = (block>=start) & (block<end)
        b = morton_blocks(block[selected]-start,plane,True)
        sy,sx = height//h,width//w
        top,left = (b//w)*8*sy,(b%w)*8*sx
        # Include the adjacent sample used by interpolating chroma upsampling.
        dy,dx = sy if sy > 1 else 0,sx if sx > 1 else 0
        keep[selected] = _rectangles(top-dy,left-dx,top+8*sy+dy,left+8*sx+dx,beam)
    return _retain(table,keep,drop)


def _sound(rows,sound,depth,beam,drop):
    table = pairs(rows)
    t,f,_ = sound.address(table[:,0]+sound.edges[depth])
    keep = torch.zeros_like(t,dtype=torch.bool)
    for start,end in beam.sound:
        keep |= (t*BLOCK < end) & ((t+1)*BLOCK > start)
    for block,lo,hi in beam.bands:
        keep |= (t == block) & ((f == 0) | ((f >= lo) & (f < hi)))
    return _retain(table,keep,drop)


def restrict_file(doc,beam,*,base=0,drop=None):
    """Keep through 'base' globally and full selected supports at every depth.

    By default omit all other detail. With 'drop', clear that many low
    magnitude bits outside the closure and omit any resulting zero.
    """
    if drop is not None and drop < 0:
        raise ValueError("negative precision reduction")
    if beam.coefficients or beam.through >= 0:
        raise ValueError("named live-capture addresses require restrict_volume")
    rows = []
    match doc.kind:
        case "jpeg":
            info = DCT.layout(*doc.layout,doc.fields)
            for d,r in enumerate(doc.payload):
                rows.append(r if d<=base else _jpeg(r,info,d,beam,drop))
        case "wav" | "pcm":
            info = PCM.read(doc.layout)
            for d,r in enumerate(doc.payload):
                rows.append(r if d<=base else _sound(r,info,d,beam,drop))
        case "video":
            info = Video.read(doc.layout)
            sound = info.audio(doc.fields)
            for r,(name,d,_) in zip(doc.payload,info.schedule(sound)):
                if d<=base:
                    rows.append(r)
                elif name == "A":
                    rows.append(_sound(r,sound,d,beam,drop))
                else:
                    width = info.lanes*(1 if name == "I" else 2*info.frames-1)
                    rows.append(_visual(r,info,d,width,beam,drop))
        case "stack" | "bytes":
            for r in doc.payload:
                table = pairs(r)
                pos = table[:,0]
                keep = torch.zeros_like(pos,dtype=torch.bool)
                if doc.kind == "stack":
                    stride = integer(doc.layout[1])
                    for frame,byte in beam.snapshots:
                        keep |= (pos//stride<=frame) & (pos%stride==byte)
                else:
                    for start,end in beam.text:
                        keep |= (pos>=start) & (pos<end)
                rows.append(_retain(table,keep,drop))
        case _:
            raise ValueError("a coefficient or change relation is required")
    return doc._replace(payload=tuple(rows))
