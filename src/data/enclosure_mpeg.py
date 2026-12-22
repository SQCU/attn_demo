"""MPEG-2 coded fields at the parser boundary. No frame sampling or refit."""
from struct import Struct

from .enclosure import Description
from .enclosure_order import Axis, Product, Transfer, native, order

_LAYOUT = Struct("<7Q")


def _byte_fields(h):
    return (("pack",h[4]),("audio-pes",h[5]),("syntax",(h[3]+7)//8))


def _roots(h):
    pictures,y,x = h[:3]
    grid = Axis.fixed("picture",pictures),Axis.fixed("mb_y",y),Axis.fixed("mb_x",x)
    spectral = (*grid,Axis.fixed("block",6),Axis.spectral("v",8),Axis.spectral("u",8))
    # Slot 0..7 is the motion syntax order. Slots 8..13 name DCT blocks.
    # An entry gives the preceding complement bit count and VLC selector.
    yield Product("H262",(*grid,Axis.fixed("slot",14)),1,("syntax",),((1<<63)-1,0),1)
    yield Product("MV",(*grid,Axis.fixed("slot",8)),1,("difference",),
                  (262144,262144),1,requires=(0,))
    yield Product("DCT",spectral,1,("level",),(2047,2048),1,requires=(0,))
    # The escape decision is implied by the level and run except where an
    # encoder deliberately used the long spelling of a short code.
    yield Product("escape",spectral,1,("explicit",),(1,0),1,requires=(0,))
    for role,n in _byte_fields(h):
        if n:
            yield Product(role,(Axis.fixed("byte",n),),1,("value",),(127,128),encoding="octet")


def mpeg_fields(data):
    from _mpeg_syntax import fields
    h,mux,audio,syntax,rows = fields(data)
    rows.extend(native().byte_changes(s,0) for s in (mux,audio,syntax) if s)
    roots = tuple(_roots(h))
    return Description("mpeg",(_LAYOUT.pack(*h),),(),roots,Transfer(order(roots)).from_sparse(rows))


def mpeg_bytes(doc):
    from _mpeg_syntax import restore
    h = _LAYOUT.unpack(*doc.layout)
    if doc.roots!=tuple(_roots(h)) or doc.part is not None:
        raise ValueError("inconsistent MPEG declaration")
    data = Transfer(doc.plan,doc.payload).to_sparse()
    rows = [next(data) for _ in range(4)]
    residual = tuple(native().restore_bytes(next(data),n,0) if n else b""
                     for _,n in _byte_fields(h))
    return restore(h,*residual,rows)
