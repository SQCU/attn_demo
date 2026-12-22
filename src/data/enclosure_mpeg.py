"""MPEG-1/2 coded fields at the parser boundary. No sample-domain refit."""
from struct import Struct

from .enclosure_order import Axis, Product, Transfer, native, order
from .enclosure_media import FREQUENCIES, frequency_plane

_LAYOUT = Struct("<8Q")
_AUDIO = Struct("<QQ")  # coded frame count, number of complementary bits


def _octets(role,n):
    return Product(role,(Axis.fixed("byte",n),),1,("value",),(127,128),encoding="octet")


def _video(h):
    pictures,y,x,bits,pack,_,_,version = h
    if version not in (1,2):
        raise ValueError("unknown MPEG video version")
    grid = Axis.fixed("picture",pictures),Axis.fixed("mb_y",y),Axis.fixed("mb_x",x)
    spectral = (*grid,Axis.fixed("block",6),*FREQUENCIES)
    # Slots 0..7 follow motion syntax order. Slots 8..13 name DCT blocks.
    # A value gives the preceding complement bit count and VLC selector.
    yield Product("H262" if version==2 else "MPEG1",(*grid,Axis.fixed("slot",14)),
                  1,("syntax",),((1<<63)-1,0),1)
    yield Product("MV",(*grid,Axis.fixed("slot",8)),1,("difference",),
                  (262144,262144),1,requires=(0,))
    yield Product("DCT",spectral,1,("level",),(2047,2048),1,requires=(0,))
    # The escape decision is implied by the level and run except where an
    # encoder deliberately used the long spelling of a short code.
    yield Product("escape",spectral,1,("explicit",),(1,0),1,requires=(0,))
    if pack:
        yield _octets("pack",pack)
    if bits:
        yield _octets("syntax",(bits+7)//8)


def _sound(size,layout,first):
    if not layout:
        if size:
            yield _octets("audio-pes",size)
        return
    frames,bits = _AUDIO.unpack(*layout)
    time = Axis.fixed("audio_frame",frames)
    band = Axis.fixed("subband",32),Axis.fixed("lane",2)
    axes = time,*band
    yield _octets("audio-syntax",(bits+7)//8)
    yield Product("allocation",axes,1,("code",),(15,0),1,requires=(first,))
    yield Product("reuse",axes,1,("code",),(3,0),1,requires=(first+1,))
    yield Product("scale",(*axes,Axis.fixed("part",3)),1,("index",),(63,0),1,requires=(first+2,))
    triples = time,Axis.fixed("group",12),*band,Axis.fixed("digit",3)
    yield Product("MP2",triples,1,("centered",),(32768,32767),1,requires=(first+3,))


def _audio_fields(audio,rows):
    from _mpeg_syntax import layer2_fields
    if not audio:
        return ()
    fields = layer2_fields(audio)
    if fields is None:
        rows.append(native().byte_changes(audio,0))
        return ()
    count,bits,syntax,values = fields
    rows.append(native().byte_changes(syntax,0))
    rows.extend(values)
    return (_AUDIO.pack(count,bits),)


def mpeg_fields(data,kind,declare):
    from _mpeg_syntax import fields
    if kind=="mp2":
        audio,rows,video,first = data,[],(),len(data).to_bytes(8,"little")
    else:
        h,mux,audio,syntax,rows = fields(data,frequency_plane())
        first = _LAYOUT.pack(*h)
        video = tuple(_video(h))
        rows.extend(native().byte_changes(s,0) for s in (mux,syntax) if s)
    layout = _audio_fields(audio,rows)
    if kind=="mp2" and not layout:
        raise ValueError("expected MPEG audio Layer II")
    roots = (*video,*_sound(len(audio),layout,len(video)))
    doc = declare((first,*layout),(),roots)
    body = Transfer(order(roots)).from_sparse(rows)
    return doc._replace(payload=body)


def mpeg_bytes(doc):
    from _mpeg_syntax import layer2_restore, restore
    first,*layout = doc.layout
    if doc.kind=="mp2":
        size,video = int.from_bytes(first,"little"),()
        if not layout or len(first)!=8:
            raise ValueError("expected MPEG audio Layer II")
    else:
        h = _LAYOUT.unpack(first)
        size,video = h[5],tuple(_video(h))
    if doc.roots!=(*video,*_sound(size,layout,len(video))) or doc.part is not None:
        raise ValueError("inconsistent MPEG declaration")
    data = Transfer(doc.plan,doc.payload).to_sparse((2,) if video else ())
    def octets(n):
        return native().restore_bytes(next(data),n,0) if n else b""
    if video:
        action,motion,dct,exceptions = (next(data) for _ in range(4))
        mux,syntax = octets(h[4]),octets((h[3]+7)//8)
    if layout:
        frames,bits = _AUDIO.unpack(*layout)
        other = octets((bits+7)//8)
        audio = layer2_restore(size,frames,bits,other,list(data))
    else:
        audio = octets(size)
    return restore(h,mux,audio,syntax,action,motion,dct,exceptions,frequency_plane()) if video else audio
