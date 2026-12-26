"""Parse the physical source into explicit closures. Only this layer knows formats."""
from __future__ import annotations

from .enclosure import Description
from .enclosure_frames import parse_spans, restore_spans, span_layout
from .enclosure_order import Axis, Product, Transfer, native, order


def number(x,width=4):
    return x.to_bytes(width,"little")


def integer(x):
    return int.from_bytes(x,"little")


def _analyze_bytes(data,kind,stride,declare):
    n = len(data)
    layout = (number(n,8),)
    roots = ()
    if kind=="stack":
        if stride<1:
            raise ValueError("a snapshot needs a positive byte stride")
        layout += (number(stride),)
        count,tail = divmod(n,stride)
        t = Axis("snapshot",(count+bool(tail),),"chain")
        lane = Axis.fixed("byte",stride)
        for first,stop,width in ((0,count,stride),(count,count+1,tail)):
            if first<stop and width:
                axes = t._replace(first=first,stop=stop),lane._replace(stop=width)
                roots += (Product("stack",axes,1,("xor",),(127,128),1,encoding="octet"),)
    else:
        stride = 0
        if n:
            roots = (Product(kind,(Axis.fixed("site",n),),1,("value",),(127,128),
                             encoding="octet"),)
    doc = declare(layout,(),roots)
    planes = (native().byte_changes(data,stride),) if n else ()
    return doc._replace(payload=Transfer(order(roots)).from_sparse(planes))


def analyze_file(data, kind, *, stride=1,channels=1,bits=16,rate=44100,
                 height=0,width=0,lanes=3,frames=0,fps=50,
                 temporal_rank=0,presentation_law=0,spans=None,
                 _on_declaration=None):
    def declare(layout,fields,roots):
        header = Description(kind,layout,fields,roots,())
        if _on_declaration is not None:
            _on_declaration(header)
        return header

    if spans is not None:
        return parse_spans(data,kind,spans,_on_declaration=_on_declaration)
    match kind:
        case "chp":
            from .enclosure_media import AtomTable
            from .parametric_chirplet_codec import CHIRPLET_HEADER
            offset = CHIRPLET_HEADER.size
            layout = bytes((temporal_rank,presentation_law)),bytes(data[:offset])
            source = AtomTable.read(layout)
            fields = []
            for length in source.sizes:
                fields.append(bytes(data[offset:offset+length]))
                offset += length
            roots = tuple(source.products())
            doc = declare(layout,tuple(fields),roots)
            transfer = Transfer(order(roots))
            source.transfer(transfer,memoryview(data)[offset:])
            return doc._replace(payload=transfer.finish())
        case "mpeg" | "mp2":
            from .enclosure_mpeg import mpeg_fields
            return mpeg_fields(data,kind,declare)
        case "jpeg":
            from _enclosure_jpeg import jpeg_fields
            from .enclosure_media import DCT, frequency_plane
            markers,fields,coefficients = jpeg_fields(data,frequency_plane())
            roots = tuple(DCT.layout(markers,fields).products())
            doc = declare((markers,),tuple(fields),roots)
            body = Transfer(order(roots)).from_sparse(coefficients)
            return doc._replace(payload=body)
        case "pcm" | "wav":
            from .enclosure_pcm import raw_pcm, wave_parts
            if kind=="wav":
                info,fields,samples = wave_parts(data)
            else:
                info,fields,samples = raw_pcm(data,channels,bits,rate),(),data
            roots = tuple(info.products())
            doc = declare(info.layout(),fields,roots)
            transfer = Transfer(order(roots))
            info.analyze(samples,transfer)
            return doc._replace(payload=transfer.finish())
        case "image" | "video":
            from .enclosure_video import video_parts
            if kind=="image":
                if frames not in (0,1) or len(data)!=height*width*lanes:
                    raise ValueError("a still field has exactly one image and no soundtrack")
                frames,fps = 1,1
            info,fields,sound = video_parts(data,height,width,lanes,frames,fps,channels,bits,rate)
            layout = info.layout()[1:4] if kind=="image" else info.layout()
            roots = (*info.products(),*sound.products())
            doc = declare(layout,fields,roots)
            transfer = Transfer(order(roots))
            info.analyze(data[:info.pixels],transfer)
            sound.analyze(data[info.pixels:],transfer)
            return doc._replace(payload=transfer.finish())
        case "text" | "bytes" | "stack":
            if isinstance(data,str) and kind=="text":
                data = data.encode("utf-8")
            return _analyze_bytes(data,kind,stride,declare)
        case _:
            raise ValueError(f"unsupported source format {kind}")


def synthesize_file(doc):
    if span_layout(doc.layout):
        return restore_spans(doc)
    match doc.kind:
        case "chp":
            from .enclosure_media import AtomTable
            body = AtomTable.read(doc.layout).transfer(Transfer(doc.plan,doc.payload))
            return b"".join((doc.layout[1],*doc.fields,body))
        case "mpeg" | "mp2":
            from .enclosure_mpeg import mpeg_bytes
            return mpeg_bytes(doc)
        case "jpeg":
            from _enclosure_jpeg import jpeg_pack
            from .enclosure_media import frequency_plane
            rows = Transfer(doc.plan,doc.payload).to_sparse(range(len(doc.roots)))
            return jpeg_pack(*doc.layout,doc.fields,list(rows),frequency_plane())
        case "pcm" | "wav":
            from .enclosure_pcm import PCM, wave_bytes
            samples = PCM.read(doc.layout).synthesize(Transfer(doc.plan,doc.payload))
            return samples if doc.kind=="pcm" else wave_bytes(doc.fields,samples)
        case "image" | "video":
            return b"".join(video_fields(doc))
        case "text" | "bytes" | "stack":
            stride = integer(doc.layout[1]) if doc.kind == "stack" else 0
            n = integer(doc.layout[0])
            if not n:
                return b""
            changes, = Transfer(doc.plan,doc.payload).to_sparse()
            return native().restore_bytes(changes,n,stride)
        case _:
            raise ValueError(f"no source renderer for {doc.kind!r}")


def jpeg_preview(doc):
    """A fresh display scan over the same quantized values, with no pixel refit."""
    from _enclosure_jpeg import jpeg_pack
    from .enclosure_media import display_scan
    if doc.kind!="jpeg":
        raise ValueError("expected JPEG coefficients")
    from .enclosure_media import frequency_plane
    rows = Transfer(doc.plan,doc.payload).to_sparse(range(len(doc.roots)))
    return jpeg_pack(*display_scan(*doc.layout,doc.fields),list(rows),frequency_plane())


def video_fields(doc,positions=None):
    """Return full-frame bytes and PCM separately, with optional real image times."""
    from .enclosure_video import Video
    info = Video.read(doc.layout)
    data = Transfer(doc.plan,doc.payload)
    return info.synthesize(data,positions),info.audio(doc.fields).synthesize(data)
