"""Public file-to-description, description-to-digits and inverse boundaries."""
from __future__ import annotations

from array import array
from typing import NamedTuple

from .enclosure import Ask, Metadata, Sections, Literal, EnclosureReader, instructions, native
from .enclosure_media import DCT, ORDER, jpeg_defaults, signed_bytes, restore_bytes
from .enclosure_pcm import PCM, raw_pcm, wave_parts, wave_bytes
from .enclosure_video import Video, video_parts
from .live_program import LIVE_BOS
from .live_guest.wire import MAX_DEPTH, Program, parse, explicit_layout


FORMATS = ("jpeg","text","bytes","stack","wav","pcm","in01","ex01","video")
VARIABLE = (1<<32)-1


class Description(NamedTuple):
    kind: str
    layout: tuple[bytes,...]
    fields: tuple[bytes,...]
    payload: tuple | bytes | dict

    def encode(self):
        return file_reader().write(self)

    def render(self):
        return synthesize_file(self)


class FilePrefix(NamedTuple):
    """A published lower set. Supplying inherited detail is an explicit projection."""
    kind: str
    layout: tuple
    fields: tuple
    visible: tuple | bytes | dict
    sections: int
    sealed: bool

    def baseline(self):
        data = self.visible
        if not self.sealed:
            data += tuple(native().Relation() for _ in range(self.sections-len(data)))
        return Description(self.kind,self.layout,self.fields,data)


def file_prefix(reader):
    if reader.pending is None:
        doc = reader.complete()
        return FilePrefix(*doc,len(doc.payload),True)
    if not isinstance(reader.pending,Sections):
        raise EOFError("no coefficient section has been opened")
    known = reader.published
    return FilePrefix(known[0,],known[1,],known.get((2,),()),reader.sealed_sections(),
                      len(reader.pending.shape),False)


def number(x, width=4):
    return x.to_bytes(width,"little")


def integer(x):
    return int.from_bytes(x,"little")


def defaults(kind):
    match kind:
        case "jpeg":
            return (ORDER,)
        case "pcm" | "wav":
            return PCM(0).layout()
        case "video":
            return Video().layout()
        case "text" | "bytes":
            return (bytes(8),)
        case "stack":
            return bytes(8),number(1)
        case "in01" | "ex01":
            return bytes(4),number(1,2)
        case _:
            raise ValueError(f"unsupported format {kind}")


def file_grammar():
    kind = yield Ask((0,),FORMATS,"layout")
    layout = yield Metadata((1,),defaults(kind),(VARIABLE,) if kind == "jpeg" else ())
    fields = ()
    match kind:
        case "in01" | "ex01":
            yield "header"
            rows = yield from instructions(MAX_DEPTH,path=(3,))
            if kind == "ex01":
                # A program fixes its reachable paths. Only differences of
                # the physical table from that order remain to be supplied.
                prior = array("Q",rows.keys()).tobytes()
                fields = yield Metadata((2,),(prior,))
            return Description(kind,layout,fields,rows)
        case "jpeg":
            order, = layout
            prior = jpeg_defaults(order)
            bounds = tuple(VARIABLE if tag in (0xff,0xd9) else 65533 for tag in order)
            bounds += (VARIABLE,)*(len(prior)-len(order))
            fields = yield Metadata((2,),prior,bounds)
            shape = DCT.layout(*layout,fields).shape
        case "pcm" | "wav":
            info = PCM.read(layout)
            if kind == "wav":
                fields = yield Metadata((2,),info.defaults(),
                                        (0,VARIABLE,VARIABLE,VARIABLE,0,VARIABLE))
            shape = info.shape
        case "video":
            info = Video.read(layout)
            if info.audio_frames:
                fields = yield Metadata((2,),PCM(0).layout()[1:])
            shape = tuple(shape for _,_,shape in info.schedule(info.audio(fields)))
        case "text":
            yield "header"
            text = yield Literal((3,),integer(layout[0]))
            return Description(kind,layout,fields,text)
        case "bytes" | "stack":
            n = integer(layout[0])
            shape = ((n,127,128),) if n else ()
    yield "header"
    payload = yield Sections((3,),shape)
    return Description(kind,layout,fields,payload)


def file_reader():
    return EnclosureReader(file_grammar())


def analyze_file(data, kind, *, stride=1,channels=1,bits=16,rate=44100,
                 height=0,width=0,lanes=3,frames=0,fps=50):
    match kind:
        case "in01" | "ex01":
            if data[:4] != kind.upper().encode():
                raise ValueError("guest bytecode magic")
            if kind == "in01":
                program,fields = parse(data),()
            else:
                program,physical = explicit_layout(data)
                fields = (array("Q",physical).tobytes(),)
            layout = program.seed.to_bytes(4,"little",signed=True),number(program.ticks,2)
            return Description(kind,layout,fields,program.rows)
        case "jpeg":
            order,fields,coefficients = native().jpeg_fields(data)
            dct = DCT.layout(order,fields)
            return Description(kind,(order,),tuple(fields),dct.analyze(coefficients))
        case "pcm" | "wav":
            if kind == "wav":
                info,fields,samples = wave_parts(data)
            else:
                info,fields,samples = raw_pcm(data,channels,bits,rate),(),data
            return Description(kind,info.layout(),fields,info.analyze(samples))
        case "video":
            info,fields,payload = video_parts(data,height,width,lanes,frames,fps,channels,bits,rate)
            return Description(kind,info.layout(),fields,payload)
        case "text":
            if isinstance(data,str):
                data = data.encode("utf-8")
            return Description(kind,(number(len(data),8),),(),data)
        case "bytes" | "stack":
            layout = (number(len(data),8),)
            if kind == "stack":
                layout += (number(stride),)
            else:
                stride = 0
            return Description(kind,layout,(),signed_bytes(data,stride))
        case _:
            raise ValueError(f"unsupported format {kind}")


def synthesize_file(doc):
    match doc.kind:
        case "in01" | "ex01":
            seed,ticks = doc.layout
            program = Program(int.from_bytes(seed,"little",signed=True),integer(ticks),doc.payload)
            if doc.kind == "in01":
                return program.implicit()
            return program.table(array("Q",doc.fields[0]))
        case "jpeg":
            dct = DCT.layout(*doc.layout,doc.fields)
            return native().jpeg_pack(*doc.layout,doc.fields,dct.synthesize(doc.payload))
        case "pcm" | "wav":
            samples = PCM.read(doc.layout).synthesize(doc.payload)
            return samples if doc.kind == "pcm" else wave_bytes(doc.fields,samples)
        case "video":
            return b"".join(video_fields(doc))
        case "text":
            return doc.payload
        case "bytes" | "stack":
            stride = integer(doc.layout[1]) if doc.kind == "stack" else 0
            return restore_bytes(doc.payload,integer(doc.layout[0]),stride)
        case _:
            raise ValueError(doc.kind)


def video_fields(doc,positions=None):
    """Return full-frame bytes and PCM separately, with optional real image times."""
    info = Video.read(doc.layout)
    return info.synthesize(doc.payload,info.audio(doc.fields),positions)


def tokenize(data, kind, **parameters):
    return analyze_file(data,kind,**parameters).encode().tokens


def decode_tokens(ids):
    if not isinstance(ids,array):
        ids = array("H",ids)
    if not ids or ids[0] != LIVE_BOS:
        raise ValueError("missing start token")
    return file_reader().consume(ids[1:]).complete()


def detokenize(ids):
    return decode_tokens(ids).render()
