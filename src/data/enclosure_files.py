"""Public file-to-description, description-to-digits and inverse boundaries."""
from __future__ import annotations

from array import array
from typing import NamedTuple

from .enclosure import Ask, Metadata, Sections, Literal, EnclosureReader, instructions, native
from .enclosure_media import DCT, ORDER, jpeg_defaults
from .enclosure_pcm import PCM, raw_pcm, wave_parts, wave_bytes
from .enclosure_video import Video, video_parts
from .live_program import LIVE_BOS
from .live_guest.wire import MAX_DEPTH, Program, parse, explicit_layout


FORMATS = ("jpeg","text","bytes","stack","wav","pcm","in01","ex01","video","coefficients")
VARIABLE = (1<<32)-1


class Description(NamedTuple):
    kind: str
    layout: tuple[bytes,...]
    fields: tuple[bytes,...]
    payload: tuple | bytes | dict

    def encode(self,*,trace=0,trace_last=False):
        return file_reader(trace=trace,trace_last=trace_last).write(self)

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
        case "coefficients":
            return bytes(8),number(127,8),number(128,8)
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


class Prior(NamedTuple):
    kind: str = ""
    layout: tuple = ()
    fields: tuple = ()


class Close(NamedTuple):
    kind: None = None


def file_grammar(prior=None):
    """A shared prior makes a stream. It contains only the last published header."""
    kind = yield Ask((0,),FORMATS if prior is None else (None,)+FORMATS,"layout")
    if kind is None:
        return Close()
    previous = prior if prior is not None and prior.kind == kind else Prior()
    base = previous.layout or defaults(kind)
    layout = yield Metadata((1,),base,(VARIABLE,) if kind == "jpeg" else ())
    fields = ()
    labels = (kind,)
    match kind:
        case "coefficients":
            extent,positive,negative = map(integer,layout)
            if positive >= 1<<63 or negative > 1<<63:
                raise ValueError("coefficient alphabet exceeds signed 64-bit values")
            shape = ((extent,positive,negative),) if extent and positive+negative else ()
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
            inherited = previous.fields if layout == previous.layout else jpeg_defaults(order)
            bounds = tuple(VARIABLE if tag in (0xff,0xd9) else 65533 for tag in order)
            bounds += (VARIABLE,)*(len(inherited)-len(order))
            fields = yield Metadata((2,),inherited,bounds)
            shape = DCT.layout(*layout,fields).shape
            labels = tuple(f"DCT through {k}×{k}" for k in (1,2,4,8))
        case "pcm" | "wav":
            info = PCM.read(layout)
            if kind == "wav":
                inherited = previous.fields if layout == previous.layout else info.defaults()
                fields = yield Metadata((2,),inherited,
                                        (0,VARIABLE,VARIABLE,VARIABLE,0,VARIABLE))
            shape = info.shape
            labels = tuple(f"audio {d}" for d in range(len(shape)))
        case "video":
            info = Video.read(layout)
            if info.audio_frames:
                fields = yield Metadata((2,),previous.fields or PCM(0).layout()[1:])
            parts = tuple(info.schedule(info.audio(fields)))
            shape = tuple(dims for _,_,dims in parts)
            names = {"I":"image","M":"motion","A":"audio"}
            labels = tuple(f"{names[k]} {d}" for k,d,_ in parts)
        case "text":
            yield "header"
            text = yield Literal((3,),integer(layout[0]))
            return Description(kind,layout,fields,text)
        case "bytes" | "stack":
            if kind == "stack" and not integer(layout[1]):
                raise ValueError("a stack history needs a positive byte stride")
            n = integer(layout[0])
            shape = ((n,127,128),) if n else ()
    yield "header"
    payload = yield Sections((3,),shape,labels)
    return Description(kind,layout,fields,payload)


def file_reader(prior=None,*,trace=0,retain=True,trace_last=False):
    """Set retain=False for an inverse that keeps positions without copying spellings."""
    return EnclosureReader(file_grammar(prior),trace,retain=retain,trace_last=trace_last)


def next_prior(doc):
    return Prior(doc.kind,doc.layout,doc.fields if doc.kind in ("jpeg","wav","video") else ())


class Publication(NamedTuple):
    tokens: array
    wire: bytes
    header_digits: int


class ReleaseWriter:
    """Publish one outstanding observation. No outstanding horizon is needed."""
    def __init__(self):
        self.prior = Prior()

    def publish(self,doc):
        if self.prior is None:
            raise ValueError("stream is closed")
        written = file_reader(self.prior).write(doc)
        start = int(bool(self.prior.kind))
        self.prior = None if isinstance(doc,Close) else next_prior(doc)
        return Publication(written.tokens_from(start),written.wire,written.cuts[0].ids-1)

    def finish(self):
        return self.publish(Close())


class ReleaseReader:
    """Consume any transport fragments. Yield only complete releases."""
    def __init__(self,*,trace=0,trace_last=False):
        self.observation = dict(retain=False,trace=trace,trace_last=trace_last)
        self.current = file_reader(Prior(),**self.observation)
        self.started = False

    def _feed(self,data,wire):
        pos = 0
        if not self.started and len(data):
            if not wire:
                if data[0] != LIVE_BOS:
                    raise ValueError("missing start token")
                pos = 1
            self.started = True
        while pos < len(data):
            if self.current is None:
                raise ValueError("data after stream close")
            pos = self.current.take(data,pos,wire=wire)
            if self.current.pending is None:
                doc = self.current.complete()
                if isinstance(doc,Close):
                    self.current = None
                else:
                    self.current = file_reader(next_prior(doc),**self.observation)
                    yield doc

    def consume(self,ids):
        return self._feed(ids if isinstance(ids,(array,memoryview)) else array("H",ids),False)

    def read(self,data):
        return self._feed(data,True)

    @property
    def closed(self):
        return self.current is None


def analyze_file(data, kind, *, stride=1,channels=1,bits=16,rate=44100,
                 height=0,width=0,lanes=3,frames=0,fps=50,
                 sites=0,positive=127,negative=128):
    match kind:
        case "coefficients":
            layout = tuple(number(n,8) for n in (sites,positive,negative))
            records = native().Relation(data)
            body = (records,) if len(records) or (sites and positive+negative) else ()
            return Description(kind,layout,(),body)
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
                if stride < 1:
                    raise ValueError("a stack history needs a positive byte stride")
                layout += (number(stride),)
            else:
                stride = 0
            body = (native().byte_changes(data,stride),) if data else ()
            return Description(kind,layout,(),body)
        case _:
            raise ValueError(f"unsupported format {kind}")


def synthesize_file(doc):
    match doc.kind:
        case "coefficients":
            return bytes(doc.payload[0].packed()) if doc.payload else b""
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
            n = integer(doc.layout[0])
            return native().restore_bytes(doc.payload[0],n,stride) if n else b""
        case _:
            raise ValueError(doc.kind)


def video_fields(doc,positions=None):
    """Return full-frame bytes and PCM separately, with optional real image times."""
    info = Video.read(doc.layout)
    return info.synthesize(doc.payload,info.audio(doc.fields),positions)


def coefficient_events(doc,encoded):
    """Resolve a bounded native trace using exactly the decoded layout."""
    if not encoded.events:
        return
    if doc.kind == "jpeg":
        dct = DCT.layout(*doc.layout,doc.fields)
    if doc.kind == "video":
        info = Video.read(doc.layout)
        pcm = info.audio(doc.fields)
        schedule = tuple(info.schedule(pcm))
    if doc.kind in ("pcm","wav"):
        pcm = PCM.read(doc.layout)
    for e in encoded.events:
        d,j = e.section,e.site
        match doc.kind:
            case "jpeg":
                label = dct.address(d,j)
            case "pcm" | "wav":
                label = pcm.label(d,j)
            case "video":
                k,level,_ = schedule[d]
                label = pcm.label(level,j) if k == "A" else info.address(k,level,j)
            case "stack":
                t,b = divmod(j,integer(doc.layout[1]))
                label = f"snapshot {t} byte {b} XOR"
            case _:
                label = f"{doc.kind} site {j}"
        yield e,label


def coefficient_matches(left,right,a,b,*,shared_history):
    """Compare two same-layout published records at coefficient commitments.

    Supply completed readers and their actual ID buffers, without the horizon
    seal. A first record includes BOS. Later releases omit its virtual copy.
    Set shared_history only while the entire preceding stream is identical.
    """
    if left.complete()[:3]!=right.complete()[:3]:
        raise ValueError("different coefficient coordinate systems")
    header = left.cuts[0].ids + len(a) - left.position[0]
    if header != right.cuts[0].ids + len(b) - right.position[0]:
        raise ValueError("different header extents")
    return left._io.coefficient_matches(a,b,header,shared_history)


def tokenize(data, kind, **parameters):
    return analyze_file(data,kind,**parameters).encode().tokens


def decode_tokens(ids):
    if not isinstance(ids,(array,memoryview)):
        ids = array("H",ids)
    if not ids or ids[0] != LIVE_BOS:
        raise ValueError("missing start token")
    return file_reader(retain=False).consume(ids,start=1).complete()


def detokenize(ids):
    return decode_tokens(ids).render()
