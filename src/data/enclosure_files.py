"""Public file-to-description, description-to-digits and inverse boundaries."""
from __future__ import annotations

from array import array
from typing import NamedTuple

from .enclosure import LIVE_BOS, Ask, Metadata, Sections, Literal, EnclosureReader, Commit, native
from .enclosure_order import Axis, Product, Transfer, order
from .enclosure_media import AtomTable, DCT, ORDER, jpeg_defaults, display_scan
from .parametric_chirplet_codec import CHIRPLET_HEADER
from .enclosure_pcm import PCM, raw_pcm, wave_parts, wave_bytes
from .enclosure_video import Video, video_parts
from .live_guest.wire import MAX_DEPTH, Program, Step, Op, parse, explicit_layout


FORMATS = ("jpeg","text","bytes","stack","wav","pcm","in01","ex01","video","coefficients","pc01","image","chp")
VARIABLE = (1<<32)-1


class Description(NamedTuple):
    kind: str
    layout: tuple[bytes,...]
    fields: tuple[bytes,...]
    payload: tuple | bytes | dict

    @property
    def plan(self):
        return document_order(*self[:3])

    def select(self,*,through=None,families=None):
        """A projection of a declared field. Surviving addresses do not change."""
        if not isinstance(self.payload,tuple):
            raise ValueError("selection requires a finite coefficient field")
        empty = native().Relation()
        return self._replace(payload=tuple(
            r if (through is None or s.depth<=through) and (families is None or s.family in families)
            else empty for s,r in zip(self.plan.sections,self.payload,strict=True)))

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

    def pending_ports(self):
        if not isinstance(self.visible,dict):
            raise ValueError("a program prefix is required")
        if not self.visible:
            return (1,)
        return tuple(c for p,op in self.visible.items() for c in op.children(p)
                     if c not in self.visible)

    def baseline(self):
        data = self.visible
        if not self.sealed:
            if isinstance(data,dict):
                raise EOFError("open program ports have no inherited instruction")
            data += tuple(native().Relation() for _ in range(self.sections-len(data)))
        return Description(self.kind,self.layout,self.fields,data)


def file_prefix(reader):
    if reader.pending is None:
        doc = reader.complete()
        count = (max(doc.payload).bit_length() if isinstance(doc.payload,dict) else len(doc.payload))
        return FilePrefix(*doc,count,True)
    known = reader.published
    if known.get((0,)) in ("in01","ex01") and (1,) in known:
        depth = sum(c.kind.startswith("depth ") for c in reader.cuts)
        rows = {p[1]:v for p,v in known.items() if len(p)==2 and p[0]==3
                and p[1].bit_length()<=depth}
        return FilePrefix(known[0,],known[1,],(),rows,depth,False)
    if not isinstance(reader.pending,Sections):
        raise EOFError("no coefficient section has been opened")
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
        case "chp":
            return AtomTable.defaults()
        case "jpeg":
            return (ORDER,)
        case "pcm" | "wav":
            return PCM(0).layout()
        case "video":
            return Video().layout()
        case "image":
            return Video().layout()[1:4]
        case "text" | "bytes":
            return (bytes(8),)
        case "stack":
            return bytes(8),number(1)
        case "in01" | "ex01":
            return bytes(4),number(1,2)
        case "pc01":
            return number(1,2),bytes(4)
        case _:
            raise ValueError(f"unsupported format {kind}")


class Prior(NamedTuple):
    kind: str = ""
    layout: tuple = ()
    fields: tuple = ()


class Close(NamedTuple):
    kind: None = None


def program_order(depth):
    path = Axis.paths(depth)
    return order((Product("P",(path,),1,("instruction",),(1,0)),))


def instructions(depth_limit, *, arithmetic=False, path=()):
    """The public port frontier licenses only reachable addresses.

    The same plan determines depth, rank and parent as for fixed products.
    The typed terminal is the OCaml instruction grammar. A fork opens its
    successors only after its opcode, ports and immediate are committed.
    """
    leaves = (Op.ADD,Op.MUL,Op.CONST)
    ops = (Op.SUM,Op.DIFF)+leaves
    if not arithmetic:
        ops += (Op.HAAR,)
    rows,opened = {},[(0,)]
    for i,section in enumerate(program_order(depth_limit).sections):
        following = []
        final = section.depth==depth_limit
        for site,(j,) in section.licensed(opened):
            p = j+1
            op = yield Ask(path+(p,0),leaves if arithmetic and final else ops,"program")
            mask = arg = 0
            if op.fork:
                masks = (3,) if arithmetic else ((0,) if final else range(4))
                mask = yield Ask(path+(p,2),masks,"route")
            if op.immediate:
                arg = yield Ask(path+(p,1),range(-32768,32768),"program")
            rows[p] = Step(op,arg,mask)
            yield Commit(i,site,rows[p],path+(p,))
            following.extend((c-1,) for c in rows[p].children(p))
        yield f"depth {section.depth}"
        if not following:
            break
        opened = following
    return rows


def document_order(kind,layout,fields):
    """Resolve one public declaration, identically at writer and reader."""
    match kind:
        case "chp":
            roots = tuple(AtomTable.read(layout).products())
        case "jpeg":
            roots = tuple(DCT.layout(*layout,fields).products())
        case "pcm" | "wav":
            roots = PCM.read(layout).products()
        case "video" | "image":
            info = Video.read(layout)
            roots = (*info.products(),*info.audio(fields).products())
        case "in01" | "ex01":
            return program_order(MAX_DEPTH)
        case "pc01":
            from .live_guest.prism import LEVELS, PARENTS
            ticks = Axis.fixed("tick",integer(layout[0]))
            field = Axis.linked("operand",PARENTS)
            # A command may be absent. A present command has exactly the
            # operand alphabet that the timed machine can execute.
            roots = tuple(Product("P",(ticks,field._replace(first=f,stop=f+1)),1,
                                  ("command",),(1,1) if f==2 else (limit,0),1)
                          for f,limit in enumerate(LEVELS))
        case "stack":
            n,stride = map(integer,layout)
            if not stride:
                raise ValueError("a stack history needs a positive byte stride")
            count,tail = divmod(n,stride)
            t = Axis.fixed("snapshot",count+bool(tail))
            b = Axis.fixed("byte",stride)
            # Separate only the partial row. Earlier XOR transitions for
            # the same byte precede their consumers in the product walk.
            roots = ()
            if count:
                roots += (Product("stack",(t._replace(stop=count),b),1,("xor",),(127,128),1),)
            if tail:
                roots += (Product("stack",(t._replace(first=count),b._replace(stop=tail)),1,
                                  ("xor",),(127,128),1),)
        case "coefficients" | "bytes":
            n = integer(layout[0])
            bounds = tuple(map(integer,layout[1:])) if kind=="coefficients" else (127,128)
            if bounds[0]>=1<<63 or bounds[1]>1<<63:
                raise ValueError("coefficient alphabet exceeds signed 64-bit values")
            roots = (Product(kind,(Axis.fixed("site",n),),1,("value",),bounds),) if n and sum(bounds) else ()
        case _:
            raise ValueError("literal data has no coefficient address")
    return order(roots)


def file_grammar(prior=None):
    """A shared prior makes a stream. It contains only the last published header."""
    kind = yield (Ask((0,),FORMATS,"file") if prior is None
                  else Ask((0,),(None,)+FORMATS,"release"))
    if kind is None:
        return Close()
    previous = prior if prior is not None and prior.kind == kind else Prior()
    base = previous.layout or defaults(kind)
    layout = yield Metadata((1,),base,(VARIABLE,) if kind == "jpeg" else ())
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
        case "chp":
            sizes = AtomTable.read(layout).sizes
            inherited = (previous.fields if tuple(map(len,previous.fields))==sizes
                         else tuple(map(bytes,sizes)))
            fields = yield Metadata((2,),inherited)
        case "jpeg":
            order, = layout
            inherited = previous.fields if layout == previous.layout else jpeg_defaults(order)
            bounds = tuple(VARIABLE if tag in (0xff,0xd9) else 65533 for tag in order)
            bounds += (VARIABLE,)*(len(inherited)-len(order))
            fields = yield Metadata((2,),inherited,bounds)
        case "pcm" | "wav":
            info = PCM.read(layout)
            if kind == "wav":
                inherited = previous.fields if layout == previous.layout else info.defaults()
                fields = yield Metadata((2,),inherited,
                                        (0,VARIABLE,VARIABLE,VARIABLE,0,VARIABLE))
        case "video":
            info = Video.read(layout)
            if info.audio_frames:
                fields = yield Metadata((2,),previous.fields or PCM(0).layout()[1:])
        case "text":
            yield "header"
            text = yield Literal((3,),integer(layout[0]))
            return Description(kind,layout,fields,text)
    plan = document_order(kind,layout,fields)
    yield "header"
    payload = yield Sections((3,),tuple(s.shape for s in plan.sections),
                             tuple(s.label for s in plan.sections))
    return Description(kind,layout,fields,payload)


def file_reader(prior=None,*,trace=0,retain=True,trace_last=False):
    """Set retain=False for an inverse that keeps positions without copying spellings."""
    return EnclosureReader(file_grammar(prior),trace,retain=retain,trace_last=trace_last)


def next_prior(doc):
    return Prior(doc.kind,doc.layout,doc.fields if doc.kind in ("jpeg","wav","video","chp") else ())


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
                 sites=0,positive=127,negative=128,temporal_rank=0,presentation_law=0):
    match kind:
        case "chp":
            offset = CHIRPLET_HEADER.size
            layout = bytes((temporal_rank,presentation_law)),bytes(data[:offset])
            source = AtomTable.read(layout)
            fields = []
            for length in source.sizes:
                fields.append(bytes(data[offset:offset+length]))
                offset += length
            header = kind,layout,tuple(fields)
            transfer = Transfer(document_order(*header))
            source.transfer(transfer,memoryview(data)[offset:])
            return Description(*header,transfer.finish())
        case "pc01":
            from .live_guest.score import Score, CHANNELS
            score = Score.parse(data)
            header = kind,(number(score.duration,2),bytes(score.guest)),()
            pairs = array("q",(x for t,f,v in score.instructions for x in (t*CHANNELS+f,v)))
            source = native().Relation(memoryview(pairs).cast("B"))
            return Description(*header,Transfer(document_order(*header)).from_sparse((source,)))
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
            header = kind,(order,),tuple(fields)
            return Description(*header,Transfer(document_order(*header)).from_sparse(coefficients))
        case "pcm" | "wav":
            if kind == "wav":
                info,fields,samples = wave_parts(data)
            else:
                info,fields,samples = raw_pcm(data,channels,bits,rate),(),data
            header = kind,info.layout(),fields
            transfer = Transfer(document_order(*header))
            info.analyze(samples,transfer)
            return Description(*header,transfer.finish())
        case "image" | "video":
            if kind=="image":
                if frames not in (0,1) or len(data)!=height*width*lanes:
                    raise ValueError("a still field has exactly one image and no soundtrack")
                frames,fps = 1,1
            info,fields,sound = video_parts(data,height,width,lanes,frames,fps,channels,bits,rate)
            header = kind,info.layout()[1:4] if kind=="image" else info.layout(),fields
            transfer = Transfer(document_order(*header))
            info.analyze(data[:info.pixels],transfer)
            sound.analyze(data[info.pixels:],transfer)
            return Description(*header,transfer.finish())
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
            planes = (native().byte_changes(data,stride),) if data else ()
            header = kind,layout,()
            return Description(*header,Transfer(document_order(*header)).from_sparse(planes))
        case _:
            raise ValueError(f"unsupported format {kind}")


def synthesize_file(doc):
    match doc.kind:
        case "chp":
            body = AtomTable.read(doc.layout).transfer(Transfer(doc.plan,doc.payload))
            return b"".join((doc.layout[1],*doc.fields,body))
        case "pc01":
            from .live_guest.score import Score, CHANNELS, av
            source, = Transfer(doc.plan,doc.payload).to_sparse()
            pairs = iter(memoryview(source.packed()).cast("q"))
            commands = tuple((*divmod(i,CHANNELS),v) for i,v in zip(pairs,pairs))
            return Score(av.Guest(*doc.layout[1]),integer(doc.layout[0]),commands).code()
        case "coefficients":
            return bytes(doc.payload[0].packed()) if doc.payload else b""
        case "in01" | "ex01":
            seed,ticks = doc.layout
            program = Program(int.from_bytes(seed,"little",signed=True),integer(ticks),doc.payload)
            if doc.kind == "in01":
                return program.implicit()
            return program.table(array("Q",doc.fields[0]))
        case "jpeg":
            rows = Transfer(doc.plan,doc.payload).to_sparse()
            return native().jpeg_pack(*doc.layout,doc.fields,list(rows))
        case "pcm" | "wav":
            samples = PCM.read(doc.layout).synthesize(Transfer(doc.plan,doc.payload))
            return samples if doc.kind == "pcm" else wave_bytes(doc.fields,samples)
        case "image" | "video":
            return b"".join(video_fields(doc))
        case "text":
            return doc.payload
        case "bytes" | "stack":
            stride = integer(doc.layout[1]) if doc.kind == "stack" else 0
            n = integer(doc.layout[0])
            if not n:
                return b""
            changes, = Transfer(doc.plan,doc.payload).to_sparse()
            return native().restore_bytes(changes,n,stride)
        case _:
            raise ValueError(doc.kind)


def jpeg_preview(doc):
    """A fresh display scan over the same quantized values, with no pixel refit."""
    if doc.kind!="jpeg":
        raise ValueError("expected JPEG coefficients")
    rows = Transfer(doc.plan,doc.payload).to_sparse()
    return native().jpeg_pack(*display_scan(*doc.layout,doc.fields),list(rows))


def video_fields(doc,positions=None):
    """Return full-frame bytes and PCM separately, with optional real image times."""
    info = Video.read(doc.layout)
    data = Transfer(doc.plan,doc.payload)
    return info.synthesize(data,positions),info.audio(doc.fields).synthesize(data)


class Neighborhood(NamedTuple):
    point: object
    serial: tuple
    enclosure: tuple
    mixed: tuple
    semantic: tuple


def engram_keys(reader,ids=None,*,history=(),since=0):
    """Prehash keys after each traced commitment, usable for the next digit.

    A live reader needs no completed description. For subsequent releases
    pass the actual prefix (no virtual BOS) and the last two public IDs of
    the preceding release as history. 'since' is a local reader ID offset.
    """
    events = reader.events
    if not events:
        return
    stop_id = reader.position[0]
    virtual = 0 if ids is None else stop_id-len(ids)
    if virtual not in (0,1):
        raise ValueError("supply exactly the consumed prefix")
    facts = reader.published
    plan = document_order(facts[0,],facts[1,],facts.get((2,),()))
    for event in events:
        if event.stop<=since or event.start==event.stop:
            continue
        section = plan.sections[event.section]
        point = section.point(event.site)
        parent,role = section.context(event.site)
        if point.component=="instruction":
            p = point.coordinates[0][1]+1
            if p>1:
                q = p//2
                parent += (Step(facts[3,q,0],facts.get((3,q,1),0),facts.get((3,q,2),0)),)
        stop = event.stop-virtual
        suffix = (tuple(reader._io.suffix(event.stop,3)) if ids is None
                  else tuple(ids[max(0,stop-3):stop]))
        if len(suffix)<3:
            suffix = (tuple(history[-2:])+suffix)[-3:]
        digit = suffix[-1]
        mixed = (parent,suffix[-3],digit) if len(suffix)==3 else ()
        yield event,Neighborhood(point,suffix,(parent,role,digit),mixed,(parent,role,event.value))


def coefficient_events(doc,encoded):
    """Display the same addresses that the canonical traversal inverted."""
    if not encoded.events:
        return
    plan = doc.plan
    for event in encoded.events:
        p = plan.sections[event.section].point(event.site)
        coords = dict(p.coordinates)
        if "port" in coords:
            coords["port"] = bin(coords["port"]+1)[3:] or "root"
        label = " ".join(f"{k} {v}" for k,v in coords.items())
        yield event,f"{p.family} {p.instance} {label} channel {p.channel} {p.component}"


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
