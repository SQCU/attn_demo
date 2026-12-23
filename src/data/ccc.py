"""Closure collapsing codec. Only the spelling *inside* a value section varies."""
from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import SimpleQueue
from threading import local
from typing import NamedTuple

from .enclosure import ReleaseReader, ReleaseWriter, file_reader
from .reference_tokenizers import LeafTokenizer
from .enclosure_order import native


class LeafSpan(NamedTuple):
    ordinal: int
    first: int
    stop: int
    text: bool


class Segment(NamedTuple):
    """An observed wire interval. Roles are inferred from the existing cursor."""
    role: str
    first: int
    stop: int
    ordinal: int | None
    ids: memoryview


def _text(section):
    return section.family=="text" and section.product.encoding=="octet"


def _schedule(record):
    """Use the native writer's cuts. An empty interval never contributes an ID."""
    if record.header is None:
        yield "close",None,0,record.position
        return
    yield "header_support",None,0,record.metadata_support_end
    if record.metadata_support_end!=record.header_end:
        yield "header_values",None,record.metadata_support_end,record.header_end
    spans = iter(record.value_spans())
    for stage in record.stages:
        if stage.start!=stage.support_end:
            yield "support",None,stage.start,stage.support_end
        for j in range(stage.first,stage.stop):
            a,b = next(spans)
            if a!=b:
                yield "value",j,a,b


def leaf_spans(record):
    """Nonempty value strings. All intervening bytes are literal CCC controls."""
    sections = record.header.sections if record.header else ()
    for _,j,a,b in _schedule(record):
        if j is not None:
            yield LeafSpan(j,a,b,_text(sections[j]))


def _wire(record):
    wire = record.wire
    if len(wire)!=record.position or record.question is not None:
        raise ValueError("need a complete retained publication")
    return wire


def _ids(ids):
    if isinstance(ids,memoryview) and ids.format in ("I","H") and ids.c_contiguous and ids.ndim==1:
        return ids
    return memoryview(array("I",ids))


class _Expansion:
    """Pause the regular reader only at the marked octet sections."""
    def __init__(self,marked):
        self.target = 0 if marked else None
        self.targets = self.marker = None

    def take(self,reader,raw,pos):
        while pos<len(raw):
            if self.marker is not None:
                pos,value = self.marker.read(raw,pos)
                if value is None:
                    break
                reader.read(value)
                self.marker = None
                self.target = next(self.targets,None)
                continue
            pos = reader.take(raw,pos,stop_before=self.target)
            if self.target is None or reader.header is None:
                break
            if self.targets is None:
                self.targets = (j for j,s in enumerate(reader.header.sections) if _text(s))
                self.target = next(self.targets,None)
                continue
            q = reader.question
            if q is None or q.scope!="value" or q.owner<self.target:
                break
            if q.owner>self.target:
                self.target = next(self.targets,None)
            else:
                from _reference_pieces import Unmarker
                self.marker = Unmarker(reader.support_counts(self.target).occupied)
        return pos


def _dispatch(slot,operation,args,kwargs):
    return operation(slot.codec,*args,**kwargs)


class _ChannelPool(ThreadPoolExecutor):
    """One mutable channel per active thread. No lock on the data path."""
    def __init__(self,channels):
        self._slot = slot = local()
        self._channels = len(channels)
        available = iter(channels)
        def acquire():
            slot.codec = next(available)
        super().__init__(max_workers=len(channels),initializer=acquire,thread_name_prefix="ccc")

    def submit(self,operation,/,*args,**kwargs):
        return super().submit(_dispatch,self._slot,operation,args,kwargs)

    def feed(self,operation,arrivals,emit,*,pending=0):
        """Consume indexed items as their backing pages become available.

        The producer controls the window. No future or channel acquisition
        per document, and a worker never blocks on an unread file extent.
        """
        ready = SimpleQueue()
        # A dequeue releases one place in the producer's window. There
        # is no task completion ledger or join on individual documents.
        # For an unbounded producer no receipt queue is needed.
        taken = SimpleQueue() if pending>0 else None
        errors = deque()
        def drain(codec):
            while (item := ready.get()) is not None:
                if taken is not None:
                    taken.put(None)
                # Keep draining issued items if a consumer fails. Otherwise
                # the producer could be blocked putting a final sentinel.
                if errors:
                    continue
                try:
                    index,value = item
                    emit(index,operation(codec,value))
                    del value,item
                except BaseException as error:
                    errors.append(error)
        active = [self.submit(drain) for _ in range(self._channels)]
        try:
            if taken is None:
                for item in arrivals:
                    ready.put(item)
            else:
                free = pending
                for item in arrivals:
                    if free:
                        free -= 1
                    else:
                        taken.get()
                    ready.put(item)
        finally:
            for _ in active:
                ready.put(None)
            for task in as_completed(active):
                task.result()
        if errors:
            raise errors[0]

    def consume(self,operation,items,emit):
        """Process a ready sequence without one Future per document.

        Each free channel calls operation(codec,items[index]) and delivers
        emit(index,result) on that same worker before taking more work.
        Keep items immutable during the call. The sink can run concurrently.
        """
        ready = deque(range(len(items)))
        def drain(codec):
            while True:
                try:
                    index = ready.popleft()
                except IndexError:
                    return
                emit(index,operation(codec,items[index]))
        active = [self.submit(drain) for _ in range(min(self._channels,len(ready)))]
        for task in as_completed(active):
            task.result()


class Observation:
    """Typed CCC output. Materialize source bytes only on a caller's request."""
    __slots__ = ("_read","_tape")

    def __init__(self, read, tape=None):
        self._read = read
        self._tape = tape

    @property
    def records(self):
        return self._read.records

    @property
    def pending(self):
        return self._read.pending

    @property
    def tail(self):
        return self._read.tail

    @property
    def closed(self):
        return self._read.closed

    @property
    def wire(self):
        return self._read.wire

    def replay(self):
        return self.wire if self._tape is None else self._tape

    def outer(self, limit=64<<20):
        """Materialize a byte source plus surviving closures, or None for a different basis."""
        return self._read.outer(limit)

    def project(self, index=0, *, max_rows=1<<20):
        """Expand a complete supported record to the existing sparse Description."""
        from .enclosure import Description
        from .enclosure_schema import read_fields
        item = self.records[index]
        rows = item.project_rows(max_rows)
        *facts,part = read_fields(item.fields)
        return Description(*facts,tuple(rows),part,"staged" if item.staged else "whole")

    def render(self, *, spans=False, limit=64<<20):
        """Explicit physical projection. A file renderer can require complete data."""
        outer = self.outer(limit)
        if outer is not None:
            return outer.data
        if len(self.records)!=1 or self.tail:
            raise ValueError("select a physical record before rendering")
        doc = self.project()
        if spans:
            from .enclosure_frames import restore_spans
            return restore_spans(doc)
        return doc.render()


class Detokenizer:
    """Incremental CCC byte input. Feed boundaries have no grammatical meaning."""
    def __init__(self, *, credit=64<<20):
        self._reader = native().Detokenizer(credit)

    def feed(self, raw):
        self._reader.feed(raw)
        return self

    def finish(self):
        return Observation(self._reader.finish())


class CCC:
    """Use a shared leaf vocabulary at both ends. Literal mode is byte-for-byte CL3."""
    def __init__(self,leaf=None,*,workers=0,id_bytes=None):
        self.leaf = LeafTokenizer() if leaf is None else leaf
        literal = self.leaf.method=="literal"
        if id_bytes is None:
            id_bytes = 1 if literal else 4
        widths = (1,) if literal else (2,4)
        if id_bytes not in widths or len(self.leaf)>1<<(8*id_bytes):
            raise ValueError("ID width cannot represent this leaf vocabulary")
        self.id_bytes = id_bytes
        self.workers = workers
        self.device = None
        self._device_pack = self._device_expansion = False

    def prepare_mesh(self,library,*,ane_rows=None,pack=False):
        """Bind direct AIR word transitions and optionally an ANE scan tile.

        The library is the compiled output of tools/ccc_air.py. Feed trusted
        kernel bytes, never the byte stream being tokenized. By default only
        the action table goes to the GPU. Select zero rows to also expand on
        GPU and CPU, or a positive multiple of 64 to add the ANE scan.
        Set pack to submit eligible value tiles to the forward GPU kernel.
        """
        self.leaf.compile_actions()
        self.device = self.leaf._engine.cooperate(library,0 if ane_rows is None else ane_rows)
        self._device_expansion = ane_rows is not None
        self._device_pack = pack
        return self.device.layout

    def channel(self):
        """Own an independent work queue while sharing all immutable dictionary tables."""
        other = CCC(self.leaf,workers=self.workers,id_bytes=self.id_bytes)
        if self.device is not None:
            other.device = self.device.channel()
            other._device_pack = self._device_pack
            other._device_expansion = self._device_expansion
        return other

    def pool(self,requests,*,device_requests=None):
        """Submit independent operations as pool.submit(CCC.detokenize,ids).

        An operation receives a private channel as its first argument. Each
        future can be consumed immediately on completion. tokenize_into emits
        on the worker thread, so use a separate sink per open publication.
        A mixed pool assigns work to whichever channel becomes free first.
        """
        if device_requests is None:
            device_requests = requests if self.device is not None else 0
        if not 0<=device_requests<=requests or device_requests and self.device is None:
            raise ValueError("each requested device slot needs a prepared channel")
        channels = [self.channel() for _ in range(device_requests)]
        channels.extend(CCC(self.leaf,workers=self.workers,id_bytes=self.id_bytes) for _ in range(requests-device_requests))
        return _ChannelPool(channels)

    def _jobs(self,record):
        if record._io is None:
            raise ValueError("unstarted publication")
        text = [j for j,s in enumerate(record.header.sections) if _text(s)] if (
            self.leaf.marked and record.header is not None) else ()
        return record._io,text,self.leaf.method=="land",self.workers

    def segments(self,record):
        """Emit the controls and individual sealed leaves in publication order."""
        wire = _wire(record)
        literal = self.leaf.method=="literal"
        sections = record.header.sections if record.header else ()
        for role,j,a,b in _schedule(record):
            if literal:
                ids = memoryview(wire)[a:b]
            elif j is None:
                ids = self._controls(wire[a:b])
            else:
                encode = self.leaf.encode_text if _text(sections[j]) else self.leaf.encode
                ids = encode(wire[a:b],compact=self.id_bytes==2)
            yield Segment(role,a,b,j,ids)

    def pack(self,record):
        """Accept the committed native writer or a retaining reader."""
        return self._pack_from(record,0)

    def _pack_from(self,record,first):
        if self.leaf.method=="literal":
            return record._io.fragment(first,record.position) if first else _wire(record)
        engine = self.device if self._device_pack else self.leaf._engine
        args = (record._io,self.workers) if self._device_pack else self._jobs(record)
        if self.id_bytes==2:
            return memoryview(engine.pack16(*args,first)).cast("H")
        return memoryview(engine.pack(*args,first)).cast("I")

    def _controls(self,raw):
        if self.leaf.method=="literal":
            return raw
        from _reference_pieces import literals
        compact = self.id_bytes==2
        return memoryview(literals(raw,compact)).cast("H" if compact else "I")

    @staticmethod
    def ids32(ids):
        """Widen a short tape only for a consumer requiring native uint32 IDs."""
        ids = _ids(ids)
        if ids.format=="H":
            from _reference_pieces import ids32
            return memoryview(ids32(ids)).cast("I")
        return ids

    def _body_into(self,record,emit):
        if record.position>record.header_end:
            emit(self._pack_from(record,record.header_end))

    def pack_into(self,record,emit):
        """Deliver the retained declaration immediately, then the rest of the tape."""
        if record._io is None or not record._io.ready:
            raise ValueError("need a complete retained publication")
        if record.header is None:
            emit(self.pack(record))
            return
        emit(self._controls(record._io.fragment(0,record.header_end)))
        self._body_into(record,emit)

    def encode_into(self,doc,emit,*,prior=None):
        """The first call to emit precedes any CL3 body traversal."""
        record = self.canonical(doc,prior=prior,on_header=lambda b:emit(self._controls(b)))
        self._body_into(record,emit)

    def _acquire(self,data,kind,disclosure,emit,options):
        from .enclosure_files import analyze_file
        record = file_reader()
        def declare(header):
            record._envelope(header._replace(disclosure=disclosure))
            if emit is not None:
                emit(self._controls(record._io.wire))
        doc = analyze_file(data,kind,_on_declaration=declare,**options)._replace(disclosure=disclosure)
        record._body(doc,device=self.device if self._device_pack else None)
        return record

    def tokenize_into(self,data,kind,emit,*,disclosure="staged",**options):
        """Emit the declaration when known. On success fragments concatenate to tokenize().

        If acquisition fails later the receiver must discard the open publication.
        """
        self._body_into(self._acquire(data,kind,disclosure,emit,options),emit)

    def expand(self,ids,*,_index=False):
        """Literal piece expansion before marker inversion and CL verification."""
        if self.device is not None and self._device_expansion:
            return self.device.expand(self.ids32(ids),_index)
        if _index:
            return self.leaf._engine.decode(ids,self.workers,True)
        return self.leaf.decode(ids,workers=self.workers)

    def actions(self,reader):
        """Bind one PathPiece-L cursor to the next free CL3 value section.

        Use the ordinary reader for literal controls. Calling take or read on
        the cursor advances that same reader, including all forced consequences.
        """
        self.leaf.compile_actions()
        if reader.header is None:
            raise ValueError("supply the public declaration and the section support first")
        engine = self.device if self.device is not None else self.leaf._engine
        return engine.field(reader._io)

    def canonical(self,doc,*,prior=None,on_header=None):
        """Write the declared source, independent of dictionary spelling."""
        return file_reader(prior).write(doc,on_header=on_header,
                                        device=self.device if self._device_pack else None)

    def encode(self,doc,*,prior=None):
        return self.pack(self.canonical(doc,prior=prior))

    def _verify(self,reader,packed,offset=0,expanded=None):
        """Compare in place, one segment at a time. Return the byte offset."""
        return self.leaf._engine.verify(*self._jobs(reader),packed,offset,expanded)

    def unpack(self,ids,*,prior=None):
        """Read exactly one record. The chart identifies every string role.

        A fused alias of a control, a cross-section piece or a different
        segmentation of the same bytes is outside the canonical language.
        """
        return self._read(ids,prior,True)

    def _read(self,ids,prior,retain):
        reader = file_reader(prior,retain=retain)
        if self.leaf.method=="literal":
            reader.read(self.leaf.decode(ids))._require_complete()
            return reader
        # The optional device inverse has uint32 input. Keep the very
        # same storage through its replay proof. Host expansion reads
        # either native representation directly.
        ids = self.ids32(ids) if self._device_expansion else _ids(ids)
        indexed = (not retain and self.leaf.method=="pathpiece" and
                   isinstance(ids.obj,bytes) and len(ids)>=4096)
        expanded = self.expand(ids,_index=indexed)
        raw = expanded.wire if indexed else expanded
        end = _Expansion(self.leaf.marked).take(reader,raw,0)
        reader._require_complete()
        wire = None if retain else expanded
        if end!=len(raw) or self._verify(reader,ids,expanded=wire)!=ids.nbytes:
            raise ValueError("noncanonical CCC token sequence")
        return reader

    def encode_many(self,records):
        """Yield one committed ID slice per publication, then the CL stream close."""
        tx = ReleaseWriter()
        for doc in records:
            yield self.pack(tx.write(doc))
        end = tx.finish().wire
        yield self._controls(end)

    def decode_many(self,fragments):
        """Consume arbitrary ID fragments. No extra offsets or length prefix.

        A release becomes visible only once its canonical spelling is known.
        Keep at most one open release and the current transport fragment.
        """
        if self.leaf.method=="literal":
            from .enclosure import deserialize_many
            yield from deserialize_many(map(self.leaf.decode,fragments))
            return
        rx = ReleaseReader(retain=True)
        pending = bytearray()
        carry = b""
        expand = _Expansion(self.leaf.marked)
        for part in fragments:
            ids = self.ids32(part)
            pending.extend(ids.cast("B"))
            raw = carry+self.expand(ids)
            consumed = pos = 0
            while pos<len(raw):
                if rx.closed:
                    raise ValueError("data after stream close")
                reader = rx.current
                pos = expand.take(reader,raw,pos)
                if reader.question is not None:
                    break
                consumed = self._verify(reader,pending,consumed)
                doc = rx.commit()
                expand = _Expansion(self.leaf.marked)
                if doc is not None:
                    yield doc
            carry = raw[pos:]
            del pending[:consumed]
        if not rx.closed or carry or pending:
            raise EOFError("incomplete CCC stream")

    def decode(self,ids,*,prior=None):
        # Text with case markers has a different expansion from the CL3
        # wire. In every other case verify against the existing byte buffer.
        return self._read(ids,prior,self.leaf.marked).complete()

    def tokenize(self,data,kind="bytes",*,disclosure="staged",on_header=None,**options):
        """Return one contiguous tape. on_header receives its early prefix, if requested."""
        if (self.leaf.method=="literal" and kind=="bytes" and disclosure=="staged"
                and on_header is None and not options and self.device is None):
            return native().tokenize(data)
        return self.pack(self._acquire(data,kind,disclosure,on_header,options))

    def detokenize(self,ids,*,credit=64<<20):
        """Read every finite CCC byte string. Strict spelling checks remain in decode()."""
        if self.leaf.method=="literal":
            return Observation(native().detokenize(self.expand(ids),credit))
        ids = _ids(ids)
        tape = memoryview(ids.tobytes()).cast(ids.format)
        return Observation(native().detokenize(self.expand(tape),credit,self.leaf.marked),tape)
