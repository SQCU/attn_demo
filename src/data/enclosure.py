"""Canonical publication of declared closures. The token alphabet is bytes.

This layer reads a declaration, then sparse supports and their bodies. It
has no source parsers, fitted transforms, modality registry or ML imports.
"""
from __future__ import annotations
from typing import NamedTuple

from .enclosure_order import Product, native, order
from .enclosure_schema import Part, SparseBytes, header_fields, read_fields


def sparse_rows(pairs=b""):
    """Read little-endian (u64 ordinal, i64 value) pairs in any physical order."""
    return native().Relation(pairs)


class Description(NamedTuple):
    """A parse result. The kind is an opaque label throughout the wire path."""
    kind: str
    layout: tuple[bytes | SparseBytes,...]
    fields: tuple[bytes | SparseBytes,...]
    roots: tuple[Product,...]
    payload: tuple
    part: Part | None = None
    disclosure: str = "staged"

    @property
    def staged(self):
        if self.disclosure not in ("staged","whole"):
            raise ValueError("expected staged or whole disclosure")
        return self.disclosure=="staged"

    @property
    def plan(self):
        return order(self.roots)

    @property
    def sections(self):
        all_sections = self.plan.sections
        if self.part is None:
            return all_sections
        key,lo,hi = self.part
        if not key or not 0<=lo<hi<=len(all_sections):
            raise ValueError("invalid publication interval")
        return all_sections[lo:hi]

    def interval(self,key,first,stop):
        """Explicit publication choice over a fixed source chart."""
        if self.part is not None:
            raise ValueError("already a partial observation")
        return self._replace(payload=self.payload[first:stop],part=Part(key,first,stop))

    def select(self,*,through=None,families=None):
        """Keep the original domain and replace unrequested detail by inheritance."""
        empty = sparse_rows()
        return self._replace(payload=tuple(
            r if (through is None or s.depth<=through) and (families is None or s.family in families)
            else empty for s,r in zip(self.sections,self.payload,strict=True)))

    def encode(self,*,trace=0,trace_last=False):
        return file_reader(trace=trace,trace_last=trace_last).write(self)

    def render(self):
        if self.part is not None:
            raise ValueError("assemble section intervals before rendering")
        from .enclosure_files import synthesize_file
        return synthesize_file(self)


class Cut(NamedTuple):
    kind: str
    octets: int


class Stage(NamedTuple):
    """Half-open section interval. Offsets are local to this publication."""
    first: int
    stop: int
    start: int
    support_end: int
    end: int | None


class HeaderCounts(NamedTuple):
    fields: int
    changed: int
    octets: int
    edits: int
    resized: int


class SupportCounts(NamedTuple):
    occupied: int
    runs: int
    committed: int


class Question(NamedTuple):
    """Before the next byte. Owner and anchor are local to this record."""
    scope: str
    operation: str
    owner: int | None
    anchor: int | None
    digit: int


class Event(NamedTuple):
    section: int
    start: int
    stop: int
    site: int
    value: int
    recent: int

    @property
    def serial(self):
        return tuple(self.recent.to_bytes(3,"big"))


class FilePrefix(NamedTuple):
    header: Description
    visible: tuple
    sealed: bool

    def baseline(self):
        """An explicit projection. No such defaulting happens on short reads."""
        n = len(self.header.sections)-len(self.visible)
        return self.header._replace(payload=self.visible+(sparse_rows(),)*n)


class Reader:
    """The writer and incremental reader execute the same native traversal."""
    def __init__(self,prior,trace,retain,trace_last,history,can_close):
        self.prior = prior
        self.trace = (1<<64)-1 if trace is None else trace
        self.retain = retain
        self.trace_last = trace_last
        self.before = 3 if history else 0
        self.recent = history._io.recent if history else 0
        self._version = history._io.version if history else 3
        self._can_close = can_close
        self._io = self.header = self.header_end = None

    def _envelope(self,doc=None,*,closing=False):
        writing = doc is not None or closing
        self._io = io = native().Session(writing,self.retain)
        io.trace_limit,io.trace_last,io.recent = self.trace,self.trace_last,self.recent
        fields = header_fields(doc) if doc is not None else ()
        io.envelope(self.prior is None,self.prior or (),fields,closing,
                    3 if writing else self._version,doc is None or doc.staged,
                    self._can_close)

    def _begin(self,doc=None,*,closing=False,on_header=None,device=None):
        self._envelope(doc,closing=closing)
        if self._io.ready and not self._io.closed:
            if on_header is not None:
                on_header(self._io.wire)
            self._body(doc,device=device)

    def _body(self,doc=None,*,device=None):
        io = self._io
        self.header_end = io.octets
        if doc is None:
            *facts,part = read_fields(io.fields)
            self.header = Description(*facts,(),part,"staged" if io.staged else "whole")
        else:
            self.header = doc._replace(payload=())
        shape = tuple((*s.shape,("signed","observed","octet").index(s.product.encoding),s.depth)
                      for s in self.header.sections)
        if device is None:
            io.sections(shape,doc.payload if doc is not None else ())
        else:
            device.sections(io,shape,doc.payload)

    def write(self,doc,*,on_header=None,device=None):
        """Optionally deliver the committed declaration before encoding the body."""
        if self._io is not None:
            raise ValueError("publication already started")
        self._begin(doc,on_header=on_header,device=device)
        return self

    def take(self,data,start,*,stop_before=None):
        """Stop before a section's first value when a leaf needs its support."""
        if self._io is None:
            self._begin()
        io = self._io
        if self.header is None:
            start = io.read(data,start)
            if not io.ready or io.closed:
                return start
            self._body()
        return io.read(data,start) if stop_before is None else io.read_until(data,start,stop_before)

    def read(self,data):
        if self.take(data,0)!=len(data):
            raise ValueError("trailing data after publication")
        return self

    def _require_complete(self):
        if self._io is None or not self._io.ready:
            raise EOFError("incomplete publication")
        if self._io.closed:
            raise ValueError("expected a publication, got end of stream")

    def complete(self):
        self._require_complete()
        return self.header._replace(payload=tuple(self._io.rows))

    @property
    def wire(self):
        return self._io.wire if self._io is not None else b""

    @property
    def position(self):
        return self._io.octets if self._io is not None else 0

    @property
    def serial(self):
        data = self._io.recent if self._io is not None else self.recent
        return tuple(data.to_bytes(3,"big")[max(0,3-self.before-self.position):])

    @property
    def partial_integer(self):
        return bool(self._io and not self._io.ready and self._io.shift)

    @property
    def version(self):
        if self._io is None or (self.prior is None and self.position<3):
            return None
        return self._io.version

    @property
    def next_bytes(self):
        """Viable octets of the pending primitive. A finished record returns b"".

        Exact for sparse body choices under the decoded chart. A structural
        octet in the header still has to satisfy the declaration syntax.
        """
        if self._io is None:
            self._begin()
        return self._io.choices

    @property
    def question(self):
        """Start a reader if needed. Expose only its currently suspended instruction."""
        if self._io is None:
            self._begin()
        state = self._io.pending
        return Question(*state) if state is not None else None

    @property
    def metadata_support_end(self):
        return (self._io.meta_end or None) if self._io is not None else None

    @property
    def support_end(self):
        """The first stage's support boundary. See stages for later ones."""
        return (self._io.support_end or None) if self._io is not None else None

    @property
    def known_sections(self):
        """All and only sections with complete placement, including empty ones."""
        return self._io.known_sections if self._io else 0

    @property
    def stages(self):
        """Stages whose support is public, with an end once the values commit."""
        return tuple(Stage(*s[:4],s[4] or None) for s in self._io.stages) if self._io else ()

    def value_spans(self):
        """One (start, stop) per committed section, excluding stage support."""
        if self.header is not None:
            yield from self._io.value_spans()

    def metadata_runs(self):
        """Changed field, extent, indexed flag and ranges before any header value."""
        if self.metadata_support_end is None:
            raise EOFError("pending metadata support")
        return tuple(self._io.metadata_runs())

    def _placement(self,section):
        if section<0 or (self.header is not None and section>=len(self.header.sections)):
            raise IndexError("section outside declaration")
        if section>=self.known_sections:
            raise EOFError("pending support")
        return self._io

    def support_counts(self,section):
        """Occupied sites, maximal runs and values already read, without expanding the runs."""
        return SupportCounts(*self._placement(section).support_counts(section))

    def runs(self,section,*,limit=None):
        """Half-open ranges. An unfinished mask is distinct from an empty mask."""
        return tuple(self._placement(section).runs(section,(1<<64)-1 if limit is None else limit))

    @property
    def cuts(self):
        if self.support_end is None:
            return ()
        sections = self.header.sections
        return tuple(Cut("support" if i==len(sections) else sections[i].label,n)
                     for i,n in self._io.cuts)

    @property
    def header_counts(self):
        return HeaderCounts(*self._io.header_counts)

    def take_events(self):
        return tuple(Event(*x) for x in self._io.take_trace()) if self._io else ()

    @property
    def events(self):
        return tuple(Event(*x) for x in self._io.trace) if self._io else ()


def file_reader(prior=None,*,trace=0,retain=True,trace_last=False,history=None,can_close=True):
    return Reader(prior,trace,retain,trace_last,history,can_close)


def file_prefix(reader):
    if reader.support_end is None:
        raise EOFError("support is still open")
    io = reader._io
    return FilePrefix(reader.header,tuple(io.rows[:io.complete_sections]),io.ready)


def serialize(doc):
    return doc.encode().wire


def decode_tokens(data):
    return file_reader(retain=False).read(data).complete()


class Publication(NamedTuple):
    wire: bytes
    header_end: int
    support_end: int
    stages: tuple[Stage,...] = ()


def _advance(active,doc):
    """Only declared, disjoint lower-set extensions can continue an open key."""
    if doc.part is None:
        return
    key,first,stop = doc.part
    chart = doc[:4]
    if active.get(key,(chart,0))!=(chart,first):
        raise ValueError("changed chart or out-of-order continuation")
    if stop==len(doc.plan.sections):
        active.pop(key,None)
    else:
        active[key] = chart,stop


class ReleaseWriter:
    def __init__(self):
        self.prior = None
        self.active = {}
        self.closed = False

    def write(self,doc):
        """Keep section cuts for callers spelling the leaves separately."""
        if self.closed:
            raise ValueError("stream is closed")
        tx = file_reader(self.prior).write(doc)
        _advance(self.active,doc)
        self.prior = header_fields(doc)
        return tx

    def publish(self,doc):
        tx = self.write(doc)
        return Publication(tx.wire,tx.header_end,tx.support_end,tx.stages)

    def finish(self):
        if self.closed or self.active:
            raise ValueError("closed stream or outstanding observations")
        tx = file_reader(self.prior)
        tx._begin(closing=True)
        self.closed = True
        return Publication(tx.wire,tx.position,tx.position)


class ReleaseReader:
    """Feed arbitrary transport fragments. Yield each newly committed record."""
    def __init__(self,*,trace=0,trace_last=False,retain=False):
        self.observation = dict(retain=retain,trace=trace,trace_last=trace_last)
        self.current = file_reader(**self.observation)
        self.active = {}

    def commit(self):
        """Advance a complete native publication, including a stream terminator."""
        rx = self.current
        if rx._io.closed:
            if self.active:
                raise ValueError("incomplete observations at close")
            self.current = None
            return None
        doc = rx.complete()
        _advance(self.active,doc)
        self.current = file_reader(tuple(rx._io.fields),history=rx,
                                   can_close=not self.active,**self.observation)
        return doc

    def read(self,data):
        pos = 0
        while pos<len(data):
            rx = self.current
            if rx is None:
                raise ValueError("data after stream close")
            pos = rx.take(data,pos)
            if rx._io.ready:
                doc = self.commit()
                if doc is not None:
                    yield doc

    @property
    def closed(self):
        return self.current is None


class Assembly:
    """Accumulate only the observations requested by the caller."""
    def __init__(self):
        self.active = {}
        self.rows = {}

    def publish(self,doc):
        if len(doc.payload)!=len(doc.sections):
            raise ValueError("section count")
        header = doc._replace(part=None,payload=())
        if doc.part is None:
            return FilePrefix(header,doc.payload,True)
        _advance(self.active,doc)
        key = doc.part.key
        rows = self.rows.setdefault(key,[])
        rows.extend(doc.payload)
        complete = key not in self.active
        if complete:
            del self.rows[key]
        return FilePrefix(header,tuple(rows),complete)


def assemble(records):
    """Yield whole observations in completion order."""
    receiver = Assembly()
    for doc in records:
        prefix = receiver.publish(doc)
        if prefix.sealed:
            yield prefix.baseline()
    if receiver.active:
        raise EOFError("missing continuation")


def serialize_many(records):
    tx = ReleaseWriter()
    for doc in records:
        yield tx.publish(doc).wire
    yield tx.finish().wire


def deserialize_many(fragments):
    rx = ReleaseReader()
    for data in fragments:
        yield from rx.read(data)
    if not rx.closed:
        raise EOFError("missing end of stream")
