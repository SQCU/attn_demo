"""The Ask, Cut and changes interpreter in docs/metadata-bidirectional-ocaml.md.

A grammar is a generator. Its suspended frame is the continuation. Only the
writer's separate lookup cursor has access to the supplied source facts.
"""
from __future__ import annotations

from array import array
from itertools import combinations
from typing import NamedTuple

LIVE_BOS = 1024
LIVE_VOCABULARY = LIVE_BOS+1


class Cut(NamedTuple):
    kind: str
    ids: int
    octets: int


class Next(NamedTuple):
    """The optional next record of the OCaml grammar. None seals this scope."""
    first: int
    stop: int

    def __len__(self):
        return self.stop-self.first+1

    def index(self, site):
        return 0 if site is None else 1+range(self.first,self.stop).index(site)

    def __getitem__(self, rank):
        return None if not rank else self.first+rank-1


class Ask(NamedTuple):
    path: tuple
    domain: object
    label: str = "field"

    def given(self, x):
        self.domain.index(x)
        return self._replace(domain=(x,))


class _Lookup:
    """Read sorted nondefault sites once per active scope, only on the writer."""
    def __init__(self, facts):
        self.facts = facts
        self.open = {}

    def __call__(self, q):
        data = self.facts
        for key in q.path:
            data = data[key]
        if isinstance(q,Ask) and isinstance(q.domain,Next):
            if not q.domain.first:
                self.open[q.path] = iter(sorted(data)) if isinstance(data,dict) else iter(data)
            j = next(self.open[q.path],None)
            if j is None or j+1 == q.domain.stop:
                del self.open[q.path]
            return j
        return data


def changes(scope,limit,enter,*,label="support"):
    """Structured records can pose further questions after choosing a site."""
    out,i = {},0
    while i < limit:
        j = yield Ask(scope,Next(i,limit),label)
        if j is None:
            break
        out[j] = yield from enter(scope+(j,))
        i = j+1
    return out


class Metadata(NamedTuple):
    path: tuple
    inherited: tuple[bytes,...]
    limits: tuple[int,...] = ()  # zero means the inherited extent is fixed


class HeaderCounts(NamedTuple):
    fields: int
    changed: int
    octets: int
    edits: int
    resized: int


class Sections(NamedTuple):
    path: tuple
    shape: tuple[tuple[int,int,int],...]
    labels: tuple[str,...]


class Event(NamedTuple):
    section: int
    start: int
    stop: int
    site: int
    value: object
    recent: int

    @property
    def serial(self):
        return _digits(self.recent)


def _digits(window):
    """A short prefix can include the start. Unfilled positions are 0xffff."""
    return tuple(x for shift in (32,16,0) if (x:=(window>>shift)&65535)!=65535)


class Commit(NamedTuple):
    section: int
    site: int
    value: object
    path: tuple


class Literal(NamedTuple):
    path: tuple
    count: int


def native():
    import _enclosure
    return _enclosure


class EnclosureReader:
    """The generator describes the observation. Native sections run without the GIL."""
    def __init__(self, grammar, trace=0, *, retain=True, trace_last=False, history=None):
        self.grammar = grammar
        self._trace = (1<<64)-1 if trace is None else trace
        self._history = history._start().recent if history is not None else None
        self._trace_last = trace_last
        self._retain = retain
        self.question = self.result = self._io = None
        self.cuts = []
        self._lookup = None
        self.published = {}
        self._commits = []
        self._last = None
        self._start_id = 1
        self._seen = 0

    def _start(self, source=None):
        if self._io is None:
            self._io = native().Session(source is not None,self._retain)
            if self._history is not None:
                self._io.recent = self._history
            self._io.trace_limit = self._trace
            self._io.trace_last = self._trace_last
            if source is not None:
                self._lookup = _Lookup(source)
            self._resume()
        return self._io

    def _cut(self, name):
        self._io.cut()
        self._start_id = self._io.position[0]
        if self._last is not None:
            self._commits.append(self._last)
            self._last = None
        self._seen = 0
        self.cuts.append(Cut(name,*self._io.position))

    def _resume(self):
        io = self._io
        while io.ready:
            q, answer = self.question, None
            match q:
                case Ask():
                    answer = q.domain[io.answer]
                case Metadata():
                    answer = tuple(io.fields)
                case Sections():
                    answer = tuple(io.rows)
                    self.cuts.extend(Cut(q.labels[k],n,b) for k,n,b in io.cuts)
                case Literal():
                    answer = io.text
            if q is not None:
                self.published[q.path] = answer
            try:
                q = self.grammar.send(answer)
                while isinstance(q,(str,Commit)):
                    if isinstance(q,str):
                        self._cut(q)
                    else:
                        stop = io.position[0]
                        self.published[q.path] = q.value
                        if self._seen<self._trace or self._trace_last:
                            e = Event(q.section,self._start_id,stop,q.site,q.value,io.recent)
                            if self._seen<self._trace:
                                self._commits.append(e)
                            else:
                                self._last = e
                        self._seen += 1
                        self._start_id = stop
                    q = self.grammar.send(None)
            except StopIteration as done:
                self._cut("end")
                self.result, self.question = done.value, None
                return
            self.question = q
            write = self._lookup is not None
            match q:
                case Ask():
                    n = len(q.domain)
                    rank = q.domain.index(self._lookup(q)) if write and n > 1 else 0
                    match q.label:
                        case "text": role = 0
                        case "file": role = 480
                        case "release": role = 496
                        case "layout": role = 256
                        case "support" | "route": role = 512
                        case _: role = 768
                    io.ask(role,n,rank)
                case Metadata():
                    limits = q.limits or (0,)*len(q.inherited)
                    io.metadata(q.inherited,limits,self._lookup(q) if write else ())
                case Sections():
                    io.sections(q.shape,self._lookup(q) if write else ())
                case Literal():
                    io.literal(q.count,self._lookup(q) if write else b"")
                case _:
                    raise TypeError(q)

    def write(self, facts):
        self._start(facts)
        if self.complete() != facts:
            raise ValueError("source contradicts an inherited binding or has extra facts")
        return self

    def take(self,data,pos=0,*,wire):
        """Return the first unconsumed position at a document boundary."""
        operation = self._start().read if wire else self._start().consume
        while self.question is not None:
            pos = operation(data,pos)
            if not self._io.ready:
                break
            self._resume()
        return pos

    def read(self, data):
        if self.take(data,wire=True) != len(data):
            raise ValueError("trailing bytes")
        return self

    def consume(self, ids, start=0):
        if not isinstance(ids,(array,memoryview)):
            ids = array("H",ids)
        if self.take(ids,start,wire=False) != len(ids):
            raise ValueError("trailing tokens")
        return self

    def push(self, token):
        return self.consume((token,))

    def legal(self):
        return range(*self._start().legal)

    def sealed_sections(self):
        """Publish only completed scopes. An unfinished rank stays private."""
        if not isinstance(self.pending,Sections):
            raise ValueError("no open coefficient frontier")
        cuts = self._io.cuts
        end = 1+cuts[-1][0] if cuts else 0
        return tuple(self._io.rows[:end])

    @property
    def pending(self):
        self._start()
        return self.question

    @property
    def tokens(self):
        return self.tokens_from(0)

    def tokens_from(self, start):
        return self._start().tokens(start)

    @property
    def wire(self):
        return self._start().wire

    @property
    def position(self):
        return self._start().position

    @property
    def available(self):
        return self._start().available

    @property
    def steps(self):
        return self._start().steps

    @property
    def implied(self):
        return self._start().implied

    @property
    def bits(self):
        return self._start().bits

    @property
    def header_counts(self):
        return HeaderCounts(*self._start().header_counts)

    @property
    def events(self):
        io = self._start()
        return tuple(self._commits)+tuple(Event(*e) for e in io.trace)

    @property
    def serial(self):
        return _digits(self._start().recent)

    def take_events(self):
        """Drain exactly the commitments published since the preceding call.

        A sampled last entry may be published only when its section closes.
        Filtering by a digit offset would lose it at a transport split.
        """
        rows = self._start().take_trace()
        events,self._commits = self._commits,[]
        events.extend(Event(*e) for e in rows)
        return events

    def complete(self):
        if self.pending is not None:
            raise EOFError(f"unresolved {self.question.path}")
        return self.result


def sibling_facts(cells):
    """Project two paths to the unique prefix and its ordered pair of children."""
    left, right = sorted(cells)
    return dict(first=left[0], second=left[1], pair=(left[2],right[2]), cells=cells)


def siblings(high, route=None):
    """Two depth-three paths with a common parent and inherited high digit."""
    def known(q, value):
        return q if route is None else q.given(route[value])

    child = range(4)
    a = yield known(Ask(("first",),child,"route"),"first")
    b = yield known(Ask(("second",),child,"route"),"second")
    pair = yield known(Ask(("pair",),tuple(combinations(child,2)),"route"),"pair")
    yield "route"
    cells = {}
    for c in pair:
        path = a,b,c
        cells[path] = yield Ask(("cells",path),range(16*high,16*high+16),"value")
    return sibling_facts(cells)


def records(count):
    """A binary metadata override changes the interpretation of a two-bit value."""
    def override(path):
        return (yield Ask(path,(1,),"layout"))

    def record(path):
        fields = yield from changes(path+("fields",),1,enter=override,label="route")
        h = fields.get(0,0)
        value = yield Ask(path+("value",),range(4*h,4*h+4),"value")
        return dict(fields=fields,value=value)

    return (yield from changes((),count,enter=record))
