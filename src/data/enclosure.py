"""The Ask, Cut and changes interpreter in docs/metadata-bidirectional-ocaml.md.

A grammar is a generator. Its suspended frame is the continuation. Only the
writer's separate lookup cursor has access to the supplied source facts.
"""
from __future__ import annotations

from array import array
from itertools import combinations
from typing import NamedTuple

from .live_program import Cut, site_rank
from .live_guest.wire import Op, Step


class Next(NamedTuple):
    """Ordered remaining sites. Each permits the same finite alternatives.

    None as the alternatives means entering a nested record. None as the
    answer seals the suffix. The suffix may contain billions of sites.
    """
    first: int
    stop: int
    alternatives: object = None

    @property
    def weight(self):
        return 1 if self.alternatives is None else len(self.alternatives)

    def __len__(self):
        return 1+(self.stop-self.first)*self.weight

    def index(self, answer):
        if answer is None:
            return 0
        site, value = answer
        if not self.first <= site < self.stop:
            raise ValueError("site outside the remaining enclosure")
        alt = 0 if self.alternatives is None else self.alternatives.index(value)
        return site_rank(self.first*self.weight,site*self.weight,alt)

    def __getitem__(self, rank):
        if rank == 0:
            return None
        j,a = divmod(rank-1,self.weight)
        return self.first+j, None if self.alternatives is None else self.alternatives[a]


class Ask(NamedTuple):
    path: tuple
    domain: object
    label: str = "field"
    parent: int = 0
    role: int = 0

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
            if j is None:
                return None
            return (j, None if q.domain.alternatives is None else data[j])
        return data


def changes(scope, limit, alternatives=None, enter=None, *, label="support", parent=0, role=0,
            initial=None):
    """The same traversal for records, fields, digits or joint site/value choices."""
    out = {} if initial is None else initial
    i = 0
    while i < limit:
        answer = yield Ask(scope,Next(i,limit,alternatives),label,parent,role)
        if answer is None:
            break
        j,x = answer
        if enter is not None:
            x = yield from enter(scope+(j,),x)
        out[j] = x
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


class Literal(NamedTuple):
    path: tuple
    count: int


def native():
    import _enclosure
    return _enclosure


class EnclosureReader:
    """The generator describes the observation. Native sections run without the GIL."""
    def __init__(self, grammar):
        self.grammar = grammar
        self.question = self.result = self._io = None
        self.cuts = []
        self._lookup = None
        self.published = {}

    def _start(self, source=None):
        if self._io is None:
            self._io = native().Session(source is not None)
            if source is not None:
                self._lookup = _Lookup(source)
            self._resume()
        return self._io

    def _cut(self, name):
        self._io.cut()
        self.cuts.append(Cut(name,0,*self._io.position))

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
                    self.cuts.extend(Cut((q.path,k),0,n,b) for k,n,b in io.cuts)
                case Literal():
                    answer = io.text
            if q is not None:
                self.published[q.path] = answer
            try:
                q = self.grammar.send(answer)
                while isinstance(q,str):
                    self._cut(q)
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

    def consume(self, ids):
        if not isinstance(ids,array):
            ids = array("H",ids)
        if self.take(ids,wire=False) != len(ids):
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
        ids = array("H")
        ids.frombytes(self._start().digits)
        return ids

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
    b = yield known(Ask(("second",),child,"route",a),"second")
    p = 4*a+b
    pair = yield known(Ask(("pair",),tuple(combinations(child,2)),"route",p),"pair")
    yield "route"
    cells = {}
    for c in pair:
        path = a,b,c
        cells[path] = yield Ask(("cells",path),range(16*high,16*high+16),"value",p,c)
    return sibling_facts(cells)


def records(count):
    """A binary metadata override changes the interpretation of a two-bit value."""
    def override(path, _):
        return (yield Ask(path,(1,),"layout"))

    def record(path, _):
        fields = yield from changes(path+("fields",),1,enter=override,label="route")
        h = fields.get(0,0)
        value = yield Ask(path+("value",),range(4*h,4*h+4),"value",h)
        return dict(fields=fields,value=value)

    return (yield from changes((),count,enter=record))


def instructions(depth_limit, *, arithmetic=False, path=()):
    """Each opcode opens its own operands. The frontier supplies every address."""
    leaves = (Op.ADD,Op.MUL,Op.CONST)
    ops = (Op.SUM,Op.DIFF)+leaves
    if not arithmetic:
        ops += (Op.HAAR,)
    rows, level = {}, [1]
    for depth in range(depth_limit+1):
        children = []
        for p in level:
            parent = int(rows[p//2].op) if depth else 0
            allowed = leaves if arithmetic and depth == depth_limit else ops
            op = yield Ask(path+(p,0),allowed,"program",parent,p&1)
            mask = arg = 0
            if op.fork:
                masks = (3,) if arithmetic else ((0,) if depth == depth_limit else range(4))
                mask = yield Ask(path+(p,2),masks,"route",int(op))
            if op.immediate:
                arg = yield Ask(path+(p,1),range(-32768,32768),"program",int(op),2)
            rows[p] = Step(op,arg,mask)
            children.extend(rows[p].children(p))
        if not children:
            break
        yield f"depth {depth}"
        level = children
    return rows
