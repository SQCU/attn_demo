"""The Ask, Cut and changes interpreter in docs/metadata-bidirectional-ocaml.md.

A grammar is a generator. Its suspended frame is the continuation. Only the
writer's separate lookup cursor has access to the supplied source facts.
"""
from __future__ import annotations

from itertools import combinations
from typing import NamedTuple

from .live_program import LiveReader, Need, site_rank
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
        if isinstance(q.domain,Next):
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


class EnclosureReader(LiveReader):
    """Drive a public generator with facts, bytes or generated model digits."""
    def __init__(self, grammar):
        self.grammar = grammar
        self.question = self.result = None
        self.steps = self.implied = 0
        super().__init__("enclosure")

    def _program(self):
        answer = None
        while True:
            try:
                q = self.grammar.send(answer)
            except StopIteration as done:
                self.result = done.value
                self.question = None
                yield "end"
                return
            if isinstance(q,str):
                yield q
                answer = None
                continue
            n = len(q.domain)
            if n == 0:
                raise ValueError(f"empty required domain at {q.path}")
            if n == 1:
                self.implied += 1
                answer = q.domain[0]
                continue
            self.question = q
            self.steps += 1
            match q.label:
                case "text":
                    family = 0
                case "layout":
                    family = 1
                case "support" | "route":
                    family = 2
                case _:
                    family = 3
            rank = yield Need(family,n,q.parent,q.role,label=q.label,
                              value=family in (0,3))
            answer = q.domain[rank]

    def write(self, facts):
        lookup = _Lookup(facts)
        while self.pending is not None:
            q = self.question
            self.answer(q.domain.index(lookup(q)))
        if self.complete() != facts:
            raise ValueError("source contradicts an inherited binding or has extra facts")
        return self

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


def instructions(depth_limit, *, arithmetic=False):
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
            allowed = ops if depth < depth_limit else leaves
            op = yield Ask((p,0),allowed,"program",parent,p&1)
            mask = arg = 0
            if op.fork:
                mask = yield Ask((p,2),(3,) if arithmetic else range(4),"route",int(op))
            if op.immediate:
                arg = yield Ask((p,1),range(-32768,32768),"program",int(op),2)
            rows[p] = Step(op,arg,mask)
            children.extend(rows[p].children(p))
        if not children:
            break
        yield "depth"
        level = children
    return rows
