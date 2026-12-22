"""The public closure declaration. No file-type dispatch or model imports."""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from .enclosure_order import Axis, Product, order


INDEXED = 1<<63


class SparseBytes(NamedTuple):
    """An indexed metadata field. Bindings are nonzero signed octets."""
    extent: int
    bindings: object


class Part(NamedTuple):
    """An interval of sections belonging to one named open observation."""
    key: bytes
    first: int
    stop: int


def unsigned(n):
    if not 0<=n<1<<64:
        raise ValueError("unsigned integer outside wire domain")
    data = bytearray()
    while n>=128:
        data.append((n&127)|128)
        n >>= 7
    data.append(n)
    return bytes(data)


def blob(data):
    return unsigned(len(data))+data


def _text(name):
    return blob(name.encode("utf-8"))


def _series(values):
    return unsigned(len(values))+b"".join(map(unsigned,values))


_EMPTY = Product("",(),1,(),(0,0))
_AXIS = Axis("",(),"")


def _mask(*changed):
    return sum(int(flag)<<j for j,flag in enumerate(changed))


def _write_axes(out,axes,previous):
    for j,a in enumerate(axes):
        q = previous[j] if j<len(previous) else _AXIS
        changed = _mask(a.name!=q.name,a.law!=q.law,a.first!=q.first,a.stop!=q.stop,
                        a.ends!=q.ends,a.links!=q.links,j+1==len(axes),
                        a.ends!=q.ends and len(a.ends)!=1)
        out.append(changed)
        if changed&1:
            out += _text(a.name)
        if changed&2:
            out += _text(a.law)
        if changed&4:
            out += unsigned(a.first)
        if changed&8:
            out += unsigned(a.stop)
        if changed&16:
            out += _series(a.ends) if changed&128 else unsigned(a.ends[0])
        if changed&32:
            out += _series(tuple(x+1 for x in a.links))


@lru_cache(maxsize=1024)
def _root_edit(i,p,q):
    """One declaration transition. Its key includes the actual predecessor."""
    out = bytearray()
    changed = _mask(p.family!=q.family,p.instance!=i,p.requires!=q.requires,
                    (p.encoding,p.bounds)!=(q.encoding,q.bounds),p.channels!=q.channels,
                    p.components!=q.components,p.temporal!=q.temporal,p.axes!=q.axes)
    if changed&1:
        out += _text(p.family)
    if changed&2:
        out += unsigned(p.instance)
    if changed&4:
        out += _series(tuple(i-j for j in p.requires))
    if changed&8:
        out += _text(p.encoding)+unsigned(p.bounds[0])+unsigned(p.bounds[1])
    if changed&16:
        out += unsigned(p.channels)
    if changed&32:
        out += unsigned(len(p.components))
        for c in p.components:
            out += _text(c)
    if changed&64:
        out += unsigned(p.temporal)
    if changed&128:
        _write_axes(out,p.axes,q.axes)
    return changed,bytes(out)


@lru_cache(maxsize=128)
def declaration(roots):
    """Carry adjacent declaration fields. No external defaults or learned table."""
    order(roots)
    masks = bytearray()
    out = bytearray()
    q = _EMPTY
    for i,p in enumerate(roots):
        mask,body = _root_edit(i,p,q)
        masks.append(mask)
        out += body
        q = p
    return unsigned(len(roots))+masks+out


class Input:
    """A cursor over a small structural field. Bulk data stays native."""
    def __init__(self,data):
        self.data,self.pos = data,0

    def take(self,n):
        start = self.pos
        self.pos += n
        if self.pos>len(self.data):
            raise ValueError("incomplete declaration")
        return self.data[start:self.pos]

    def u(self):
        n = 0
        for shift in range(0,64,7):
            b, = self.take(1)
            n |= (b&127)<<shift
            if b<128:
                if (shift and not b) or n>=1<<64:
                    raise ValueError("noncanonical declaration integer")
                return n
        raise ValueError("oversized declaration integer")

    def blob(self):
        return self.take(self.u())

    def text(self):
        return self.blob().decode("utf-8")

    def series(self):
        return tuple(self.u() for _ in range(self.u()))

    def finish(self):
        if self.pos!=len(self.data):
            raise ValueError("unused bytes in declaration")


def _read_axes(r,previous):
    axes = []
    while True:
        changed, = r.take(1)
        q = previous[len(axes)] if len(axes)<len(previous) else _AXIS
        name = r.text() if changed&1 else q.name
        law = r.text() if changed&2 else q.law
        first = r.u() if changed&4 else q.first
        stop = r.u() if changed&8 else q.stop
        ends = q.ends
        if changed&16:
            ends = r.series() if changed&128 else (r.u(),)
        links = tuple(x-1 for x in r.series()) if changed&32 else q.links
        axes.append(Axis(name,ends,law,first,stop,links))
        if changed&64:
            return tuple(axes)


@lru_cache(maxsize=128)
def read_declaration(data):
    r = Input(data)
    roots = []
    q = _EMPTY
    for i,changed in enumerate(r.take(r.u())):
        family = r.text() if changed&1 else q.family
        instance = r.u() if changed&2 else i
        requires = tuple(i-x for x in r.series()) if changed&4 else q.requires
        encoding,bounds = (r.text(),(r.u(),r.u())) if changed&8 else (q.encoding,q.bounds)
        channels = r.u() if changed&16 else q.channels
        components = tuple(r.text() for _ in range(r.u())) if changed&32 else q.components
        temporal = r.u() if changed&64 else q.temporal
        axes = _read_axes(r,q.axes) if changed&128 else q.axes
        q = Product(family,axes,channels,components,bounds,temporal,instance,requires,encoding)
        roots.append(q)
    r.finish()
    roots = tuple(roots)
    if declaration(roots)!=data:
        raise ValueError("redundant declaration fields")
    return roots


def header_fields(doc):
    p = doc.part
    interval = b"" if p is None else blob(p.key)+unsigned(p.first)+unsigned(p.stop)
    return (doc.kind.encode("utf-8"),declaration(doc.roots),unsigned(len(doc.layout)),
            interval,*doc.layout,*doc.fields)


def read_fields(fields):
    kind,chart,n,interval,*tail = fields
    source = Input(n)
    k = source.u()
    source.finish()
    if k>len(tail):
        raise ValueError("declared layout outside metadata")
    part = None
    if interval:
        source = Input(interval)
        part = Part(source.blob(),source.u(),source.u())
        source.finish()
    tail = tuple(x if isinstance(x,bytes) else SparseBytes(*x) for x in tail)
    return (kind.decode("utf-8"),tail[:k],tail[k:],read_declaration(chart),part)
