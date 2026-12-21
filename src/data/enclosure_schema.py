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


@lru_cache(maxsize=128)
def declaration(roots):
    """Declare every refinement boundary and parent law, including slices."""
    order(roots)
    out = bytearray(unsigned(len(roots)))
    for p in roots:
        out += _text(p.family)+unsigned(p.instance)+_series(p.requires)
        out += _text(p.encoding)+unsigned(p.bounds[0])+unsigned(p.bounds[1])
        out += unsigned(p.channels)+unsigned(len(p.components))
        for c in p.components:
            out += _text(c)
        out += unsigned(p.temporal)+unsigned(len(p.axes))
        for a in p.axes:
            out += _text(a.name)+_text(a.law)+unsigned(a.first)+unsigned(a.stop)
            out += _series(a.ends)+_series(tuple(x+1 for x in a.links))
    return bytes(out)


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


@lru_cache(maxsize=128)
def read_declaration(data):
    r = Input(data)
    roots = []
    for _ in range(r.u()):
        family,instance,requires = r.text(),r.u(),r.series()
        encoding,bounds = r.text(),(r.u(),r.u())
        channels,components = r.u(),tuple(r.text() for _ in range(r.u()))
        temporal = r.u()
        axes = []
        for _ in range(r.u()):
            name,law,first,stop = r.text(),r.text(),r.u(),r.u()
            axes.append(Axis(name,r.series(),law,first,stop,tuple(x-1 for x in r.series())))
        roots.append(Product(family,tuple(axes),channels,components,bounds,temporal,
                             instance,requires,encoding))
    r.finish()
    return order(tuple(roots)).roots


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
