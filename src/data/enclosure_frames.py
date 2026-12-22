"""Bytes at the source boundary. These records carry an explicit parse result.

A frame contains u64le header and body lengths, length-prefixed header
fields, then groups of (section, count) followed by (site, value) pairs.
The header length's top bit declares whole-support disclosure. Clear
means progressive, including on the original unflagged source frames.
Physical group and pair order is transport detail. The inverse emits
canonical frames. File byte order, when observable, belongs in the chart.
"""
from __future__ import annotations

from functools import lru_cache
from struct import Struct
from typing import NamedTuple

from .enclosure import Description, sparse_rows
from .enclosure_order import Axis, Product, native, order
from .enclosure_schema import INDEXED, Input, SparseBytes, blob, header_fields, read_fields, unsigned

_PAIR = Struct("<QQ")
_WHOLE = 1<<63
# A two-field layout starting with this one-octet tag selects the
# permutation inverse, even if the source chose an existing media label.
_SPANS = b"\x01"


def _field(value):
    if isinstance(value,SparseBytes):
        n,r = value
        return unsigned(INDEXED|n)+unsigned(len(r))+r.packed()
    return blob(value)


def frame_parts(doc):
    header = b"".join(map(_field,header_fields(doc)))
    size = sum(_PAIR.size*(len(r)+1) for r in doc.payload if r)
    yield _PAIR.pack(len(header)|(0 if doc.staged else _WHOLE),size)
    yield header
    for j,row in enumerate(doc.payload):
        if row:
            yield _PAIR.pack(j,len(row))
            yield row.packed()


def _read_exact(stream,n):
    data = stream.read(n)
    if len(data)!=n:
        raise EOFError("short source frame")
    return data


def parse_frames(stream):
    """Read one observation at a time from a buffered binary input."""
    while prefix := stream.read(_PAIR.size):
        tagged,b = _PAIR.unpack(prefix)
        h = tagged & ~_WHOLE
        cursor = Input(_read_exact(stream,h))
        fields = []
        while cursor.pos<h:
            length = cursor.u()
            if length&INDEXED:
                pairs = cursor.take(_PAIR.size*cursor.u())
                fields.append(SparseBytes(length^INDEXED,sparse_rows(pairs)))
            else:
                fields.append(cursor.take(length))
        *facts,part = read_fields(fields)
        doc = Description(*facts,(),part,"whole" if tagged&_WHOLE else "staged")
        rows = [sparse_rows()]*len(doc.sections)
        while b:
            if b<_PAIR.size:
                raise ValueError("incomplete section group")
            j,n = _PAIR.unpack(_read_exact(stream,_PAIR.size))
            length = _PAIR.size*n
            b -= _PAIR.size+length
            if b<0 or j>=len(rows) or not n or rows[j]:
                raise ValueError("invalid source section group")
            rows[j] = sparse_rows(_read_exact(stream,length))
        yield doc._replace(payload=tuple(rows))


class Span(NamedTuple):
    role: str
    first: int
    stop: int
    requires: tuple[int,...] = ()


def read_spans(lines):
    """Source-authored TSV. Physical positions are half-open byte ranges."""
    for line in lines:
        role,first,stop,*parents = line.rstrip("\n").split("\t")
        yield Span(role,int(first),int(stop),tuple(map(int,parents)))


@lru_cache(maxsize=1024)
def _span_root(role,extent,ordinal,requires):
    return Product(role,(Axis.fixed("byte",extent),),1,("value",),(127,128),
                   instance=ordinal,requires=requires,encoding="octet")


def span_layout(layout):
    return len(layout)==2 and layout[0]==_SPANS


def parse_spans(data,kind,spans,*,fields=(),_on_declaration=None):
    """A source can supply an ordered DAG partition of arbitrary file bytes.

    Node ordinal is its declared semantic identity. Byte ranges partition the
    physical object exactly. Multiple predecessors must all be earlier nodes.
    """
    spans = tuple(spans)
    permutation = sorted(range(len(spans)),key=lambda j:spans[j].first)
    next_byte = 0
    for j in permutation:
        span = spans[j]
        if span.first!=next_byte or span.stop<=span.first:
            raise ValueError("spans must partition the complete file")
        next_byte = span.stop
    if next_byte!=len(data):
        raise ValueError("spans disagree with physical extent")
    roots = tuple(_span_root(s.role,s.stop-s.first,i,s.requires)
                  for i,s in enumerate(spans))
    # A missing permutation means physical order equals declaration order.
    positions = b"".join((j^v).to_bytes(8,"little") for j,v in enumerate(permutation))
    doc = Description(kind,(_SPANS,positions.rstrip(b"\0")),fields,roots,())
    if _on_declaration is not None:
        _on_declaration(doc)
    logical = (spans[s.ordinal] for s in order(roots).sections)
    ranges = [(s.first,s.stop) for s in logical]
    return doc._replace(payload=tuple(native().byte_spans(data,ranges)))


def restore_spans(doc):
    if doc.part is not None:
        raise ValueError("assemble all intervals before restoring file bytes")
    if span_layout(doc.layout):
        _,positions = doc.layout
    else:
        # Older records explicitly selected with --spans have a single field.
        positions, = doc.layout
    n = len(doc.roots)
    if len(positions)>8*n or positions.endswith(b"\0"):
        raise ValueError("redundant physical permutation bytes")
    positions = positions.ljust(8*n,b"\0")
    permutation = [j^int.from_bytes(positions[8*j:8*j+8],"little") for j in range(n)]
    if sorted(permutation)!=list(range(n)):
        raise ValueError("invalid physical permutation")
    blocks = [None]*n
    for s,r in zip(doc.sections,doc.payload,strict=True):
        if s.product!=_span_root(s.family,s.shape[0],s.ordinal,s.product.requires):
            raise ValueError("expected an annotated byte section")
        blocks[s.ordinal] = r
    return native().restore_spans([blocks[i] for i in permutation],
                                  [doc.roots[i].axes[0].last for i in permutation])
