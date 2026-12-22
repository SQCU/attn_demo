"""Closure collapsing codec. Only the spelling *inside* a value section varies."""
from array import array
from typing import NamedTuple

from .enclosure import ReleaseReader, ReleaseWriter, file_reader
from .reference_tokenizers import LeafTokenizer


class LeafSpan(NamedTuple):
    ordinal: int
    first: int
    stop: int
    text: bool


class Segment(NamedTuple):
    """Wire range and token spelling. A control has no leaf ordinal."""
    first: int
    stop: int
    ordinal: int | None
    ids: memoryview


def _text(section):
    return section.family=="text" and section.product.encoding=="octet"


def leaf_spans(record):
    """Nonempty value strings. All intervening bytes are literal CCC controls."""
    if record.header is None:
        return
    for j,(section,(a,b)) in enumerate(zip(record.header.sections,record.value_spans(),strict=True)):
        if a!=b:
            yield LeafSpan(j,a,b,_text(section))


def _wire(record):
    wire = record.wire
    if len(wire)!=record.position or record.question is not None:
        raise ValueError("need a complete retained publication")
    return wire


def _ids(ids):
    if isinstance(ids,memoryview) and ids.format=="I" and ids.c_contiguous and ids.ndim==1:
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


class CCC:
    """Use a shared leaf vocabulary at both ends. Literal mode is byte-for-byte CL3."""
    def __init__(self,leaf=None):
        self.leaf = LeafTokenizer() if leaf is None else leaf

    def segments(self,record):
        """Emit the controls and individual sealed leaves in publication order."""
        wire = _wire(record)
        literal = self.leaf.method=="literal"
        if not literal:
            from _reference_pieces import literals
        def control(a,b):
            ids = memoryview(wire)[a:b] if literal else memoryview(literals(wire[a:b])).cast("I")
            return Segment(a,b,None,ids)
        pos = 0
        for j,a,b,text in leaf_spans(record):
            if pos!=a:
                yield control(pos,a)
            encode = self.leaf.encode_text if text else self.leaf.encode
            ids = memoryview(wire)[a:b] if literal else encode(wire[a:b])
            yield Segment(a,b,j,ids)
            pos = b
        if pos<len(wire):
            yield control(pos,len(wire))

    def pack(self,record):
        """Accept the committed native writer or a retaining reader."""
        if self.leaf.method=="literal":
            return _wire(record)
        out = bytearray()
        for segment in self.segments(record):
            out.extend(segment.ids.cast("B"))
        return memoryview(bytes(out)).cast("I")

    def encode(self,doc,*,prior=None):
        return self.pack(file_reader(prior).write(doc))

    def unpack(self,ids,*,prior=None):
        """Read exactly one record. The chart identifies every string role.

        A fused alias of a control, a cross-section piece or a different
        segmentation of the same bytes is outside the canonical language.
        """
        reader = file_reader(prior)
        if self.leaf.method=="literal":
            reader.read(self.leaf.decode(ids)).complete()
            return reader
        ids = _ids(ids)
        raw = self.leaf.decode(ids)
        end = _Expansion(self.leaf.marked).take(reader,raw,0)
        reader.complete()
        if end!=len(raw) or self.pack(reader).cast("B")!=ids.cast("B"):
            raise ValueError("noncanonical CCC token sequence")
        return reader

    def encode_many(self,records):
        """Yield one committed ID slice per publication, then the CL stream close."""
        tx = ReleaseWriter()
        for doc in records:
            yield self.pack(tx.write(doc))
        end = tx.finish().wire
        if self.leaf.method=="literal":
            yield end
        else:
            from _reference_pieces import literals
            yield memoryview(literals(end)).cast("I")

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
            ids = _ids(part)
            pending.extend(ids.cast("B"))
            raw = carry+self.leaf.decode(ids)
            consumed = pos = 0
            while pos<len(raw):
                if rx.closed:
                    raise ValueError("data after stream close")
                reader = rx.current
                pos = expand.take(reader,raw,pos)
                if reader.question is not None:
                    break
                canonical = self.pack(reader).cast("B")
                stop = consumed+len(canonical)
                if memoryview(pending)[consumed:stop]!=canonical:
                    raise ValueError("noncanonical CCC publication")
                consumed = stop
                doc = rx.commit()
                expand = _Expansion(self.leaf.marked)
                if doc is not None:
                    yield doc
            carry = raw[pos:]
            del pending[:consumed]
        if not rx.closed or carry or pending:
            raise EOFError("incomplete CCC stream")

    def decode(self,ids,*,prior=None):
        return self.unpack(ids,prior=prior).complete()

    def tokenize(self,data,kind,*,disclosure="staged",**options):
        from .enclosure_files import analyze_file
        doc = analyze_file(data,kind,**options)
        return self.encode(doc._replace(disclosure=disclosure))

    def detokenize(self,ids,*,spans=False):
        from .enclosure_frames import restore_spans
        doc = self.decode(ids)
        return restore_spans(doc) if spans else doc.render()
