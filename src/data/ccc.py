"""Closure collapsing codec. Only the spelling *inside* a value section varies."""
from array import array
from typing import NamedTuple

from .enclosure import file_reader
from .reference_tokenizers import LeafTokenizer


class LeafSpan(NamedTuple):
    ordinal: int
    first: int
    stop: int
    text: bool


def _text(section):
    return section.family=="text" and section.product.encoding=="octet"


def leaf_spans(record):
    """Nonempty value strings. All intervening bytes are literal CCC controls."""
    for j,(section,(a,b)) in enumerate(zip(record.header.sections,record.value_spans(),strict=True)):
        if a!=b:
            yield LeafSpan(j,a,b,_text(section))


class CCC:
    """Use a shared leaf vocabulary at both ends. Literal mode is byte-for-byte CL3."""
    def __init__(self,leaf=None):
        self.leaf = LeafTokenizer() if leaf is None else leaf

    def pack(self,record):
        """Accept the committed native writer or a retaining reader."""
        wire = record.wire
        if len(wire)!=record.position or record.question is not None:
            raise ValueError("need a complete retained publication")
        if self.leaf.method=="literal":
            return wire
        from _reference_pieces import literals
        out = bytearray()
        pos = 0
        for j,a,b,text in leaf_spans(record):
            if pos!=a:
                out.extend(literals(wire[pos:a]))
            encode = self.leaf.encode_text if text else self.leaf.encode
            out.extend(encode(wire[a:b]).cast("B"))
            pos = b
        if pos<len(wire):
            out.extend(literals(wire[pos:]))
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
        if not isinstance(ids,memoryview) or ids.format!="I":
            ids = memoryview(array("I",ids))
        raw = self.leaf.decode(ids)
        pos = 0
        if self.leaf.marked:
            from _reference_pieces import unmark_leaf
            pos = reader.take(raw,0,stop_before=0)
            if reader.header is None:
                raise EOFError("missing CCC declaration")
            for j,section in enumerate(reader.header.sections):
                if not _text(section):
                    continue
                pos = reader.take(raw,pos,stop_before=j)
                q = reader.question
                if q is None or q.scope!="value" or q.owner!=j:
                    continue
                value,pos = unmark_leaf(raw,pos,reader.support_counts(j).occupied)
                reader.read(value)
        reader.read(memoryview(raw)[pos:]).complete()
        if self.pack(reader).cast("B")!=ids.cast("B"):
            raise ValueError("noncanonical CCC token sequence")
        return reader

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
