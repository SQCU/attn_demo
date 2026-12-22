"""Value vocabularies for CCC. Each input to the tiler is one sealed byte string.

IDs 0..255 always denote literal bytes. Learned pieces can be arbitrary
strings, including NUL and invalid UTF-8. Training corpora are replayable
iterables of independent leaves. Text marking is opt-in at a string leaf.
"""
from array import array
from collections import Counter
from math import ceil, isfinite, log
from struct import Struct

ATOMS = tuple(bytes((i,)) for i in range(256))
_MODES = ("literal","pathpiece","mingram","land","land47")
_MODEL = Struct("<4sBI")
_ENTRY = Struct("<Id")


def _estimate(counts):
    # Zero-count pieces remain addressable until pruning, including atoms.
    total = sum(counts)
    return tuple(log((n or 1e-30)/(total or 1)) for n in counts)


def _bpe(corpus,size,width):
    """Use the Rust trainer with a bijection from octets to alphabet atoms."""
    from tokenizers import Tokenizer, models, trainers
    model = Tokenizer(models.BPE())
    options = {} if width is None else {"max_token_length":width}
    trainer = trainers.BpeTrainer(vocab_size=size, min_frequency=2,
            initial_alphabet=list(map(chr,range(256))),show_progress=False,**options)
    model.train_from_iterator((bytes(s).decode("latin1") for s in corpus),trainer)
    # Order by seed ID. Codes use a byte atom, never a UTF-8 byte expansion.
    words = sorted(model.get_vocab().items(),key=lambda item:item[1])
    counts = Counter()
    for s in corpus:
        counts.update(model.encode(bytes(s).decode("latin1")).ids)
    table = {word.encode("latin1"):counts[i] for word,i in words
             if width is None or len(word)<=width}
    pieces = ATOMS+tuple(s for s in table if len(s)>1)
    return pieces,_estimate(tuple(table.get(s,0) for s in pieces))


class LeafTokenizer:
    """One immutable dictionary. No normalization in the binary entry points."""
    def __init__(self,method="literal",pieces=ATOMS,scores=None):
        if method not in _MODES:
            raise ValueError("unknown leaf tokenizer")
        self.method = method
        self.pieces = tuple(pieces)
        self.scores = tuple(scores) if scores is not None else (0.,)*len(self.pieces)
        if method=="literal":
            if self.pieces!=ATOMS or self.scores!=(0.,)*256:
                raise ValueError("literal mode has exactly 256 atoms")
            self._engine = None
        else:
            from _reference_pieces import Pieces
            if method=="pathpiece" and max(map(len,self.pieces))>16:
                raise ValueError("PathPiece supports at most 16 bytes per token")
            self._engine = Pieces(self.pieces,self.scores,method=="pathpiece")

    def __len__(self):
        return len(self.pieces)

    def compile_actions(self):
        """Build the PathPiece-L transition table once. Return rows and uncached edges."""
        if self.method!="pathpiece":
            raise ValueError("live dictionary actions require PathPiece-L")
        return self._engine.compile_last()

    def actions(self,byte_count,*,alphabet=(0,255)):
        """A known number of unmarked bytes, each in the declared closed interval."""
        self.compile_actions()
        return self._engine.actions(byte_count,*alphabet)

    @property
    def marked(self):
        return self.method in ("land","land47")

    def encode(self,data,*,compact=False):
        """The result is a contiguous read-only array of unsigned IDs."""
        data = bytes(data)
        if self._engine is None:
            return memoryview(data)
        return memoryview(self._engine.encode(data,False,compact)).cast("H" if compact else "I")

    def decode(self,ids,*,workers=0):
        if self._engine is None:
            if isinstance(ids,(bytes,bytearray)) or isinstance(ids,memoryview) and ids.format=="B":
                return bytes(ids)
            return array("B",ids).tobytes()
        packed = ids if isinstance(ids,memoryview) and ids.format in ("I","H") else array("I",ids)
        if isinstance(packed,memoryview) and (packed.ndim!=1 or not packed.c_contiguous):
            packed = memoryview(packed.tobytes()).cast(packed.format)
        return self._engine.decode(packed,workers)

    def encode_text(self,text,*,compact=False):
        raw = text.encode("utf-8") if isinstance(text,str) else bytes(text)
        if self.marked:
            from _reference_pieces import mark
            raw = mark(raw,self.method=="land")
            return memoryview(self._engine.encode(raw,True,compact)).cast("H" if compact else "I")
        return self.encode(raw,compact=compact)

    def decode_text(self,ids):
        raw = self.decode(ids)
        if self.marked:
            from _reference_pieces import unmark
            raw = unmark(raw)
        return raw.decode("utf-8")

    def census(self,corpus,*,increases=False):
        """Count chosen pieces or price the PathPiece occurrence removals."""
        from _reference_pieces import Census
        if self._engine is None or (increases and self.method!="pathpiece"):
            raise ValueError("need a fitted vocabulary with the requested objective")
        census = Census(self._engine)
        for data in corpus:
            census.observe(bytes(data),increases)
        return tuple(census.counts)

    def save(self,stream):
        stream.write(_MODEL.pack(b"CCV1",_MODES.index(self.method),len(self)))
        for word,score in zip(self.pieces,self.scores,strict=True):
            stream.write(_ENTRY.pack(len(word),score))
            stream.write(word)

    @classmethod
    def load(cls,stream):
        magic,kind,count = _MODEL.unpack(stream.read(_MODEL.size))
        if magic!=b"CCV1" or kind>=len(_MODES):
            raise ValueError("invalid CCC vocabulary")
        words,scores = [],[]
        for _ in range(count):
            size,score = _ENTRY.unpack(stream.read(_ENTRY.size))
            s = stream.read(size)
            if len(s)!=size:
                raise EOFError("truncated vocabulary")
            words.append(s)
            scores.append(score)
        if stream.read(1):
            raise ValueError("trailing vocabulary bytes")
        return cls(_MODES[kind],words,scores)


def _prune(model,n,rank):
    survivors = sorted(range(256,len(model)),key=lambda i:(-rank[i],i))[:n-256]
    indices = (*range(256),*sorted(survivors))
    return LeafTokenizer(model.method,(model.pieces[i] for i in indices),
                         (model.scores[i] for i in indices))


def train_leaf(method,corpus,*,size,overshoot=None,iterations=2,fraction=0.1):
    """MinGram Algorithm 1 or PathPiece-BPE. Size includes every byte."""
    if method not in ("mingram","pathpiece"):
        raise ValueError("train mingram or pathpiece, or import Land's measured vocabulary")
    if iter(corpus) is corpus:
        raise ValueError("training requires a replayable corpus of sealed leaves")
    if overshoot is None:
        overshoot = 1.15 if method=="mingram" else 8.
    if size<256 or not isfinite(overshoot) or overshoot<1 or iterations<0 or not 0<fraction<=1:
        raise ValueError("invalid vocabulary training parameters")
    if size==256:
        return LeafTokenizer(method)
    words,scores = _bpe(corpus,ceil(size*overshoot),16 if method=="pathpiece" else None)
    model = LeafTokenizer(method,words,scores)
    if method=="mingram":
        for _ in range(iterations):
            model = LeafTokenizer(method,words,_estimate(model.census(corpus)))
        return _prune(model,size,model.scores)
    while len(model)>size:
        remaining = max(size,len(model)-ceil(fraction*len(model)))
        model = _prune(model,remaining,model.census(corpus,increases=True))
    return model


def land_leaf(version="3.0"):
    """Import the measured offline vocabulary from Sander Land's ctok 1.4.

    Internal symbols F5..F8 are outside valid UTF-8. No framing, Unicode
    normalization, private-use removal or quote folding enters the wire.
    """
    from ctok.constants import BOW_G, EOW_G, SHIFT_G, CAPS_G, TURN_GLYPHS
    from ctok.main import _family, _model
    family = _family(version)
    source = _model(family)
    markers = {c:bytes((245+i,)) for i,c in enumerate((BOW_G,EOW_G,SHIFT_G,CAPS_G))}
    def spelling(token):
        return b"".join(markers.get(c) or c.encode() for c in token)
    words = {spelling(t) for t in source.vocab if not TURN_GLYPHS.intersection(t)}
    words.update(bytes.fromhex(prefix) for prefix in source.bytes.tokens)
    return LeafTokenizer("land" if source.allcaps_min else "land47",
                         ATOMS+tuple(sorted(t for t in words if len(t)>1)))


def land_message(text,version="3.0"):
    """Unmodified count reconstruction including ctok's normalization and chat framing."""
    import ctok
    return ctok.token_count(text,version),tuple(ctok.tokenize(text,version))
