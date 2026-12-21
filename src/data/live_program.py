"""A bidirectional digit transducer for a timed IN01 guest.

Only a requirement and its already-decoded environment travel out of the
grammar. A rank writer, a byte reader and a generated-ID reader all resume the
same continuation. The guest host lives in src.data.live_guest.
"""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from struct import Struct
from typing import NamedTuple

LIVE_BOS = 1024
LIVE_VOCABULARY = LIVE_BOS + 1
HEADER = (16, 2, 4, 2)
# address within one tick, plus the end of its site
COARSE = ((0, 1, 1), (1, 1, 2), (2, -1, 4), (2, 1, 4))
DETAIL = ((3, -1, 2), (3, 1, 2), (4, -1, 4), (4, 1, 4))
GEOMETRY = (COARSE, DETAIL)
TAG = ("patch", "presentation", "write", "audio", "video")
LIVE_FIELDS = ("framing", "setup", "escape", "close", *TAG, "site",
               "chord", "bass", "lead", "drum", "orbit", "tint", "lens",
               "modulation", "answer", "spark", "torsion", "chirp", "band",
               "layout", "support", "register", "image", "motion", "pcm", "program", "text")


class Need(NamedTuple):
    bank: int
    count: int
    parent: int
    role: int
    gap: bool = False
    limit: int = 256
    shift: int = 0
    label: str = ""
    value: bool = False


class Cut(NamedTuple):
    kind: str
    ticks: int
    ids: int
    octets: int


class Release(NamedTuple):
    length: int
    coarse: tuple
    detail: tuple | None  # None is an unpublished pass, () is a sealed empty pass
    channels: int = 5

    def render(self):
        """Allocate tick inputs only when replay was actually requested."""
        import numpy as np
        values = np.zeros((self.length, self.channels), np.int8)
        for group in (self.coarse, self.detail or ()):
            for t, field, value in group:
                values[t, field] = value
        return values


def _tag(m):
    if not 1 <= m <= 510:
        raise ValueError("a release contains 1 to 510 ticks")
    return (m,) if m < 255 else (255, m-255)


def _layer_domains(layer, inputs):
    from src.data.live_guest.av_stage import BIASES
    return tuple(tuple(x for x in choices if x != inherited)
                 for choices, inherited in zip((range(4), range(1, inputs), BIASES),
                                               (layer.operation, 1, layer.bias)))


def site_rank(cursor, start, offset):
    """One distinction chooses the next changed site and its alternative."""
    return start+offset+1-cursor


def _offer(sites, stop):
    """Rank the exceptional alternatives. Each site gives start, offset, end."""
    u = 0
    for start, offset, end in sites:
        yield site_rank(u, start, offset)
        u = end
    if u < stop:
        yield 0


def _recipe_ranks(recipe):
    from src.data.live_guest.av_stage import BIASES, SHAPES
    rules = recipe.rules
    w, lag, width, depth = rules.shape
    yield SHAPES.index(rules.shape)
    if len(rules.layers) != depth or len(recipe.history) != w*lag:
        raise ValueError("inconsistent program dimensions")
    for d, layer in enumerate(rules.layers):
        yield layer.operation
        yield BIASES.index(layer.bias)
        inputs = width if d else w
        domains = _layer_domains(layer, inputs)
        def changes():
            start = 0
            if len(layer.rows) != width:
                raise ValueError("wrong layer width")
            for row in layer.rows:
                for x, inherited, alternatives in zip(row, (layer.operation, 1, layer.bias), domains, strict=True):
                    end = start + len(alternatives)
                    if x != inherited:
                        yield start, alternatives.index(x), end
                    start = end
        yield from _offer(changes(), width*(inputs+5))
    yield from recipe.history


def _read_recipe():
    from src.data.live_guest.av_stage import BIASES, SHAPES, Layer
    shape = SHAPES[(yield Need(1, len(SHAPES), 0, 5))]
    w, lag, width, depth = shape
    layers = []
    for d in range(depth):
        inputs = width if d else w
        op = yield Need(1, 4, inputs, 6)
        bias = BIASES[(yield Need(1, 5, op, 7))]
        layer = Layer(op, bias, ())
        domains = _layer_domains(layer, inputs)
        rows = [[op, 1, bias] for _ in range(width)]
        u, stride = 0, inputs+5
        while u < width*stride:
            r = yield Need(2, width*stride-u+1, op, 8, True)
            if not r:
                break
            j, k = divmod(u+r-1, stride)
            for f, domain in enumerate(domains):
                if k < len(domain):
                    rows[j][f] = domain[k]
                    u += r+len(domain)-1-k
                    break
                k -= len(domain)
        layers.append(layer._replace(rows=tuple(map(tuple, rows))))
        yield "layer"
    history = bytearray()
    for i in range(lag*w):
        history.append((yield Need(1, 256, w, 9)))
    return shape, tuple(layers), bytes(history)


def _sparse_sites(changes, fine):
    import numpy as np
    section = changes[:, 3:] if fine else changes[:, :3]
    t, f = np.nonzero(section)
    for i, j, v in zip(t.tolist(), f.tolist(), section[t, f].tolist()):
        if not fine and j < 2:
            if v != 1:
                raise ValueError("invalid toggle")
            yield 4*i+j, 0, 4*i+j+1
        else:
            if v not in (-1, 1):
                raise ValueError("invalid sign")
            start = 4*i+(2*j if fine else 2)
            yield start, int(v == 1), start+2


def _pass_ranks(changes, fine, profile):
    if profile == "prism":
        import numpy as np
        from src.data.live_guest.prism import LEVELS, SPLIT, CHANNELS
        first, last = (SPLIT, CHANNELS) if fine else (0, SPLIT)
        section = changes[:, first:last]
        t, j = np.nonzero(section)
        cursor = 0
        for i, slot, v in zip(t.tolist(), j.tolist(), section[t, j].tolist()):
            pos = i*(last-first)+slot
            yield pos+1-cursor
            f = first+slot
            if LEVELS[f] > 1:
                yield (-1, 1).index(v) if f == 2 else v-1
            elif v != 1:
                raise ValueError("invalid toggle")
            cursor = pos+1
        if cursor < len(changes)*(last-first):
            yield 0
        return
    if profile == "sparse":
        yield from _offer(_sparse_sites(changes, fine), 4*len(changes))
        return
    radix = 9 if fine else 12
    code = 0
    for p, g, r, a, v in changes.tolist():
        digit = (a+1)*3+v+1 if fine else (2*p+g)*3+r+1
        if profile == "tuples":
            yield digit
        else:
            code = radix*code+digit
    if profile == "block":
        yield code


def _dense_pass(n, fine, profile):
    radix = 9 if fine else 12
    if profile == "block":
        code = yield Need(2+fine, radix**n, 0, 10+fine)
        digits = [0]*n
        for i in reversed(range(n)):
            code, digits[i] = divmod(code, radix)
    events = []
    for i in range(n):
        if profile == "tuples":
            d = yield Need(2+fine, radix, 0, 10+fine)
        else:
            d = digits[i]
        x, y = divmod(d, 3)
        row = (x-1, y-1) if fine else (x//2, x%2, y-1)
        events.extend((i, j, v) for j, v in enumerate(row, 3 if fine else 0) if v)
    return tuple(events)


def _sparse_pass(n, fine, g, coarse):
    """The parent summarizes public facts about the next open suffix.

    Detail may inspect the sealed coarse list only. There is no query of the
    private controller, selected next site, sign, or final episode duration.
    """
    writes = [(i, x) for i, f, x in coarse if f == 2]
    toggles = [i for i, f, x in coarse if f == 1]
    events = []
    u = 0
    while u < 4*n:
        i, col = divmod(u, 4)
        tail = 4*n-u
        # Distinguish short suffixes exactly, share long ones.
        role = 16 + 4*min(32, tail)+col+132*fine
        parent = g
        if fine:
            j = bisect_left(writes, (i,))
            # For an open visual site, retain the relevant audio sign.
            a = events[-1][2] if col == 2 else 0
            anchor, key = i, 0
            if j < len(writes) and writes[j][0]-i < 32:
                t, r = writes[j]
                key = 1+2*(t-i)+int(r == 1)
                if not col:
                    anchor = t
            presentation = g ^ (bisect_right(toggles, anchor) & 1)
            parent = 2 + (key*3+a+1)*2 + presentation
        r = yield Need(2+fine, tail+1, parent, role, True)
        if r == 0:
            break
        t, j = divmod(u+r-1, 4)
        f, v, end = GEOMETRY[fine][j]
        events.append((t, f, v))
        u = 4*t+end
        if f == 1:
            g ^= 1
    return tuple(events)


def _prism_pass(n, fine, g, coarse):
    """Send the site or seal, then only a selected site's nondefault value.

    A closure key has access to previously installed coarse instructions.
    The pending support never uses the identity of the next selected site.
    """
    from src.data.live_guest.prism import LEVELS, FIELDS, SPLIT, CHANNELS
    first, stride = (SPLIT, CHANNELS-SPLIT) if fine else (0, SPLIT)
    # A sparse relation indexed by local tick and actual field.
    facts = {(i, f): v for i, f, v in coarse}
    anchors = [(i, f) for i, f, v in coarse if f >= 2]
    toggles = [i for i, f, v in coarse if f == 1]
    result = []
    cursor = 0
    while cursor < stride*n:
        i, col = divmod(cursor, stride)
        role = 320 + (first+col)*17 + min(16, n-i)
        parent = g
        if fine:
            j = bisect_left(anchors, (i,))
            if j < len(anchors):
                t, f = anchors[j]
                parent = 512+f*16+min(15, t-i)
        r = yield Need(2+fine, stride*n-cursor+1, parent, role, True, 224, 0, "site")
        if not r:
            break
        cursor += r
        t, col = divmod(cursor-1, stride)
        f = first+col
        if LEVELS[f] == 1:
            v = 1
        else:
            # The support digit has already named this operand. Its binding
            # can now narrow to the actual coarse trigger at this tick.
            presentation = g ^ (bisect_right(toggles, t) & 1)
            if fine:
                cause = (5, 5, 6, 2, 2, 14)[col]
                inherited = facts.get((t, cause), 0)
            else:
                inherited = facts.get((t, 3), 0)
            parent = 768+(inherited+1)*2+presentation
            rank = yield Need(2+fine, LEVELS[f], parent, 640+f, False, 256, 224, FIELDS[f], True)
            v = (-1, 1)[rank] if f == 2 else 1+rank
        result.append((t, f, v))
        facts[t, f] = v
        if f == 1:
            g ^= 1
    return tuple(result)


class _Bindings:
    """Four uint16s per next question. Avoid one Python tuple per digit."""
    row = Struct("<4H")

    def __init__(self, initial):
        self.buffer = array("H")
        for record in initial:
            self.append(record)

    def append(self, record):
        self.buffer.extend(record)

    def __len__(self):
        return len(self.buffer)//4

    def __getitem__(self, index):
        if isinstance(index,slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index >= len(self):
            raise IndexError(index)
        return self.row.unpack_from(self.buffer,8*index)

    def __eq__(self, other):
        return self.buffer == other.buffer


class LiveReader:
    """Resumable program and publication frontier. Start is input-only.

    features[i] describes the obligation AFTER tokens[i]. Labels and
    alternatives are retrospective analysis products indexed by target.
    """
    def __init__(self, profile="sparse"):
        if profile not in ("sparse", "tuples", "block", "recipe", "prism") and type(self) is LiveReader:
            raise ValueError("unknown profile")
        self.profile = profile
        self.guest = self.recipe = None
        self.ticks = 0
        self.releases, self.cuts = [], []
        self.tokens = [LIVE_BOS]
        self.features, self.labels, self.peers = [], [], []
        self.wire = bytearray()
        self.bits = self.fill = self.incoming = self.available = 0
        self.support_bits = self.value_bits = self.layout_bits = 0
        self.pending = None
        self.program = self._program()
        self._resume(None)
        if profile in ("volume","enclosure"):
            self.tokens = array("H",self.tokens)
            self.features = _Bindings(self.features)
            self.peers = array("h",self.peers)

    def _guest(self):
        from src.data.live_guest.av_stage import Guest
        setup = []
        for i, n in enumerate(HEADER):
            setup.append((yield Need(1, n, 0, i)))
        self.guest = Guest(*setup)
        yield "guest"

    def _journal(self, n, g, profile):
        coarse = ()
        for fine in (0, 1):
            if profile == "sparse":
                group = yield from _sparse_pass(n, fine, g, coarse)
            elif profile == "prism":
                group = yield from _prism_pass(n, fine, g, coarse)
            else:
                group = yield from _dense_pass(n, fine, profile)
            if fine:
                self.releases[-1] = self.releases[-1]._replace(detail=group)
                g ^= sum(f == 1 for t, f, v in coarse) & 1
                yield "detail"
            else:
                coarse = group
                if profile == "prism":
                    from src.data.live_guest.prism import CHANNELS
                    self.releases.append(Release(n, coarse, None, CHANNELS))
                else:
                    self.releases.append(Release(n, coarse, None))
                yield "coarse"
        return g

    def _program(self):
        from src.data.live_guest.av_stage import Recipe, Rules
        yield from self._guest()
        if self.profile == "recipe":
            shape, layers, history = yield from _read_recipe()
            self.recipe = Recipe(Rules(self.guest, shape, layers), history)
            yield "recipe"
        g = 0
        while True:
            n = yield Need(0, 256, g, 12)
            if not n:
                yield "end"
                return
            if n == 255:
                n += yield Need(0, 256, g, 13)
            self.ticks += n
            yield "arrival"
            if self.profile == "recipe":
                self.releases.append(Release(n, (), None))
                continue
            g = yield from self._journal(n, g, self.profile)

    def _resume(self, rank):
        while True:
            try:
                q = self.program.send(rank)
            except StopIteration:
                self.pending = None
                return
            if isinstance(q, Need):
                if q.count == 1:
                    rank = 0
                    continue
                self.pending, self.base, self.size = q, 0, q.count
                self._request()
                return
            if self.fill:
                self.wire.append(self.bits << (8-self.fill))
                self.bits = self.fill = 0
            self.cuts.append(Cut(q, self.ticks, len(self.tokens), len(self.wire)))
            rank = None

    def _request(self):
        q = self.pending
        self.choices = min(q.limit, self.size)
        self.width = (self.choices-1).bit_length()
        self.offset = q.bank*256+q.shift
        self.features.append((q.parent, q.role, self.offset, self.choices))

    def legal(self):
        """Intersect the question with the known high bits of a partial digit."""
        if self.pending is None:
            return range(0)
        w = self.width-self.available
        lo, hi = self.incoming << w, min((self.incoming+1) << w, self.choices)
        return range(self.offset+lo, self.offset+hi)

    def _write(self, j):
        self.bits = (self.bits << self.width) | j
        self.fill += self.width
        if self.fill >= 8:
            self.fill -= 8
            self.wire.append(self.bits >> self.fill)
            self.bits &= (1 << self.fill)-1

    def push(self, token):
        if self.available:
            if token not in self.legal():
                raise ValueError("ID conflicts with the received byte prefix")
            self.incoming = self.available = 0
        return self._commit(token)

    def _commit(self, token):
        """Commit a legal fine ID, or suspend inside its outstanding rank."""
        if self.pending is None:
            raise ValueError("trailing token")
        q = self.pending
        j = int(token)-self.offset
        if not 0 <= j < self.choices:
            raise ValueError("ID outside the current bank or digit interval")
        self.tokens.append(int(token))
        if q.value:
            self.value_bits += self.width
        elif q.label == "layout":
            self.layout_bits += self.width
        else:
            self.support_bits += self.width
        self._write(j)
        if q.gap:
            left, right = j, self.size if j == q.limit-1 else j+1
        else:
            left, right = (j*self.size)//self.choices, ((j+1)*self.size)//self.choices
        self.base += left
        self.size = right-left
        peer = -1
        if self.size > 1:
            label = "escape"
            if self.profile == "volume" and q.value:
                label, peer = q.label, -4
            self._request()
        else:
            label = ("framing", "setup", "coarse", "detail")[q.bank]
            if q.label:
                label = "close" if q.gap and not self.base else q.label
                if q.value:
                    peer = -4  # a separate, wholly value-bearing token
            if q.gap and self.profile == "sparse":
                label = "close"
                if self.base:
                    col = (self.base-q.count) % 4
                    f, sign, _ = GEOMETRY[q.bank-2][col]
                    label = TAG[f]
                    if f >= 2:
                        # -2/-3 name the rare alternative across an escape.
                        adj = j-sign
                        peer = (-2 if adj < 0 else -3 if adj == 255 and q.count-self.base > 2
                                else self.offset+adj)
            self._resume(self.base)
        self.labels.append(label)
        self.peers.append(peer)
        return self

    def answer(self, rank):
        """Select the unique path for a complete rank from the current node."""
        if self.pending is None or not self.base <= rank < self.base+self.size:
            raise ValueError("rank outside pending interval")
        q = self.pending
        while self.pending is q:
            r = rank-self.base
            digit = min(r, q.limit-1) if q.gap else ((r+1)*self.choices-1)//self.size
            self.push(self.offset+digit)
        return self

    def start(self, guest, recipe=None):
        for x in guest:
            self.answer(x)
        if self.profile == "recipe":
            if recipe.rules.guest != guest:
                raise ValueError("recipe and active guest differ")
            for r in _recipe_ranks(recipe):
                self.answer(r)
        return self

    def release(self, changes):
        """Accept the current capture only. No horizon or later release."""
        n = changes if self.profile == "recipe" else len(changes)
        for r in _tag(n):
            self.answer(r)
        if self.profile != "recipe":
            for fine in (0, 1):
                for r in _pass_ranks(changes, fine, self.profile):
                    self.answer(r)
        return self

    def finish(self):
        if self.pending is None or self.pending.role != 12:
            raise ValueError("end requires a release boundary")
        return self.answer(0)

    def read(self, data):
        """Consume arbitrary byte fragments including incomplete digit prefixes."""
        for b in data:
            if self.pending is None:
                raise ValueError("trailing bytes")
            self.incoming = (self.incoming << 8) | b
            self.available += 8
            while self.pending is not None and self.available >= self.width:
                self.available -= self.width
                j = self.incoming >> self.available
                self.incoming &= (1 << self.available)-1
                self._commit(self.offset+j)
                if self.fill == 0 and self.available:
                    if self.incoming:
                        raise ValueError("nonzero alignment")
                    self.available = 0
        return self

    def consume(self, ids):
        for token in ids:
            self.push(token)
        return self
