"""Rank and unrank an ordered sparse relation over finite nonzero integers.

The caller supplies an ordered domain, its decoder-visible context and the
available value interval at a visited address. No source types occur here.
"""
from typing import NamedTuple

from .live_program import Need


class Alphabet(NamedTuple):
    """Positive and negative radii, excluding the inherited zero."""
    positive: int
    negative: int = 0

    @property
    def size(self):
        return self.positive+self.negative

    def __len__(self):
        return self.size

    def index(self, value):
        if not value or not -self.negative <= value <= self.positive:
            raise ValueError("outside the nondefault alternatives")
        return self.rank(value)

    def __getitem__(self, rank):
        return self.unrank(rank)

    def rank(self, x):
        k = abs(x)-1
        return k+min(k, self.negative) if x > 0 else k+min(k+1, self.positive)

    def unrank(self, r):
        half = min(self)
        if r < 2*half:
            return -(1+r//2) if r&1 else 1+r//2
        x = r-half+1
        return x if self.positive > self.negative else -x


def _digit(distance):
    return distance if distance < 16 else distance.bit_length()+11


def _slab(digit, remaining):
    if digit < 16:
        return digit, 1
    low = 1 << (digit-12)
    return low, min(low, remaining-low+1)


def ranks(domain, live):
    """Never emit a rank for a singleton. Zero closes a nonempty suffix."""
    cursor = 0
    for pos, value in domain.ranked(live):
        distance = pos+1-cursor
        alphabet = domain.alphabet(pos)
        if distance <= 0 or pos >= domain.size or not value or not -alphabet.negative <= value <= alphabet.positive:
            raise ValueError("noncanonical sparse entry")
        digit = _digit(distance)
        yield digit
        lo, size = _slab(digit, domain.size-cursor)
        if size > 1:
            yield distance-lo
        cursor = pos+1
        if alphabet.size > 1:
            rank = alphabet.rank(value)
            yield min(rank, 255)
            if rank >= 255 and alphabet.size > 256:
                yield rank-255
    if cursor < domain.size:
        yield 0


def entries(fields, domain):
    """Exactly the same obligations for a byte, rank or LM continuation."""
    cursor = 0
    live = fields[domain.name] = {}
    while cursor < domain.size:
        n = domain.size-cursor
        _, parent, role = domain.context(fields, cursor)
        digit = yield Need(2, _digit(n)+1, parent, role, label="support")
        if not digit:
            break
        distance, size = _slab(digit, n)
        distance += yield Need(1, size, parent, role, label="support")
        cursor += distance
        key, parent, role = domain.context(fields, cursor-1)
        alphabet = domain.alphabet(cursor-1)
        q = Need(3, min(256, alphabet.size), parent, role+1, label=domain.label, value=True)
        rank = yield q
        if rank == 255 and alphabet.size > 256:
            rank += yield q._replace(count=alphabet.size-255)
        live[key] = alphabet.unrank(rank)
