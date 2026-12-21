"""The two byte languages and their shared, ordered enclosure semantics."""

from collections import deque
from enum import IntEnum
from random import Random
from struct import Struct
from typing import Mapping, NamedTuple

HEADER = Struct("<4siH")
TABLE = Struct("<II")
RECORD = Struct("<BhII")
IMM = Struct("<h")
NONE = 0xFFFFFFFF
IMPLICIT = b"IN01"
EXPLICIT = b"EX01"
MAX_DEPTH = 60  # one extra bit remains for implicit terminal outlets


class FormatError(ValueError):
    pass


class Op(IntEnum):
    ADD = 1
    MUL = 2
    CONST = 3
    SUM = 4
    DIFF = 5
    HAAR = 6

    @property
    def fork(self):
        return self in (Op.SUM, Op.DIFF, Op.HAAR)

    @property
    def immediate(self):
        return self not in (Op.SUM, Op.DIFF)


def opcode(n):
    try:
        return Op(n)
    except ValueError as e:
        raise FormatError(f"undefined opcode {n}") from e


def validate_header(seed, ticks):
    if not -(1 << 31) <= seed < 1 << 31 or not 1 <= ticks <= 65535:
        raise FormatError("state needs signed i32 and ticks need nonzero u16")


def name(p):
    return "r" + bin(p)[3:].translate(str.maketrans("01", "LR"))


class Step(NamedTuple):
    op: Op
    arg: int = 0
    mask: int = 0

    def validate(self):
        if not isinstance(self.op, Op):
            raise FormatError("unknown operation")
        if not 0 <= self.mask <= 3 or (self.mask and not self.op.fork):
            raise FormatError("invalid child mask")
        if not -32768 <= self.arg <= 32767 or (self.arg and not self.op.immediate):
            raise FormatError("invalid immediate")

    def children(self, path):
        for side in (0, 1):
            if self.mask & (1 << side):
                if path.bit_length() > MAX_DEPTH:
                    raise FormatError("enclosure exceeds the path representation")
                yield 2 * path + side

    def pack(self):
        tag = (self.op << 2) | self.mask
        return bytes([tag]) + (IMM.pack(self.arg) if self.op.immediate else b"")

    def describe(self):
        value = f" {self.arg}" if self.op.immediate else ""
        edges = (" · " + ("∅", "L", "R", "LR")[self.mask]) if self.op.fork else ""
        return self.op.name + value + edges


class Program(NamedTuple):
    seed: int
    ticks: int
    rows: Mapping[int, Step]

    def ordered(self):
        """One positive frontier, no scan over the space of path labels."""
        validate_header(self.seed, self.ticks)
        queue = deque([1])
        count = 0
        while queue:
            p = queue.popleft()
            if p not in self.rows:
                raise FormatError(f"missing instruction licensed at {name(p)}")
            step = self.rows[p]
            step.validate()
            queue.extend(step.children(p))
            count += 1
            yield p, step
        if count != len(self.rows):
            raise FormatError("unreachable instruction")

    def implicit(self):
        return HEADER.pack(IMPLICIT, self.seed, self.ticks) + b"".join(
            step.pack() for _, step in self.ordered()
        )

    def explicit(self, shuffle=37):
        """Physical table order is arbitrary. Its root and ports are explicit."""
        paths = [p for p, _ in self.ordered()]
        Random(shuffle).shuffle(paths)
        return self.table(paths)

    def table(self, paths):
        if len(paths) != len(self.rows) or set(paths) != self.rows.keys():
            raise FormatError("physical order is not a permutation")
        pc = {p: i for i, p in enumerate(paths)}
        out = bytearray(HEADER.pack(EXPLICIT, self.seed, self.ticks))
        out.extend(TABLE.pack(pc[1], len(paths)))
        for p in paths:
            s = self.rows[p]
            out.extend(RECORD.pack(s.op, s.arg, pc.get(2*p, NONE), pc.get(2*p+1, NONE)))
        return bytes(out)


class Reader:
    """Incremental implicit parser. One incomplete instruction stays private."""

    def __init__(self):
        self.header = None
        self.pending = deque([1])
        self.tail = bytearray()
        self.offset = 0

    def feed(self, data):
        self.tail.extend(data)
        if self.header is None:
            if len(self.tail) < HEADER.size:
                return []
            magic, seed, ticks = HEADER.unpack_from(self.tail)
            if magic != IMPLICIT:
                raise FormatError("expected IN01")
            validate_header(seed, ticks)
            self.header = seed, ticks
            self.offset = HEADER.size
            del self.tail[:HEADER.size]
        emitted, start = [], 0
        while start < len(self.tail):
            if not self.pending:
                raise FormatError("extra bytes after the closed root")
            tag = self.tail[start]
            op = opcode(tag >> 2)
            mask = tag & 3
            if mask and not op.fork:
                raise FormatError("leaf with successors")
            width = 1 + (IMM.size if op.immediate else 0)
            if len(self.tail) - start < width:
                break
            arg = IMM.unpack_from(self.tail, start + 1)[0] if op.immediate else 0
            step = Step(op, arg, mask)
            path = self.pending.popleft()
            self.pending.extend(step.children(path))
            start += width
            emitted.append((self.offset + start, path, step))
        del self.tail[:start]
        self.offset += start
        return emitted

    def finish(self):
        if self.header is None or self.tail or self.pending:
            raise FormatError("open prefix, more bytes required")


def explicit_layout(data):
    if len(data) < HEADER.size + TABLE.size:
        raise FormatError("short explicit header")
    magic, seed, ticks = HEADER.unpack_from(data)
    root, n = TABLE.unpack_from(data, HEADER.size)
    base = HEADER.size + TABLE.size
    if magic != EXPLICIT or len(data) != base + n * RECORD.size:
        raise FormatError("invalid explicit table extent")
    rows, physical = {}, [None] * n
    queue = deque([(1, root)])
    while queue:
        p, pc = queue.popleft()
        if pc >= n or physical[pc] is not None:
            raise FormatError("bad PC, cycle or shared child")
        physical[pc] = p
        tag, arg, left, right = RECORD.unpack_from(data, base + RECORD.size * pc)
        mask = int(left != NONE) | (int(right != NONE) << 1)
        rows[p] = Step(opcode(tag), arg, mask)
        for child in rows[p].children(p):
            queue.append((child, (left, right)[child & 1]))
    if len(rows) != n:
        raise FormatError("dead PC")
    return Program(seed, ticks, rows), physical


def parse(data):
    if data[:4] == EXPLICIT:
        return explicit_layout(data)[0]
    reader = Reader()
    rows = {p: step for _, p, step in reader.feed(data)}
    reader.finish()
    return Program(*reader.header, rows)


class Emitter:
    """Consume a legal execution order. Release only the canonical byte prefix."""

    def __init__(self, seed, ticks):
        validate_header(seed, ticks)
        self.buffer = bytearray(HEADER.pack(IMPLICIT, seed, ticks))
        self.legal = {1}
        self.order = deque([1])
        self.waiting = {}
        self.peak_waiting = 0

    def accept(self, p, step):
        if p not in self.legal:
            raise FormatError(f"duplicate or unlicensed event at {p}")
        self.legal.remove(p)
        self.legal.update(step.children(p))
        self.waiting[p] = step
        while self.order and self.order[0] in self.waiting:
            q = self.order.popleft()
            record = self.waiting.pop(q)
            self.buffer.extend(record.pack())
            self.order.extend(record.children(q))
        self.peak_waiting = max(self.peak_waiting, len(self.waiting))
        return len(self.buffer)

    def finish(self):
        if self.legal or self.order or self.waiting:
            raise FormatError("not all licensed events arrived")
        return bytes(self.buffer)
