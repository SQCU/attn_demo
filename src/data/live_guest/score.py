"""A PC01 program has an IN01 image and an increasing set of timed instructions."""
from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path
import struct
from typing import NamedTuple
import numpy as np

from . import av_stage as av
from .prism import LEVELS, CHANNELS

LOAD = struct.Struct("<4sI17s")
RECORD = struct.Struct("<IBb")


class Score(NamedTuple):
    guest: av.Guest
    duration: int
    instructions: tuple

    def code(self):
        raw = bytearray(LOAD.pack(b"PC01", self.duration, self.guest.load()))
        for tick, field, value in self.instructions:
            raw += RECORD.pack(tick, 16+field, value)
        return bytes(raw)

    def execute(self):
        code = self.code()
        if not 1 <= self.duration <= 65535:
            raise ValueError("unsupported performance length")
        trace = np.empty((self.duration, 6), np.int32)
        commands = np.empty((self.duration, CHANNELS), np.int8)
        status = implementation()(code, len(code), trace, commands)
        if status:
            raise ValueError("malformed timed instructions")
        return trace, commands

    @classmethod
    def from_commands(cls, guest, journal):
        ticks, fields = np.nonzero(journal)
        return cls(guest, len(journal), tuple(zip(ticks.tolist(), fields.tolist(), journal[ticks,fields].tolist())))

    @classmethod
    def parse(cls, code):
        tag, duration, raw = LOAD.unpack_from(code)
        guest = av.Guest(raw[4], int(raw[10]==23), raw[12], raw[15])
        if tag != b"PC01" or raw != guest.load() or not 1 <= duration <= 65535:
            raise ValueError("invalid PC01 header")
        result = []
        last = -1
        for t, op, v in RECORD.iter_unpack(memoryview(code)[LOAD.size:]):
            f = op-16
            if not 0 <= f < CHANNELS or t >= duration or t*CHANNELS+f <= last:
                raise ValueError("invalid instruction address")
            if not (v in (-1,1) if f == 2 else 1 <= v <= LEVELS[f]):
                raise ValueError("invalid instruction operand")
            result.append((t,f,v))
            last = t*CHANNELS+f
        return cls(guest,duration,tuple(result))


@cache
def implementation():
    lib = ct.CDLL(str(Path(__file__).with_name("build")/"score.so"))
    op = lib.interpret_score
    op.argtypes = [ct.c_char_p,ct.c_uint64,*(np.ctypeslib.ndpointer(t, flags=("C_CONTIGUOUS", "ALIGNED"))
                                           for t in (np.int32, np.int8))]
    op.restype = ct.c_int
    return op
