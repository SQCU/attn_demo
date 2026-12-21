"""Deterministic bytecode performance, instrumented guest and captured buffers."""
from __future__ import annotations

import ctypes as ct
from itertools import product
from pathlib import Path
from random import Random
from typing import NamedTuple

import numpy as np

from .wire import Op, Program, Step

SHAPES = tuple(product((4, 8, 16), (2, 4, 8, 16), (4, 8, 16), (1, 2, 4)))
BIASES = (-3, -1, 0, 1, 3)


class Guest(NamedTuple):
    seed: int
    op: int
    add: int
    constant: int

    def load(self):
        if any(x not in range(n) for x, n in zip(self, (16, 2, 4, 2))):
            raise ValueError("unrepresentable live guest")
        return Program(self.seed, 1, {
            1: Step((Op.SUM, Op.DIFF)[self.op], mask=3),
            2: Step(Op.ADD, self.add), 3: Step(Op.CONST, self.constant),
        }).implicit()


class Layer(NamedTuple):
    operation: int
    bias: int
    rows: tuple[tuple[int, int, int], ...]


class Rules(NamedTuple):
    guest: Guest
    shape: tuple[int, int, int, int]
    layers: tuple[Layer, ...]


class Recipe(NamedTuple):
    rules: Rules
    history: bytes


class Capture(NamedTuple):
    # Trace columns are opening paths, left return, right operand, S, x, g.
    trace: np.ndarray
    pcm: np.ndarray
    image: np.ndarray


def sample_rules(shape, rng: Random):
    w, _, width, depth = shape
    layers = []
    guest = Guest(*(rng.randrange(n) for n in (16, 2, 4, 2)))
    for d in range(depth):
        op, bias = rng.randrange(4), rng.choice(BIASES)
        defaults = (op, 1, bias)
        others = tuple(tuple(v for v in domain if v != default)
                       for domain, default in zip((range(4), range(1, w if d == 0 else width), BIASES), defaults))
        rows = tuple(tuple(rng.choice(xs) if rng.randrange(8) == 0 else y
                           for xs, y in zip(others, defaults)) for _ in range(width))
        layers.append(Layer(op, bias, rows))
    return Rules(guest, shape, tuple(layers))


def library():
    lib = ct.CDLL(str(Path(__file__).with_name("build") / "stage.so"))
    integer, ref = ct.c_int, ct.POINTER(ct.c_int)
    def array(kind):
        return np.ctypeslib.ndpointer(dtype=kind, flags=("C_CONTIGUOUS", "ALIGNED"))
    u, s, h, i = (array(kind) for kind in ("uint8", "int8", "int16", "int32"))
    lib.perform.argtypes = [integer]*4 + [s, u, integer, integer, s, u, ref]
    lib.perform.restype = None
    lib.independent_words.argtypes = [array("uint32"), integer, s]
    lib.independent_words.restype = None
    lib.guest_ticks.argtypes = [u, ref, s, integer, i]
    lib.present.argtypes = [integer, i, integer, s, h, u, integer]
    return lib


def independent(lib, words):
    """Independent-word observation control with the identical projection."""
    words = np.ascontiguousarray(words, np.uint32).reshape(-1)
    if not 0 < len(words) < 2**28:
        raise ValueError("invalid comparison length")
    changes = np.empty((len(words), 5), np.int8)
    lib.independent_words(words, len(words), changes)
    return changes


class Controller:
    """Only the simulator sees the rule table and recurrent ring."""
    def __init__(self, lib, recipe):
        self.lib = lib
        self.shape = recipe.rules.shape
        w, lag, width, depth = self.shape
        self.ring = np.frombuffer(recipe.history, np.uint8).copy().reshape(lag, w)
        self.code = np.array([layer.rows for layer in recipe.rules.layers], dtype=np.int8)
        if self.shape not in SHAPES or self.code.shape != (depth, width, 3):
            raise ValueError("unsupported controller shape")
        for d, layer in enumerate(recipe.rules.layers):
            for op, s, bias in layer.rows:
                if op not in range(4) or s not in range(1, width if d else w) or bias not in BIASES:
                    raise ValueError("invalid controller instruction")
        self.g = ct.c_int()
        self.tick = 0

    def advance(self, n):
        if n <= 0 or n > 2**30:
            raise ValueError("invalid capture size")
        changes = np.empty((n, 5), np.int8)
        states = np.empty((n, self.shape[0]), np.uint8)
        # 16 is a common period of all loop indices in the controller.
        self.lib.perform(*self.shape, self.code, self.ring, self.tick % 16, n, changes, states, ct.byref(self.g))
        self.tick += n
        return changes, states


class Stage:
    """A standalone receiver can drive this from decoded changes alone."""
    def __init__(self, lib, guest):
        self.lib = lib
        self.code = np.frombuffer(guest.load(), np.uint8).copy()
        self.g = ct.c_int()
        self.phase = 0

    def dispatch(self, changes):
        n = len(changes)
        if n <= 0 or n > 2**30:
            raise ValueError("invalid performance size")
        changes = np.ascontiguousarray(changes, np.int8).reshape(n, 5)
        trace = np.empty((n, 6), np.int32)
        if self.lib.guest_ticks(self.code, ct.byref(self.g), changes, n, trace):
            raise ValueError("invalid guest image")
        return trace

    def play(self, changes):
        n = len(changes)
        changes = np.ascontiguousarray(changes, np.int8).reshape(n, 5)
        trace = self.dispatch(changes)
        pcm = np.empty((n, 320), np.int16)
        image = np.empty((n, 32, 64), np.uint8)
        self.phase = self.lib.present(self.phase, trace, n, changes, pcm, image, 0)
        return Capture(trace, pcm, image)


class Recorder:
    """Analyze a timed trace and actual media. No control word or seed tape."""
    def __init__(self, lib, guest):
        self.lib = lib
        self.g, self.b, self.phase = 0, guest.constant, 0

    def observe(self, capture):
        trace, pcm, image = capture
        n = len(trace)
        if not (0 < n <= 2**30 and trace.shape == (n, 6) and pcm.shape == (n, 320)
                and image.shape == (n, 32, 64)):
            raise ValueError("invalid capture geometry")
        fields = np.empty((n, 5), np.int8)
        fields[:, 0] = np.diff(trace[:, 2], prepend=self.b) != 0
        fields[:, 1] = np.diff(trace[:, 5], prepend=self.g) != 0
        fields[:, 2] = trace[:, 4] - trace[:, 3]  # signed residue in the byte ring
        self.b, self.g = int(trace[-1, 2]), int(trace[-1, 5])
        self.phase = self.lib.present(self.phase, trace, n, fields, pcm, image, 1)
        return fields
