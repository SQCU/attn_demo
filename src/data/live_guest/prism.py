"""Prism, a performed IN01 scene score. The simulator alone sees a Recipe.

Guest dispatch and instrument messages are the coarse observation. Two small
spectral instrument inputs are recorded as signed sample blocks. The renderer
receives their projections in addition to the timed commands.
"""
from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import av_stage as av

FPS, SAMPLE_RATE = 60, 48000
WIDTH, HEIGHT = 1920, 1080
NS = SAMPLE_RATE//FPS
FIELDS = ("patch", "presentation", "write", "chord", "bass", "lead", "drum", "orbit",
          "tint", "lens", "modulation", "answer", "spark", "torsion", "chirp", "band")
LEVELS = (1, 1, 2, 8, 16, 16, 15, 12, 16, 8, 8, 16, 8, 8, 8, 8)
SPLIT = 10
# The inherited command at this tick binds the refinement operand.
PARENTS = (-1,)*SPLIT + (5,5,6,2,2,14)
CHANNELS = len(FIELDS)
MOTION_WIDTH = 32
PROGRESSIONS = ((1, 6, 4, 5), (1, 4, 6, 7), (6, 4, 1, 5), (1, 3, 7, 4),
                (4, 5, 6, 3), (6, 5, 4, 3), (1, 7, 6, 4), (6, 1, 5, 4))
MOTIFS = ((0, 4, 7, 2, 9, 7, 4, 2), (0, 2, 7, 9, 4, 11, 7, 4),
          (0, 7, 4, 2, 7, 9, 11, 9), (0, 4, 2, 7, 11, 9, 4, 7),
          (0, 4, 9, 7, 4, 2, 4, 7), (0, 2, 4, 9, 11, 7, 2, 4))
POCKETS = ((0, 3, 6, 10, 12, 14), (0, 2, 5, 7, 10, 13), (0, 3, 7, 8, 11, 14))
# Finite quadrature chirp and a two-axis Gabor packet. These exact signed
# integer basis functions are used on capture, on the wire and at replay.
u = (np.arange(NS, dtype=np.float64)+0.5)/NS
s = np.sin(np.pi*u)**2
phase = 2*np.pi*(9*u+11*u*u)
CHIRP = np.rint(2047*s[:, None]*np.stack((np.sin(phase), np.cos(phase)), 1)).astype(np.int16)
xy = np.linspace(-1, 1, 32)
x, y = np.meshgrid(xy, xy)
BAND = np.rint(127*np.exp(-3*(x*x+y*y))*np.cos(8*x+5*y+2*x*y)).astype(np.int16)
GAINS = np.asarray([0, -4, -3, -2, -1, 1, 2, 3, 4], np.int16)


class Observation(NamedTuple):
    guest: np.ndarray
    instruments: tuple
    sound: np.ndarray
    light: np.ndarray


def project(signal, basis):
    coeff = signal.reshape(len(signal), -1).astype(np.int64) @ basis.flatten().astype(np.int64)
    energy = int(np.square(basis, dtype=np.int32).sum())
    factor = coeff//energy
    return np.where(factor > 0, factor+4, np.where(factor < 0, factor+5, 0))


def graded(v, strength):
    return (5 if v > 0 else 4) + strength*(1 if v > 0 else -1) if v else 0


class Conductor:
    """The hidden recurrent states arrange phrases and their exceptions."""
    def __init__(self, lib, recipe, words=None):
        self.machine = av.Controller(lib, recipe)
        self.guest = av.Stage(lib, recipe.rules.guest)
        self.null = None
        if words is not None:
            self.null = (av.independent(lib, np.frombuffer(words, "<u4")),
                         np.frombuffer(words, np.uint8).reshape(-1, 4))
        self.tick = 0
        rules = recipe.rules
        w, lag, width, depth = rules.shape
        tag = sum((i+3)*(op+3*port+5*bias) for i, (op, port, bias) in
                  enumerate(row for layer in rules.layers for row in layer.rows))
        self.period = 7+(tag+w+lag)%3
        self.chords = PROGRESSIONS[(tag+width)%len(PROGRESSIONS)]
        self.motif = MOTIFS[(tag+depth+recipe.history[-1])%len(MOTIFS)]
        self.bass = POCKETS[(tag+lag)%len(POCKETS)]
        self.hue = recipe.history[0] % 16
        self.scene = (tag+recipe.history[1])%12
        self.shift = (tag+recipe.history[2])%3

    def advance(self, n):
        trace, _, out = self.instructions(n)
        return observe(trace,out)

    def instructions(self, n):
        """Unprojected instructions before either sample-valued instrument bus."""
        if self.null is None:
            changes, state = self.machine.advance(n)
        else:
            changes, state = (items[self.tick:self.tick+n] for items in self.null)
        trace = self.guest.dispatch(changes)
        out = []
        for i, (a, b, c, d), (_, _, r, audio, visual), (_, _, _, _, x, g) in zip(
                range(n), state[:, :4].tolist(), changes.tolist(), trace.tolist()):
            t = self.tick+i
            step, fraction = divmod(t, self.period)
            pulse, bar = step%16, step//16
            chord = self.chords[(step//8)%4]
            if fraction == 0:
                if pulse%8 == 0:
                    out.append((i, 3, chord))
                    out.append((i, 7, 1+(self.scene+step//8+(a < 24))%12))
                    out.append((i, 8, 1+(self.hue+3*(step//8)+g)%16))
                if pulse in self.bass or a < 14:
                    degree = chord + (4 if pulse%8 and b < 64 else 0)
                    out.append((i, 4, degree))
                if pulse%2 == 0 or a < 85:
                    k = ((step//2)+self.shift+bar+pulse%2)%8
                    note = 1+(chord-1+self.motif[k]+(2 if d < 17 else 0))%16
                    out.append((i, 5, note))
                    if c < 211:
                        out.append((i, 10, 1+(note+g+int(b < 30))%8))
                    if d < 70:
                        out.append((i, 11, 1+(note+3+(a < 24))%16))
                drum = (int(pulse%4 == 0 or pulse == 11 and a < 96)
                        + 2*int(pulse%8 == 4 or pulse == 15 and b < 96)
                        + 4*int(pulse%2 == 0 or c < 104)
                        + 8*int(pulse%4 == 2 and b < 185))
                if drum:
                    out.append((i, 6, drum))
                    if drum & 3 or a < 43:
                        out.append((i, 12, 1+(drum+int(c < 36))%8))
                if pulse%4 == 0:
                    out.append((i, 9, 1+(x//32+bar)%8))
            if r or d < 4:
                out.append((i, 13, 1+((x//32)+3*g+int(r > 0))%8))
            if audio:
                out.append((i, 14, graded(audio, (d >> 4)&3)))
            if visual:
                out.append((i, 15, graded(visual, (x >> 2)&3)))
        self.tick += n
        return trace, changes[:, :3], out


def observe(trace, changes):
    """The two capture buses are sample-valued. No hidden word crosses here."""
    amplitudes = np.zeros((len(trace), 2), np.int16)
    commands = []
    for i, field, v in changes:
        if field >= 14:
            amplitudes[i, field-14] = GAINS[v]
        else:
            commands.append((i, field, v))
    return Observation(trace, tuple(commands), amplitudes[:, 0, None, None]*CHIRP,
                       amplitudes[:, 1, None, None]*BAND)


class Recorder:
    def __init__(self, guest):
        self.b, self.g = guest.constant, 0

    def capture(self, observation):
        trace, commands, sound, light = observation
        journal = np.zeros((len(trace), CHANNELS), np.int8)
        journal[:, 0] = np.diff(trace[:, 2], prepend=self.b) != 0
        journal[:, 1] = np.diff(trace[:, 5], prepend=self.g) != 0
        journal[:, 2] = trace[:, 4]-trace[:, 3]
        self.b, self.g = int(trace[-1, 2]), int(trace[-1, 5])
        for t, f, value in commands:
            journal[t, f] = value
        journal[:, 14] = project(sound, CHIRP)
        journal[:, 15] = project(light, BAND)
        return journal


def dispatch(lib, guest, journal):
    return run_guest(av.Stage(lib, guest), journal)


def run_guest(stage, journal):
    writes = np.zeros((len(journal), 5), np.int8)
    writes[:, :3] = journal[:, :3]
    return stage.dispatch(writes)


def performed(lib, guest, journal):
    return perform_on(av.Stage(lib, guest), journal)


def perform_on(stage, journal):
    trace = run_guest(stage, journal)
    times, fields = np.nonzero(journal[:, 3:])
    return observe(trace, ((int(i), int(j)+3, int(journal[i, j+3])) for i, j in zip(times, fields)))


def render_supports(journal):
    return (GAINS[journal[:, 14], None, None]*CHIRP, GAINS[journal[:, 15], None, None]*BAND)

@cache
def synthesis():
    lib = ct.CDLL(str(Path(__file__).with_name("build")/"prism.so"))
    lib.prism_create.argtypes = [ct.c_int]
    lib.prism_create.restype = ct.c_void_p
    lib.prism_copy.argtypes = [ct.c_void_p]
    lib.prism_copy.restype = ct.c_void_p
    lib.prism_destroy.argtypes = [ct.c_void_p]
    lib.prism_destroy.restype = None
    types = (np.int8, np.int32, np.int16, np.int32, np.float32)
    lib.prism_render.argtypes = [ct.c_void_p, ct.c_int, *(
        np.ctypeslib.ndpointer(t, flags=("C_CONTIGUOUS", "ALIGNED")) for t in types)]
    lib.prism_render.restype = None
    return lib


class Performance(NamedTuple):
    pcm: np.ndarray
    frames: np.ndarray
    bands: np.ndarray


class Player:
    """The delay lines, oscillators and camera are part of the receiver."""
    def __init__(self, guest, *, copy=None):
        self.guest = guest
        self.lib = synthesis()
        self.state = self.lib.prism_create(guest.seed) if copy is None else self.lib.prism_copy(copy)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.prism_destroy(self.state)
        self.state = None

    def play(self, journal, trace):
        n = len(journal)
        if self.state is None or journal.shape != (n, CHANNELS) or trace.shape != (n, 6):
            raise ValueError("expected an open player and aligned dispatch records")
        sound, light = render_supports(journal)
        pcm = np.empty((n, NS, 2), np.int32)
        frame = np.empty((n, MOTION_WIDTH), np.float32)
        self.lib.prism_render(self.state, n, journal, trace, sound, pcm, frame)
        return Performance(pcm, frame, light)


def variants(guest, trace, journal, spans):
    """For every release fork at its start. Only the complete fork carries on.

    A coarse-only view of the new span inherits the complete past, including
    its still audible delays. The future is not used for normalization.
    """
    with Player(guest) as state:
        fine, coarse = [], []
        offset = 0
        for n in spans:
            span = journal[offset:offset+n]
            records = trace[offset:offset+n]
            with Player(guest, copy=state.state) as preview:
                partial = span.copy()
                partial[:, SPLIT:] = 0
                coarse.append(preview.play(partial, records))
            fine.append(state.play(span, records))
            offset += n
        if offset != len(journal):
            raise ValueError("release geometry does not cover the performance")
    return tuple(Performance(*(np.concatenate(parts) for parts in zip(*images))) for images in (coarse, fine))

class Artist:
    """Offscreen production, returned rows have their visual origin at top left."""
    def __init__(self, width=WIDTH, height=HEIGHT):
        lib = ct.CDLL(str(Path(__file__).with_name("build")/"prism_gl.so"))
        self.lib = lib
        ref = ct.c_void_p
        lib.prism_artist.argtypes = [ct.c_int, ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_size_t]
        lib.prism_artist.restype = ref
        lib.prism_device.argtypes = [ref]
        lib.prism_device.restype = ct.c_char_p
        lib.prism_close.argtypes = [ref]
        lib.prism_close.restype = None
        lib.prism_frame.argtypes = [ref, *(np.ctypeslib.ndpointer(t, flags=("C_CONTIGUOUS", "ALIGNED"))
                                           for t in (np.float32, np.int16, np.uint8))]
        error = ct.create_string_buffer(8192)
        self.handle = lib.prism_artist(width, height, Path(__file__).with_suffix(".glsl").read_bytes(),
                                      error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode())
        self.device = lib.prism_device(self.handle).decode()
        self.canvas = np.empty((height, width, 4), np.uint8)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.prism_close(self.handle)
        self.handle = None

    def draw(self, frame, light):
        if frame.shape != (MOTION_WIDTH,) or light.shape != BAND.shape or not self.handle:
            raise ValueError("unrepresentable draw")
        status = self.lib.prism_frame(self.handle, frame, light, self.canvas)
        if status:
            raise RuntimeError(f"OpenGL draw failed with {status}")
        return self.canvas[::-1, :, :3]
