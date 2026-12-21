"""One finite-description grammar for program, register and measured fields.

This is a wire experiment. Analysis touches a bounded sensor block once.
Neither a row list for absent coefficients nor a time-by-image token tape
is an operand of the reader. Sparse maps contain nonzero integer codes only.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np
import torch

from .finite_axes import analyze_blocks, synthesize_blocks, CHIRP_RATE_Q16_DENOMINATOR
from .finite_schedule import ScheduleCursor, dyadic_product_schedule, schedule_morton_ranks
from .live_program import LiveReader, Need, _pass_ranks

KINDS = "PSAIM"
LABEL = dict(S="register", I="image", M="motion", A="pcm")
# Wire v1. A tick of the score corresponds to 800 stereo sample pairs.
TICK_SAMPLES = 800
AUDIO_BASE = 17
MOTION_RATE = CHIRP_RATE_Q16_DENOMINATOR
AUDIO_RATE = CHIRP_RATE_Q16_DENOMINATOR // 2


class Aperture(NamedTuple):
    samples: int   # observation times in one available interval
    stride: int    # ticks between samples
    depth: int     # square spatial block has edge 2**depth
    ticks: int     # program length including any warmup
    precision: int = 0

    @property
    def edge(self):
        return 1 << self.depth

    @property
    def block(self):
        return TICK_SAMPLES*self.stride

    def instants(self):
        return range(self.ticks-self.stride*self.samples, self.ticks, self.stride)

    def quantum(self, name):
        d = int(name[1:])
        match name[0]:
            case "A":
                unit = 0.26*math.sqrt(self.block/3200)
            case "I":
                unit = self.edge*1.02 if not d else max(6, 4*(self.edge >> d))
            case "M":
                unit = max(16, 3*(self.edge >> d))*math.sqrt(self.samples/4)
        return unit/(1 << self.precision)


class View(NamedTuple):
    context: str   # subset of PSAIM, e.g. IM or PSAIM
    target: str    # subset of IMA, in that order
    patches: bool = False

    def sections(self, depth):
        if "S" in self.context:
            yield "S"
        if "A" in self.context:
            yield "A0"
        for d in range(depth):
            for kind in "IM":
                if kind in self.context:
                    yield kind+str(d)
        yield "query"
        for kind in "IMA":
            if kind in self.target:
                yield kind+("1" if kind == "A" else str(depth))


def _bits(subset, alphabet):
    return sum((k in subset) << i for i,k in enumerate(alphabet))


def _names(n, alphabet):
    return "".join(k for i,k in enumerate(alphabet) if n & (1 << i))


@lru_cache(48)
def _order(d, patches):
    """Schedule the three occupied high-digit rectangles of a Haar shell.

    Keep the leading quadrant. In the control, visit the 2x2 blocks in
    row-major order inside each rectangle. Both orders map the same sites.
    """
    schedule = dyadic_product_schedule(torch.tensor([1 << d]*2), 0)
    if patches and d > 2:
        events = schedule.stage_event_axis_ids
        p = [0, 1, *range(2, 2*d-2, 2), *range(3, 2*d-2, 2), 2*d-2, 2*d-1]
        schedule = schedule._replace(
            stage_event_axis_ids=events[p],
            stage_event_axis_digit_ordinals=schedule.stage_event_axis_digit_ordinals[p],
        )
    return schedule, ScheduleCursor(schedule)


class Band:
    """Each selected scalar has one logical coordinate and one ordinal."""

    def __init__(self, shape, name, patches):
        self.name = name
        self.kind = name[0]
        self.d = int(name[1:] or 0)
        self.maximum = 511 if name == "S" else 127 << shape.precision
        self.skip = 0
        match self.kind:
            case "S":
                self.width = 6
                rows = shape.samples
            case "A":
                self.width = 4
                self.skip = AUDIO_BASE if self.d else 0
                self.stride = shape.block-AUDIO_BASE if self.d else AUDIO_BASE
                rows = shape.samples*self.stride
            case "I" | "M":
                self.width = 3 if self.kind == "I" else 6*shape.samples-3
                self.schedule, self.cursor = _order(self.d, patches)
                self.skip = self.cursor.size//4
                rows = self.cursor.size-self.skip
        self.size = rows*self.width

    def coordinate(self, pos):
        row, lane = divmod(pos, self.width)
        match self.kind:
            case "S":
                return row, lane
            case "A":
                t, k = divmod(row, self.stride)
                return t, k+self.skip, lane
            case _:
                return (*self.cursor.coordinate(row+self.skip), lane)

    def ranked(self, live):
        if not live:
            return ()
        match self.kind:
            case "S":
                return sorted((i*self.width+l, v) for (i,l),v in live.items())
            case "A":
                return sorted(((t*self.stride+k-self.skip)*4+l, v) for (t,k,l),v in live.items())
            case _:
                coords = torch.tensor(list(live), dtype=torch.long)
                row = schedule_morton_ranks(coords[:, :2], self.schedule)
                places = ((row-self.skip)*self.width+coords[:, 2]).tolist()
                return sorted(zip(places, live.values()))


@lru_cache(512)
def _band(samples, stride, precision, name, patches):
    return Band(Aperture(samples, stride, 0, 0, precision), name, patches)


def _layout(shape, name, patches):
    return _band(shape.samples, shape.stride, shape.precision, name, patches)


def _context(fields, band, pos):
    """Only reached ordinals or the first possible next site may enter a key."""
    key = band.coordinate(pos)
    lane = key[-1]
    d, kind = band.d, band.kind
    match kind:
        case "S":
            t, l = key
            value = fields["S"].get((t-1, l), 0)
        case "A":
            t, k, l = key
            value = fields.get("A0", {}).get((t, k % AUDIO_BASE, l), 0) if d else 0
        case _:
            y, x, l = key
            value = fields.get(kind+str(d-1), {}).get((y//2, x//2, l), 0)
            if kind == "M":
                value += 257*fields.get("I"+str(d), {}).get((y, x, l%3), 0)
    parent = value & 65535
    role = 2048 + 4096*KINDS.index(kind) + 256*d + (lane % 128)*2
    return key, parent, role


def _log_digit(gap):
    # 0 seals the suffix. Gaps 1..15 are singletons. Thereafter the
    # exponent identifies a slab and the residual selects within it.
    return gap if gap < 16 else gap.bit_length()+11


def _ranks(band, live):
    cursor = 0
    for pos, v in band.ranked(live):
        distance = pos+1-cursor
        if distance <= 0 or pos >= band.size or not 0 < abs(v) <= band.maximum:
            raise ValueError("noncanonical site or value")
        g = _log_digit(distance)
        yield g
        if g >= 16:
            lo = 1 << (g-12)
            if min(lo, band.size-cursor-lo+1) > 1:
                yield distance-lo
        cursor = pos+1
        yield 2*(min(128, abs(v))-1)+int(v < 0)
        if abs(v) >= 128:
            yield abs(v)-128
    if cursor < band.size:
        yield 0


def _read_band(fields, band):
    cursor = 0
    live = fields[band.name] = {}
    shift = 48*(KINDS.index(band.kind)-1)
    while cursor < band.size:
        remaining = band.size-cursor
        _, parent, role = _context(fields, band, cursor)
        g = yield Need(2, _log_digit(remaining)+1, parent, role,
                       shift=shift, label="support")
        if not g:
            break
        if g >= 16:
            lo = 1 << (g-12)
            g = lo+(yield Need(1, min(lo, remaining-lo+1), parent, role, label="support"))
        cursor += g
        key, parent, role = _context(fields, band, cursor-1)
        label = LABEL[band.kind]
        v = yield Need(3, 2*min(128, band.maximum), parent, role+1, label=label, value=True)
        magnitude = 1+v//2
        if magnitude == 128:
            magnitude += yield Need(3, band.maximum-127, parent, role+1, label=label, value=True)
        live[key] = -magnitude if v % 2 else magnitude


class VolumeReader(LiveReader):
    """An enclosure may stop after any complete section, or suspend in a digit."""

    def __init__(self):
        self.shape = self.view = None
        self.fields = {}
        super().__init__("volume")

    def _program(self):
        context = _names((yield Need(0, 32, 0, 1000, label="layout")), KINDS)
        mode = yield Need(0, 16, 0, 1001, shift=32, label="layout")
        self.view = View(context, _names(mode & 7, "IMA"), bool(mode >> 3))
        samples = 1+(yield Need(0, 128, 0, 1002, label="layout"))
        stride = 1+(yield Need(0, 16, 0, 1003, label="layout"))
        depth = 1+(yield Need(0, 12, 0, 1004, label="layout"))
        precision = yield Need(0, 8, 0, 1005, label="layout")
        self.ticks = samples*stride
        if "P" in context:
            self.ticks += yield Need(0, 256, 0, 1006, label="layout")
        self.shape = Aperture(samples, stride, depth, self.ticks, precision)
        yield "layout"
        if "P" in context:
            yield from self._guest()
            yield from self._journal(self.ticks, 0, "prism")
        for name in self.view.sections(depth):
            if name != "query":
                yield from _read_band(self.fields, _layout(self.shape, name, self.view.patches))
            yield name
        yield "end"

    def write(self, shape, view, fields, program=None):
        for x in (_bits(view.context, KINDS), _bits(view.target, "IMA")+8*view.patches,
                  shape.samples-1, shape.stride-1, shape.depth-1, shape.precision):
            self.answer(x)
        if "P" in view.context:
            self.answer(shape.ticks-shape.samples*shape.stride)
            guest, changes = program
            self.start(guest)
            for fine in (0, 1):
                for r in _pass_ranks(changes, fine, "prism"):
                    self.answer(r)
        for name in view.sections(shape.depth):
            if name != "query":
                band = _layout(shape, name, view.patches)
                for r in _ranks(band, fields.get(name, {})):
                    self.answer(r)
        return self

    def section(self, name):
        return next(c for c in self.cuts if c.kind == name)

    def program_inputs(self):
        if self.guest is not None:
            return self.guest, self.releases[0].render()

    def canonical(self):
        return VolumeReader().write(self.shape, self.view, self.fields, self.program_inputs())

@lru_cache(32)
def _carrier(samples):
    # Response of the *same transform* to a stationary unit signal. In
    # fftshift order its zero-frequency real component is strictly positive
    # for this rate and these finite, half-sample-centred supports.
    return analyze_blocks(torch.ones((1, samples, 1)), torch.tensor([samples]),
                          torch.tensor([[MOTION_RATE]]), 1)[0, :, 0]


def _visual_axes(shape):
    return torch.tensor([shape.samples, shape.edge, shape.edge]), torch.tensor([[MOTION_RATE, 0, 0]]), 1


def _audio_axes(shape):
    return torch.tensor([shape.block]), torch.full((shape.samples, 1), AUDIO_RATE), 1


def _selected(codes):
    coords = torch.nonzero(codes, as_tuple=True)
    return zip(zip(*(c.tolist() for c in coords)), codes[coords].tolist())


def _spatial_codes(shape, kind, tensor, fields):
    quantum = torch.empty((shape.edge, shape.edge))
    for d in reversed(range(shape.depth+1)):
        quantum[:1 << d, :1 << d] = shape.quantum(kind+str(d))
    limit = 127 << shape.precision
    codes = (tensor/quantum[:, :, None]).round().clamp_(-limit, limit).int()
    for key, value in _selected(codes):
        d = max(key[:2]).bit_length()
        fields.setdefault(kind+str(d), {})[key] = value


def analyze_visual(shape, pixels, fields):
    """A change of coordinates *after* the joint transform. No reference frame.

    The ratio of real pivots Re(C)/Re(g) defines an appearance coordinate per
    spatial atom. Static content has C[k] = g[k]*appearance for all k.
    Its known response is removed and the forced zero is never transmitted.
    """
    rgb = torch.as_tensor(np.ascontiguousarray(pixels), dtype=torch.float32)
    r, g, b = rgb.unbind(-1)
    y = (r+2*g+b)*0.25
    signal = torch.stack((y-128, (r-b)*0.5, g-y), -1)
    spectrum = analyze_blocks(signal[None], *_visual_axes(shape))[0]
    carrier = _carrier(shape.samples)
    pivot = shape.samples//2
    appearance = spectrum[pivot].real/carrier[pivot].real
    residual = spectrum-carrier[:, None, None, None]*appearance
    # Each frequency contributes RGB-like real and imaginary triples.
    # Remove the three forced real lanes at the carrier pivot.
    quadratures = torch.view_as_real(residual).permute(1, 2, 0, 4, 3).flatten(2)
    change = torch.cat((quadratures[:, :, :6*pivot], quadratures[:, :, 6*pivot+3:]), -1)
    _spatial_codes(shape, "I", appearance, fields)
    _spatial_codes(shape, "M", change, fields)


def analyze_stereo(shape, pcm, fields):
    """Measure the actual two output channels in units of 24-bit full scale."""
    signal = torch.as_tensor(pcm, dtype=torch.float32).reshape(shape.samples, shape.block, 2)
    spectrum = analyze_blocks(signal/(1 << 23), *_audio_axes(shape))
    limit = 127 << shape.precision
    quantized = (torch.view_as_real(spectrum)/shape.quantum("A0")).round_().clamp_(-limit, limit).int()
    for (t, bin_id, c, q), v in _selected(quantized):
        freq = bin_id-shape.block//2
        k = 2*freq if freq >= 0 else -2*freq-1
        name = "A0" if k < AUDIO_BASE else "A1"
        fields.setdefault(name, {})[t,k,2*c+q] = v


def analyze_registers(shape, trace, fields):
    visible = torch.as_tensor(trace[list(shape.instants())], dtype=torch.int32)
    fields["S"] = dict(_selected(torch.diff(visible, dim=0, prepend=torch.zeros_like(visible[:1]))))


def _place(target, live, scale):
    if live:
        indices = tuple(torch.tensor(c) for c in zip(*live))
        target[indices] = torch.tensor(list(live.values()), dtype=target.dtype)*scale


def synthesize_visual(shape, fields):
    """Inverse field transform. No recipe, guest, renderer, or previous RGB."""
    n, side = shape.samples, shape.edge
    base = torch.zeros((side, side, 3))
    detail = torch.zeros((side, side, 6*n-3))
    for kind, value in (("I", base), ("M", detail)):
        for d in range(shape.depth+1):
            name = kind+str(d)
            _place(value, fields.get(name), shape.quantum(name))
    p = 6*(n//2)
    pair = torch.cat((detail[:, :, :p], torch.zeros_like(base), detail[:, :, p:]), -1)
    pair = pair.reshape(side, side, n, 2, 3).permute(2, 0, 1, 4, 3)
    spectrum = torch.view_as_complex(pair.contiguous()) + _carrier(n)[:, None, None, None]*base
    signal = synthesize_blocks(spectrum[None], *_visual_axes(shape))[0]
    y, co, cg = signal.unbind(-1)
    rgb = torch.stack((y-cg+co, y+cg, y-cg-co), -1)
    return (rgb+128).clamp_(0, 255).numpy()


def synthesize_stereo(shape, fields):
    pair = torch.zeros((shape.samples, shape.block, 4))
    for name in ("A0", "A1"):
        live = {}
        for (t,k,lane), v in fields.get(name, {}).items():
            freq = k//2 if not k%2 else -(k+1)//2
            live[t, freq+shape.block//2, lane] = v
        _place(pair, live, shape.quantum(name))
    spectrum = torch.view_as_complex(pair.reshape(shape.samples, shape.block, 2, 2))
    return synthesize_blocks(spectrum, *_audio_axes(shape)).clamp_(-1, 1).numpy()


def synthesize_registers(shape, fields):
    values = torch.zeros((shape.samples, 6), dtype=torch.int32)
    _place(values, fields.get("S"), 1)
    return torch.cumsum(values, 0).numpy()


def _intersects(i, side, lo, hi):
    if not i:
        return lo < side and hi > 0
    unit = 1 << (i.bit_length()-1)
    width = side//unit
    start = (i-unit)*width
    return start < hi and start+width > lo


class Beam(NamedTuple):
    """Union of half-open regions in the declared, finite field.

    Rectangles keep every spatial ancestor and every contributing temporal
    quadrature. Sound intervals are measured in stereo pairs. A frequency
    interval can instead select a subspace in signed Fourier coordinates.
    """
    rectangles: tuple = ()    # y0,x0,y1,x1
    sound: tuple = ()         # sample0,sample1
    bands: tuple = ()         # block, signed frequency lo, hi
    snapshots: tuple = ()     # snapshot, register
    instructions: tuple = ()  # tick, opcode slot
    through: int = -1         # retain program state and devices through this tick
    coefficients: tuple = ()  # exact (name, coordinate) seeds

    def protected(self, shape, name, key):
        if (name, key) in self.coefficients:
            return True
        match name[0]:
            case "I" | "M":
                y, x, _ = key
                return any(_intersects(y, shape.edge, y0, y1) and
                           _intersects(x, shape.edge, x0, x1)
                           for y0,x0,y1,x1 in self.rectangles)
            case "A":
                t, k, _ = key
                f = k//2 if not k%2 else -(k+1)//2
                return (any(t*shape.block < b and (t+1)*shape.block > a for a,b in self.sound)
                        or any(t == i and (name == "A0" or lo <= f < hi) for i,lo,hi in self.bands))
            case "S":
                t, r = key
                return any(t <= i and r == j for i,j in self.snapshots)
            case "P":
                t, f = key
                return (t <= self.through or key in self.instructions or
                        (f < 3 and any(t <= shape.instants()[i] for i,_ in self.snapshots)))

    def closed(self):
        """Close explicit coefficient seeds under the displayed parent relation."""
        seeds = set(self.coefficients)
        while True:
            more = set()
            for name, key in seeds:
                match name[0]:
                    case "I" | "M":
                        d = int(name[1:])
                        y, x, lane = key
                        if d:
                            more.add((name[0]+str(d-1), (y//2, x//2, lane)))
                        if name[0] == "M":
                            more.add(("I"+str(d), (y, x, lane%3)))
                    case "A" if name == "A1":
                        t, k, lane = key
                        more.add(("A0", (t, k % AUDIO_BASE, lane)))
                    case "S" if key[0]:
                        more.add(("S", (key[0]-1, key[1])))
            if not more.difference(seeds):
                return self._replace(coefficients=tuple(sorted(seeds)))
            seeds.update(more)


def restrict_volume(reader, beam, drop):
    """Reduce precision outside the union. Zero magnitudes vanish entirely.

    The policy is writer-local. The receiver observes only the surviving
    distinctions. All code and field operands are already finite.
    """
    beam = beam.closed()
    def kept(name, key, v):
        bits = drop.get(name, drop.get(name[0], 0))
        if not bits or beam.protected(reader.shape, name, key):
            return v
        return (1 if v > 0 else -1)*((abs(v) >> bits) << bits)
    fields = {name:{k:w for k,v in live.items() if (w := kept(name,k,v))}
              for name,live in reader.fields.items()}
    program = reader.program_inputs()
    if program is not None:
        guest, values = program
        for t, f in zip(*np.nonzero(values)):
            values[t,f] = kept("P", (int(t),int(f)), int(values[t,f]))
    return VolumeReader().write(reader.shape, reader.view, fields, program)
