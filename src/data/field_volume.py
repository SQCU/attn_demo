"""One causal wire description for timed code, memory, text and measured fields.

The domains below only name coordinates and inherited states. One rank law
and one resumable transducer handle support and values across all domains.
"""
from __future__ import annotations

from array import array
from bisect import bisect_right
from struct import Struct
from functools import lru_cache
import math
from typing import NamedTuple

import torch

from .finite_axes import analyze_blocks, synthesize_blocks, synthesize_time_at, CHIRP_RATE_Q16_DENOMINATOR
from .finite_schedule import ScheduleCursor, dyadic_product_schedule, schedule_morton_ranks
from .haar_cover import Cover, axis_plan
from .live_program import LiveReader, Need, HEADER
from .sparse_enclosure import Alphabet, entries, ranks

KINDS = "PSTAIM"
LABEL = dict(P="program", S="register", T="text", I="image", M="motion", A="pcm")
AUDIO_BASE = 17
MOTION_RATE = CHIRP_RATE_Q16_DENOMINATOR
AUDIO_RATE = CHIRP_RATE_Q16_DENOMINATOR // 2


class Aperture(NamedTuple):
    samples: int
    ticks: int
    width: int
    height: int
    depth: int
    base: int
    focus: int
    top: int
    left: int
    chars: int
    precision: int = 0
    block: int = 800
    rate: int = 48000
    channels: int = 2
    state_bytes: int = 114
    program_bytes: int = 0

    @property
    def order(self):
        return max(1, (max(self.width, self.height)-1).bit_length())

    @property
    def edge(self):
        return 1 << self.order

    def instants(self):
        return range(self.ticks-self.samples, self.ticks)

    def axes(self):
        return tuple(axis_plan(self.order,self.base,self.depth,self.focus,i)
                     for i in (self.top,self.left))

    def window(self):
        n = self.edge >> self.focus
        return (self.top*n,self.left*n,min(self.height,(self.top+1)*n),
                min(self.width,(self.left+1)*n))

    def quantum(self, name):
        d = int(name[1:])
        match name[0]:
            case "A":
                unit = 0.29
            case "I":
                unit = self.edge*1.02 if not d else max(5, 5*(self.edge >> d))
            case "M":
                unit = max(6, 4*(self.edge >> d))*math.sqrt(self.samples/4)
        return unit/(1 << self.precision)


class View(NamedTuple):
    context: str
    target: str
    patches: bool = False

    def sections(self, shape):
        depth = shape.depth
        setup = ("P2",) if shape.program_bytes else ("P0","P1")
        for name in (*setup,"S","T","A0"):
            if name[0] in self.context:
                yield name
        for d in range(depth):
            for k in "IM":
                if k in self.context:
                    yield k+str(d)
        yield "query"
        for k in "IMA":
            if k in self.target:
                yield k+("1" if k == "A" else str(depth))


def _bits(subset, alphabet):
    return sum((k in subset) << i for i,k in enumerate(alphabet))


def _names(n, alphabet):
    return "".join(k for i,k in enumerate(alphabet) if n & (1 << i))


@lru_cache(512)
def _order(ny, nx, patches):
    schedule = dyadic_product_schedule(torch.tensor([ny,nx]), 0)
    if patches:
        axes = schedule.stage_event_axis_ids.tolist()
        # Major Y,X prefixes, then the final bit of each varying axis.
        remaining = [axes.count(i) for i in range(2)]
        order = [[],[],[]]
        for index, axis in enumerate(axes):
            remaining[axis] -= 1
            order[axis if remaining[axis] else 2].append(index)
        p = sum(order, [])
        schedule = schedule._replace(
            stage_event_axis_ids=schedule.stage_event_axis_ids[p],
            stage_event_axis_digit_ordinals=schedule.stage_event_axis_digit_ordinals[p],
        )
    return schedule, ScheduleCursor(schedule)


class Shell:
    """Three high-digit rectangles in the declared, pruned axis product."""
    def __init__(self, shape, depth, patches):
        self.y,self.x = shape.axes()
        def spans(axis):
            n = len(axis.bands[depth])
            a = sum(map(len,axis.bands[:depth]))
            return (0,a),(a,n)
        y,dy = spans(self.y)
        x,dx = spans(self.x)
        self.size = 0
        self.starts, self.regions = [], []
        for (top,h),(left,w) in ((y,dx),(dy,x),(dy,dx)):
            if h and w:
                schedule,cursor = _order(h,w,patches)
                self.starts.append(self.size)
                self.regions.append((top,left,schedule,cursor))
                self.size += cursor.size
        self.cut = y[1],x[1]

    def coordinate(self, row):
        j = bisect_right(self.starts,row)-1
        top,left,_,cursor = self.regions[j]
        a,b = cursor.coordinate(row-self.starts[j])
        return self.y.ordinal[a+top], self.x.ordinal[b+left]

    def ranked(self, width, live):
        rows = [[] for _ in self.starts]
        cy,cx = self.cut
        for (y,x,lane),value in live.items():
            a,b = self.y.packed[y],self.x.packed[x]
            region = (0 if a < cy else 1 if b < cx else -1)
            top,left,_,_ = self.regions[region]
            rows[region].append((a-top,b-left,lane,value))
        for start,(_,_,schedule,_),group in zip(self.starts,self.regions,rows):
            if group:
                coords = torch.tensor(group)
                order = schedule_morton_ranks(coords[:,:2],schedule)
                places = (start+order)*width+coords[:,2]
                yield from sorted(zip(places.tolist(),coords[:,3].tolist()))


class Domain:
    """Logical coordinates, value domains and prefix features for one enclosure."""
    def __init__(self, shape, name, patches):
        self.name, self.kind = name, name[0]
        self.label = LABEL[self.kind]
        self.d = int(name[1:] or 0)
        self.limit = 127 << shape.precision
        match self.kind:
            case "P" if name == "P2":
                self.width,rows = 1,shape.program_bytes
            case "P":
                from .live_guest.prism import LEVELS
                self.values = (tuple(Alphabet(n-1) for n in HEADER) if not self.d else
                               tuple(Alphabet(1,1) if i==2 else Alphabet(n) for i,n in enumerate(LEVELS)))
                self.width = len(self.values)
                rows = shape.ticks if self.d else 1
            case "S":
                self.width = shape.state_bytes
                rows = shape.samples
            case "T":
                self.width, rows = 1, shape.chars
            case "A":
                self.width = 2*shape.channels
                self.skip = AUDIO_BASE if self.d else 0
                self.stride = max(0,shape.block-AUDIO_BASE) if self.d else min(shape.block,AUDIO_BASE)
                rows = shape.samples*self.stride
            case "I" | "M":
                self.width = 3 if self.kind == "I" else 6*shape.samples-3
                self.shell = Shell(shape,self.d,patches)
                rows = self.shell.size
        self.size = rows*self.width

    def alphabet(self, pos):
        match self.kind:
            case "P":
                return Alphabet(127,128) if self.d == 2 else self.values[pos%self.width]
            case "S" | "T":
                return Alphabet(127,128)
            case _:
                return Alphabet(self.limit,self.limit)

    def coordinate(self, pos):
        row,lane = divmod(pos,self.width)
        match self.kind:
            case "A":
                t,k = divmod(row,self.stride)
                return t,k+self.skip,lane
            case "I" | "M":
                return *self.shell.coordinate(row),lane
            case _:
                return row,lane

    def ranked(self, live):
        match self.kind:
            case "I" | "M":
                return self.shell.ranked(self.width,live)
            case "A":
                return sorted(((t*self.stride+k-self.skip)*self.width+l,v) for (t,k,l),v in live.items())
            case _:
                return sorted((t*self.width+l,v) for (t,l),v in live.items())

    def context(self, fields, pos):
        """Only the next possible site or a reached ordinal can enter a key."""
        key = self.coordinate(pos)
        lane = key[-1]
        d,kind = self.d,self.kind
        match kind:
            case "S" | "T" | "P":
                t,l = key
                value = fields[self.name].get((t-1,l),0)
                if self.name == "P1":
                    value += 257*fields["P0"].get((0,l%4),0)
            case "A":
                t,k,l = key
                value = fields.get("A0",{}).get((t,k%AUDIO_BASE,l),0) if d else 0
            case _:
                y,x,l = key
                value = fields.get(kind+str(d-1),{}).get((y//2,x//2,l),0)
                if kind == "M":
                    value += 257*fields.get("I"+str(d),{}).get((y,x,l%3),0)
        role = 2048+4096*KINDS.index(kind)+256*d+(lane%128)*2
        return key,value&65535,role


def _ask(field, count):
    return Need(0,count,0,1000+field,label="layout")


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


class VolumeReader(LiveReader):
    """A complete cut is public. An interrupted digit remains a request."""
    def __init__(self):
        self.shape = self.view = None
        self.fields = {}
        super().__init__("volume")
        self.tokens = array("H",self.tokens)
        self.features = _Bindings(self.features)
        self.peers = array("h",self.peers)

    def _program(self):
        context = _names((yield _ask(0,1 << len(KINDS))), KINDS)
        mode = yield _ask(1,16)
        self.view = View(context,_names(mode&7,"IMA"),bool(mode>>3))
        samples = 1+(yield _ask(2,128))
        self.ticks = samples
        if "P" in context:
            self.ticks += yield _ask(3,65536-samples)
        width = height = depth = 1
        base = focus = top = left = chars = precision = 0
        exposed = self.view.context+self.view.target
        if "I" in exposed or "M" in exposed:
            width = 1+(yield _ask(4,4096))
            height = 1+(yield _ask(5,4096))
            order = max(1,(max(width,height)-1).bit_length())
            depth = 1+(yield _ask(6,order))
            base = yield _ask(7,depth+1)
            focus = yield _ask(8,depth+1)
            side = 1 << (order-focus)
            top = yield _ask(9,(height+side-1)//side)
            left = yield _ask(10,(width+side-1)//side)
        if "T" in context:
            chars = yield _ask(11,65536)
        if any(k in exposed for k in "IMA"):
            precision = yield _ask(12,8)
        block = 1+(yield _ask(13,65535)) if any(k in exposed for k in "IMA") else 1
        rate = 1+(yield _ask(14,262144)) if any(k in exposed for k in "IMA") else 1
        channels = 1+(yield _ask(15,32)) if "A" in exposed else 1
        state = 1+(yield _ask(16,65535)) if "S" in exposed else 1
        program = (yield _ask(17,65537)) if "P" in exposed else 0
        self.shape = Aperture(samples,self.ticks,width,height,depth,base,focus,top,left,chars,precision,
                              block,rate,channels,state,program)
        yield "layout"
        for name in self.view.sections(self.shape):
            if name != "query":
                yield from entries(self.fields,Domain(self.shape,name,self.view.patches))
            yield name
        yield "end"

    def write(self, shape, view, fields):
        data = (_bits(view.context,KINDS),_bits(view.target,"IMA")+8*view.patches,
                shape.samples-1,shape.ticks-shape.samples,shape.width-1,shape.height-1,
                shape.depth-1,shape.base,shape.focus,shape.top,shape.left,shape.chars,shape.precision,
                shape.block-1,shape.rate-1,shape.channels-1,shape.state_bytes-1,shape.program_bytes)
        while self.pending and self.pending.label == "layout":
            self.answer(data[self.pending.role-1000])
        for name in self.view.sections(self.shape):
            if name != "query":
                domain = Domain(self.shape,name,self.view.patches)
                for rank in ranks(domain,fields.get(name,{})):
                    self.answer(rank)
        return self

    def section(self, name):
        return next(c for c in self.cuts if c.kind == name)

    def program_inputs(self):
        from .live_guest.av_stage import Guest
        from .live_guest.prism import CHANNELS
        guest = Guest(*(self.fields["P0"].get((0,i),0) for i in range(len(HEADER))))
        values = torch.zeros((self.ticks,CHANNELS),dtype=torch.int8)
        _place(values,self.fields["P1"],1)
        return guest,values.numpy()

    def canonical(self):
        return VolumeReader().write(self.shape,self.view,self.fields)


def analyze_program(score, fields):
    fields["P0"] = {(0,i):v for i,v in enumerate(score.guest) if v}
    fields["P1"] = {(t,f):v for t,f,v in score.instructions}


def _signed(byte):
    return (byte+128)%256-128


def analyze_bytes(data, fields, name, default=0):
    """A byte string with a declared inherited byte. No Unicode normalization."""
    fields[name] = {(i,0):_signed(x-default) for i,x in enumerate(data) if x != default}


def synthesize_bytes(fields, name, count, default=0):
    data = bytearray([default])*count
    for (i,_),v in fields.get(name,{}).items():
        data[i] = (default+v)%256
    return bytes(data)


def analyze_text(data, fields):
    analyze_bytes(data,fields,"T",32)


def synthesize_text(shape, fields):
    return synthesize_bytes(fields,"T",shape.chars,32)


def analyze_memory(visible, fields):
    changes = torch.diff(visible,dim=0,prepend=torch.zeros_like(visible[:1])).view(torch.int8)
    fields["S"] = dict(_selected(changes))


def synthesize_memory(shape, fields):
    values = torch.zeros((shape.samples,shape.state_bytes),dtype=torch.int32)
    _place(values,fields.get("S"),1)
    return torch.cumsum(values,0).byte()


def analyze_registers(shape, trace, stack, fields):
    """Modulo byte differences against the previous observed image."""
    from .live_guest.score import REGISTER_BYTES,STACK_BYTES
    visible = torch.cat((torch.as_tensor(trace).view(torch.uint8).reshape(-1,REGISTER_BYTES),
                         torch.frombuffer(stack,dtype=torch.uint8).view(-1,STACK_BYTES)),1)
    analyze_memory(visible[-shape.samples:],fields)


def synthesize_registers(shape, fields):
    from .live_guest.score import REGISTER_BYTES
    memory = synthesize_memory(shape,fields)
    return memory[:,:REGISTER_BYTES].contiguous().view(torch.int32), memory[:,REGISTER_BYTES:]


def _place(target, live, scale):
    if live:
        indices = tuple(torch.tensor(c) for c in zip(*live))
        target[indices] = torch.tensor(list(live.values()),dtype=target.dtype)*scale


def _selected(codes):
    coords = torch.nonzero(codes,as_tuple=True)
    return zip(zip(*(c.tolist() for c in coords)),codes[coords].tolist())


def _temporal(n):
    return torch.tensor([n]),torch.tensor([[MOTION_RATE]]),1


@lru_cache(32)
def _carrier(n):
    return analyze_blocks(torch.ones((1,n,1),dtype=torch.float64),*_temporal(n))[0,:,0]


def _audio_axes(shape):
    return torch.tensor([shape.block]),torch.full((shape.samples,1),AUDIO_RATE),1


def _spatial_codes(shape, kind, tensor, fields):
    y,x = shape.axes()
    yd = torch.tensor([v.bit_length() for v in y.ordinal])
    xd = torch.tensor([v.bit_length() for v in x.ordinal])
    quantum = torch.tensor([shape.quantum(kind+str(d)) for d in range(shape.depth+1)])
    unit = quantum[torch.maximum(yd[:,None],xd[None,:])]
    limit = 127 << shape.precision
    codes = (tensor/unit[...,None]).round_().clamp_(-limit,limit).int()
    for (i,j,l),value in _selected(codes):
        a,b = y.ordinal[i],x.ordinal[j]
        d = max(a,b).bit_length()
        fields.setdefault(kind+str(d),{})[a,b,l] = value


def analyze_visual(shape, frames, fields):
    """The generator lends one native RGBA8 surface per actual tick."""
    cover = Cover(shape)
    appearance,change = split_motion(cover.project(frames))
    _spatial_codes(shape,"I",appearance,fields)
    _spatial_codes(shape,"M",change,fields)
    return cover


def split_motion(spatial):
    """Separate the constant temporal carrier on every observed spatial basis row."""
    n,_,_,lanes = spatial.shape
    spectrum = analyze_blocks(spatial.reshape(1,n,-1),*_temporal(n)).reshape(spatial.shape)
    carrier = _carrier(n)
    pivot = n//2
    appearance = spectrum[pivot].real/carrier[pivot].real
    residual = spectrum-carrier[:,None,None,None]*appearance
    quadratures = torch.view_as_real(residual).permute(1,2,0,4,3).flatten(2)
    p = 2*lanes*pivot
    return appearance,torch.cat((quadratures[:,:,:p],quadratures[:,:,p+lanes:]),-1)


def motion_spectrum(base, detail, n):
    """The real pivot of the residual is entailed by the carrier projection."""
    ny,nx,lanes = base.shape
    p = 2*lanes*(n//2)
    pair = torch.cat((detail[:,:,:p],torch.zeros_like(base),detail[:,:,p:]),-1)
    pair = pair.reshape(ny,nx,n,2,lanes).permute(2,0,1,4,3)
    return torch.view_as_complex(pair.contiguous())


def moving_rows(base, residual):
    n = residual.shape[0]
    spectrum = residual+_carrier(n)[:,None,None,None]*base
    return synthesize_blocks(spectrum.reshape(1,n,-1),*_temporal(n)).reshape(spectrum.shape)


def _visual_parts(shape, fields):
    """Unpack appearance and the shifted temporal quadratures at the same sites."""
    n = shape.samples
    cover = Cover(shape)
    y,x = cover.y,cover.x
    ny,nx = len(y.ordinal),len(x.ordinal)
    base = torch.zeros((ny,nx,3),dtype=torch.float64)
    detail = torch.zeros((ny,nx,6*n-3),dtype=torch.float64)
    for kind,value in (("I",base),("M",detail)):
        for d in range(shape.depth+1):
            name = kind+str(d)
            live = {(y.packed[a],x.packed[b],l):v for (a,b,l),v in fields.get(name,{}).items()}
            _place(value,live,shape.quantum(name))
    return cover,base,motion_spectrum(base,detail,n)


def visual_leaves(shape, fields):
    """Inverse of the finite representation, independent of the program."""
    cover,base,detail = _visual_parts(shape,fields)
    return cover.inverse(moving_rows(base,detail))


def synthesize_visual(shape, fields):
    return Cover(shape).frames(visual_leaves(shape,fields))


def motion_at(shape, fields, positions):
    """Hold appearance fixed. Return moving Haar coefficients and the RGB inverse."""
    cover,base,detail = _visual_parts(shape,fields)
    wavelets = base+synthesize_time_at(detail,positions,MOTION_RATE)
    return wavelets,cover.frames(cover.inverse(wavelets))


def analyze_sound(shape, pcm, fields):
    """Each actual channel in units of its declared full scale."""
    signal = torch.as_tensor(pcm,dtype=torch.float32).reshape(shape.samples,shape.block,shape.channels)
    spectrum = analyze_blocks(signal,*_audio_axes(shape))
    limit = 127 << shape.precision
    quantized = (torch.view_as_real(spectrum)/shape.quantum("A0")).round_().clamp_(-limit, limit).int()
    for (t, bin_id, c, q), v in _selected(quantized):
        freq = bin_id-shape.block//2
        k = 2*freq if freq >= 0 else -2*freq-1
        name = "A0" if k < AUDIO_BASE else "A1"
        fields.setdefault(name, {})[t,k,2*c+q] = v


def synthesize_sound(shape, fields):
    pair = torch.zeros((shape.samples,shape.block,2*shape.channels))
    for name in ("A0", "A1"):
        live = {}
        for (t,k,lane), v in fields.get(name, {}).items():
            freq = k//2 if not k%2 else -(k+1)//2
            live[t, freq+shape.block//2, lane] = v
        _place(pair, live, shape.quantum(name))
    spectrum = torch.view_as_complex(pair.reshape(shape.samples,shape.block,shape.channels,2))
    return synthesize_blocks(spectrum, *_audio_axes(shape)).clamp_(-1, 1)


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
    text: tuple = ()          # byte start, stop
    snapshots: tuple = ()     # snapshot, byte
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
            case "T":
                return any(lo <= key[0] < hi for lo,hi in self.text)
            case "S":
                t, r = key
                return any(t <= i and r == j for i,j in self.snapshots)
            case "P":
                if name == "P2":
                    return key in self.instructions
                if name == "P0":
                    return bool(self.through >= 0 or self.snapshots or (name,key) in self.coefficients)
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
                    case "P" if name == "P1":
                        more.add(("P0",(0,key[1]%4)))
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
    return VolumeReader().write(reader.shape,reader.view,fields)
