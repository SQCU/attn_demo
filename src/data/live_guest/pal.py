"""Afterimage. An original PAL program generator and native display sink."""
from __future__ import annotations

import ctypes as ct
from functools import cache
import math
from pathlib import Path
from random import Random
from struct import pack

import torch

WIDTH,HEIGHT = 320,200
CLOCK,PERIOD = 985248,63*312
BLOCK,RATE = PERIOD//24,CLOCK//24
STATE = 8+256+25
ORIGIN,ENTRY,TEXT = 0x0801,0x0810,0x0b00
TEXT_OFFSET = TEXT-ORIGIN+2

# Five-bit rows in an original 5x7 display face.
GLYPHS = {
    "A":(14,17,17,31,17,17,17),"B":(30,17,17,30,17,17,30),"C":(15,16,16,16,16,16,15),
    "D":(30,17,17,17,17,17,30),"E":(31,16,16,30,16,16,31),"F":(31,16,16,30,16,16,16),
    "G":(15,16,16,23,17,17,15),"H":(17,17,17,31,17,17,17),"I":(31,4,4,4,4,4,31),
    "J":(7,2,2,2,2,18,12),"K":(17,18,20,24,20,18,17),"L":(16,16,16,16,16,16,31),
    "M":(17,27,21,21,17,17,17),"N":(17,25,21,21,19,17,17),"O":(14,17,17,17,17,17,14),
    "P":(30,17,17,30,16,16,16),"Q":(14,17,17,17,21,18,13),"R":(30,17,17,30,20,18,17),
    "S":(15,16,16,14,1,1,30),"T":(31,4,4,4,4,4,4),"U":(17,17,17,17,17,17,14),
    "V":(17,17,17,17,17,10,4),"W":(17,17,17,21,21,21,10),"X":(17,17,10,4,10,17,17),
    "Y":(17,17,10,4,4,4,4),"Z":(31,1,2,4,8,16,31),"/":(1,1,2,4,8,16,16),
    " ": (0,)*7,
}


class Prg:
    def __init__(self):
        self.memory = bytearray(65536)
        self.seek(ORIGIN)
        self.emit(0x0b,0x08,10,0,0x9e,*b"2064",0,0,0)   # 10 SYS2064
        self.seek(ENTRY)

    def seek(self,address):
        self.pc = address

    def emit(self,*values):
        self.memory[self.pc:self.pc+len(values)] = bytes(values)
        self.pc += len(values)

    def absolute(self,op,address):
        self.emit(op,address&255,address>>8)

    def write(self,address,value):
        self.emit(0xa9,value)
        self.absolute(0x8d,address)

    def copy(self,src,dst,index=0xbd):
        self.absolute(index,src)
        self.absolute(0x8d,dst)

    def table(self,address,values):
        for i,v in enumerate(values):
            self.memory[address+i] = v&255

    def code(self):
        return pack("<H",ORIGIN)+bytes(self.memory[ORIGIN:self.pc])


def _music(program, rng):
    key = rng.choice((33,35,36,38,40))
    chorus = rng.choice(((0,7,3,5),(0,3,-2,5),(0,5,7,-2),(0,-2,3,-5)))
    intervals = rng.choice(((0,7,12,15),(0,3,7,14),(0,7,10,14),(0,5,12,17)))
    notes = []
    for t in range(256):
        root = key+chorus[(t//64)%4]
        lead = root+12+intervals[(t//4)%4]+(12 if t%64>=48 else 0)
        notes.append((root+(12 if t//8%4==3 else 0),lead,67+(t%32)*2))
    for voice in range(3):
        channel = 0xd400+voice*7
        hz = [440*2**((row[voice]-69)/12) for row in notes]
        word = [round(f*(1<<24)/CLOCK) for f in hz]
        program.table(0x1400+voice*512,word)
        program.table(0x1500+voice*512,(w>>8 for w in word))
        program.write(channel+5,(0x14,0x13,0x02)[voice])
        program.write(channel+6,(0xb5,0x85,0x04)[voice])
        program.write(channel+4,(0x21,0x41,0x80)[voice])
    program.write(0xd40a,7)
    program.write(0xd418,15)
    program.table(0x1a00,(0x80+int(t%16 < 2 or t%32==24) for t in range(256)))


def compose(seed):
    """A bootable PRG. Color, sprites, scroller and score run on the 6510."""
    rng = Random(seed)
    prg = Prg()
    prg.emit(0x78,0xd8,0xa2,255,0x9a)      # SEI, CLD, LDX #255, TXS
    prg.write(0xd011,0x3b)                  # bitmap, 25 rows, vertical scroll 3
    prg.write(0xd016,8)                     # 40 columns, high resolution
    prg.write(0xd018,0x18)
    prg.write(0xd020,0)
    prg.write(0xd021,0)
    prg.write(0xfb,rng.randrange(256))
    for j in range(3):
        prg.write(0x07f8+j,0x28+j)
        prg.write(0xd027+j,(1,7,3)[j])
    prg.write(0xd015,7)
    for j in (0xd010,0xd017,0xd01b,0xd01c,0xd01d):
        prg.write(j,0)
    _music(prg,rng)
    loop = prg.pc
    prg.emit(0xa9,252,0xcd,0x12,0xd0,0xd0,0xfb)   # wait for raster line 252
    prg.absolute(0x20,0x4000)
    prg.emit(0xe6,0xfb)
    prg.absolute(0x4c,loop)
    for j in range(3):
        sprite = []
        for y in range(-10,11):
            row = 0
            for x in range(-12,12):
                r = x*x+y*y
                ring = 68<=r<=86 or (r<112 and (abs(x)<=1 or abs(y)<=1)) or r<17
                row = (row<<1)|ring
            sprite.extend(row.to_bytes(3,"big"))
        prg.table(0xa00+64*j,sprite)
        for k,amp,center in ((0,100,140),(1,73,137)):
            freq = rng.randint(1,4)
            prg.table(0x1b00+(2*j+k)*128,
                      (round(center+amp*math.sin(math.tau*(freq*t/128+j/3+k/4))) for t in range(128)))
    words = rng.sample(("ION","NIGHT","ECHO","GLASS","VIOLET","PHASE","CURRENT","RASTER","CIRCUIT"),3)
    caption = ("AFTERIMAGE  /  "+"    ".join(words)+"    //    GREETINGS FROM THE OTHER SIDE    ").encode()
    prg.table(TEXT,(caption*4)[:168])
    for letter,rows in GLYPHS.items():
        for i,v in enumerate(rows):
            prg.memory[0x1000+128*i+ord(letter)] = v<<2
    colors = rng.choice(((0,6,4,14,3,1,13,5),(0,9,2,8,10,7,1,15),(0,6,11,12,14,3,1,7)))
    gradient = [*colors,*reversed(colors)]
    speed = rng.choice((1,2,3))
    prg.table(0xd00,((gradient[(j//4+4)%16]<<4)|gradient[(j//4)%16] for j in range(512)))
    twists = rng.randint(2,7)
    rings = rng.uniform(0.35,0.9)
    phases = []
    for row in range(25):
        for col in range(40):
            x,y = col-19.5,row-11.5
            r,theta = math.hypot(x,y),math.atan2(y,x)
            phase = int(9*r+rings*math.sin(twists*theta+0.2*r)*22+17*theta)
            phases.append(phase&255)
            for j in range(8):
                byte = 0
                for k in range(8):
                    u,v = x+(k-3.5)/8,y+(j-3.5)/8
                    radius = math.hypot(u,v)
                    ridge = radius*rings+twists*math.atan2(v,u)/math.tau
                    shine = (ridge%1<0.13 or (abs(u)<0.18 and radius<3) or (abs(v)<0.18 and radius<3))
                    byte = 2*byte+int(shine and row<23)
                prg.memory[0x2000+(row*40+col)*8+j] = byte
    prg.seek(0x4000)
    prg.emit(0xa6,0xfb)
    for j in range(3):
        for byte in (0,1):
            prg.copy(0x1400+j*512+256*byte,0xd400+7*j+byte)
    prg.copy(0x1a00,0xd412)
    prg.copy(0x1b00,0xd409)
    prg.emit(0x8a,0x29,127,0xaa)
    for j in range(6):
        prg.copy(0x1b00+j*128,0xd000+j)
    prg.emit(0xa5,0xfb,0x4a,0xaa)
    for col in range(40):
        prg.absolute(0xbc,TEXT+col)         # LDY text,X
        for j in range(7):
            prg.copy(0x1000+128*j,0x2000+8*(23*40+col)+j,0xb9)
        prg.write(0x400+23*40+col,0x10)
    prg.emit(0xa5,0xfb)
    for _ in range(speed-1):
        prg.emit(0x0a)
    prg.emit(0xaa)
    for i,offset in enumerate(phases):
        if i//40 != 23:
            prg.copy(0xd00+offset,0x400+i)
    prg.emit(0x60)
    return prg.code(),caption


@cache
def _device():
    lib = ct.CDLL(str(Path(__file__).with_name("build")/"pal.so"))
    lib.pal_load.argtypes = [ct.c_char_p,ct.c_int]
    lib.pal_load.restype = ct.c_void_p
    lib.pal_tick.argtypes = [ct.c_void_p]*4
    lib.pal_tick.restype = ct.c_int
    lib.pal_close.argtypes = [ct.c_void_p]
    lib.pal_close.restype = None
    return lib


class Machine:
    """The surface is lent until the next call. Each clock tick is emulated."""
    def __init__(self, program):
        self.lib = _device()
        self.handle = self.lib.pal_load(program,len(program))
        self.surface = torch.empty((HEIGHT,WIDTH,4),dtype=torch.uint8)

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.lib.pal_close(self.handle)

    def play(self, audio, memory):
        for wave,state in zip(audio,memory,strict=True):
            count = self.lib.pal_tick(self.handle,self.surface.data_ptr(),wave.data_ptr(),state.data_ptr())
            yield self.surface,count
