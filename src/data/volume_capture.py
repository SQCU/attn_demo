"""Measurement boundary between a running score and a finite field archive."""
from __future__ import annotations

from collections import Counter
from random import Random
from struct import Struct
from typing import NamedTuple

import torch

from src.data.header import (
    Aperture, View, VolumeReader, analyze_program, analyze_registers, analyze_text,
    analyze_sound, analyze_visual, synthesize_registers, synthesize_sound,
    synthesize_text, visual_leaves,
)

SPLITS = ("train", "dev", "seen", "unseen", "shape", "iid")
CAPTURE = Struct("<II6BI")


class Measured(NamedTuple):
    episode: int
    family: int
    history: int
    split: str
    rule_shape: tuple
    wire: bytes

    def emit(self, output):
        output.write(CAPTURE.pack(self.episode,self.family,self.history,SPLITS.index(self.split),
                                  *self.rule_shape,len(self.wire)))
        output.write(self.wire)


def measurements(source):
    while raw := source.read(CAPTURE.size):
        i,f,h,s,w,l,k,d,n = CAPTURE.unpack(raw)
        yield Measured(i,f,h,SPLITS[s],(w,l,k,d),source.read(n))


def aperture(config, i, ticks, chars):
    a,c = config["aperture"],config["capture"]
    rng = Random(a["seed"]+i)
    samples = rng.randint(*a["samples"])
    depth = rng.randint(*a["depth"])
    focus = depth-a["tile_log2"]
    height,width = c["height"],c["width"]
    step = 1 << ((max(width,height)-1).bit_length()-focus)
    top,left = rng.randrange(height)//step,rng.randrange(width)//step
    return Aperture(samples,ticks,width,height,depth,a["base"],focus,top,left,chars,a["precision"])


def sensor(artist, performance, instants, text):
    from .live_guest import ticker
    letters = ticker.Ticker(text)
    for t in instants:
        artist.draw(performance.frames[t],performance.bands[t])
        letters.draw(artist.canvas,t)
        yield artist.canvas


def observe(artist, score, shape, text):
    from .live_guest import prism
    trace,commands,stack = score.debug()
    with prism.Player(score.guest) as player:
        performance = player.play(commands,trace)
    pcm = torch.as_tensor(performance.pcm[-shape.samples:])
    fields = {}
    analyze_program(score,fields)
    analyze_registers(shape,trace,stack,fields)
    analyze_text(text,fields)
    cover = analyze_visual(shape,sensor(artist,performance,shape.instants(),text),fields)
    analyze_sound(shape,pcm.float()/(1<<23),fields)
    return fields,commands,trace,stack,cover,pcm


def capture(i, source, config, lib, artist):
    from .live_guest import prism, ticker
    from .live_guest.score import Score, STACK_BYTES
    guest = source.recipe.rules.guest
    ticks = source.schedules["aot"][0]
    text = ticker.message(source.recipe.rules)
    shape = aperture(config,i,ticks,len(text))
    conductor = prism.Conductor(lib,source.recipe,source.words)
    score,original,commands = Score.compose(guest,conductor,ticks)
    raw = score.code()
    fields,journal,trace,stack,cover,pcm = observe(artist,Score.parse(raw),shape,text)
    view = View(config["context"],config["target"])
    sender = VolumeReader().write(shape,view,fields)
    rec = VolumeReader().read(sender.wire)
    ids = VolumeReader().consume(sender.tokens[1:])
    canonical = rec.canonical()
    program = Score.from_commands(*rec.program_inputs())
    picture = visual_leaves(rec.shape,rec.fields)
    audio = synthesize_sound(rec.shape,rec.fields)
    registers,memory = synthesize_registers(rec.shape,rec.fields)
    sound = pcm.double()/(1<<23)
    query = rec.section("query").ids
    costs = Counter(
        programs=1,ticks=ticks,rgb_frames=shape.samples,pixels=shape.width*shape.height*shape.samples,
        pairs=pcm.numel()//2,program_bytes=len(raw),text_bytes=len(text),
        runtime_bytes=memory.numel()+registers.numel()*4,
        bytes=len(rec.wire),ids=len(rec.labels),prefix=query-1,
        layout_bits=rec.layout_bits,support_bits=rec.support_bits,value_bits=rec.value_bits,
        padding_bits=8*len(rec.wire)-rec.layout_bits-rec.support_bits-rec.value_bits,
        command_errors=int((journal!=commands).sum()),trace_errors=int((original!=trace).sum()),
        register_errors=int((registers!=torch.as_tensor(trace[-shape.samples:])).sum()),
        stack_errors=int((memory!=torch.frombuffer(stack,dtype=torch.uint8).view(-1,STACK_BYTES)[-shape.samples:]).sum()),
        text_errors=int(text!=synthesize_text(rec.shape,rec.fields)),code_errors=int(raw!=program.code()),
        id_errors=int(rec.tokens!=sender.tokens),binding_errors=int(ids.features!=rec.features),
        wire_errors=int(ids.wire!=sender.wire),retokenization_errors=int(canonical.tokens!=sender.tokens),
        unfinished=int(rec.pending is not None or ids.pending is not None),
        integer_errors=sum(live!=rec.fields[name] for name,live in fields.items()),
        rgb_sse=cover.sse(picture),pcm_sse=float((sound-audio).square().sum()),pcm_energy=float(sound.square().sum()),
    )
    last = 0
    for cut in rec.cuts:
        costs["ids_"+cut.kind] += cut.ids-1-last
        last = cut.ids-1
    for name,live in rec.fields.items():
        costs["present_"+name] += len(live)
    costs["depth_"+str(shape.depth)] += 1
    costs["query_IM_"+str(shape.depth)] += rec.section("M"+str(shape.depth)).ids-query
    return Measured(i,source.family,source.history,source.split,source.recipe.rules.shape,
                    bytes(sender.wire)),costs
