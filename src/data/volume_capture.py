"""Measurement boundary between a running score and a finite field archive."""
from __future__ import annotations

from collections import Counter
from random import Random
from struct import Struct
from typing import NamedTuple

import numpy as np
from PIL import Image

from src.data.header import (
    Aperture, View, VolumeReader, analyze_registers, analyze_stereo, analyze_visual,
    synthesize_registers, synthesize_visual, synthesize_stereo,
)
from .live_guest import prism
from .live_guest.score import Score

SPLITS = ("train", "dev", "seen", "unseen", "shape", "iid")
CAPTURE = Struct("<II6BII")


class Measured(NamedTuple):
    episode: int
    family: int
    history: int
    split: str
    rule_shape: tuple
    wire: bytes
    rgb: bytes

    def emit(self, output):
        output.write(CAPTURE.pack(self.episode, self.family, self.history, SPLITS.index(self.split),
                                  *self.rule_shape, len(self.wire), len(self.rgb)))
        output.write(self.wire)
        output.write(self.rgb)


def measurements(source):
    while raw := source.read(CAPTURE.size):
        i,f,h,s,w,l,k,d,n,m = CAPTURE.unpack(raw)
        yield Measured(i, f, h, SPLITS[s], (w,l,k,d), source.read(n), source.read(m))


def aperture(config, i, ticks):
    a = config["aperture"]
    samples = Random(a["seed"]+i).randint(*a["samples"])
    return Aperture(samples, a["stride"], a["depth"], ticks, a["precision"])


def sensor(artist, performance, shape, crop):
    height, width = artist.canvas.shape[:2]
    x, y = (width-crop)//2, (height-crop)//2
    box = (x, y, x+crop, y+crop)
    result = np.empty((shape.samples, shape.edge, shape.edge, 3), np.uint8)
    for i,t in enumerate(shape.instants()):
        # Reduce while the single RGBA surface is borrowed, then invert GL y.
        artist.draw(performance.frames[t], performance.bands[t])
        panel = Image.fromarray(artist.canvas).reduce(crop//shape.edge, box=box)
        result[i] = np.asarray(panel)[::-1, :, :3]
    return result


def observe(artist, score, shape, crop):
    trace, commands = score.execute()
    with prism.Player(score.guest) as player:
        performance = player.play(commands, trace)
    rgb = sensor(artist, performance, shape, crop)
    pcm = performance.pcm[-shape.stride*shape.samples:].reshape(shape.samples, shape.block, 2)
    fields = {}
    analyze_registers(shape, trace, fields)
    analyze_visual(shape, rgb, fields)
    analyze_stereo(shape, pcm, fields)
    return fields, commands, trace, rgb, pcm


def capture(i, source, config, lib, artist):
    guest = source.recipe.rules.guest
    ticks = source.schedules["aot"][0]
    shape = aperture(config, i, ticks)
    actions = prism.Conductor(lib, source.recipe, source.words).advance(ticks)
    commands = prism.Recorder(guest).capture(actions)
    raw = Score.from_commands(guest, commands).code()
    fields, journal, trace, rgb, pcm = observe(artist, Score.parse(raw), shape, config["capture"]["square"])
    view = View(config["context"], config["target"])
    sender = VolumeReader().write(shape, view, fields, (guest,journal))
    rec = VolumeReader().read(sender.wire)
    ids = VolumeReader().consume(sender.tokens[1:])
    canonical = rec.canonical()
    program = Score.from_commands(*rec.program_inputs())
    picture = synthesize_visual(rec.shape, rec.fields)
    audio = synthesize_stereo(rec.shape, rec.fields)
    registers = synthesize_registers(rec.shape, rec.fields)
    costs = Counter(
        programs=1, ticks=ticks, rgb_frames=shape.samples, pixels=rgb.size//3, pairs=pcm.size//2,
        bytes=len(rec.wire), ids=len(rec.labels), prefix=rec.section("query").ids-1,
        command_errors=int(np.count_nonzero(journal != commands)),
        trace_errors=int(np.count_nonzero(actions.guest != trace)),
        register_errors=int(np.count_nonzero(registers != trace[list(shape.instants())])),
        code_errors=int(raw != program.code()), id_errors=int(rec.tokens != sender.tokens),
        binding_errors=int(ids.features != rec.features), wire_errors=int(ids.wire != sender.wire),
        retokenization_errors=int(canonical.tokens != sender.tokens),
        unfinished=int(rec.pending is not None or ids.pending is not None),
        integer_errors=sum(live != rec.fields[name] for name,live in fields.items()),
        rgb_sse=float(np.square(picture-rgb,dtype=np.float64).sum()),
        pcm_sse=float(np.square(audio-pcm/(1<<23)).sum()),
        pcm_energy=float(np.square(pcm/(1<<23)).sum()),
    )
    last = 0
    for cut in rec.cuts:
        costs["ids_"+cut.kind] += cut.ids-1-last
        last = cut.ids-1
    for name, live in rec.fields.items():
        costs["present_"+name] += len(live)
    return Measured(i, source.family, source.history, source.split, source.recipe.rules.shape,
                    bytes(sender.wire), rgb.tobytes()), costs
