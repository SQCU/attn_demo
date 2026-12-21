"""An available PAL interval. Raw 6510, memory, title bytes, SID and VIC-II."""
from __future__ import annotations

from collections import Counter
from random import Random

import torch

from src.data.header import (
    Aperture, VolumeReader, View, analyze_bytes, analyze_memory, analyze_sound,
    analyze_text, analyze_visual, synthesize_bytes, synthesize_memory,
    synthesize_sound, synthesize_text, visual_leaves,
)
from .live_guest import pal
from .volume_capture import Measured


def experiment(config,index):
    rng = Random(config["seed"]+index)
    length = rng.randint(*config["aperture"]["samples"])
    warm = rng.randint(*config["warmup"])
    program,text = pal.compose(rng.randrange(1 << 32))
    return program,text,warm,length


def samples(program, warm, length):
    audio = torch.empty((length,pal.BLOCK,1))
    memory = torch.empty((length,pal.STATE),dtype=torch.uint8)
    def frames():
        with pal.Machine(program) as engine:
            for _ in engine.play(audio[:1].expand(warm,-1,-1),memory[:1].expand(warm,-1)):
                pass
            for surface,count in engine.play(audio,memory):
                yield surface
    return frames(),audio,memory


def capture_pal(config, index):
    program,text,warm,n = experiment(config,index)
    frames,audio,memory = samples(program,warm,n)
    depth = (max(pal.WIDTH,pal.HEIGHT)-1).bit_length()
    shape = Aperture(n,n+warm,pal.WIDTH,pal.HEIGHT,depth,depth,0,0,0,len(text),
                     config["aperture"]["precision"],pal.BLOCK,pal.RATE,1,pal.STATE,len(program))
    fields = {}
    cover = analyze_visual(shape,frames,fields)
    analyze_sound(shape,audio,fields)
    analyze_memory(memory,fields)
    analyze_bytes(program,fields,"P2")
    analyze_text(text,fields)
    sender = VolumeReader().write(shape,View(*config["views"]["joint"]),fields)
    item = Measured(index,index+1,0,config["capture"]["split"],(0,0,0,0),bytes(sender.wire))
    tokens = sender.tokens
    del sender
    reader = VolumeReader().read(item.wire)
    picture = visual_leaves(shape,reader.fields)
    signal = synthesize_sound(shape,reader.fields)
    rgb = cover.moments[0,:pal.HEIGHT,:pal.WIDTH,:3]
    colors = rgb[...,0]+256*rgb[...,1]+65536*rgb[...,2]
    costs = Counter(
        programs=1,ticks=warm+n,rgb_frames=n,pixels=n*pal.HEIGHT*pal.WIDTH,pairs=audio.numel(),
        program_bytes=len(program),text_bytes=len(text),runtime_bytes=memory.numel(),
        bytes=len(item.wire),ids=len(reader.labels),prefix=reader.section("query").ids-1,
        layout_bits=reader.layout_bits,support_bits=reader.support_bits,value_bits=reader.value_bits,
        padding_bits=8*len(reader.wire)-reader.layout_bits-reader.support_bits-reader.value_bits,
        register_errors=int((memory!=synthesize_memory(shape,reader.fields)).sum()),
        text_errors=int(text!=synthesize_text(shape,reader.fields)),
        code_errors=int(program!=synthesize_bytes(reader.fields,"P2",len(program))),
        id_errors=int(reader.tokens!=tokens),unfinished=int(reader.pending is not None),
        integer_errors=sum(live!=reader.fields[name] for name,live in fields.items()),
        rgb_sse=cover.sse(picture),pcm_sse=float((signal-audio).double().square().sum()),
        pcm_energy=float(audio.double().square().sum()),
        view_colors=len(colors.unique()),
        changed_channels=int(cover.moments[..., :3].diff(dim=0).count_nonzero()),
    )
    last = 0
    for cut in reader.cuts:
        costs["ids_"+cut.kind] += cut.ids-1-last
        last = cut.ids-1
    for name,live in reader.fields.items():
        costs["present_"+name] += len(live)
    return item,costs
