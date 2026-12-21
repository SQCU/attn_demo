"""Measure actual PAL display fields at successive packet boundaries."""
from __future__ import annotations

from argparse import ArgumentParser
from array import array
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import torch

from codec.repository_paths import repository_revision
from codec.sit_configuration_io import load_configuration
from src.artifact_publication import write_bytes_atomic,write_json_atomic
from src.data.dataset_service import cpu_tensor_byte_view
from src.data.enclosure_documents import ROW
from src.data.header import VolumeReader, synthesize_visual, synthesize_sound
from src.data.pal_capture import experiment, samples
from src.data.volume_capture import measurements
from src.literal_json import literal_json_loads


def stored(p):
    return literal_json_loads(p.read_text())


def watched(folder):
    slots = defaultdict(lambda:defaultdict(list))
    for path in folder.glob("exposure-*.json"):
        row = stored(path)
        if row["feature"]:
            continue
        seq = row["sequence"]
        for j in range(2):
            suffix = f"{seq}-{j}"
            data = (folder/f"pack-{suffix}.bin").read_bytes()
            costs = [array("f",(folder/f"{k}-{suffix}.f32").read_bytes()) for k in ("before","after")]
            for step,cover,slot,at,episode,start,n in row["spans"]:
                if step == 1 and cover==j:
                    for i in range(n):
                        a = at+i
                        slots[episode][start+i].append((seq,j,slot,a,ROW.unpack_from(data,a*ROW.size),
                                                        costs[0][a],costs[1][a]))
    return slots


def training_tokens(reader, watch):
    start = 0
    events = []
    wrong = Counter()
    for cut in reader.cuts:
        stop = cut.ids-1
        entries = iter(reader.fields.get(cut.kind,{}).items())
        for t in range(start,stop):
            value = reader.peers[t]==-4
            key,num = next(entries) if value else (None,None)
            if t in watch:
                # At PAL precision 0 each nonzero value has exactly one rank ID.
                for seq,cover,slot,row,packed,p,q in watch[t]:
                    x,y,parent,role,lo,width,region,v = packed
                    wrong["input"] += int(x!=reader.tokens[t])
                    wrong["target"] += int(y!=reader.tokens[t+1])
                    wrong["binding"] += int((parent,role,lo,width)!=reader.features[t])
                    wrong["kind"] += int(bool(v)!=value)
                    events.append([seq,cover,slot,row,t,x,y,cut.kind,key,num,p,q])
        start = stop
    return events,wrong


def rgb(shape, fields):
    return torch.stack(list(synthesize_visual(shape,fields)))


def error(field,reference):
    delta = field.double()-reference
    return float(delta.square().sum())


def video_point(shape,fields,origin):
    frame = rgb(shape,fields)
    return dict(sse=error(frame,origin),delta_sse=error(frame.diff(dim=0),origin.diff(dim=0)))


def raw_file(path, values):
    write_bytes_atomic(path,bytes(cpu_tensor_byte_view(values.contiguous()).view))


def measure(config,item,watch,out):
    engine = VolumeReader().read(item.wire)
    shape = engine.shape
    program,_,warm,n = experiment(config,item.episode)
    stream,audio,_ = samples(program,warm,n)
    # Borrowed GL-order pixels must be consumed before the next tick.
    source = torch.stack([f.flip(0)[...,:3] for f in stream]).double()
    decoded = {}
    previous = 0
    prev = 0
    rates = {}
    video = {}
    sound = {}
    video_bytes = video_ids = audio_bytes = 0
    for cut in engine.cuts:
        key = cut.kind
        size = cut.octets-previous
        count = cut.ids-1-prev
        previous,prev = cut.octets,cut.ids-1
        rates[key] = dict(octets=size,ids=count)
        if key not in engine.fields:
            continue
        decoded[key] = engine.fields[key]
        if key[0] in "IM":
            d = int(key[1:])
            geometry = shape._replace(depth=d,base=d)
            if key=="M4":
                start = engine.section("I4")
                length = min(48,count)
                partial = VolumeReader().consume(engine.tokens[1:start.ids+length])
                video["M4_48"] = dict(ids=video_ids+length,bits=8*(video_bytes+
                        len(partial.wire)-start.octets)+partial.fill,**video_point(geometry,partial.fields,source))
            video_bytes += size
            video_ids += count
            video[key] = dict(ids=video_ids,bits=8*video_bytes,**video_point(geometry,decoded,source))
        elif key[0]=="A":
            audio_bytes += size
            pcm = synthesize_sound(shape,decoded)
            sound[key] = dict(bits=audio_bytes*8,sse=error(pcm,audio))
    events,wrong = training_tokens(engine,watch)
    content = dict(episode=item.episode,shape=shape._asdict(),source=sha256(program).hexdigest(),
                   clock_samples=n,root=sha256(item.wire).hexdigest(),rates=rates,video=video,audio=sound,
                   pcm_energy=float(audio.double().square().sum()),discrepancies=wrong)
    if events:
        field = rgb(shape,engine.fields)
        fixed = rgb(shape,{k:v for k,v in engine.fields.items() if k[0]=="I"})
        raw_file(out/"reference.rgb",source.byte())
        raw_file(out/"decoded.rgb",field.round().byte())
        raw_file(out/"static.rgb",fixed[0].round().byte())
        raw_file(out/"reference.s16",(audio*32767).round().clamp_(-32768,32767).short())
        raw_file(out/"decoded.s16",(pcm*32767).round().clamp_(-32768,32767).short())
        write_json_atomic(out/"events.json",events)
    write_json_atomic(out/"fields.json",content)
    print(item.episode,n,video["M9"]["bits"],len(events),wrong,flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("config","part","exposure","out"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    cfg = load_configuration(args.config).values
    slots = watched(args.exposure)
    with args.part.open("rb") as f:
        for item in measurements(f):
            measure(cfg,item,slots[item.episode],args.out/str(item.episode))
    write_json_atomic(args.out/"code.json",dict(version=repository_revision()))


if __name__=="__main__":
    main()
