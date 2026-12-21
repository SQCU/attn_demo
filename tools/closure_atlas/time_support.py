"""Separate a motion transform's support, input samples, output queries and ID cost."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from math import sqrt
from pathlib import Path
from struct import pack
import torch

from src.data.header import (Description, Video, analyze_file, decode_tokens, file_reader,
                             motion_spectrum, moving_rows, split_motion, video_fields)
from .neighborhoods import rows, table
from .subjects import FPS, FRAMES, HEIGHT, HZ, PCM, RGB, WIDTH


def video(rgb,n,hz=FPS,pcm=b""):
    return analyze_file(rgb+pcm,"video",width=WIDTH,height=HEIGHT,frames=n,fps=hz,channels=2,rate=HZ)


def cost(doc):
    # Count actual digits without retaining a tape or an event per coefficient.
    io = file_reader(retain=False,trace=1,trace_last=True).write(doc)
    info = Video.read(doc.layout)
    schedule = tuple(info.schedule(info.audio(doc.fields)))
    c = Counter()
    previous = io.cuts[0].ids
    cuts = iter(io.cuts[1:])
    for (family,depth,dims),relation in zip(schedule,doc.payload,strict=True):
        c[family+"Domain"] += dims[0]
        c[family+"Sites"] += len(relation)
        if len(relation):
            end = next(cuts).ids
            c[family+"IDs"] += end-previous
            previous = end
    first = {}
    for event in io.events:
        family = schedule[event.section][0]
        lower = first.setdefault(event.section,event.start)
        c[family+"Values"] += event.stop-lower
        first[event.section] = event.stop
    c["body"] = io.position[0]-io.cuts[0].ids
    c["scale"] = info.scale
    return c


def partitions(root,scene):
    columns = "IDomain ISites IIDs MDomain MSites MIDs MValues ADomain ASites AIDs body".split()
    chunks = [int(row["frames"]) for row in rows(root/"full.tsv")]
    with ExitStack() as stack:
        ledger = table(stack,root/"release-width.tsv",
                       "scene widths releases frames exact "+" ".join(columns))
        for label,lengths in (("ragged",chunks),("1",[1]*FRAMES),("6",[6]*24),
                              ("12",[12]*12),("24",[24]*6),("72",[72]*2)):
            sums = Counter()
            exact = 0
            with (root/"input.rgb").open("rb") as image,(root/"input.s16").open("rb") as sound:
                for n in lengths:
                    rgb,pcm = image.read(n*RGB),sound.read(n*PCM)
                    doc = video(rgb,n,pcm=pcm)
                    sums.update(cost(doc))
                    exact += n*(video_fields(doc)==(rgb,pcm))
                    del doc
            ledger.writerow((scene,label,len(lengths),sum(lengths),exact,*(sums[k] for k in columns)))
            print(scene,label,exact,sums["MSites"],sums["MIDs"],sums["body"],flush=True)


def frames(data):
    return torch.frombuffer(bytearray(data),dtype=torch.uint8).view(-1,RGB)


def poll(root,scene):
    n = 6
    with (root/"input.rgb").open("rb") as f:
        rgb = f.read(n*RGB)
    original = video(rgb,n)
    tape = original.encode()
    source = decode_tokens(tape.tokens)
    body = memoryview(tape.tokens)[tape.cuts[0].ids:]
    # Column "sameGrid" only compares times that coincide with a source sample.
    with ExitStack() as stack:
        ledger = table(stack,root/"poll.tsv",
                       "scene mode fps inputFrames readFrames sameGrid headerIDs bodyIDs MSites MIDs sameBody")
        def record(mode,hz,doc,samples,same):
            io = doc.encode()
            c = cost(doc)
            h = io.cuts[0].ids
            ledger.writerow((scene,mode,hz,Video.read(doc.layout).frames,samples,int(same),
                             h-1,io.position[0]-h,c["MSites"],c["MIDs"],int(memoryview(io.tokens)[h:]==body)))
        for hz in (25,50,100):
            tag = video(rgb,n,hz)
            record("retime",hz,tag,n,video_fields(tag)[0]==rgb)
            count = n*hz//FPS
            positions = torch.arange(count,dtype=torch.float64)*(FPS/hz)
            playback,_ = video_fields(source,positions)
            same = torch.equal(frames(playback)[::max(1,hz//FPS)],frames(rgb)[::max(1,FPS//hz)])
            record("query",hz,source,count,same)
            sampled = video(playback,count,hz)
            record("resample",hz,sampled,count,video_fields(sampled)[0]==playback)
        static = video(rgb[:RGB]*n,n)
        record("static",FPS,static,n,video_fields(static)[0]==rgb[:RGB]*n)


def one_atom(root,n):
    # An admissible coefficient description, constructed before any RGB rounding.
    info = Video(n,HEIGHT,WIDTH)
    parts = tuple(info.schedule(info.audio(())))
    empty, = analyze_file(b"","coefficients",sites=1).payload
    relations = [empty]*len(parts)
    section = next(i for i,p in enumerate(parts) if p[:2]==("M",0))
    size,pos,neg = parts[section][2]
    site = next(j for j in range(size) if info.address("M",0,j).endswith("channel 0 bin 2 real"))
    value = round(16*info.scale*sqrt(n*WIDTH*HEIGHT))
    relations[section], = analyze_file(pack("<Qq",site,value),"coefficients",
                                      sites=size,positive=pos,negative=neg).payload
    doc = Description("video",info.layout(),(),tuple(relations))
    io = doc.encode(trace=1)
    (root/"one-atom.u16").write_bytes(memoryview(io.tokens).cast("B"))
    received = decode_tokens(io.tokens)
    rgb,_ = video_fields(received)
    high,_ = video_fields(received,torch.arange(2*n,dtype=torch.float64)/2)
    regular,oversampled = frames(rgb),frames(high)
    print("address",info.address("M",0,site),"value",value,"scale",info.scale)
    print("IDs",*io.tokens,"span",io.events[0].start,io.events[0].stop)
    print("same description",doc==received,"total",io.position[0]-1,"body",cost(received)["body"])
    print("grid",n,2*n,"coincident",torch.equal(regular,oversampled[::2]))
    # Isolate the temporal real projection, before inverse Haar or pixel rounding.
    base = torch.zeros(1,1,info.lanes,dtype=torch.float64)
    delta = torch.zeros(1,1,size,dtype=torch.float64)
    delta[0,0,site] = value/info.scale
    signal = moving_rows(base,motion_spectrum(base,delta,n))
    anchor,residual = split_motion(signal)
    restored = moving_rows(anchor,motion_spectrum(anchor,residual,n))
    print("real trajectory only",int((residual*info.scale).round().count_nonzero()),
          "motion components after requantization","unrounded error",float((signal-restored).abs().max()))
    # Rendering is a separate map with a real projection and integer rounding.
    fitted = video(rgb,n)
    repro = fitted.encode()
    (root/"reanalyzed.u16").write_bytes(memoryview(repro.tokens).cast("B"))
    alt = decode_tokens(repro.tokens)
    interpolated = frames(video_fields(alt,torch.arange(2*n,dtype=torch.float64)/2)[0])
    print("reanalyzed",cost(fitted),"IDs",repro.position[0]-1,"same RGB",video_fields(alt)[0]==rgb)
    changed = (oversampled!=interpolated).view(2*n,-1,3).any(-1)
    print("different pixels at integer instants",int(changed[::2].sum()),
          "at intermediate instants",int(changed[1::2].sum()))
    with ExitStack() as stack:
        ledger = table(stack,root/"one-atom.tsv","halfStep seconds redAtOrigin reanalyzedRed changedPixels")
        samples = zip(oversampled[:,0].tolist(),interpolated[:,0].tolist(),changed.sum(1).tolist())
        ledger.writerows((i,i/(2*FPS),*data) for i,data in enumerate(samples))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("scene",type=int)
    cli.add_argument("root",type=Path)
    cli.add_argument("--atom",action="store_true")
    args = cli.parse_args()
    if args.atom:
        one_atom(args.root,72)
    else:
        poll(args.root,args.scene)
        partitions(args.root,args.scene)
