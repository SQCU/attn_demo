"""Publish small address traces while receiving files cut by the writer.

The two endpoint samples of each occupied section are bounded independently of
the number of coefficients. The receiver never gets a future ID or a source
description. Compare the same addresses in different enclosing documents.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from src.data.header import Beam, restrict_file, analyze_file, decode_tokens, engram_keys, file_prefix, file_reader
from src.data.live_guest.score import Score, av
from tools.enclosure_history import FRAME, STATE, capture
from tools.enclosure_walk import example
from .neighborhoods import table
from .subjects import WIDTH, HEIGHT, HZ, RGB, PCM


def describe(key):
    p = key.point
    if p.component=="instruction":
        return key.semantic[-1].describe()
    return str(key.semantic[-1])


def operands(root):
    n = 13
    with (root/"input.rgb").open("rb") as f:
        rgb = f.read(n*RGB)
    with (root/"input.s16").open("rb") as f:
        pcm = f.read(n*PCM)
    viewport = dict(width=WIDTH,height=HEIGHT)
    sound = dict(channels=2,bits=16,rate=HZ)
    guest = example()
    score = Score(av.Guest(1,0,2,1),n,((0,0,1),(5,2,-1),(12,0,1)))
    stride = FRAME.size*len(guest.rows)+STATE.size
    snapshots = capture("in01",guest.implicit(),guest.ticks*stride)
    for title,kind,data,options in (
        ("implicit","in01",guest.implicit(),{}),
        ("shuffled","ex01",guest.explicit(),{}),
        ("timed","pc01",score.code(),{}),
        ("history","stack",snapshots,dict(stride=stride)),
        ("interrupted","stack",snapshots[:-7],dict(stride=stride)),
        ("image","image",rgb[:RGB],viewport),
        ("one","video",rgb[:RGB],viewport),
        ("held","video",rgb[:RGB]*n,viewport),
        ("jpeg","jpeg",(root/"input.jpg").read_bytes(),{}),
        ("pcm","pcm",memoryview(pcm),sound),
        ("wave","wav",(root/"full.wav").read_bytes(),{}),
    ):
        yield title,analyze_file(data,kind,**options),data
    trace = analyze_file(snapshots,"stack",stride=stride)
    last = tuple((guest.ticks-1,stride-i-1) for i in range(STATE.size))
    yield "register",restrict_file(trace,Beam(snapshots=last)),None
    movie = analyze_file(memoryview(rgb+pcm),"video",frames=n,**viewport,**sound)
    yield "movie",movie,rgb+pcm
    yield "motion",movie.select(families=("M",)),None
    yield "sound",movie.select(families=("A",)),None


def measure(root,dest):
    dest.mkdir(exist_ok=True)
    samples = {}
    with ExitStack() as stack:
        files = table(stack,dest/"operands.tsv",
            "name format sourceBytes digits bytes occupied motion cuts prefixKeys stableKeys "
            "roundTrip sameIDs sameSource outputSHA256")
        trace = table(stack,dest/"observed.tsv",
            "name family stage section site start end address component lane value serial parent role last mixed")
        ports = table(stack,dest/"ports.tsv","name cut bytes ids visible pending sealed")
        common = table(stack,dest/"paired.tsv",
            "from to family shared identicalValueKey identicalEnclosureKey identicalSerialKey "
            "identicalMixedKey samePosition")
        for name,doc,raw in operands(root):
            writer = doc.encode(trace=1,trace_last=True)
            reader = file_reader(trace=1,trace_last=True)
            keys = {}
            before = since = 0
            plan = doc.plan
            wire = memoryview(writer.wire)
            for cut in writer.cuts:
                reader.read(wire[before:cut.octets])
                before = cut.octets
                for event,key in engram_keys(reader,since=since):
                    point = key.point
                    keys[point] = (event,key)
                    fields = " ".join(f"{k} {v}" for k,v in point.coordinates)
                    trace.writerow((name,point.family,plan.sections[event.section].depth,event.section,
                                    event.site,event.start,event.stop,fields,point.component,
                                    point.channel,describe(key),key.serial,*key.enclosure,key.mixed))
                since = reader.position[0]
                if isinstance(doc.payload,dict):
                    v = file_prefix(reader)
                    ports.writerow((name,cut.kind,before,since,len(v.visible),v.pending_ports(),v.sealed))
            samples[name] = keys
            reference = {k.point:(e,k) for e,k in engram_keys(writer)}
            received = reader.complete()
            ids = reader.tokens
            output = received.render()
            if name=="history":
                register = output[-STATE.size:]
            if name=="register":
                print("last register",STATE.unpack(register),STATE.unpack(output[-STATE.size:]))
            if len(wire)<65536:
                (dest/(name+".wire")).write_bytes(wire)
                (dest/(name+".u16")).write_bytes(memoryview(ids).cast("B"))
            occupied = len(doc.payload) if isinstance(doc.payload,dict) else sum(map(len,doc.payload))
            motion = (sum(len(r) for s,r in zip(plan.sections,doc.payload,strict=True)
                          if s.family=="M") if isinstance(doc.payload,tuple) else 0)
            files.writerow((name,doc.kind,len(raw) if raw is not None else "projection",len(ids)-1,
                            len(wire),occupied,motion,len(writer.cuts),len(reference),
                            sum(keys.get(p)==v for p,v in reference.items()),received==doc==decode_tokens(ids),
                            ids==writer.tokens,"projection" if raw is None else raw==output,sha256(output).hexdigest()))
            print(name,len(keys),len(reference),keys==reference,flush=True)
            del writer,reader,wire,output,ids,received
        for a,b,family in (("implicit","shuffled","P"),("image","one","I"),("image","held","I"),
                           ("pcm","movie","A"),("movie","sound","A"),("movie","motion","M")):
            x,y = samples[a],samples[b]
            pairs = [(x[p],y[p]) for p in x.keys() & y.keys() if p.family==family]
            counts = [sum(getattr(i,k)==getattr(j,k) for (_,i),(_,j) in pairs)
                      for k in ("semantic","enclosure","serial","mixed")]
            common.writerow((a,b,family,len(pairs),*counts,sum(i.stop==j.stop for (i,_),(j,_) in pairs)))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    args = p.parse_args()
    measure(args.source,args.dest)
