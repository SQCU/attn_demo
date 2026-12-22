"""Publish small address traces while receiving files cut by the writer.

The two endpoint samples of each occupied section are bounded independently of
the number of coefficients. The receiver never gets a future ID or a source
description. Compare the same addresses in different enclosing documents.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from src.data.header import (Beam, ReleaseReader, ReleaseWriter, restrict_file,
                             analyze_file, decode_tokens, engram_keys, file_prefix, file_reader)
from src.data.live_guest.score import Score, av
from src.data.live_guest.history import FRAME, STATE, capture
from tools.enclosure_walk import example
from .neighborhoods import table
from .subjects import WIDTH, HEIGHT, HZ, RGB, PCM


def describe(key):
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
        ports = table(stack,dest/"ports.tsv","name cut bytes sections knownPaths pendingValues sealed")
        common = table(stack,dest/"paired.tsv",
            "from to family shared identicalValueKey identicalEnclosureKey identicalSerialKey "
            "identicalMixedKey samePosition")
        for name,doc,raw in operands(root):
            writer = doc.encode(trace=1,trace_last=True)
            reader = file_reader(trace=1,trace_last=True)
            keys = {}
            before = 0
            plan = doc.plan
            wire = memoryview(writer.wire)
            for cut in writer.cuts:
                reader.read(wire[before:cut.octets])
                before = cut.octets
                for event,key in engram_keys(reader,drain=True):
                    point = key.point
                    keys[point] = (event,key)
                    fields = " ".join(f"{k} {v}" for k,v in point.coordinates)
                    trace.writerow((name,point.family,plan.sections[event.section].depth,event.section,
                                    event.site,event.start,event.stop,fields,point.component,
                                    point.channel,describe(key),key.serial,*key.enclosure,key.mixed))
                if doc.kind in ("in01","ex01"):
                    v = file_prefix(reader)
                    known = sum(stop-first for j in range(reader.known_sections)
                                for first,stop in reader.runs(j))
                    ports.writerow((name,cut.kind,before,len(v.visible),known,
                                    known-sum(map(len,v.visible)),v.sealed))
            samples[name] = keys
            reference = {k.point:(e,k) for e,k in engram_keys(writer)}
            received = reader.complete()
            ids = reader.wire
            output = received.render()
            if name=="history":
                register = output[-STATE.size:]
            if name=="register":
                print("last register",STATE.unpack(register),STATE.unpack(output[-STATE.size:]))
            if len(wire)<65536:
                (dest/(name+".wire")).write_bytes(wire)
            occupied = sum(map(len,doc.payload))
            motion = (sum(len(r) for s,r in zip(plan.sections,doc.payload,strict=True)
                          if s.family=="M"))
            files.writerow((name,doc.kind,len(raw) if raw is not None else "projection",len(ids),
                            len(wire),occupied,motion,len(writer.cuts),len(reference),
                            sum(keys.get(p)==v for p,v in reference.items()),received==doc==decode_tokens(ids),
                            ids==writer.wire,"projection" if raw is None else raw==output,sha256(output).hexdigest()))
            print(name,len(keys),len(reference),keys==reference,flush=True)
            del writer,reader,wire,output,ids,received
        for a,b,family in (("implicit","shuffled","P"),("image","one","I"),("image","held","I"),
                           ("pcm","movie","A"),("movie","sound","A"),("movie","motion","M")):
            x,y = samples[a],samples[b]
            pairs = [(x[p],y[p]) for p in x.keys() & y.keys() if p.family==family]
            counts = [sum(getattr(i,k)==getattr(j,k) for (_,i),(_,j) in pairs)
                      for k in ("semantic","enclosure","serial","mixed")]
            common.writerow((a,b,family,len(pairs),*counts,sum(i.stop==j.stop for (i,_),(j,_) in pairs)))


def read_keys(source,width,sample):
    """Compare each online suffix to a slice of the actual byte stream."""
    stream = ReleaseReader(trace=1 if sample else None,trace_last=sample)
    signature = sha256()
    cursor = stream.current
    base = count = released = partial = checks = different = wrong = 0
    peak = 0
    for pos in range(0,len(source),width):
        batch = 0
        pieces = stream.read(source[pos:pos+width])
        while True:
            doc = next(pieces,None)
            for event,key in engram_keys(cursor,drain=True):
                end = base+event.stop
                wrong += tuple(source[end-3:end])!=key.serial
                signature.update(repr((released,end,key)).encode())
                batch += 1
            stop = base+cursor.position
            checks += 1
            different += cursor.serial!=tuple(source[max(0,stop-3):stop])
            partial += bool(cursor.partial_integer)
            if doc is None:
                break
            base = stop
            released += 1
            cursor = stream.current
        count += batch
        peak = max(batch,peak)
    return (width,released,checks,partial,different,count,wrong,peak,stream.closed,
            signature.hexdigest())


def streams(root,dest,mixed):
    """Measure single-byte journal arrivals and a heterogeneous publication."""
    dest.mkdir(exist_ok=True)
    if mixed:
        publisher = ReleaseWriter()
        with (dest/"mixed.wire").open("wb") as raw:
            for _,doc,_ in operands(root):
                raw.write(publisher.publish(doc).wire)
            raw.write(publisher.finish().wire)
        root = dest
    with ExitStack() as stack:
        ledger = table(stack,dest/"live.tsv",
                       "schedule chunk releases positions unfinishedIntegers wrongSuffix "
                       "events wrongSerial maxEventsPerChunk closed keySHA256")
        for mode in (("mixed",) if mixed else ("aot","low","high")):
            wire = memoryview((root/(mode+".wire")).read_bytes())
            for width in ((65521,65537) if mixed else (1,31)):
                ledger.writerow((mode,*read_keys(wire,width,mixed)))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--stream",choices=("journals","mixed"),help="compare live key reads across transports")
    args = p.parse_args()
    if args.stream:
        streams(args.source,args.dest,args.stream=="mixed")
    else:
        measure(args.source,args.dest)
