"""Compare physical file arrival, CCC production and a shifted training batch.

The service produces the entire tape. The observation selects a context
after sealing, never by deleting sites from a source or a section.
"""
from argparse import ArgumentParser
from csv import writer
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter_ns as now, process_time_ns
from typing import NamedTuple
import sys

from codec.sit_configuration_io import load_configuration
from src.data.header import CCC, ContextTape, FileInput, LeafTokenizer, analyze_file
from .ccc_ingress import arrivals, extents, loads, members, receive


class TrainingSlice(NamedTuple):
    start: int
    data: bytes
    tape: ContextTape
    wire: int
    controls: int
    motion: int
    motion_in_window: int


def acquire(item,view,motion):
    doc = analyze_file(view,item.kind,**item.options)
    return doc.select(families=("M",)) if motion else doc


def select(index,record,targets,seed):
    sections = record.header.sections
    tape = ContextTape.from_index(index,sections)
    start = 0 if seed is None else Random(seed).randrange(len(tape.ids)-targets)
    controls = motion = selected = 0
    for run in index.intervals:
        if run.section is None:
            controls += run.stop-run.first
        elif sections[run.section].family=="M":
            motion += run.stop-run.first
            selected += max(0,min(run.stop,start+targets+1)-max(run.first,start+1))
    return TrainingSlice(start,tape.window(start,targets),tape,record.position,controls,motion,selected)


def tranches(n,warm,size):
    yield 0,warm
    for first in range(warm,n,size):
        yield first,min(n,first+size)


def time_batch(pool,file,items,offset,shape,mode,motion):
    n = len(items)
    ids = range(n)
    regions = list(extents(items,2<<20))
    targets = shape["targets"]
    def seed(i):
        # One header-starting context per full batch. Spread the other
        # contexts through the complete document with a fixed public seed.
        return shape["window_seed"]+offset+i if i else None

    def gather(action,incoming=None):
        result = [None]*n
        if incoming is None:
            pool.consume(action,ids,result.__setitem__)
        else:
            pool.feed(action,incoming,result.__setitem__,pending=2*n)
        return result

    def produce(c,i):
        doc = acquire(items[i],views[i],motion)
        record = c.canonical(doc)
        return select(c.pack_indexed(record),record,targets,seed(i))

    phases = []
    cpu = process_time_ns()
    begin = now()
    if mode=="live":
        views = [None]*n
        incoming = arrivals(items,regions,loads(file,regions,6),views)
        examples = gather(produce,incoming)
        service = begin
    else:
        views = receive(file,items,regions,6)
        service = now()
        if mode=="split":
            parsed = gather(lambda c,i:acquire(items[i],views[i],motion))
            a = now()
            records = gather(lambda c,i:c.canonical(parsed[i]))
            b = now()
            tapes = gather(lambda c,i:c.pack_indexed(records[i]))
            d = now()
            examples = gather(lambda c,i:select(tapes[i],records[i],targets,seed(i)))
            phases = [a-service,b-a,d-b,now()-d]
        else:
            examples = gather(produce)
    joined = b"".join(x.data for x in examples)
    finish = now()
    process = process_time_ns()-cpu
    return (examples,joined,views,finish-begin,process,
            (service-begin if mode!="live" else "",finish-service,*(phases or [""]*4)))


def audit(c,item,view,s,motion):
    ids = s.tape.ids
    source = sha256(view).hexdigest()
    digest = sha256(CCC.ids32(ids)).hexdigest()
    if motion:
        # The baseline outside M is intentional. Compare the canonical
        # spelling of that projection and put its decoded M back into the
        # original acquisition before checking every source byte.
        doc = acquire(item,view,False)
        same = c.encode(doc.select(families=("M",)))==ids
        decoded = c.decode(ids)
        restored = doc._replace(payload=tuple(
            m if sect.family=="M" else x
            for sect,m,x in zip(doc.sections,decoded.payload,doc.payload,strict=True)))
        exact = restored.render()==view
    else:
        same = digest==item.tokens
        exact = c.detokenize(ids)==view
    return source,digest,int(source==item.source),int(same),int(exact)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("kind")
    cli.add_argument("source",type=Path)
    cli.add_argument("dictionary",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--receipts",type=Path)
    cli.add_argument("--motion",action="store_true")
    cli.add_argument("--lanes",type=int,required=True)
    cli.add_argument("--configuration",type=Path,default=Path("configs/ccc_batch.json"))
    cli.add_argument("--modes",nargs="+",choices=("split","staged","live"),default=("staged","live"))
    cli.add_argument("--repeat",type=int,default=3)
    args = cli.parse_args()
    shape = load_configuration(args.configuration).values["batch"]
    kind = "motion" if args.motion else args.kind
    start = now()
    items = list(members(args.folder,args.kind,args.receipts))
    manifest = now()-start
    with args.dictionary.open("rb") as f:
        codec = CCC(LeafTokenizer.load(f),workers=1,id_bytes=2)
    file = FileInput(str(args.source),128<<20)
    args.output.mkdir(exist_ok=True,parents=True)
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow("kind mode trial batch docs bytes cl3 ids controls motion targets wall_ns cpu_ns "
                    "load_ns serve_ns parse_ns canonical_ns spell_ns sample_ns sha256".split())
    with (args.output/f"{kind}.windows").open("wb") as dest, \
            (args.output/f"{kind}-samples.tsv").open("w") as log,codec.pool(args.lanes) as pool:
        rows = writer(log,delimiter="\t",lineterminator="\n")
        rows.writerow("file bytes cl3 ids controls motion start targets motion_targets scopes "
                       "window_sha256 source_sha256 tape_sha256 source same exact".split())
        for trial in range(args.repeat):
            modes = args.modes[trial%len(args.modes):]+args.modes[:trial%len(args.modes)]
            for mode in modes:
                windows = tranches(len(items),shape["warm_sources"],shape["contexts"])
                for batch,(a,b) in enumerate(windows,-1):
                    group = items[a:b]
                    examples,joined,views,wall,cpu,parts = time_batch(
                        pool,file,group,a,shape,mode,args.motion)
                    table.writerow((kind,mode,trial,batch,b-a,sum(x.size for x in group),
                        sum(s.wire for s in examples),sum(len(s.tape.ids) for s in examples),
                        sum(s.controls for s in examples),sum(s.motion for s in examples),
                        (b-a)*shape["targets"],wall,cpu,*parts,sha256(joined).hexdigest()))
                    if not trial and mode==modes[0]:
                        # Independent of every timing interval, preserve the
                        # shifted model inputs and compare the entire tape.
                        result = [None]*len(group)
                        pool.consume(lambda c,i:audit(c,group[i],views[i],examples[i],args.motion),
                                     range(b-a),result.__setitem__)
                        dest.write(joined)
                        for item,s,check in zip(group,examples,result,strict=True):
                            rows.writerow((item.file,item.size,s.wire,len(s.tape.ids),s.controls,
                                s.motion,s.start,shape["targets"],s.motion_in_window,len(s.tape.runs),
                                sha256(s.data).hexdigest(),*check))
                    del examples,views,joined
                sys.stdout.flush()
    print(f"{kind} manifest and declared spans with receipts {manifest} ns",file=sys.stderr)


if __name__=="__main__":
    main()
