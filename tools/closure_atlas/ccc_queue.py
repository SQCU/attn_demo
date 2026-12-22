"""One continuously replenished queue, from conventional source to IDs and back."""
from argparse import ArgumentParser
from csv import DictReader, writer
from math import ceil
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import perf_counter_ns as now, process_time_ns
from typing import NamedTuple

from src.data.header import CCC, LeafTokenizer
from .ccc_ingress import Stream, bind


class Delivery(NamedTuple):
    file: str
    physical: int
    ids: int
    width: int
    prefix: int
    enter: int
    start: int
    first: int
    tape: int
    done: int
    header_equal: int
    exact: int
    device: int
    gpu_bytes: int
    gpu_groups: int
    recuts: int
    gpu_pack_ns: int
    gpu_blocks: int
    ane_blocks: int
    direct_bytes: int

    def relative(self,zero):
        return self._replace(**{name:getattr(self,name)-zero
                                for name in ("enter","start","first","tape","done")})


def deliver(codec,item,kind,equal=None):
    if equal:
        item,data,enter = item
    path,options = item
    if equal is None:
        enter = now()
        data = path.read_bytes()
    def receive(part):
        nonlocal first,prefix
        first = now()
        prefix = part
    first = 0
    prefix = None
    start = now()
    ids = codec.tokenize(data,kind,on_header=receive,**options)
    tape = now()
    restored = codec.detokenize(ids)
    done = now()
    # Compare the actual buffers after handoff. No per-ID digest loop and
    # no retention of these three buffers by the progress or output logs.
    device = codec.device
    pack = device.packing if device else (0,0,0,0)
    blocks = device.last if device else {}
    return Delivery(path.name,len(data),len(ids),memoryview(ids).itemsize,len(prefix),
                    enter,start,first,tape,done,int(prefix==ids[:len(prefix)]),
                    int(equal(data,restored) if equal else restored==data),int(device is not None),*pack,
                    blocks.get("gpu_blocks",0),blocks.get("ane_blocks",0),blocks.get("direct_bytes",0))


def percentiles(values):
    ranked = sorted(values)
    return (ranked[ceil(p*len(ranked)/100)-1] for p in (50,95,99))


def milestones(items):
    size = 0
    for stamp,count in sorted(items):
        size += count
        if size>=1<<20:
            return stamp


def simultaneous(results):
    events = []
    for r in results:
        events.extend(((r.start,1,0),(r.tape,-1,1),(r.done,0,-1)))
    previous = active = reading = both = 0
    for stamp,da,db in sorted(events):
        if active and reading:
            both += stamp-previous
        active += da
        reading += db
        previous = stamp
    return both


def observe(pool,files,kind,stream=None,pending=0):
    def process(codec,path):
        return deliver(codec,path,kind,stream.equal if stream else None)
    if stream:
        stream.start(files)
    rows = [None]*len(files)
    cpu = process_time_ns()
    zero = now()
    if stream:
        pool.feed(process,stream.releases(files),rows.__setitem__,pending=pending)
    else:
        pool.consume(process,files,rows.__setitem__)
    wall = now()-zero
    cpu = process_time_ns()-cpu
    rows = [r.relative(zero) for r in rows]
    tape = [(r.first,r.prefix*r.width) for r in rows]
    tape.extend((r.tape,(r.ids-r.prefix)*r.width) for r in rows)
    physical = [(r.done,r.physical) for r in rows]
    totals = [sum(getattr(r,key) for r in rows) for key in (
        "physical","ids","header_equal","exact","device","gpu_bytes","gpu_groups",
        "recuts","gpu_pack_ns","gpu_blocks","ane_blocks")]
    latency = [value for a,b in (("enter","start"),("start","first"),("start","tape"),
                                 ("tape","done"),("start","done"),(None,"done")) for value in
               percentiles(getattr(r,b)-(getattr(r,a) if a else 0) for r in rows)]
    s = (*totals,rows[0].width,wall,cpu,min(r.first for r in rows),milestones(tape),
         min(r.done for r in rows),milestones(physical),max(r.done for r in rows),
         simultaneous(rows),getrusage(RUSAGE_SELF).ru_maxrss,*latency,sum(r.direct_bytes for r in rows))
    return s+(stream.summary(zero) if stream else ()),rows


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("corpus",type=Path)
    cli.add_argument("kind",choices=("wav","mpeg","jpeg","text","stack","llvm-bc","video"))
    cli.add_argument("trace",type=Path)
    cli.add_argument("--dictionary",type=Path)
    cli.add_argument("--library",type=Path)
    cli.add_argument("--ane",type=int,help="GPU expansion plus this many ANE rows, zero for GPU only")
    cli.add_argument("--plans",nargs="+",required=True,help="requests x workers @ AIR channels")
    cli.add_argument("--rotate",type=int,default=0)
    cli.add_argument("--repeat",type=int,default=1)
    cli.add_argument("--stream",type=Path,help="concatenated original files in manifest order")
    cli.add_argument("--extent",type=int,default=2,help="target size in MiB, whole files")
    cli.add_argument("--depth",type=int,default=6,help="concurrent extent requests")
    cli.add_argument("--reuse",type=int,default=128,help="idle Metal cache in MiB")
    cli.add_argument("--telemetry",type=Path,help="matching hardware observations from local Mesh")
    cli.add_argument("--id-bytes",type=int,choices=[2,4],help="storage per dictionary ID")
    args = cli.parse_args()
    if args.telemetry:
        from .ccc_traffic import Traffic
        counters = Traffic(args.telemetry)
    with (args.corpus/"sources.tsv").open() as f:
        source = list(DictReader(f,delimiter="\t"))
    paths = [bind(args.corpus,r) for r in source]
    stream = Stream(args.stream,source,args.extent<<20,args.depth,args.reuse<<20) if args.stream else None
    fields = "extents allocated reused idle_bytes read_wait_ns last_arrival_ns moved".split() if stream else []
    distinct = len(set(r["source_sha256"] for r in source))
    minimum = min(int(r["physical_bytes"]) for r in source)
    leaf = LeafTokenizer()
    if args.dictionary:
        with args.dictionary.open("rb") as f:
            leaf = LeafTokenizer.load(f)
    sink = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    sink.writerow(("kind method plan expand trial docs distinct min_bytes physical ids headers exact "
                   "device_jobs gpu_bytes gpu_groups recuts gpu_pack_ns gpu_blocks ane_blocks width "
                   "wall_ns cpu_ns first_ns tape_mib_ns first_done_ns done_mib_ns last_done_ns "
                   "overlap_ns peak_bytes").split()+
                  [f"{field}_p{p}_ns" for field in ("file","header","forward","inverse","round","queue")
                   for p in (50,95,99)]+["direct_bytes"]+fields)
    with args.trace.open("w") as f:
        trace = writer(f,delimiter="\t",lineterminator="\n")
        trace.writerow(("kind","method","plan","expand","trial",*Delivery._fields))
        for plan in args.plans:
            concurrency,_,slots = plan.partition("@")
            requests,workers = map(int,concurrency.split("x"))
            devices = int(slots or 0)
            codec = CCC(leaf,workers=workers,id_bytes=args.id_bytes)
            expand = "cpu"
            if devices:
                codec.prepare_mesh(args.library.read_bytes(),ane_rows=args.ane,pack=True)
                if args.ane is not None:
                    expand = f"gpu+{args.ane}"
            with codec.pool(requests,device_requests=devices) as pool:
                # Bring up the real parser, transform, channels and inverse.
                # Warm work contributes no samples or counts to the clock.
                group = paths[:2*requests]
                def warm(c,item):
                    deliver(c,item,args.kind,stream.equal if stream else None)
                if stream:
                    stream.start(group)
                    pool.feed(warm,stream.releases(group),lambda i,r:None,pending=2*requests)
                else:
                    pool.consume(warm,group,lambda i,r:None)
                for trial in range(args.repeat):
                    pos = (args.rotate+trial*257)%len(paths)
                    key = (args.kind,leaf.method,plan,expand,trial)
                    if args.telemetry:
                        counters.begin()
                    values,rows = observe(pool,paths[pos:]+paths[:pos],args.kind,stream,2*requests)
                    if args.telemetry:
                        counters.finish(key,values[12])
                    trace.writerows((*key,*r) for r in rows)
                    f.flush()
                    sink.writerow((*key,len(rows),distinct,minimum,*values))
                    sys.stdout.flush()


if __name__=="__main__":
    main()
