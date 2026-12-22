"""Independent publications, from first visible declaration to ordinary file bytes."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from csv import writer
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from socket import gethostname
from statistics import median
import sys
from threading import local
from time import perf_counter_ns as now, process_time_ns
from typing import NamedTuple

from src.data.header import CCC, LeafTokenizer, analyze_file
from .ccc_report import digest


class Publication(NamedTuple):
    source: bytes
    kind: str
    record: object
    ids: memoryview


def items(atlas, kind, count, rotate=0):
    names = {"mpeg":("a.mpg","b.mpg","full.mpg"),
             "jpeg":("input.jpg","a.jpg","b.jpg"),"wav":("full.wav","a.wav","b.wav")}
    return [atlas/f"{1+(j+rotate)%10:02}"/name for name in names[kind] for j in range(10)][:count]


def ready(codec, kind, path):
    data = path.read_bytes()
    record = analyze_file(data,kind).encode()
    return Publication(data,kind,record,codec.pack(record))


def recover(codec, item, physical):
    """Compare the complete early handoff, joined IDs and ordinary source bytes."""
    fragments = []
    if physical:
        codec.tokenize_into(item.source,item.kind,fragments.append)
    else:
        codec.pack_into(item.record,fragments.append)
    ids = b"".join(fragments)
    packed = codec.device.packing if codec.device else (0,0,0,0)
    original = codec.detokenize(memoryview(ids).cast("I"))
    blocks = codec.device.last if codec.device else {}
    return (digest(item.source),digest(original),digest(item.ids),digest(ids),
            len(fragments[0]),len(fragments[0])==item.record.header_end and
            fragments[0]==item.ids[:item.record.header_end],*packed,
            blocks.get("gpu_blocks",0),blocks.get("ane_blocks",0))


def run(codec,item,stage):
    # Each request publishes its answers immediately. The queue retains timings,
    # never an ever-growing list of inverse relations or token buffers.
    begin = now()
    first = 0
    def send(fragment):
        nonlocal first
        if not first:
            first = now()
    match stage:
        case "pack":
            codec.pack_into(item.record,send)
        case "tokenize":
            codec.tokenize_into(item.source,item.kind,send)
        case "expand":
            result = codec.expand(item.ids)
        case "unpack":
            result = codec.unpack(item.ids)
        case "detokenize":
            result = codec.detokenize(item.ids)
    stop = now()
    return begin,first or stop,stop,int(codec.device is not None)


def observe(pool,stream,stage):
    cpu = process_time_ns()
    start = now()
    # Submission is independent of consumption. A slow item can never hold
    # back the next worker or a finished result from another request.
    tasks = [pool.submit(stage,item) for item in stream]
    stamps = [task.result() for task in tasks]
    cost = process_time_ns()-cpu
    end = now()
    begin,first,stop,routes = zip(*stamps)
    return (end-start,cost,min(first)-start,min(stop)-start,max(stop)-start,
            int(median(f-b for f,b in zip(first,begin))),
            int(median(s-b for s,b in zip(stop,begin))),
            ",".join(str(b-start) for b in begin),
            ",".join(str(f-start) for f in first),
            ",".join(str(t-start) for t in stop),"".join(map(str,routes)))


def sweep(out,args,channels,stream,profile,ready_ns):
    slots = local()
    available = iter(channels)
    def acquire():
        slots.codec = next(available)

    def recover_one(item):
        return recover(slots.codec,item,"tokenize" in args.stages)

    with ThreadPoolExecutor(max_workers=len(channels),initializer=acquire) as pool:
        capture = tuple(pool.map(recover_one,stream))
        for name in args.stages:
            def visit(item,stage=name):
                return run(slots.codec,item,stage)
            observe(pool,stream,visit)
            for count in args.sizes or (len(stream),):
                evidence = capture[:count]
                workload = stream[:count]*args.passes
                def batch(column):
                    return digest("".join(x[column] for x in evidence).encode())
                facts = (gethostname(),args.kind,profile,len(channels),channels[0].workers,
                         len(set(x[0] for x in evidence)),len(evidence),args.passes,
                         *(sum(f(i) for i in workload) for f in
                           (lambda x:len(x.source),lambda x:x.record.position,lambda x:len(x.ids))),
                         ready_ns,*(batch(j) for j in range(4)),sum(not x[5] for x in evidence),
                         sum(x[4] for x in evidence)*args.passes)
                work = tuple(sum(x[j] for x in evidence) for j in range(6,12))
                for i in range(args.repeat):
                    view = observe(pool,workload,visit)
                    out.writerow((*facts,name,i,*view,getrusage(RUSAGE_SELF).ru_maxrss,*work))
                    sys.stdout.flush()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("kind",choices=("jpeg","mpeg","wav"))
    cli.add_argument("--limit",type=int,default=10)
    cli.add_argument("--rotate",type=int,default=0,help="cycle through the ten scenes within each variant")
    cli.add_argument("--sizes",nargs="+",type=int,help="expose only the first n items to the queue")
    cli.add_argument("--lanes",nargs="+",default=("1x12","4x3","6x2","12x1"),
                     help="requests x inner workers, optional @number of AIR channels")
    cli.add_argument("--stages",nargs="+",choices=("pack","tokenize","expand","unpack","detokenize"),
                     default=("pack","expand","unpack","tokenize","detokenize"))
    cli.add_argument("--passes",type=int,default=1)
    cli.add_argument("--repeat",type=int,default=5)
    cli.add_argument("--library",type=Path)
    cli.add_argument("--ane",type=int,default=0)
    args = cli.parse_args()
    with (args.atlas/"ccc/pathpiece.ccv").open("rb") as f:
        leaf = LeafTokenizer.load(f)
    paths = items(args.atlas,args.kind,args.limit,args.rotate)
    cpu = CCC(leaf,workers=1)
    with ThreadPoolExecutor(max_workers=min(len(paths),8)) as pool:
        stream = tuple(pool.map(lambda p:ready(cpu,args.kind,p),paths))
    out = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    out.writerow(("node kind plan requests workers distinct files passes source_bytes wire_bytes ids "
                  "prepare_ns source_sha256 inverse_sha256 id_sha256 joined_sha256 header_changes "
                  "header_ids stage trial wall_ns cpu_ns first_ns first_done_ns last_done_ns "
                  "service_first_ns service_done_ns starts fragments completions routes peak_bytes "
                  "capture_pack_bytes capture_groups capture_recuts capture_gpu_ns "
                  "capture_gpu_blocks capture_ane_blocks").split())
    for setting in args.lanes:
        lanes,sep,slots = setting.partition("@")
        requests, workers = map(int,lanes.split("x"))
        use = int(slots) if sep else requests if args.library else 0
        if not 0<=use<=requests:
            cli.error("requested more GPU channels than simultaneous requests")
        start = now()
        channels = []
        plan = "cpu"
        if use:
            codec = CCC(leaf,workers=workers)
            codec.prepare_mesh(args.library.read_bytes(),ane_rows=args.ane,pack=True)
            channels.append(codec)
            channels.extend(codec.channel() for _ in range(use-1))
            plan = f"air{use}+{args.ane}"
        channels.extend(CCC(leaf,workers=workers) for _ in range(requests-use))
        sweep(out,args,channels,stream,plan,now()-start)


if __name__=="__main__":
    main()
