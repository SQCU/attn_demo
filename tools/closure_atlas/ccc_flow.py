"""Attribute complete CCC queue service to public operations on CPython 3.12+.

Each observation covers the whole manifest. The event hooks only observe
the actual reader, adapter and spelling calls. Timing runs use ccc_queue
without these hooks. In receipt mode no hooks or clocks are installed.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import as_completed
from csv import DictReader, writer
from hashlib import sha256
from pathlib import Path
from threading import local
from time import perf_counter_ns, process_time_ns, thread_time_ns
import sys

from src.data.header import CCC, Description, LeafTokenizer, Transfer, analyze_file, file_reader
from .ccc_queue import deliver
from .ccc_ingress import bind, Stream


def install(stream=None):
    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    monitor.use_tool_id(tool, "ccc-flow")
    reader = type(file_reader())
    names = {
        CCC.tokenize:"forward", analyze_file:"analyze", Transfer.from_sparse:"gather",
        CCC._pack_from:"spell", CCC.detokenize:"inverse", CCC.expand:"expand",
        CCC._verify:"verify", Description.render:"render", Transfer.to_sparse:"scatter",
        reader.take:"read", reader.complete:"export", reader._body:"body",
        reader._envelope:"declaration",
    }
    methods = {method.__code__:label for method,label in names.items()}
    active = local()
    def change(push,code):
        if not getattr(active,"enabled",False):
            return
        wall,cpu = perf_counter_ns(),thread_time_ns()
        stack = active.stack
        if stack:
            label = stack[-1]
            active.totals[label] += wall-active.wall
            active.totals[label+"_cpu"] += cpu-active.cpu
        if push:
            label = methods[code]
            stack.append(label)
        else:
            stack.pop()
        active.wall,active.cpu = wall,cpu
    def enter(code,pos):
        change(True,code)
    def leave(code,pos,result):
        change(False,code)
    events = monitor.events
    start = events.PY_START | events.PY_RESUME
    stop = events.PY_RETURN | events.PY_YIELD
    for event in (events.PY_START,events.PY_RESUME):
        monitor.register_callback(tool,event,enter)
    for event in (events.PY_RETURN,events.PY_YIELD):
        monitor.register_callback(tool,event,leave)
    for code in methods:
        monitor.set_local_events(tool,code,start|stop)
    def measure(channel,path):
        active.totals = Counter()
        active.stack = []
        active.enabled = True
        try:
            row = deliver(channel,path,source_kind,stream.equal if stream else None)
        finally:
            active.enabled = False
        device = channel.device
        counters = device.last if device else {}
        if device:
            active.previous = getattr(active,"previous",Counter())
            current = Counter(device.packets)
            counters.update(current-active.previous)
            active.previous = current
        return row,active.totals,counters
    def observe(pool,files,kind,pending):
        nonlocal source_kind
        source_kind = kind
        results = [None]*len(files)
        if stream:
            stream.start(files)
        cpu = process_time_ns()
        zero = perf_counter_ns()
        if stream:
            pool.feed(measure,stream.releases(files),results.__setitem__,pending=pending)
        else:
            pool.consume(measure,files,results.__setitem__)
        wall = perf_counter_ns()-zero
        cpu = process_time_ns()-cpu
        phases,hardware = Counter(),Counter()
        for _,times,counters in results:
            phases.update(times)
            hardware.update(counters)
        rows = [r for r,_,_ in results]
        totals = {k:sum(getattr(r,k) for r in rows) for k in (
            "physical","ids","header_equal","exact","device","gpu_bytes",
            "gpu_groups","recuts","gpu_pack_ns","gpu_blocks","ane_blocks")}
        totals.update(wall_ns=wall,cpu_ns=cpu,service_ns=sum(r.done-r.start for r in rows))
        for k in ("commands","index_ns","cpu_ns","join_ns","gpu_ns","ane_ns","overlap_ns",
                  "project_ns","project_occupied"):
            totals["device_"+k] = hardware[k]
        # Cumulative rebindings and packet issues include channel warmup.
        for k in ("pack","expand","project","pack_bind","expand_bind","project_bind"):
            totals["lifetime_"+k] = hardware[k]
        for k in methods.values():
            totals[k+"_wall_ns"] = phases[k]
            totals[k+"_cpu_ns"] = phases[k+"_cpu"]
        return totals
    source_kind = None
    return observe


def receipts(pool,paths,kind,output):
    def record(codec,item):
        path,options = item
        raw = path.read_bytes()
        early = []
        ids = codec.tokenize(raw,kind,on_header=early.append,**options)
        recovered = codec.detokenize(ids)
        digest = sha256(CCC.ids32(ids) if ids.itemsize==2 else ids).hexdigest()
        return (path.name,len(raw),sha256(raw).hexdigest(),len(early[0]),len(ids),
                digest,int(early[0]==ids[:len(early[0])]),int(recovered==raw))
    rows = [None]*len(paths)
    pool.consume(record,paths,rows.__setitem__)
    output.writerow(("file","physical","source_sha256","prefix","ids","id_sha256","headers","exact"))
    output.writerows(rows)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("corpus",type=Path)
    cli.add_argument("kind")
    cli.add_argument("dictionary",type=Path)
    cli.add_argument("--library",type=Path)
    cli.add_argument("--plans",nargs="+",required=True)
    cli.add_argument("--receipts",action="store_true",help="one placement, untimed")
    cli.add_argument("--automaton",type=Path,help="record the complete word quotient before the queue")
    cli.add_argument("--stream",type=Path,help="acquire through the same Metal queue as ccc_queue")
    cli.add_argument("--host-expand",action="store_true")
    cli.add_argument("--id-bytes",type=int,choices=[2,4],help="storage per dictionary ID")
    args = cli.parse_args()
    with (args.corpus/"sources.tsv").open() as f:
        manifest = list(DictReader(f,delimiter="\t"))
    files = [bind(args.corpus,r) for r in manifest]
    stream = Stream(args.stream,manifest,2<<20,6,128<<20) if args.stream and not args.receipts else None
    with args.dictionary.open("rb") as f:
        leaf = LeafTokenizer.load(f)
    if args.automaton:
        with args.automaton.open("w") as out:
            audit = writer(out,delimiter="\t",lineterminator="\n")
            audit.writerow("states classes rounds bytes edges legal mismatches".split())
            audit.writerow((*leaf._engine.compile_check(),*leaf._engine.check_agreement()))
    output = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    first = True
    for plan in args.plans:
        layout,_,devices = plan.partition("@")
        requests,workers = map(int,layout.split("x"))
        codec = CCC(leaf,workers=workers,id_bytes=args.id_bytes)
        if devices:
            codec.prepare_mesh(args.library.read_bytes(),ane_rows=None if args.host_expand else 256,pack=True)
        with codec.pool(requests,device_requests=int(devices or 0)) as pool:
            if args.receipts:
                receipts(pool,files,args.kind,output)
                return
            warm = files[:2*requests]
            if stream:
                stream.start(warm)
                pool.feed(lambda c,item:deliver(c,item,args.kind,stream.equal),
                          stream.releases(warm),lambda i,r:None,pending=2*requests)
            else:
                for task in as_completed([pool.submit(deliver,p,args.kind) for p in warm]):
                    task.result()
            if first:
                observe = install(stream)
            totals = observe(pool,files,args.kind,2*requests)
            totals.update(id_bytes=codec.id_bytes,input="metal" if stream else "file",
                          expansion="host" if args.host_expand or not devices else "gpu+256")
            if first:
                output.writerow(("kind","plan","docs",*totals))
            output.writerow((args.kind,plan,len(files),*totals.values()))
            sys.stdout.flush()
            first = False


if __name__=="__main__":
    main()
