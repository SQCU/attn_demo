"""Measure release acquisition, canonical bytes, ID production and replay.

The manifest addresses original file bytes, packed consecutively by
default. Sparse selections can jump forwards and backwards in the file.
Only the producer uses physical offsets. Inverse calls receive just IDs.
"""
from argparse import ArgumentParser
from csv import writer
from hashlib import sha256
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter_ns as now, process_time_ns
import sys

from src.data.header import CCC, FileInput, LeafTokenizer, analyze_file
from .ccc_ingress import arrivals, extents, loads, members, receive, windows


phase_fields = "phase batches docs bytes ids wall_ns cpu_ns first_ns first_done_ns peak_bytes faults".split()


def receipt_fields(delivery=False):
    fields = "file bytes ids source_sha256 tape_sha256 header source tape restored".split()
    if delivery:
        fields += "start_ns prefix_ns offered_ns offered_ids prefix_equal count_equal".split()
    return fields+["id_bytes","physical_tape_sha256"]


class Tally:
    def __init__(self):
        self.ns = self.cpu = self.docs = self.source = self.ids = 0
        self.batches = 0
        self.first = self.complete = 0

    def run(self,pool,op,items,begin,end,arrivals=None,*,offer=None,pending=0):
        saved = [None]*(end-begin)
        def done(j,result):
            if not self.complete:
                self.complete = self.ns+now()-start
            saved[j] = result if offer is None else offer(j,result)
        cpu = process_time_ns()
        self.began = start = now()
        if arrivals is None:
            pool.consume(op,range(begin,end),done)
        else:
            pool.feed(op,arrivals,done,pending=pending)
        self.ns += now()-start
        self.cpu += process_time_ns()-cpu
        self.docs += end-begin
        self.source += sum(x.size for x in items[begin:end])
        self.batches += 1
        return saved

    def report(self,table,key,name):
        usage = getrusage(RUSAGE_SELF)
        table.writerow((*key,name,self.batches,self.docs,self.source,self.ids,self.ns,self.cpu,
                        self.first,self.complete,usage.ru_maxrss,usage.ru_majflt))


def observe(pool,views,items,key,budget,split,table,receipts,source=None,delivery=0):
    totals = {}
    headers = [None]*len(items)
    prefix = [0]*len(items)
    started = [0]*len(items) if delivery else None

    def stage(name,op,incoming=None):
        score = totals.setdefault(name,Tally())
        return score.run(pool,op,items,a,b,incoming)

    def production(codec,i):
        def early(fragment):
            prefix[i] = now()
            headers[i] = fragment
        if started is not None:
            started[i] = now()
        return codec.tokenize(views[i],items[i].kind,on_header=early,**items[i].options)

    def handoff(i,ids):
        # This is an uninterrupted run with a bounded consumer. Its tape
        # is released here. Record exactly which facts the sink observed.
        done = now()
        head = headers[i]
        if source:
            views[i] = None
        return (started[i]-flow.began,prefix[i]-flow.began,done-flow.began,len(ids),
                int(ids[:len(head)]==head))

    def supply(a,b):
        if source:
            file,extent,depth = source
            regions = list(extents(items[a:b],extent))
            return arrivals(items,regions,loads(file,regions,depth),views,a)

    if delivery:
        # The first pass does not use the reference counts to make a
        # schedule. The independent replay below retains complete tapes
        # and verifies their digests and the physical inverse after timing.
        flow = totals["delivery"] = Tally()
        incoming = supply(0,len(items))
        offered = flow.run(pool,production,items,0,len(items),incoming,
                           offer=handoff,pending=delivery)
        flow.first = min(prefix)-flow.began
        flow.ids = sum(row[3] for row in offered)
        started = None

    def verify(codec,i):
        ids = tapes[i-a]
        head = headers[i]
        h = "" if split else int(ids[:len(head)]==head)
        source = sha256(views[i]).hexdigest()
        physical = sha256(ids).hexdigest()
        digest = sha256(CCC.ids32(ids)).hexdigest() if ids.itemsize==2 else physical
        row = (items[i].file,len(views[i]),len(ids),source,digest,
               h,int(source==items[i].source),int(digest==items[i].tokens),
               int(sha256(restored[i-a]).hexdigest()==source))
        if delivery:
            row = (*row,*offered[i],int(offered[i][3]==len(ids)))
        return (*row,ids.itemsize,physical)

    forward = "spell" if split else "stream" if source else "forward"
    for a,b in windows(items,budget):
        if split:
            parsed = stage("parse",lambda c,i:analyze_file(views[i],items[i].kind,**items[i].options))
            sealed = stage("canonical",lambda c,i:c.canonical(parsed[i-a]))
            del parsed
            tapes = stage(forward,lambda c,i:c.pack(sealed[i-a]))
            del sealed
        else:
            incoming = supply(a,b)
            tapes = stage(forward,production,incoming)
            timing = totals[forward]
            if not timing.first:
                timing.first = min(prefix[a:b])-timing.began
        restored = stage("inverse",lambda c,i:c.detokenize(tapes[i-a]))
        # Digests, full byte checks and output serialization are outside
        # every rate clock. Keep the actual tapes until inverse completes.
        batch = [None]*(b-a)
        pool.consume(verify,range(a,b),batch.__setitem__)
        receipts.writerows((*key,*r) for r in batch)
        n = sum(map(len,tapes))
        totals[forward].ids += n
        totals["inverse"].ids += n
        del tapes,restored
        if source:
            views[a:b] = [None]*(b-a)
    for name,t in totals.items():
        t.report(table,key,name)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("kind")
    cli.add_argument("source",type=Path)
    cli.add_argument("tapes",type=Path)
    cli.add_argument("dictionary",type=Path)
    cli.add_argument("receipts",type=Path)
    cli.add_argument("--library",type=Path)
    cli.add_argument("--plans",nargs="+",default=["12x1@12"])
    cli.add_argument("--ane",type=int)
    cli.add_argument("--repeat",type=int,default=1)
    cli.add_argument("--delivery",action="store_true",
                     help="also time continuous handoff and release before independent tape replay")
    timing = cli.add_mutually_exclusive_group()
    timing.add_argument("--split",action="store_true")
    timing.add_argument("--overlap",action="store_true")
    cli.add_argument("--extent",type=int,help="target I/O MiB, 2 with overlap and 8 for resident input")
    cli.add_argument("--depth",type=int,help="in-flight extents, 6 with overlap and 12 for resident input")
    cli.add_argument("--reuse",type=int,default=384,help="idle MiB retained across overlapping windows")
    cli.add_argument("--budget",type=int,help="MiB held for inverse, 1536 with overlap and 6144 for resident input")
    cli.add_argument("--id-bytes",type=int,choices=[2,4],help="storage per dictionary ID")
    args = cli.parse_args()
    if args.extent is None:
        args.extent = 2 if args.overlap else 8
    if args.depth is None:
        args.depth = 6 if args.overlap else 12
    if args.budget is None:
        args.budget = 1536 if args.overlap else 6144
    items = list(members(args.folder,args.kind,args.tapes))
    extent = args.extent<<20
    with args.dictionary.open("rb") as f:
        leaf = LeafTokenizer.load(f)
    file = FileInput(str(args.source),(args.reuse<<20) if args.overlap else 0)
    key = "kind method plan expand trial".split()
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(key+phase_fields)
    source = None
    if args.overlap:
        source = file,extent,args.depth
        views = [None]*len(items)
    else:
        regions = list(extents(items,extent))
        clock = Tally()
        cpu = process_time_ns()
        start = now()
        views = receive(file,items,regions,args.depth)
        clock.ns,clock.cpu = now()-start,process_time_ns()-cpu
        clock.docs,clock.source,clock.batches = len(items),sum(map(len,views)),len(regions)
        clock.report(table,(args.kind,leaf.method,f"{args.extent}MiB@{args.depth}","file",0),"mtlio")
        sys.stdout.flush()
    with args.receipts.open("w") as log:
        receipts = writer(log,delimiter="\t",lineterminator="\n")
        receipts.writerow(key+receipt_fields(args.delivery))
        for plan in args.plans:
            host,_,device = plan.partition("@")
            lanes,workers = map(int,host.split("x"))
            codec = CCC(leaf,workers=workers,id_bytes=args.id_bytes)
            expansion = "cpu"
            if device:
                codec.prepare_mesh(args.library.read_bytes(),ane_rows=args.ane,pack=True)
                if args.ane is not None:
                    expansion = "gpu+"+str(args.ane)
            def warm(c,i):
                ids = c.tokenize(prelude[i],items[i].kind,**items[i].options)
                c.detokenize(ids)
            with codec.pool(lanes,device_requests=int(device or 0)) as pool:
                group = items[:2*lanes]
                prelude = receive(file,group,list(extents(group,extent)),args.depth) if source else views
                pool.consume(warm,range(len(group)),lambda i,r:None)
                del prelude
                for trial in range(args.repeat):
                    method = leaf.method+'-u16' if codec.id_bytes==2 else leaf.method
                    tag = args.kind,method,plan,expansion,trial
                    observe(pool,views,items,tag,args.budget<<20,args.split,table,receipts,
                            source,2*lanes if args.delivery else 0)
                    sys.stdout.flush()
                    log.flush()


if __name__=="__main__":
    main()
