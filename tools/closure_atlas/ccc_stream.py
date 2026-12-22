"""Measure release acquisition, canonical bytes, ID production and replay.

The source file is the concatenation of the original manifest members in
manifest order. There is no framing or recoding of the enclosed bytes.
Only the producer uses physical offsets. Inverse calls receive just IDs.
"""
from argparse import ArgumentParser
from csv import DictReader, writer
from hashlib import sha256
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter_ns as now, process_time_ns
from typing import NamedTuple
import sys

from src.data.header import CCC, FileInput, LeafTokenizer, analyze_file
from .ccc_queue import bind


class Item(NamedTuple):
    file: str
    offset: int
    size: int
    options: dict
    source: str
    tokens: str
    count: int


def members(folder,tapes):
    with tapes.open() as f:
        ref = {r["file"]:r for r in DictReader(f,delimiter="\t")}
    first = 0
    with (folder/"sources.tsv").open() as f:
        for row in DictReader(f,delimiter="\t"):
            path,options = bind(folder,row)
            length = int(row["physical_bytes"])
            r = ref[path.name]
            yield Item(path.name,first,length,options,row["source_sha256"],r["id_sha256"],int(r["ids"]))
            first += length


def extents(items,target):
    """One request can contain several ragged documents. Never split a document."""
    first,start = 0,items[0].offset
    for j,item in enumerate(items):
        stop = item.offset+item.size
        if stop-start>=target or j+1==len(items):
            yield start,stop-start,first,j+1
            start,first = stop,j+1


def windows(items,budget):
    # This is a storage limit on the harness holding all outputs for an
    # independent inverse. No budget or reference enters a codec call.
    first = cost = 0
    for j,item in enumerate(items):
        n = 2*item.size+4*item.count
        if cost and cost+n>budget:
            yield first,j
            first,cost = j,0
        cost += n
    yield first,len(items)


class Tally:
    def __init__(self):
        self.ns = self.cpu = self.docs = self.source = self.ids = 0
        self.batches = 0
        self.first = self.complete = 0

    def run(self,pool,op,items,begin,end,arrivals=None):
        saved = [None]*(end-begin)
        def done(j,result):
            if not self.complete:
                self.complete = self.ns+now()-start
            saved[j] = result
        cpu = process_time_ns()
        start = now()
        if arrivals is None:
            pool.consume(op,range(begin,end),done)
        else:
            pool.feed(op,arrivals,done)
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


def loads(file,regions,depth):
    # All submissions for one file use the same handle and concurrent
    # Metal queue. Completion is demanded only when a view is consumed.
    reads = [None]*depth
    def issue(j):
        offset,size,_,_ = regions[j]
        reads[j%depth] = file.submit(offset,size)
    for j in range(min(depth,len(regions))):
        issue(j)
    for j in range(len(regions)):
        buf = memoryview(reads[j%depth])
        if j+depth<len(regions):
            issue(j+depth)
        yield buf


def arrivals(items,regions,pages,views,base=0):
    """Expose the same immutable byte slices for local IO and remote pages."""
    for (offset,size,first,stop),buf in zip(regions,pages,strict=True):
        for k in range(first,stop):
            item = items[base+k]
            pos = item.offset-offset
            views[base+k] = buf[pos:pos+item.size]
            yield k,base+k


def receive(file,items,regions,depth):
    views = [None]*len(items)
    for _ in arrivals(items,regions,loads(file,regions,depth),views):
        pass
    return views


def observe(pool,views,items,kind,key,budget,split,table,receipts,source=None):
    totals = {}
    headers = [None]*len(items)
    prefix = [0]*len(items)
    def stage(name,op,incoming=None):
        score = totals.setdefault(name,Tally())
        return score.run(pool,op,items,a,b,incoming)

    def production(codec,i):
        def early(fragment):
            prefix[i] = now()
            headers[i] = fragment
        return codec.tokenize(views[i],kind,on_header=early,**items[i].options)

    def verify(codec,i):
        ids = tapes[i-a]
        head = headers[i]
        h = "" if split else int(ids[:len(head)]==head)
        source = sha256(views[i]).hexdigest()
        digest = sha256(ids).hexdigest()
        return (items[i].file,len(views[i]),len(ids),source,digest,
                h,int(source==items[i].source),int(digest==items[i].tokens),
                int(sha256(restored[i-a]).hexdigest()==source))

    forward = "spell" if split else "stream" if source else "forward"
    for a,b in windows(items,budget):
        if split:
            parsed = stage("parse",lambda c,i:analyze_file(views[i],kind,**items[i].options))
            sealed = stage("canonical",lambda c,i:c.canonical(parsed[i-a]))
            del parsed
            tapes = stage(forward,lambda c,i:c.pack(sealed[i-a]))
            del sealed
        else:
            incoming = None
            if source:
                file,extent,depth = source
                regions = list(extents(items[a:b],extent))
                incoming = arrivals(items,regions,loads(file,regions,depth),views,a)
            begin = now()
            tapes = stage(forward,production,incoming)
            timing = totals[forward]
            if not timing.first:
                timing.first = min(prefix[a:b])-begin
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
    timing = cli.add_mutually_exclusive_group()
    timing.add_argument("--split",action="store_true")
    timing.add_argument("--overlap",action="store_true")
    cli.add_argument("--extent",type=int,default=8,help="target I/O extent in MiB")
    cli.add_argument("--depth",type=int,default=12)
    cli.add_argument("--budget",type=int,default=6144,help="resident input, output and ID window in MiB")
    args = cli.parse_args()
    items = list(members(args.folder,args.tapes))
    extent = args.extent<<20
    with args.dictionary.open("rb") as f:
        leaf = LeafTokenizer.load(f)
    file = FileInput(str(args.source))
    key = "kind method plan expand trial".split()
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(key+"phase batches docs bytes ids wall_ns cpu_ns first_ns first_done_ns peak_bytes faults".split())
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
        receipts.writerow(key+"file bytes ids source_sha256 tape_sha256 header source tape restored".split())
        for plan in args.plans:
            host,_,device = plan.partition("@")
            lanes,workers = map(int,host.split("x"))
            codec = CCC(leaf,workers=workers)
            expansion = "cpu"
            if device:
                codec.prepare_mesh(args.library.read_bytes(),ane_rows=args.ane,pack=True)
                if args.ane is not None:
                    expansion = "gpu+"+str(args.ane)
            def warm(c,i):
                data = (args.folder/items[i].file).read_bytes() if source else views[i]
                ids = c.tokenize(data,args.kind,**items[i].options)
                c.detokenize(ids)
            with codec.pool(lanes,device_requests=int(device or 0)) as pool:
                pool.consume(warm,range(2*lanes),lambda i,r:None)
                for trial in range(args.repeat):
                    tag = args.kind,leaf.method,plan,expansion,trial
                    observe(pool,views,items,args.kind,tag,args.budget<<20,args.split,table,receipts,source)
                    sys.stdout.flush()
                    log.flush()


if __name__=="__main__":
    main()
