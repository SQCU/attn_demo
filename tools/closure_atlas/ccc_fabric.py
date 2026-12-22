"""Use an existing Mesh pairing to deliver actual manifest bytes.

Start one producer and one receiver with distinct empty exchange directories.
Pass each endpoint's local.bin to the other as peer.bin by an atomic rename.
Only page indices and endpoint declarations travel by this control path.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
from csv import writer
from hashlib import sha256
from pathlib import Path
from time import monotonic, perf_counter_ns as now, process_time_ns, sleep
import sys

from src.data.header import CCC, FabricInput, FileInput, LeafTokenizer, same_bytes
from .ccc_ingress import arrivals, extents, loads, members, windows
from .ccc_queue import Delivery, deliver
from .ccc_stream import observe, phase_fields, receipt_fields


def start(args,regions):
    cap = max(size for _,size,_,_ in regions)
    endpoint = FabricInput(args.send,args.depth,cap)
    folder = args.exchange
    folder.mkdir()
    local = folder/"offer"
    local.write_bytes(endpoint.ticket())
    local.rename(folder/"local.bin")
    peer = folder/"peer.bin"
    until = monotonic()+60
    while not peer.is_file():
        if monotonic()>=until:
            raise TimeoutError("Peer index list did not arrive")
        sleep(.02)
    endpoint.connect(peer.read_bytes())
    return endpoint


def row(table,endpoint,key,before,wall,cpu,first,done):
    host,other,*after = endpoint.counters()
    delta = [x-y for x,y in zip(after,before[2:])]
    table.writerow((*key,host,other,*delta,wall,cpu,first,done))
    sys.stdout.flush()


def preload(file,parts,depth):
    """Acquire each requested extent once before connecting the measured feed."""
    regions = [r for _,_,group in parts for r in group]
    pages = [None]*len(regions)
    cpu,zero = process_time_ns(),now()
    for i,page in loads(file,regions,depth):
        pages[i] = page
    elapsed,used = now()-zero,process_time_ns()-cpu
    stats = [("load",-1,-1,len(regions),sum(map(len,pages)),elapsed,used)]
    ordered = iter(pages)
    return [[next(ordered) for _ in group] for _,_,group in parts],stats


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("kind")
    cli.add_argument("source",type=Path)
    cli.add_argument("tapes",type=Path)
    cli.add_argument("dictionary",type=Path)
    cli.add_argument("receipts",type=Path)
    cli.add_argument("--library",type=Path)
    cli.add_argument("--exchange",type=Path,required=True)
    cli.add_argument("--send",action="store_true")
    cli.add_argument("--resident",type=Path,metavar="TIMES",
                     help="start from sender memory, write the prior load and send-copy times separately")
    cli.add_argument("--extent",type=int,default=2)
    cli.add_argument("--depth",type=int,default=6)
    cli.add_argument("--repeat",type=int,default=1)
    cli.add_argument("--budget",type=int,default=2048,help="MiB held across the independent inverse")
    cli.add_argument("--plan",default="12x1@12")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--split",type=Path,metavar="PHASES",
                      help="time the shared parser, CL3 writer, spelling and inverse on received views")
    mode.add_argument("--overlap",action="store_true")
    mode.add_argument("--delivery",action="store_true",
                      help="hand off complete tapes continuously, without holding them for replay")
    mode.add_argument("--continuous",action="store_true",
                      help="one uninterrupted stream through the inverse, with bounded live outputs")
    cli.add_argument("--id-bytes",type=int,choices=[2,4],help="storage per dictionary ID")
    args = cli.parse_args()
    items = list(members(args.folder,args.kind,None if args.continuous else args.tapes,charts=not args.send))
    host,_,device = args.plan.partition("@")
    lanes,workers = map(int,host.split("x"))
    warm = items[:2*lanes]
    def ranges(group):
        return list(extents(group,args.extent<<20))
    prelude = ranges(warm)
    parts = ([(0,len(items),ranges(items))] if args.continuous or args.delivery else
             [(a,b,ranges(items[a:b])) for a,b in windows(items,args.budget<<20)])
    all_regions = prelude+[r for _,_,regions in parts for r in regions]
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(("kind role plan extent depth trial window host peer chunks bytes pages io_wait_ns "
                    "submit_ns credit_ns receive_ns wall_ns cpu_ns first_ns last_ns").split())
    role = "send" if args.send else "receive"
    stage_key = "kind method plan expand trial window".split()
    if args.continuous:
        plan = "continuous-"+args.plan
        fields = ("trial",*Delivery._fields)
    elif args.delivery:
        plan = "delivery-"+args.plan
        fields = "trial file size count width first_ns tape_ns prefix_equal count_equal".split()
    elif args.split:
        plan = "transport"
        fields = stage_key+receipt_fields()
    else:
        plan = args.plan if args.overlap else "transport"
        fields = "trial file size count source_sha256 tape_sha256 source tape inverse prefix".split()
    if args.id_bytes==2 and plan!="transport":
        plan += "-u16"
    if args.resident:
        plan = "resident-"+plan
    key = (args.kind,role,plan,args.extent,args.depth)
    if args.send:
        file = FileInput(str(args.source))
        if args.resident:
            pages,stats = preload(file,parts,args.depth)
        stream = start(args,all_regions)
        stream.ready()
        stream.pump(file,[(offset,size) for offset,size,_,_ in prelude])
        for trial in range(args.repeat):
            for part,(_,_,regions) in enumerate(parts):
                before = stream.counters()
                stream.ready()
                cpu,zero = process_time_ns(),now()
                if args.resident:
                    copied = stream.publish(pages[part])
                else:
                    stream.pump(file,[(offset,size) for offset,size,_,_ in regions])
                wall,used = now()-zero,process_time_ns()-cpu
                row(table,stream,(*key,trial,part),before,wall,used,0,0)
                if args.resident:
                    stats.append(("copy",trial,part,len(regions),sum(map(len,pages[part])),copied,"na"))
        if args.resident:
            with args.resident.open("w") as f:
                times = writer(f,delimiter="\t",lineterminator="\n")
                times.writerow("phase trial window chunks bytes wall_ns cpu_ns".split())
                times.writerows(stats)
        return

    with args.dictionary.open("rb") as f:
        codec = CCC(LeafTokenizer.load(f),workers=workers,id_bytes=args.id_bytes)
    if device:
        codec.prepare_mesh(args.library.read_bytes(),pack=True)
    timings = args.split.open("w") if args.split else nullcontext()
    with timings as out, codec.pool(lanes,device_requests=int(device or 0)) as pool, args.receipts.open("w") as log:
        if args.split:
            phases = writer(out,delimiter="\t",lineterminator="\n")
            phases.writerow(stage_key+phase_fields)
        check = writer(log,delimiter="\t",lineterminator="\n")
        check.writerow(fields)
        stream = start(args,all_regions)
        raw = [None]*len(items)
        def receive(regions,stamp):
            for j,(_,size,_,_) in enumerate(regions):
                buf = memoryview(stream.take(size))
                stamp.append(now())
                yield j,buf

        # Warm all channels from the transport itself. The receiver needs
        # no local copy of any source document, even for the first trial.
        def exercise(c,i):
            c.detokenize(c.tokenize(raw[i],items[i].kind,**items[i].options))
        stream.ready()
        pool.feed(exercise,arrivals(items,prelude,receive(prelude,[]),raw),lambda j,r:None)
        raw[:len(warm)] = [None]*len(warm)
        if args.continuous:
            # Replenish the same request channels as the local file queue.
            # A worker consumes the actual arriving view through both
            # directions. No output from the first item waits for the last.
            regions = parts[0][2]
            def process(codec,item):
                return deliver(codec,item,same_bytes)
            def inbound(stamp):
                for i,k in arrivals(items,regions,receive(regions,stamp),raw):
                    page,raw[k] = raw[k],None
                    yield i,(items[k],page,stamp[-1])
            for trial in range(args.repeat):
                stamp = []
                results = [None]*len(items)
                before = stream.counters()
                cpu,zero = process_time_ns(),now()
                stream.ready()
                pool.feed(process,inbound(stamp),results.__setitem__,pending=2*lanes)
                wall = now()-zero
                row(table,stream,(*key,trial,0),before,wall,process_time_ns()-cpu,
                    min(d.first for d in results)-zero,stamp[-1]-zero)
                check.writerows((trial,*d.relative(zero)) for d in results)
                log.flush()
            return
        first = [0]*len(items)
        headers = [None]*len(items)
        def run(trial,part,a,b,regions):
            tapes = [None]*(b-a)
            def encode(c,i):
                def head(fragment):
                    first[i] = now()
                    headers[i] = fragment
                return c.tokenize(raw[i],items[i].kind,on_header=head,**items[i].options)
            def handoff(i,ids):
                # Same publication boundary as the local delivery clock.
                # Release the original view and the whole tape on this worker.
                # Check the independent reference counts after timing.
                h = headers[i]
                tapes[i] = (len(raw[i]),len(ids),ids.itemsize,first[i]-zero,
                            now()-zero,int(h==ids[:len(h)]))
                raw[i] = headers[i] = None
            stamp = []
            before = stream.counters()
            cpu,zero = process_time_ns(),now()
            stream.ready()
            incoming = arrivals(items,regions,receive(regions,stamp),raw,a)
            if args.delivery:
                pool.feed(encode,incoming,handoff,pending=2*lanes)
            elif args.overlap:
                pool.feed(encode,incoming,tapes.__setitem__)
            else:
                for _ in incoming:
                    pass
            wall = now()-zero
            row(table,stream,(*key,trial,part),before,wall,process_time_ns()-cpu,
                (min(first[a:b]) if args.overlap or args.delivery else stamp[0])-zero,stamp[-1]-zero)
            if args.split:
                # Identical operations and verification to local resident input.
                # The receiver has the original source spans in Metal slabs.
                method = codec.leaf.method+("-u16" if codec.id_bytes==2 else "")
                tag = (args.kind,method,args.plan,"cpu",trial,part)
                observe(pool,raw[a:b],items[a:b],tag,args.budget<<20,True,phases,check)
                raw[a:b] = [None]*(b-a)
                out.flush()
                log.flush()
                return
            if args.delivery:
                check.writerows((trial,it.file,*r,int(r[1]==it.count)) for it,r in zip(items,tapes))
                log.flush()
                return
            if not args.overlap:
                pool.consume(encode,range(a,b),tapes.__setitem__)
            def record(c,i):
                ids = tapes[i-a]
                decoded = c.detokenize(ids)
                s,t = sha256(raw[i]).hexdigest(),sha256(CCC.ids32(ids) if ids.itemsize==2 else ids).hexdigest()
                return (trial,items[i].file,len(raw[i]),len(ids),s,t,int(s==items[i].source),
                        int(t==items[i].tokens),int(sha256(decoded).hexdigest()==s),
                        int(ids[:len(headers[i])]==headers[i]))
            restored = [None]*(b-a)
            pool.consume(record,range(a,b),restored.__setitem__)
            check.writerows(restored)
            log.flush()
            raw[a:b] = headers[a:b] = [None]*(b-a)

        for trial in range(args.repeat):
            for part,(a,b,regions) in enumerate(parts):
                run(trial,part,a,b,regions)


if __name__=="__main__":
    main()
