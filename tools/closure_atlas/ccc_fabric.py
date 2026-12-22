"""Use an existing Mesh pairing to deliver actual manifest bytes.

Start one producer and one receiver with distinct empty exchange directories.
Pass each endpoint's local.bin to the other as peer.bin by an atomic rename.
Only page indices and endpoint declarations travel by this control path.
"""
from argparse import ArgumentParser
from csv import writer
from hashlib import sha256
from pathlib import Path
from time import monotonic, perf_counter_ns as now, process_time_ns, sleep
import sys

from src.data.header import CCC, FabricInput, FileInput, LeafTokenizer
from .ccc_stream import arrivals, extents, members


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
    cli.add_argument("--extent",type=int,default=4)
    cli.add_argument("--depth",type=int,default=8)
    cli.add_argument("--repeat",type=int,default=1)
    cli.add_argument("--plan",default="12x1@12")
    cli.add_argument("--overlap",action="store_true")
    args = cli.parse_args()
    items = list(members(args.folder,args.tapes))
    regions = list(extents(items,args.extent<<20))
    index = [(offset,size) for offset,size,_,_ in regions]
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(("kind role plan extent depth trial host peer chunks bytes pages io_wait_ns "
                    "submit_ns credit_ns receive_ns wall_ns cpu_ns first_ns last_ns").split())
    role = "send" if args.send else "receive"
    key = (args.kind,role,args.plan if args.overlap else "transport",args.extent,args.depth)
    if args.send:
        file = FileInput(str(args.source))
        stream = start(args,regions)
        for trial in range(args.repeat):
            before = stream.counters()
            stream.ready()
            cpu,zero = process_time_ns(),now()
            stream.pump(file,index)
            row(table,stream,(*key,trial),before,now()-zero,process_time_ns()-cpu,0,0)
        return

    with args.dictionary.open("rb") as f:
        codec = CCC(LeafTokenizer.load(f),workers=1)
    host,_,device = args.plan.partition("@")
    lanes,workers = map(int,host.split("x"))
    codec.workers = workers
    if device:
        codec.prepare_mesh(args.library.read_bytes(),pack=True)
    with codec.pool(lanes,device_requests=int(device or 0)) as pool, args.receipts.open("w") as log:
        check = writer(log,delimiter="\t",lineterminator="\n")
        check.writerow("trial file size count source_sha256 tape_sha256 source tape inverse".split())
        # Warm all channels before the exchange. No warm data is supplied
        # to the measured forward or to any of its inverse calls.
        def warm(c,i):
            data = (args.folder/items[i].file).read_bytes()
            c.detokenize(c.tokenize(data,args.kind,**items[i].options))
        pool.consume(warm,range(2*lanes),lambda i,r:None)
        stream = start(args,regions)
        for trial in range(args.repeat):
            before = stream.counters()
            raw = [None]*len(items)
            tapes = [None]*len(items)
            first = [0]*len(items)
            def encode(c,i):
                def head(fragment):
                    first[i] = now()
                tapes[i] = c.tokenize(raw[i],args.kind,on_header=head,**items[i].options)
            def receive():
                nonlocal loaded,delivered
                for _,size,_,_ in regions:
                    buf = memoryview(stream.take(size))
                    delivered = now()-zero
                    if not loaded:
                        loaded = delivered
                    yield buf
            cpu,zero = process_time_ns(),now()
            stream.ready()
            loaded = delivered = 0
            incoming = arrivals(items,regions,receive(),raw)
            if args.overlap:
                pool.feed(encode,incoming,lambda i,r:None)
            else:
                for _ in incoming:
                    pass
            wall = now()-zero
            row(table,stream,(*key,trial),before,wall,process_time_ns()-cpu,
                min(first)-zero if args.overlap else loaded,delivered)
            if not args.overlap:
                pool.consume(encode,range(len(items)),lambda i,r:None)
            def record(c,i):
                ids = tapes[i]
                decoded = c.detokenize(ids)
                s,t = sha256(raw[i]).hexdigest(),sha256(ids).hexdigest()
                return (trial,items[i].file,len(raw[i]),len(ids),s,t,int(s==items[i].source),
                        int(t==items[i].tokens),int(sha256(decoded).hexdigest()==s))
            restored = [None]*len(items)
            pool.consume(record,range(len(items)),restored.__setitem__)
            check.writerows(restored)
            log.flush()
            del tapes,raw


if __name__=="__main__":
    main()
