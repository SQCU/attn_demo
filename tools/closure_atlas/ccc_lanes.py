"""Resident throughput for independent publications with a fixed CPU budget."""
from argparse import ArgumentParser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from csv import writer
from pathlib import Path
import sys

from src.data.header import CCC, LeafTokenizer, analyze_file
from .ccc_rates import elapsed, sources
from .ccc_report import digest


def measure(pool, method, batch, repetitions):
    # Each job owns its entire result and drops it on that thread. A global
    # list of retained verified documents would instead time memory pressure.
    def visit(item):
        method(item)

    def drain(items):
        deque(pool.map(visit,items),maxlen=0)

    drain(batch)
    return elapsed(repetitions,drain,batch)


def describe(path,kind):
    raw = path.read_bytes()
    return digest(raw),analyze_file(raw,kind).encode()


def throughput(table,leaf,args,kind):
    hashes,records = zip(*(describe(src,kind)
        for n in range(1,11) for src,name,_ in sources(args.atlas,f"{n:02}")
        if name==kind))
    counts = (len(records),args.passes,sum(r.position for r in records))
    for schedule in args.lanes:
        requests,inner = map(int,schedule.split("x"))
        codec = CCC(leaf,workers=inner)
        with ThreadPoolExecutor(max_workers=requests) as pool:
            tapes = tuple(pool.map(codec.pack,records))

            def recover(tape):
                rx = codec.unpack(tape)
                return digest(rx.complete().render()),digest(codec.pack(rx))

            restored,repacked = zip(*pool.map(recover,tapes))
            metadata = (kind,leaf.method,requests,inner,*counts,sum(map(len,tapes)),
                        *(digest("".join(h).encode()) for h in
                          (hashes,restored,map(digest,tapes),repacked)))
            for op,items in ((codec.pack,records),(codec.expand,tapes),(codec.unpack,tapes)):
                table.writerow((*metadata,op.__name__,*measure(
                    pool,op,items*args.passes,args.repetitions)))
                sys.stdout.flush()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("--kind",nargs="+",default=("mpeg",),choices=("jpeg","mpeg"))
    cli.add_argument("--lanes",nargs="+",default=(
        "1x1","1x12","2x6","3x4","4x3","6x2","8x1","10x1","12x1"))
    cli.add_argument("--passes",type=int,default=4)
    cli.add_argument("--repetitions",type=int,default=5)
    args = cli.parse_args()
    with (args.atlas/"ccc/pathpiece.ccv").open("rb") as f:
        leaf = LeafTokenizer.load(f)
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(("kind method requests workers distinct passes wire_per_pass ids_per_pass "
                    "source_sha256 inverse_sha256 id_sha256 replay_sha256 stage ns samples cpu").split())
    for kind in args.kind:
        throughput(table,leaf,args,kind)


if __name__ == "__main__":
    main()
