"""Observe actual declaration, ID and restored-byte handoffs on independent channels."""
from argparse import ArgumentParser
from concurrent.futures import as_completed
from csv import writer
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as now
import sys


def handoff(codec,source,kind,options):
    start = now()
    chunks = []
    def send(part):
        chunks.append((now(),part,"torch" in sys.modules))
    codec.tokenize_into(source,kind,send,**options)
    done = now()
    at,header,tensor = chunks[0]
    packed = b"".join(chunk for _,chunk,_ in chunks)
    ids = memoryview(packed).cast(memoryview(header).format)
    inverse = now()
    data = codec.detokenize(ids).render()
    end = now()
    # Leave validation and digest work outside the transfer intervals.
    machine = codec.device.packing if codec.device else (0,0,0,0)
    reader = codec.unpack(ids)
    return (len(source),len(ids),len(header),len(chunks),
            len(header)==reader.header_end and header==ids[:reader.header_end],
            int(tensor),at-start,done-start,inverse-done,end-inverse,
            *(sha256(part).hexdigest() for part in (source,data,ids,codec.pack(reader))),*machine)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("group")
    cli.add_argument("dictionaries",nargs="*",type=Path)
    cli.add_argument("--first",choices=("jpeg","mpeg","wav"),help="one source in a fresh process")
    cli.add_argument("--requests",type=int,default=4)
    cli.add_argument("--workers",type=int,default=0)
    cli.add_argument("--air",type=Path)
    args = cli.parse_args()
    begin = now()
    from src.data.header import CCC, LeafTokenizer
    from .ccc_rates import sources
    loaded = now()
    if args.first:
        name = {"jpeg":"input.jpg","mpeg":"a.mpg","wav":"full.wav"}[args.first]
        inputs = [(args.atlas/args.group/name,args.first,{})]
    else:
        inputs = sources(args.atlas,args.group)
    material = [(src.name,src.read_bytes(),kind,options) for src,kind,options in inputs]
    out = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    out.writerow(("group source kind method route import_ns setup_ns source_bytes ids header_ids "
                  "fragments header_equal torch_at_header first_ns tokenize_ns join_ns detokenize_ns "
                  "source_sha256 inverse_sha256 id_sha256 replay_sha256 "
                  "pack_bytes groups recuts gpu_ns").split())
    for path in args.dictionaries or (None,):
        start = now()
        leaf = None
        if path:
            with path.open("rb") as f:
                leaf = LeafTokenizer.load(f)
        codec = CCC(leaf,workers=args.workers)
        if args.air:
            codec.prepare_mesh(args.air.read_bytes(),pack=True)
        with codec.pool(min(args.requests,len(material))) as pool:
            prepared = now()
            tasks = {pool.submit(handoff,raw,kind,options):(name,kind)
                     for name,raw,kind,options in material}
            for task in as_completed(tasks):
                name,kind = tasks[task]
                out.writerow((args.group,name,kind,codec.leaf.method,"air" if args.air else "cpu",
                              loaded-begin,prepared-start,*task.result()))
                sys.stdout.flush()


if __name__=="__main__":
    main()
