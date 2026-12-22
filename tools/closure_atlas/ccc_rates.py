"""Measure resident CCC spelling, expansion and verified reading of actual files."""
from argparse import ArgumentParser
from csv import writer
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

from src.data.header import CCC, LeafTokenizer, analyze_file, leaf_spans, read_spans
from .ccc_report import digest
from .subjects import source_files


def sources(folder, group):
    if group == "fields":
        yield from source_files(folder)
    elif group == "programs":
        llvm = folder/"bytes/llvm"
        guest = folder/"ccc/guest"
        yield guest/"add.in01", "in01", {}
        yield guest/"add.ex01", "ex01", {}
        for source, kind, chart in (
            (llvm/"score.bc","llvm-bc",folder/"ccc/bitcode.tsv"),
            (llvm/"score.ll","llvm-ir",llvm/"spans.tsv"),
            (guest/"add.in01.stack","vm-stack",guest/"add.in01.spans"),
            (guest/"add.ex01.stack","vm-stack",guest/"add.ex01.spans"),
        ):
            with chart.open(encoding="utf-8") as f:
                yield source, kind, dict(spans=tuple(read_spans(f)))
    else:
        yield folder/group/"input.jpg", "jpeg", {}
        yield folder/group/"a.mpg", "mpeg", {}


def elapsed(reps, operation, value):
    ns = []
    for _ in range(reps):
        start = perf_counter_ns()
        result = operation(value)
        ns.append(perf_counter_ns()-start)
        del result
    return int(median(ns)), ",".join(map(str, ns))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("group",help="scene directory, fields or programs")
    cli.add_argument("dictionary",nargs="+",type=Path)
    cli.add_argument("--repetitions",type=int,default=9)
    args = cli.parse_args()
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(("group source kind method vocab source_bytes wire_bytes leaves leaf_bytes "
                    "ids id_bytes controls source_sha256 inverse_sha256 id_sha256 replay_sha256 "
                    "load_ns pack_ns expand_ns unpack_ns pack_samples expand_samples unpack_samples").split())
    for dictionary in args.dictionary:
        with dictionary.open("rb") as stream:
            t = perf_counter_ns()
            codec = CCC(LeafTokenizer.load(stream))
            elapsed_load = perf_counter_ns()-t
        for src,kind,options in sources(args.atlas,args.group):
            raw = src.read_bytes()
            doc = analyze_file(raw,kind,**options)
            record = doc.encode()
            spans = tuple(leaf_spans(record))
            leaves = sum(s.stop-s.first for s in spans)
            ids = codec.pack(record)
            codec.leaf.decode(ids)
            rx = codec.unpack(ids)
            inverse = digest(rx.complete().render())
            replay = digest(codec.pack(rx))
            del rx
            measurements = tuple(elapsed(args.repetitions,op,x) for op,x in (
                (codec.pack,record), (codec.leaf.decode,ids), (codec.unpack,ids)))
            table.writerow((args.group,src.name,kind,codec.leaf.method,len(codec.leaf),
                            len(raw),record.position,len(spans),leaves,len(ids),ids.nbytes,
                            record.position-leaves,digest(raw),inverse,digest(ids),replay,
                            elapsed_load,*map(lambda m:m[0],measurements),
                            *map(lambda m:m[1],measurements)))
            sys.stdout.flush()
            del record, ids, raw, doc


if __name__ == "__main__":
    main()
