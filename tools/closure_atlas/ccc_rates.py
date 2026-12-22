"""Measure resident CCC spelling, expansion and verified reading of actual files."""
from argparse import ArgumentParser
from csv import writer
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns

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
    cpu = []
    for _ in range(reps):
        t = process_time_ns()
        start = perf_counter_ns()
        result = operation(value)
        ns.append(perf_counter_ns()-start)
        cpu.append(process_time_ns()-t)
        del result
    return int(median(ns)), ",".join(map(str, ns)), ",".join(map(str, cpu))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("group",help="scene directory, fields or programs")
    cli.add_argument("dictionary",nargs="+",type=Path)
    cli.add_argument("--repetitions",type=int,default=9)
    cli.add_argument("--workers",type=int,nargs="+")
    args = cli.parse_args()
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(("group source kind method vocab source_bytes wire_bytes leaves leaf_bytes "
                    "ids id_bytes controls source_sha256 inverse_sha256 id_sha256 replay_sha256 "
                    "load_ns pack_ns expand_ns unpack_ns pack_samples expand_samples unpack_samples "
                    "pack_cpu expand_cpu unpack_cpu workers").split())
    for dictionary in args.dictionary:
        with dictionary.open("rb") as stream:
            t = perf_counter_ns()
            leaf = LeafTokenizer.load(stream)
            elapsed_load = perf_counter_ns()-t
        for src,kind,options in sources(args.atlas,args.group):
            raw = src.read_bytes()
            doc = analyze_file(raw,kind,**options)
            record = doc.encode()
            spans = tuple(leaf_spans(record))
            leaves = sum(s.stop-s.first for s in spans)
            for workers in args.workers or (None,):
                codec = CCC(leaf) if workers is None else CCC(leaf,workers=workers)
                expand = leaf.decode if workers is None else codec.expand
                ids = codec.pack(record)
                expand(ids)
                rx = codec.unpack(ids)
                inverse = digest(rx.complete().render())
                replay = digest(codec.pack(rx))
                del rx
                measurements = tuple(elapsed(args.repetitions,op,x) for op,x in (
                    (codec.pack,record), (expand,ids), (codec.unpack,ids)))
                table.writerow((args.group,src.name,kind,leaf.method,len(leaf),
                                len(raw),record.position,len(spans),leaves,len(ids),ids.nbytes,
                                record.position-leaves,digest(raw),inverse,digest(ids),replay,
                                elapsed_load,*(x for col in zip(*measurements) for x in col),
                                workers if workers is not None else "original"))
                sys.stdout.flush()
                del ids
            del record, raw, doc


if __name__ == "__main__":
    main()
