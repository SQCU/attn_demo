"""Observe complete CPU, direct AIR and ANE data paths on actual publications."""
from argparse import ArgumentParser
from csv import writer
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns

from src.data.header import CCC, LeafTokenizer, analyze_file
from .ccc_report import digest
from .ccc_rates import sources


def run(table,codec,atlas,group,repetitions):
    for src,kind,options in sources(atlas,group):
        raw = src.read_bytes()
        record = analyze_file(raw,kind,**options).encode()
        ids = codec.pack(record)
        wire = codec.expand(ids)
        rx = codec.unpack(ids)
        info = (group,src.name,kind,len(ids),record.position,codec.workers,
                codec.device.layout["ane_rows"] if codec.device else "cpu",
                digest(raw),digest(rx.complete().render()),digest(ids),digest(codec.pack(rx)),
                digest(record.wire),digest(wire))
        del rx,wire
        times = []
        for _ in range(repetitions):
            t = process_time_ns()
            start = perf_counter_ns()
            expanded = codec.expand(ids)
            ns = perf_counter_ns()-start
            cpu = process_time_ns()-t
            times.append((ns,cpu,codec.device.last if codec.device else {}))
            del expanded
        fields = "mixed gpu_blocks ane_blocks commands index_ns cpu_ns gpu_ns ane_ns overlap_ns join_ns".split()
        wall,spent,steps = zip(*times)
        table.writerow((*info,int(median(wall)),",".join(map(str,wall)),",".join(map(str,spent)),
                        *(",".join(str(s.get(field,0)) for s in steps) for field in fields)))
        sys.stdout.flush()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("group")
    cli.add_argument("library",type=Path)
    cli.add_argument("layout",type=Path)
    cli.add_argument("--ane-rows",nargs="+",type=int,default=(0,1024,4096))
    cli.add_argument("--repetitions",type=int,default=9)
    args = cli.parse_args()
    with (args.atlas/"ccc/pathpiece.ccv").open("rb") as f:
        leaf = LeafTokenizer.load(f)
    t = perf_counter_ns()
    leaf.compile_actions()
    compile_ns = perf_counter_ns()-t
    lib = args.library.read_bytes()
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(("group source kind ids wire_bytes workers ane_rows source_sha256 inverse_sha256 "
                    "id_sha256 replay_sha256 wire_sha256 expanded_sha256 expand_ns expand_samples "
                    "expand_cpu mixed gpu_blocks ane_blocks commands index_ns cpu_ns gpu_ns ane_ns "
                    "overlap_ns join_ns").split())
    for n in (1,12):
        run(table,CCC(leaf,workers=n),args.atlas,args.group,args.repetitions)
    with args.layout.open("w",encoding="utf-8") as log:
        plans = writer(log,delimiter="\t",lineterminator="\n")
        for j,n in enumerate(args.ane_rows):
            codec = CCC(leaf,workers=1)
            start = perf_counter_ns()
            layout = codec.prepare_mesh(lib,ane_rows=n)
            total = perf_counter_ns()-start
            if j==0:
                plans.writerow(("group","compiler_ns","prepare_ns",*layout,
                                "comparisons","canonical","destination_changes","mask_changes",
                                "id_overrides","byte_overrides","byte_lut_bytes"))
            plans.writerow((args.group,compile_ns,total,*layout.values(),*codec.device.agreement()))
            log.flush()
            run(table,codec,args.atlas,args.group,args.repetitions)
            del codec


if __name__ == "__main__":
    main()
