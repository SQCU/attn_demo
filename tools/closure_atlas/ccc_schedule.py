"""Reduce a collection of tagged per-request logs without pooling fast and slow machines."""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader, writer
from gzip import open as read_gzip
from pathlib import Path
from statistics import median
import sys

GROUP = "kind files passes stage plan requests workers".split()
METRICS = ("wall_us first_us first_complete_us service_first_us service_complete_us "
           "cores cl3_gbs physical_gbs gid_s air_jobs prepare_us").split()


def metrics(row):
    ns = int(row["wall_ns"])
    return (*(int(row[field])/1000 for field in
              ("wall_ns","first_ns","first_done_ns","service_first_ns","service_done_ns")),
            int(row["cpu_ns"])/ns, int(row["wire_bytes"])/ns, int(row["source_bytes"])/ns,
            int(row["ids"])/ns,row["routes"].count("1"),int(row["prepare_ns"])/1000)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("tsv",type=Path,nargs="+")
    cli.add_argument("--by-machine",action="store_true")
    args = cli.parse_args()
    views = defaultdict(lambda:defaultdict(list))
    changes = defaultdict(int)
    distinct = {}
    for path in args.tsv:
        with read_gzip(path,"rt",encoding="utf-8") as f:
            for r in DictReader(f,delimiter="\t"):
                key = tuple(r[name] for name in GROUP)
                machine = r["machine"]
                views[key][machine].append(metrics(r))
                distinct[key] = min(distinct.get(key,int(r["files"])),int(r["distinct"]))
                changes[key,machine] += (r["source_sha256"]!=r["inverse_sha256"] or
                                 r["id_sha256"]!=r["joined_sha256"] or int(r["header_changes"])!=0)

    out = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    out.writerow((*GROUP,"distinct","machines","trials","changed",*METRICS))
    for key,machines in views.items():
        totals = []
        for machine,trials in machines.items():
            values = tuple(map(median,zip(*trials)))
            if args.by_machine:
                out.writerow((*key,distinct[key],machine,len(trials),changes[key,machine],*values))
            else:
                totals.append(values)
        if totals:
            out.writerow((*key,distinct[key],len(totals),sum(map(len,machines.values())),
                          sum(changes[key,m] for m in machines),
                          *(round(median(values),6) for values in zip(*totals))))


if __name__=="__main__":
    main()
