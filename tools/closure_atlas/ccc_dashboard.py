"""Publish compact columns for the offline CCC action reader. Use the retained TSVs."""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader, writer
from gzip import open as read_gzip
from pathlib import Path
from statistics import median


def rows(folder, name):
    with (folder / f"{name}.tsv").open(encoding="utf-8") as src:
        yield from DictReader(src, delimiter="\t")


def table(name, entries):
    print(f"const {name} = [")
    for row in entries:
        print(repr(list(row))+",")
    print("];")


def choices(folder):
    for r in rows(folder,"signs2"):
        if r["domain"]=="CL3":
            yield (int(r["values"]),int(r["header_and_support"]),int(r["chosen"]),
                   r["first_bytes"],r["next_ids"],int(r["answers_under_choice"]),
                   int(r["replayed_first"]))


METRICS = ("seconds documents_s cpu overlap peak_gb first_ms tape_mib_ms first_done_ms ".split()+
           [f"{field}_p{p}_ms" for field in ("file","header","forward","inverse","round","queue")
            for p in (50,95,99)])
LABELS = ("run kind plan expand machines trials docs distinct min_bytes physical ids width "
          "returned changed device_jobs gpu_bytes gpu_blocks ane_blocks").split()


def values(row):
    ns = int(row["wall_ns"])
    return (ns/1e9,int(row["docs"])*1e9/ns,int(row["cpu_ns"])/ns,100*int(row["overlap_ns"])/ns,
            int(row["peak_bytes"])/1e9,*(int(row[name[:-2]+"ns"])/1e6 for name in METRICS[5:]))


def describe(key,group):
    # The unit of replication is a machine. Percentiles are within one
    # complete queue. Never treat the concatenation as a new faster node.
    machines = defaultdict(list)
    for r in group:
        machines[r["machine"]].append(values(r))
    per_node = [tuple(map(median,zip(*v))) for v in machines.values()]
    estimates = tuple(round(median(series),6) for series in zip(*per_node))
    nearest = min(group,key=lambda r:abs(values(r)[0]-estimates[0]))
    docs = sum(int(r["docs"]) for r in group)
    changes = sum(int(r["docs"])-int(r["headers"])+int(r["docs"])-int(r["exact"]) for r in group)
    sample = nearest["machine"],int(nearest["trial"])
    result = (*key,len(machines),len(group),
              *(int(nearest[name]) for name in LABELS[6:12]),docs,changes,
              *(sum(int(r[name]) for r in group) for name in LABELS[14:]),*estimates,*sample)
    return result,sample


def report(folder,runs):
    directory = folder/"documents"
    groups = defaultdict(list)
    for run in runs:
        for r in rows(directory,run):
            groups[run,r["kind"],r["plan"],r["expand"]].append(r)
    results = []
    samples = {}
    for key,group in sorted(groups.items()):
        result,(machine,trial) = describe(key,group)
        samples[(*key,machine,str(trial))] = len(results)
        results.append(result)
    times = defaultdict(list)
    for run in runs:
        with read_gzip(directory/(run+"-trace.tsv.gz"),"rt",encoding="utf-8") as stream:
            for r in DictReader(stream,delimiter="\t"):
                k = (run,r["kind"],r["plan"],r["expand"],r["machine"],r["trial"])
                if k in samples:
                    times[samples[k]].append((r["file"],*(round(int(r[name])/1e6,4)
                         for name in ("start","first","tape","done"))))
    headings = LABELS+METRICS+["example_machine","example_trial"]
    return headings,results,[(key,*item) for key in sorted(times)
                             for item in sorted(times[key],key=lambda r:r[1])[:12]]


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--runs",nargs="+",default=("bulk4","bulk5"))
    cli.add_argument("--tsv",type=Path)
    args = cli.parse_args()
    columns,results,spans = report(args.folder,args.runs)
    if args.tsv:
        with args.tsv.open("w",encoding="utf-8") as f:
            out = writer(f,delimiter="\t",lineterminator="\n")
            out.writerow(columns)
            out.writerows(results)
    table("measurements",[columns,*results])
    table("deliveries",spans)
    table("choices",choices(args.folder))
