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


# Acquisition, the three isolated operations and the overlapped forward
# are separate experiments. Never infer one by subtracting two others.
PHASES = (
    (2, "text", "pieceSplitText", "shortColumns", "shortColumnFile", "shortColumnFile", "direct86", "direct88", "direct84"),
    (2, "jpeg", "pieceSplitAV", "pieceReadyAV", "shortColumnAV", "shortColumnAV", "direct91", "direct97", "direct77"),
    (2, "mpeg", "pieceSplitAV", "pieceReadyAV", "shortColumnAV", "shortColumnAV", "direct92", "direct98", "direct73"),
    (2, "wav", "pieceSplitWav", "pieceReadyWav", "shortColumnWav", "shortColumnWav", "direct90", "direct96", "direct71"),
    (2, "video", "pieceSplitVideo", "pieceReadyVideo", "shortColumnVideo", "shortColumnVideo", "direct95", "direct101", "direct76"),
    (2, "llvm-bc", "pieceSplitLLVM", "pieceReadyLLVM", "shortColumnLLVM", "shortColumnLLVM", "direct93", "direct99", "direct74"),
    (2, "stack", "pieceSplitStack", "pieceReadyStack", "shortColumnStack", "shortColumnStack", "direct94", "direct100", "direct75"),
    (4, "text", "inkParse", "inkReady", "inkThrough", "dequeueText", "direct61", "direct53", "direct78"),
    (4, "jpeg", "syntax", "encode", "pipe", "lastMedia", "direct64", "direct56", "direct77"),
    (4, "mpeg", "syntax", "encode", "pipe", "lastMedia", "direct65", "direct57", "direct73"),
    (4, "wav", "syntax", "encode", "pipe", "lastMedia", "direct63", "direct55", "direct71"),
    (4, "video", "fieldAvParse", "fieldAvReady", "fieldAvThrough", "lastVideo", "direct68", "direct60", "direct76"),
    (4, "llvm-bc", "fieldModParse", "fieldModReady", "fieldModThrough", "dequeueLLVM", "direct66", "direct58", "direct74"),
    (4, "stack", "fieldStkParse", "fieldStkReady", "fieldStkThrough", "dequeueStack", "direct67", "direct59", "direct75"),
)
QUEUES = {
    "short": ("wordText","wordMedia","wordStack","wordLLVM","wordField"),
    "stream": ("queueText","queueMedia","stackFeed","queueLLVM","queueFilm"),
    "files": ("bulk6","bulk7","stackPair","llvmFinal","videoFinal"),
    "earlier": ("bulk4","bulk5","stackRef","llvmRef","videoRef"),
}


def phase_rows(folder):
    directory = folder/"documents"
    yield ("kind","experiment","run","phase","samples","ms","cpu","first","ready","windows","plan","id_bytes")
    for width,kind,split,ready,through,delivery,forward,roundtrip,ingress in PHASES:
        for experiment,run in (("split",split),("ready",ready),("through",through),("delivery",delivery)):
            phases = defaultdict(list)
            for r in rows(directory,run):
                if r["kind"]==kind and (r["phase"]=="delivery")==(experiment=="delivery"):
                    phases[r["phase"]].append(r)
            for phase,data in phases.items():
                def duration(k):
                    return round(median(int(r[k]) for r in data)/1e6,6)
                cores = median(int(r["cpu_ns"])/int(r["wall_ns"]) for r in data)
                yield (kind,experiment,run,phase,len(data),duration("wall_ns"),round(cores,4),
                       duration("first_ns"),duration("first_done_ns"),int(data[0]["batches"]),data[0]["plan"],width)
        for phase,run in (("ingress",ingress),("forward",forward),("round",roundtrip)):
            # A trial can have several retention windows. Count receiver
            # time once per window and keep the first observation only.
            trials = defaultdict(list)
            for r in rows(directory,run):
                if r["role"]=="receive":
                    trials[r["trial"]].append(r)
            sums = [(sum(int(r["wall_ns"]) for r in group),sum(int(r["cpu_ns"]) for r in group),
                     int(group[0]["first_ns"]),len(group)) for group in trials.values()]
            yield (kind,"mesh",run,phase,len(sums),round(median(t for t,*_ in sums)/1e6,6),
                   round(median(c/t for t,c,_,_ in sums),4),round(median(a for _,_,a,_ in sums)/1e6,6),
                   0,sums[0][-1],trials["0"][0]["plan"],width)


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
    # Each trial processes the entire corpus on one machine. Compute
    # percentiles within each queue, then pool trials like the report.
    machines = {r["machine"] for r in group}
    estimates = tuple(round(median(series),6) for series in zip(*map(values,group)))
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
    headings = LABELS+METRICS+["example_machine","example_trial","route"]
    for i,r in enumerate(results):
        route = next((k for k,runs in QUEUES.items() if r[0] in runs),r[0])
        results[i] = (*r,route)
    return headings,results,[(key,*item) for key in sorted(times)
                             for item in sorted(times[key],key=lambda r:r[1])[:12]]


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--runs",nargs="+",default=[r for names in QUEUES.values() for r in names])
    cli.add_argument("--tsv",type=Path)
    cli.add_argument("--phases",type=Path)
    args = cli.parse_args()
    phases = list(phase_rows(args.folder))
    columns,results,spans = report(args.folder,args.runs)
    if args.tsv:
        with args.tsv.open("w",encoding="utf-8") as f:
            out = writer(f,delimiter="\t",lineterminator="\n")
            out.writerow(columns)
            out.writerows(results)
    if args.phases:
        with args.phases.open("w",encoding="utf-8") as f:
            writer(f,delimiter="\t",lineterminator="\n").writerows(phases)
    table("clocks",phases)
    table("measurements",[columns,*results])
    table("deliveries",spans)
    table("choices",choices(args.folder))
