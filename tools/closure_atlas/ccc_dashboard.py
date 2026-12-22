"""Publish compact columns for the offline CCC action reader. Use the retained TSVs."""
from argparse import ArgumentParser
from csv import DictReader
from pathlib import Path
from statistics import median


def rows(folder, name):
    with (folder / f"{name}.tsv").open(encoding="utf-8") as src:
        yield from DictReader(src, delimiter="\t")


def numbers(field):
    return tuple(map(int,field.split(",")))


def cores(record, prefix=""):
    return sum(numbers(record[prefix+"cpu"]))/sum(numbers(record[prefix+"samples"]))


def stats(r, stage):
    return int(r[stage+"_ns"]),round(cores(r,stage+"_"),5)


def table(name, entries):
    print(f"const {name} = [")
    for row in entries:
        print(repr(list(row))+",")
    print("];")


def records(folder):
    for r in rows(folder,"resident"):
        yield (r["group"]+"/"+r["source"],r["method"],int(r["vocab"]),
               int(r["workers"]),int(r["wire_bytes"]),int(r["ids"]),
               *(stats(r,s) for s in ("pack","expand","unpack")))


def placements(folder):
    for r in rows(folder,"devices"):
        overlap = numbers(r["overlap_ns"])
        yield (r["group"]+"/"+r["source"],int(r["workers"]),r["ane_rows"],
               *stats(r,"expand"),int(median(numbers(r["gpu_blocks"]))),
               int(median(numbers(r["ane_blocks"]))),sum(n>0 for n in overlap),len(overlap))


def schedules(folder):
    groups = {}
    for r in rows(folder,"lanes"):
        key = r["kind"],r["stage"],int(r["requests"]),int(r["workers"])
        groups.setdefault(key,[]).append(r)
    for key,group in groups.items():
        yield (*key,median(int(r["ns"]) for r in group),
               round(median(map(cores,group)),5),
               round(median(int(r["wire_per_pass"])*int(r["passes"])/int(r["ns"])
                            for r in group),5))


def choices(folder):
    for r in rows(folder,"signs"):
        if r["domain"]=="CL3":
            yield (int(r["values"]),int(r["header_and_support"]),int(r["chosen"]),
                   r["first_bytes"],r["next_ids"],int(r["answers_under_choice"]),
                   int(r["replayed_first"]))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    args = cli.parse_args()
    table("records",records(args.folder))
    table("placements",placements(args.folder))
    table("schedules",schedules(args.folder))
    table("choices",choices(args.folder))
