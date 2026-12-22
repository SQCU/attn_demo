"""Index an interleaved release of whole documents in concatenated source bundles.

Supply the original manifest directory and the order of the bundles in the
file. Only the indices are opened. The tapes index is an independent record
for comparison after delivery. LLVM charts live under the output's charts/.
"""
from argparse import ArgumentParser
from csv import DictReader, DictWriter
from itertools import zip_longest
from pathlib import Path


def read(path):
    with path.open() as f:
        return list(DictReader(f,delimiter="\t"))


def write(path,fields,rows):
    with path.open("w") as f:
        out = DictWriter(f,fieldnames=fields,delimiter="\t",lineterminator="\n",extrasaction="ignore")
        out.writeheader()
        out.writerows(rows)


def select(folder,output,kinds):
    layout,streams,refs = [],[],{}
    first = 0
    for phase,kind in enumerate(kinds):
        rows = read(folder/f"{kind}.tsv")
        tapes = read(folder/f"{kind}-tapes.tsv")
        base = first
        chosen = []
        selected = 0
        for i,row in enumerate(rows):
            size = int(row["physical_bytes"])
            if i%len(kinds)==phase:
                row.update(physical_offset=first,source_kind=kind)
                if row.get("chart"):
                    row["chart"] = "charts/"+row["chart"]
                chosen.append(row)
                selected += size
            first += size
        layout.append(dict(kind=kind,base=base,physical_bytes=first-base,documents=len(rows),
                           selected=len(chosen),selected_bytes=selected))
        streams.append(chosen)
        refs.update((r["file"],r) for r in tapes)
    releases = [r for group in zip_longest(*streams) for r in group if r is not None]
    output.mkdir(exist_ok=True)
    fields = ("file physical_offset physical_bytes source_sha256 source_kind "
              "chart chart_sha256 stride width height fps rate frames").split()
    write(output/"sources.tsv",fields,releases)
    write(output/"layout.tsv",layout[0].keys(),layout)
    write(output/"tapes.tsv",tapes[0].keys(),(refs[r["file"]] for r in releases))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("kinds",nargs="+")
    args = cli.parse_args()
    select(args.folder,args.output,args.kinds)
