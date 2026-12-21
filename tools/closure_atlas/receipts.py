"""Reduce publication ledgers to small, local-file-readable display tables."""
from argparse import ArgumentParser
from csv import DictReader, writer
from pathlib import Path
from re import search

from src.data.header import file_prefix, file_reader
from .subjects import SCENES


def rows(path):
    with path.open() as f:
        return list(DictReader(f,delimiter="\t"))


def table(path,columns,data):
    with path.open("w") as f:
        out = writer(f,delimiter="\t",lineterminator="\n")
        out.writerow(columns.split())
        out.writerows(data)


def costs(scene,root,source):
    folder = root/scene/source
    whole,*levels = rows(folder/"records.tsv")
    if source=="film":
        actual = [int(row["bytes"]) for row in rows(folder/"stages.tsv")]
    else:
        actual = [int(row["wireBytes"]) for row in rows(folder/"full.jpeg.tsv")
                  if row["kind"].startswith("DCT")]
    values = count = size = 0
    for edge,row in zip(actual,levels,strict=True):
        size += int(row["full"])
        count += int(row["leftSites"])
        values += int(row["full"])-int(row["fullSupportEnd"])
        yield (scene,source,row["throughLevel"],count,edge,size,values,edge-values,
               size-values,int(whole["fullSupportEnd"])+values==edge)


def histories(scene,root):
    data = (root/scene/"releases.log").read_text().splitlines()
    image,audio = (row.split()[0] for row in data[:2])
    for i,mode in enumerate(("whole","long","short")):
        steps,counts,fields = data[2+3*i:5+3*i]
        frames = tuple(map(int,steps.partition("[")[2].partition("]")[0].split(",")))
        ok,total = map(int,steps.split("exact_and_canonical=")[1].split()[0].split("/"))
        sizes = tuple(map(int,counts.partition("[")[2].partition("]")[0].split(",")))
        _,x,_,y = fields.split()
        yield (scene,mode,total,min(frames),max(frames),sum(frames),ok,steps.endswith("closed=True"),
               image==x,audio==y,sum(sizes),counts.rsplit("=",1)[1])


def pairs(scene,root,source):
    folder = root/scene/source
    whole,levels = rows(folder/"prefix.tsv")
    all_rows = rows(folder/"records.tsv")
    for record in (whole,levels):
        mask = [row for row in all_rows if row["mode"]==record["mode"]]
        counts = [sum(int(row[k]) for row in mask) for k in
                  ("common","prefixSites","value","spelling","last","serial3","mixed3","before3")]
        yield (scene,source,record["mode"],record["full"],record["edited"],record["prefix"],
               record["block16"],*counts,record["exactFull"],record["exactEdited"],record["closed"])


def container(folder):
    lines = (folder/"track/replay.txt").read_text().splitlines()
    before,after,wire = (row.split()[0] for row in lines[-7:-4])
    source,_,encoded = (int(row.split()[0]) for row in lines[-4:-1])
    return (folder.name,source,encoded,*(int(row.split()[1]) for row in lines[2:4]),
            before==after,before,wire)


def meter_steps(root):
    """Read the two small physical records one byte at a time in the actual core."""
    for key in ("meter","changed"):
        data = (root/"records"/(key+".cl")).read_bytes()
        rx = file_reader(trace=None,retain=False)
        for stop in range(len(data)+1):
            if stop:
                rx.read(data[stop-1:stop])
            question = rx.question or ("end","-",None,None,None)
            settled = rx.support_end is not None
            runs = rx.runs(0) if settled else ()
            sites = " ".join(str(i) for first,end in runs for i in range(first,end))
            events = " ".join(str(e.value) for e in rx.events)
            yield (key,stop,bytes(rx.serial).hex(" "),int(rx.partial_integer),
                   int(rx.metadata_support_end is not None),int(rx.header_end is not None),
                   int(settled),int(settled and file_prefix(rx).sealed),sites,events or "-",
                   *("-" if v is None else v for v in question))


def publish(root):
    names = [f"{n+1:02d}" for n,_ in enumerate(SCENES)]
    def both(operation):
        for name in names:
            for source in ("photo","film"):
                yield from operation(name,root,source)
    table(root/"cuts.tsv","scene source level sites whole levels values wholeOverhead levelOverhead observed",
          both(costs))
    table(root/"matches.tsv","scene source mode full edited prefix block16 common prefixSites value "
          "spelling last serial3 mixed3 before3 exactFull exactEdited closed",both(pairs))
    table(root/"histories.tsv","scene mode releases min max instants exact closed equalRGB equalPCM metadata bytes",
          (row for name in names for row in histories(name,root)))
    table(root/"tracks.tsv","scene source encoded video audio exact sha256 wireSHA256",
          (container(root/name) for name in names))
    table(root/"steps.tsv","file received suffix partialInteger headerSupport header bodySupport "
          "sealed sites committed scope operation owner anchor digit",meter_steps(root))
    columns = tuple(rows(root/names[0]/"cost.tsv")[0])
    table(root/"costs.tsv","scene "+" ".join(columns),
          ((name,*(row[k] for k in columns)) for name in names for row in rows(root/name/"cost.tsv")))
    def measurements():
        for name,scene in zip(names,SCENES):
            folder = root/name
            raw = (folder/"film/motion-passes.log").read_text()
            times = search(r"([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys",raw).groups()
            rss = search(r"(\d+)\s+maximum resident set size",raw)[1]
            timeslices = (folder/"film/prefixes.txt").read_text().splitlines()[1:]
            equal = sum(x.split()[3]==x.split()[4] for x in timeslices)
            stages = rows(folder/"film/stages.tsv")
            source = rows(folder/"sources.tsv")
            masks = rows(folder/"occupancy.tsv")
            jpeg,pcm = (folder/"stills.log").read_text().splitlines()[-4::2]
            inverse = (folder/"stills.log").read_text().splitlines()[-3::2]
            matches = sum(row["sha256"]==row["inverseSHA256"] for row in source)
            spent = sum(int(row["wrongValue"])+int(row["missing"])+int(row["invented"]) for row in masks)
            region, = rows(folder/"film/time.tsv")
            yield (name,scene.title,scene.a.name,equal,matches,
                   jpeg.split()[0]==inverse[0].split()[0],pcm.split()[0]==inverse[1].split()[0],
                   sum(row["equalRows"]=="1" and row["sameLength"]=="1" for row in stages),
                   len(stages),spent,region["inside"],region["audio"],*times,rss)
    table(root/"scenes.tsv","scene title subject identicalCuts equalSources jpeg wave equalLevels levels "
          "rowDiscrepancies protectedPixelErrors audioErrors seconds cpu system rss",measurements())
    with (root/"receipts.js").open("w") as out:
        print("// Recorded observations for the offline viewer. Regenerate with tools.closure_atlas.receipts.",file=out)
        print("const receipts = {",file=out)
        for key in ("scenes","cuts","matches","histories","costs","tracks","steps","records/records"):
            body = (root/(key+".tsv")).read_text()
            print(f"  {Path(key).name}: {body!r},",file=out)
        for key in ("meter","changed"):
            print(f"  {key}: {(root/'records'/(key+'.cl')).read_bytes().hex()!r},",file=out)
        print("}",file=out)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    publish(cli.parse_args().root)
