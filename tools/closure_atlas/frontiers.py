"""Distinguish reordering existing sections from changing actual transform support."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from src.data.header import Video, coefficient_events, file_reader, video_fields
from .neighborhoods import rows, table
from .subjects import FRAMES, PCM, RGB
from .time_support import video


def order_only(scene,root,stack):
    # Keep the published sections as indivisible strings. Price a permutation
    # of those strings only. No framing or new temporal atom is implied.
    costs = {}
    for row in rows(root/"section-costs.tsv"):
        if row["kind"]=="movie" and row["view"]=="full":
            by_depth = costs.setdefault(int(row["frame"]),Counter())
            depth = int(row["level"]) if row["part"]!="end" else 10
            by_depth[depth] += int(row["ids"])
    split = next(t for t in costs if t>=63)
    out = table(stack,root/"order-only.tsv",
                "scene edit frame family depth groupStart groupEnd prefix beforeRemoved beforeAdded reordered targetIDs")
    for edit in rows(root/"isolated.tsv"):
        start = int(edit["frame"])
        level = int(edit["section"].split()[-1])
        original = int(edit["prefix"])
        for label,lo,hi in (("two",0,split) if start<split else ("two",split,FRAMES),
                            ("all",0,FRAMES)):
            # Within the group, headers precede stages, stage precedes root.
            # No earlier or later group changes its total cost.
            removed = sum(n for t,c in costs.items() if lo<=t<start
                          for d,n in c.items() if d>level)
            added = sum(n for t,c in costs.items() if start<t<hi
                        for d,n in c.items() if d<level)
            out.writerow((scene,edit["when"],start,edit["family"],level,lo,hi,original,
                          removed,added,original-removed+added,edit["targetIDs"]))
    return split


def observe(scene,root):
    with ExitStack() as stack:
        split = order_only(scene,root,stack)
        out = table(stack,root/"joint-support.tsv",
                    "scene mode start frames exact scale imageIDs motionIDs audioIDs bodyIDs through5 "
                    "motionSites motionPossible rootSites rootPossible firstAddress")
        for label,lengths in (("two",(split,FRAMES-split)),("all",(FRAMES,))):
            start = 0
            with (root/"input.rgb").open("rb") as image,(root/"input.s16").open("rb") as sound:
                for n in lengths:
                    rgb,pcm = image.read(n*RGB),sound.read(n*PCM)
                    doc = video(rgb,n,pcm=pcm)
                    info = Video.read(doc.layout)
                    parts = tuple((s.family,s.depth,s.shape) for s in doc.plan.sections)
                    io = file_reader(retain=False,trace=1).write(doc)
                    first = next((label for e,label in coefficient_events(doc,io) if parts[e.section][0]=="M"),"empty")
                    previous = io.cuts[0].ids
                    digits = Counter()
                    cuts = iter(io.cuts[1:])
                    for (family,d,shape),relation in zip(parts,doc.payload,strict=True):
                        end = next(cuts).ids if len(relation) else previous
                        digits[family] += end-previous
                        if d<=5:
                            digits["outer"] += end-previous
                        if family=="M":
                            digits["sites"] += len(relation)
                            digits["domain"] += shape[0]
                            if d==0:
                                digits["root"] += len(relation)
                                digits["rootDomain"] += shape[0]
                        previous = end
                    exact = video_fields(doc)==(rgb,pcm)
                    total = io.position[0]-io.cuts[0].ids
                    out.writerow((scene,label,start,n,int(exact),info.scale,digits["I"],digits["M"],
                                  digits["A"],total,digits["outer"],digits["sites"],digits["domain"],
                                  digits["root"],digits["rootDomain"],first))
                    print(scene,label,start,n,exact,total,digits["outer"],first,flush=True)
                    start += n
                    del io,doc,relation


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scene",type=int)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    observe(args.scene,args.root)
