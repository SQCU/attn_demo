"""Count the occupied coefficient sets of independently decoded views.

Each relation is sorted by its section-local ordinal. The native merge
needs two iterators and two counters. No grid of possible sites is built.
"""
from argparse import ArgumentParser
from collections import Counter
from csv import writer
from gzip import open as unzip
from pathlib import Path
from time import perf_counter

from src.data.header import (
    Beam, ReleaseReader, Video, analyze_file, decode_tokens, restrict_file,
)
from .subjects import FPS, HEIGHT, HZ, PCM, RGB, SCENES, SELECTIONS, WIDTH


def tape(path,reader=None):
    rx = reader if reader is not None else ReleaseReader()
    with unzip(path,"rb") as f:
        while block := f.read(1<<20):
            yield from rx.consume(memoryview(block).cast("H"))
    if not rx.closed:
        raise EOFError("missing final release seal")


def fields(src):
    for key in (*SELECTIONS,"both"):
        yield decode_tokens(memoryview((src/f"{key}.u16").read_bytes()).cast("H"))


def differences(expected,observed):
    overlap,different = expected.overlap(observed)
    return len(expected)-overlap,len(observed)-overlap,different


def inspect(out,totals,original,full,a,b,scene,start=0,union=None):
    if full.kind=="jpeg":
        names = ("DCT",)*len(full.payload)
        expected = tuple(restrict_file(original,Beam(rectangles=(s.rect,))) for s in (scene.a,scene.b))
    else:
        info = Video.read(full.layout)
        names = tuple(s.family for s in full.plan.sections)
        expected = tuple(restrict_file(original,scene.beam(key,start,info.frames),base=5)
                         for key in ("a","b"))
    views = full,a,b
    header_changes = sum(doc[:3]!=original[:3] for doc in views)
    for j,(name,src,f,left,right,l0,r0) in enumerate(zip(
            names,original.payload,*(doc.payload for doc in (*views,*expected)),strict=True)):
        shared,diverged = left.overlap(right)
        a_only,b_only = len(left)-shared,len(right)-shared
        omitted = len(f)-shared-a_only-b_only
        _,a_extra,a_changed = differences(f,left)
        _,b_extra,b_changed = differences(f,right)
        missed,added,changed = differences(src,f)
        for ref,decoded in ((l0,left),(r0,right)):
            x,y,z = differences(ref,decoded)
            missed+=x
            added+=y
            changed+=z
        if union is not None:
            u = union.payload[j]
            # A and B must both be subsets of their requested union. Record
            # the actual discrepancies independently of cardinality.
            for child in (left,right):
                x,_,z = differences(child,u)
                missed+=x
                changed+=z
            added+=max(0,len(u)-shared-a_only-b_only)
        values = dict(full=len(f),shared=shared,aOnly=a_only,bOnly=b_only,neither=omitted,
                      headerChanges=header_changes,missing=missed,invented=added,
                      wrongValue=changed,outsideFull=a_extra+b_extra,
                      changedFromFull=a_changed+b_changed,changedOnIntersection=diverged)
        if not totals:
            out.writerow(("kind","start","section","family",*values))
        out.writerow((full.kind,start,j,name,*values.values()))
        totals.update(values)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("number",type=int,choices=range(1,len(SCENES)+1))
    p.add_argument("root",type=Path)
    args = p.parse_args()
    scene = SCENES[args.number-1]
    root = args.root
    src = root/"pub"
    start,totals = 0,Counter()
    now = perf_counter()
    with ((root/"decoded"/"occupancy.tsv").open("w") as f,
          (root/"recovered.rgb").open("rb") as rgb,(root/"recovered.s16").open("rb") as pcm):
        out = writer(f,delimiter="\t",lineterminator="\n")
        full,left,right,union = fields(src)
        photo = analyze_file((src/"input.jpg").read_bytes(),"jpeg")
        inspect(out,totals,photo,full,left,right,scene,union=union)
        tapes = tuple(tape(src/f"{key}.u16.gz") for key in SELECTIONS)
        for full,left,right in zip(*tapes,strict=True):
            n = Video.read(full.layout).frames
            original = analyze_file(rgb.read(RGB*n)+pcm.read(PCM*n),"video",width=WIDTH,height=HEIGHT,
                                    frames=n,fps=FPS,rate=HZ,channels=2)
            inspect(out,totals,original,full,left,right,scene,start)
            start += n
            del original,full,left,right
    print(scene.title,start,"frames",dict(totals),"elapsed",round(perf_counter()-now,3))


if __name__=="__main__":
    main()
