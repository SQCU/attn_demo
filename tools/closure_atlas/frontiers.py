"""Read actual byte cuts, project a local time interval and measure the two neighborhoods.

Use the files from replay.sh on the media worker. The only source data for a
preview or edit is the independently decoded description. RGB and PCM bytes
from the capture enter only the error measurements.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from gzip import GzipFile
from hashlib import sha256
from os import environ
from pathlib import Path
from subprocess import run
import torch

from src.data.header import (Beam, ReleaseReader, ReleaseWriter, coefficient_events,
                             coefficient_matches, engram_keys, file_prefix, restrict_file,
                             video_fields)
from .neighborhoods import table, COUNTS
from .relations import tape
from .subjects import WIDTH, HEIGHT, FPS, HZ, FRAMES, STEP


def playable(root,name,rgb,pcm):
    audio = root/"audio.s16"
    audio.write_bytes(pcm)
    run([environ["FFMPEG"],"-v","error","-y","-f","rawvideo","-pixel_format","rgb24",
         "-s",f"{WIDTH}x{HEIGHT}","-framerate",str(FPS),"-i","-",
         "-f","s16le","-ar",str(HZ),"-ac","2","-i",str(audio),
         "-c:v","libx264","-preset","fast","-crf","12","-threads:v","4",
         "-vf","scale=out_color_matrix=bt709,format=yuv420p",
         "-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709",
         "-c:a","aac","-b:a","192k","-movflags","faststart",str(root/(name+".mp4"))],
        input=rgb,check=True)
    audio.unlink()


def errors(reference,data,channels):
    x = torch.frombuffer(bytearray(data),dtype=torch.uint8).view(FRAMES,-1,channels)
    changed = (reference.view_as(x)!=x).any(2)
    return changed.sum(1)


def chart(ledger,scene,doc,reader,ids):
    plan = doc.plan
    labels = dict(coefficient_events(doc,reader))
    for event,keys in engram_keys(reader,ids):
        s = plan.sections[event.section]
        p = keys.point
        coords = dict(p.coordinates)
        support = tuple(axis.support(coords[axis.name]) for axis in s.product.axes if axis.law=="fold")
        parent,role,v = keys.semantic
        ledger.writerow((scene,s.depth,event.section,event.site,event.start,event.stop,
                         labels[event],v,support,keys.serial,parent,role,keys.enclosure[-1],
                         int(plan.locate(p)==(event.section,event.site))))


def measure(root,scene):
    d = root/"frontiers"
    d.mkdir(exist_ok=True)
    tagged = ReleaseReader()
    complete = tagged.current
    full, = tape(root/"pub/full.u16.gz",tagged)
    published = ReleaseWriter().publish(full)
    raw = memoryview(published.wire)
    ids = memoryview(published.tokens)
    del published
    rgb = torch.from_file(str(root/"recovered.rgb"),dtype=torch.uint8,size=FRAMES*WIDTH*HEIGHT*3)
    pcm = torch.from_file(str(root/"recovered.s16"),dtype=torch.uint8,size=FRAMES*STEP*4)
    plan = full.plan
    # Only the original tape provides the cut offsets. The receiver sees
    # successive contiguous byte intervals, including the original header.
    edges = tuple(plan.cuts(full.payload,complete.cuts))
    print("first release",sha256(ids.cast("B")).hexdigest(),"digits",len(ids)-1,flush=True)
    del complete,tagged
    with ExitStack() as stack:
        stages = table(stack,d/"stages.tsv",
            "scene depth bytes ids sites windowCells binCount yCount xCount image motion audio "
            "equalRows sameLength rgbErrors pcmErrors frameRuns")
        observations = table(stack,d/"addresses.tsv",
            "scene depth section site start stop address value support serial parent role digit located")
        view = ReleaseReader(trace=1,trace_last=True)
        cursor = view.current
        start = 0
        for depth,end in edges:
            list(view.read(raw[start:end.octets]))
            start = end.octets
            prefix = file_prefix(cursor).baseline()
            counts = dict(I=0,M=0,A=0)
            extent = dict(time=0,bin=0,y=0,x=0)
            for s,r in zip(plan.sections,prefix.payload,strict=True):
                counts[s.family] += len(r)
                if s.family=="M" and s.depth<=depth:
                    for a,n in zip(s.product.axes,s.end):
                        extent[a.name] = max(extent[a.name],n)
            image,sound = video_fields(prefix)
            changes = errors(rgb,image,3)
            samples = errors(pcm,sound,4)
            pix = torch.frombuffer(bytearray(image),dtype=torch.uint8).view(FRAMES,-1)
            transitions = int((pix[1:]!=pix[:-1]).any(1).sum())
            stages.writerow((scene,depth,end.octets,end.ids-1,sum(counts.values()),*extent.values(),
                             *counts.values(),int(prefix==full.select(through=depth)),
                             int(cursor.position[0]==end.ids),int(changes.sum()),int(samples.sum()),
                             transitions+1))
            if depth!=edges[-1][0]:
                playable(d,"cut"+str(depth),image,sound)
            if end.octets<=2<<20:
                (d/f"cut{depth}.wire").write_bytes(raw[:end.octets])
            if end.ids<=100_000:
                (d/f"cut{depth}.u16").write_bytes(ids[:end.ids].cast("B"))
            print(depth,end.ids,end.octets,counts,transitions,flush=True)
            del prefix,image,sound,pix
        list(view.read(raw[start:]))
        chart(observations,scene,full,cursor,ids)
        print("resumed",cursor.complete()==full,flush=True)
        del view,raw,full
        full = cursor.complete()
        # A temporal beam independent of the spatial beams in the atlas.
        # Neither endpoint is a window or power-of-two boundary.
        lo,hi = 53,91
        beam = Beam(motion=((lo,hi),),sound=((0,FRAMES*STEP),))
        reduced = restrict_file(full,beam,base=0)
        tx = ReleaseWriter()
        other = tx.publish(reduced).tokens
        del reduced,full
        seal = tx.finish().tokens
        with (d/"time.u16.gz").open("wb") as f,GzipFile(filename="",mode="wb",fileobj=f,
                                                        compresslevel=1,mtime=0) as out:
            out.write(memoryview(other).cast("B"))
            out.write(memoryview(seal).cast("B"))
        rx = ReleaseReader()
        partial = rx.current
        recovered, = rx.consume(other)
        agreement,counts,_ = coefficient_matches(cursor,partial,ids,other,shared_history=True)
        joined = table(stack,d/"common.tsv","scene family stage "+" ".join(COUNTS))
        for s,row in zip(plan.sections,counts,strict=True):
            joined.writerow((scene,s.family,s.depth,*row))
        list(rx.consume(seal))
        print("edit closed",rx.closed,"end",len(seal),"ID",sha256(memoryview(other).cast("B")).hexdigest())
        total = len(other)+len(seal)
        del cursor,partial,rx,ids,other
        image,sound = video_fields(recovered)
        delta = errors(rgb,image,3)
        playable(d,"time",image,sound)
        timeline = table(stack,d/"time.tsv","scene lo hi ids prefix before inside after audio block16")
        timeline.writerow((scene,lo,hi,total,agreement,int(delta[:lo].sum()),
                           int(delta[lo:hi].sum()),int(delta[hi:].sum()),int(errors(pcm,sound,4).sum()),
                           agreement//16*16))
        print("time",lo,hi,agreement,int(delta[lo:hi].sum()),int(delta.sum()),flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("scene",type=int)
    cli.add_argument("root",type=Path)
    a = cli.parse_args()
    measure(a.root,a.scene)
