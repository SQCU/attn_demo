"""A file inverse. Takes only .cl or .cl.gz, never original media or a beam.

The compressed format is a byte sequence from ReleaseWriter.
Gzip is outer storage only. The grammar, including the horizon seal, is
sufficient to find every interval. No timestamps or lengths are read from
the measurement tables. Re-encoding here is only for canonicality evidence.
"""
from argparse import ArgumentParser
from csv import writer
from gzip import open as unzip
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from src.data.header import (
    ReleaseReader, ReleaseWriter, Video, coefficient_events,
    file_prefix, file_reader, video_fields, jpeg_preview,
)


def table(file):
    return writer(file,delimiter="\t",lineterminator="\n")


def control_bytes(reader,end):
    """Metadata and placement through a completed support or section cut."""
    return reader.header_end+sum(s.support_end-s.start for s in reader.stages if s.support_end<=end)


def event_rows(doc,read,ids,offset=0):
    """Committed endpoints of occupied sections, in the actual tape's coordinates."""
    for event,name in coefficient_events(doc,read):
        start,stop = event.start,event.stop
        yield (event.section,start+offset,stop+offset,event.site,
               event.value," ".join(map(str,ids[start:stop])),name)


def still(src,dest):
    ids = src.read_bytes()
    received = file_reader(trace=1,trace_last=True,retain=False).read(ids)
    doc = received.complete()
    decoded = doc.render() if dest.name=="full" else jpeg_preview(doc)
    dest.with_suffix(".jpg").write_bytes(decoded)
    header = received.cuts[0]
    levels = ["dc","two","four"]
    with dest.with_suffix(".jpeg.tsv").open("w") as f:
        out = table(f)
        out.writerow(("kind","endID","wireBytes","sites","digits","header"))
        out.writerow(("metadata and first support",header.octets,header.octets,0,header.octets,header.octets))
        # A cut is over the complete stage across all component roots.
        previous = header.octets
        for depth,cut in doc.plan.cuts(doc.payload,received.cuts):
            n = sum(len(r) for s,r in zip(doc.plan.sections,doc.payload,strict=True) if s.depth==depth)
            size = 1<<depth
            out.writerow((f"DCT through {size}×{size}",cut.octets,cut.octets,n,cut.octets-previous,
                          control_bytes(received,cut.octets)))
            previous = cut.octets
            if depth<3 and dest.name=="full":
                receiver = file_reader(retain=False).read(memoryview(ids)[:cut.octets])
                coarse = file_prefix(receiver).baseline().select(through=depth)
                (dest.parent/(levels[depth]+".jpg")).write_bytes(jpeg_preview(coarse))
        end = received.cuts[-1]
        out.writerow(("end",end.octets,end.octets,0,end.octets-cut.octets,control_bytes(received,end.octets)))
    with dest.with_suffix(".dct.tsv").open("w") as f:
        out = table(f)
        out.writerow(("section","start","stop","site","value","IDs","address"))
        out.writerows(event_rows(doc,received,ids))
    counts = received.header_counts
    canonical = ids==doc.encode().wire if received.version==3 else "CL2-import"
    print(f"JPEG {dest.name} ids={len(ids)} wire={received.position} "
          f"first_support_end={header.octets} changed={counts.changed}/{counts.fields} "
          f"edits={counts.edits}/{counts.octets} canonical={canonical} "
          f"sha256={sha256(decoded).hexdigest()}",flush=True)


def movie(src,dest):
    # Keep only the current publication for byte-attributed observations.
    # A migrated CL2 record and its CL3 spelling can have different offsets.
    rx,tx = ReleaseReader(trace=1,trace_last=True,retain=True),ReleaseWriter()
    raw,again = sha256(),sha256()
    rgb_hash,pcm_hash = sha256(),sha256()
    count = instants = ids = wire = header_digits = 0
    cursor = rx.current
    with (unzip(src,"rb") as incoming, dest.with_suffix(".rgb").open("wb") as frames,
          dest.with_suffix(".s16").open("wb") as sound, dest.with_suffix(".tsv").open("w") as ledger,
          dest.with_suffix(".events.tsv").open("w") as traces):
        stats,events = table(ledger),table(traces)
        stats.writerow(("start","frames","samples","startID","endID","header","wireBytes",
                        "fields","changes","octets","edits","image","motion","sound"))
        events.writerow(("startFrame","section","start","stop","site","value","IDs","address"))
        while block := incoming.read(1<<20):
            raw.update(block)
            for doc in rx.read(block):
                image,pcm = video_fields(doc)
                frames.write(image)
                sound.write(pcm)
                rgb_hash.update(image)
                pcm_hash.update(pcm)
                info = Video.read(doc.layout)
                audio = info.audio(doc.fields)
                if count==0:
                    print(f"layout {info} {audio}",flush=True)
                p = tx.publish(doc)
                again.update(memoryview(p.wire).cast("B"))
                sites = dict(I=0,M=0,A=0)
                for r,section in zip(doc.payload,doc.plan.sections,strict=True):
                    sites[section.family] += len(r)
                h = cursor.header_counts
                end = ids+cursor.position
                control = control_bytes(cursor,cursor.position)
                stats.writerow((instants,info.frames,info.audio_frames,ids,end,
                                control,cursor.position,h.fields,h.changed,h.octets,h.edits,
                                sites["I"],sites["M"],sites["A"]))
                events.writerows((instants,*row) for row in event_rows(doc,cursor,cursor.wire,ids))
                ids = end
                header_digits += control
                wire += cursor.position
                count += 1
                instants += info.frames
                cursor = rx.current
                del p,doc,image,pcm
        if not rx.closed:
            raise EOFError("stream ended before the horizon seal")
        seal = tx.finish()
        again.update(memoryview(seal.wire).cast("B"))
        ids += cursor.position
        wire += cursor.position
    canonical = raw.digest()==again.digest() if cursor.version==3 else "CL2-import"
    print(f"video {dest.name} frames={instants} releases={count} ids={ids} wire={wire} "
          f"header={header_digits} closed={rx.closed} canonical={canonical}")
    print("tokens",raw.hexdigest(),"replay",again.hexdigest())
    print("rgb",rgb_hash.hexdigest(),"pcm",pcm_hash.hexdigest(),flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("destination",type=Path,help="output stem without a suffix")
    args = cli.parse_args()
    args.destination.parent.mkdir(exist_ok=True,parents=True)
    now = perf_counter()
    if args.source.suffix==".gz":
        movie(args.source,args.destination)
    else:
        still(args.source,args.destination)
    print("elapsed",round(perf_counter()-now,3))


if __name__=="__main__":
    main()
