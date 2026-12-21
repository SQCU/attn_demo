"""A file inverse. Takes only .u16 or .u16.gz, never original media or a beam.

The compressed format is a sequence of uint16 IDs from ReleaseWriter.
Gzip is outer storage only. The grammar, including the horizon seal, is
sufficient to find every interval. No timestamps or lengths are read from
the measurement tables. Re-encoding here is only for canonicality evidence.
"""
from argparse import ArgumentParser
from array import array
from csv import writer
from gzip import open as unzip
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from src.data.header import (
    ReleaseReader, ReleaseWriter, Video, coefficient_events, decode_tokens,
    file_prefix, file_reader, video_fields, jpeg_preview,
)


def table(file):
    return writer(file,delimiter="\t",lineterminator="\n")


def event_rows(doc,read,ids,offset=0):
    """Committed endpoints of occupied sections, in the actual tape's coordinates."""
    for event,name in coefficient_events(doc,read):
        start,stop = event.start-int(offset>0),event.stop-int(offset>0)
        yield (event.section,start+offset,stop+offset,event.site,
               event.value," ".join(map(str,ids[start:stop])),name)


def still(src,dest):
    ids = array("H",src.read_bytes())
    doc = decode_tokens(ids)
    decoded = doc.render() if dest.name=="full" else jpeg_preview(doc)
    dest.with_suffix(".jpg").write_bytes(decoded)
    written = doc.encode(trace=1,trace_last=True)
    header = written.cuts[0]
    levels = ["dc","two","four"]
    with dest.with_suffix(".jpeg.tsv").open("w") as f:
        out = table(f)
        out.writerow(("kind","endID","wireBytes","sites","digits"))
        out.writerow(("header",header.ids,header.octets,0,header.ids-1))
        # A cut is over the complete stage across all component roots.
        cuts = iter(written.cuts[1:])
        cut = header
        for depth in range(4):
            previous,n = cut.ids,0
            for s,r in zip(doc.plan.sections,doc.payload,strict=True):
                if s.depth==depth and r:
                    cut = next(cuts)
                    n += len(r)
            size = 1<<depth
            out.writerow((f"DCT through {size}×{size}",cut.ids,cut.octets,n,cut.ids-previous))
            if depth<3 and dest.name=="full":
                receiver = file_reader(retain=False).consume(memoryview(ids)[1:cut.ids])
                coarse = file_prefix(receiver).baseline()
                (dest.parent/(levels[depth]+".jpg")).write_bytes(jpeg_preview(coarse))
        end = written.cuts[-1]
        out.writerow(("end",end.ids,end.octets,0,end.ids-cut.ids))
    with dest.with_suffix(".dct.tsv").open("w") as f:
        out = table(f)
        out.writerow(("section","start","stop","site","value","IDs","address"))
        out.writerows(event_rows(doc,written,ids))
    counts = written.header_counts
    print(f"JPEG {dest.name} ids={len(ids)-1} wire={written.position[1]} "
          f"header={header.ids-1} changed={counts.changed}/{counts.fields} "
          f"edits={counts.edits}/{counts.octets} canonical={ids==written.tokens} "
          f"sha256={sha256(decoded).hexdigest()}",flush=True)


def movie(src,dest):
    rx,tx = ReleaseReader(trace=1,trace_last=True),ReleaseWriter()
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
            for doc in rx.consume(memoryview(block).cast("H")):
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
                again.update(memoryview(p.tokens).cast("B"))
                sites = dict(I=0,M=0,A=0)
                for r,section in zip(doc.payload,doc.plan.sections,strict=True):
                    sites[section.family] += len(r)
                h = cursor.header_counts
                end = ids+len(p.tokens)
                stats.writerow((instants,info.frames,info.audio_frames,ids+int(count==0),end,
                                p.header_digits,len(p.wire),h.fields,h.changed,h.octets,h.edits,
                                sites["I"],sites["M"],sites["A"]))
                # Cursor offsets are local and include one virtual start for
                # each release. Only the very first one lives on the tape.
                events.writerows((instants,*row) for row in event_rows(doc,cursor,p.tokens,ids))
                ids = end
                header_digits += p.header_digits
                wire += len(p.wire)
                count += 1
                instants += info.frames
                cursor = rx.current
                del p,doc,image,pcm
        if not rx.closed:
            raise EOFError("stream ended before the horizon seal")
        seal = tx.finish()
        again.update(memoryview(seal.tokens).cast("B"))
        ids += len(seal.tokens)-1
        wire += len(seal.wire)
    print(f"video {dest.name} frames={instants} releases={count} ids={ids} wire={wire} "
          f"header={header_digits} closed={rx.closed} canonical={raw.digest()==again.digest()}")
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
