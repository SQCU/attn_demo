"""Field observations from saved, independently decoded media."""
from argparse import ArgumentParser
from csv import DictReader,writer
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch

from src.data.header import ReleaseReader, ReleaseWriter, analyze_file, video_fields
from .subjects import FRAMES, WIDTH, HEIGHT, FPS, HZ, PCM, RGB, STEP, SCENES, SELECTIONS


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def jpeg(path):
    with Image.open(path) as src:
        return torch.frombuffer(bytearray(src.convert("RGB").tobytes()),dtype=torch.uint8).reshape(
            1,HEIGHT,WIDTH,3)


def mapped(path,dtype,*shape):
    return torch.from_file(str(path),dtype=dtype,
                           size=path.stat().st_size//dtype.itemsize).view(*shape)


def picture(x,y,scene):
    """Changed RGB pixels, measured for both apertures and over the entire field."""
    def area(delta,subject):
        top,left,bottom,right = subject.rect
        return delta[:,top:bottom,left:right].sum((1,2))
    blocks = []
    for src,rec in zip(x.split(8),y.split(8)):
        changed = (src!=rec).any(-1)
        blocks.append(torch.stack((area(changed,scene.a),area(changed,scene.b),
                                   changed.sum((1,2))),1))
    return torch.cat(blocks)


def sound(x,y):
    changed = (x!=y).any(-1)
    return changed.reshape(2,-1).sum(1).tolist()


def rows(path):
    with path.open() as f:
        return list(DictReader(f,delimiter="\t"))


def mpeg_inverse(src,lengths):
    """A second round trip, this time starting at the MPEG-2 decoder output."""
    tx,rx = ReleaseWriter(),ReleaseReader()
    digits,wire,exact = -1,0,0
    with (src.with_suffix(".mpg.rgb").open("rb") as rgb,
          src.with_suffix(".mpg.s16").open("rb") as pcm):
        for n in lengths:
            image,audio = rgb.read(n*RGB),pcm.read(n*PCM)
            doc = analyze_file(image+audio,"video",width=WIDTH,height=HEIGHT,
                               frames=n,fps=FPS,rate=HZ,channels=2)
            p = tx.publish(doc)
            del doc
            restored, = rx.consume(p.tokens)
            exact += video_fields(restored)==(image,audio)
            digits += len(p.tokens)
            wire += len(p.wire)
            del p,restored
        all_read = not rgb.read(1) and not pcm.read(1)
    end = tx.finish()
    list(rx.consume(end.tokens))
    return (exact,len(lengths),digits+len(end.tokens),wire+len(end.wire),rx.closed,all_read)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("number",type=int,choices=range(1,len(SCENES)+1))
    cli.add_argument("root",type=Path)
    cli.add_argument("--from-container",action="store_true",
                     help="start at decoded input.mp4 when the renderer was not run")
    args = cli.parse_args()
    scene = SCENES[args.number-1]
    root,d = args.root,args.root/"decoded"
    now = perf_counter()
    src_jpg = root/"pub/input.jpg"
    full_jpeg = jpeg(src_jpg)
    ref = root/("recovered" if args.from_container else "input")
    full_img = mapped(ref.with_suffix(".rgb"),torch.uint8,FRAMES,HEIGHT,WIDTH,3)
    full_pcm = mapped(ref.with_suffix(".s16"),torch.int16,FRAMES*STEP,2)
    with (d/"fields.tsv").open("w") as f,(d/"frames.tsv").open("w") as g:
        stats = writer(f,delimiter="\t",lineterminator="\n")
        video = writer(g,delimiter="\t",lineterminator="\n")
        stats.writerow(("kind","view","ids","header","wire","pixelsA","pixelsB","pixelsTotal",
                        "samplesA","samplesB","pixSHA256","pcmSHA256"))
        video.writerow(("view","frame","pixelsA","pixelsB","pixelsTotal"))
        for key in (*SELECTIONS,"both","dc","two","four"):
            file = d/(key+".jpg")
            changes = picture(full_jpeg,jpeg(file),scene)[0].tolist()
            if key in ("dc","two","four"):
                ledger = rows(d/"full.jpeg.tsv")
                end = ledger[1+("dc","two","four").index(key)]
            else:
                ledger = rows(d/(key+".jpeg.tsv"))
                end = ledger[-1]
            stats.writerow(("jpeg",key,int(end["endID"])-1,ledger[0]["digits"],end["wireBytes"],
                            *changes,"","",digest(file),"-"))
        for key in SELECTIONS:
            stem = d/key
            ledger = rows(stem.with_suffix(".tsv"))
            img = mapped(stem.with_suffix(".rgb"),torch.uint8,FRAMES,HEIGHT,WIDTH,3)
            pcm = mapped(stem.with_suffix(".s16"),torch.int16,FRAMES*STEP,2)
            changes = picture(full_img,img,scene)
            video.writerows((key,i,*vals) for i,vals in enumerate(changes.tolist()))
            # Each stream has one input-only BOS and one one-digit horizon seal.
            ids = int(ledger[-1]["endID"])
            header = sum(int(r["header"]) for r in ledger)
            wire = sum(int(r["wireBytes"]) for r in ledger)+1
            stats.writerow(("movie",key,ids,header,wire,*changes.sum(0).tolist(),*sound(full_pcm,pcm),
                            digest(stem.with_suffix(".rgb")),digest(stem.with_suffix(".s16"))))
    with (d/"sources.tsv").open("w") as f:
        out = writer(f,delimiter="\t",lineterminator="\n")
        out.writerow(("input","sha256","inverse","inverseSHA256"))
        hops = [(src_jpg,d/"full.jpg")]
        if not args.from_container:
            hops += [(root/"input.rgb",root/"recovered.rgb"),(root/"input.s16",root/"recovered.s16")]
        hops += [(root/"recovered.rgb",d/"full.rgb"),(root/"recovered.s16",d/"full.s16")]
        for original,recovered in hops:
            out.writerow((original.name,digest(original),recovered.name,digest(recovered)))
    for row in rows(d/"fields.tsv"):
        if row["view"] in SELECTIONS:
            print(*(row[k] for k in ("kind","view","ids","pixelsA","pixelsB","pixelsTotal","samplesA","samplesB")))
    lengths = [int(r["frames"]) for r in rows(d/"full.tsv")]
    names = ("identical","releases","ids","wire","closed","consumed")
    with (d/"mpeg.tsv").open("w") as f:
        out = writer(f,delimiter="\t",lineterminator="\n")
        out.writerow(("file",*names,"rgbSHA256","pcmSHA256"))
        values = mpeg_inverse(d/"full",lengths)
        out.writerow(("full.mpg",*values,digest(d/"full.mpg.rgb"),digest(d/"full.mpg.s16")))
        print("MPEG-2",*values)
    print("elapsed",round(perf_counter()-now,3))


if __name__=="__main__":
    main()
