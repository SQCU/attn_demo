"""Take full-resolution RGB and PCM from a decoded movie and a 4:4:4 JPEG.

This process only writes the observations and token tapes. Playback and
measurements run separately, so the inverse has no renderer or source input.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from gzip import GzipFile
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image

from src.data.header import Beam, ReleaseWriter, analyze_file, restrict_file
from tools.enclosure_releases import groups
from .subjects import FPS, FRAMES, HEIGHT, HZ, PCM, RGB, SCENES, SELECTIONS, STILL, WIDTH


def jpeg(src, scene, directory):
    """Keep the DC square everywhere. Fine coefficients follow selected blocks."""
    doc = analyze_file(src,"jpeg")
    for key in (*SELECTIONS,"both"):
        view = doc
        if key!="full":
            areas = (scene.a,scene.b) if key=="both" else (getattr(scene,key),)
            view = restrict_file(doc,Beam(rectangles=tuple(s.rect for s in areas)),base=0)
        digits = view.encode().tokens
        (directory/f"{key}.u16").write_bytes(memoryview(digits).cast("B"))


def movie(rgb, pcm, scene, lengths, directory):
    writers = {key:ReleaseWriter() for key in SELECTIONS}
    totals = dict.fromkeys(writers,-1)
    start = 0
    with ExitStack() as stack:
        tapes = {}
        for key in writers:
            out = stack.enter_context((directory/f"{key}.u16.gz").open("wb"))
            tapes[key] = stack.enter_context(GzipFile(filename="",mode="wb",fileobj=out,
                                                    compresslevel=1,mtime=0))

        def record(key,publication):
            totals[key] += len(publication.tokens)
            tapes[key].write(memoryview(publication.tokens).cast("B"))

        for n in lengths:
            data = rgb.read(n*RGB)+pcm.read(n*PCM)
            if len(data)!=n*(RGB+PCM):
                raise EOFError("incomplete RGB or PCM field")
            full = analyze_file(data,"video",width=WIDTH,height=HEIGHT,
                                frames=n,fps=FPS,rate=HZ,channels=2)
            record("full",writers["full"].publish(full))
            for key in ("a","b"):
                view = restrict_file(full,scene.beam(key,start,n),base=5)
                record(key,writers[key].publish(view))
                del view
            del full,data
            start += n
            print(f"{start} instants",*totals.values(),flush=True)
        for key,tx in writers.items():
            record(key,tx.finish())
        if rgb.read(1) or pcm.read(1):
            raise ValueError("media extends beyond the declared interval")
    return totals


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("number",type=int,choices=range(1,len(SCENES)+1))
    cli.add_argument("rgb",type=Path)
    cli.add_argument("pcm",type=Path)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--still",type=Path,help="independently exported JPEG at the chosen moment")
    cli.add_argument("--availability",choices=("aot","low","high"),default="aot",
                     help="one complete buffer or simulated 63–128 / 3–7 frame releases")
    args = cli.parse_args()
    now = perf_counter()
    scene = SCENES[args.number-1]
    args.dest.mkdir(parents=True,exist_ok=True)
    with args.rgb.open("rb") as video,args.pcm.open("rb") as audio:
        if args.still:
            original = args.still.read_bytes()
        else:
            video.seek(RGB*STILL)
            field = Image.frombytes("RGB",(WIDTH,HEIGHT),video.read(RGB))
            buf = BytesIO()
            field.save(buf,format="JPEG",quality=92,subsampling=0,optimize=False)
            original = buf.getvalue()
            video.seek(0)
        (args.dest/"input.jpg").write_bytes(original)
        jpeg(original,scene,args.dest)
        lengths = groups(FRAMES,300+args.number,args.availability)
        counts = movie(video,audio,scene,lengths,args.dest)
    print("digits including horizon",counts,"elapsed",round(perf_counter()-now,3))


if __name__=="__main__":
    main()
