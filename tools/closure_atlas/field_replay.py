"""Recover literal files and re-acquired RGB and PCM from the scene archive."""
from argparse import ArgumentParser, Namespace
from csv import DictReader
from hashlib import sha256
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from src.data.header import (
    Span, decode_tokens, detokenize, file_reader, serialize, tokenize,
)
from tools.enclosure_releases import groups, present
from tools.enclosure_walk import example
from .equivalence import table
from .subjects import WIDTH, HEIGHT, FRAMES, HZ, FPS


def span_source(path,labels,kind):
    with labels.open() as f:
        spans = []
        for line in f:
            name,lo,hi,*pred = line.rstrip("\n").split("\t")
            spans.append(Span(name,int(lo),int(hi),tuple(map(int,pred))))
    raw = path.read_bytes()
    return raw,tokenize(raw,kind,spans=spans)


def observe(ledger,key,kind,raw,wire,spans=False):
    doc = decode_tokens(wire)
    restored = detokenize(wire,spans=spans)
    # Exercise transport on the same public bytes with no retained input tape.
    rx = file_reader(retain=False)
    data = memoryview(wire)
    for pos in range(0,len(data),4093):
        rx.read(data[pos:pos+4093])
    ledger.writerow((key,kind,len(raw),len(rx.stages),len(doc.payload),sum(map(len,doc.payload)),
                     int(restored!=raw),int(rx.complete()!=doc),int(serialize(doc)!=wire),
                     sha256(raw).hexdigest(),sha256(restored).hexdigest(),sha256(wire).hexdigest()))


def files(out):
    return table(out,"source kind bytes stages sections occupied inverseErrors chunkErrors replayErrors "
                     "sourceSHA256 inverseSHA256 wireSHA256")


def extract(ffmpeg,path,dest):
    rgb,sound = dest/"source.rgb",dest/"source.s16"
    run([ffmpeg,"-v","error","-nostdin","-y","-threads","1","-i",str(path),
         "-map","0:v","-pix_fmt","rgb24","-f","rawvideo",str(rgb),
         "-map","0:a","-f","s16le",str(sound)],check=True)
    return Namespace(rgb=rgb,pcm=sound,width=WIDTH,height=HEIGHT,frames=FRAMES,fps=FPS,
                     rate=HZ,samples=HZ//FPS)


def scenes(folder,out,ffmpeg,schedules):
    out.mkdir(parents=True,exist_ok=True)
    with ((out/"files.tsv").open("w") as f,(out/"scenes.tsv").open("w") as g,
          TemporaryDirectory() as tmp):
        raw = files(f)
        movies = table(g,"scene acquisition frames releases lengths releaseErrors closeErrors "
                         "rgbErrors pcmErrors rgbSHA256 pcmSHA256")
        for src in sorted(folder.glob("[0-9][0-9]")):
            key = src.name
            reference = folder/"bytes"/key
            image = (src/"input.jpg").read_bytes()
            observe(raw,key,"jpeg",image,tokenize(image,"jpeg"))
            video = src/"input.mp4"
            observe(raw,key,"mp4",*span_source(video,reference/"track/spans.tsv","mp4"),spans=True)
            f.flush()
            options = extract(ffmpeg,video,Path(tmp))
            with (reference/"sources.tsv").open() as refs:
                expected = {r["input"]:r["sha256"] for r in DictReader(refs,delimiter="\t")}
            for mode in schedules:
                counts = list(groups(FRAMES,42,mode))
                print(key,mode,flush=True)
                passed,closed,rgb,pcm = present(counts,options)
                movies.writerow((key,mode,sum(counts),len(counts),",".join(map(str,counts)),
                                  len(counts)-passed,int(not closed),int(rgb!=expected["recovered.rgb"]),
                                  int(pcm!=expected["recovered.s16"]),rgb,pcm))
                g.flush()


def sources(folder,out):
    short = folder/"bytes/short"
    llvm = folder/"bytes/llvm"
    image = dict(height=HEIGHT,width=WIDTH)
    audio = dict(channels=2,bits=16,rate=HZ)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"sources.tsv").open("w") as f:
        ledger = files(f)
        for name,kind,options in (
            (short/"source.txt","text",{}),
            (short/"image.rgb","image",image),
            (short/"short.pcm","pcm",audio),
            (folder/"01/full.wav","wav",{}),
            (short/"short.av","video",dict(**image,**audio,frames=5,fps=FPS)),
            (llvm/"score.bin","pc01",{}),
            # LLVM trace record from perform_score_module, six i32s and sixteen i8s.
            (llvm/"score.states","stack",dict(stride=6*4+16)),
        ):
            data = name.read_bytes()
            observe(ledger,name.name,kind,data,tokenize(data,kind,**options))
        guest = example()
        for key,kind,raw in (("implicit","in01",guest.implicit()),("shuffled","ex01",guest.explicit()),
                             ("octets","bytes",bytes(range(256))),("empty","bytes",b""),
                             ("literal","text","λ\0人🌐e\u0301".encode())):
            observe(ledger,key,kind,raw,tokenize(raw,kind))
        observe(ledger,"score.ll","llvm-ir",*span_source(llvm/"score.ll",llvm/"spans.tsv","llvm-ir"),
                spans=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--ffmpeg",help="run on each scene with the indicated ffmpeg")
    cli.add_argument("--schedules",nargs="+",choices=("aot","low","high"),default=("high","low"))
    args = cli.parse_args()
    if args.ffmpeg:
        scenes(args.archive,args.out,args.ffmpeg,args.schedules)
    else:
        sources(args.archive,args.out)
