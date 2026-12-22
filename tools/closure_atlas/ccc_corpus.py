"""Prepare source files outside the service clocks. No token or CL3 inputs."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from csv import writer
from hashlib import file_digest
from itertools import permutations
from pathlib import Path
from random import Random
from struct import pack_into
from subprocess import run
import sys

from .subjects import WIDTH, HEIGHT, PCM, RGB, FRAMES, SCENES, HZ, FPS


def readings(atlas,name):
    for j in range(1,len(SCENES)+1):
        yield atlas/f"{j:02}"/name


def audio(args):
    clips = []
    for src in readings(args.atlas,"full.wav"):
        raw = src.read_bytes()
        offset = raw.index(b"data")+8
        header = bytearray(raw[:offset])
        half = PCM*(FRAMES//2)
        pack_into("<I",header,4,len(header)-8+4*half)
        pack_into("<I",header,offset-4,4*half)
        clips.extend((raw[offset:offset+half],raw[offset+half:offset+2*half]))

    arrangements = list(permutations(range(len(clips)),4))
    Random(20261222).shuffle(arrangements)
    def render(path,rng,j):
        parts = arrangements[j]
        path.write_bytes(b"".join((header,*(clips[j] for j in parts))))
        return parts
    return render


def performances(args):
    for j in range(len(SCENES)):
        rgb = args.output/f"take{j}.rgb"
        pcm = args.output/f"take{j}.s16"
        run([args.scene,str(j+1),"0",str(FRAMES),rgb,pcm],check=True)
        yield j,rgb,pcm


def recordings(args):
    # Contiguous, synchronized releases. Each one contains the whole
    # RGB24 and signed PCM strip for that example, without a file codec.
    files = list(performances(args))
    cuts = [(i,t,n) for i,_,_ in files for n in range(3,8) for t in range(FRAMES-n+1)]
    Random(20261222).shuffle(cuts)
    def render(path,rng,j):
        i,t,n = cuts[j]
        _,rgb,pcm = files[i]
        with rgb.open("rb") as video,pcm.open("rb") as audio,path.open("wb") as out:
            video.seek(t*RGB)
            audio.seek(t*PCM)
            out.write(video.read(n*RGB))
            out.write(audio.read(n*PCM))
        return i+1,t,n
    return render


def movies(args):
    # Render the ten original performances once. Closed GOPs and a declared
    # VBV make the short clips independently usable by a program-stream muxer.
    # Re-mux three clips per document, keeping their coded operands intact.
    clips = []
    for j,rgb,pcm in performances(args):
        pattern = f"segment{j}-"
        run([args.ffmpeg,"-nostdin","-loglevel","error","-y",
             "-f","rawvideo","-pix_fmt","rgb24","-s",f"{WIDTH}x{HEIGHT}",
             "-framerate",str(FPS),"-i",rgb,"-f","s16le","-ar",str(HZ),"-ac","2","-i",pcm,
             "-map","0:v","-map","1:a","-c:v","mpeg2video","-pix_fmt","yuv420p",
             "-q:v","2","-g","12","-bf","0","-sc_threshold","1000000000","-flags:v","+cgop",
             "-threads:v","3","-maxrate:v","36M","-bufsize:v","4M","-c:a","mp2","-b:a","256k",
             "-f","segment","-segment_format_options","muxrate=48000000",
             "-segment_time","0.96","-segment_format","vob","-reset_timestamps","1",
             args.output/(pattern+"%02d.mpg")],check=True)
        clips.extend(sorted(args.output.glob(pattern+"*.mpg")))

    arrangements = list(permutations(clips,3))
    Random(20261222).shuffle(arrangements)
    def render(path,rng,j):
        parts = arrangements[j]
        playlist = "ffconcat version 1.0\n"+"".join(
            f"file 'file:{p.resolve()}'\n" for p in parts)
        run([args.ffmpeg,"-nostdin","-loglevel","error","-y","-f","concat",
             "-protocol_whitelist","file,pipe","-safe","0","-i","pipe:0",
             "-map","0:v","-map","0:a","-c","copy","-muxrate","48M","-f","vob",path],
            input=playlist.encode(),check=True)
        return [p.stem for p in parts]
    return render


def sheets(args):
    # Original RGB pixels from scene.cpp. Send raw sheets to the image
    # parser, or just the encoded files to the JPEG parser.
    from PIL import Image
    cells = []
    for scene in range(1,len(SCENES)+1):
        raw = args.output/f"scene-{scene}.rgb"
        run([args.scene,str(scene),"20","8",raw,"/dev/null"],check=True)
        with raw.open("rb") as source:
            cells.extend(Image.frombytes("RGB",(WIDTH,HEIGHT),source.read(RGB)) for _ in range(8))
    still = args.kind=="image"
    cols,rows = (2,2) if still else (5,4)
    def render(path,rng,index):
        slots = rng.sample(range(len(cells)),cols*rows)
        image = Image.new("RGB",(cols*WIDTH,rows*HEIGHT))
        for j,key in enumerate(slots):
            image.paste(cells[key],(j%cols*WIDTH,j//cols*HEIGHT))
        if still:
            path.write_bytes(image.tobytes())
            return slots
        variant = index%4 if args.scan_mix else 0
        image.save(path,format="JPEG",quality=98,subsampling=(0,2,1,2)[variant],
                   progressive=variant>=2)
        return slots
    return render


def bundles(args):
    # Keep each complete UTF-8 source module, including the final newline.
    names = sorted(p for p in args.text.rglob("*") if p.suffix in (".py",".md",".h",".cc",".cpp"))
    parts = [p.read_bytes() for p in names]
    for p in parts:
        p.decode("utf-8")
    def render(path,rng,index):
        pick = []
        size = 0
        for slot in rng.sample(range(len(parts)),len(parts)):
            pick.append(slot)
            size += len(parts[slot])
            if size>=5<<18:
                break
        path.write_bytes(b"\n".join(parts[j] for j in pick))
        return pick
    with (args.output/"modules.tsv").open("w") as f:
        for j,path in enumerate(names):
            print(j,path.relative_to(args.text),sep="\t",file=f)
    return render


def programs(args):
    bitcode,history = (args.output/k for k in ("llvm-bc","stack"))
    for folder in bitcode,history:
        folder.mkdir(parents=True,exist_ok=True)
    template = args.atlas/"bytes/llvm/score.bc"
    def record(path,*extra):
        with path.open("rb") as src:
            return path.name,path.stat().st_size,file_digest(src,"sha256").hexdigest(),*extra
    def produce(j):
        code = bitcode/f"{j:05}.bc"
        stack = history/f"{j:05}.stack"
        chart = code.with_suffix(".tsv")
        r = run([args.programs/"ccc_programs",template,str(j),code,stack],
                capture_output=True,text=True,check=True)
        ticks,ops = r.stdout.split()
        with chart.open("wb") as f:
            run([args.programs/"llvm_bitcode_spans",code],stdout=f,check=True)
        return (record(code,ticks,ops,chart.name,record(chart)[2]),
                record(stack,ticks,ops,90))
    with (bitcode/"sources.tsv").open("w") as a,(history/"sources.tsv").open("w") as b:
        code,stack = (writer(f,delimiter="\t",lineterminator="\n") for f in (a,b))
        fields = ("file","physical_bytes","source_sha256","dispatches","operations")
        code.writerow((*fields,"chart","chart_sha256"))
        stack.writerow((*fields,"stride"))
        with ThreadPoolExecutor(args.jobs) as pool:
            for j,(bc,states) in enumerate(pool.map(produce,range(args.count))):
                code.writerow(bc)
                stack.writerow(states)
                if not (j+1)%128:
                    print("programs",j+1,flush=True)
                    a.flush()
                    b.flush()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("atlas",type=Path)
    cli.add_argument("kind",choices=("image","jpeg","mpeg","wav","text","video","programs"))
    cli.add_argument("output",type=Path)
    cli.add_argument("--ffmpeg",type=Path)
    cli.add_argument("--scene",type=Path)
    cli.add_argument("--scan-mix",action="store_true",help="vary JPEG sampling and progression")
    cli.add_argument("--text",type=Path)
    cli.add_argument("--programs",type=Path,help="directory produced by build_programs.sh")
    cli.add_argument("--count",type=int,default=1024)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.kind=="programs":
        return programs(args)
    render = dict(wav=audio,mpeg=movies,jpeg=sheets,image=sheets,text=bundles,video=recordings)[args.kind](args)
    suffix = dict(wav="wav",jpeg="jpg",mpeg="mpg",text="txt",video="av",image="rgb24")[args.kind]

    def produce(j):
        path = args.output/f"{j:05}.{suffix}"
        rng = Random(20261222+j)
        # Regenerate a more substantial composition for short source clips.
        for attempt in range(12):
            parts = render(path,rng,j+attempt*args.count)
            size = path.stat().st_size
            if size>=1<<20:
                break
        else:
            raise ValueError(f"{path} cannot meet the declared physical extent")
        with path.open("rb") as f:
            extra = (WIDTH,HEIGHT,FPS,HZ,parts[-1]) if args.kind=="video" else ()
            if args.kind=="image":
                extra = (2*WIDTH,2*HEIGHT)
            return (path.name,size,file_digest(f,"sha256").hexdigest(),",".join(map(str,parts)),*extra)

    with (args.output/"sources.tsv").open("w") as f, ThreadPoolExecutor(args.jobs) as pool:
        ledger = writer(f,delimiter="\t",lineterminator="\n")
        fields = ("width","height","fps","rate","frames") if args.kind=="video" else ()
        if args.kind=="image":
            fields = ("width","height")
        ledger.writerow(("file","physical_bytes","source_sha256","parts",*fields))
        seen = set()
        total = 0
        for j,row in enumerate(pool.map(produce,range(args.count))):
            ledger.writerow(row)
            total += row[1]
            seen.add(row[2])
            if (j+1)%128==0:
                f.flush()
                print(args.kind,j+1,len(seen),total,file=sys.stderr,flush=True)


if __name__=="__main__":
    main()
