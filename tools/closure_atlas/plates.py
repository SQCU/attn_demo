"""Typeset the comparison reel and contact sheet around clean decoded fields."""
from argparse import ArgumentParser
from csv import DictReader
from functools import lru_cache
from pathlib import Path
from subprocess import run
from os import environ
from PIL import Image, ImageDraw, ImageFont

from .subjects import FRAMES, FPS, SELECTIONS, WIDTH, HEIGHT, SCENES

DARK="#10161c"
PAPER="#f1f5f4"
MUTED="#aec0ca"
ACCENT=(PAPER,"#64e4c3","#ffc086")
FONTS=Path("/System/Library/Fonts/Supplemental")
PITCH=528
FRAME=1600


@lru_cache(maxsize=25)
def font(name,size):
    return ImageFont.truetype(str(FONTS/(name+".ttf")),size)


def label(dst,x,y,msg,sz,fill=PAPER,kind="Arial Bold",anchor="lm"):
    dst.text((x,y),msg,font=font(kind,sz),fill=fill,anchor=anchor)


def design(scene,n,data,kind):
    video = kind=="movie"
    top = Image.new("RGB",(FRAME,100),DARK)
    bottom = Image.new("RGB",(FRAME,68),DARK)
    hd,ft = ImageDraw.Draw(top),ImageDraw.Draw(bottom)
    label(hd,16,31,f"{n:02} / 10",20,MUTED,"Andale Mono")
    label(hd,131,30,scene.title,31)
    legend = "HAAR + CHIRPLETS    /    50 Hz    /    Full stereo track" if video else "JPEG    /    Quantized DCT    /    4:4:4"
    label(hd,FRAME-16,30,legend,18,MUTED,"Andale Mono","rm")
    names = ("Full detail","A    "+scene.a.name,"B    "+scene.b.name)
    original = int(data[kind,"full"]["ids"])
    for i,(key,name,accent) in enumerate(zip(SELECTIONS,names,ACCENT)):
        x=16+i*PITCH
        hd.rectangle((x,58,x+511,59),fill=accent)
        label(hd,x,80,name,21,accent)
        row = data[kind,key]
        tokens = int(row["ids"])
        label(ft,x,22,f"{tokens:,} IDs",21,accent)
        label(ft,x+510,22,f"{tokens/original:.1%} of full",17,MUTED,"Andale Mono","rm")
        if key=="full":
            metric = "Original RGB and PCM recovered" if video else "Original JPEG bytes recovered"
        else:
            changed = row["pixels"+key.upper()]
            metric = f"{int(changed):,} changed pixels inside"
            if video:
                sounds = row["samples"+key.upper()]
                metric += f"   /   {int(sounds):,} changed pairs"
        label(ft,x,47,metric,16,MUTED,"Arial")
    return top,bottom


def compose(root,n):
    s = SCENES[n-1]
    with (root/"fields.tsv").open() as f:
        data = {(row["kind"],row["view"]):row for row in DictReader(f,delimiter="\t")}
    for kind in ("movie","jpeg"):
        top,bottom = design(s,n,data,kind)
        if kind=="jpeg":
            row = Image.new("RGB",(FRAME,top.height+HEIGHT+bottom.height),DARK)
            row.paste(top,(0,0))
            row.paste(bottom,(0,top.height+HEIGHT))
            for k,key in enumerate(SELECTIONS):
                with Image.open(root/f"{key}.jpg") as im:
                    row.paste(im,(16+k*PITCH,top.height))
            row.save(root/"triptych.png")
        else:
            top.save(root/"top.png")
            bottom.save(root/"bottom.png")
    # A single video stream keeps the three views on precisely the same frame.
    ff=environ.get("FFMPEG","ffmpeg")
    cmd=[ff,"-v","error","-nostdin","-y"]
    for key in SELECTIONS:
        cmd += ["-f","rawvideo","-pixel_format","rgb24","-s",f"{WIDTH}x{HEIGHT}",
                "-framerate",str(FPS),"-i",key+".rgb"]
    for file in ("top.png","bottom.png"):
        cmd += ["-framerate",str(FPS),"-i",file]
    panels=(";".join(f"[{i}:v]pad={528 if i<2 else 544}:320:16:0:0x10161c[v{i}]" for i in range(3))+
            ";[v0][v1][v2]hstack=inputs=3[center];"+
            "[3:v]tpad=stop_mode=clone:stop=143[top];"+
            "[4:v]tpad=stop_mode=clone:stop=143[bt];"+
            "[top][center][bt]vstack=inputs=3,scale=out_color_matrix=bt709,format=yuv420p[out]")
    run(cmd+["-filter_complex",panels,"-map","[out]","-frames:v",str(FRAMES),"-colorspace","bt709",
             "-color_trc","bt709","-color_primaries","bt709","-c:v","libx264","-g","24","-bf","0",
             "-crf","14","-preset","fast","-threads:v","6","-an","segment.mp4"],cwd=root,check=True)


def finish(directory):
    clips = [f"{k:02}" for k in range(1,len(SCENES)+1)]
    listing = "".join(f"file '{k}/segment.mp4'\n" for k in clips)
    (directory/"clips.txt").write_text(listing)
    ff = environ.get("FFMPEG","ffmpeg")
    with (directory/"sound.s16").open("wb") as out:
        for clip in clips:
            out.write((directory/clip/"full.s16").read_bytes())
    run([ff,"-nostdin","-v","error","-y","-f","concat","-i","clips.txt",
         "-f","s16le","-ar","48000","-ac","2","-i","sound.s16",
         "-map","0:v","-map","1:a","-c:v","copy","-c:a","aac","-b:a","224k",
         "-movflags","+faststart","closures.mp4"],cwd=directory,check=True)
    with Image.open(directory/clips[0]/"triptych.png") as sample:
        width,h=sample.size
    sheet = Image.new("RGB",(width,len(clips)*h),DARK)
    for i,key in enumerate(clips):
        with Image.open(directory/key/"triptych.png") as im:
            sheet.paste(im,(0,i*h))
    sheet.save(directory/"contact.jpg",quality=94,subsampling=0)
    sheet.thumbnail((800,2440),Image.Resampling.LANCZOS)
    sheet.save(directory/"contact-small.jpg",quality=88,subsampling=0)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--scene",type=int)
    args=p.parse_args()
    if args.scene:
        compose(args.root,args.scene)
    else:
        finish(args.root)


if __name__=="__main__":
    main()
