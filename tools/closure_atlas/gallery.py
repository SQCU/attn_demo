"""Generate small browser tables from receiver publications and measure cross-scene variation."""
from argparse import ArgumentParser
from csv import writer
from itertools import combinations
from os import environ
from pathlib import Path
import re
from subprocess import run
from tempfile import TemporaryDirectory

import torch

from src.data.header import haar_support
from .subjects import FRAMES, HEIGHT, SCENES, SELECTIONS, WIDTH
from .measure import jpeg, mapped


def distance(a,b):
    # Mean absolute difference in 8-bit RGB lanes. Split only to limit
    # scratch space. Every pixel in every corresponding frame contributes.
    total = sum(int((x.short()-y.short()).abs().sum()) for x,y in zip(a.split(4),b.split(4)))
    return total/a.numel()


def separation(root):
    with TemporaryDirectory() as scratch,(root/"between.tsv").open("w") as f:
        table = writer(f,delimiter="\t",lineterminator="\n")
        table.writerow(("i","j","jpegRGB_MAE","mp4RGB_MAE"))
        frames,stills = {},{}
        ff = environ.get("FFMPEG","ffmpeg")
        for i in range(1,len(SCENES)+1):
            directory = root/f"{i:02}"
            path = Path(scratch)/f"{i:02}.rgb"
            run([ff,"-nostdin","-v","error","-i",directory/"full.mp4","-map","0:v",
                 "-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo",path],check=True)
            frames[i] = mapped(path,torch.uint8,FRAMES,HEIGHT,WIDTH,3)
            stills[i] = jpeg(directory/"full.jpg")
        for i,j in combinations(frames,2):
            a = distance(stills[i],stills[j])
            b = distance(frames[i],frames[j])
            table.writerow((i,j,f"{a:.4f}",f"{b:.4f}"))


def browser_tables(root):
    # Embed bounded receiver excerpts for file:// viewing. A camera pixel,
    # an audio sample or a coefficient never passes through this operation.
    axes = (set(),set())
    with (root/"evidence.js").open("w") as out:
        out.write("/* Receiver tables for local viewing, in scene order. */\n")
        out.write("const observations = [\n")
        for i,scene in enumerate(SCENES,1):
            base = root/f"{i:02}"
            out.write(f"{{title:{scene.title!r}, n:{i},")
            for key,subject in zip(("a","b"),(scene.a,scene.b)):
                out.write(f"{key}:{{name:{subject.name!r},rect:{list(subject.rect)}}},")
            out.write("tables:{\n")
            files = ["fields","mpeg","frames"]
            files += [k+ext for k in (*SELECTIONS,"both") for ext in (".dct",".jpeg")]
            files += [k+ext for k in SELECTIONS for ext in ("",".events")]
            for tag in files:
                # These are local numeric observations with fixed column names.
                # Store as quoted lines so no file access is needed in the UI.
                text = (base/(tag+".tsv")).read_text()
                if tag.endswith(".events"):
                    for y,x in re.findall(r"Haar\(y,x\)=\((\d+),(\d+)\)",text):
                        axes[0].add(int(y))
                        axes[1].add(int(x))
                out.write(f"{tag!r}:{text!r},\n")
            out.write("}},\n")
        out.write("]\n")
        supports = []
        for sites,extent in zip(axes,(HEIGHT,WIDTH)):
            sites = sorted(sites)
            edges = torch.stack(haar_support(torch.tensor(sites),extent),1)
            supports.append(dict(zip(sites,edges.tolist())))
        out.write(f"const traceBounds = {supports}\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--tables-only",action="store_true")
    args = p.parse_args()
    browser_tables(args.root)
    if not args.tables_only:
        separation(args.root)


if __name__=="__main__":
    main()
