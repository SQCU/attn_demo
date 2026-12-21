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

from src.data.header import Axis
from .subjects import FRAMES, HEIGHT, SCENES, SELECTIONS, WIDTH
from .measure import jpeg, mapped


def per_frame(a,b):
    # Every 8-bit RGB lane contributes. Split only to limit scratch space.
    return torch.cat([(x.short()-y.short()).abs().sum((1,2,3))
                      for x,y in zip(a.split(4),b.split(4),strict=True)]).double()/a[0].numel()


def comparison(out,fmt,views,scene):
    # Hold the rectangle fixed while swapping which closure was preserved.
    for region,other in (("a","b"),("b","a")):
        y,x,h,w = getattr(scene,region).rect
        full,kept,omitted = (views[k][:,y:h,x:w] for k in ("full",region,other))
        here,there = per_frame(full,kept),per_frame(full,omitted)
        out.writerow((fmt,region,len(here),int((here<there).sum()),
                      f"{here.mean():.6f}",f"{there.mean():.6f}",f"{(there-here).min():.6f}"))


def load_field(source,fmt,scratch):
    if fmt=="jpg":
        return jpeg(source)
    path = scratch/(source.parent.name+"-"+source.name+".rgb")
    run([environ.get("FFMPEG","ffmpeg"),"-nostdin","-v","error","-i",source,"-map","0:v",
         "-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo",path],check=True)
    field = mapped(path,torch.uint8,FRAMES,HEIGHT,WIDTH,3)
    path.unlink()  # Only active mappings need the uncompressed file.
    return field


def separation(root):
    with TemporaryDirectory() as scratch,(root/"between.tsv").open("w") as f:
        table = writer(f,delimiter="\t",lineterminator="\n")
        table.writerow(("i","j","jpegRGB_MAE","mp4RGB_MAE","mpgRGB_MAE"))
        pairs = {ij:[] for ij in combinations(range(1,len(SCENES)+1),2)}
        for i in range(1,len(SCENES)+1):
            directory = root/f"{i:02}"
            with (directory/"playback.tsv").open("w") as ledger:
                writer(ledger,delimiter="\t",lineterminator="\n").writerow(
                    ("format","region","frames","closer","keptMAE","otherMAE","minGain"))
        for fmt in ("jpg","mp4","mpg"):
            full = {}
            for i,scene in enumerate(SCENES,1):
                directory = root/f"{i:02}"
                views = {k:load_field(directory/(k+"."+fmt),fmt,Path(scratch)) for k in SELECTIONS}
                with (directory/"playback.tsv").open("a") as ledger:
                    comparison(writer(ledger,delimiter="\t",lineterminator="\n"),fmt,views,scene)
                full[i] = views["full"]
                del views
            for (i,j),values in pairs.items():
                values.append(f"{per_frame(full[i],full[j]).mean():.4f}")
        for (i,j),values in pairs.items():
            table.writerow((i,j,*values))


def browser_tables(root):
    # Embed receiver excerpts for file:// viewing. The only values
    # included are the bounded traces, not full fields or tapes.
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
            files = ["fields","mpeg","frames","occupancy","playback"]
            files += [k+ext for k in (*SELECTIONS,"both") for ext in (".dct",".jpeg")]
            files += [k+ext for k in SELECTIONS for ext in ("",".events")]
            for tag in files:
                # These are local numeric observations with fixed column names.
                # Store as quoted lines so no file access is needed in the UI.
                text = (base/(tag+".tsv")).read_text()
                if tag.endswith(".events"):
                    for y,x in re.findall(r" y (\d+) x (\d+)",text):
                        axes[0].add(int(y))
                        axes[1].add(int(x))
                out.write(f"{tag!r}:{text!r},\n")
            out.write("}},\n")
        out.write("]\n")
        supports = []
        for sites,extent in zip(axes,(HEIGHT,WIDTH)):
            axis = Axis.folded("space",extent)
            supports.append({i:list(axis.support(i)) for i in sorted(sites)})
        out.write(f"const traceBounds = {supports}\n")


def frontier_tables(root,number):
    """Embed only small public receiver tables for a local file:// viewer."""
    if number==0:
        with (root/"traces.js").open("w") as out:
            out.write("const traceTables = {\n")
            for key in ("operands","observed","ports","paired"):
                out.write(f"{key}:{(root/(key+'.tsv')).read_text()!r},\n")
            out.write("}\n")
        return
    scene = SCENES[number-1]
    d = root/"frontiers"
    with (d/"measurements.js").open("w") as out:
        out.write(f"catalog[{number}] = {{title:{scene.title!r},\n")
        for key,subject in (("a",scene.a),("b",scene.b)):
            out.write(f"{key}:{{name:{subject.name!r},rect:{list(subject.rect)}}},\n")
        for directory,files in (
            (d,("stages","time","common","addresses")),
            (root/"decoded",("fields","full.jpeg")),
            (root/"keys",("prefix-matches","key-matches","key-examples","isolated")),
        ):
            for key in files:
                out.write(f"{key!r}:{(directory/(key+'.tsv')).read_text()!r},\n")
        out.write("}\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--tables-only",action="store_true")
    p.add_argument("--frontiers",type=int,choices=range(len(SCENES)+1),
                   help="embed a replay directory for one scene or 0 for program and key traces")
    args = p.parse_args()
    if args.frontiers is not None:
        frontier_tables(args.root,args.frontiers)
        return
    if not args.tables_only:
        separation(args.root)
    browser_tables(args.root)


if __name__=="__main__":
    main()
