"""Make the first release independently downloadable with its own horizon seal."""
from argparse import ArgumentParser
from csv import writer
from gzip import GzipFile, open as unzip
from hashlib import sha256
from pathlib import Path

from src.data.header import ReleaseReader, ReleaseWriter, Video, video_fields
from .subjects import SELECTIONS


def first(path):
    rx = ReleaseReader()
    with unzip(path,"rb") as f:
        while block := f.read(1<<20):
            for doc in rx.consume(memoryview(block).cast("H")):
                return doc
    raise EOFError("no complete release")


def excerpt(src,dst,ref):
    tx = ReleaseWriter()
    doc = first(src)
    canonical = memoryview(tx.publish(doc).tokens).cast("B")
    seal = memoryview(tx.finish().tokens).cast("B")
    # Preserve the published bytes, including the one input-only start.
    with unzip(src,"rb") as f:
        prefix = f.read(len(canonical))
    with dst.open("wb") as sink,GzipFile(filename="",mode="wb",fileobj=sink,
                                        compresslevel=6,mtime=0) as out:
        out.write(prefix)
        out.write(seal)
    rx = ReleaseReader()
    with unzip(dst,"rb") as f:
        recovered, = rx.consume(memoryview(f.read()).cast("H"))
    rgb,pcm = video_fields(recovered)
    with ref.with_suffix(".rgb").open("rb") as image,ref.with_suffix(".s16").open("rb") as sound:
        return (ref.name,Video.read(recovered.layout).frames,len(prefix)//2,len(seal)//2,
                prefix==canonical,rx.closed,rgb==image.read(len(rgb)),pcm==sound.read(len(pcm)),
                sha256(prefix).hexdigest(),sha256(rgb).hexdigest(),sha256(pcm).hexdigest())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root = parser.parse_args().root
    directory = root/"decoded/first"
    directory.mkdir(exist_ok=True)
    with (directory/"prefix.tsv").open("w") as f:
        out = writer(f,delimiter="\t",lineterminator="\n")
        out.writerow(("view","frames","endID","sealIDs","canonical","closed","exactRGB","exactPCM",
                      "prefixSHA256","rgbSHA256","pcmSHA256"))
        for key in SELECTIONS:
            filename = key+".u16.gz"
            out.writerow(excerpt(root/"pub"/filename,directory/filename,root/"decoded"/key))


if __name__=="__main__":
    main()
