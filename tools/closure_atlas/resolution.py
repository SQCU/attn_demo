"""Compare actual movie cuts with independent still encoders on one source frame.

No fitting, thresholding, resampling or preview encoding enters the movie path.
The still decoders get exactly the RGB at the atlas's published frame index.
"""
from argparse import ArgumentParser
from csv import DictReader
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import unpack_from

from PIL import Image, features
import torch

from src.data.header import Transfer, Video, analyze_file, file_prefix, file_reader
from .equivalence import table
from .subjects import STILL


def digest(data):
    return sha256(data).hexdigest()


def first_scan(data):
    """Read SOS in a file made by libjpeg. Stop before the next marker."""
    p = data.index(b"\xff\xda")
    size, = unpack_from(">H",data,p+2)
    start = p+2+size
    spectral_start,spectral_end,successive = data[start-3:start]
    pos = start
    while True:
        pos = data.index(b"\xff",pos)
        code = data[pos+1]
        if code and not 0xd0<=code<=0xd7:
            return pos,spectral_start,spectral_end,successive
        pos += 2


def controls(frame,out):
    """Default OpenJPEG pyramid and libjpeg-turbo progressive scan script."""
    with (out/"references.tsv").open("w") as f:
        log = table(f,"decoder version sourceSHA256 file switch output width height rgbSHA256")
        original = digest(frame.tobytes())
        stream = BytesIO()
        frame.save(stream,"JPEG2000")
        jp2 = stream.getvalue()
        (out/"frame.jp2").write_bytes(jp2)
        # The COD marker supplies real decomposition count, layer count,
        # progression and wavelet filter. Reduced reads have the full file.
        marker = jp2.index(b"\xff\x52",jp2.index(b"\xff\x4f"))
        order,layers,mct,folds = unpack_from(">BHBB",jp2,marker+5)
        info = f"order={order},layers={layers},mct={mct},decompositions={folds},transform={jp2[marker+13]}"
        for reduction in range(folds,-1,-1):
            with Image.open(BytesIO(jp2)) as im:
                im.reduce = reduction
                im.load()
                name = f"jp2-{folds-reduction}.png"
                im.save(out/name)
                log.writerow(("OpenJPEG",features.version("jpg_2000"),original,"frame.jp2",
                              f"{info},reduce={reduction}",name,*im.size,digest(im.tobytes())))
        # Let the encoder choose its sampling and precision. Only turn
        # progressive on. The temporary EOI is supplied to the still decoder.
        stream = BytesIO()
        frame.save(stream,"JPEG",progressive=True)
        jpg = stream.getvalue()
        (out/"progressive.jpg").write_bytes(jpg)
        end,ss,se,approx = first_scan(jpg)
        dc = jpg[:end]+b"\xff\xd9"
        (out/"dc-only.jpg").write_bytes(dc)
        with Image.open(BytesIO(dc)) as im:
            factors = ",".join(f"{h}x{v}" for _,h,v,_ in im.layer)
            info = f"prefix={end},Ss={ss},Se={se},Ah={approx>>4},Al={approx&15},sampling={factors}"
            im.save(out/"dc-only.png")
            log.writerow(("libjpeg-turbo",features.version("libjpeg_turbo"),original,
                          "progressive.jpg",info,"dc-only.png",*im.size,digest(im.tobytes())))


def still_comparison(source,info):
    picture = analyze_file(source,"image",height=info.height,width=info.width,lanes=info.lanes)
    for level in range(len(picture.plan.sections)):
        yield picture.select(through=level).render()


def compare(root,film,out):
    """A level is a boundary of one reader, not a new fit to a small image."""
    out.mkdir(parents=True,exist_ok=True)
    rx = file_reader(retain=False)
    with (root/"movie/stages.tsv").open() as f:
        cuts = list(DictReader(f,delimiter="\t"))
    with (film/"full.cl").open("rb") as wire,(out/"grids.tsv").open("w") as f:
        ledger = table(f,"level stop spatialX spatialY windows bins I M A availableI availableM "
                         "frame frameSHA256 equalFrame sameCut output iBytes mBytes aBytes controlBytes "
                         "stillDifferentSamples stillMaxAbs")
        info = None
        for cut in cuts:
            depth,stop = int(cut["depth"]),int(cut["bytes"])
            rx.read(wire.read(stop-rx.position))
            visible = file_prefix(rx)
            doc = visible.baseline()
            if info is None:
                info = Video.read(doc.layout)
                shape = (info.width,info.height)
                size = info.pixels//info.frames
                with (film/"recovered.rgb").open("rb") as raw:
                    raw.seek(STILL*size)
                    source = raw.read(size)
                frame = Image.frombytes("RGB",shape,source)
                frame.save(out/"source.png")
                controls(frame,out)
                stills = still_comparison(source,info)
            capacity = dict(I=0,M=0,A=0)
            occupied = capacity.copy()
            digits = capacity.copy()
            ends = {}
            for section,row,(a,b) in zip(doc.sections,visible.visible,rx.value_spans()):
                family = section.family
                capacity[family] += section.shape[0]
                occupied[family] += len(row)
                digits[family] += b-a
                if family=="M":
                    for axis,n in zip(section.product.axes,section.end,strict=True):
                        ends[axis.name] = max(ends.get(axis.name,0),n)
            # Use the identical time inverse and integer rendering as the movie.
            rgb = info.synthesize(Transfer(doc.plan,doc.payload))
            data = rgb[STILL*size:(STILL+1)*size]
            del rgb
            # Hold the input instant, spatial transform and cut fixed. Compare
            # joint motion synthesis with a fit to that instant alone.
            still = next(stills,source)
            delta = (torch.frombuffer(bytearray(still),dtype=torch.uint8).short()-
                     torch.frombuffer(bytearray(data),dtype=torch.uint8)).abs()
            name = f"movie-{depth}.png"
            Image.frombytes("RGB",shape,data).save(out/name)
            ledger.writerow((depth,stop,ends["x"],ends["y"],ends["time"],ends["bin"],
                             *occupied.values(),capacity["I"],capacity["M"],STILL,
                             digest(data),int(data==source),int(rx.stages[-1].end==stop),name,
                             *digits.values(),stop-sum(digits.values()),int(delta.count_nonzero()),int(delta.max())))
            f.flush()


def browser_tables(out):
    """Embed numerical ledgers for a viewer opened from a local file."""
    with (out/"observations.js").open("w") as out_js:
        out_js.write("const spatialTSV = {\n")
        for name in ("grids","geometry","response","cells","traces"):
            out_js.write(name+": `"+(out/f"{name}.tsv").read_text().strip()+"`,\n")
        out_js.write("}\n")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path,help="CL3 archive with the movie cut ledger")
    cli.add_argument("film",type=Path,help="unwrapped full.cl and independent recovered.rgb")
    cli.add_argument("out",type=Path)
    cli.add_argument("--with-responses",action="store_true",
                     help="also measure scalar removals and export tables for local viewing")
    args = cli.parse_args()
    compare(args.archive,args.film,args.out)
    if args.with_responses:
        from .signed_support import observe
        observe(args.archive/"movie/prefix-5.cl",args.out)
        browser_tables(args.out)
