"""Describe the source, the complete inverse and the publication frontier.

Input is a real file or stdin. Optional JPEG re-export provides independently
encoded sequential and progressive versions of the same observed pixels.
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import wave

from src.data.header import analyze_file, decode_tokens, file_prefix, file_reader


def jpeg_export(data, style):
    from PIL import Image
    settings = dict(quality=75,subsampling=2)
    with Image.open(BytesIO(data)) as im:
        match style:
            case "progressive":
                settings.update(progressive=True,quality=87)
            case "gray":
                im = im.convert("L")
                settings.update(optimize=True)
            case "restart":
                settings.update(subsampling=0,restart_marker_blocks=7,quality=91)
            case "comment":
                settings.update(comment="An extra field ⌘".encode())
        out = BytesIO()
        im.save(out,format="JPEG",**settings)
    return out.getvalue()


def wave_export(data):
    with wave.open(BytesIO(data),"rb") as f:
        out = BytesIO()
        with wave.open(out,"wb") as dst:
            dst.setparams(f.getparams())
            dst.writeframes(f.readframes(f.getnframes()))
        return out.getvalue()


def observe(data,kind,**kwargs):
    doc = analyze_file(data,kind,**kwargs)
    written = doc.encode()
    ids,wire = written.tokens,written.wire
    from_ids = decode_tokens(ids)
    from_wire = file_reader().read(wire).complete()
    recovered = from_ids.render()
    counts = written.header_counts
    header = next(c for c in written.cuts if c.kind == "header")
    print(f"{kind} input={len(data)}  sha256={sha256(data).hexdigest()}")
    print(f"header fields={counts.changed}/{counts.fields} "
          f"octet_edits={counts.edits}/{counts.octets} "
          f"lengths={counts.resized} digits={header.ids-1} bytes={header.octets}")
    occupied = sum(map(len,doc.payload)) if isinstance(doc.payload,tuple) else len(doc.payload)
    print(f"sites={occupied} digits={len(ids)-1} bytes={len(wire)}")
    print("inverse",f"file={recovered==data}",f"fields={doc==from_ids==from_wire}",
          f"fixed_point={from_wire.encode().tokens==ids}",
          f"reanalyzed={analyze_file(recovered,kind,**kwargs)==doc}")
    published = 0
    agree = 0
    for cut in written.cuts[:-1]:
        partial = file_reader().read(wire[:cut.octets])
        match = partial.tokens == ids[:cut.ids]
        if isinstance(doc.payload,tuple):
            prefix = file_prefix(partial)
            body = prefix.visible.payload
            match &= body == doc.payload[:len(body)]
            if cut == header and not prefix.sealed:
                print(f"first_body_choice={len(partial.legal())} "
                      f"prefix_open={not prefix.sealed}",end=" ")
                closed = file_reader().consume(ids[1:cut.ids])
                closed.push(closed.legal().start)
                print(f"seal_sites={sum(map(len,closed.complete().payload))} "
                      f"seal_canonical={closed.complete().encode().tokens==closed.tokens}")
        resumed = partial.consume(ids[cut.ids:])
        agree += match and resumed.complete() == doc and resumed.wire == wire
        published += 1
    print(f"wire_to_token_resumptions={agree}/{published}")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("kind")
    p.add_argument("source")
    p.add_argument("--jpeg",choices=("default","comment","progressive","gray","restart"))
    p.add_argument("--canonical-wave",action="store_true")
    p.add_argument("--rate",type=int,default=44100)
    p.add_argument("--channels",type=int,default=1)
    p.add_argument("--bits",type=int,default=16)
    p.add_argument("--stride",type=int,default=1)
    args = p.parse_args()
    data = sys.stdin.buffer.read() if args.source == "-" else Path(args.source).read_bytes()
    if args.jpeg:
        data = jpeg_export(data,args.jpeg)
    if args.canonical_wave:
        data = wave_export(data)
    observe(data,args.kind,rate=args.rate,channels=args.channels,bits=args.bits,stride=args.stride)


if __name__ == "__main__":
    main()
