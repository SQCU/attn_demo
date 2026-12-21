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
import torch

from src.data.header import (
    Beam, PCM, Video, analyze_file, decode_tokens, file_prefix, file_reader, restrict_file,
    wave_parts, jpeg_preview,
)
from tools.enclosure import parameters, source_options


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


def show_beam(data,doc,beam,base,drop):
    selected = restrict_file(doc,beam,base=base,drop=drop)
    encoded = selected.encode()
    decoded = decode_tokens(encoded.tokens)
    raw = jpeg_preview(decoded) if decoded.kind=="jpeg" else decoded.render()
    print(f"beam sites={sum(map(len,selected.payload))} "
          f"digits={encoded.cuts[-1].ids-1} bytes={len(encoded.wire)} "
          f"canonical={decoded.encode().wire==encoded.wire}")
    if doc.kind == "jpeg":
        from PIL import Image
        print("same selected DCT rows after display scan",
              analyze_file(raw,"jpeg").payload==decoded.payload)
        with Image.open(BytesIO(data)) as a, Image.open(BytesIO(raw)) as b:
            info = Video(height=a.height,width=a.width)
            data = a.convert("RGB").tobytes()
            raw = b.convert("RGB").tobytes()
    if doc.kind in ("image","video"):
        info = Video.read(doc.layout)
        pcm = info.audio(doc.fields)
    if doc.kind in ("jpeg","image","video"):
        def pixels(buf):
            return torch.frombuffer(bytearray(buf[:info.pixels]),dtype=torch.uint8).reshape(
                info.frames,info.height,info.width,info.lanes)
        delta = pixels(data) != pixels(raw)
        for a,b,c,d in beam.rectangles:
            selected = delta[:,a:c,b:d]
            print(f"changed image lanes={int(selected.sum())}/{selected.numel()} "
                  f"all={int(delta.sum())}/{delta.numel()}")
        for lo,hi in beam.motion:
            local = delta[lo:hi]
            print(f"changed motion lanes={int(local.sum())}/{local.numel()} "
                  f"all={int(delta.sum())}/{delta.numel()}")
        data,raw = data[info.pixels:],raw[info.pixels:]
    if doc.kind == "wav":
        pcm,_,data = wave_parts(data)
        _,_,raw = wave_parts(raw)
    if doc.kind == "pcm":
        pcm = PCM.read(doc.layout)
    if beam.sound:
        delta = torch.frombuffer(bytearray(data),dtype=torch.uint8) != torch.frombuffer(
            bytearray(raw),dtype=torch.uint8)
        for a,b in beam.sound:
            selected = delta[a*pcm.stride:b*pcm.stride]
            print(f"changed PCM bytes={int(selected.sum())}/{selected.numel()} "
                  f"all={int(delta.sum())}/{delta.numel()}")


def observe(data,kind,*,beam=None,base=0,drop=None,**kwargs):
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
            body = prefix.visible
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
    inside = fragments = 0
    for boundary in sorted({len(wire)//3,len(wire)//2,2*len(wire)//3}):
        partial = file_reader().read(wire[:boundary])
        k = len(partial.tokens)
        inside += bool(partial.available)
        match = partial.tokens == ids[:k] and (k == len(ids) or ids[k] in partial.legal())
        resumed = partial.consume(ids[k:])
        fragments += match and resumed.complete() == doc and resumed.wire == wire
    print(f"byte_fragments={fragments} partial_digits={inside}")
    if beam:
        show_beam(data,doc,beam,base,drop)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("kind")
    p.add_argument("source")
    p.add_argument("--jpeg",choices=("default","comment","progressive","gray","restart"))
    p.add_argument("--canonical-wave",action="store_true")
    p.add_argument("--rectangle",type=int,nargs=4,action="append",default=[])
    p.add_argument("--motion",type=int,nargs=2,action="append",default=[])
    p.add_argument("--sound",type=int,nargs=2,action="append",default=[])
    p.add_argument("--base",type=int,default=0)
    p.add_argument("--drop",type=int)
    source_options(p)
    args = p.parse_args()
    data = sys.stdin.buffer.read() if args.source == "-" else Path(args.source).read_bytes()
    if args.jpeg:
        data = jpeg_export(data,args.jpeg)
    if args.canonical_wave:
        data = wave_export(data)
    beam = None
    if args.rectangle or args.motion or args.sound:
        beam = Beam(rectangles=tuple(map(tuple,args.rectangle)),motion=tuple(map(tuple,args.motion)),
                    sound=tuple(map(tuple,args.sound)))
    observe(data,args.kind,beam=beam,base=args.base,drop=args.drop,**parameters(args))


if __name__ == "__main__":
    main()
