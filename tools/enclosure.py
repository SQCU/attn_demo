"""Encode, inspect, or synthesize a file. "-" is stdin or stdout."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys

from src.data.header import (Beam, LIVE_BOS, ReleaseReader, analyze_file, coefficient_events,
                             decode_tokens, engram_keys, file_prefix, file_reader, jpeg_preview,
                             restrict_file)


def load(path):
    return sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()


def save(path, data):
    if path == "-":
        sys.stdout.buffer.write(data)
    else:
        Path(path).write_bytes(data)


def summary(doc, encoded):
    header = next(c for c in encoded.cuts if c.kind == "header")
    counts = encoded.header_counts
    print(f"  changed {counts.changed}/{counts.fields} header fields,"
          f" {counts.edits}/{counts.octets} octet exceptions,"
          f" {counts.resized} extents",file=sys.stderr)
    print(f"{doc.kind} header {header.ids-1} digits / {header.octets} B,"
          f" total {encoded.cuts[-1].ids-1} digits / {encoded.cuts[-1].octets} B,"
          f" {encoded.steps} choices, {encoded.implied} forced",file=sys.stderr)
    if isinstance(doc.payload,tuple):
        print("  retained by section",*(len(r) for r in doc.payload),file=sys.stderr)


def source_options(p):
    p.add_argument("--temporal-rank",type=int,default=0)
    p.add_argument("--presentation-law",type=int,default=0)
    p.add_argument("--sites",type=int,default=0)
    p.add_argument("--positive",type=int,default=127)
    p.add_argument("--negative",type=int,default=128)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--channels",type=int,default=1)
    p.add_argument("--bits",type=int,default=16)
    p.add_argument("--rate",type=int,default=44100)
    p.add_argument("--height",type=int,default=0)
    p.add_argument("--width",type=int,default=0)
    p.add_argument("--lanes",type=int,default=3)
    p.add_argument("--frames",type=int,default=0)
    p.add_argument("--fps",default="50")


def parameters(args):
    return {k:getattr(args,k) for k in (
        "stride","channels","bits","rate","height","width","lanes","frames","fps",
        "sites","positive","negative","temporal_rank","presentation_law")}


def beam_options(p):
    p.add_argument("--rectangle",type=int,nargs=4,action="append",default=[])
    p.add_argument("--motion",type=int,nargs=2,action="append",default=[])
    p.add_argument("--sound",type=int,nargs=2,action="append",default=[])
    p.add_argument("--slot",type=int,nargs=2,action="append",default=[],help="CHP1 interval [first,stop)")
    p.add_argument("--snapshot",type=int,nargs=2,action="append",default=[],help="snapshot and byte")
    p.add_argument("--base",type=int,default=0)
    p.add_argument("--drop",type=int)


def request(args):
    beam = Beam(rectangles=tuple(map(tuple,args.rectangle)),motion=tuple(map(tuple,args.motion)),
                sound=tuple(map(tuple,args.sound)),slots=tuple(map(tuple,args.slot)),
                snapshots=tuple(map(tuple,args.snapshot)))
    return beam if any(beam) else None


def main():
    cli = ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(required=True,dest="action")
    enc = cmd.add_parser("encode")
    enc.add_argument("kind")
    enc.add_argument("source")
    enc.add_argument("output")
    enc.add_argument("--wire")
    source_options(enc)
    for action in ("decode","inspect"):
        p = cmd.add_parser(action)
        p.add_argument("source")
        p.add_argument("--wire",action="store_true")
        p.add_argument("--jpeg-preview",action="store_true",
                       help="use a new sequential display scan for a projected JPEG")
        if action == "decode":
            p.add_argument("output")
            beam_options(p)
            p.add_argument("--through",type=int,help="retain all roots through this refinement")
            p.add_argument("--family",action="append",
                           help="keep this field in the original geometry, e.g. M for motion")
        else:
            p.add_argument("--events",type=int,default=1,help="examples per occupied section")
            p.add_argument("--keys",action="store_true",help="show serial, enclosing and mixed operands")
    prefix = cmd.add_parser("prefix",help="read a literal byte or ID prefix, without a completion seal")
    prefix.add_argument("source")
    prefix.add_argument("output",nargs="?",help="write the inherited field or display JPEG")
    prefix.add_argument("--wire",action="store_true")
    prefix.add_argument("--release",action="store_true",help="the prefix of a first live or AOT release")
    args = cli.parse_args()
    data = load(args.source)
    if args.action == "encode":
        doc = analyze_file(data,args.kind,**parameters(args))
        encoded = doc.encode()
        summary(doc,encoded)
        save(args.output,memoryview(encoded.tokens).cast("B"))
        if args.wire:
            save(args.wire,encoded.wire)
        return
    if args.action=="prefix":
        reader = ReleaseReader().current if args.release else file_reader(retain=False)
        if args.wire:
            reader.read(data)
        else:
            tape = memoryview(data).cast("H")
            if not tape or tape[0]!=LIVE_BOS:
                raise ValueError("missing start token")
            reader.consume(tape,1)
        view = file_prefix(reader)
        print(view.kind,"sealed",view.sealed,"visible",len(view.visible),file=sys.stderr)
        if isinstance(view.visible,dict):
            print("pending ports",view.pending_ports(),file=sys.stderr)
        if args.output:
            doc = view.baseline()
            save(args.output,jpeg_preview(doc) if doc.kind=="jpeg" else doc.render())
        return
    if args.wire:
        doc = file_reader(retain=False).read(data).complete()
    else:
        doc = decode_tokens(memoryview(data).cast("H"))
    if args.action == "decode":
        if beam:=request(args):
            doc = restrict_file(doc,beam,base=args.base,drop=args.drop)
        if args.through is not None or args.family:
            doc = doc.select(through=args.through,families=args.family)
        save(args.output,jpeg_preview(doc) if args.jpeg_preview else doc.render())
        return
    encoded = doc.encode(trace=args.events)
    summary(doc,encoded)
    for c in encoded.cuts:
        print(f"  {c.kind}  {c.ids-1} digits  {c.octets} bytes")
    tokens = encoded.tokens
    for e,label in coefficient_events(doc,encoded):
        print(f"  tokens[{e.start}:{e.stop}] {list(tokens[e.start:e.stop])}  {label} = {e.value}")
    if args.keys:
        for e,k in engram_keys(encoded):
            print(f"  at {e.stop} serial {k.serial} enclosure {k.enclosure} mixed {k.mixed}")
    print("canonical", data == (encoded.wire if args.wire else tokens.tobytes()))
    data = jpeg_preview(doc) if args.jpeg_preview else doc.render()
    print("synthesis SHA256",sha256(data).hexdigest())


if __name__ == "__main__":
    main()
