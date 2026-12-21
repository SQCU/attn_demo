"""Encode, inspect, or synthesize a file. "-" is stdin or stdout."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys

from src.data.header import analyze_file, coefficient_events, decode_tokens, file_reader, jpeg_preview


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
        "sites","positive","negative")}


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
        if action == "decode":
            p.add_argument("output")
            p.add_argument("--jpeg-preview",action="store_true",
                           help="use a new sequential display scan for a projected JPEG")
        else:
            p.add_argument("--events",type=int,default=1,help="examples per occupied section")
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
    if args.wire:
        doc = file_reader(retain=False).read(data).complete()
    else:
        doc = decode_tokens(memoryview(data).cast("H"))
    if args.action == "decode":
        save(args.output,jpeg_preview(doc) if args.jpeg_preview else doc.render())
        return
    encoded = doc.encode(trace=args.events)
    summary(doc,encoded)
    for c in encoded.cuts:
        print(f"  {c.kind}  {c.ids-1} digits  {c.octets} bytes")
    tokens = encoded.tokens
    for e,label in coefficient_events(doc,encoded):
        print(f"  tokens[{e.start}:{e.stop}] {list(tokens[e.start:e.stop])}  {label} = {e.value}")
    print("canonical", data == (encoded.wire if args.wire else tokens.tobytes()))
    print("synthesis SHA256",sha256(doc.render()).hexdigest())


if __name__ == "__main__":
    main()
