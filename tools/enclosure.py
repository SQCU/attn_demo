"""Encode, inspect, or synthesize a file. "-" is stdin or stdout."""
from argparse import ArgumentParser
from array import array
from contextlib import nullcontext
from pathlib import Path
import sys

from src.data.header import (CCC, LeafTokenizer, coefficient_events, frame_parts,
                             parse_frames, decode_tokens, engram_keys,
                             file_prefix, file_reader, land_leaf, leaf_spans, train_leaf)


def load(path):
    return sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()


def save(path, data):
    if path == "-":
        sys.stdout.buffer.write(data)
    else:
        Path(path).write_bytes(data)


class LeafCorpus:
    """Replay sealed value spans from CL3 records with bounded working space."""
    def __init__(self,paths):
        self.paths = paths

    def __iter__(self):
        for path in self.paths:
            data = path.read_bytes()
            reader = file_reader(retain=False).read(data)
            reader.complete()
            for _,a,b,_ in leaf_spans(reader):
                yield data[a:b]


def vocabulary(args):
    if args.method in ("land","land47"):
        model = land_leaf("3.0" if args.method=="land" else "4.7")
    else:
        if not args.records or args.size is None:
            raise SystemExit("supply --size and training CL3 records")
        model = train_leaf(args.method,LeafCorpus(args.records),size=args.size,
                           overshoot=args.overshoot)
    with args.output.open("wb") as f:
        model.save(f)
    print(f"{model.method} {len(model)} symbols, including literal bytes",file=sys.stderr)


def summary(doc, encoded):
    counts = encoded.header_counts
    print(f"  changed {counts.changed}/{counts.fields} header fields,"
          f" {counts.edits}/{counts.octets} octet exceptions,"
          f" {counts.resized} extents",file=sys.stderr)
    print(f"CL{encoded.version} {doc.disclosure} {doc.kind} metadata support ends at {encoded.metadata_support_end},"
          f" metadata at {encoded.header_end}, first support at {encoded.support_end},"
          f" publication at {encoded.position} bytes",file=sys.stderr)
    print("  retained by section",*(len(r) for r in doc.payload),file=sys.stderr)


def id_bytes(ids):
    if sys.byteorder=="little" or isinstance(ids,bytes):
        return ids
    packed = array("I",ids)
    packed.byteswap()
    return packed


def id_fragments(source,ccc):
    """Physical writes can stop even inside a little-endian ID."""
    tail = b""
    while data:=source.read1(65536):
        if ccc.leaf.method=="literal":
            yield data
            continue
        data = tail+data
        n = len(data) & ~3
        tail = data[n:]
        yield id_bytes(memoryview(data)[:n].cast("I"))
    if tail:
        raise EOFError("partial uint32 ID")


def transcode(args,ccc):
    source = nullcontext(sys.stdin.buffer) if args.source=="-" else open(args.source,"rb")
    output = nullcontext(sys.stdout.buffer) if args.output=="-" else open(args.output,"wb")
    with source as src, output as dst:
        if args.action=="pack":
            for chunk in ccc.encode_many(parse_frames(src)):
                dst.write(id_bytes(chunk))
        else:
            for doc in ccc.decode_many(id_fragments(src,ccc)):
                for chunk in frame_parts(doc):
                    dst.write(chunk)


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
    if not any((args.rectangle,args.motion,args.sound,args.slot,args.snapshot)):
        return None
    from src.data.header import Beam
    return Beam(rectangles=tuple(map(tuple,args.rectangle)),motion=tuple(map(tuple,args.motion)),
                sound=tuple(map(tuple,args.sound)),slots=tuple(map(tuple,args.slot)),
                snapshots=tuple(map(tuple,args.snapshot)))


def render(doc,preview):
    if preview:
        from src.data.header import jpeg_preview
        return jpeg_preview(doc)
    return doc.render()


def describe_prefix(reader):
    print("received",reader.position,"metadata support",reader.metadata_support_end,
          "metadata",reader.header_end,"known sections",reader.known_sections,
          "partial integer",reader.partial_integer,file=sys.stderr)
    if q:=reader.question:
        print("next",q,"suffix",reader.serial,file=sys.stderr)
        print("possible octets for this field",reader.next_bytes.hex(" "),file=sys.stderr)
        if q.scope=="value":
            s = reader.header.sections[q.owner]
            print("point",s.point(q.anchor),"context",s.context(q.anchor),file=sys.stderr)
    if reader.support_end is None:
        return
    view = file_prefix(reader)
    print(view.header.kind,"sealed",view.sealed,"visible",len(view.visible),file=sys.stderr)
    for i,s in enumerate(view.header.sections[:reader.known_sections]):
        counts = reader.support_counts(i)
        if counts.occupied:
            print(s.label,"runs",counts.runs,"first",reader.runs(i,limit=4),
                  "committed",counts.committed,"of",counts.occupied,file=sys.stderr)
    return view


def main():
    cli = ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(required=True,dest="action")
    vocab = cmd.add_parser("vocabulary",help="train on value sections or import a measured dictionary")
    vocab.add_argument("method",choices=("mingram","pathpiece","land","land47"))
    vocab.add_argument("output",type=Path)
    vocab.add_argument("records",type=Path,nargs="*")
    vocab.add_argument("--size",type=int)
    vocab.add_argument("--overshoot",type=float)
    enc = cmd.add_parser("encode")
    enc.add_argument("kind")
    enc.add_argument("source")
    enc.add_argument("output")
    enc.add_argument("--leaf",type=Path,help="CCC vocabulary, output is packed uint32 IDs")
    enc.add_argument("--disclosure",choices=("staged","whole"),default="staged",
                     help="publish support per joint level or for the whole record")
    for action in ("pack","unpack"):
        p = cmd.add_parser(action,help="convert between declared source frames and wire bytes")
        p.add_argument("--leaf",type=Path,help="CCC vocabulary for packed little-endian uint32 IDs")
        p.add_argument("source")
        p.add_argument("output")
    enc.add_argument("--spans",type=Path,help="ordered rows of role, first, stop and prerequisite ordinals (TSV)")
    source_options(enc)
    for action in ("decode","project","inspect"):
        p = cmd.add_parser(action)
        p.add_argument("source")
        p.add_argument("--leaf",type=Path,help="CCC vocabulary for packed uint32 IDs")
        if action!="inspect":
            p.add_argument("output")
            if action=="decode":
                p.add_argument("--jpeg-preview",action="store_true",help="fresh scan of projected JPEG values")
                p.add_argument("--spans",action="store_true",help="use the span inverse for older, untagged records")
            beam_options(p)
            p.add_argument("--through",type=int,help="retain all roots through this refinement")
            p.add_argument("--family",action="append",
                           help="keep this field in the original geometry, e.g. M for motion")
        else:
            p.add_argument("--events",type=int,default=1,help="examples per occupied section")
            p.add_argument("--keys",action="store_true",help="show serial, enclosing and mixed operands")
    prefix = cmd.add_parser("prefix",help="read a literal byte prefix, without a completion seal")
    prefix.add_argument("source")
    prefix.add_argument("--key",help="read completed intervals for this UTF-8 key from a stream prefix")
    prefix.add_argument("output",nargs="?",help="write the inherited field or display JPEG")
    args = cli.parse_args()
    if args.action=="vocabulary":
        return vocabulary(args)
    ccc = CCC()
    if getattr(args,"leaf",None):
        with args.leaf.open("rb") as f:
            ccc = CCC(LeafTokenizer.load(f))
    if args.action in ("pack","unpack"):
        return transcode(args,ccc)
    if args.action=="prefix" and args.key is not None:
        from src.data.header import Assembly, ReleaseReader
        key = args.key.encode()
        view = None
        stream,assembly = ReleaseReader(),Assembly()
        source = nullcontext(sys.stdin.buffer) if args.source=="-" else open(args.source,"rb")
        with source as src:
            while block := src.read1(65536):
                for doc in stream.read(block):
                    if doc.part and doc.part.key==key:
                        view = assembly.publish(doc)
        if view is None:
            raise EOFError("no complete interval for this key")
        print(view.header.kind,"sealed",view.sealed,"visible",len(view.visible),file=sys.stderr)
        if args.output:
            doc = view.baseline()
            save(args.output,render(doc,doc.kind=="jpeg"))
        return
    data = load(args.source)
    if args.action == "encode":
        from src.data.header import analyze_file
        declared = None
        if args.spans:
            from src.data.header import read_spans
            with args.spans.open(encoding="utf-8") as f:
                declared = tuple(read_spans(f))
        doc = analyze_file(data,args.kind,spans=declared,**parameters(args))
        doc = doc._replace(disclosure=args.disclosure)
        encoded = doc.encode()
        summary(doc,encoded)
        ids = ccc.pack(encoded)
        if args.leaf:
            print(f"{len(ids)} CCC IDs",file=sys.stderr)
        save(args.output,id_bytes(ids))
        return
    if args.action=="prefix":
        reader = file_reader(retain=False).read(data)
        view = describe_prefix(reader)
        if args.output:
            if view is None:
                raise EOFError("cannot render before the first complete support")
            doc = view.baseline()
            save(args.output,render(doc,doc.kind=="jpeg"))
        return
    publication = (ccc.unpack(id_bytes(memoryview(data).cast("I")))
                   if ccc.leaf.method!="literal" else None)
    if args.action in ("decode","project"):
        doc = publication.complete() if publication else decode_tokens(data)
        if beam:=request(args):
            from src.data.header import restrict_file
            doc = restrict_file(doc,beam,base=args.base,drop=args.drop)
        if args.through is not None or args.family:
            doc = doc.select(through=args.through,families=args.family)
        if args.action=="project":
            save(args.output,id_bytes(ccc.encode(doc)))
        elif args.spans:
            from src.data.header import restore_spans
            save(args.output,restore_spans(doc))
        else:
            save(args.output,render(doc,args.jpeg_preview))
        return
    # Event offsets refer to the CL bytes even when a dictionary piece
    # straddles several values. unpack has checked the exact ID spelling.
    if publication:
        print(f"canonical {ccc.leaf.method} IDs {len(data)//4}")
        data = publication.wire
        del publication
    reader = file_reader(trace=args.events,retain=False).read(data)
    doc = reader.complete()
    summary(doc,reader)
    for s in reader.stages:
        print(f"  sections [{s.first},{s.stop}) support [{s.start},{s.support_end}) "
              f"values [{s.support_end},{s.end})")
    for c in reader.cuts:
        print(f"  {c.kind}  {c.octets} bytes")
    for e,label in coefficient_events(doc,reader):
        print(f"  wire[{e.start}:{e.stop}] {list(data[e.start:e.stop])}  {label} = {e.value}")
    if args.keys:
        for e,k in engram_keys(reader):
            print(f"  at {e.stop} serial {k.serial} enclosure {k.enclosure} mixed {k.mixed}")
    if reader.version==2:
        print("CL2 archive read with whole support. Re-encoding writes CL3.")
    else:
        print("canonical",data==doc.encode().wire)


if __name__ == "__main__":
    main()
