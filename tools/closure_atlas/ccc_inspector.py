"""Export small, complete CCC traces for the offline atlas. No in-browser tokenizer."""
from argparse import ArgumentParser
from pathlib import Path

from src.data.header import Span, analyze_file, parse_spans
from .ccc_publications import examples
from .ccc_report import codecs


def scenes(guest):
    original = b"Token NASA WiFi\0abc 12345"
    for key,kind,data in (
        ("words","text",original),
        ("changed","text",b"Scope VOID CODE\0def 67890"),
        ("hole","text",original.replace(b"abc",bytes(3))),
        ("octets","bytes",original),
    ):
        yield key,analyze_file(data,kind)
    word = b"tokenizers"
    for key,sizes in (("joined",(10,)),("split",(5,10))):
        spans = [Span("text",a,b) for a,b in zip((0,*sizes),sizes)]
        yield key,parse_spans(word,"declared",spans)
    for name in ("add","const"):
        yield name,analyze_file((guest/(name+".in01")).read_bytes(),"in01")
    yield from zip(("short","long","silent","void"),examples(),strict=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    cli.add_argument("guest",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    models = tuple(codecs(args.models))
    with args.output.open("w") as f:
        # Names below are fixed. Payloads and dictionary strings are hex.
        print("const cccExamples = `",file=f)
        for name,doc in scenes(args.guest):
            record = doc.encode()
            wire = record.wire
            for codec in models:
                exact = int(codec.decode(codec.pack(record))==doc)
                leaf = codec.leaf
                for segment in codec.segments(record):
                    role,a,b,j,ids = segment
                    if j is not None:
                        role = f"value-{j}"
                    trace = ",".join(f"{k}={leaf.pieces[k].hex()}" for k in ids)
                    print(name,leaf.method,exact,role,a,wire[a:b].hex(),trace,sep="\t",file=f)
        print("`.trim().split('\\n')",file=f)


if __name__=="__main__":
    main()
