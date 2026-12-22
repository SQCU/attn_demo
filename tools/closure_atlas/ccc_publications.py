"""CCC under sparse metadata, ragged publication schedules and unrelated transport cuts."""
from argparse import ArgumentParser
from csv import writer
from itertools import cycle
from pathlib import Path
from struct import pack

from src.data.header import (SparseBytes, Span, analyze_file, assemble, frame_parts,
                             parse_spans, read_spans, restore_spans, sparse_rows)
from tools.enclosure_releases import groups
from .ccc_report import codecs, digest, ledger, observe


def mixed():
    # Hard boundaries matter even where joining two strings would form
    # another Unicode scalar, contraction, word or multi-digit number.
    strings = (b"Token",b"izers",bytes(37),b"I",b"'ll",b"12345",b"\xc2",b"\xa9",
               "ΔΕΛΤΑ 가𐐷".encode(),bytes(range(256)),b"END",b"\xf6zz",b"A  B")
    first = 0
    spans = []
    for j,s in enumerate(strings):
        stop = first+len(s)
        spans.append(Span("bytes" if j==11 else "text",first,stop))
        first = stop
    return b"".join(strings),tuple(spans)


def release(doc,sizes):
    at = 0
    for n in sizes:
        yield doc.interval(b"same",at,at+n)
        at += n


def sparse(sites,header,values):
    def positions(items):
        return b"".join(pack("<Qq",k,v) for k,v in items)
    data = positions(values)
    doc = analyze_file(data,"coefficients",sites=sites,positive=65535,negative=65536)
    return doc._replace(fields=(SparseBytes(sites,sparse_rows(positions(header))),))


def examples():
    extent = 1<<48
    high = extent-1
    edits = ((7,1),(high,-8))
    return (sparse(extent,edits,((5,1),(high,2))),
            sparse(extent,edits,((5,-511),(high,32767))),
            sparse(extent,edits,()),
            sparse(extent,(),()))


def fragments(ids,steps):
    start = 0
    for n in cycle(steps):
        if start>=len(ids):
            return
        yield ids[start:start+n]
        start += n


def stream(table,name,mode,models,records,steps,source=None):
    # Only the observer holds the original bytes or a copy of the whole ID
    # stream. decode_many gets an iterator, with no release offsets.
    records = tuple(records)
    for codec in models:
        parts = tuple(codec.encode_many(records))
        buf = b"".join(parts)
        ids = memoryview(buf).cast("B" if codec.leaf.method=="literal" else "I")
        decoded = tuple(codec.decode_many(fragments(ids,steps)))
        replay = tuple(codec.encode_many(decoded))
        physical = ""
        if source is not None:
            whole, = assemble(decoded)
            physical = int(source==restore_spans(whole))
        table.writerow((name,mode,codec.leaf.method,len(records),len(ids),len(parts[0]),
                        int(decoded==records),int(parts==replay),physical,digest(buf)))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("llvm",type=Path,help="score.ll and its spans.tsv")
    args = cli.parse_args()
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    models = tuple(codecs(args.models))
    raw,spans = mixed()
    with (out/"mixed.tsv").open("w") as f:
        observe(ledger(f),models,"mixed","declared",raw,spans=spans)
    small = parse_spans(raw,"declared",spans)
    different = examples()
    with (out/"sparse.tsv").open("w") as f:
        table = writer(f,delimiter="\t",lineterminator="\n")
        table.writerow(("instance","method","domain","header_occupied","body_occupied",
                        "controls","value_ids","control_sha256","value_hex","exact"))
        for i,doc in enumerate(different):
            rec = doc.encode()
            field, = doc.fields
            for codec in models:
                ids = codec.pack(rec)
                chunks = tuple(codec.segments(rec))
                controls = b"".join(codec.leaf.decode(c.ids) for c in chunks if c.ordinal is None)
                values = b"".join(codec.leaf.decode(c.ids) for c in chunks if c.ordinal is not None)
                table.writerow((i,codec.leaf.method,field.extent,len(field.bindings),
                                len(doc.payload[0]),len(controls),len(ids)-len(controls),
                                digest(controls),values.hex(),int(codec.decode(ids)==doc)))
    records = (small,*different,small._replace(disclosure="whole"))
    with (out/"example.frames").open("wb") as f:
        for doc in records:
            f.writelines(frame_parts(doc))
    with (out/"streams.tsv").open("w") as f:
        table = writer(f,delimiter="\t",lineterminator="\n")
        table.writerow(("source","schedule","method","releases","ids","first_slice_ids",
                        "same_records","same_id_slices","source_equal","stream_sha256"))
        stream(table,"empty","close",models,(),(1,))
        stream(table,"mixed","per-id",models,records,(1,))
        stream(table,"mixed","together",models,records,(1<<20,))
        with (args.llvm/"spans.tsv").open() as labels:
            ir = (args.llvm/"score.ll").read_bytes()
            doc = parse_spans(ir,"llvm-ir",read_spans(labels))
        for mode in ("aot","low","high"):
            sizes = tuple(groups(len(doc.sections),42,mode))
            stream(table,"score.ll",mode,models,release(doc,sizes),(503,1021,31,17),ir)


if __name__=="__main__":
    main()
