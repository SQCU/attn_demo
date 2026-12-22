"""Record the equivalence classes of the actual framed meter publication.

The source observation is specified before evaluating its representation.
Only the physical order of the two lists of pairs is unobservable. Retain
the same prior for every row of one comparison. All parsing, reduction,
publication and replay go through the production header.
"""
from argparse import ArgumentParser
from csv import writer
from io import BytesIO
from itertools import permutations, product
from pathlib import Path
from struct import Struct

from src.data.header import (
    ReleaseWriter, SparseBytes, decode_tokens, deserialize_many, frame_parts, parse_frames,
    serialize_many, sparse_rows,
)

PAIR = Struct("<Qq")


def table(file, names):
    rows = writer(file, delimiter="\t", lineterminator="\n")
    rows.writerow(names.split())
    return rows


def pairs(items):
    return b"".join(PAIR.pack(*x) for x in items)


def observations(meter):
    meta, = meter.fields
    readings, = meter.payload
    edits = tuple(PAIR.iter_unpack(meta.bindings.packed()))
    values = tuple(PAIR.iter_unpack(readings.packed()))
    yield "signed", "all", "all", meter, edits, values
    root, = meter.roots
    roots = (root._replace(encoding="observed"),)
    for mask in product("01", repeat=len(edits)):
        active = tuple(v for v,b in zip(edits,mask) if b=="1")
        field = SparseBytes(meta.extent, sparse_rows(pairs(active)))
        for labels in product("-0v", repeat=len(values)):
            body = tuple((i,0 if mark=="0" else v) for mark,(i,v) in zip(labels,values)
                         if mark!="-")
            doc = meter._replace(roots=roots, fields=(field,), payload=(sparse_rows(pairs(body)),))
            yield "observed", "".join(mask), "".join(labels), doc, active, body


def presentations(doc, edits, values):
    # In this frame the final header field is indexed. Its pairs end at
    # the header boundary. The body has zero or one nonempty section.
    a,h,*groups = frame_parts(doc)
    lead = a+h[:len(h)-PAIR.size*len(edits)]
    tag = groups[0] if groups else b""
    for meta in permutations(edits):
        stem = lead+pairs(meta)+tag
        for body in permutations(values):
            yield stem+pairs(body)


def evaluate(meter, prior, ledger):
    classes, raw, streams, placements, headers = {}, set(), {}, {}, {}
    bad_parse = bad_inverse = bad_replay = 0
    introductions = () if prior=="fresh" else (meter,)
    for law, mask, labels, expected, edits, values in observations(meter):
        key = (law,mask,labels)
        canonical = b"".join(frame_parts(expected))
        sources, wires = set(), set()
        p = d = r = 0
        for source in presentations(expected,edits,values):
            doc, = parse_frames(BytesIO(source))
            p += doc != expected
            output = tuple(serialize_many((*introductions,doc)))
            tape = b"".join(output)
            decoded = tuple(deserialize_many((tape,)))
            d += (decoded != (*introductions,expected) or
                  b"".join(frame_parts(decoded[-1])) != canonical)
            r += tuple(serialize_many(decoded)) != output
            wires.add(tape)
            sources.add(source)
            streams.setdefault(tape,set()).add(key)
        raw.update(sources)
        classes[key] = len(sources),len(wires)
        bad_parse += p
        bad_inverse += d
        bad_replay += r
        ledger.writerow((prior,*key,len(sources),len(wires),p,d,r))
        # Conditional independence of body support from its later values.
        # The same edited sites always have the same header bytes here.
        tx = ReleaseWriter()
        for before in introductions:
            tx.publish(before)
        record = tx.publish(expected)
        addresses = tuple(i for i,_ in values)
        placements.setdefault((law,mask,addresses),set()).add(record.wire[:record.support_end])
        headers.setdefault((law,mask),set()).add(record.wire[:record.header_end])
    yield prior, len(classes), sum(n>1 for n,_ in classes.values()), len(raw), len(streams), \
        sum(n>1 for _,n in classes.values()), sum(len(s)>1 for s in streams.values()), \
        bad_parse, bad_inverse, bad_replay
    for name,group in (("fixed header",headers),("fixed support",placements)):
        if group:
            alternatives = {}
            for key,prefixes in group.items():
                for b in prefixes:
                    alternatives.setdefault(b,set()).add(key)
            yield prior+" "+name,len(group),"NA","NA",len(alternatives),sum(len(s)>1 for s in group.values()), \
                sum(len(s)>1 for s in alternatives.values()),"NA","NA","NA"


def publish(src, out):
    out.mkdir(parents=True,exist_ok=True)
    meter = decode_tokens((src/"records"/"meter.cl").read_bytes())._replace(disclosure="staged")
    with (out/"classes.tsv").open("w") as classes, (out/"equivalence.tsv").open("w") as report:
        ledger = table(classes,"prior law edits readings presentations spellings parseErrors inverseErrors replayErrors")
        totals = table(report,"scope classes multiplePresentations sourceStrings byteStrings splits merges "
                              "parseErrors inverseErrors replayErrors")
        for prior in ("fresh","after-meter"):
            totals.writerows(evaluate(meter,prior,ledger))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    publish(args.source,args.out)
