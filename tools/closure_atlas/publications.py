"""Compare one complete publication with explicit joint-resolution releases.

All operands enter from declared wire bytes. Emit the tapes, every interval,
the inverse and address-aligned byte neighborhoods. No source parser or model.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from csv import writer
from gzip import open as unzip
from hashlib import sha256
from itertools import groupby, zip_longest
from pathlib import Path

from src.data.header import (
    Assembly, ReleaseReader, ReleaseWriter, assemble, coefficient_matches, decode_tokens,
    deserialize_many, serialize, serialize_many,
)


def levels(doc,key):
    first = 0
    for _,parts in groupby(doc.sections,key=lambda s:s.depth):
        stop = first+sum(1 for _ in parts)
        yield doc.interval(key,first,stop)
        first = stop


def read(path):
    with path.open("rb") as f:
        yield from deserialize_many(iter(lambda:f.read(4093),b""))


def source(path):
    if path.suffix==".gz":
        with unzip(path,"rb") as incoming:
            doc, = deserialize_many(iter(lambda:incoming.read(1<<20),b""))
        return doc
    return decode_tokens(path.read_bytes())


def compare(left,right,folder,mode,ledger):
    names = "full","edited"
    docs = tuple(doc._replace(disclosure="whole" if mode=="whole" else "staged")
                 for doc in (left,right))
    paths = [folder/f"{name}-{mode}.cl" for name in names]
    sources = [(doc,) if mode=="whole" else levels(doc,b"x") for doc in docs]
    tx = ReleaseWriter(),ReleaseWriter()
    rx = ReleaseReader(),ReleaseReader()
    prefix = 0
    diverged = False
    sizes = [0,0]
    receivers = Assembly(),Assembly()
    records_exact = [True,True]
    with ExitStack() as stack:
        files = [stack.enter_context(p.open("wb")) for p in paths]
        for i,records in enumerate(zip(*sources,strict=True)):
            readers = [r.current for r in rx]
            publications = [t.publish(doc) for t,doc in zip(tx,records)]
            for n,(pub,dst,r) in enumerate(zip(publications,files,rx)):
                dst.write(pub.wire)
                sizes[n]+=len(pub.wire)
                received, = r.read(pub.wire)
                view = receivers[n].publish(received)
                records_exact[n] &= (received==records[n] and
                                     view.visible==docs[n].payload[:len(view.visible)])
            a,b = publications
            common,counts,_ = coefficient_matches(*readers,a.wire,b.wire,
                                                  shared_history=not diverged)
            if not diverged:
                prefix += common
                diverged = common<max(len(a.wire),len(b.wire))
            totals = tuple(map(sum,zip(*counts)))
            ledger.writerow((mode,i,records[0].sections[0].depth,records[0].sections[-1].depth,
                            len(a.wire),len(b.wire),a.header_end,a.support_end,
                            b.header_end,b.support_end,common,prefix,*totals))
            del publications,readers,a,b,pub,received,view
        for n,(t,dst,r) in enumerate(zip(tx,files,rx)):
            seal = t.finish().wire
            sizes[n]+=len(seal)
            dst.write(seal)
            list(r.read(seal))
        if not diverged:
            prefix = sizes[0]
    del receivers
    exact = []
    for target,path,intact in zip(docs,paths,records_exact):
        restored, = assemble(read(path))
        exact.append(intact and restored==target and serialize(restored)==serialize(target))
    return mode,*sizes,prefix,16*(prefix//16),*exact,all(r.closed for r in rx)


def interleave(docs,folder):
    """Independent charts can be open simultaneously, including all-default cuts."""
    path = folder/"interleaved.cl"
    def schedule():
        groups = [levels(doc,name) for doc,name in zip(docs,(b"L",b"R"))]
        for pair in zip_longest(*groups):
            yield from (p for p in pair if p is not None)
    with path.open("wb") as dest:
        for part in serialize_many(schedule()):
            dest.write(part)
    joined = tuple(assemble(read(path)))
    digest = sha256()
    for part in serialize_many(read(path)):
        digest.update(part)
    print(path.name,path.stat().st_size,"assembled",joined==docs,
          "canonical",digest.digest()==sha256(path.read_bytes()).digest())


def publish(left,right,folder):
    folder.mkdir(parents=True,exist_ok=True)
    docs = tuple(source(path) for path in (left,right))
    with ((folder/"records.tsv").open("w") as f,(folder/"prefix.tsv").open("w") as g):
        ledger,stats = (writer(file,delimiter="\t",lineterminator="\n") for file in (f,g))
        ledger.writerow(("mode record fromLevel throughLevel full edited fullMetadata fullSupportEnd editedMetadata editedSupportEnd "
                        "localPrefix streamPrefix leftSites rightSites common prefixSites value spelling "
                        "last serial2 serial3 serial4 mixed3 before3").split())
        stats.writerow("mode full edited prefix block16 exactFull exactEdited closed".split())
        for mode in ("whole","levels"):
            stats.writerow(compare(*docs,folder,mode,ledger))
    interleave(docs,folder)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("edited",type=Path)
    cli.add_argument("destination",type=Path)
    args = cli.parse_args()
    publish(args.source,args.edited,args.destination)
