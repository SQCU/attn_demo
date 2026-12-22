"""Publish standalone records and a heterogeneous framed byte stream.

The input files are already declared observations. This command can run
under Python -S with just the core extension and the repository on its path.
"""
from argparse import ArgumentParser
from csv import writer
from hashlib import sha256
from pathlib import Path
from struct import pack

from src.data.header import (
    Axis, Description, Product, ReleaseWriter, SparseBytes, decode_tokens,
    file_reader, frame_parts, serialize, sparse_rows,
)


def pairs(data):
    return sparse_rows(b"".join(pack("<Qq",k,v) for k,v in data))


def sparse():
    n = 10**9
    roots = (Product("trace",(Axis.fixed("reading",n),),1,("level",),(2**31-1,2**31)),)
    header = SparseBytes(n,pairs([(n-1,-7),(3,43)]))
    values = [(0,3),(1,-1),(5,-2),(6,1)]
    doc = Description("meter",(b"V",),(header,),roots,(pairs(values),))
    yield "meter",doc
    yield "reordered",doc._replace(payload=(pairs(reversed(values)),))
    values[0] = (0,240000)
    yield "changed",doc._replace(payload=(pairs(values),))
    yield "updated",doc._replace(fields=(SparseBytes(n,pairs([(9,-1),(3,43)])),))
    yield "silent",doc._replace(payload=(sparse_rows(),))
    observed = roots[0]._replace(encoding="observed")
    yield "measured",doc._replace(roots=(observed,),payload=(pairs([(5,0)]),))


def meters(dest):
    for name,doc in sparse():
        record = doc.encode()
        data = record.wire
        (dest/(name+".cl")).write_bytes(data)
        if name=="meter":
            i,j,k = record.metadata_support_end,record.header_end,record.support_end
            rx = file_reader()
            with (dest/"meter.txt").open("w") as out:
                print("Metadata support",i,data[:i].hex(" "),file=out)
                print("Changed ranges",rx.read(data[:i]).metadata_runs(),file=out)
                print("Metadata values",j-i,data[i:j].hex(" "),file=out)
                rx.read(data[i:j])
                print("Body support",k-j,data[j:k].hex(" "),file=out)
                print("Site ranges",rx.read(data[j:k]).runs(0),file=out)
                print("Body values",len(data)-k,data[k:].hex(" "),file=out)
                recovered = rx.read(data[k:]).complete()
                print("Equal",recovered==doc,"canonical",serialize(recovered)==data,file=out)
        yield name,doc


def records(dest,paths):
    yield from meters(dest)
    for path in paths:
        yield path.stem,decode_tokens(path.read_bytes())


def publish(dest,paths):
    dest.mkdir(parents=True,exist_ok=True)
    tx = ReleaseWriter()
    offset = 0
    with ((dest/"mixed.frames").open("wb") as raw,(dest/"mixed.cl").open("wb") as stream,
          (dest/"records.tsv").open("w") as f):
        ledger = writer(f,delimiter="\t",lineterminator="\n")
        ledger.writerow("name kind roots sections sites metaSupportEnd metadataEnd supportEnd bytes "
                        "valueBytes start streamMetaEnd streamSupportEnd streamBytes sha256".split())
        for name,doc in records(dest,paths):
            for chunk in frame_parts(doc):
                raw.write(chunk)
            rec = doc.encode()
            part = tx.publish(doc)
            stream.write(part.wire)
            ledger.writerow((name,doc.kind,len(doc.roots),len(doc.sections),sum(map(len,doc.payload)),
                            rec.metadata_support_end,rec.header_end,rec.support_end,rec.position,
                            sum(s.end-s.support_end for s in rec.stages),offset,part.header_end,part.support_end,
                            len(part.wire),sha256(rec.wire).hexdigest()))
            offset += len(part.wire)
        stream.write(tx.finish().wire)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("destination",type=Path)
    cli.add_argument("publications",nargs="*",type=Path)
    args = cli.parse_args()
    publish(args.destination,args.publications)
