"""Round trip real source bytes. Keep control, support and payload evidence separate."""
from argparse import ArgumentParser
from collections import Counter
from csv import writer
from hashlib import sha256
from pathlib import Path
import sys

from src.data.header import CCC, LeafTokenizer, analyze_file, read_spans


def codecs(directory):
    yield CCC()
    for path in sorted(directory.glob("*.ccv")):
        with path.open("rb") as f:
            yield CCC(LeafTokenizer.load(f))


def digest(data):
    return sha256(data).hexdigest()


def spellings(codec,record,ids):
    """Measure what is actually in the flat ID stream at the announced cuts."""
    tokens = memoryview(ids)
    wire = record.wire
    controls,values = sha256(),sha256()
    seen = pos = count = 0
    for _,a,b,j,pieces in codec.segments(record):
        chunk = tokens[pos:pos+len(pieces)]
        seen += chunk.cast("B")!=pieces.cast("B")
        pos += len(chunk)
        if j is None:
            raw = codec.leaf.decode(chunk)
            seen += len(chunk)!=b-a or raw!=wire[a:b]
            controls.update(raw)
            count += len(raw)
        else:
            values.update(wire[a:b])
    return count,controls.hexdigest(),values.hexdigest(),seen+(pos!=len(tokens))


_COLUMNS = ("source kind method vocabulary bytes sections occupied possible "
            "header_edits header_extent wire_bytes control_ids value_ids total_ids "
            "segment_mismatches source_equal canonical_ids_equal source_sha256 inverse_sha256 "
            "control_sha256 value_bytes_sha256 wire_sha256 token_buffer_sha256 occupied_by_family")


def observe(table,models,name,kind,data,*,spans=None,save=None,**options):
    doc = analyze_file(data,kind,spans=spans,**options)
    record = doc.encode()
    fields = record.header_counts
    used = Counter()
    possible = 0
    for section,rows in zip(doc.sections,doc.payload,strict=True):
        possible += section.shape[0]
        used[section.family] += len(rows)
    family = ",".join(f"{k}={n}" for k,n in sorted(used.items()))
    for codec in models:
        ids = codec.pack(record)
        n,controls,values,errors = spellings(codec,record,ids)
        restored = codec.detokenize(ids).render()
        again = codec.tokenize(restored,kind,spans=spans,**options)
        if save:
            (save/f"{name}.{codec.leaf.method}").write_bytes(restored)
        table.writerow((name,kind,codec.leaf.method,len(codec.leaf),len(data),len(doc.payload),
                        used.total(),possible,fields.edits,fields.octets,record.position,n,
                        len(ids)-n,len(ids),errors,int(data==restored),int(ids==again),
                        digest(data),digest(restored),controls,values,digest(record.wire),
                        digest(ids),family))
        del ids,again,restored


def ledger(stream):
    table = writer(stream,delimiter="\t",lineterminator="\n")
    table.writerow(_COLUMNS.split())
    return table


def main():
    from tools.enclosure import parameters, source_options
    cli = ArgumentParser(description=__doc__)
    source_options(cli)
    cli.add_argument("models",type=Path,help="directory of .ccv dictionaries (empty for literal only)")
    cli.add_argument("--atlas",type=Path,help="closure atlas directory with the raw acquisition files")
    cli.add_argument("--file",nargs=2,metavar=("KIND","SOURCE"),action="append",default=[])
    cli.add_argument("--annotated",nargs=3,metavar=("KIND","SOURCE","SPANS"),action="append",default=[])
    cli.add_argument("--save",type=Path,help="optional directory of recovered physical bytes")
    args = cli.parse_args()
    if args.save:
        args.save.mkdir(parents=True,exist_ok=True)
    models = tuple(codecs(args.models))
    table = ledger(sys.stdout)
    for kind,path,*labels in (*args.file,*args.annotated):
        spans = None
        if labels:
            with open(labels[0],encoding="utf-8") as f:
                spans = tuple(read_spans(f))
        src = Path(path)
        observe(table,models,src.name,kind,src.read_bytes(),spans=spans,save=args.save,**parameters(args))
    if args.atlas:
        from .subjects import source_files
        for src,kind,options in source_files(args.atlas):
            observe(table,models,src.name,kind,src.read_bytes(),save=args.save,**options)


if __name__=="__main__":
    main()
