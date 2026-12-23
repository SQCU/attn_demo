"""Separate a source-level sign change from a support deletion in the declared field."""
from argparse import ArgumentParser
from csv import writer
from io import BytesIO
from pathlib import Path
from struct import Struct
import sys

from src.data.header import analyze_file, frame_parts, parse_frames, sparse_rows
from .ccc_report import codecs, digest


PAIR = Struct("<Qq")


def change(doc,j,replacement):
    rows = doc.payload
    return doc._replace(payload=(*rows[:j],replacement,*rows[j+1:]))


def sign(doc,j):
    row = doc.payload[j].packed()
    site,value = PAIR.unpack_from(row)
    PAIR.pack_into(row,0,site,-value)
    return change(doc,j,sparse_rows(row)),site,value


def spelling(codec,record,j,cut):
    pre = start = sizes = 0
    control = bytearray()
    other = {}
    for _,a,b,k,ids in codec.segments(record):
        if a<cut:
            # A stage starts between sections or inside literal controls.
            pre += len(ids) if b<=cut else cut-a
        if k is None:
            control.extend(codec.leaf.decode(ids))
        elif j==k:
            start = sizes
        else:
            other[k] = digest(ids)
        sizes += len(ids)
    return control,other,pre,start


def observe(table,models,path,kind,families):
    source = path.read_bytes()
    original = analyze_file(source,kind)
    before = original.encode()
    for family in families:
        # Last occupied section of the requested syntax field.
        j = max(i for i,(s,r) in enumerate(zip(original.sections,original.payload,strict=True))
                if s.family==family and r)
        stage = next(s for s in before.stages if s.first<=j<s.stop)
        modified,site,value = sign(original,j)
        raw = modified.render()
        parsed = analyze_file(raw,kind)
        # Deleting native syntax may require new Huffman tables, EOBs,
        # coded block patterns or packet lengths. Project the typed chart
        # here. The inverse for this leg is a declared source frame.
        blank = change(original,j,sparse_rows())
        frame = b"".join(frame_parts(blank))
        projected, = parse_frames(BytesIO(frame))
        after,missing = parsed.encode(),projected.encode()
        for codec in models:
            ids = codec.pack(before)
            alt = codec.pack(after)
            drop = codec.pack(missing)
            controls,rest,pre,start = spelling(codec,before,j,stage.start)
            c1,r1,_,_ = spelling(codec,after,j,stage.start)
            c2,r2,_,_ = spelling(codec,missing,j,stage.start)
            table.writerow((path.name,family,j,site,value,codec.leaf.method,
                            int(raw!=source),int(parsed==modified),int(codec.detokenize(alt).render()==raw),
                            int(controls==c1),int(controls!=c2),int(rest==r1==r2),
                            start,int(ids[:start]==alt[:start]),pre,int(ids[:pre]==drop[:pre]),
                            len(original.payload[j]),len(codec.decode(drop).payload[j]),
                            int(b"".join(frame_parts(codec.decode(drop)))==frame),
                            digest(source),digest(raw)))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    cli.add_argument("scene",type=Path)
    args = cli.parse_args()
    models = tuple(codecs(args.models))
    table = writer(sys.stdout,delimiter="\t",lineterminator="\n")
    table.writerow(("source family section site old_value method file_changed reparsed_as_intended "
                    "file_inverse same_sign_controls deletion_changed_controls same_other_leaves "
                    "ids_to_value equal_to_value ids_to_stage equal_to_stage occupied_before "
                    "occupied_after frame_inverse original_sha256 modified_sha256").split())
    observe(table,models,args.scene/"input.jpg","jpeg",("DCT",))
    observe(table,models,args.scene/"a.mpg","mpeg",("DCT","MV","MP2"))


if __name__=="__main__":
    main()
