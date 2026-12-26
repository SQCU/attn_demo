"""Measure ordered CHP1 parameter files against the immutable FSQ8 descriptions."""
from argparse import ArgumentParser
from contextlib import ExitStack
from csv import writer
from hashlib import sha256
import json
from pathlib import Path

import torch

from src.data.dataset_service import cpu_tensor_byte_view
from src.data.header import (
    Beam, CHIRPLET_HEADER, ReleaseWriter, ReleaseReader, analyze_file, chirplet_field_widths,
    chirplet_tokens_description, decode_tokens, file_prefix, file_reader, restrict_file,
)


def table(stack,path,columns):
    out = writer(stack.enter_context(path.open("w")),delimiter="\t",lineterminator="\n")
    out.writerow(columns.split())
    return out


def measure(source,dest,first,stride):
    dest.mkdir(exist_ok=True)
    members = json.loads((source/"catalog.json").read_bytes())["members"]
    tx,rx = ReleaseWriter(),ReleaseReader()
    with ExitStack() as stack:
        codes = stack.enter_context((source/"descriptions.bin").open("rb"))
        tokens = stack.enter_context((source/"tokens.bin").open("rb"))
        out = table(stack,dest/"parameters.tsv",
                    "index source rank channels slots scalars highChanges lowChanges independentLow "
                    "oldIDs headerIDs highIDs newIDs streamHeaderIDs highBytes wireBytes selectedIDs "
                    "sourceMatch exact prefixExact highBodySpelling selectiveExact streamExact sha256")
        for m in members[first::stride]:
            codes.seek(m["description_offset"])
            raw = codes.read(m["description_bytes"])
            tokens.seek(m["token_offset"])
            old = chirplet_tokens_description(memoryview(tokens.read(2*m["token_count"])).cast("H"))
            doc = analyze_file(raw,"chp",temporal_rank=old.temporal_rank,presentation_law=old.presentation_law)
            written = doc.encode()
            _,r,c,_,_,k,_,_ = CHIRPLET_HEADER.unpack_from(raw)
            width = sum(chirplet_field_widths(r,c))
            body = k*width
            values = torch.frombuffer(bytearray(raw[-body:]),dtype=torch.uint8).view(k,width)
            high = values&240
            coarse = raw[:-body]+bytes(cpu_tensor_byte_view(high).view)
            expected = bytearray(coarse)
            (_,cut),_ = doc.plan.cuts(doc.payload,written.cuts)
            wire = written.wire
            ids = wire
            view = file_reader().read(wire[:cut.octets])
            prefix = file_prefix(view).baseline()
            preview = prefix.render()
            restored = view.read(ids[cut.octets:]).complete()
            selected = restrict_file(doc,Beam(slots=((0,1),(k-1,k))))
            kept = selected.encode()
            sample = decode_tokens(kept.wire).render()
            expected[len(raw)-body:len(raw)-body+width] = raw[len(raw)-body:len(raw)-body+width]
            expected[-width:] = raw[-width:]
            release = tx.publish(doc)
            received, = rx.read(release.wire)
            changes = [sum(len(row) for s,row in zip(doc.plan.sections,doc.payload,strict=True)
                           if s.depth==d) for d in (0,1)]
            digest = sha256(raw).hexdigest()
            out.writerow((m["ordinal"],m["source"],r,c,k,body,*changes,int(((values<16)&(values!=0)).sum()),
                          m["token_count"],written.cuts[0].octets,cut.octets,len(ids),release.header_end,
                          cut.octets,len(wire),len(kept.wire),old.payload==raw and digest==m["description_sha256"],
                          doc==restored==decode_tokens(ids) and restored.render()==raw and restored.encode().wire==ids,
                          preview==coarse,
                          kept.wire[kept.support_end:kept.support_end+cut.octets-written.support_end]==wire[written.support_end:cut.octets],
                          sample==expected,received==doc,digest))
            if m["ordinal"]<4:
                stem = dest/str(m["ordinal"])
                stem.with_suffix(".wire").write_bytes(wire)
                stem.with_suffix(".high").write_bytes(wire[:cut.octets])
                stem.with_suffix(".selected").write_bytes(kept.wire)
        list(rx.read(tx.finish().wire))
        print(first,stride,"closed",rx.closed)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--first",type=int,default=0)
    p.add_argument("--stride",type=int,default=1)
    args = p.parse_args()
    measure(args.source,args.dest,args.first,args.stride)
