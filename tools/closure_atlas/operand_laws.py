"""Apply the same transformations to every recorded declaration and body.

Physical permutations happen on the framed input before parsing. Changes to a
label or coefficient are interventions on the declared observation. They need
not be valid source files. No source adapter or model is used.
"""
from argparse import ArgumentParser
from csv import DictReader
from io import BytesIO
from pathlib import Path

from src.data.header import (
    Assembly, ReleaseReader, ReleaseWriter, coefficient_matches, decode_tokens, file_prefix, file_reader,
    frame_parts, parse_frames, serialize, sparse_rows,
)
from .equivalence import PAIR, table
from .publications import levels


def observations(src):
    with (src/"records"/"records.tsv").open() as index, (src/"records"/"mixed.frames").open("rb") as f:
        for meta,doc in zip(DictReader(index,delimiter="\t"),parse_frames(f),strict=True):
            yield "frames/"+meta["name"],doc
    for path in sorted((src/"operands").glob("*.wire")):
        yield "operands/"+path.stem,decode_tokens(path.read_bytes())._replace(disclosure="staged")


def physical(doc, wire):
    lengths,header,*parts = frame_parts(doc)
    groups = list(zip(parts[::2],parts[1::2],strict=True))
    group_order = len(groups)>1
    pair_order = any(len(p)>PAIR.size for _,p in groups)
    variants = wrong_source = split = 0
    for flip_groups in range(group_order+1):
        for flip_pairs in range(pair_order+1):
            source = BytesIO()
            source.write(lengths)
            source.write(header)
            for tag,pairs in (reversed(groups) if flip_groups else groups):
                source.write(tag)
                if flip_pairs:
                    rows = memoryview(pairs).cast("B",shape=(len(pairs)//PAIR.size,PAIR.size))
                    source.write(rows[::-1].tobytes())
                else:
                    source.write(pairs)
            source.seek(0)
            observed, = parse_frames(source)
            variants+=1
            wrong_source+=observed!=doc
            split+=serialize(observed)!=wire
    return variants,wrong_source,split


def alternative(doc):
    """One legal alternative at an existing address, keeping its support fixed."""
    for j,(s,row) in enumerate(zip(doc.sections,doc.payload,strict=True)):
        if not row:
            continue
        data = row.packed()
        site,value = PAIR.unpack_from(data)
        p,m = s.product.bounds
        for other in (1,-1,0,2,-2):
            if (other!=value and -m<=other<=p and (other or s.product.encoding=="observed")):
                PAIR.pack_into(data,0,site,other)
                return doc._replace(payload=doc.payload[:j]+(sparse_rows(data),)+doc.payload[j+1:])


def locality(ledger,name,edit,record,other,expected,shared):
    """Compare the typed join with the declared effect of one intervention."""
    prefix,counts,_ = coefficient_matches(record,other,record.wire,other.wire,shared_history=True)
    total = tuple(map(sum,zip(*counts))) if counts else (0,)*12
    ledger.writerow((name,edit,prefix,*total,int(total[:3]!=expected),
                     int(total[4]!=shared),int(edit=="truncate" and total[3]!=shared)))


def transitions(name,doc,record,neighborhoods):
    meta_end,header_end = record.metadata_support_end, record.header_end
    tape = record.wire
    rx = file_reader(retain=False).read(tape[:meta_end])
    wrong_meta = rx.metadata_runs()!=record.metadata_runs()
    rx.read(tape[meta_end:header_end])
    wrong_header = rx.header!=doc._replace(payload=())
    wrong_count = 0
    start = header_end
    wire = memoryview(tape)
    for s in record.stages:
        rx.read(wire[start:s.support_end])
        wrong_count += rx.known_sections!=s.stop
        wrong_count += sum(rx.support_counts(j).occupied!=len(doc.payload[j])
                           for j in range(s.first,s.stop))
        start = s.support_end
    observed = rx.read(wire[start:]).complete()
    # All kind labels in this corpus are nonempty ASCII. Change a metadata
    # octet without changing any field extent or edit address.
    label = doc.kind[0].swapcase()+doc.kind[1:]
    changed_header = "NA"
    if label!=doc.kind:
        other = doc._replace(kind=label).encode()
        changed_header = int(other.wire[:other.metadata_support_end]!=tape[:meta_end]
                             or other.wire[:other.header_end]==tape[:header_end])
    changed_value = "NA"
    variant = alternative(doc)
    if variant is not None:
        other = variant.encode()
        alternative_wire = memoryview(other.wire)
        n = sum(map(len,doc.payload))
        locality(neighborhoods,name,"replace",record,other,(n,n,n),n-1)
        changed_value = int(alternative_wire==wire or any(
            wire[a.start:a.support_end]!=alternative_wire[b.start:b.support_end]
            for a,b in zip(record.stages,other.stages,strict=True)))
    return (int(wrong_meta),int(wrong_header),wrong_count,int(observed!=doc),
            int(serialize(observed)!=tape),changed_header,changed_value)


def edges(doc):
    last = {s.ordinal:s.depth for s in doc.sections}
    reqs = [(last[i],s.depth) for s in doc.sections for i in s.product.requires]
    return len(reqs),sum(a>=b for a,b in reqs)


def cuts(name,doc,record,ledger,neighborhoods):
    """Compare a requested view to both publication schedules.

    Remove the last occupied stage and compare every earlier commitment
    with the full run.
    """
    a,b = ReleaseWriter(),ReleaseWriter()
    rx_changed,changed_view = ReleaseReader(),Assembly()
    rx,view,reader = ReleaseReader(),Assembly(),file_reader(retain=False)
    prior = None
    start = 0
    wire = record.wire
    last = max((s.depth for s,r in zip(doc.sections,doc.payload,strict=True) if r),default=-1)
    # Only the last occupied level differs, so every earlier interval is shared.
    changed = doc.select(through=last-1)
    altered = changed.encode()
    revised = altered.wire
    kept = sum(map(len,changed.payload))
    locality(neighborhoods,name,"truncate",record,altered,(sum(map(len,doc.payload)),kept,kept),kept)
    through = doc.plan.cuts(doc.payload,record.cuts)
    other = changed.plan.cuts(changed.payload,altered.cuts)
    prefix_errors = 0
    for (depth,cut),(_,second),part,rev in zip(through,other,levels(doc,b"x"),levels(changed,b"x"),strict=True):
        expected = doc.select(through=depth)
        reader.read(wire[start:cut.octets])
        start = cut.octets
        one_view = file_prefix(reader).baseline()
        aa,bb = a.publish(part),b.publish(rev)
        received, = rx.read(aa.wire)
        reduced, = rx_changed.read(bb.wire)
        staged = view.publish(received)
        staged_reduced = changed_view.publish(reduced)
        meet = (prior is not None and (expected.select(through=depth-1)!=prior
                                      or prior.select(through=depth)!=prior))
        prior = expected
        if depth<last:
            prefix_errors += aa.wire!=bb.wire
        ledger.writerow((name,depth,int(one_view!=expected),int(one_view.select(through=depth)!=expected),
                         int(staged.baseline()!=expected),
                         int(staged_reduced.baseline()!=changed.select(through=depth)),int(meet),
                         int(expected.select(through=depth)!=expected),
                         int(prefix_errors>0) if depth<last else "NA",
                         int(wire[:start]!=revised[:second.octets]) if depth<last else "NA"))
    list(rx.read(a.finish().wire))
    list(rx_changed.read(b.finish().wire))
    return int(not rx.closed or not rx_changed.closed or view.active or changed_view.active
               or reader.complete()!=doc)


def publish(src,out):
    out.mkdir(parents=True,exist_ok=True)
    with ((out/"operands.tsv").open("w") as f,(out/"cuts.tsv").open("w") as g,
          (out/"locality.tsv").open("w") as h):
        ops = table(f,"name kind presentations parseErrors spellingErrors edges latePrerequisites "
                    "metaSupportErrors headerErrors occupancyErrors inverseErrors replayErrors "
                    "metaInterventionErrors valueInterventionErrors finishErrors")
        views = table(g,"name depth directErrors projectionErrors stagedErrors editedStageErrors meetErrors "
                       "idempotenceErrors sharedHistoryErrors progressivePrefixErrors")
        neighborhoods = table(h,"name edit commonBytes left right common inPrefix equalValue equalDigits "
                              "enclosure serial2 serial3 serial4 mixed prior3 joinErrors valueErrors prefixErrors")
        for name,doc in observations(src):
            record = doc.encode()
            ops.writerow((name,doc.kind,*physical(doc,record.wire),*edges(doc),
                          *transitions(name,doc,record,neighborhoods),cuts(name,doc,record,views,neighborhoods)))
            f.flush()
            g.flush()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    publish(args.source,args.out)
