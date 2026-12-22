"""Compare the observations available at a byte boundary across histories."""
from argparse import ArgumentParser
from itertools import combinations
from math import comb
from pathlib import Path

from src.data.header import (
    Assembly, Description, ReleaseReader, ReleaseWriter, decode_tokens,
    engram_keys, file_prefix, file_reader, serialize, sparse_rows,
)
from .equivalence import PAIR, pairs, table
from .publications import levels


def visible(rx):
    """An observation of the public receiver at suspension, without filling holes."""
    header = rx.metadata_runs() if rx.metadata_support_end is not None else None
    body = None
    if rx.support_end is not None:
        body = tuple((rx.runs(i),rx.support_counts(i)) for i in range(rx.known_sections))
    return (rx.question,rx.next_bytes,rx.stages,rx.position,rx.serial,rx.partial_integer,rx.metadata_support_end,header,
            rx.header_end,rx.header,rx.support_end,body,rx.cuts,rx.events,tuple(engram_keys(rx)))


def fragments(name,wire,doc):
    # For each u|v|w compare the live state after u then v with reading uv.
    # Continue with w and compare against the original complete observation.
    states = keys = receiver = replay = 0
    for j in range(len(wire)+1):
        direct = visible(file_reader(trace=None).read(wire[:j]))
        for i in range(j+1):
            rx = file_reader(trace=None).read(wire[:i]).read(wire[i:j])
            now = visible(rx)
            states += now[:-1]!=direct[:-1]
            keys += now[-1]!=direct[-1]
            recovered = rx.read(wire[j:]).complete()
            receiver += recovered!=doc
            replay += serialize(recovered)!=wire
    return name,len(wire),comb(len(wire)+2,2),states,keys,receiver,replay


def histories(docs,ledger):
    # Every linear extension of two three-step publication chains.
    names = tuple(docs)
    parts = {k:tuple(levels(docs[k],k.encode())) for k in names}
    count = sum(map(len,parts.values()))
    prefixes = {}
    for left in combinations(range(count),len(parts[names[0]])):
        path = tuple(names[int(i not in left)] for i in range(count))
        pos = dict.fromkeys(names,0)
        tx, rx, replay, view = ReleaseWriter(),ReleaseReader(),ReleaseWriter(),Assembly()
        pending, wire, errors, changed, visibility = set(),b"",0,0,0
        for j,key in enumerate(path):
            published = parts[key][pos[key]]
            pos[key]+=1
            if pos[key]<len(parts[key]):
                pending.add(key.encode())
            else:
                pending.discard(key.encode())
            chunk = tx.publish(published).wire
            wire += chunk
            doc, = (d for i in range(len(chunk)) for d in rx.read(chunk[i:i+1]))
            errors += doc!=published
            changed += replay.publish(doc).wire!=chunk
            live = view.publish(doc)
            n = published.part.stop
            visibility += (live.visible!=docs[key].payload[:n] or
                           live.sealed!=(key.encode() not in pending) or
                           set(rx.active)!=pending or rx.active!=tx.active)
            branch = path[:j+1]
            entry = prefixes.setdefault(branch,[0,set()])
            entry[0]+=1
            entry[1].add(wire)
        close = tx.finish().wire
        list(rx.read(close))
        changed += replay.finish().wire!=close
        ledger.writerow(("".join(path),errors,changed,visibility,int(not rx.closed)))
    return prefixes


def suspensions(name,doc,history,record):
    """Record each actual public question and digit, including omissions by position."""
    tx,rx = ReleaseWriter(),ReleaseReader()
    for before in history:
        list(rx.read(tx.publish(before).wire))
    wire = tx.publish(doc).wire
    cursor = rx.current
    for j,b in enumerate(wire):
        pending = cursor.question
        record.writerow((name,j,*pending,len(cursor.next_bytes),f"{b:02x}",
                         int(b not in cursor.next_bytes)))
        list(rx.read(wire[j:j+1]))


def occupancy(guest):
    """Retain the declared instruction supports and forget opcode distinctions."""
    product, = guest.roots
    flags = product._replace(family="port",components=("present",),bounds=(1,0))
    rows = tuple(sparse_rows(pairs((i,1) for i,_ in PAIR.iter_unpack(r.packed())))
                 for r in guest.payload)
    return Description("coefficients",(),(),(flags,),rows)


def disclose(name,doc,ledger):
    coded = doc.encode()
    tx,rx,assembly = ReleaseWriter(),ReleaseReader(),Assembly()
    size = 0
    for (depth,cut),part in zip(doc.plan.cuts(doc.payload,coded.cuts),levels(doc,b"view"),strict=True):
        expected = doc.select(through=depth)
        cursor = file_reader().read(coded.wire[:cut.octets])
        at_cut = file_prefix(cursor).baseline()
        tape = tx.publish(part).wire
        size += len(tape)
        read, = rx.read(tape)
        staged = assembly.publish(read).baseline()
        ledger.writerow((name,depth,cut.octets,*(sum(map(len,d.payload))
                        for d in (expected,at_cut)),int(at_cut!=expected),
                        int(at_cut.select(through=depth)!=expected),size,int(staged!=expected)))


def publish(src,out):
    out.mkdir(parents=True,exist_ok=True)
    wires = {n:(src/"records"/(n+".cl")).read_bytes()
             for n in ("meter","changed","measured","silent")}
    for n in ("implicit","shuffled"):
        wires[n] = (src/"operands"/(n+".wire")).read_bytes()
    docs = {n:decode_tokens(b)._replace(disclosure="staged") for n,b in wires.items()}
    with (out/"fragments.tsv").open("w") as f:
        rows = table(f,"name bytes splits stateErrors keyErrors inverseErrors replayErrors")
        for n,doc in docs.items():
            for mode in ("staged","whole"):
                source = doc._replace(disclosure=mode)
                rows.writerow(fragments(n+"/"+mode,serialize(source),source))
    with (out/"schedules.tsv").open("w") as f:
        prefixes = histories({"I":docs["implicit"],"S":docs["shuffled"]},
                            table(f,"order inverseErrors replayErrors viewErrors closeErrors"))
    with (out/"branches.tsv").open("w") as f:
        rows = table(f,"history continuations committedSpellings")
        for path,(n,forms) in sorted(prefixes.items()):
            rows.writerow(("".join(path),n,len(forms)))
    with (out/"suspensions.tsv").open("w") as f:
        rows = table(f,"name offset scope operation owner anchor digit choices taken choiceErrors")
        for name in ("implicit","shuffled"):
            for mode in ("staged","whole"):
                suspensions(name+"/"+mode,docs[name]._replace(disclosure=mode),(),rows)
        meter = docs["meter"]._replace(disclosure="whole")
        suspensions("unit-V-to-W",meter._replace(layout=(b"W",)),(meter,),rows)
    with (out/"disclosure.tsv").open("w") as f:
        rows = table(f,"name depth cut expected visible directErrors projectionErrors stagedCut stagedErrors")
        disclose("instructions",docs["implicit"],rows)
        disclose("presence-only",occupancy(docs["implicit"]),rows)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    publish(args.source,args.out)
