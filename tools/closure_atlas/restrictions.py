"""Selection algebra of the recorded meter's two edits and four readings.

The expected views come from the finite observation classes. The native
projector sees only requested intervals. Both operands declare one fixed
axis with the same extent. In a mixed chart each uses its own frontier.
"""
from argparse import ArgumentParser
from itertools import combinations,product
from pathlib import Path

from src.data.header import SparseBytes, decode_tokens, engram_keys, file_reader, serialize
from .equivalence import PAIR,observations,table


def intervals(row):
    return (tuple((i,i+1) for i,_ in PAIR.iter_unpack(row.packed())),)


def select(doc,requests):
    axis = doc.sections[0].frontier
    meta, = doc.fields
    edits = axis.project(meta.bindings,tuple(q[0] for q in requests),None,False)
    values = axis.project(doc.payload[0],tuple(q[1] for q in requests),None,True)
    return doc._replace(fields=(SparseBytes(meta.extent,edits),),payload=(values,))


def views(meter,answer):
    reference,decoded,requests,keys = {},{},{},{}
    for law,meta,labels,doc,_,_ in observations(meter):
        if law!="observed" or not set(labels)<={"-",answer}:
            continue
        # These six bits label the external requests and never enter the wire.
        mask = int(meta+"".join("0" if x=="-" else "1" for x in labels),2)
        tape = serialize(doc)
        reference[mask] = tape
        requests[mask] = intervals(doc.fields[0].bindings),intervals(doc.payload[0])
        rx = file_reader(trace=None).read(tape)
        decoded[mask] = rx.complete()
        keys[mask] = {e.site:(e.stop,k) for e,k in engram_keys(rx)}
    return reference,decoded,requests,keys


def witness(out,name,label,i,j,a,b,left,right):
    out.writerow((name,label,f"{i:06b}",f"{j:06b}",a,b,left.serial,right.serial,
                  left.enclosure,right.enclosure))


def compare(meter,name,answer,ledger,examples):
    raw,docs,req,keys = views(meter,answer)
    full = docs[max(docs)]
    meet = join = shared = changed = serial = local = recovered = 0
    seen = set()
    for i,j in product(docs,repeat=2):
        twice = select(docs[i],(req[j],))
        together = select(full,(req[i],req[j]))
        meet += serialize(twice)!=raw[i&j]
        join += serialize(together)!=raw[i|j]
        for site in sorted(keys[i].keys() & keys[j].keys()):
            a,x = keys[i][site]
            b,y = keys[j][site]
            shared += 1
            changed += x.enclosure!=y.enclosure
            serial += x.serial!=y.serial
            local += x.semantic!=y.semantic
            if x.serial!=y.serial and x.enclosure==y.enclosure and "structural" not in seen:
                witness(examples,name,"same enclosure",i,j,site,site,x,y)
                seen.add("structural")
            if x.serial==y.serial and raw[i][:a]!=raw[j][:b]:
                recovered += 1
                if "later" not in seen:
                    witness(examples,name,"suffix after divergence",i,j,site,site,x,y)
                    seen.add("later")
    for i,events in keys.items():
        for a,b in combinations(events,2):
            x,y = events[a][1],events[b][1]
            if x.serial==y.serial and x.enclosure!=y.enclosure and "serial" not in seen:
                witness(examples,name,"same suffix",i,i,a,b,x,y)
                seen.add("serial")
    ledger.writerow((name,len(docs),len(docs)**2,meet,join,shared,local,changed,serial,recovered))


def publish(src,out):
    out.mkdir(parents=True,exist_ok=True)
    meter = decode_tokens((src/"records"/"meter.cl").read_bytes())._replace(disclosure="staged")
    with (out/"restrictions.tsv").open("w") as f, (out/"neighborhoods.tsv").open("w") as g:
        ledger = table(f,"source views orderedPairs meetErrors joinErrors sharedSites "
                       "semanticErrors enclosureErrors suffixChanges sameSuffixAfterDivergence")
        examples = table(g,"source relation leftMask rightMask leftSite rightSite "
                         "leftSuffix rightSuffix leftEnclosure rightEnclosure")
        compare(meter,"readings","v",ledger,examples)
        compare(meter,"measured-zeros","0",ledger,examples)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    publish(args.source,args.out)
