"""Equal prefixes and pre-hash Engram addresses on the actual published IDs.

Compare complete JPEGs and full audiovisual tapes. Stream each movie a
release at a time. A matching release boundary never resets the prefix.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from csv import DictReader, writer
from gzip import open as unzip
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

from src.data.header import ReleaseReader, Video, coefficient_matches, file_reader
from .subjects import SELECTIONS

COUNTS = "leftSites rightSites common prefixSites value spelling last serial2 serial3 serial4 mixed3 before3".split()


def rows(path):
    with path.open() as f:
        return list(DictReader(f,delimiter="\t"))


def table(stack,path,columns):
    out = writer(stack.enter_context(path.open("w")),delimiter="\t",lineterminator="\n")
    out.writerow(columns.split())
    return out


class Record(NamedTuple):
    reader: object
    ids: memoryview
    offset: int

    def label(self,index):
        # The input-only start exists only in the first record on the tape.
        virtual = self.reader.position[0]-len(self.ids)
        return next(c.kind for c in self.reader.cuts if c.ids-virtual>index)


def performances(root,stack):
    photos = {}
    for key in (*SELECTIONS,"both"):
        ids = memoryview((root/(key+".u16")).read_bytes()).cast("H")
        photos[key] = Record(file_reader(retain=False).consume(ids,1),ids,0)
    yield "jpeg",0,photos
    streams = {k:stack.enter_context(unzip(root/(k+".u16.gz"),"rb")) for k in SELECTIONS}
    readers = {k:ReleaseReader() for k in streams}
    ends = dict.fromkeys(streams,0)
    lengths = [rows(root/(k+".tsv")) for k in streams]
    for ledgers in zip(*lengths,strict=True):
        group = {}
        for (key,f),ledger in zip(streams.items(),ledgers):
            end = int(ledger["endID"])
            ids = memoryview(f.read(2*(end-ends[key]))).cast("H")
            rx = readers[key]
            group[key] = Record(rx.current,ids,ends[key])
            doc, = rx.consume(ids)
            ends[key] = end
        yield "movie",int(ledgers[0]["start"]),group
    for key,f in streams.items():
        list(readers[key].consume(memoryview(f.read()).cast("H")))
        print(key,ends[key]+1,"closed",readers[key].closed)


def suffix(ids,stop,n):
    return " ".join(map(str,ids[stop-n:stop]))


def observe(root,scene):
    lengths = {(r["kind"],r["view"]):int(r["ids"])+1 for r in rows(root/"fields.tsv")}
    sums = defaultdict(Counter)
    diverged = set()
    with ExitStack() as stack:
        prefix = table(stack,root/"prefix-matches.tsv",
                       "scene kind ref view refIDs viewIDs lcp block16 block32 block64 block128 section leftID rightID")
        examples = table(stack,root/"key-examples.tsv",
                         "scene kind ref view frame section site value leftStop rightStop leftIDs rightIDs leftS3 rightS3")
        local = table(stack,root/"release-matches.tsv",
                      "scene kind ref view frame leftStart rightStart leftLength rightLength localLCP section")
        costs = table(stack,root/"section-costs.tsv","scene kind view frame part level possible occupied ids")
        for kind,start,records in performances(root,stack):
            doc = records["full"].reader.complete()
            if kind=="movie":
                info = Video.read(doc.layout)
                parts = list(info.schedule(info.audio(doc.fields)))
            else:
                parts = [("DCT",n,None) for n in (1,2,4,8)]
            for view,rec in records.items():
                last = rec.reader.cuts[0].ids
                cuts = iter(rec.reader.cuts[1:])
                for (name,depth,dims),r in zip(parts,rec.reader.complete().payload,strict=True):
                    end = next(cuts).ids if len(r) else last
                    costs.writerow((scene,kind,view,start,name,depth,dims[0] if dims else "-",len(r),end-last))
                    last = end
                costs.writerow((scene,kind,view,start,"header",-1,"-",0,rec.reader.cuts[0].ids-1))
                costs.writerow((scene,kind,view,start,"end",-1,"-",0,rec.reader.position[0]-last))
            for ref,view in combinations(records,2):
                key = (scene,kind,ref,view)
                a,b = records[ref],records[view]
                n,sections,witnesses = coefficient_matches(a.reader,b.reader,a.ids,b.ids,
                                                            shared_history=key not in diverged)
                changed = n<max(len(a.ids),len(b.ids))
                label = a.label(n) if n<len(a.ids) else "end"
                local.writerow((*key,start,a.offset,b.offset,len(a.ids),len(b.ids),n,label))
                if changed and key not in diverged:
                    L = a.offset+n
                    hits = [L//size*size for size in (16,32,64,128)]
                    prefix.writerow((*key,lengths[kind,ref],lengths[kind,view],L,*hits,label,
                                     a.ids[n] if n<len(a.ids) else "-",b.ids[n] if n<len(b.ids) else "-"))
                    diverged.add(key)
                for counts,(family,depth,_) in zip(sections,parts,strict=True):
                    sums[(*key,family,depth)].update(dict(zip(COUNTS,counts,strict=True)))
                if start==0:
                    for (sec,i,j,site,value),(_,k,m,_,_) in witnesses:
                        examples.writerow((*key,start,sec,site,value,a.offset+j,b.offset+m,
                                           suffix(a.ids,j,j-i),suffix(b.ids,m,m-k),
                                           suffix(a.ids,j,3),suffix(b.ids,m,3)))
        out = table(stack,root/"key-matches.tsv","scene kind ref view part level "+" ".join(COUNTS))
        for key,c in sums.items():
            out.writerow((*key,*(c[n] for n in COUNTS)))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("scene",type=int)
    cli.add_argument("root",type=Path)
    args = cli.parse_args()
    observe(args.root,args.scene)
