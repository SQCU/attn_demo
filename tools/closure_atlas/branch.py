"""Apply only one family of the observed beam to one release at a time."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from src.data.header import ReleaseWriter, coefficient_matches, file_reader
from .neighborhoods import performances, rows, table
from .subjects import FRAMES


def branches(root,scene):
    starts = [int(row["start"]) for row in rows(root/"full.tsv")]
    locations = {0:"first",next((t for t in starts if t>=FRAMES//2),starts[-1]):"second half",starts[-1]:"last"}
    if len(starts)==1:
        locations = {0:"whole"}
    end = int(rows(root/"full.tsv")[-1]["endID"])+1
    stream = ReleaseWriter()
    with ExitStack() as stack:
        ledger = table(stack,root/"isolated.tsv",
                       "scene when frame beam family prefix block16 targetIDs unchangedTail removedSites identicalPrior section")
        for kind,start,records in performances(root,stack):
            if kind!="movie":
                continue
            full = records["full"]
            doc = full.reader.complete()
            prior = stream.prior
            stream.publish(doc)
            if start not in locations:
                continue
            schedule = doc.plan.sections
            # Retain the other subject and its sound half.
            key = "b" if start==0 else "a"
            beam = records[key].reader.complete()
            last_motion = max((s.depth for s in schedule if s.family=="M"),default=None)
            choices = ("I","A") if last_motion is None else ("I","M","A",f"M{last_motion}")
            for selected in choices:
                pieces = tuple(b if selected in (s.family,s.family+str(s.depth)) else a
                               for s,a,b in zip(schedule,doc.payload,beam.payload,strict=True))
                version = doc._replace(payload=pieces)
                branch = ReleaseWriter()
                branch.prior = prior
                change = branch.publish(version)
                reader = file_reader(prior,retain=False).consume(change.tokens,start=int(start==0))
                n,counts,_ = coefficient_matches(full.reader,reader,full.ids,change.tokens,shared_history=True)
                removed = sum(c[0]-c[1] for c in counts)
                total = end+len(change.tokens)-len(full.ids)
                lcp = full.offset+n if removed else end
                hit = min(lcp,total-1)//16*16
                ledger.writerow((scene,locations[start],start,key,selected,lcp,hit,total,
                                 end-full.offset-len(full.ids),removed,int(branch.prior==stream.prior),
                                 full.label(n) if removed else "unchanged"))
                del version,reader,change


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("scene",type=int)
    cli.add_argument("root",type=Path)
    args = cli.parse_args()
    branches(args.root,args.scene)
