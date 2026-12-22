"""Account for literal support bytes at the receiver of a whole publication.

The two population sizes condition on the actual per-section counts. A log
population is a reference cost under a uniform distribution over that set.
No fit, alternate encoder or full-domain bitmap enters these measurements.
"""
from argparse import ArgumentParser
from csv import DictReader, writer
from math import lgamma, log
from pathlib import Path

from src.data.header import ReleaseReader


def choose_bits(n,k):
    if k==0 or k==n:
        return 0.
    return (lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1))/log(2)


def costs(name,source,prior,sections):
    with source.open("rb") as f:
        rx = ReleaseReader()
        record = rx.current
        doc, = (d for block in iter(lambda:f.read(65536),b"") for d in rx.read(block))
    live = runs = total = 0
    fixed_count = fixed_runs = 0.
    for i,s in enumerate(doc.sections):
        n,_,_ = s.shape
        k,r,_ = record.support_counts(i)
        bits = choose_bits(n,k)
        placed = choose_bits(k-1,r-1)+choose_bits(n-k+1,r) if k else 0.
        fixed_count += bits
        fixed_runs += placed
        live += k
        runs += r
        total += n
        sections.writerow((name,i,s.depth,s.family,n,k,r,round(bits,3),round(placed,3)))
    with prior.open() as f:
        rows = list(DictReader(f,delimiter="\t"))
    if name=="photo":
        archive = int(rows[-1]["wireBytes"])
        earlier = sum(int(x["sites"]) for x in rows if x["kind"].startswith("DCT"))
    else:
        archive = int(rows[-1]["bytes"])
        earlier = int(rows[-1]["sites"])
    return (name,total,live,runs,record.metadata_support_end,
            record.header_end-record.metadata_support_end,sum(s.support_end-s.start for s in record.stages),
            sum(s.end-s.support_end for s in record.stages),record.position,round(fixed_count/8,3),
            round(fixed_runs/8,3),earlier,archive,rx.closed)


def publish(args):
    with ((args.output/"cost.tsv").open("w") as f, (args.output/"populations.tsv").open("w") as g):
        cost = writer(f,delimiter="\t",lineterminator="\n")
        sections = writer(g,delimiter="\t",lineterminator="\n")
        cost.writerow("source extent occupied runs headerSupport headerValues bodySupport values record "
                      "uniformBytesGivenK uniformBytesGivenKR priorOccupied priorBytes closed".split())
        sections.writerow("source section stage family extent occupied runs bitsGivenK bitsGivenKR".split())
        cost.writerow(costs("photo",args.photo,args.prior/"full.jpeg.tsv",sections))
        cost.writerow(costs("film",args.film,args.prior/"stages.tsv",sections))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("photo","film","prior","output"):
        cli.add_argument(name,type=Path)
    publish(cli.parse_args())
