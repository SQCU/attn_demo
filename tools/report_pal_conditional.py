"""Cluster uncertainty by source episode for frozen PAL inference."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import quantiles

from src.artifact_publication import write_json_atomic
from src.literal_json import literal_json_loads


def confidence(values):
    percentiles = quantiles(values,n=40,method="inclusive")
    return [percentiles[0],percentiles[-1]]


def independent(folder):
    ranks = [literal_json_loads(p.read_text()) for p in sorted(folder.glob("iid-*.json"))]
    policy = ranks[0]["policy"]
    def aggregate(name):
        docs,groups = defaultdict(list),defaultdict(list)
        for rank in ranks:
            if rank["feature"]:
                continue
            for records,field in ((docs,"programs"),(groups,"groups")):
                for key,row in rank["scores"][name][field].items():
                    records[key].append(row)
        def score(rows):
            n,p,q,u = map(sum,zip(*rows))
            return dict(count=n,bits=p/n,ppl=2**(p/n),legal_bits=q/n,legal_ppl=2**(q/n),
                        uniform_legal_bits=u/n)
        cases = [tuple(map(sum,zip(*rows))) for rows in docs.values()]
        rng = Random(policy["seed"])
        boot = [score(rng.choices(cases,k=len(cases))) for _ in range(policy["bootstrap"])]
        return dict(**score(cases),programs=len(cases),
                    intervals={k:confidence([b[k] for b in boot]) for k in ("bits","ppl","legal_ppl")},
                    groups={k:score(rows) for k,rows in groups.items()})
    return dict(checkpoint=ranks[0]["checkpoint"],source=ranks[0]["source"],
                code=ranks[0]["code"],ranks=len(ranks),policy=policy,
                **{key:aggregate(key) for key in ranks[0]["scores"]})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    args = cli.parse_args()
    result = independent(args.folder/"iid24")
    write_json_atomic(args.folder/"independent.json",result)
    for key in ("mixture","uniform_window"):
        print(key,{k:v for k,v in result[key].items() if k!="groups"})


if __name__ == "__main__":
    main()
