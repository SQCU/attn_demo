#!/usr/bin/env python3
"""Build repair shards for the records that still violate the constraint.

Pass 1 gave every worker ten stories and its budget ran out long before the
constraint was satisfied -- the three-story pilot reached rate=0, the ten-story
shards landed near 0.29, and the difference is per-story iteration, not ability.
So repair rounds hand a worker THREE records at a time, each with its current
best text and the exact list of illegal pairs in it.

usage: niv_bigram_repair_shard.py <round> [batch_size]
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import niv_bigram_lib as L  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPL = os.path.join(REPO, "data", "splits")
ALLOWED, _ = L.build_bigram_set(os.path.join(REPO, "data", "raw", "bsb.txt"))

rnd = int(sys.argv[1])
B = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def best_texts():
    """Lowest-violation text seen for each id across every pass so far."""
    best = {}
    pats = [os.path.join(SPL, "batches", "shard*.out.jsonl")]
    pats += [os.path.join(SPL, f"repair{r}", "r*.out.jsonl") for r in range(1, rnd)]
    for pat in pats:
        for f in sorted(glob.glob(pat)):
            for line in open(f, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = rec.get("rewritten")
                if not rec.get("id") or not t:
                    continue
                n, b, bad = L.verify(t, ALLOWED)
                rate = (b / n) if n else 1.0
                if L.mean_words_per_sentence(t) < 5.0:
                    rate += 1.0  # a fragmented text never wins the tie-break
                prev = best.get(rec["id"])
                if prev is None or rate < prev[0]:
                    best[rec["id"]] = (rate, t, bad)
    return best


if __name__ == "__main__":
    best = best_texts()
    todo = [(i, t, bad) for i, (r, t, bad) in sorted(best.items()) if r > 0]
    outdir = os.path.join(SPL, f"repair{rnd}")
    os.makedirs(outdir, exist_ok=True)
    for k in range(0, len(todo), B):
        with open(os.path.join(outdir, f"r{k//B:04d}.jsonl"), "w") as f:
            for i, t, bad in todo[k:k + B]:
                f.write(json.dumps({"id": i, "current": t,
                                    "bad_pairs": [" ".join(p) for p in bad]}) + "\n")
    print(f"round {rnd}: {len(todo)} records still violating, "
          f"{(len(todo) + B - 1)//B} shards of {B}")
    print(f"clean so far: {sum(1 for r, _, _ in best.values() if r == 0)} / {len(best)}")
