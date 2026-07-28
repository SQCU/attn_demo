#!/usr/bin/env python3
"""Merge worker shard outputs into data/splits/niv_bigram.jsonl and score them.

Every record is re-verified here from the source bigram set; nothing a worker
claimed about its own output is carried through.
"""
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import niv_bigram_lib as L  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BSB = os.path.join(REPO, "data", "raw", "bsb.txt")
SAMPLE = os.path.join(REPO, "data", "splits", "_sample.jsonl")
OUT = os.path.join(REPO, "data", "splits", "niv_bigram.jsonl")

ALLOWED, _ = L.build_bigram_set(BSB)
originals = {}
for line in open(SAMPLE, encoding="utf-8"):
    r = json.loads(line)
    originals[r["id"]] = r["original"]

# Pass 1 (batches/) plus every repair round (repair<N>/). A record keeps the LOWEST
# violation rate it ever achieved, so a repair round can never make a record worse; a
# rewrite that fell below the 5.0 mwps floor is pushed behind every non-fragmented one.
_pats = [os.path.join(REPO, "data", "splits", "batches", "shard*.out.jsonl")]
_pats += sorted(glob.glob(os.path.join(REPO, "data", "splits", "repair*", "r*.out.jsonl")))
rewritten = {}
for pat in _pats:
    for f in sorted(glob.glob(pat)) or [pat]:
        if not os.path.exists(f):
            continue
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = r.get("rewritten")
            if r.get("id") not in originals or not t:
                continue
            n, b, _ = L.verify(t, ALLOWED)
            score = (b / n) if n else 1.0
            if L.mean_words_per_sentence(t) < 5.0:
                score += 1.0
            score += 0.5 * bool(L.oov_words(t, ALLOWED))
            prev = rewritten.get(r["id"])
            if prev is None or score < prev[0]:
                rewritten[r["id"]] = (score, t)
rewritten = {k: v[1] for k, v in rewritten.items()}

rates, recs = [], []
for sid, orig in originals.items():
    rw = rewritten.get(sid)
    if rw is None:
        continue
    n, b, _ = L.verify(rw, ALLOWED)
    rate = (b / n) if n else 1.0
    rates.append(rate)
    recs.append({"id": sid, "original": orig, "rewritten": rw,
                 "bigram_violation_rate": round(rate, 6)})

recs.sort(key=lambda r: int(r["id"].rsplit("-", 1)[1]))
with open(OUT, "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

if rates:
    srt = sorted(rates)
    def q(p):
        return srt[min(len(srt) - 1, int(p * len(srt)))]
    print(f"records written : {len(recs)} / {len(originals)} sampled")
    print(f"perfect (rate=0): {sum(1 for r in rates if r == 0)} ({100*sum(1 for r in rates if r==0)/len(rates):.1f}%)")
    print(f"mean rate       : {statistics.mean(rates):.4f}")
    print(f"median          : {q(0.5):.4f}")
    print(f"p90 / p99 / max : {q(0.9):.4f} / {q(0.99):.4f} / {srt[-1]:.4f}")
    # baseline: the untouched originals under the same verifier
    base = [L.violation_rate(originals[r['id']], ALLOWED) for r in recs]
    print(f"baseline (originals, same verifier) mean: {statistics.mean(base):.4f}")
    # the fragmentation guard, reported next to the rate it can be traded against
    mw = [L.mean_words_per_sentence(r["rewritten"]) for r in recs]
    mwo = [L.mean_words_per_sentence(r["original"]) for r in recs]
    print(f"mwps rewritten  : mean {statistics.mean(mw):.2f}  "
          f"below-5.0 floor {sum(1 for m in mw if m < 5.0)} records")
    print(f"mwps originals  : mean {statistics.mean(mwo):.2f}")
    lr = [len(r["rewritten"].split()) / max(1, len(r["original"].split())) for r in recs]
    print(f"length ratio    : mean {statistics.mean(lr):.2f}")
    # the escape the rate cannot see: a word absent from the corpus, parked alone in a
    # one-word sentence so it never forms a pair
    oov = {r["id"]: L.oov_words(r["rewritten"], ALLOWED) for r in recs}
    nz = {k: v for k, v in oov.items() if v}
    print(f"records with OOV: {len(nz)}  words: {sorted({w for v in nz.values() for w in v})}")
