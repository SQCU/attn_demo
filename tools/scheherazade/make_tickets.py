"""Split TinyStories into stories, take a deterministic 10% sample, emit work tickets.

The 10% sample is the ELIGIBLE POOL. How much of it actually gets generated is a
separate, reported number -- there is no silent cap here.
"""

import argparse
import hashlib
import json
import os

RAW = "data/raw/TinyStories-train.txt"
WORK = "data/scheherazade_work"
DELIM = "<|endoftext|>"


def iter_stories(path):
    buf = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == DELIM:
                s = "".join(buf).strip()
                if s:
                    yield s
                buf = []
            else:
                buf.append(line)
    s = "".join(buf).strip()
    if s:
        yield s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-ticket", type=int, default=1)
    ap.add_argument("--max-tickets", type=int, default=None,
                    help="only emit this many ticket files (pool size is still reported)")
    ap.add_argument("--min-words", type=int, default=60)
    args = ap.parse_args()

    total = 0
    pool = []
    for i, s in enumerate(iter_stories(RAW)):
        total += 1
        # deterministic 10%: hash of the index, not of the text, so the sample is
        # stable and independent of story content
        h = hashlib.sha256(str(i).encode()).digest()
        if h[0] >= 26:  # 26/256 = 10.16%
            continue
        if len(s.split()) < args.min_words:
            continue
        pool.append((i, s))

    os.makedirs(f"{WORK}/tickets", exist_ok=True)
    n_tickets = (len(pool) + args.per_ticket - 1) // args.per_ticket
    emit = n_tickets if args.max_tickets is None else min(n_tickets, args.max_tickets)
    for t in range(emit):
        chunk = pool[t * args.per_ticket:(t + 1) * args.per_ticket]
        with open(f"{WORK}/tickets/t{t:05d}.json", "w") as f:
            json.dump({"ticket": f"t{t:05d}",
                       "stories": [{"id": f"ts{idx}", "original": s} for idx, s in chunk]},
                      f, ensure_ascii=False)

    meta = {"corpus_stories": total, "pool_10pct": len(pool),
            "min_words": args.min_words, "per_ticket": args.per_ticket,
            "tickets_possible": n_tickets, "tickets_emitted": emit}
    with open(f"{WORK}/pool_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
