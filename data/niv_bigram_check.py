#!/usr/bin/env python3
"""Verifier / helper CLI for the BSB-bigram-constrained rewrite split.

  check FILE.jsonl        -- per-record violation rate + the offending pairs
  next  WORD [PREFIX]     -- words legally allowed to follow WORD (optionally
                             filtered to those starting with PREFIX)
  prev  WORD              -- words legally allowed to precede WORD
  has   "w1 w2"           -- is this pair legal?
  word  WORD               -- does the word exist in the corpus at all?
  text  "some sentence"   -- violation rate + offending pairs for raw text

`text` and `check` also print any OOV word (a word occurring nowhere in the corpus --
a one-word sentence hides such a word from the pair check) and mwps (mean words per sentence). A rewrite chopped into
one- and two-word sentences trivially scores rate=0; mwps is what makes that visible,
so it is printed next to every rate.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import niv_bigram_lib as L  # noqa: E402

BSB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "bsb.txt")
ALLOWED, _ = L.build_bigram_set(BSB)


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd, *rest = argv
    if cmd == "check":
        tot_p = tot_v = 0
        for line in open(rest[0], encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n, b, bad = L.verify(rec["rewritten"], ALLOWED)
            tot_p += n
            tot_v += b
            print(f"{rec['id']}\tpairs={n}\tviol={b}\trate={(b/n if n else 0):.4f}"
                  f"\tmwps={L.mean_words_per_sentence(rec['rewritten']):.2f}")
            for p in bad:
                print(f"\tBAD: {p[0]} {p[1]}")
            for w in L.oov_words(rec["rewritten"], ALLOWED):
                print(f"\tOOV: {w}")
        print(f"TOTAL pairs={tot_p} viol={tot_v} rate={(tot_v/tot_p if tot_p else 0):.4f}")
    elif cmd == "next":
        w = rest[0].lower()
        pre = rest[1].lower() if len(rest) > 1 else ""
        nxt = sorted(b for a, b in ALLOWED if a == w and b.startswith(pre))
        print(f"{len(nxt)} successors of '{w}'" + (f" starting '{pre}'" if pre else ""))
        print(" ".join(nxt))
    elif cmd == "prev":
        w = rest[0].lower()
        prv = sorted(a for a, b in ALLOWED if b == w)
        print(f"{len(prv)} predecessors of '{w}'")
        print(" ".join(prv))
    elif cmd == "word":
        w = rest[0].lower()
        ok = any(w in (a, b) for a, b in ALLOWED)
        print(f"'{w}' in corpus: {ok}")
    elif cmd == "has":
        ws = L.words(rest[0].lower())
        print(all(p in ALLOWED for p in zip(ws, ws[1:])))
    elif cmd == "text":
        t = " ".join(rest)
        n, b, bad = L.verify(t, ALLOWED)
        print(f"pairs={n} viol={b} rate={(b/n if n else 0):.4f} "
              f"mwps={L.mean_words_per_sentence(t):.2f}")
        for p in bad:
            print("BAD:", p[0], p[1])
        for w in L.oov_words(t, ALLOWED):
            print("OOV:", w)
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
