"""Collect codex ticket outputs -> data/splits/scheherazade.jsonl, scoring FK ourselves.

Failures are NOT discarded: every generated story lands in the jsonl with its real
per-level grades and a `monotonic` flag, and the non-monotonic fraction is reported.
"""

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fk import fk_grade  # noqa: E402

W = "data/scheherazade_work"
OUT = "data/splits/scheherazade.jsonl"


def assemble(levels):
    """Deterministic nested rendering: each level introduces the one below it."""
    parts = []
    for lv in levels:
        parts.append(f"<<< depth {lv['depth']} >>>\n{lv['text'].strip()}")
    return "\n\n".join(parts)


def main():
    rows = []
    bad_json = []
    for name in sorted(os.listdir(f"{W}/out")):
        if not name.endswith(".json"):
            continue
        tid = name[:-5]
        try:
            gen = json.load(open(f"{W}/out/{name}"))
            src = json.load(open(f"{W}/tickets/{tid}.json"))
        except Exception as e:
            bad_json.append((tid, str(e)))
            continue
        lv_in = gen.get("levels") or []
        if len(lv_in) != 5:
            bad_json.append((tid, f"levels={len(lv_in)}"))
            continue
        lv_in = sorted(lv_in, key=lambda d: d["depth"])
        levels = []
        for lv in lv_in:
            g, nw, ns, ny = fk_grade(lv["text"])
            levels.append({"depth": int(lv["depth"]), "text": lv["text"].strip(),
                           "fk_grade": None if g is None else round(g, 4),
                           "n_words": nw, "n_sentences": ns, "n_syllables": ny})
        gs = [l["fk_grade"] for l in levels]
        mono = all(a is not None and b is not None and b > a
                   for a, b in zip(gs, gs[1:]))
        rows.append({"id": src["stories"][0]["id"],
                     "original": src["stories"][0]["original"],
                     "nested_text": assemble(levels),
                     "levels": levels,
                     "monotonic": mono})

    os.makedirs("data/splits", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    n_mono = sum(r["monotonic"] for r in rows)
    print(f"stories written      : {n}  -> {OUT}")
    print(f"unparseable outputs  : {len(bad_json)}")
    if n:
        print(f"strictly monotonic   : {n_mono}/{n} = {n_mono/n:.4f}")
        print(f"NOT monotonic        : {n-n_mono}/{n} = {(n-n_mono)/n:.4f}")
        print()
        print(f"{'depth':>5} {'mean':>8} {'median':>8} {'p10':>8} {'p90':>8} {'min':>8} {'max':>8}")
        for d in range(1, 6):
            gs = sorted(l["fk_grade"] for r in rows for l in r["levels"]
                        if l["depth"] == d and l["fk_grade"] is not None)
            if not gs:
                continue
            p = lambda q: gs[min(len(gs) - 1, int(q * len(gs)))]
            print(f"{d:>5} {statistics.mean(gs):8.2f} {statistics.median(gs):8.2f} "
                  f"{p(0.10):8.2f} {p(0.90):8.2f} {gs[0]:8.2f} {gs[-1]:8.2f}")
        # where do the violations happen
        print("\nviolations by adjacent pair (depth d -> d+1):")
        for d in range(1, 5):
            v = sum(1 for r in rows
                    if r["levels"][d]["fk_grade"] <= r["levels"][d - 1]["fk_grade"])
            print(f"  {d}->{d+1}: {v}/{n} = {v/n:.4f}")
    if bad_json:
        print("\nbad outputs:", bad_json[:20])


if __name__ == "__main__":
    main()
