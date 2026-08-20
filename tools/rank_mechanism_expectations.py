"""Rank compiler mechanisms by measured expectation of improvement on ANY network.

Consumes every ledgered round row (immutable, one JIT per key) and
computes, per mechanism: coverage (fraction of drawn networks where it
applied), conditional expected gain when applied, win probability, and
the geomean contribution — grouped by model-size regime. This is the
ranking-by-population-expectation artifact the campaign steers by:
mechanisms are ranked by what they do to a UNIFORM DRAW, never by any
individual network. No lookup tables; the features are regime buckets.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from direct_style import write_json_atomic

ROOT = Path(__file__).resolve().parents[1] / "figures" / "vine_lowering" / "benchmark_samples"
OUT = ROOT.parent / "mechanism_expectations.json"


def bucket(ms: float) -> str:
    if ms < 1:
        return "sub-1ms (launch-tax regime)"
    if ms < 10:
        return "1-10ms"
    if ms < 50:
        return "10-50ms"
    return "50ms+ (giant)"


def geomean(values):
    values = [v for v in values if v and v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def main() -> None:
    rows = []
    for f in sorted(ROOT.glob("*/backend_round_*.json")):
        for row in json.loads(f.read_text()):
            if row.get("inductor_ms"):
                rows.append(row)
    mechanisms: dict[str, list] = {"reduce-overhead": [], "typed(fp8/tile)": [], "portfolio": []}
    by_bucket: dict[str, dict] = {}
    for r in rows:
        b = bucket(r["inductor_ms"])
        slot = by_bucket.setdefault(b, {"reduce-overhead": [], "typed(fp8/tile)": [], "portfolio": [], "n": 0})
        slot["n"] += 1
        if r.get("ro_ms"):
            g = r["inductor_ms"] / r["ro_ms"]
            mechanisms["reduce-overhead"].append(g); slot["reduce-overhead"].append(g)
        if r.get("typed_ms") and not r.get("typed_rolled_back"):
            g = r["inductor_ms"] / r["typed_ms"]
            mechanisms["typed(fp8/tile)"].append(g); slot["typed(fp8/tile)"].append(g)
        p = r.get("portfolio")
        if p:
            mechanisms["portfolio"].append(p["gain_vs_inductor"]); slot["portfolio"].append(p["gain_vs_inductor"])
    n = len(rows)
    report = {"rows": n, "mechanisms": {}, "by_bucket": {}}
    print(f"{n} measured rows across all rounds\n")
    print(f"{'mechanism':22s} {'coverage':>9s} {'E[gain|applied]':>16s} {'P(win)':>7s} {'geomean':>8s}")
    for name, gains in mechanisms.items():
        cov = len(gains) / n if n else 0
        e = sum(gains) / len(gains) if gains else None
        p_win = sum(1 for g in gains if g > 1.02) / len(gains) if gains else None
        gm = geomean(gains)
        report["mechanisms"][name] = {"coverage": round(cov, 3), "expected_gain": round(e, 3) if e else None,
                                      "p_win": round(p_win, 3) if p_win is not None else None,
                                      "geomean": round(gm, 3) if gm else None, "n": len(gains)}
        print(f"{name:22s} {cov:9.1%} {e or 0:16.3f} {p_win or 0:7.1%} {gm or 0:8.3f}")
    print()
    for b, slot in sorted(by_bucket.items()):
        report["by_bucket"][b] = {k: (round(geomean(v), 3) if isinstance(v, list) and geomean(v) else v)
                                  for k, v in slot.items()}
        print(f"{b:28s} n={slot['n']:3d}  " + "  ".join(
            f"{k}:{geomean(v):.3f}" for k, v in slot.items() if isinstance(v, list) and geomean(v)))
    write_json_atomic(OUT, report)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
