"""Rank compiler mechanisms by measured expectation of improvement on ANY network.

Consumes every ledgered round row (immutable, one JIT per key) and
computes, per mechanism: coverage (fraction of drawn networks where it
FIRED — a typed run whose rewrite report fired zero mechanisms measured
the harness, not a mechanism, and lands in the ``typed_zero_fired``
residual bucket instead), conditional expected gain when applied, win
probability, and the geomean contribution — grouped by model-size
regime. This is the ranking-by-population-expectation artifact the
campaign steers by: mechanisms are ranked by what they do to a UNIFORM
DRAW, never by any individual network.

Mechanism/rung identity is DERIVED from the rows: when a row carries
per-site decision records ({site, mechanism, outcome, plan_rung, ...}),
fired mechanisms and rungs come from those records — an unknown new
mechanism ranks automatically, with no key list to edit. Rows from the
pre-decision-record era fall back to the legacy counter keys (the dead
'linear_gelu' phantom is gone). Rows are NEVER pooled across silently
different numerics: aggregation groups by each row's stamped
numeric_config identity and reports per-group expectations with n —
the identity the harness writes is finally enforced by its consumer.

Row discovery is a CLI boundary (--root/--glob, defaulting to the one
imported OUT_ROOT authority), not a __file__ re-spelling.
"""

from __future__ import annotations

import json
import math
from argparse import ArgumentParser
from pathlib import Path

from direct_style import write_json_atomic
from sample_benchmark_callgraphs import OUT_ROOT

RANK_SCHEMA = 2

# Counter keys emitted by pre-decision-record rewrite reports (legacy
# fallback only; current rows carry decision records and need no list).
LEGACY_FIRE_KEYS = ("fp8_linear", "fp8_conv1x1", "fp8_matmul",
                    "tile_epilogue", "vendor_epilogue")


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


def _decisions(row: dict):
    """The row's per-site decision records, wherever the harness put them
    (top level, inside the rewrite report, or under the typed record) —
    or None for legacy rows."""

    if isinstance(row.get("decisions"), list):
        return row["decisions"]
    rewrites = row.get("rewrites")
    if isinstance(rewrites, dict) and isinstance(rewrites.get("decisions"), list):
        return rewrites["decisions"]
    typed = row.get("typed")
    if isinstance(typed, dict):
        for key in ("decisions", "rewrites", "report"):
            value = typed.get(key)
            if isinstance(value, list) and key == "decisions":
                return value
            if isinstance(value, dict) and isinstance(value.get("decisions"), list):
                return value["decisions"]
    return None


def typed_state(row: dict) -> tuple:
    """(typed_ms, rolled_back) read from either row era."""

    typed = row.get("typed") if isinstance(row.get("typed"), dict) else {}
    ms = row.get("typed_ms") or typed.get("ms")
    rolled = bool(row.get("typed_rolled_back")) or typed.get("status") == "rolled_back"
    return ms, rolled


def fired_keys(row: dict) -> set:
    """Mechanism/rung keys that actually FIRED in this row — derived from
    decision records when present (mechanism field, plus mechanism:rung
    when the record carries plan_rung), legacy counters otherwise."""

    decisions = _decisions(row)
    if decisions is not None:
        keys = set()
        for record in decisions:
            if record.get("outcome") == "fired":
                mechanism = record.get("mechanism") or "unknown"
                keys.add(mechanism)
                rung = record.get("plan_rung")
                if rung:
                    keys.add(f"{mechanism}:{rung}")
        return keys
    rewrites = row.get("rewrites") or {}
    counters = rewrites.get("counters") if isinstance(rewrites.get("counters"), dict) else rewrites
    if not isinstance(counters, dict):
        return set()
    return {key for key in LEGACY_FIRE_KEYS if counters.get(key)}


def _ro_gain(row):
    if row.get("ro_ms"):
        return row["inductor_ms"] / row["ro_ms"]
    return None


def _typed_gain(row):
    ms, rolled = typed_state(row)
    if ms and not rolled and fired_keys(row):
        return row["inductor_ms"] / ms
    return None


def _portfolio_gain(row):
    portfolio = row.get("portfolio")
    if isinstance(portfolio, dict):
        return portfolio.get("gain_vs_inductor")
    return None


# ONE mechanism table iterated for global and bucket accumulation alike;
# display strings are presentation, the names here are the keys.
MECHANISM_TABLE = (
    ("reduce-overhead", _ro_gain),
    ("typed", _typed_gain),
    ("portfolio", _portfolio_gain),
)


def numeric_identity(row: dict) -> str:
    """The row's stamped numerics/device identity as a stable group key."""

    config = row.get("numeric_config")
    if not isinstance(config, dict) or not config:
        return "unstamped"
    return json.dumps(config, sort_keys=True, default=str)


def rank_rows(rows: list) -> dict:
    """Expectations over ONE numerics-homogeneous row group."""

    mechanisms = {name: [] for name, _extract in MECHANISM_TABLE}
    by_bucket: dict[str, dict] = {}
    rung_rows: dict[str, list] = {}
    residuals = {"typed_zero_fired": 0, "typed_rolled_back": 0}
    for row in rows:
        b = bucket(row["inductor_ms"])
        slot = by_bucket.setdefault(b, {"n": 0, **{name: [] for name, _e in MECHANISM_TABLE}})
        slot["n"] += 1
        for name, extract in MECHANISM_TABLE:
            gain = extract(row)
            if gain:
                mechanisms[name].append(gain)
                slot[name].append(gain)
        ms, rolled = typed_state(row)
        if ms and rolled:
            residuals["typed_rolled_back"] += 1
        elif ms:
            keys = fired_keys(row)
            if not keys:
                # Authorized-and-measured but zero rewrites fired: a
                # harness measurement, not a mechanism one — its own
                # residual bucket, never coverage.
                residuals["typed_zero_fired"] += 1
            else:
                gain = row["inductor_ms"] / ms if not rolled else None
                if gain:
                    for key in keys:
                        rung_rows.setdefault(key, []).append(gain)
    n = len(rows)
    report = {"n": n, "mechanisms": {}, "rungs": {}, "by_bucket": {},
              "residuals": residuals}
    for key, gains in sorted(rung_rows.items()):
        report["rungs"][key] = {
            "n": len(gains),
            "expected_gain": round(sum(gains) / len(gains), 3),
            "geomean": round(geomean(gains), 3) if geomean(gains) else None,
        }
    for name, gains in mechanisms.items():
        coverage = len(gains) / n if n else 0
        expected = sum(gains) / len(gains) if gains else None
        p_win = sum(1 for g in gains if g > 1.02) / len(gains) if gains else None
        gm = geomean(gains)
        report["mechanisms"][name] = {
            "coverage": round(coverage, 3),
            "expected_gain": round(expected, 3) if expected else None,
            "p_win": round(p_win, 3) if p_win is not None else None,
            "geomean": round(gm, 3) if gm else None,
            "n": len(gains),
        }
    for b, slot in sorted(by_bucket.items()):
        report["by_bucket"][b] = {
            "n": slot["n"],
            **{name: (round(geomean(slot[name]), 3) if geomean(slot[name]) else None)
               for name, _e in MECHANISM_TABLE},
        }
    return report


def print_group(identity: str, report: dict) -> None:
    print(f"== numerics group: {identity}")
    for key, entry in report["rungs"].items():
        print(f"rung {key:20s} n={entry['n']:3d}  E[gain|fired]={entry['expected_gain']:.3f}")
    print(f"{report['n']} measured rows in group; residuals={report['residuals']}\n")
    print(f"{'mechanism':22s} {'coverage':>9s} {'E[gain|fired]':>14s} {'P(win)':>7s} {'geomean':>8s}")
    for name, entry in report["mechanisms"].items():
        print(f"{name:22s} {entry['coverage']:9.1%} {entry['expected_gain'] or 0:14.3f} "
              f"{entry['p_win'] or 0:7.1%} {entry['geomean'] or 0:8.3f}")
    print()
    for b, slot in sorted(report["by_bucket"].items()):
        cells = "  ".join(f"{name}:{slot[name]:.3f}" for name, _e in MECHANISM_TABLE
                          if slot.get(name))
        print(f"{b:28s} n={slot['n']:3d}  {cells}")
    print()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT_ROOT,
                        help="rows root (default: the imported OUT_ROOT authority)")
    parser.add_argument("--glob", default="*/backend_round_*.json",
                        help="row-file pattern under --root")
    parser.add_argument("--out", type=Path, default=None,
                        help="report path (default: <root parent>/mechanism_expectations.json)")
    arguments = parser.parse_args()
    out = arguments.out or arguments.root.parent / "mechanism_expectations.json"
    rows = []
    for path in sorted(arguments.root.glob(arguments.glob)):
        for row in json.loads(path.read_text()):
            if row.get("inductor_ms"):
                rows.append(row)
    groups: dict[str, list] = {}
    for row in rows:
        groups.setdefault(numeric_identity(row), []).append(row)
    report = {"schema": RANK_SCHEMA, "rows": len(rows),
              "root": str(arguments.root), "glob": arguments.glob,
              "groups": {}}
    if len(groups) > 1:
        print(f"NOTE: rows span {len(groups)} distinct numeric_config identities; "
              "expectations are reported PER GROUP, never pooled.\n")
    for identity, group_rows in sorted(groups.items(), key=lambda item: -len(item[1])):
        group_report = rank_rows(group_rows)
        report["groups"][identity] = group_report
        print_group(identity, group_report)
    write_json_atomic(out, report)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
