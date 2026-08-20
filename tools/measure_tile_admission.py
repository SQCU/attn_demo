"""Admission-filter measurement over an OPEN collection of inputs.

A rejection filter is validated by demonstrating it accepts an open
collection — a generatively defined family that grows as the vocabulary
grows — not by rejecting things, and not by accepting the one input it
was written against. This census measures validate_candidate over:

* the GENERATIVE FAMILY: every synthesizable kernel — all device-proven
  ops as singleton epilogues plus all ordered op pairs as length-2
  chains, each in bias and no-bias variants. The family is defined by
  the vocabulary resolver, so a probe run that proves new intrinsics
  automatically enlarges the measured family.
* the MUTATION FAMILY: systematic corruptions of accepted sources
  (forbidden imports, unproven intrinsics, control-flow contraband,
  missing stores) that must be rejected, with a reasons histogram.

Output is a ledgered measurement artifact (tile_admission_measure.json):
acceptance and rejection fractions with every failing case enumerated.
No asserts; disagreement between the families and the filter is DATA.
"""

from __future__ import annotations

from argparse import ArgumentParser
import itertools
import json
from pathlib import Path

from direct_style import write_json_atomic
from tile_rollouts import validate_candidate
from tile_synthesis import resolve_vocabulary, synthesize_kernel_source

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = PROJECT_ROOT / "figures" / "vine_lowering" / "tile_admission_measure.json"

MUTATIONS = {
    "inject_os_import": lambda s: s.replace("import cuda.tile as ct", "import os\nimport cuda.tile as ct"),
    "unproven_intrinsic": lambda s: s.replace("ct.store", "ct.atomic_store", 1),
    "while_loop": lambda s: s.replace("    ct.store", "    while True:\n        break\n    ct.store"),
    "drop_store": lambda s: "\n".join(l for l in s.split("\n") if "ct.store" not in l),
    "from_import": lambda s: s.replace("import cuda.tile as ct", "from cuda.tile import kernel as ct"),
    "foreign_call": lambda s: s.replace("    ct.store", "    y = __import__('subprocess')\n    ct.store"),
    "toplevel_exec": lambda s: s + "\nprint('side effect')\n",
}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--pair-limit", type=int, default=None,
                        help="cap on ordered op pairs (default: all)")
    arguments = parser.parse_args()

    ops = sorted(resolve_vocabulary())
    singles = [(op,) for op in ops]
    pairs = list(itertools.product(ops, ops))
    if arguments.pair_limit:
        pairs = pairs[: arguments.pair_limit]
    generated, gen_failures = 0, []
    accepted_samples = []
    for chain in singles + pairs:
        for bias in (True, False):
            source, reason = synthesize_kernel_source(chain, bias)
            if source is None:
                gen_failures.append({"chain": list(chain), "bias": bias, "stage": "synthesis", "reason": reason})
                continue
            generated += 1
            ok, reasons = validate_candidate(source)
            if ok:
                if len(accepted_samples) < len(MUTATIONS):
                    accepted_samples.append(source)
            else:
                gen_failures.append({"chain": list(chain), "bias": bias, "stage": "admission", "reasons": reasons})

    mutations_total, mutation_escapes = 0, []
    reason_histogram: dict[str, int] = {}
    for index, base_source in enumerate(accepted_samples or [""]):
        for name, mutate in MUTATIONS.items():
            mutated = mutate(base_source)
            if mutated == base_source:
                continue
            mutations_total += 1
            ok, reasons = validate_candidate(mutated)
            if ok:
                mutation_escapes.append({"mutation": name, "base_index": index})
            for reason in reasons:
                key = reason.split(":")[0]
                reason_histogram[key] = reason_histogram.get(key, 0) + 1

    report = {
        "vocabulary_ops": ops,
        "generative_family": {
            "size": generated + len([f for f in gen_failures if f["stage"] == "synthesis"]),
            "synthesized": generated,
            "admitted": generated - len([f for f in gen_failures if f.get("stage") == "admission"]),
            "failures": gen_failures,
        },
        "mutation_family": {
            "size": mutations_total,
            "rejected": mutations_total - len(mutation_escapes),
            "escapes": mutation_escapes,
            "reason_histogram": reason_histogram,
        },
    }
    write_json_atomic(arguments.out, report)
    print(json.dumps({
        "ops": len(ops),
        "generative": f"{report['generative_family']['admitted']}/{report['generative_family']['size']} admitted",
        "mutations": f"{report['mutation_family']['rejected']}/{mutations_total} rejected",
        "escapes": len(mutation_escapes),
        "out": str(arguments.out),
    }, indent=1))


if __name__ == "__main__":
    main()
