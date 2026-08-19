"""Population-scale structural comparison over aligned program pairs.

Input: every benchmark-sample directory produced by
``tools/sample_benchmark_callgraphs.py`` (one aligned pair each). Output:
the cross-program structural comparison the aligned-pair featureset
exists for:

1. **Congruence census** — function bodies with identical structural
   signatures (ordered leaf sequence + TIR type multiset) across
   *different* modules, suites, or programs. This measures how much
   shared structure the population carries: the empirical density that a
   retrieval-composition compiler (fragment DB + glue) feeds on.
2. **Family clustering** — greedy cosine clustering of function-body
   feature vectors (leaves + TIR types + defect classes). Families are
   structural, not nominal: bodies cluster together regardless of what
   any package calls them.
3. **Pair-edge metrics per family** — typed-locals fraction,
   unification-conflict density, and roster defect incidence aggregated
   by family, locating where type metadata is rich, where host-language
   dynamism resists it, and where discipline defects concentrate.

All inputs are AST-static artifacts; no execution.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
import re
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from index_kernel_fragments import feature_hash, cosine, node_surface  # noqa: E402

SAMPLES = PROJECT_ROOT / "figures" / "vine_lowering" / "benchmark_samples"


def body_records(sample_dir: Path):
    """Yield one record per function body in one aligned pair."""

    try:
        pygraph = json.loads((sample_dir / "callgraph.pygraph.json").read_text())
        paired = json.loads((sample_dir / "callgraph.paired.json").read_text())
    except (OSError, json.JSONDecodeError):
        return
    roster_path = sample_dir / "callgraph.transform_roster.json"
    roster = json.loads(roster_path.read_text()) if roster_path.exists() else {"annotations": []}

    tir_by_node: dict[int, list[str]] = defaultdict(list)
    for fragment in paired.get("fragments", []):
        for line in fragment.get("lines", {}).values():
            tys = [e.get("ty") for e in line.get("tir", []) if e.get("ty")]
            for node_id in line.get("py_nodes", []):
                tir_by_node[node_id].extend(tys)

    def python_key_of_vine(path: str) -> str:
        # "#callgraph::m_pkg_mod::f_Class_method" -> "pkg_mod:Class_method"
        parts = path.split("::")
        module = parts[1][2:] if len(parts) > 1 else ""
        name = parts[-1][2:] if parts else ""
        return f"{module}:{name}"

    typed_by_function: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in paired.get("local_fanout", []):
        counts = typed_by_function[python_key_of_vine(record["function"])]
        counts[1] += 1
        if record.get("ty") not in (None, "T_Any"):
            counts[0] += 1

    defects_by_function: Counter = Counter()
    for annotation in roster.get("annotations", []):
        defects_by_function[(annotation.get("function"), annotation["defect"])] += 1

    conflicts_by_function: Counter = Counter()
    for conflict in pygraph.get("type_conflicts", []):
        site = conflict.get("site") or ""
        conflicts_by_function[site.split(" ")[0]] += 1

    by_function: dict[str, list[dict]] = defaultdict(list)
    for node in pygraph["nodes"]:
        if node["kind"] == "leaf":
            by_function[node.get("function") or "?"].append(node)

    for function, leaf_nodes in by_function.items():
        leaf_nodes.sort(key=lambda n: (n["py"].get("line") or 0, n["py"].get("col") or 0))
        sequence = [
            (node.get("text") or "").strip().split("(")[0][:40] for node in leaf_nodes
        ]
        if len(sequence) < 3:
            continue
        tir = sorted(
            Counter(t for node in leaf_nodes for t in tir_by_node.get(node["id"], ())).items()
        )
        surfaces = Counter(node_surface(node.get("text") or "") for node in leaf_nodes)
        signature = hashlib.md5(
            ("|".join(sequence) + "#" + json.dumps(tir)).encode()
        ).hexdigest()[:16]
        # Canonical signature: identifier spellings normalized so bodies
        # copied under different class/attribute names stay congruent;
        # operation tokens (torch.*, method suffixes, operators) survive.
        canonical_tokens = [
            token if token.startswith(("torch.", "F.", "math.", "nn."))
            else re.sub(r"^[A-Za-z_][A-Za-z_0-9]*", "·", re.sub(r"\bself\.[A-Za-z_0-9]+", "self.·", token))
            for token in sequence
        ]
        canonical = hashlib.md5("|".join(canonical_tokens).encode()).hexdigest()[:16]
        flattened_key = function.replace(".", "_").replace(":", ":", 1)
        flattened_key = function.split(":")[0].replace(".", "_") + ":" + function.split(":")[-1].replace(".", "_")
        defect_names = sorted(
            defect for (fn, defect), _count in defects_by_function.items() if fn == function
        )
        typed, total = typed_by_function.get(flattened_key, (0, 0))
        # Vine-side path for matching against paired fragments if needed.
        yield {
            "function": function,
            "sample": sample_dir.parent.name + "/" + sample_dir.name,
            "suite": sample_dir.parent.name,
            "leaves": len(sequence),
            "sequence": sequence,
            "signature": signature,
            "canonical": canonical,
            "tir": [t for t, _ in tir],
            "surfaces": dict(surfaces),
            "defects": defect_names,
            "typed_fraction": round(typed / total, 3) if total else None,
            "conflicts": conflicts_by_function.get(function, 0),
            "vector": feature_hash(
                [f"leaf:{s}" for s in sequence]
                + [f"tir:{t}x{c}" for t, c in tir]
                + [f"defect:{d}" for d in defect_names]
            ),
        }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.92)
    parser.add_argument("--out", type=Path, default=SAMPLES / "population_structure.json")
    arguments = parser.parse_args()

    bodies: list[dict] = []
    for suite_dir in sorted(SAMPLES.iterdir()):
        if not suite_dir.is_dir():
            continue
        for sample_dir in sorted(suite_dir.iterdir()):
            bodies.extend(body_records(sample_dir))
    print(f"{len(bodies)} function bodies across the population")

    # 1. exact congruence across distinct modules
    by_signature: dict[str, list[int]] = defaultdict(list)
    for index, body in enumerate(bodies):
        by_signature[body["signature"]].append(index)
    congruent = {
        sig: ids for sig, ids in by_signature.items()
        if len({bodies[i]["function"] for i in ids}) > 1
    }
    by_canonical: dict[str, list[int]] = defaultdict(list)
    for index, body in enumerate(bodies):
        by_canonical[body["canonical"]].append(index)
    canonical_multi_program = {
        sig: ids for sig, ids in by_canonical.items()
        if len({bodies[i]["sample"] for i in ids}) > 1
    }
    canonical_multi_suite = {
        sig: ids for sig, ids in by_canonical.items()
        if len({bodies[i]["suite"] for i in ids}) > 1
    }
    cross_sample = {
        sig: ids for sig, ids in congruent.items()
        if len({bodies[i]["sample"] for i in ids}) > 1
    }
    cross_suite = {
        sig: ids for sig, ids in congruent.items()
        if len({bodies[i]["suite"] for i in ids}) > 1
    }

    # 2. greedy cosine clustering into structural families
    order = sorted(range(len(bodies)), key=lambda i: -bodies[i]["leaves"])
    families: list[dict] = []
    assignment = [-1] * len(bodies)
    for index in order:
        body = bodies[index]
        best, best_score = None, arguments.threshold
        for family in families:
            score = cosine(body["vector"], bodies[family["exemplar"]]["vector"])
            if score >= best_score:
                best, best_score = family, score
        if best is None:
            families.append({"exemplar": index, "members": [index]})
            assignment[index] = len(families) - 1
        else:
            best["members"].append(index)
            assignment[index] = families.index(best)

    # 3. pair-edge metrics per family
    family_rows = []
    for family_id, family in enumerate(families):
        members = [bodies[i] for i in family["members"]]
        if len(members) < 2:
            continue
        typed = [m["typed_fraction"] for m in members if m["typed_fraction"] is not None]
        defects = Counter(d for m in members for d in m["defects"])
        family_rows.append({
            "family": family_id,
            "size": len(members),
            "programs": len({m["sample"] for m in members}),
            "suites": sorted({m["suite"] for m in members}),
            "exemplar": bodies[family["exemplar"]]["function"],
            "exemplar_leaves": bodies[family["exemplar"]]["leaves"],
            "median_typed": round(sorted(typed)[len(typed) // 2], 3) if typed else None,
            "total_conflicts": sum(m["conflicts"] for m in members),
            "defects": dict(defects),
        })
    family_rows.sort(key=lambda row: -row["size"])

    report = {
        "bodies": len(bodies),
        "congruence": {
            "classes_multi_module": len(congruent),
            "classes_multi_program": len(cross_sample),
            "classes_multi_suite": len(cross_suite),
            "canonical_multi_program": len(canonical_multi_program),
            "canonical_multi_suite": len(canonical_multi_suite),
            "examples_canonical_multi_program": [
                {
                    "functions": sorted({bodies[i]["function"].split(":")[-1] for i in ids})[:5],
                    "programs": len({bodies[i]["sample"] for i in ids}),
                    "leaves": bodies[ids[0]]["leaves"],
                }
                for _sig, ids in sorted(canonical_multi_program.items(), key=lambda kv: -bodies[kv[1][0]]["leaves"])[:8]
            ],
            "examples_multi_program": [
                {
                    "functions": sorted({bodies[i]["function"] for i in ids})[:4],
                    "programs": sorted({bodies[i]["sample"] for i in ids})[:4],
                    "leaves": bodies[ids[0]]["leaves"],
                }
                for _sig, ids in sorted(cross_sample.items(), key=lambda kv: -bodies[kv[1][0]]["leaves"])[:8]
            ],
        },
        "families": family_rows[:40],
        "bodies_detail": [
            {k: v for k, v in body.items() if k != "vector"} for body in bodies
        ],
    }
    arguments.out.write_text(json.dumps(report, indent=1) + "\n")
    print(
        f"congruence: {len(congruent)} strict multi-module classes "
        f"({len(cross_sample)} multi-program, {len(cross_suite)} multi-suite); "
        f"canonical: {len(canonical_multi_program)} multi-program, {len(canonical_multi_suite)} multi-suite"
    )
    print(f"families (>=2 members): {len(family_rows)}; largest:")
    for row in family_rows[:8]:
        print(
            f"  size {row['size']:3d} over {row['programs']:3d} programs {row['suites']} "
            f"typed~{row['median_typed']} defects={row['defects']} exemplar={row['exemplar'].split(':')[-1]}"
        )
    print(f"wrote {arguments.out}")


if __name__ == "__main__":
    main()
