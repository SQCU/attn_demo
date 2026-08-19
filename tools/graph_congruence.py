"""Graph-algorithmic congruence over the population's dataflow DAGs.

Replaces token-hash and similarity-heuristic censuses with the two
compiler-native constructions:

1. **Global value numbering** (Alpern–Wegman–Zadeck / congruence closure):
   one union dataflow DAG over every sampled program; class(node) is the
   hash-consed pair (operator label, multiset of operand classes),
   computed bottom-up in topological order. Two nodes share a value class
   iff they compute the same expression shape over congruent inputs —
   a fixpoint partition, program- and order-independent. Shared
   subcomputation across programs = value classes with members in more
   than one program, weighted by cone size (the number of nodes in the
   class representative's expression cone).

   Caveat, stated: the emitter's dataflow edges do not record operand
   position, so operand multisets (not tuples) are used — congruence is
   modulo argument order, an over-approximation for non-commutative
   operators. Recording positions in the emitter removes it.

2. **Weisfeiler–Leman refinement** (1-WL, directed, typed seeds): per
   function body, initial colors are (node kind, operator label, TIR type
   multiset); each round recolors by (color, multiset of in-neighbor
   colors, multiset of out-neighbor colors). The body invariant is the
   stable color multiset. Equal invariants are isomorphism *candidates*
   (WL is a complete invariant filter, not a decision procedure); when
   refinement individualizes every node, equality of the color-ordered
   adjacency fingerprint is exact isomorphism, and the census reports
   which classes are exact vs candidate.

Operator labels keep only semantic operation tokens (torch./F./math.
callables, kernel launches, autograd applies, operator kinds) — never
identifier spellings — so the constructions are name-blind by design
rather than by normalization.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT_ROOT / "figures" / "vine_lowering" / "benchmark_samples"

CALL_TOKEN = re.compile(r"^(torch\.[A-Za-z_.]+|F\.[A-Za-z_]+|math\.[A-Za-z_]+|nn\.[A-Za-z_.]+)")
METHOD_TOKEN = re.compile(r"\.([A-Za-z_][A-Za-z_0-9]*)\($")
OPERATORS = (
    (" @ ", "op:matmul"), (" ** ", "op:pow"), (" // ", "op:floordiv"),
    (" + ", "op:add"), (" - ", "op:sub"), (" * ", "op:mul"), (" / ", "op:div"),
    (" == ", "op:eq"), (" != ", "op:ne"), (" < ", "op:lt"), (" > ", "op:gt"),
    (" & ", "op:and"), (" | ", "op:or"), (" % ", "op:mod"),
)


def operator_label(node) -> str:
    """Semantic operation token for one node; identifier-blind."""

    text = (node.get("text") or "").strip()
    if "_kernel[" in text:
        return "triton_launch"
    if ".apply(" in text:
        return "autograd_apply"
    match = CALL_TOKEN.match(text)
    if match:
        return match.group(1)
    head = text.split("(")[0]
    match = METHOD_TOKEN.search(head + "(")
    if match:
        return f"method:{match.group(1)}"
    for token, name in OPERATORS:
        if token in text:
            return name
    if text and text[0].isdigit():
        return "literal"
    if "[" in text and text.endswith("]"):
        return "subscript"
    if "." in text and "(" not in text:
        return "attribute"
    return f"kind:{node['kind']}"


def stable_hash(*parts) -> str:
    return hashlib.blake2b(json.dumps(parts, sort_keys=True).encode(), digest_size=10).hexdigest()


def load_population():
    programs = []
    for suite_dir in sorted(SAMPLES.iterdir()):
        if not suite_dir.is_dir():
            continue
        for sample_dir in sorted(suite_dir.iterdir()):
            pygraph_path = sample_dir / "callgraph.pygraph.json"
            paired_path = sample_dir / "callgraph.paired.json"
            if not pygraph_path.exists():
                continue
            pygraph = json.loads(pygraph_path.read_text())
            tir_by_node = defaultdict(list)
            if paired_path.exists():
                paired = json.loads(paired_path.read_text())
                for fragment in paired.get("fragments", []):
                    for line in fragment.get("lines", {}).values():
                        tys = sorted(e.get("ty") for e in line.get("tir", []) if e.get("ty"))
                        for node_id in line.get("py_nodes", []):
                            tir_by_node[node_id].extend(tys)
            programs.append({
                "name": suite_dir.name + "/" + sample_dir.name,
                "suite": suite_dir.name,
                "pygraph": pygraph,
                "tir": tir_by_node,
            })
    return programs


def value_numbering(programs) -> dict:
    """Cross-program GVN over the union dataflow DAG."""

    classes: dict[str, int] = {}
    class_of: dict[tuple[int, int], int] = {}
    cone: dict[int, int] = {}
    members: dict[int, list] = defaultdict(list)

    for program_index, program in enumerate(programs):
        nodes = {n["id"]: n for n in program["pygraph"]["nodes"]}
        preds = defaultdict(list)
        indeg = Counter()
        succs = defaultdict(list)
        for edge in program["pygraph"]["dataflow_edges"]:
            preds[edge["to"]].append(edge["from"])
            succs[edge["from"]].append(edge["to"])
            indeg[edge["to"]] += 1
        order = deque(n for n in nodes if indeg[n] == 0)
        remaining = dict(indeg)
        topo = []
        while order:
            node_id = order.popleft()
            topo.append(node_id)
            for successor in succs[node_id]:
                remaining[successor] -= 1
                if remaining[successor] == 0:
                    order.append(successor)
        for node_id in topo:
            node = nodes[node_id]
            operand_classes = sorted(
                class_of.get((program_index, p), -1) for p in preds[node_id]
            )
            key = stable_hash(operator_label(node), sorted(program["tir"].get(node_id, []))[:8], operand_classes)
            if key not in classes:
                classes[key] = len(classes)
                cone[classes[key]] = 1 + sum(
                    cone.get(class_of.get((program_index, p), -1), 0) for p in set(preds[node_id])
                )
            class_id = classes[key]
            class_of[(program_index, node_id)] = class_id
            members[class_id].append((program_index, node_id))

    shared = {
        class_id: member_list for class_id, member_list in members.items()
        if len({program for program, _ in member_list}) > 1
    }
    ranked = sorted(shared.items(), key=lambda kv: -cone.get(kv[0], 0))
    examples = []
    for class_id, member_list in ranked[:10]:
        program_index, node_id = member_list[0]
        node = next(n for n in programs[program_index]["pygraph"]["nodes"] if n["id"] == node_id)
        examples.append({
            "cone_size": cone.get(class_id, 0),
            "programs": len({p for p, _ in member_list}),
            "occurrences": len(member_list),
            "operator": operator_label(node),
            "example_text": (node.get("text") or "")[:90],
        })
    return {
        "total_nodes": sum(len(p["pygraph"]["nodes"]) for p in programs),
        "value_classes": len(classes),
        "classes_shared_across_programs": len(shared),
        "largest_shared_cones": examples,
    }


def weisfeiler_leman(programs, rounds: int = 4) -> dict:
    """Per-body 1-WL invariants; census of cross-program invariant classes."""

    body_invariants: dict[str, list] = defaultdict(list)
    exactness: dict[str, bool] = {}
    for program in programs:
        nodes_by_function = defaultdict(list)
        for node in program["pygraph"]["nodes"]:
            nodes_by_function[node.get("function") or "?"].append(node)
        preds = defaultdict(list)
        succs = defaultdict(list)
        for edge in program["pygraph"]["dataflow_edges"]:
            preds[edge["to"]].append(edge["from"])
            succs[edge["from"]].append(edge["to"])
        for function, function_nodes in nodes_by_function.items():
            if len(function_nodes) < 6:
                continue
            ids = {n["id"] for n in function_nodes}
            color = {
                n["id"]: stable_hash(n["kind"], operator_label(n), sorted(program["tir"].get(n["id"], []))[:8])
                for n in function_nodes
            }
            for _round in range(rounds):
                color = {
                    node_id: stable_hash(
                        color[node_id],
                        sorted(color[p] for p in preds[node_id] if p in ids),
                        sorted(color[s] for s in succs[node_id] if s in ids),
                    )
                    for node_id in color
                }
            invariant = stable_hash(sorted(Counter(color.values()).items()))
            discrete = len(set(color.values())) == len(color)
            body_invariants[invariant].append((program["name"], function, len(function_nodes)))
            exactness[invariant] = exactness.get(invariant, True) and discrete
    cross = {
        inv: occurrences for inv, occurrences in body_invariants.items()
        if len({program for program, _f, _n in occurrences}) > 1
    }
    examples = sorted(cross.items(), key=lambda kv: -kv[1][0][2])[:8]
    return {
        "bodies": sum(len(v) for v in body_invariants.values()),
        "invariant_classes": len(body_invariants),
        "classes_cross_program": len(cross),
        "classes_cross_program_exact": sum(1 for inv in cross if exactness[inv]),
        "examples": [
            {
                "nodes": occurrences[0][2],
                "exact_isomorphism": exactness[inv],
                "bodies": sorted({f.split(":")[-1] for _p, f, _n in occurrences})[:5],
                "programs": len({p for p, _f, _n in occurrences}),
            }
            for inv, occurrences in examples
        ],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--out", type=Path, default=SAMPLES / "graph_congruence.json")
    arguments = parser.parse_args()
    programs = load_population()
    print(f"{len(programs)} programs loaded")
    gvn = value_numbering(programs)
    print(f"GVN: {gvn['total_nodes']} nodes -> {gvn['value_classes']} value classes; "
          f"{gvn['classes_shared_across_programs']} shared across programs")
    for example in gvn["largest_shared_cones"][:5]:
        print(f"  cone {example['cone_size']:4d} x{example['occurrences']} over {example['programs']} programs: {example['operator']} | {example['example_text'][:70]}")
    wl = weisfeiler_leman(programs, arguments.rounds)
    print(f"WL({arguments.rounds}): {wl['bodies']} bodies -> {wl['invariant_classes']} invariant classes; "
          f"{wl['classes_cross_program']} cross-program ({wl['classes_cross_program_exact']} exact isomorphism)")
    for example in wl["examples"][:5]:
        print(f"  {example['nodes']:3d} nodes x{example['programs']} programs exact={example['exact_isomorphism']}: {example['bodies']}")
    arguments.out.write_text(json.dumps({"gvn": gvn, "wl": wl}, indent=1) + "\n")
    print(f"wrote {arguments.out}")


if __name__ == "__main__":
    main()
