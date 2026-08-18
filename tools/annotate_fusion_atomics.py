"""Annotate the paired Vine/Python graph with kernel-fusion atomics.

A lookup table of *fusion atomics* is matched against the loop records that
``tools/pair_vine_pygraph.py`` derives from Vine's lowering (loop kind,
independent-vs-carried iterations from the analyzer's per-interface
liveness, the ordered kernel sequence of the body, borrowed containers).
Each match is written back onto the Python graph node it pairs with, so the
annotation addresses the exact Python statement a rewrite has to touch and
the VIR stages/interfaces that evidence it.

The atomics are structural claims, not rewrites; a rewrite for an atomic is
a separate change measured by its own benchmark
(``tools/benchmark_prepare_interval_fusion.py`` for the first one).
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import re
from typing import NamedTuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "figures" / "vine_lowering" / "encoder_callgraph"

PLUMBING_PREFIXES = ("k_op_unpack", "k_getattr", "k_op_getitem", "k_int_", "k_len_", "k_min_", "k_max_", "k_triton_cdiv", "k_m_stride", "k_m_shape", "k_m_append")
POINTWISE_PREFIXES = ("k_op_", "k_m_to_", "k_m_square", "k_torch_where", "k_m_float", "k_m_int")


class Atomic(NamedTuple):
    name: str
    description: str
    rewrite: str


ATOMICS = {
    "static_tuple_constexpr_launch_merge": Atomic(
        "static_tuple_constexpr_launch_merge",
        "Independent-iteration `for` over a static tuple literal whose body is one "
        "Triton launch of the same kernel with a constexpr flag varying per "
        "iteration and no loop-carried local.",
        "One launch over a flattened grid; the flag becomes a program-id-derived "
        "branch selecting a constexpr-specialized jit body (identical operand list, "
        "per-branch destination/width).",
    ),
    "independent_call_batch": Atomic(
        "independent_call_batch",
        "Independent-iteration loop (range or comprehension) whose body calls the "
        "same in-set function or module method each iteration with no carried local.",
        "Batch the per-iteration operands along a new leading axis and call once; "
        "or capture the body once as a CUDA graph and replay with rebased pointers.",
    ),
    "carried_pointwise_chain": Atomic(
        "carried_pointwise_chain",
        "Loop-carried loop whose body is only pointwise/bitwise operators on the "
        "carried tensors (a digit-plane or residual recurrence).",
        "Vertical fusion of the whole recurrence into one elementwise kernel over "
        "the fixed trip count (Inductor also reaches this only after unrolling).",
    ),
    "grow_and_replay_capture": Atomic(
        "grow_and_replay_capture",
        "`while` loop carrying a workspace/capacity with an in-body return: the "
        "arena grow-and-replay boundary.",
        "Capture the body once per capacity as a CUDA graph; replay until the "
        "status scalar exits; re-capture only when the capacity grows.",
    ),
    "carried_sequential_stack": Atomic(
        "carried_sequential_stack",
        "Loop-carried loop whose body is one in-set call consuming and producing "
        "the carried state (a block stack).",
        "No cross-iteration fusion; candidate for per-block capture only.",
    ),
}


def classify(loop: dict) -> tuple[str | None, dict]:
    kernels = loop["kernel_sequence"]
    compute = [k for k in kernels if not k.startswith(PLUMBING_PREFIXES)]
    launches = [k for k in kernels if k.startswith("k_launch_")]
    in_set = [k for k in kernels if k.startswith("f_")]
    text = loop["text"]
    evidence = {
        "kernel_count": len(kernels),
        "compute": compute[:12],
        "launches": launches,
        "in_set_calls": in_set,
        "carried": loop["carried_locals"],
        "carried_types": loop.get("carried_types", {}),
        "borrowed": loop["borrowed_locals"],
        "layer_depth": loop["layer_depth"],
        "interfaces": loop["interface_kinds"],
    }
    static_tuple = bool(re.match(r"^for .* in \(\(", text)) or bool(re.match(r"^for .* in \((False|True)", text))
    if loop["kind"] == "while" and loop["carried_locals"] and any(k.startswith("f_") for k in kernels):
        return "grow_and_replay_capture", evidence
    if loop["iterations_independent"] and loop["kind"] == "for" and len(launches) == 1 and static_tuple:
        return "static_tuple_constexpr_launch_merge", evidence
    if loop["iterations_independent"] and (in_set or any(k.startswith("k_m_") and not k.startswith(PLUMBING_PREFIXES) for k in kernels)) and compute:
        return "independent_call_batch", evidence
    carried_tensors = loop.get("carried_types") and all(ty == "T_Tensor" for ty in loop["carried_types"].values())
    if not loop["iterations_independent"] and carried_tensors and compute and all(k.startswith(POINTWISE_PREFIXES) for k in compute):
        return "carried_pointwise_chain", evidence
    if not loop["iterations_independent"] and len(in_set) == 1 and len(compute) == 1:
        return "carried_sequential_stack", evidence
    return None, evidence


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--name", default="encoder_callgraph_flow")
    arguments = parser.parse_args()
    paired = json.loads((arguments.dir / f"{arguments.name}.paired.json").read_text())
    pygraph = json.loads((arguments.dir / f"{arguments.name}.pygraph.json").read_text())
    nodes = {node["id"]: node for node in pygraph["nodes"]}

    annotations = []
    unmatched = []
    for loop in paired["loops"]:
        atomic, evidence = classify(loop)
        record = {
            "py_node": loop["py_node"],
            "python": f"{loop['py']['file']}:{loop['py']['line']}",
            "span": loop["py"],
            "text": loop["text"][:100],
            "kind": loop["kind"],
            "iterations_independent": loop["iterations_independent"],
            "vine_lines": loop["vine_lines"],
            "vir_stages": loop["stages"],
            "vir_interfaces": loop["interfaces"],
            "evidence": evidence,
        }
        if atomic is None:
            unmatched.append(record)
            continue
        record["atomic"] = atomic
        record["rewrite"] = ATOMICS[atomic].rewrite
        annotations.append(record)
        nodes[loop["py_node"]]["fusion_atomic"] = atomic

    out = {
        "atomics": {name: {"description": a.description, "rewrite": a.rewrite} for name, a in ATOMICS.items()},
        "annotations": annotations,
        "unmatched_loops": unmatched,
    }
    out_path = arguments.dir / f"{arguments.name}.fusion_annotations.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(annotations)} annotated loops, {len(unmatched)} unmatched")
    for record in sorted(annotations, key=lambda r: (r["atomic"], r["python"])):
        print(f"  {record['atomic']:36s} {record['python'].replace('.venv/lib/python3.12/site-packages/', '')}  carried={record['evidence']['carried'][:4]} launches={record['evidence']['launches']} calls={record['evidence']['in_set_calls'][:2]}")
    for record in unmatched:
        print(f"  {'-':36s} {record['python'].replace('.venv/lib/python3.12/site-packages/', '')}  indep={record['iterations_independent']} compute={record['evidence']['compute'][:4]}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
