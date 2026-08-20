"""Pair the Vine lowering dump with the Python graph it mirrors.

``tools/emit_encoder_callgraph_vine.py`` tags every emitted Vine line with
the Python AST node it came from (``*.pygraph.json``); ``tools/vine_lowering``
tags every TIR expression and VIR step/stage with its Vine line
(``*.lowering.json``).  Joining the two gives a bidirectional map:

    Python AST node  <->  Vine source line  <->  TIR exprs / VIR steps, stages,
                                                  interfaces, layers, locals

so a structure found on one side (a loop layer, a live set across an
interface, a repeated kernel sequence) can be addressed on the other (the
Python ``for`` statement, the Python locals, the Python call sites).

This module also runs the first structural queries over the pairing:

* loop bodies (Python ``for``/``while``/comprehension nodes) -> the ordered
  leaf-kernel / in-set call sequence Vine lowered inside them, the VIR
  interfaces of the loop, and the Python locals the analyzer reports as
  crossing those interfaces (read / write / barrier);
* repeated kernel sequences across loop bodies and straight-line stages,
  addressed back to Python spans;
* Python locals whose Vine value is forked (read more than once) or dropped
  unread, addressed back to their defining Python statement.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sysconfig

from direct_style import write_json_atomic


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "figures" / "vine_lowering" / "encoder_callgraph"


def site_packages_prefix() -> str:
    """Display-strip prefix for third-party source paths.

    Derived from the interpreter's purelib so a Python bump cannot leave
    the strip silently inert (it was a pinned
    ".venv/lib/python3.12/site-packages/" literal). Falls back to the
    absolute purelib when the environment is not under PROJECT_ROOT —
    display-only either way.
    """

    purelib = Path(sysconfig.get_paths()["purelib"])
    try:
        return f"{purelib.relative_to(PROJECT_ROOT)}/"
    except ValueError:
        return f"{purelib}/"


SITE_PACKAGES_PREFIX = site_packages_prefix()

# Leaf plumbing prefixes: the compute-vs-plumbing split of kernel_sequence,
# owned here by the producer; annotate_fusion_atomics imports it.
# Resolved divergence: the classification consumer's 11-prefix
# underscore-suffixed vocabulary adopted over this file's old un-suffixed
# 5-prefix display tuple ("k_int"/"k_len").
PLUMBING_PREFIXES = ("k_op_unpack", "k_getattr", "k_op_getitem", "k_int_", "k_len_", "k_min_", "k_max_", "k_triton_cdiv", "k_m_stride", "k_m_shape", "k_m_append")

HOIST_RE = re.compile(r"^\s*let (l_[A-Za-z0-9_]+): .* = _;$")
TEMP_RE = re.compile(r"^\s*let (t_[0-9]+)[:\s]")
ASSIGN_RE = re.compile(r"^\s*((?:l|p)_[A-Za-z0-9_]+) = ")
FN_RE = re.compile(r"^\s*pub fn (f_[A-Za-z0-9_]+)\(")


def signature_params(line: str) -> list[str]:
    """Split the balanced parameter list of a `pub fn` line on top-level commas."""
    match = FN_RE.match(line)
    if not match:
        return []
    depth = 0
    current = ""
    params: list[str] = []
    for ch in line[match.end():]:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
        if ch == "," and depth == 0:
            params.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        params.append(current.strip())
    return params


def call_label(detail: str | None) -> str | None:
    if not detail or not detail.startswith("#"):
        return None
    name = detail.split("::")[-1].split("<")[0]
    if name.startswith(("k_", "f_")):
        return name
    return None


def pair(directory: Path, name: str = "encoder_callgraph_flow") -> dict:
    """Build and return the paired dict for one emitted program.

    The value-in/value-out stage callable (the analyze(sample_dir) shape
    the other stages expose): reads the pygraph/lowering/.vi artifacts in
    ``directory`` and returns the pairing without writing anything.
    ``main`` wraps it with argument parsing, the atomic artifact write,
    and the human report.
    """

    directory = Path(directory)
    pygraph = json.loads((directory / f"{name}.pygraph.json").read_text())
    lowering = json.loads((directory / f"{name}.lowering.json").read_text())
    vine_lines = (directory / f"{name}.vi").read_text().splitlines()

    nodes = {node["id"]: node for node in pygraph["nodes"]}
    line_nodes: dict[int, list[int]] = defaultdict(list)
    for node in pygraph["nodes"]:
        for line in node["vine_lines"]:
            line_nodes[line].append(node["id"])
    children: dict[int, list[int]] = defaultdict(list)
    for edge in pygraph["control_edges"]:
        if edge["child"] not in children[edge["parent"]]:
            children[edge["parent"]].append(edge["child"])

    def subtree_lines(node_id: int) -> set[int]:
        lines = set(nodes[node_id]["vine_lines"])
        stack = list(children.get(node_id, []))
        seen = {node_id}
        while stack:
            child = stack.pop()
            if child in seen:
                continue
            seen.add(child)
            lines.update(nodes[child]["vine_lines"])
            stack.extend(children.get(child, []))
        return lines

    # -- per-fragment pairing ---------------------------------------------
    fragment_by_line: dict[int, dict] = {}
    paired_fragments = []
    local_names_by_fragment: dict[str, dict[int, str]] = {}
    for fragment in lowering["fragments"]:
        final = fragment["vir_final"]
        distilled = fragment["vir_distilled"]
        if fragment.get("line") is None:
            continue
        # Vine locals -> names: params from the fn signature line, hoisted
        # locals from `let l_x: T = _;` lines (first BarrierWrite on that line).
        local_names: dict[int, str] = {}
        params = signature_params(vine_lines[fragment["line"] - 1])
        for index, param in enumerate(params):
            local_names[index] = param.split(":")[0].strip()
        for stage in final["stages"]:
            for step in stage["steps"]:
                if step["kind"] == "Invoke:BarrierWrite" and step["line"] is not None:
                    match = HOIST_RE.match(vine_lines[step["line"] - 1]) or TEMP_RE.match(vine_lines[step["line"] - 1])
                    if match:
                        local_id = int(step["detail"][1:])
                        local_names.setdefault(local_id, match.group(1))
        local_names_by_fragment[fragment["path"]] = local_names

        steps_by_line: dict[int, list[dict]] = defaultdict(list)
        for stage in final["stages"]:
            for step in stage["steps"]:
                if step["line"] is not None:
                    steps_by_line[step["line"]].append(
                        {"stage": stage["id"], "interface": stage["interface"], "kind": step["kind"], "detail": step["detail"]}
                    )
        exprs_by_line: dict[int, list[dict]] = defaultdict(list)
        for expr in fragment["tir"]["expr_types"]:
            if expr["line"] is not None:
                exprs_by_line[expr["line"]].append({"kind": expr["kind"], "ty": expr["ty"]})
        py_nodes = sorted({node_id for line in steps_by_line for node_id in line_nodes.get(line, [])})
        for line in steps_by_line:
            fragment_by_line[line] = fragment
        paired_fragments.append(
            {
                "path": fragment["path"],
                "vine_line": fragment["line"],
                "py_nodes": py_nodes,
                "locals": {str(k): v for k, v in sorted(local_names.items())},
                "lines": {
                    str(line): {
                        "py_nodes": line_nodes.get(line, []),
                        "tir": exprs_by_line.get(line, []),
                        "vir": steps_by_line.get(line, []),
                    }
                    for line in sorted(set(steps_by_line) | set(exprs_by_line))
                },
                "distilled_layers": distilled["layers"],
                "final_interfaces": [
                    {
                        "id": interface["id"],
                        "kind": interface["kind"],
                        "incoming": interface["incoming"],
                        "live": {local_names.get(int(local), f"l{local}"): flags for local, flags in interface["wires"].items()},
                    }
                    for interface in final["interfaces"]
                ],
            }
        )

    # -- loops ----------------------------------------------------------------
    loops = []
    for node in pygraph["nodes"]:
        if node["kind"] not in {"for", "while", "comprehension"} or not node["vine_lines"]:
            continue
        lines = subtree_lines(node["id"])
        header_line = min(node["vine_lines"])
        fragment = fragment_by_line.get(header_line)
        if fragment is None:
            continue
        final = fragment["vir_final"]
        distilled = fragment["vir_distilled"]
        local_names = local_names_by_fragment[fragment["path"]]
        local_types = {local_names.get(l["local"], f"l{l['local']}"): l["ty"] for l in final["locals"]}
        sequence: list[tuple[int, str]] = []
        stages_in_loop: set[int] = set()
        for stage in final["stages"]:
            for step in stage["steps"]:
                if step["line"] in lines:
                    stages_in_loop.add(stage["id"])
                    label = call_label(step["detail"]) if step["kind"] == "Call" else None
                    if label:
                        sequence.append((step["line"], label))
        sequence.sort()
        interfaces = [i for i in final["interfaces"] if any(s in stages_in_loop for s in i["stages"])]
        loop_kinds = Counter(i["kind"] for i in interfaces)
        live: dict[str, list[bool]] = {}
        for interface in interfaces:
            for local, flags in interface["wires"].items():
                local_name = local_names.get(int(local), f"l{local}")
                previous = live.get(local_name, [False, False, False])
                live[local_name] = [a or b for a, b in zip(previous, flags)]
        header_layers = [layer for layer in distilled["layers"] if any(stage["id"] in stages_in_loop for stage in distilled["stages"] if stage["id"] in layer["stages"])]
        # Loop-carried = live read+write across the loop's interfaces AND
        # reassigned inside the loop body.  Read+write without a reassignment
        # is Vine's place semantics for a field projection (the container is
        # borrowed and written back), not a carried dependency.
        assigned_in_loop = {
            match.group(1)
            for line in lines
            if 0 < line <= len(vine_lines)
            for match in [ASSIGN_RE.match(vine_lines[line - 1])]
            if match
        }
        carried = sorted(
            name for name, flags in live.items()
            if flags[0] and flags[1] and name in assigned_in_loop and name.startswith(("l_", "p_"))
        )
        borrowed = sorted(
            name for name, flags in live.items()
            if flags[0] and flags[1] and name not in assigned_in_loop and name.startswith(("l_", "p_"))
        )
        loops.append(
            {
                "py_node": node["id"],
                "kind": node["kind"],
                "function": node["function"],
                "py": node["py"],
                "text": node["text"],
                "vine_lines": [min(lines), max(lines)],
                "kernel_sequence": [label for _, label in sequence],
                "stages": sorted(stages_in_loop),
                "interfaces": [i["id"] for i in interfaces],
                "interface_kinds": dict(loop_kinds),
                "layer_depth": max((layer["depth"] for layer in header_layers), default=0),
                "live_across": live,
                "carried_locals": carried,
                "carried_types": {name: local_types.get(name) for name in carried},
                "borrowed_locals": borrowed,
                "iterations_independent": not carried,
            }
        )

    # -- repeated kernel sequences ---------------------------------------------
    sequences: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for loop in loops:
        seq = tuple(loop["kernel_sequence"])
        if len(seq) >= 2:
            sequences[seq].append({"py_node": loop["py_node"], "function": loop["function"], "py": loop["py"], "scope": loop["kind"]})
    # straight-line stages: consecutive leaf-kernel windows of length 3
    windows: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for fragment in lowering["fragments"]:
        for stage in fragment["vir_final"]["stages"]:
            labels = [(step["line"], call_label(step["detail"])) for step in stage["steps"] if step["kind"] == "Call"]
            labels = [(line, label) for line, label in labels if label]
            for start in range(len(labels) - 2):
                window = tuple(label for _, label in labels[start : start + 3])
                first_line = labels[start][0]
                py = line_nodes.get(first_line, [None])[0]
                windows[window].append({"function": fragment["path"], "vine_line": first_line, "py_node": py})
    repeated_windows = {
        " -> ".join(window): sites for window, sites in windows.items() if len(sites) > 1 and len({(s["function"], s["vine_line"]) for s in sites}) > 1
    }

    # -- fork / drop of Python locals --------------------------------------------
    fanout = []
    for fragment in lowering["fragments"]:
        local_names = local_names_by_fragment.get(fragment["path"], {})
        reads: Counter = Counter()
        writes: Counter = Counter()
        for stage in fragment["vir_final"]["stages"]:
            for step in stage["steps"]:
                if step["kind"].startswith("Invoke:") and step["detail"]:
                    local = int(step["detail"][1:])
                    if "Read" in step["kind"]:
                        reads[local] += 1
                    if "Write" in step["kind"]:
                        writes[local] += 1
        for local in fragment["vir_final"]["locals"]:
            local_id = local["local"]
            local_name = local_names.get(local_id)
            if local_name is None or not local_name.startswith(("l_", "p_")):
                continue
            fanout.append(
                {
                    "function": fragment["path"],
                    "local": local_name,
                    "ty": local["ty"],
                    "reads": reads[local_id],
                    "writes": writes[local_id],
                    "forked": reads[local_id] > 1,
                    "dropped_unread": reads[local_id] == 0,
                }
            )

    paired = {
        "name": name,
        "fragments": paired_fragments,
        "loops": loops,
        "repeated_loop_sequences": [
            {"sequence": list(seq), "sites": sites} for seq, sites in sequences.items() if len(sites) > 1
        ],
        "repeated_stage_windows": repeated_windows,
        "local_fanout": fanout,
        "type_conflicts": pygraph["type_conflicts"],
    }
    return paired


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--name", default="encoder_callgraph_flow")
    arguments = parser.parse_args()
    paired = pair(arguments.dir, arguments.name)
    out_path = arguments.dir / f"{arguments.name}.paired.json"
    write_json_atomic(out_path, paired)

    # -- report ---------------------------------------------------------------
    paired_fragments = paired["fragments"]
    loops = paired["loops"]
    fanout = paired["local_fanout"]
    repeated_windows = paired["repeated_stage_windows"]
    print(f"paired {len(paired_fragments)} fragments; {sum(len(f['py_nodes']) for f in paired_fragments)} py-node attachments")
    print(f"loops: {len(loops)} ({Counter(l['kind'] for l in loops)})")
    with_kernels = [l for l in loops if l["kernel_sequence"]]
    print(f"loops with kernel calls: {len(with_kernels)}")
    independent = [l for l in with_kernels if l["iterations_independent"]]
    print(f"loops whose iterations are independent (no reassigned local live across the loop): {len(independent)}")
    for loop in sorted(with_kernels, key=lambda l: (not l["iterations_independent"], -len(l["kernel_sequence"]))):
        compute = [k for k in loop["kernel_sequence"] if not k.startswith(PLUMBING_PREFIXES)]
        print(
            f"  {'INDEP' if loop['iterations_independent'] else 'CARRY'} {loop['kind']:13s} "
            f"{loop['py']['file'].replace(SITE_PACKAGES_PREFIX, '')}:{loop['py']['line']} depth {loop['layer_depth']} "
            f"kernels {len(loop['kernel_sequence'])} carried={loop['carried_locals'][:5]} borrowed={loop['borrowed_locals'][:3]} compute={compute[:5]}"
        )
    print(f"repeated loop kernel sequences: {len(paired['repeated_loop_sequences'])}")
    for entry in paired["repeated_loop_sequences"][:6]:
        print("  ", entry["sequence"][:6], [f"{s['py']['file']}:{s['py']['line']}" for s in entry["sites"]])
    print(f"repeated 3-kernel windows across distinct sites: {len(repeated_windows)}")
    for window, sites in sorted(repeated_windows.items(), key=lambda kv: -len(kv[1]))[:10]:
        print(f"  {len(sites):3d}x {window}")
    forked = [f for f in fanout if f["forked"]]
    dropped = [f for f in fanout if f["dropped_unread"]]
    print(f"python locals: {len(fanout)}; forked (read >1): {len(forked)}; dropped unread: {len(dropped)}")
    print(f"type conflicts recorded: {len(paired['type_conflicts'])}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
