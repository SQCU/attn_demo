"""Segment translator: redescribe a compiled graph as derived segment kernels.

Item 1 of the transcript's standing list ("we can turn a cudagraph into
some number of persistent device kernels whose outputs are composed
along whatever boundaries let us redescribe the cudagraph in this
manner", queued 2026-08-20T05:05Z). v1 grammar: a SEGMENT is a maximal
single-consumer run of {pointwise, alias-bijection, at most one
contraction} nodes between anchors (reductions, halos, multi-consumer
joins, unclassifiable ops). Each segment is replayed as a plain torch
closure over its external inputs, traced through torch's decompositions
(trace_contraction_program / trace_semantics — the segment's OWN ops
define its semantics; nothing is authored), and synthesized into ONE
kernel. The program becomes [segment kernels] composed with the
untranslated anchors at the cut boundaries.

Classification is derived, not listed: pointwise via Tag.pointwise
tracing, contraction via the recognizer relation (2D matmul-shaped),
alias via the view class (a SHAPE fact). Every non-segment node is a
NAMED anchor in the segment report — the residue is data.
"""

from __future__ import annotations

import torch

from direct_style import error_string
from lowering_semantics import (
    trace_contraction_program,
    trace_semantics,
)

ALIAS_TARGETS = {"view", "reshape", "flatten", "contiguous", "clone", "detach",
                 "permute", "transpose", "getitem", "unsqueeze", "squeeze", "expand"}


def _target_name(node) -> str:
    target = node.target
    if hasattr(target, "overloadpacket"):  # aten OpOverload: aten.gelu.default -> gelu
        return str(target.overloadpacket).split(".")[-1]
    name = getattr(target, "__name__", None) or str(target)
    return name.split(".")[-1] if "." in name else name


def classify_node(node, memo: dict) -> str:
    """'pointwise' | 'alias' | 'contraction' | 'anchor:<why>' — derived.

    The pointwise probe traces the op WITH THE NODE'S OWN non-tensor
    arguments (dropout's (p, train=False), clamp_min's scalar, inplace
    variants via their out-of-place namesake) — one derived rule that
    retires the whole unclassifiable-family a fixed-arity probe left
    anchored (reference demo: dropout x97 shattered mixer into 2-node
    shards). Memo key includes the scalar tail: same op, different
    constants, honestly re-probed.
    """

    if node.op not in ("call_function", "call_method"):
        return f"anchor:op_{node.op}"
    name = _target_name(node)
    if name in ALIAS_TARGETS:
        return "alias"
    if name in ("matmul", "mm", "linear", "addmm", "bmm"):
        return "contraction"
    scalar_tail = tuple(a for a in node.args if not hasattr(a, "meta"))
    memo_key = (name, scalar_tail)
    if memo_key in memo:
        return memo[memo_key]
    base = name.rstrip("_") if name.endswith("_") else name  # inplace namesake
    fn = node.target if callable(node.target) else None
    if fn is None or name.endswith("_"):
        fn = (getattr(torch.nn.functional, base, None) or getattr(torch, base, None)
              or getattr(torch.Tensor, base, None) or fn)
    verdict = f"anchor:unclassifiable_{name}"
    if fn is not None:
        probes = [lambda t: fn(t, *scalar_tail)] if scalar_tail else []
        probes += [lambda t: fn(t), lambda t: fn(t, t)]
        for probe in probes:
            traced, _reason = trace_semantics(probe)
            if traced is not None:
                verdict = "pointwise"
                break
    memo[memo_key] = verdict
    return verdict


def find_segments(graph) -> tuple:
    """Maximal single-consumer runs under the v1 grammar.

    Returns (segments, anchors): segments = [[node...]], anchors =
    {node_name: reason}. A run may contain AT MOST one contraction; a
    second contraction cuts the run (the cross-tile K-boundary — the
    exact boundary class the state-tile machinery exists to relax later).
    """

    memo: dict = {}
    anchors: dict = {}
    segments = []
    current: list = []
    has_contraction = False

    def flush():
        nonlocal current, has_contraction
        if len(current) >= 2 or (current and has_contraction):
            segments.append(list(current))
        current = []
        has_contraction = False

    for node in graph.nodes:
        kind = classify_node(node, memo)
        if kind.startswith("anchor"):
            anchors[node.name] = kind
            flush()
            continue
        multi_consumer = len(node.users) > 1
        if kind == "contraction":
            if has_contraction:
                flush()  # second contraction: cut at the K-boundary
            current.append(node)
            has_contraction = True
        else:
            current.append(node)
        if multi_consumer:
            anchors[node.name] = "anchor:multi_consumer_boundary"
            flush()
    flush()
    return segments, anchors


def segment_callable(segment, graph) -> tuple:
    """Replay the segment's own ops as a closure over its external inputs.

    The closure IS the semantics source: tracing it through torch's
    decompositions derives the kernel — the segment defines itself.
    Returns (fn, external_inputs, error).
    """

    in_segment = set(segment)
    external: list = []
    for node in segment:
        for arg in node.all_input_nodes:
            if arg not in in_segment and arg not in external:
                external.append(arg)

    # The segment's OUTPUTS are its boundary values — every node some
    # outside consumer reads. Returning only the last node's value
    # silently dropped siblings (a three-way head split lost two heads).
    boundary = [n for n in segment
                if any(user not in in_segment for user in n.users)]
    if not boundary:
        boundary = [segment[-1]]

    def replay(*tensors):
        env = dict(zip(external, tensors))
        for node in segment:
            args = [env[a] if a in env else a for a in node.args]
            kwargs = {k: (env[v] if v in env else v) for k, v in node.kwargs.items()}
            if node.op == "call_method":
                value = getattr(args[0], _target_name(node))(*args[1:], **kwargs)
            else:
                value = node.target(*args, **kwargs)
            env[node] = value
        results = tuple(env[n] for n in boundary)
        return results[0] if len(results) == 1 else results

    return replay, external, None


def derive_segment(segment, graph, example_values: dict) -> dict:
    """Segment -> traced program (contraction-bearing or pure pointwise).

    Returns a record: {nodes, external, traced|program, kind, reason} —
    a decline is a named row, never a silent skip.
    """

    replay, external, _err = segment_callable(segment, graph)
    fakes = []
    for node in external:
        value = example_values.get(node.name)
        if value is None:
            return {"nodes": [n.name for n in segment], "kind": "declined",
                    "reason": f"no_example_value: {node.name}"}
        fakes.append(torch.zeros(tuple(value.shape), dtype=value.dtype))
    has_contraction = any(classify_node(n, {}) == "contraction" for n in segment)
    if has_contraction:
        program, reason = trace_contraction_program(replay, tuple(fakes))
        return {"nodes": [n.name for n in segment], "external": [n.name for n in external],
                "kind": "contraction_segment" if program else "declined",
                "program": program, "reason": reason}
    if len(fakes) != 1:
        return {"nodes": [n.name for n in segment], "kind": "declined",
                "reason": f"pointwise_multi_input_v1: {len(fakes)} externals"}
    traced, reason = trace_semantics(replay)
    return {"nodes": [n.name for n in segment], "external": [n.name for n in external],
            "kind": "pointwise_segment" if traced else "declined",
            "traced": [traced] if traced else None, "reason": reason}


def partition_free_cutset(graph, example_values: dict, capacity_bytes: float,
                          include_anchors: bool = True) -> dict:
    """Free-cut-set segmentation of an FX graph via the boring k-cut DP.

    Edge weight = crossing tensor's bytes converted to microseconds at
    device bandwidth; cut overhead = one kernel boundary (device_model.
    BOUNDARY_US); node footprint = output bytes (residency proxy);
    anchors = the v1 grammar's forced boundaries. The DP then CHOOSES
    the remaining cuts — capacity-forced cuts land on thin tensors
    instead of wherever a greedy sweep happened to stop.
    """

    from boring_kcut import boring_kcut
    from device_model import BOUNDARY_US, HBM_BW_BYTES_PER_US

    memo: dict = {}
    nodes, edges = [], []
    fx_nodes = [n for n in graph.nodes if n.op not in ("placeholder", "output", "get_attr")]
    in_set = set(fx_nodes)

    def nbytes(name):
        meta = example_values.get(name)
        if meta is None:
            return None
        numel = 1
        for d in meta.shape:
            numel *= int(d)
        return numel * meta.dtype.itemsize if hasattr(meta.dtype, "itemsize") else numel * 2

    skipped = []
    with_meta = {n.name for n in fx_nodes if nbytes(n.name) is not None}
    for node in fx_nodes:
        size = nbytes(node.name)
        if size is None:
            skipped.append(node.name)  # multi-output/tuple nodes: excluded,
            continue                    # their edges uncounted (recorded)
        kind = classify_node(node, memo)
        nodes.append((node.name, float(size), kind.startswith("anchor") and include_anchors))
        for consumer in node.users:
            if consumer in in_set and consumer.name in with_meta:
                edges.append((node.name, consumer.name, size / HBM_BW_BYTES_PER_US))
    # KNOWN OVER-APPROXIMATION (kept, documented — the boring solver stays
    # boring): an edge spanning multiple chosen cuts is charged at every
    # crossing, though it materializes once. Exact on chains (the v1
    # grammar); an UPPER BOUND on skip-connection graphs. Fixing it is
    # interval-coverage charging — where genuine k-cut hardness returns.
    result = boring_kcut(nodes, edges, capacity=capacity_bytes, cut_overhead=BOUNDARY_US)
    result["skipped_no_meta"] = skipped
    result["units"] = "cut costs in microseconds (bytes/BW + boundary)"
    return result
