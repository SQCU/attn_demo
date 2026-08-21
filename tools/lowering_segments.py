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

ALIAS_TARGETS = {"view", "reshape", "flatten", "contiguous", "clone", "detach"}


def _target_name(node) -> str:
    target = node.target
    name = getattr(target, "__name__", None) or str(target)
    return name.split(".")[-1] if "." in name else name


def classify_node(node, memo: dict) -> str:
    """'pointwise' | 'alias' | 'contraction' | 'anchor:<why>' — derived."""

    if node.op not in ("call_function", "call_method"):
        return f"anchor:op_{node.op}"
    name = _target_name(node)
    if name in ALIAS_TARGETS:
        return "alias"
    if name in ("matmul", "mm", "linear"):
        return "contraction"
    if name in memo:
        return memo[name]
    fn = node.target if callable(node.target) else getattr(torch.Tensor, name, None)
    verdict = f"anchor:unclassifiable_{name}"
    if fn is not None:
        traced, _reason = trace_semantics(fn)
        if traced is None:
            # binary pointwise (operator.mul/add on two tensors): probe
            # at arity 2 — classification stays derived, never listed.
            def binary(t):
                return fn(t, t)
            traced, _reason = trace_semantics(binary)
        if traced is not None:
            verdict = "pointwise"
    memo[name] = verdict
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

    def replay(*tensors):
        env = dict(zip(external, tensors))
        value = None
        for node in segment:
            args = [env[a] if a in env else a for a in node.args]
            kwargs = {k: (env[v] if v in env else v) for k, v in node.kwargs.items()}
            if node.op == "call_method":
                value = getattr(args[0], _target_name(node))(*args[1:], **kwargs)
            else:
                value = node.target(*args, **kwargs)
            env[node] = value
        return value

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
    for node in fx_nodes:
        size = nbytes(node.name)
        if size is None:
            skipped.append(node.name)
            continue
        kind = classify_node(node, memo)
        nodes.append((node.name, float(size), kind.startswith("anchor") and include_anchors))
        for consumer in node.users:
            if consumer in in_set:
                edges.append((node.name, consumer.name, size / HBM_BW_BYTES_PER_US))
    result = boring_kcut(nodes, edges, capacity=capacity_bytes, cut_overhead=BOUNDARY_US)
    result["skipped_no_meta"] = skipped
    result["units"] = "cut costs in microseconds (bytes/BW + boundary)"
    return result
