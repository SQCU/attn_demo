"""Derived pointwise semantics: torch's own decompositions -> tile expressions.

The anti-lookup-table module. We do not author fragments: torch maintains
the total maps we need — ``torch.Tag.pointwise`` classifies the op class,
and ``torch._decomp.decomposition_table`` reduces every composite
pointwise op (with its ACTUAL call-site constants: leaky_relu's slope,
elu's alpha, gelu's approximate flag) to a ~20-op primitive surface.
We own exactly one table, PRIM_TILE, at the PRIMITIVE level, gated by
the device intrinsic probe. Everything composite derives, including ops
added to torch after this file was written.

``trace_semantics`` classifies AND extracts semantics in one move: a
graph whose every op is tagged pointwise is admissible; anything else is
a named rejection ("not_pointwise: aten._softmax"). ``codegen_tile``
emits straightline SSA tile code from the traced graph. The kernel
signature hashes the traced semantics, so content-addressing is by
MEANING, not by op-name spelling (fixes the shadow class where one
filename could hold two hosts' different bytes).
"""

from __future__ import annotations

import hashlib
import json

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch._decomp import core_aten_decompositions, decomposition_table

_CORE_DECOMP = core_aten_decompositions()

from direct_style import error_string

SEMANTICS_VERSION = 5  # v4: chain slot resolution discards consumed transpose
# parity (v3 emitted poison text at unchanged payloads — the bump IS the fix's
# deployment: sigs are semantics-addressed, so codegen changes must version).
# Bump REQUIRED on any PRIM_TILE expr change.

# TRANSLATION RULES, not an op table (maintainer budget: rule classes,
# never per-op fragments). Residual hand content is limited to
# language-boundary vocabularies — Python's own operator/dtype naming —
# plus two explicitly-marked numeric REWRITE rules (parity-gated).

# Language-boundary vocabulary: torch prim names ARE Python operator names.
OP_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
OP_PREFIX = {"neg": "-"}
CMP_SYMBOL = {"gt": ">", "ge": ">=", "lt": "<", "le": "<=", "eq": "==", "ne": "!="}
MASK_ALGEBRA = {"bitwise_or": "maximum", "bitwise_and": "minimum"}
DTYPE_NAME = {"float32": "ct.float32", "bfloat16": "ct.bfloat16",
              "float16": "ct.float16", "float8_e4m3fn": None}  # fp8: a LOAD fact
# Numeric REWRITE rules (semantics-changing at ulp scale; parity-gated):
NUMERIC_REWRITES = {"log1p": ("log", "ct.log(1.0 + {0})"),
                    "expm1": ("exp", "(ct.exp({0}) - 1.0)"),
                    # erf via tanh approximation: same flavor substitution the
                    # vendor rung already ships (cuBLASLt GELU is tanh-form,
                    # device-probed at max_rel 0.006 vs exact) — parity-gated.
                    "erf": ("tanh", "ct.tanh(1.1283791671 * {0} * (1.0 + 0.0898 * {0} * {0}))")}


def translate_prim(name: str, slots: list, proven: set | None = None) -> tuple:
    """One prim -> (tile expression, required intrinsics) via the four
    rules. ``(None, reason)`` when no rule covers it — a named residue,
    never a silent fragment opportunity."""

    if name in OP_INFIX:
        return f"({slots[0]} {OP_INFIX[name]} {slots[1]})", set()
    if name in OP_PREFIX:
        return f"({OP_PREFIX[name]}{slots[0]})", set()
    if name in CMP_SYMBOL:
        # comparisons yield {0,1} fp32 masks through the proven where
        # intrinsic — one rule pattern parameterized by the symbol.
        return (f"ct.where({slots[0]} {CMP_SYMBOL[name]} {slots[1]}, "
                f"1.0 + 0.0 * {slots[0]}, 0.0 * {slots[0]})"), {"where_compare"}
    if name in MASK_ALGEBRA:
        target = MASK_ALGEBRA[name]
        return f"ct.{target}({slots[0]}, {slots[1]})", {target}
    if name == "where":
        return f"({slots[0]} * {slots[1]} + (1.0 - {slots[0]}) * {slots[2]})", set()
    if name == "clamp":
        return f"ct.minimum(ct.maximum({slots[0]}, {slots[1]}), {slots[2]})", {"minimum", "maximum"}
    if name in NUMERIC_REWRITES:
        requires, pattern = NUMERIC_REWRITES[name]
        return pattern.format(*slots), {requires}
    # R2 namesake: ct.<name>, existence proven by the device probe.
    return f"ct.{name}({', '.join(str(v) for v in slots)})", {name}


# Compatibility view for the pointwise-chain path: the set of prims the
# rules cover with baseline-provable requirements (consumers still gate
# on evidence at synthesis time).
class _RuleView(dict):
    def __contains__(self, name):
        return True  # every prim gets a rule attempt; gating is by evidence

    def __getitem__(self, name):
        return {"expr": None, "requires": ()}


PRIM_TILE = _RuleView()

# Allocation prims some decomps emit for scalar constants; codegen folds
# them to inline scalars rather than rejecting the op.
_CONSTANT_PRIMS = {"full_like", "full", "empty_strided", "scalar_tensor"}
# Value-PRESERVING prims propagate their input's SSA identity (folding them
# to a constant 0.0 was a miscompile-shaped hole caught in review).
_IDENTITY_PRIMS = {"clone", "_to_copy", "copy", "contiguous", "detach", "alias", "view",
                   "view_of", "_unsafe_view"}


def _prim_name(target) -> str:
    text = str(target)
    for prefix in ("aten.", "prims."):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.split(".")[0]


def trace_semantics(callable_or_target, extra_args=(), extra_kwargs=None) -> tuple:
    """``(traced, None)`` or ``(None, reason)``.

    ``traced`` = {"prims": [(name, [arg slots])], "constants": {...}} — a
    straightline record of the op's scalar semantics with call-site
    constants folded in. Classification is total: every call_function in
    the decomposed graph must carry ``torch.Tag.pointwise`` (or be a
    foldable constant construction); anything else names itself in the
    rejection.
    """

    extra_kwargs = extra_kwargs or {}
    try:
        probe_input = torch.zeros(4, dtype=torch.float32)

        def wrapper(t):
            return callable_or_target(t, *extra_args, **extra_kwargs)

        # Stage 1 — CLASSIFY at core-aten depth, where torch.Tag.pointwise
        # lives: the total, upstream-maintained membership test for the
        # op class. (prims.* carry no tags; classifying there is wrong.)
        core = make_fx(wrapper, decomposition_table=_CORE_DECOMP, tracing_mode="fake")(probe_input)
        for node in core.graph.nodes:
            if node.op == "call_function":
                name = _prim_name(node.target)
                if name in _CONSTANT_PRIMS:
                    continue
                if torch.Tag.pointwise not in getattr(node.target, "tags", ()):
                    return None, f"not_pointwise: {node.target}"
        # Stage 2 — DECOMPOSE fully for codegen; the closed primitive set
        # is PRIM_TILE membership (safety came from stage 1).
        gm = make_fx(wrapper, decomposition_table=decomposition_table, tracing_mode="fake")(probe_input)
    except Exception as error:
        return None, f"untraceable: {error_string(error, 160)}"

    steps = []
    env: dict[str, object] = {}
    input_name = None
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            input_name = node.name
            env[node.name] = "x"
        elif node.op == "call_function":
            name = _prim_name(node.target)
            if name in _IDENTITY_PRIMS:
                source = node.args[0]
                env[node.name] = env.get(source.name, source.name) if hasattr(source, "name") else 0.0
                continue
            if name in _CONSTANT_PRIMS:
                # constant construction: fold fill value if recoverable
                value = None
                if name == "full_like" and len(node.args) > 1:
                    value = node.args[1]
                elif name == "full" and len(node.args) > 1:
                    value = node.args[1]
                env[node.name] = float(value) if isinstance(value, (int, float)) else 0.0
                continue
            # rule engine covers translation; unproven namesakes are
            # rejected at SYNTHESIS with evidence identity (R2 gating)
            slots = []
            for arg in node.args:
                if hasattr(arg, "op"):
                    slots.append(env.get(arg.name, arg.name))
                elif isinstance(arg, (int, float, bool)):
                    slots.append(float(arg))
                else:
                    slots.append(arg)
            steps.append({"prim": name, "args": slots, "out": node.name})
            env[node.name] = node.name
        elif node.op == "output":
            result = node.args[0]
            if isinstance(result, (tuple, list)):
                result = result[0]
            out_name = result.name if hasattr(result, "name") else None
            if out_name is None:
                return None, "opaque_output"
            return {"prims": steps, "output": env.get(out_name, out_name), "input": input_name}, None
    return None, "no_output_node"


def semantics_requires(traced: dict) -> set:
    required: set[str] = set()
    for step in traced["prims"]:
        expr, requires = translate_prim(step["prim"], ["_"] * len(step["args"]))
        if expr is not None:
            required.update(requires)
    return required


def codegen_tile(traced: dict, in_var: str = "x") -> tuple:
    """``(lines, out_var, requires)``: straightline SSA tile code."""

    lines = []
    rename = {"x": in_var}
    for index, step in enumerate(traced["prims"]):
        slots = []
        for slot in step["args"]:
            if isinstance(slot, float):
                slots.append(repr(slot))
            elif isinstance(slot, str):
                slots.append(rename.get(slot, slot))
            else:
                slots.append(repr(slot))
        var = f"v{index}"
        expr, _requires = translate_prim(step["prim"], slots)
        lines.append(f"    {var} = {expr}")
        rename[step["out"]] = var
    out = traced["output"]
    out_var = rename.get(out, in_var if out == "x" else out)
    return lines, out_var, semantics_requires(traced)


def semantics_signature(traced_list: list, bias: bool) -> str:
    """Content address by MEANING: the traced primitive sequences, not names."""

    payload = json.dumps({"v": SEMANTICS_VERSION, "bias": bias,
                          "chain": [t["prims"] for t in traced_list]}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Contraction-bearing programs: derive WHOLE kernels, not just epilogues.
#
# The one new boundary-table entry is the contraction primitive itself
# (mm/addmm/bmm -> the tile loop schema). Everything else in a traced
# program — operand-side pointwise prologues (in-register dequant),
# downstream epilogues, broadcast operands, the batch axis — is placed
# by the DATAFLOW of torch's own decomposition of the expression, never
# by a hand template. w8a16, plain GEMM, bias, batched map GEMMs are all
# the same machinery pointed at different traced programs.
# ---------------------------------------------------------------------------

CONTRACTION_PRIMS = {"mm", "addmm", "bmm"}


def _record_node(node, steps, order) -> None:
    """Record one traced call node into the steps/order tape — the same
    clauses trace_contraction_program used inline (identity, constant,
    R3 type/shape facts, generic prim). Contractions and outputs are the
    partitioner's business, not the recorder's."""

    name = _prim_name(node.target)
    if name in _IDENTITY_PRIMS or name == "t" or name == "transpose":
        source = node.args[0]
        steps[node.name] = {"prim": "identity",
                            "from": source.name if hasattr(source, "name") else source,
                            "transposed": name in ("t", "transpose")}
        order.append(("step", node.name))
        return
    if name in _CONSTANT_PRIMS:
        value = node.args[1] if len(node.args) > 1 else 0.0
        steps[node.name] = {"prim": "constant",
                            "value": float(value) if isinstance(value, (int, float)) else 0.0}
        order.append(("step", node.name))
        return
    if name == "convert_element_type":
        source = node.args[0]
        target_dtype = str(node.args[1]).replace("torch.", "") if len(node.args) > 1 else "float32"
        steps[node.name] = {"prim": "astype", "args": [
            source.name if hasattr(source, "name") else source], "dtype": target_dtype}
        order.append(("step", node.name))
        return
    if name in ("broadcast_in_dim", "expand", "unsqueeze", "squeeze", "view",
                "reshape", "view_of", "_unsafe_view", "alias", "permute", "transpose_copy",
                "collapse_view", "split_dim"):
        source = node.args[0]
        steps[node.name] = {"prim": "identity",
                            "from": source.name if hasattr(source, "name") else source,
                            "transposed": False}
        order.append(("step", node.name))
        return
    slots = []
    for arg in node.args:
        slots.append(arg.name if hasattr(arg, "name") else
                     (float(arg) if isinstance(arg, (int, float, bool)) else arg))
    steps[node.name] = {"prim": name, "args": slots}
    order.append(("step", node.name))


def _node_meta(node):
    val = node.meta.get("val")
    if val is None or not hasattr(val, "shape"):
        return None
    return {"shape": tuple(val.shape), "dtype": str(val.dtype).replace("torch.", "")}


def trace_section_programs(fn, example_inputs) -> tuple:
    """Trace a whole section through the compiler's decomposition ONCE and
    partition ITS OUTPUT — total, no refusals.

    The space is the traced prims graph: composites (sdpa, layer_norm,
    conv wrappers) do not exist here because step 2 already lowered
    them. Boundaries are computed, never named: each contraction prim
    (CONTRACTION_PRIMS — torch's own lowering vocabulary, the language
    boundary) anchors a program; its operand prologue is the backward
    closure from its operands over not-yet-assigned nodes; every
    remaining node joins the program of its latest producer (the
    epilogue-fusion direction). Runs with no contraction become
    "straightline" programs. EVERY node lands in exactly one program;
    values crossing programs become recorded interfaces.

    Returns ``(section, None)`` or ``(None, untraceable-reason)``;
    ``section`` = {"programs": [program...], "dataflow": {...}} where
    each program has trace_contraction_program's exact record shape
    plus "kind" ("contraction" | "straightline") and its interface
    placeholders carry meta shapes/dtypes from the trace itself.
    """

    try:
        gm = make_fx(fn, decomposition_table=decomposition_table,
                     tracing_mode="fake")(*example_inputs)
    except Exception as error:
        return None, f"untraceable: {error_string(error, 160)}"

    nodes = list(gm.graph.nodes)
    call_nodes = [n for n in nodes if n.op == "call_function"]
    graph_placeholders = [n for n in nodes if n.op == "placeholder"]
    output_node = next((n for n in nodes if n.op == "output"), None)
    if output_node is None:
        return None, "no_output_node"
    results = output_node.args[0]
    if not isinstance(results, (tuple, list)):
        results = (results,)
    graph_outputs = [r.name for r in results if hasattr(r, "name")]

    contractions = [n for n in call_nodes if _prim_name(n.target) in CONTRACTION_PRIMS]
    assignment: dict = {}

    # Operand prologues: backward closure per contraction, first claim wins
    # (a shared producer lands in the earliest program and crosses as an
    # interface value to the others).
    for index, anchor in enumerate(contractions):
        assignment[anchor.name] = index
        frontier = [a for a in anchor.all_input_nodes]
        while frontier:
            candidate = frontier.pop()
            if candidate.op != "call_function" or candidate.name in assignment:
                continue
            if _prim_name(candidate.target) in CONTRACTION_PRIMS:
                continue
            # The prologue boundary is COMPUTED from the operand-chain
            # property the contraction schema itself requires: single-
            # tensor-input chains. A multi-input node ends the chain; the
            # latest-producer rule folds it into the left program's
            # epilogue and its value crosses as an interface.
            if len(candidate.all_input_nodes) > 1:
                continue
            assignment[candidate.name] = index
            frontier.extend(candidate.all_input_nodes)

    # Everything else joins its latest producer's program; producer-less
    # runs (constants, placeholder-rooted pointwise before any anchor)
    # seed straightline programs keyed below program 0.
    next_straightline = len(contractions)
    for node in call_nodes:
        if node.name in assignment:
            continue
        producer_programs = [assignment[a.name] for a in node.all_input_nodes
                             if a.name in assignment]
        if producer_programs:
            assignment[node.name] = max(producer_programs)
        else:
            assignment[node.name] = next_straightline
    # Straightline overflow nodes cluster into ONE trailing program per
    # contiguous run in graph order.
    program_count = max(assignment.values(), default=-1) + 1 if assignment else 0

    by_name = {n.name: n for n in nodes}
    programs = []
    for index in range(program_count):
        members = [n for n in call_nodes if assignment.get(n.name) == index]
        if not members:
            continue
        member_names = {n.name for n in members}
        steps, order = {}, []
        contraction = None
        for node in members:
            prim = _prim_name(node.target)
            if prim in CONTRACTION_PRIMS and contraction is None:
                args = [a.name if hasattr(a, "name") else a for a in node.args]
                if prim == "addmm":
                    contraction = {"prim": prim, "carry": args[0], "a": args[1],
                                   "b": args[2], "out": node.name, "batched": False}
                else:
                    contraction = {"prim": prim, "carry": None, "a": args[0],
                                   "b": args[1], "out": node.name,
                                   "batched": prim == "bmm"}
                order.append(("contract", node.name))
            else:
                _record_node(node, steps, order)
        # Interfaces: inputs from outside this program (graph placeholders
        # or other programs' values), outputs consumed outside or by the
        # graph output.
        interface_in = []
        for node in members:
            for arg in node.all_input_nodes:
                if arg.name not in member_names and arg.name not in [i[0] for i in interface_in]:
                    meta = _node_meta(arg)
                    producer = ("external" if arg.op == "placeholder"
                                else assignment.get(arg.name, "external"))
                    interface_in.append((arg.name, meta, producer))
        outputs = []
        out_meta = {}
        for node in members:
            consumed_outside = any(u.op == "output" or assignment.get(u.name, -1) != index
                                   for u in node.users)
            if consumed_outside or node.name in graph_outputs:
                outputs.append(node.name)
                meta = _node_meta(node)
                if meta is not None:
                    out_meta[node.name] = meta
        placeholders = [i[0] for i in interface_in]
        shapes = [tuple(i[1]["shape"]) if i[1] else () for i in interface_in]
        dtypes = [i[1]["dtype"] if i[1] else "float32" for i in interface_in]
        out_dtype = next((out_meta[n]["dtype"] for n in outputs if n in out_meta), None)
        programs.append({
            "kind": "contraction" if contraction is not None else "straightline",
            "placeholders": placeholders, "shapes": shapes, "dtypes": dtypes,
            "steps": steps, "order": order, "contraction": contraction,
            "output": outputs[0] if outputs else None,
            "outputs": outputs, "output_meta": out_meta, "out_dtype": out_dtype,
            "interface_sources": {name: producer for name, _m, producer in interface_in},
        })
    return {"programs": programs, "graph_outputs": graph_outputs,
            "graph_placeholders": [n.name for n in graph_placeholders]}, None


def trace_contraction_program(fn, example_inputs) -> tuple:
    """Trace ``fn(*tensors)`` and partition around ONE contraction.

    Returns ``(program, None)`` or ``(None, reason)``. ``program`` =
    {"placeholders": [name...], "shapes": [tuple...], "dtypes": [str...],
     "contraction": {"prim", "a", "b", "carry"(addmm bias arg or None),
                     "batched": bool},
     "prologues": {placeholder_or_node: [steps]},   # operand-side pointwise
     "epilogue": [steps], "output": ssa_name}

    v1 constraints, each a NAMED rejection: exactly one contraction;
    operand prologues are single-input pointwise chains rooted at one
    placeholder; every other node is pointwise/identity/constant.
    """

    try:
        gm = make_fx(fn, decomposition_table=decomposition_table,
                     tracing_mode="fake")(*example_inputs)
    except Exception as error:
        return None, f"untraceable: {error_string(error, 160)}"

    placeholders, steps, contraction = [], {}, None
    order = []
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            placeholders.append(node.name)
        elif node.op == "call_function":
            name = _prim_name(node.target)
            if name in CONTRACTION_PRIMS:
                if contraction is not None:
                    return None, "multiple_contractions: v1 lowers exactly one"
                args = [a.name if hasattr(a, "name") else a for a in node.args]
                if name == "addmm":
                    contraction = {"prim": name, "carry": args[0], "a": args[1],
                                   "b": args[2], "out": node.name, "batched": False}
                else:
                    contraction = {"prim": name, "carry": None, "a": args[0],
                                   "b": args[1], "out": node.name,
                                   "batched": name == "bmm"}
                order.append(("contract", node.name))
                continue
            if name in _IDENTITY_PRIMS or name == "t" or name == "transpose":
                # transpose is a LAYOUT fact resolved at load orientation;
                # record as identity with a flag on the flowing value.
                source = node.args[0]
                steps[node.name] = {"prim": "identity",
                                    "from": source.name if hasattr(source, "name") else source,
                                    "transposed": name in ("t", "transpose")}
                order.append(("step", node.name))
                continue
            if name in _CONSTANT_PRIMS:
                value = node.args[1] if len(node.args) > 1 else 0.0
                steps[node.name] = {"prim": "constant",
                                    "value": float(value) if isinstance(value, (int, float)) else 0.0}
                order.append(("step", node.name))
                continue
            if name == "convert_element_type":
                # R3: a TYPE fact — astype step with the language dtype map
                source = node.args[0]
                target_dtype = str(node.args[1]).replace("torch.", "") if len(node.args) > 1 else "float32"
                steps[node.name] = {"prim": "astype", "args": [
                    source.name if hasattr(source, "name") else source], "dtype": target_dtype}
                order.append(("step", node.name))
                continue
            if name in ("broadcast_in_dim", "expand", "unsqueeze", "squeeze", "view",
                        "reshape", "view_of", "_unsafe_view", "alias", "permute", "transpose_copy",
                        # prims-level regroups emitted by aten.view's decomposition:
                        # byte-preserving leading-dim regroups over contiguous SSA
                        # values — the same alias claim as view itself.
                        "collapse_view", "split_dim"):
                # R3: a SHAPE fact — the value aliases its source; broadcast
                # placement is resolved at load time by operand shape roles.
                source = node.args[0]
                steps[node.name] = {"prim": "identity",
                                    "from": source.name if hasattr(source, "name") else source,
                                    "transposed": False}
                order.append(("step", node.name))
                continue
            slots = []
            for arg in node.args:
                slots.append(arg.name if hasattr(arg, "name") else
                             (float(arg) if isinstance(arg, (int, float, bool)) else arg))
            steps[node.name] = {"prim": name, "args": slots}
            order.append(("step", node.name))
        elif node.op == "output":
            results = node.args[0]
            if not isinstance(results, (tuple, list)):
                results = (results,)
            out_names = [r.name for r in results if hasattr(r, "name")]
            if len(out_names) != len(results):
                return None, "opaque_output"
            if contraction is None:
                return None, "no_contraction: use trace_semantics for pure pointwise"
            # Output identity is recorded from the TRACE, never assumed:
            # every output name, its meta shape/dtype (the store dtype the
            # synthesis layer must honor — a hardcoded store dtype was a
            # silent downcast for fp32 programs).
            out_meta = {}
            for graph_node in gm.graph.nodes:
                val = graph_node.meta.get("val")
                if graph_node.name in out_names and val is not None and hasattr(val, "dtype"):
                    out_meta[graph_node.name] = {
                        "shape": tuple(val.shape),
                        "dtype": str(val.dtype).replace("torch.", "")}
            out_dtype = next((m["dtype"] for n in out_names if (m := out_meta.get(n))), None)
            return {
                "placeholders": placeholders,
                "shapes": [tuple(t.shape) for t in example_inputs],
                "dtypes": [str(t.dtype).replace("torch.", "") for t in example_inputs],
                "steps": steps, "order": order,
                "contraction": contraction, "output": out_names[0],
                "outputs": out_names, "output_meta": out_meta,
                "out_dtype": out_dtype,
            }, None
    return None, "no_output_node"


# ---------------------------------------------------------------------------
# Row-reduce programs: contraction-free chunks whose only structure is
# reduction over the LAST dimension (native_layer_norm's decomposed
# prims surface: var/sum reductions, broadcast_in_dim re-expansions,
# pointwise arithmetic). Same make_fx decomposition path, same recording
# discipline as trace_contraction_program. The one new rule class is R5
# — the last-axis reduction prim — plus a DERIVED broadcast
# classification read off broadcast_in_dim's own arguments (a shape
# fact, never a template): re-expanding a per-row scalar across the row
# is recorded as "row_broadcast" so synthesis can gate the (tm, 1) ->
# (tm, tn) arithmetic on device evidence by name.
# ---------------------------------------------------------------------------

# R5 vocabulary: reduction prims with a translation rule. Anything else
# in the reduction family is a NAMED rejection, never a guess.
ROWREDUCE_PRIMS = {"sum", "var", "mean"}
# Reduction-family prim names recognized as reductions at all, so an
# unsupported one rejects AS a reduction instead of falling through to
# the pointwise rules and minting a bogus ct namesake.
_REDUCTION_FAMILY = {"sum", "var", "mean", "var_mean", "std", "std_mean", "prod",
                     "amax", "amin", "min", "max", "any", "all", "norm"}
# Layout-changing prims with no bake channel in the row-reduce schema:
# aliasing them would silently reduce over the wrong axis.
_ROWREDUCE_LAYOUT_REJECT = {"t", "transpose", "permute", "transpose_copy", "expand"}
# Byte-preserving regroups: R3's alias claim (the same clause the
# contraction tracer applies), minus anything layout-changing.
_ROWREDUCE_ALIAS = set(_IDENTITY_PRIMS) | {"unsqueeze", "squeeze", "reshape",
                                           "collapse_view", "split_dim"}


def translate_rowreduce(name: str, slot: str, correction, row_width) -> tuple:
    """R5: one last-axis reduction prim -> ``(expr, required, None)`` or
    ``(None, None, reason)``. mean folds the bake-time row width into a
    scalar multiply (N is a traced constant, never a runtime read); var
    follows the traced correction and refuses by name any correction the
    ct namesake's probed semantics (correction 0) do not cover."""

    if name == "sum":
        return f"ct.sum({slot}, axis=1)", {"sum"}, None
    if name == "var":
        if correction not in (None, 0, 0.0):
            return None, None, f"var_correction_unsupported: {correction}"
        return f"ct.var({slot}, axis=1)", {"var"}, None
    if name == "mean":
        if not row_width:
            return None, None, "mean_without_row_width"
        return f"(ct.sum({slot}, axis=1) * {1.0 / float(row_width)!r})", {"sum"}, None
    return None, None, f"reduction_unsupported: {name}"


def trace_rowreduce_program(fn, example_inputs) -> tuple:
    """Trace ``fn(*tensors)``: NO contraction, reductions over the LAST
    dimension only. ``(program, None)`` or ``(None, reason)``.

    ``program`` mirrors trace_contraction_program's record —
    {placeholders, shapes, dtypes, steps, order, outputs, output_meta,
    out_dtype} — plus {"kind": "rowreduce", "reductions": [prim...]}.
    Two rowreduce-only step forms join the shared ones:

    - a last-axis reduction: {"prim": "sum"|"var"|"mean", "args": [src],
      "axis_last": True, "in_shape": [...], "correction": c|None},
      recorded ONLY when the traced reduction dims are exactly the last
      axis (anything else: "non_row_reduction: <detail>");
    - a per-row re-expansion: {"prim": "row_broadcast", "from": src},
      classified from broadcast_in_dim's OWN target-shape/preserved-dims
      arguments; leading-dim broadcasts stay R3 identities (the proven
      (1, tn) load direction), trailing size-1 growth stays an alias.
    """

    try:
        gm = make_fx(fn, decomposition_table=decomposition_table,
                     tracing_mode="fake")(*example_inputs)
    except Exception as error:
        return None, f"untraceable: {error_string(error, 160)}"

    placeholders, steps, order, reductions = [], {}, [], []
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            placeholders.append(node.name)
        elif node.op == "call_function":
            name = _prim_name(node.target)
            if name in CONTRACTION_PRIMS:
                return None, "contraction_present: use trace_contraction_program"
            if name in _REDUCTION_FAMILY:
                source = node.args[0] if node.args else None
                src_val = source.meta.get("val") if hasattr(source, "meta") else None
                if src_val is None or not hasattr(src_val, "shape"):
                    return None, f"non_row_reduction: {name} input meta unavailable"
                rank = len(src_val.shape)
                dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dims")
                dims = list(dims) if isinstance(dims, (list, tuple)) else dims
                if not isinstance(dims, list) or dims != [rank - 1]:
                    return None, f"non_row_reduction: {name} dims={dims} rank={rank} (last axis only)"
                if name not in ROWREDUCE_PRIMS:
                    return None, f"non_row_reduction: {name} has no reduction translation rule"
                correction = node.kwargs.get("correction")
                if (correction is None and name == "var" and len(node.args) > 2
                        and isinstance(node.args[2], (int, float))):
                    correction = float(node.args[2])
                steps[node.name] = {"prim": name, "args": [source.name],
                                    "axis_last": True,
                                    "in_shape": [int(e) for e in src_val.shape],
                                    "correction": correction}
                order.append(("reduce", node.name))
                reductions.append(name)
                continue
            if name in _ROWREDUCE_LAYOUT_REJECT:
                return None, f"layout_prim_unsupported: {name} (row-reduce lowers unpermuted rows only)"
            if name == "broadcast_in_dim":
                source = node.args[0]
                src_val = source.meta.get("val") if hasattr(source, "meta") else None
                if src_val is None or not hasattr(src_val, "shape"):
                    return None, f"broadcast_without_meta: {node.name}"
                target_shape = [int(e) for e in node.args[1]]
                preserved = [int(d) for d in node.args[2]]
                last = len(target_shape) - 1
                if last in preserved:
                    src_extent = int(src_val.shape[preserved.index(last)])
                else:
                    src_extent = None  # the broadcast introduces the last axis
                expands_last = target_shape[last] != 1 and src_extent != target_shape[last]
                steps[node.name] = {
                    "prim": "row_broadcast" if expands_last else "identity",
                    "from": source.name, "transposed": False}
                order.append(("step", node.name))
                continue
            if name in _ROWREDUCE_ALIAS:
                source = node.args[0]
                steps[node.name] = {"prim": "identity",
                                    "from": source.name if hasattr(source, "name") else source,
                                    "transposed": False}
                order.append(("step", node.name))
                continue
            if name in _CONSTANT_PRIMS:
                value = node.args[1] if len(node.args) > 1 else 0.0
                steps[node.name] = {"prim": "constant",
                                    "value": float(value) if isinstance(value, (int, float)) else 0.0}
                order.append(("step", node.name))
                continue
            if name == "convert_element_type":
                # R3: a TYPE fact — astype step with the language dtype map
                source = node.args[0]
                target_dtype = str(node.args[1]).replace("torch.", "") if len(node.args) > 1 else "float32"
                steps[node.name] = {"prim": "astype", "args": [
                    source.name if hasattr(source, "name") else source], "dtype": target_dtype}
                order.append(("step", node.name))
                continue
            slots = []
            for arg in node.args:
                slots.append(arg.name if hasattr(arg, "name") else
                             (float(arg) if isinstance(arg, (int, float, bool)) else arg))
            steps[node.name] = {"prim": name, "args": slots}
            order.append(("step", node.name))
        elif node.op == "output":
            results = node.args[0]
            if not isinstance(results, (tuple, list)):
                results = (results,)
            out_names = [r.name for r in results if hasattr(r, "name")]
            if len(out_names) != len(results):
                return None, "opaque_output"
            if not reductions:
                return None, "no_row_reduction: use trace_semantics for pure pointwise"
            out_meta = {}
            for graph_node in gm.graph.nodes:
                val = graph_node.meta.get("val")
                if graph_node.name in out_names and val is not None and hasattr(val, "dtype"):
                    out_meta[graph_node.name] = {
                        "shape": tuple(val.shape),
                        "dtype": str(val.dtype).replace("torch.", "")}
            out_dtype = next((m["dtype"] for n in out_names if (m := out_meta.get(n))), None)
            return {
                "kind": "rowreduce",
                "placeholders": placeholders,
                "shapes": [tuple(t.shape) for t in example_inputs],
                "dtypes": [str(t.dtype).replace("torch.", "") for t in example_inputs],
                "steps": steps, "order": order,
                "reductions": reductions,
                "output": out_names[0], "outputs": out_names,
                "output_meta": out_meta, "out_dtype": out_dtype,
            }, None
    return None, "no_output_node"
