"""Emit a Vine program that mirrors the image-encoder kernel call graph.

The static call graph comes from :mod:`tools.report_encoder_callgraph_loc`
(the ``ast``-only walk rooted at the SIT encoder execution entry).  Every
reachable Python function becomes one Vine ``fn`` whose parameter and return
types are the Vine images of the Python annotations; every ``NamedTuple``
class reachable from those annotations becomes a Vine ``struct`` over an
object type; every other class or external annotation becomes an opaque
``struct``.  Function bodies are mirrored statement by statement: Python
control flow becomes Vine ``if``/``for``/``while``/``return``, Python locals
become hoisted Vine locals bound by name, in-set calls keep their argument
dataflow, and every external call (torch, Triton, methods, operators,
attribute reads) becomes a call to a generic leaf kernel whose result type is
unified with the typed slots it later flows into.  Every emitted Vine line is
tagged with the Python AST node it mirrors (the ``.pygraph.json`` sidecar), so
Vine's lowering pairs with the Python graph line for line.

The emitted program is the input for ``tools/vine_lowering`` which runs the
pinned Vine compiler front end and dumps the inferred type structure and the
VIR lowering.  Nothing here imports the trainer, torch, or the kernels.
"""

from __future__ import annotations

from argparse import ArgumentParser
import ast
import json
from pathlib import Path
import sys
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.report_encoder_callgraph_loc import (  # noqa: E402
    DEFAULT_ENTRY,
    PROJECT_ROOT,
    ClassSymbol,
    FunctionSymbol,
    SourceModule,
    _annotation_type,
    _display_path,
    _local_types,
    _reachable,
    _attribute_parts,
    _resolve_callable,
    _source_files,
    build_symbols,
    safe_unparse,
)


VINE_KEYWORDS = {
    "_", "pub", "mod", "use", "as", "fn", "struct", "enum", "type", "trait",
    "impl", "match", "let", "const", "in", "is", "return", "do", "loop",
    "while", "for", "break", "continue", "if", "assert", "when", "else",
    "true", "false", "and", "or", "try", "unsafe", "safe",
}

SCALAR_TYPES = {
    "int": "N32",
    "float": "F32",
    "bool": "Bool",
    "str": "String",
    "bytes": "List[N32]",
    "bytearray": "List[N32]",
    "complex": "(F32, F32)",
    "None": "()",
    "NoneType": "()",
}

LIST_LIKE = {
    "list", "List", "Sequence", "MutableSequence", "Iterable", "Iterator",
    "Collection", "Generator", "set", "Set", "frozenset", "FrozenSet",
    "AbstractSet", "deque", "Deque",
}
MAP_LIKE = {"dict", "Dict", "Mapping", "MutableMapping", "OrderedDict", "defaultdict"}
TUPLE_LIKE = {"tuple", "Tuple"}
OPTIONAL_LIKE = {"Optional"}
UNION_LIKE = {"Union"}
TRANSPARENT = {"Annotated", "ClassVar", "Final", "Required", "NotRequired"}


class VineFunction(NamedTuple):
    key: str
    module: str
    vine_module: str
    vine_name: str
    params: tuple[tuple[str, str], ...]
    ret: str
    callees: tuple[str, ...]
    depth: int
    source: str
    line: int
    symbol: FunctionSymbol


class TypeContext:
    """Owns the Vine struct declarations produced by annotation mapping."""

    def __init__(
        self,
        modules: dict[str, SourceModule],
        functions: dict[str, FunctionSymbol],
        classes: dict[str, ClassSymbol],
        dispatch_hints: dict[str, list[str]] | None = None,
    ) -> None:
        self.modules = modules
        self.functions = functions
        self.classes = classes
        self.class_nodes: dict[str, ast.ClassDef] = {
            f"{module.name}:{statement.name}": statement
            for module in modules.values()
            for statement in module.tree.body
            if isinstance(statement, ast.ClassDef)
        }
        # vine struct name -> (definition source, origin description)
        self.structs: dict[str, tuple[str, str]] = {}
        # class key -> vine struct name
        self.class_names: dict[str, str] = {}
        self.in_progress: set[str] = set()
        self.unmapped: dict[str, int] = {}
        self.decisions: dict[str, str] = {}
        # vine struct name -> ordered (field, vine type) for NamedTuple structs
        self.fields: dict[str, list[tuple[str, str]]] = {}
        # attribute-path -> [class keys]: instance-derived dispatch hints
        self.dispatch_hints: dict[str, list[str]] = (
            {} if dispatch_hints is None else dispatch_hints
        )
        # The emitter falls back to the literal names "T_Any"/"T_Tensor" at
        # several sites; register their opaque structs unconditionally so
        # every program that mentions them also declares them.
        self.opaque("Any", "emitter fallback")
        self.opaque("Tensor", "emitter fallback")

    # -- naming ---------------------------------------------------------

    def _fresh_struct_name(self, base: str) -> str:
        name = "T_" + sanitize(base)
        candidate = name
        index = 1
        while candidate in self.structs:
            index += 1
            candidate = f"{name}_{index}"
        return candidate

    def opaque(self, base: str, origin: str) -> str:
        """One opaque handle struct per external/unmapped nominal name."""
        name = "T_" + sanitize(base)
        existing = self.structs.get(name)
        if existing is None:
            self.structs[name] = (
                f"#[impl(Default)]\npub struct* {name}(N32);",
                f"opaque: {origin}",
            )
        elif existing[0].endswith("(N32);") and origin not in existing[1]:
            self.structs[name] = (existing[0], existing[1] + "; " + origin)
        return name

    # -- classes --------------------------------------------------------

    def _is_named_tuple(self, class_key: str) -> bool:
        node = self.class_nodes.get(class_key)
        if node is None:
            return False
        for base in node.bases:
            text = ast.unparse(base)
            if text in {"NamedTuple", "typing.NamedTuple"}:
                return True
        return False

    def class_type(self, class_key: str) -> str:
        if class_key in self.class_names:
            name = self.class_names[class_key]
            if class_key in self.in_progress:
                # A back-reference inside the struct's own field closure.
                return f"Option[{name}]"
            return name
        symbol = self.classes[class_key]
        origin = f"class {class_key}"
        if not self._is_named_tuple(class_key):
            name = self.opaque(symbol.name, origin)
            self.class_names[class_key] = name
            self.decisions[class_key] = f"opaque struct {name}"
            return name
        name = self._fresh_struct_name(symbol.name)
        self.class_names[class_key] = name
        self.structs[name] = ("", origin)
        self.in_progress.add(class_key)
        node = self.class_nodes[class_key]
        fields: list[tuple[str, str]] = []
        for statement in node.body:
            if isinstance(statement, ast.AnnAssign) and isinstance(
                statement.target, ast.Name
            ):
                field_type = self.map(statement.annotation, symbol.module)
                fields.append((sanitize(statement.target.id), field_type))
        self.in_progress.discard(class_key)
        self.fields[name] = fields
        if fields:
            body = ",\n".join(f"  {field}: {ty}" for field, ty in fields)
            content = "{\n" + body + ",\n}"
        else:
            content = "()"
        self.structs[name] = (
            f"#[impl(Default)]\npub struct* {name}({content});",
            origin,
        )
        self.decisions[class_key] = f"named tuple struct {name} with {len(fields)} fields"
        return name

    # -- annotations ----------------------------------------------------

    def _unmapped(self, annotation: ast.expr, module: SourceModule, reason: str) -> str:
        text = ast.unparse(annotation)
        key = f"{module.name}: {text} ({reason})"
        self.unmapped[key] = self.unmapped.get(key, 0) + 1
        return self.opaque("Any", "unmapped annotation")

    def map(self, annotation: ast.expr | None, module: SourceModule) -> str:
        if annotation is None:
            return self.opaque("Any", "missing annotation")
        if isinstance(annotation, ast.Constant):
            if annotation.value is None:
                return "()"
            if isinstance(annotation.value, str):
                try:
                    parsed = ast.parse(annotation.value, mode="eval").body
                except SyntaxError:
                    return self._unmapped(annotation, module, "unparsable forward reference")
                return self.map(parsed, module)
            if annotation.value is Ellipsis:
                return self.opaque("Any", "ellipsis annotation")
            return self._unmapped(annotation, module, "constant annotation")
        if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
            return self._union([*flatten_union(annotation)], module)
        if isinstance(annotation, ast.Name):
            return self._name(annotation.id, annotation, module)
        if isinstance(annotation, ast.Attribute):
            class_key = _annotation_type(annotation, module, self.functions, self.classes, self.modules)
            if class_key is not None:
                return self.class_type(class_key)
            return self.opaque(annotation.attr, f"external {ast.unparse(annotation)}")
        if isinstance(annotation, ast.Subscript):
            return self._subscript(annotation, module)
        if isinstance(annotation, (ast.Tuple, ast.List)):
            elements = [self.map(element, module) for element in annotation.elts]
            return tuple_type(elements)
        return self._unmapped(annotation, module, type(annotation).__name__)

    def _name(self, name: str, annotation: ast.expr, module: SourceModule) -> str:
        if name in SCALAR_TYPES:
            return SCALAR_TYPES[name]
        if name in {"Any", "object"}:
            return self.opaque("Any", "typing.Any")
        class_key = _annotation_type(annotation, module, self.functions, self.classes, self.modules)
        if class_key is not None:
            return self.class_type(class_key)
        imported = module.imports.get(name)
        if imported is not None:
            return self.opaque(imported.member or name, f"external {imported.module}.{imported.member or ''}")
        return self.opaque(name, f"unresolved name {name}")

    def _union(self, alternatives: list[ast.expr], module: SourceModule) -> str:
        concrete = [
            alternative
            for alternative in alternatives
            if not (isinstance(alternative, ast.Constant) and alternative.value is None)
        ]
        optional = len(concrete) != len(alternatives)
        if not concrete:
            return "()"
        inner = self.map(concrete[0], module)
        if len(concrete) > 1:
            text = " | ".join(ast.unparse(alternative) for alternative in alternatives)
            self.decisions[f"{module.name}: {text}"] = f"first alternative {inner}"
        return f"Option[{inner}]" if optional else inner

    def _subscript(self, annotation: ast.Subscript, module: SourceModule) -> str:
        head = annotation.value
        head_name = head.id if isinstance(head, ast.Name) else (
            head.attr if isinstance(head, ast.Attribute) else None
        )
        slice_ = annotation.slice
        arguments = list(slice_.elts) if isinstance(slice_, ast.Tuple) else [slice_]
        if head_name in TRANSPARENT:
            return self.map(arguments[0], module)
        if head_name in OPTIONAL_LIKE:
            return f"Option[{self.map(arguments[0], module)}]"
        if head_name in UNION_LIKE:
            return self._union(arguments, module)
        if head_name in LIST_LIKE:
            return f"List[{self.map(arguments[0], module)}]"
        if head_name in MAP_LIKE:
            key = self.map(arguments[0], module)
            value = self.map(arguments[1], module) if len(arguments) > 1 else self.opaque("Any", "unkeyed mapping value")
            return f"List[({key}, {value})]"
        if head_name in TUPLE_LIKE:
            if len(arguments) == 2 and isinstance(arguments[1], ast.Constant) and arguments[1].value is Ellipsis:
                return f"List[{self.map(arguments[0], module)}]"
            if len(arguments) == 1 and isinstance(arguments[0], ast.Tuple) and not arguments[0].elts:
                return "()"
            return tuple_type([self.map(argument, module) for argument in arguments])
        if head_name in {"type", "Type"}:
            return self.opaque("TypeObject", "type[...] annotation")
        if head_name in {"Callable", "Coroutine", "Awaitable"}:
            return self.opaque("Callable", "callable annotation")
        if head_name == "Literal":
            first = arguments[0]
            if isinstance(first, ast.Constant):
                python_type = type(first.value).__name__
                return SCALAR_TYPES.get(python_type, self.opaque("Literal", "literal annotation"))
            return self.opaque("Literal", "literal annotation")
        # Generic user class or external generic: keep the nominal head.
        return self.map(head, module)


def flatten_union(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return flatten_union(node.left) + flatten_union(node.right)
    return [node]


def tuple_type(elements: list[str]) -> str:
    if not elements:
        return "()"
    if len(elements) == 1:
        return f"({elements[0]},)"
    return "(" + ", ".join(elements) + ")"


def sanitize(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "_" + cleaned
    if cleaned in VINE_KEYWORDS:
        cleaned += "_"
    return cleaned


def module_ident(module_name: str) -> str:
    return "m_" + sanitize(module_name.replace(".", "_"))


def function_ident(symbol: FunctionSymbol) -> str:
    return "f_" + sanitize(symbol.qualname.replace(".", "_"))


def function_parameters(symbol: FunctionSymbol) -> list[tuple[str, ast.expr | None]]:
    arguments = symbol.node.args
    parameters: list[tuple[str, ast.expr | None]] = []
    for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]:
        parameters.append((argument.arg, argument.annotation))
    return parameters


def build_functions(
    entries: list[str],
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
    context: TypeContext,
) -> list[VineFunction]:
    depth, _ = _reachable(entries, functions)
    result: list[VineFunction] = []
    for key in sorted(depth, key=lambda item: (depth[item], item)):
        symbol = functions[key]
        params: list[tuple[str, str]] = []
        for index, (name, annotation) in enumerate(function_parameters(symbol)):
            if index == 0 and name in {"self", "cls"} and symbol.owner_class is not None:
                vine_type = context.class_type(symbol.owner_class)
            else:
                vine_type = context.map(annotation, symbol.module)
            params.append(("p_" + sanitize(name), vine_type))
        ret = context.map(symbol.node.returns, symbol.module)
        if symbol.qualname.endswith("__init__"):
            ret = "()"
        callees = tuple(sorted(callee for callee in symbol.calls if callee in depth))
        result.append(
            VineFunction(
                key=key,
                module=symbol.module.name,
                vine_module=module_ident(symbol.module.name),
                vine_name=function_ident(symbol),
                params=tuple(params),
                ret=ret,
                callees=callees,
                depth=depth[key],
                source=_display_path(symbol.module.path, PROJECT_ROOT),
                line=symbol.node.lineno,
                symbol=symbol,
            )
        )
    return result


COND_HOLE = "_[Bool]"


TENSOR_LEAF_PREFIXES = ("k_torch_", "k_m_", "k_op_", "k_F_", "k_nn_", "k_math_")

# Result types of Python builtins / operators that are not tensors.
LEAF_RESULT_HINTS = {
    "k_int": "N32",
    "k_len": "N32",
    "k_float": "F32",
    "k_bool": "Bool",
    "k_str": "String",
    "k_isinstance": "Bool",
    "k_hasattr": "Bool",
    "k_callable": "Bool",
    "k_op_eq": "Bool",
    "k_op_noteq": "Bool",
    "k_op_lt": "Bool",
    "k_op_lte": "Bool",
    "k_op_gt": "Bool",
    "k_op_gte": "Bool",
    "k_op_is": "Bool",
    "k_op_isnot": "Bool",
    "k_op_in": "Bool",
    "k_op_notin": "Bool",
    "k_op_not": "Bool",
}
ARITHMETIC_LEAVES = {
    "k_op_add", "k_op_sub", "k_op_mult", "k_op_div", "k_op_floordiv", "k_op_mod",
    "k_op_pow", "k_op_iadd", "k_op_isub", "k_op_imult", "k_op_idiv",
    "k_op_ifloordiv", "k_op_imod", "k_op_usub", "k_op_uadd", "k_max", "k_min",
    "k_abs", "k_op_bitor", "k_op_bitand", "k_op_lshift", "k_op_rshift",
}


class PyNode(NamedTuple):
    id: int
    kind: str
    function: str
    file: str
    line: int
    col: int
    end_line: int
    end_col: int
    text: str


class TypeFlow:
    """Union-find over Vine type variables created for untyped Python values.

    Concrete types are Vine type strings; variables are ``?name``.  ``unify``
    records conflicts instead of failing so the emitter can substitute a hole
    at the conflicting site and report it.
    """

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.binding: dict[str, str] = {}
        self.origin: dict[str, str] = {}
        self.conflicts: list[tuple[str, str, str]] = []

    def var(self, name: str, origin: str) -> str:
        var = "?" + name
        self.parent.setdefault(var, var)
        self.origin.setdefault(var, origin)
        return var

    def find(self, var: str) -> str:
        while self.parent[var] != var:
            self.parent[var] = self.parent[self.parent[var]]
            var = self.parent[var]
        return var

    def unify(self, a: str | None, b: str | None, site: str) -> bool:
        if a is None or b is None:
            return True
        a_var, b_var = a.startswith("?"), b.startswith("?")
        if not a_var and not b_var:
            if a != b:
                self.conflicts.append((site, a, b))
                return False
            return True
        if a_var and b_var:
            ra, rb = self.find(a), self.find(b)
            if ra == rb:
                return True
            ba, bb = self.binding.get(ra), self.binding.get(rb)
            if ba is not None and bb is not None and ba != bb:
                self.conflicts.append((site, ba, bb))
                return False
            self.parent[ra] = rb
            if ba is not None and bb is None:
                self.binding[rb] = ba
            return True
        var, concrete = (a, b) if a_var else (b, a)
        root = self.find(var)
        bound = self.binding.get(root)
        if bound is None:
            self.binding[root] = concrete
            return True
        if bound != concrete:
            self.conflicts.append((site, bound, concrete))
            return False
        return True

    def resolve(self, ty: str | None) -> str | None:
        if ty is None or not ty.startswith("?"):
            return ty
        root = self.find(ty)
        bound = self.binding.get(root)
        if bound is not None:
            return bound
        origin = self.origin.get(ty) or self.origin.get(root) or ""
        if origin.startswith(TENSOR_LEAF_PREFIXES):
            return "T_Tensor"
        if origin.startswith("comprehension"):
            return "List[T_Any]"
        return "T_Any"


class EmitResult(NamedTuple):
    """Per-body outputs of one FlowEmitter pass, returned by ``emit``."""

    lines: list[tuple[str, int | None]]
    dataflow: list[tuple[int, int, str]]
    control: list[tuple[int, int]]
    constructs: dict[str, int]
    holes_at_conflict: int
    python_locals: int


class FlowEmitter:
    """Emit one Python function body as flow-typed Vine with control flow.

    Two passes over the same AST walk: ``collect`` unifies the types of
    untyped values (leaf-kernel results, attribute reads, loop variables)
    with the typed slots they flow into; ``emit`` prints Vine using the
    resolved types.  Every emitted line is tagged with the Python AST node it
    mirrors so the Vine source line pairs with the Python graph.
    """

    def __init__(
        self,
        function: VineFunction,
        by_key: dict[str, VineFunction],
        functions: dict[str, FunctionSymbol],
        classes: dict[str, ClassSymbol],
        context: TypeContext,
        leaves: dict[tuple[str, int], str],
        nodes: list[PyNode],
        node_ids: dict[str, int],
        flow: TypeFlow,
    ) -> None:
        self.function = function
        self.by_key = by_key
        self.functions = functions
        self.classes = classes
        self.context = context
        self.leaves = leaves
        self.nodes = nodes
        self.node_ids = node_ids
        self.flow = flow
        self.symbol = function.symbol
        self.local_types = _local_types(self.symbol, functions, classes, context.modules)
        self.mode = "collect"
        self.lines: list[tuple[str, int | None]] = []
        self.temp = 0
        self.constructs: dict[str, int] = {}
        self.holes_at_conflict = 0
        self.locals: dict[str, str] = {}
        self.local_types_vine: dict[str, str] = {}
        self.assigned: list[str] = []
        self.dataflow: list[tuple[int, int, str]] = []
        self.last_def: dict[str, int] = {}
        self.stack: list[int] = []
        self.control: list[tuple[int, int]] = []

    # -- bookkeeping ----------------------------------------------------

    def _count(self, construct: str) -> None:
        if self.mode == "emit":
            self.constructs[construct] = self.constructs.get(construct, 0) + 1

    def node(self, ast_node: ast.AST, kind: str) -> int:
        line = getattr(ast_node, "lineno", self.symbol.node.lineno)
        col = getattr(ast_node, "col_offset", 0)
        end_line = getattr(ast_node, "end_lineno", line) or line
        end_col = getattr(ast_node, "end_col_offset", col) or col
        key = f"{self.function.key}|{kind}|{line}|{col}|{end_line}|{end_col}"
        if key in self.node_ids:
            return self.node_ids[key]
        node_id = len(self.nodes)
        self.node_ids[key] = node_id
        text = safe_unparse(ast_node)
        self.nodes.append(
            PyNode(
                node_id,
                kind,
                self.function.key,
                self.function.source,
                line,
                col,
                end_line,
                end_col,
                text[:120],
            )
        )
        return node_id

    def out(self, indent: str, text: str, node_id: int | None) -> None:
        if self.mode == "emit":
            self.lines.append((indent + text, node_id))
            if node_id is not None and self.stack:
                self.control.append((self.stack[-1], node_id))

    def fresh(self) -> str:
        name = f"t_{self.temp}"
        self.temp += 1
        return name

    def site(self, ast_node: ast.AST) -> str:
        return f"{self.function.source}:{getattr(ast_node, 'lineno', '?')}"

    def use(self, name: str, node_id: int) -> None:
        if self.mode == "emit" and name in self.last_def:
            self.dataflow.append((self.last_def[name], node_id, name))

    def define(self, name: str, node_id: int) -> None:
        if self.mode == "emit":
            self.last_def[name] = node_id

    # -- types ----------------------------------------------------------

    def concrete(self, ty: str | None) -> str | None:
        return self.flow.resolve(ty) if self.mode == "emit" else ty

    def slot(self, value: str, ty: str | None, wanted: str, ast_node: ast.AST) -> str:
        """Fit a value into a slot of a concrete Vine type; hole on mismatch.

        A value of type ``X`` flowing into an ``Option[X]`` slot is wrapped in
        ``Some`` (Python's implicit optional).
        """
        if value == "_" or ty is None:
            return "_"
        inner = wanted[7:-1] if wanted.startswith("Option[") and wanted.endswith("]") else None
        if self.mode == "collect":
            if inner is not None and not ty.startswith("?") and ty == inner:
                return f"Some({value})"
            self.flow.unify(ty, wanted, self.site(ast_node))
            return value
        resolved = self.flow.resolve(ty)
        if resolved == wanted:
            return value
        if inner is not None and resolved == inner:
            return f"Some({value})"
        self.holes_at_conflict += 1
        return "_"

    def leaf_slot(self, value: str) -> str:
        if value == "_":
            return "_[T_Any]"
        return value

    def leaf_name(self, base: str, arity: int) -> str:
        key = (base, arity)
        name = f"{base}_a{arity}"
        if key not in self.leaves:
            self.leaves[key] = name
        return name

    def bind_local(self, name: str, ty: str | None, ast_node: ast.AST) -> str:
        """Bind a Python local name; the Vine local is hoisted at fn top."""
        vine = self.locals.get(name)
        if vine is None:
            vine = "l_" + sanitize(name)
            self.locals[name] = vine
            self.assigned.append(name)
            self.local_types_vine[vine] = ty if ty is not None else self.flow.var(vine, "local")
        else:
            self.flow.unify(self.local_types_vine[vine], ty, self.site(ast_node))
        return vine

    def local_type(self, name: str) -> str | None:
        vine = self.locals.get(name)
        if vine is None:
            return None
        return self.local_types_vine[vine]

    # -- expressions ----------------------------------------------------

    def value(self, node: ast.AST | None, indent: str, parent: int | None) -> tuple[str, str | None]:
        """Evaluate a Python expression to a Vine value text and its type."""
        if node is None:
            return "_", None
        if isinstance(node, ast.Name):
            vine = self.locals.get(node.id)
            if vine is None:
                return "_", None
            if parent is not None:
                self.use(node.id, parent)
            return vine, self.local_types_vine[vine]
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return ("true" if v else "false"), "Bool"
            if isinstance(v, int) and v >= 0 and v < 2**32:
                return str(v), "N32"
            if isinstance(v, float):
                text = repr(v)
                if "e" not in text and "n" not in text and v >= 0:
                    return text, "F32"
                return "_", None
            if isinstance(v, str):
                escaped = v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("{", "(").replace("}", ")")
                return f'"{escaped}"', "String"
            return "_", None
        if isinstance(node, ast.Attribute):
            return self.attribute(node, indent, parent)
        if isinstance(node, ast.Call):
            return self.call(node, indent, parent)
        if isinstance(node, ast.BinOp):
            op = type(node.op).__name__.lower()
            return self.leaf_call(node, f"k_op_{op}", [node.left, node.right], indent, parent)
        if isinstance(node, ast.UnaryOp):
            op = type(node.op).__name__.lower()
            return self.leaf_call(node, f"k_op_{op}", [node.operand], indent, parent)
        if isinstance(node, ast.Compare):
            left = node.left
            result: tuple[str, str | None] = ("_", None)
            for op, right in zip(node.ops, node.comparators):
                name = type(op).__name__.lower()
                result = self.leaf_call(node, f"k_op_{name}", [left, right], indent, parent)
                left = right
            return result
        if isinstance(node, ast.BoolOp):
            node_id = self.node(node, "short_circuit")
            first, ty = self.value(node.values[0], indent, node_id)
            temp = self.fresh()
            temp_ty = ty if ty is not None else self.flow.var(temp, "bool_op")
            self._count("short_circuit")
            self.out(indent, f"let {temp}: {self.concrete(temp_ty)} = {first if first != '_' else '_'};", node_id)
            self.stack.append(node_id)
            self.out(indent, f"if {COND_HOLE} {{", node_id)
            for rest in node.values[1:]:
                v, vty = self.value(rest, indent + "  ", node_id)
                self.out(indent + "  ", f"{temp} = {self.slot(v, vty, self.concrete(temp_ty) or 'T_Any', rest)};", node_id)
            self.out(indent, "}", node_id)
            self.stack.pop()
            return temp, temp_ty
        if isinstance(node, ast.IfExp):
            node_id = self.node(node, "if_expression")
            cond = self.condition(node.test, indent, node_id)
            temp = self.fresh()
            temp_ty = self.flow.var(temp, "if_expression")
            self._count("if_expression")
            self.out(indent, f"let {temp}: {self.concrete(temp_ty)} = _;", node_id)
            self.stack.append(node_id)
            self.out(indent, f"if {cond} {{", node_id)
            v, vty = self.value(node.body, indent + "  ", node_id)
            self.flow.unify(temp_ty, vty, self.site(node)) if self.mode == "collect" else None
            self.out(indent + "  ", f"{temp} = {self.slot(v, vty, self.concrete(temp_ty) or 'T_Any', node.body)};", node_id)
            self.out(indent, "} else {", node_id)
            v, vty = self.value(node.orelse, indent + "  ", node_id)
            self.flow.unify(temp_ty, vty, self.site(node)) if self.mode == "collect" else None
            self.out(indent + "  ", f"{temp} = {self.slot(v, vty, self.concrete(temp_ty) or 'T_Any', node.orelse)};", node_id)
            self.out(indent, "}", node_id)
            self.stack.pop()
            return temp, temp_ty
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return self.comprehension(node, indent, parent)
        if isinstance(node, ast.Subscript):
            return self.leaf_call(node, "k_op_getitem", [node.value, node.slice], indent, parent)
        if isinstance(node, ast.Tuple):
            parts = [self.value(e, indent, parent) for e in node.elts]
            concrete = [self.concrete(ty) for _, ty in parts]
            if parts and all(v != "_" and c is not None and not c.startswith("?") for (v, _), c in zip(parts, concrete)):
                text = "(" + ", ".join(v for v, _ in parts) + ("," if len(parts) == 1 else "") + ")"
                return text, tuple_type([c or "T_Any" for c in concrete])
            return "_", None
        if isinstance(node, ast.List):
            parts = [self.value(e, indent, parent) for e in node.elts]
            return "_", None
        if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom, ast.Starred)):
            inner = getattr(node, "value", None)
            if inner is not None:
                self.value(inner, indent, parent)
            return "_", None
        if isinstance(node, ast.Lambda):
            return "_", None
        if isinstance(node, ast.JoinedStr):
            for v in node.values:
                if isinstance(v, ast.FormattedValue):
                    self.value(v.value, indent, parent)
            return "_", None
        if isinstance(node, (ast.Dict, ast.Set)):
            for child in ast.iter_child_nodes(node):
                self.value(child, indent, parent)
            return "_", None
        if isinstance(node, ast.Slice):
            for child in ast.iter_child_nodes(node):
                self.value(child, indent, parent)
            return "_", None
        if isinstance(node, ast.NamedExpr):
            v, ty = self.value(node.value, indent, parent)
            if isinstance(node.target, ast.Name):
                self.assign_name(node.target, v, ty, indent, parent)
                return self.value(node.target, indent, parent)
            return v, ty
        for child in ast.iter_child_nodes(node):
            self.value(child, indent, parent)
        return "_", None

    def attribute(self, node: ast.Attribute, indent: str, parent: int | None) -> tuple[str, str | None]:
        base, ty = self.value(node.value, indent, parent)
        if base == "_":
            # module attribute or unknown base: no value; callers name leaves by text
            return "_", None
        concrete = self.concrete(ty)
        if concrete in self.context.fields:
            for field, field_ty in self.context.fields[concrete]:
                if field == sanitize(node.attr):
                    return f"{base}.{field}", field_ty
        value, value_ty = self.leaf_call(node, f"k_getattr_{sanitize(node.attr)}", [node.value], indent, parent, prebuilt=[(base, ty)])
        # Class-attribute typing: members assigned from external constructors
        # in __init__ ("self.qkv = nn.Linear(...)") carry a nominal type
        # ("external:Linear"); name it as an opaque struct and unify, so the
        # pair's TIR shows T_Linear on module-member reads.
        if concrete is not None:
            owner_key = next(
                (key for key, name in self.context.class_names.items() if name == concrete),
                None,
            )
            if owner_key is not None and owner_key in self.classes:
                attribute_ty = self.classes[owner_key].attribute_types.get(node.attr)
                if attribute_ty:
                    if attribute_ty.startswith("external:"):
                        named = self.context.opaque(
                            attribute_ty.split(":", 1)[1], f"class attribute {attribute_ty}"
                        )
                    elif attribute_ty in self.context.class_names:
                        named = self.context.class_names[attribute_ty]
                    else:
                        named = None
                    if named is not None and self.mode == "collect":
                        self.flow.unify(value_ty, named, self.site(node))
        return value, value_ty

    def leaf_call(
        self,
        node: ast.AST,
        base_name: str,
        arguments: list[ast.AST],
        indent: str,
        parent: int | None,
        prebuilt: list[tuple[str, str | None]] | None = None,
        alias_of: int | None = None,
    ) -> tuple[str, str | None]:
        node_id = self.node(node, "leaf")
        if alias_of is not None and self.mode == "emit":
            # The expression also has a "call" node holding the argument
            # edges; bridge it so dataflow BFS never dead-ends there.
            self.dataflow.append((alias_of, node_id, "call"))
        values = prebuilt if prebuilt is not None else [self.value(a, indent, node_id) for a in arguments]
        name = self.leaf_name(base_name, len(values))
        temp = self.fresh()
        temp_ty = self.flow.var(temp, base_name)
        if self.mode == "collect":
            hint = LEAF_RESULT_HINTS.get(base_name)
            if hint is not None:
                self.flow.unify(temp_ty, hint, self.site(node))
            elif base_name in ARITHMETIC_LEAVES and values:
                operand_types = [ty for v, ty in values if v != "_" and ty is not None]
                if operand_types and all(t == operand_types[0] for t in operand_types):
                    self.flow.unify(temp_ty, operand_types[0], self.site(node))
        args = ", ".join(self.leaf_slot(v) for v, _ in values)
        # Explicit type arguments: leaf kernels are generic, and Vine searches
        # Fork/Drop/Default impls at the call site, so the (Python-side
        # unified) types are passed rather than left to inference.
        arg_types = [
            (self.concrete(ty) or "T_Any") if v != "_" else "T_Any" for v, ty in values
        ]
        generics = ", ".join([*arg_types, self.concrete(temp_ty) or "T_Any"])
        self._count("leaf_call")
        self.out(indent, f"let {temp}: {self.concrete(temp_ty)} = leaves::{name}[{generics}]({args});", node_id)
        if parent is not None and self.mode == "emit":
            self.dataflow.append((node_id, parent, temp))
        return temp, temp_ty

    def call(self, node: ast.Call, indent: str, parent: int | None) -> tuple[str, str | None]:
        resolved = _resolve_callable(
            node.func,
            self.symbol.module,
            self.symbol.owner_class,
            self.local_types,
            self.functions,
            self.classes,
            self.context.modules,
        )
        if resolved not in self.functions and resolved not in self.classes:
            # Instance-derived dispatch hints: module-tree attributes whose
            # classes only the instance knows (config-built containers,
            # externally-typed members) resolve to a representative
            # forward, so dataflow and certificates cross the container.
            parts = _attribute_parts(node.func)
            if parts and parts[0] == "self" and len(parts) == 2 and self.symbol.owner_class:
                for target_class in self.context.dispatch_hints.get(
                    f"{self.symbol.owner_class}.{parts[1]}", ()
                ):
                    method = self.classes.get(target_class)
                    forward = method.methods.get("forward") if method is not None else None
                    if forward in self.functions:
                        resolved = forward
                        break
        node_id = self.node(node, "call")
        # NamedTuple construction -> Vine struct construction
        if resolved in self.classes and resolved in self.context.class_names:
            struct = self.context.class_names[resolved]
            if struct in self.context.fields:
                fields = self.context.fields[struct]
                given: dict[str, tuple[str, str | None]] = {}
                for index, argument in enumerate(node.args):
                    if index < len(fields):
                        given[fields[index][0]] = self.value(argument, indent, node_id)
                for keyword in node.keywords:
                    if keyword.arg is not None:
                        given[sanitize(keyword.arg)] = self.value(keyword.value, indent, node_id)
                    else:
                        self.value(keyword.value, indent, node_id)
                parts = []
                for field, field_ty in fields:
                    v, ty = given.get(field, ("_", None))
                    parts.append(f"{field}: {self.slot(v, ty, field_ty, node)}")
                temp = self.fresh()
                self._count("struct_construct")
                if fields:
                    self.out(indent, f"let {temp} = {struct}({{ {', '.join(parts)} }});", node_id)
                else:
                    self.out(indent, f"let {temp} = {struct}(());", node_id)
                if parent is not None and self.mode == "emit":
                    self.dataflow.append((node_id, parent, temp))
                return temp, struct
        if resolved in self.classes:
            resolved = self.classes[resolved].methods.get("__init__")
        if resolved is not None and resolved in self.by_key:
            callee = self.by_key[resolved]
            given_positional = [self.value(a, indent, node_id) for a in node.args]
            given_keywords: dict[str, tuple[str, str | None]] = {}
            for keyword in node.keywords:
                v = self.value(keyword.value, indent, node_id)
                if keyword.arg is not None:
                    given_keywords["p_" + sanitize(keyword.arg)] = v
            arguments = []
            offset = 0
            # A method called through an instance: self is bound to the receiver.
            receiver: tuple[str, str | None] | None = None
            if callee.symbol.owner_class is not None and isinstance(node.func, ast.Name):
                # instance(...) resolved to forward/__call__: the instance is self
                candidate = self.locals.get(node.func.id)
                if candidate is not None:
                    receiver = (candidate, self.local_types_vine[candidate])
            elif callee.symbol.owner_class is not None and isinstance(node.func, ast.Attribute):
                head = node.func.value
                is_class_ref = isinstance(head, ast.Name) and head.id in {"self", "cls"} and self.symbol.owner_class == callee.symbol.owner_class
                if is_class_ref and self.locals.get(head.id):
                    receiver = (self.locals[head.id], self.local_types_vine[self.locals[head.id]])
                elif not is_class_ref:
                    receiver = self.value(head, indent, node_id)
                    if receiver[0] == "_":
                        receiver = None
            for index, (pname, ptype) in enumerate(callee.params):
                if index == 0 and receiver is not None and pname in {"p_self", "p_cls"}:
                    v, ty = receiver
                    offset = 1
                elif pname in given_keywords:
                    v, ty = given_keywords[pname]
                elif index - offset < len(given_positional) and index - offset >= 0:
                    v, ty = given_positional[index - offset]
                else:
                    v, ty = "_", None
                arguments.append(self.slot(v, ty, ptype, node))
            target = callee.vine_name if callee.vine_module == self.function.vine_module else f"{callee.vine_module}::{callee.vine_name}"
            temp = self.fresh()
            self._count("call")
            self.out(indent, f"let {temp} = {target}({', '.join(arguments)});", node_id)
            if parent is not None and self.mode == "emit":
                self.dataflow.append((node_id, parent, temp))
            return temp, callee.ret
        # Leaf kernel: torch/triton/method/unknown callable.
        func = node.func
        arguments_ast: list[ast.AST] = list(node.args) + [k.value for k in node.keywords]
        if isinstance(func, ast.Attribute):
            base_value, base_ty = self.value(func.value, indent, node_id)
            if base_value != "_":
                name = f"k_m_{sanitize(func.attr)}"
                prebuilt = [(base_value, base_ty)] + [self.value(a, indent, node_id) for a in arguments_ast]
                return self.leaf_call(node, name, [], indent, parent, prebuilt=prebuilt, alias_of=node_id)
            name = "k_" + sanitize(ast.unparse(func).replace(".", "_"))
        elif isinstance(func, ast.Name):
            name = "k_" + sanitize(func.id)
        elif isinstance(func, ast.Subscript) and isinstance(func.value, (ast.Name, ast.Attribute)):
            # Triton launch `kernel[grid](args)`: the grid is the first leaf argument.
            name = "k_launch_" + sanitize(ast.unparse(func.value).replace(".", "_"))
            arguments_ast = [func.slice, *arguments_ast]
        else:
            self.value(func, indent, node_id)
            name = "k_dynamic"
        return self.leaf_call(node, name, arguments_ast, indent, parent, alias_of=node_id)

    def comprehension(self, node: ast.AST, indent: str, parent: int | None) -> tuple[str, str | None]:
        node_id = self.node(node, "comprehension")
        generators = node.generators  # type: ignore[attr-defined]
        iter_v, iter_ty = self.value(generators[0].iter, indent, node_id)
        temp = self.fresh()
        temp_ty = self.flow.var(temp, "comprehension")
        self.out(indent, f"let {temp}: {self.concrete(temp_ty)} = _;", node_id)
        self._count("comprehension_loop")
        self.stack.append(node_id)
        loop_var, element_ty, iterable = self.loop_header(generators[0].iter, iter_v, iter_ty, indent, node_id)
        self.out(indent, f"for {loop_var} in {iterable} {{", node_id)
        inner = indent + "  "
        self.bind_target(generators[0].target, loop_var, element_ty, inner, node_id)
        for condition in generators[0].ifs:
            cond = self.condition(condition, inner, node_id)
            self.out(inner, f"if {cond} {{", node_id)
            inner += "  "
        for generator in generators[1:]:
            v, ty = self.value(generator.iter, inner, node_id)
            lv, ety, it = self.loop_header(generator.iter, v, ty, inner, node_id)
            self.out(inner, f"for {lv} in {it} {{", node_id)
            inner += "  "
            self.bind_target(generator.target, lv, ety, inner, node_id)
            for condition in generator.ifs:
                cond = self.condition(condition, inner, node_id)
                self.out(inner, f"if {cond} {{", node_id)
                inner += "  "
        if isinstance(node, ast.DictComp):
            self.value(node.key, inner, node_id)
            self.value(node.value, inner, node_id)
        else:
            self.value(node.elt, inner, node_id)  # type: ignore[attr-defined]
        while len(inner) > len(indent):
            inner = inner[:-2]
            self.out(inner, "}", node_id)
        self.stack.pop()
        return temp, temp_ty

    def condition(self, test: ast.AST | None, indent: str, node_id: int) -> str:
        v, ty = self.value(test, indent, node_id)
        if v == "_" or ty is None:
            return COND_HOLE
        if self.mode == "collect":
            self.flow.unify(ty, "Bool", self.site(test))  # type: ignore[arg-type]
            return v
        if self.flow.resolve(ty) == "Bool":
            return v
        self.holes_at_conflict += 1
        return COND_HOLE

    def loop_header(self, iter_node: ast.AST, iter_v: str, iter_ty: str | None, indent: str, node_id: int) -> tuple[str, str, str]:
        """Return (loop variable, element type, iterable text)."""
        loop_var = self.fresh()
        element_var = self.flow.var(loop_var, "loop_element")
        concrete_iter = self.concrete(iter_ty)
        if isinstance(iter_node, ast.Call) and isinstance(iter_node.func, ast.Name) and iter_node.func.id == "range":
            self.flow.unify(element_var, "N32", self.site(iter_node))
        elif concrete_iter is not None and concrete_iter.startswith("List[") and concrete_iter.endswith("]"):
            self.flow.unify(element_var, concrete_iter[5:-1], self.site(iter_node))
        element = self.concrete(element_var) or "T_Any"
        if iter_v != "_" and concrete_iter == f"List[{element}]":
            return loop_var, element_var, iter_v
        return loop_var, element_var, f"_[List[{element}]]"

    # -- binding --------------------------------------------------------

    def assign_name(self, target: ast.Name, value: str, ty: str | None, indent: str, node_id: int | None) -> None:
        vine = self.bind_local(target.id, ty, target)
        wanted = self.concrete(self.local_types_vine[vine]) or "T_Any"
        fitted = self.slot(value, ty, wanted, target) if value != "_" else "_"
        nid = node_id if node_id is not None else self.node(target, "assign")
        self.out(indent, f"{vine} = {fitted};", nid)
        self.define(target.id, nid)

    def bind_target(self, target: ast.AST, value: str, ty: str | None, indent: str, node_id: int) -> None:
        if isinstance(target, ast.Name):
            self.assign_name(target, value, ty, indent, node_id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            concrete = self.concrete(ty)
            elements = split_tuple_type(concrete) if concrete else None
            if elements is not None and len(elements) == len(target.elts) and value != "_":
                for index, element in enumerate(target.elts):
                    self.bind_target(element, f"{value}.{index}", elements[index], indent, node_id)
            else:
                for index, element in enumerate(target.elts):
                    if value == "_":
                        self.bind_target(element, "_", None, indent, node_id)
                    else:
                        v, vty = self.leaf_call(element, "k_op_unpack", [], indent, node_id, prebuilt=[(value, ty), (str(index), "N32")])
                        self.bind_target(element, v, vty, indent, node_id)
        elif isinstance(target, ast.Attribute):
            base, bty = self.value(target.value, indent, node_id)
            if base != "_":
                self.leaf_call(target, f"k_setattr_{sanitize(target.attr)}", [], indent, node_id, prebuilt=[(base, bty), (value, ty)])
        elif isinstance(target, ast.Subscript):
            base, bty = self.value(target.value, indent, node_id)
            idx = self.value(target.slice, indent, node_id)
            if base != "_":
                self.leaf_call(target, "k_op_setitem", [], indent, node_id, prebuilt=[(base, bty), idx, (value, ty)])
        elif isinstance(target, ast.Starred):
            self.bind_target(target.value, "_", None, indent, node_id)

    # -- statements -----------------------------------------------------

    def block(self, statements: list[ast.stmt], indent: str) -> None:
        for statement in statements:
            self.statement(statement, indent)

    def statement(self, node: ast.stmt, indent: str) -> None:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            node_id = self.node(node, "assign")
            if isinstance(node, ast.AugAssign):
                op = type(node.op).__name__.lower()
                v, ty = self.leaf_call(node, f"k_op_i{op}", [node.target, node.value], indent, node_id)
                self.bind_target(node.target, v, ty, indent, node_id)
                return
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Tuple)
                and len(node.targets) == 1
                and isinstance(node.targets[0], (ast.Tuple, ast.List))
                and len(node.targets[0].elts) == len(node.value.elts)
                and not any(isinstance(e, ast.Starred) for e in node.targets[0].elts)
            ):
                # ``a, b = x, y``: bind element-wise instead of materializing
                # a composite and projecting -- a composite literal mixing
                # places and values is rejected by Vine's form system.
                pairs = [self.value(element, indent, node_id) for element in node.value.elts]
                for target_element, (v, ty) in zip(node.targets[0].elts, pairs):
                    self.bind_target(target_element, v, ty, indent, node_id)
                return
            v, ty = self.value(node.value, indent, node_id)
            if isinstance(node, ast.AnnAssign):
                annotated = self.context.map(node.annotation, self.symbol.module)
                if self.mode == "collect":
                    self.flow.unify(ty, annotated, self.site(node))
                if isinstance(node.target, ast.Name):
                    self.bind_local(node.target.id, annotated, node.target)
                if node.value is None:
                    return
                self.bind_target(node.target, v, ty if ty is not None else annotated, indent, node_id)
                return
            for target in node.targets:
                self.bind_target(target, v, ty, indent, node_id)
        elif isinstance(node, ast.Expr):
            self.value(node.value, indent, self.node(node, "expr"))
        elif isinstance(node, ast.If):
            node_id = self.node(node, "if")
            cond = self.condition(node.test, indent, node_id)
            self._count("if")
            self.stack.append(node_id)
            self.out(indent, f"if {cond} {{", node_id)
            self.block(node.body, indent + "  ")
            if node.orelse:
                self.out(indent, "} else {", node_id)
                self.block(node.orelse, indent + "  ")
            self.out(indent, "}", node_id)
            self.stack.pop()
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            node_id = self.node(node, "for")
            v, ty = self.value(node.iter, indent, node_id)
            loop_var, element_ty, iterable = self.loop_header(node.iter, v, ty, indent, node_id)
            self._count("for")
            self.stack.append(node_id)
            self.out(indent, f"for {loop_var} in {iterable} {{", node_id)
            self.bind_target(node.target, loop_var, element_ty, indent + "  ", node_id)
            self.block(node.body, indent + "  ")
            self.out(indent, "}", node_id)
            self.stack.pop()
            if node.orelse:
                self.block(node.orelse, indent)
        elif isinstance(node, ast.While):
            node_id = self.node(node, "while")
            cond = self.condition(node.test, indent, node_id)
            self._count("while")
            self.stack.append(node_id)
            self.out(indent, f"while {cond} {{", node_id)
            self.block(node.body, indent + "  ")
            self.out(indent, "}", node_id)
            self.stack.pop()
            if node.orelse:
                self.block(node.orelse, indent)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            node_id = self.node(node, "with")
            for item in node.items:
                v, ty = self.value(item.context_expr, indent, node_id)
                if item.optional_vars is not None:
                    self.bind_target(item.optional_vars, v, ty, indent, node_id)
            self.block(node.body, indent)
        elif isinstance(node, ast.Try):
            node_id = self.node(node, "try")
            self.block(node.body, indent)
            for handler in node.handlers:
                self._count("except")
                self.stack.append(node_id)
                self.out(indent, f"if {COND_HOLE} {{", node_id)
                self.block(handler.body, indent + "  ")
                self.out(indent, "}", node_id)
                self.stack.pop()
            self.block(node.orelse, indent)
            self.block(node.finalbody, indent)
        elif isinstance(node, ast.Match):
            node_id = self.node(node, "match")
            self.value(node.subject, indent, node_id)
            for case in node.cases:
                self._count("match_case")
                cond = self.condition(case.guard, indent, node_id) if case.guard is not None else COND_HOLE
                self.stack.append(node_id)
                self.out(indent, f"if {cond} {{", node_id)
                self.block(case.body, indent + "  ")
                self.out(indent, "}", node_id)
                self.stack.pop()
        elif isinstance(node, ast.Return):
            node_id = self.node(node, "return")
            v, ty = self.value(node.value, indent, node_id)
            self._count("return")
            self.out(indent, f"return {self.slot(v, ty, self.function.ret, node)};", node_id)
        elif isinstance(node, ast.Raise):
            node_id = self.node(node, "raise")
            self.value(node.exc, indent, node_id)
            self.value(node.cause, indent, node_id)
            self._count("raise")
            self.out(indent, "return _;", node_id)
        elif isinstance(node, ast.Break):
            self._count("break")
            self.out(indent, "break;", self.node(node, "break"))
        elif isinstance(node, ast.Continue):
            self._count("continue")
            self.out(indent, "continue;", self.node(node, "continue"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self._count("nested_definition_skipped")
        elif isinstance(node, (ast.Assert, ast.Pass, ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom, ast.Delete)):
            return
        else:
            self.value(node, indent, self.node(node, "stmt"))

    # -- driver ---------------------------------------------------------

    def run(self, mode: str, indent: str) -> None:
        self.mode = mode
        self.lines = []
        self.temp = 0
        self.locals = {}
        self.local_types_vine = {}
        self.assigned = []
        self.last_def = {}
        self.stack = []
        self.control = []
        self.dataflow = []
        self.holes_at_conflict = 0
        self.constructs = {}
        for (name, ty), (py_name, _) in zip(self.function.params, function_parameters(self.symbol)):
            self.locals[py_name] = name
            self.local_types_vine[name] = ty
        body = list(self.symbol.node.body)
        tail: ast.Return | None = None
        if body and isinstance(body[-1], ast.Return):
            tail = body.pop()  # type: ignore[assignment]
        self.block(body, indent)
        if tail is not None:
            node_id = self.node(tail, "return")
            v, ty = self.value(tail.value, indent, node_id)
            self.out(indent, self.slot(v, ty, self.function.ret, tail), node_id)
        else:
            self.out(indent, "_", None)

    def emit(self, indent: str) -> EmitResult:
        self.run("collect", indent)
        self.run("emit", indent)
        hoisted: list[tuple[str, int | None]] = []
        fn_node = self.node(self.symbol.node, "function")
        for py_name in self.assigned:
            vine = self.locals[py_name]
            ty = self.flow.resolve(self.local_types_vine[vine]) or "T_Any"
            hoisted.append((f"{indent}let {vine}: {ty} = _;", fn_node))
        return EmitResult(
            lines=hoisted + self.lines,
            dataflow=self.dataflow,
            control=self.control,
            constructs=self.constructs,
            holes_at_conflict=self.holes_at_conflict,
            python_locals=len(self.assigned),
        )


def split_tuple_type(ty: str) -> list[str] | None:
    if not (ty.startswith("(") and ty.endswith(")")):
        return None
    inner = ty[1:-1]
    parts: list[str] = []
    depth = 0
    current = ""
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current.strip())
    return parts if len(parts) >= 1 else None


def emit_program(
    functions: list[VineFunction],
    entries: list[str],
    context: TypeContext,
    python_functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
) -> tuple[str, dict[str, object], dict[str, dict[str, object]]]:
    by_key = {function.key: function for function in functions}
    leaves: dict[tuple[str, int], str] = {}
    nodes: list[PyNode] = []
    node_ids: dict[str, int] = {}
    flow = TypeFlow()
    dataflow: list[tuple[int, int, str]] = []
    control: list[tuple[int, int]] = []

    # Emit bodies first so leaves and nodes are known; assemble text after.
    bodies: dict[str, list[tuple[str, int | None]]] = {}
    body_report: dict[str, dict[str, object]] = {}
    for function in functions:
        emitter = FlowEmitter(function, by_key, python_functions, classes, context, leaves, nodes, node_ids, flow)
        result = emitter.emit("    ")
        bodies[function.key] = result.lines
        dataflow.extend(result.dataflow)
        control.extend(result.control)
        body_report[function.key] = {
            "constructs": dict(sorted(result.constructs.items())),
            "holes_at_type_conflicts": result.holes_at_conflict,
            "static_edges": len(function.callees),
            "python_locals": result.python_locals,
        }

    tagged: list[tuple[str, int | None]] = []

    def out(text: str, node_id: int | None = None) -> None:
        tagged.append((text, node_id))

    out("// Generated by tools/emit_encoder_callgraph_vine.py.")
    out("// One Vine fn per reachable Python function; Python control flow and")
    out("// name-based dataflow mirrored; every external call is a generic leaf")
    out("// kernel in `leaves`; NamedTuple annotations become structs over objects.")
    out("")
    for name in sorted(context.structs):
        definition, origin = context.structs[name]
        out(f"// {origin}")
        for line in definition.splitlines():
            out(line)
        out("")

    modules: dict[str, list[VineFunction]] = {}
    for function in functions:
        modules.setdefault(function.vine_module, []).append(function)
    for vine_module in sorted(modules):
        out(f"// {modules[vine_module][0].module}")
        out(f"mod {vine_module} {{")
        for function in sorted(modules[vine_module], key=lambda item: item.vine_name):
            fn_node = node_ids.get(
                f"{function.key}|function|{function.symbol.node.lineno}|{function.symbol.node.col_offset}|{function.symbol.node.end_lineno}|{function.symbol.node.end_col_offset}"
            )
            out(f"  // {function.source}:{function.line} depth {function.depth}")
            signature = ", ".join(f"{name}: {ty}" for name, ty in function.params)
            ret = "" if function.ret == "()" else f" -> {function.ret}"
            out(f"  pub fn {function.vine_name}({signature}){ret} {{", fn_node)
            for text, node_id in bodies[function.key]:
                out(text, node_id)
            out("  }")
            out("")
        out("}")
        out("")

    out("// Leaf kernels: every external call site (torch, triton, methods,")
    out("// operators, attribute reads) as one generic fn per name and arity.")
    out("mod leaves {")
    for key in sorted(leaves):
        arity = key[1]
        name = leaves[key]
        params = ", ".join(f"a{i}: A{i}" for i in range(arity))
        generics = ", ".join(f"A{i}*" for i in range(arity)) + (", " if arity else "") + "R*; Default[R]"
        out(f"  pub fn {name}[{generics}]({params}) -> R {{ _ }}")
    out("}")
    out("")
    out("pub fn main(&io: &IO) {")
    for index, entry in enumerate(entries):
        function = by_key[entry]
        holes = ", ".join("_" for _ in function.params)
        out(f"  let r_{index} = {function.vine_module}::{function.vine_name}({holes});")
    out('  io.println("encoder call graph lowered");')
    out("}")
    out("")

    text = "\n".join(line for line, _ in tagged)
    line_of_node: dict[int, list[int]] = {}
    for number, (_, node_id) in enumerate(tagged, start=1):
        if node_id is not None:
            line_of_node.setdefault(node_id, []).append(number)
    pygraph = {
        "nodes": [
            {
                "id": node.id,
                "kind": node.kind,
                "function": node.function,
                "py": {
                    "file": node.file,
                    "line": node.line,
                    "col": node.col,
                    "end_line": node.end_line,
                    "end_col": node.end_col,
                },
                "text": node.text,
                "vine_lines": line_of_node.get(node.id, []),
            }
            for node in nodes
        ],
        "dataflow_edges": [
            {"from": a, "to": b, "value": name} for a, b, name in dataflow
        ],
        "control_edges": [{"parent": a, "child": b} for a, b in control],
        "leaves": sorted(f"{name}/{arity}" for name, arity in leaves),
        "type_conflicts": [
            {"site": site, "a": a, "b": b} for site, a, b in flow.conflicts
        ],
    }
    return text, pygraph, body_report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        action="append",
        dest="entries",
        help="module:function call-graph root; repeat for multiple roots",
    )
    parser.add_argument(
        "--source-root",
        action="append",
        type=Path,
        default=[],
        help="additional top-level Python package directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "figures" / "vine_lowering" / "encoder_callgraph",
    )
    parser.add_argument("--name", default="encoder_callgraph_flow")
    parser.add_argument(
        "--dispatch-hints",
        type=Path,
        default=None,
        help="JSON {\"module:Class.attr\": [\"module:ChildClass\", ...]} from the instantiated module tree",
    )
    arguments = parser.parse_args()
    name = arguments.name

    paths = _source_files(PROJECT_ROOT, arguments.source_root)
    modules, functions, classes = build_symbols(paths)
    entries = arguments.entries or [DEFAULT_ENTRY]
    dispatch_hints = None
    if arguments.dispatch_hints is not None and arguments.dispatch_hints.exists():
        dispatch_hints = json.loads(arguments.dispatch_hints.read_text())
    context = TypeContext(modules, functions, classes, dispatch_hints)
    vine_functions = build_functions(entries, functions, classes, context)
    program, pygraph, body_report = emit_program(
        vine_functions, entries, context, functions, classes
    )

    arguments.out_dir.mkdir(parents=True, exist_ok=True)
    program_path = arguments.out_dir / f"{name}.vi"
    program_path.write_text(program, encoding="utf-8")
    manifest = {
        "entries": entries,
        "bodies": body_report,
        "functions": [
            {
                "key": function.key,
                "vine": f"{function.vine_module}::{function.vine_name}",
                "params": [list(param) for param in function.params],
                "ret": function.ret,
                "callees": list(function.callees),
                "depth": function.depth,
                "source": function.source,
                "line": function.line,
            }
            for function in vine_functions
        ],
        "structs": {
            name: origin for name, (_, origin) in sorted(context.structs.items())
        },
        "class_decisions": dict(sorted(context.decisions.items())),
        "class_attribute_types": {
            key: dict(sorted(symbol.attribute_types.items()))
            for key, symbol in sorted(classes.items())
            if symbol.attribute_types
        },
        "unmapped_annotations": dict(sorted(context.unmapped.items())),
    }
    manifest_path = arguments.out_dir / f"{name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pygraph_path = arguments.out_dir / f"{name}.pygraph.json"
    pygraph_path.write_text(json.dumps(pygraph, indent=1) + "\n", encoding="utf-8")
    constructs: dict[str, int] = {}
    conflicts = 0
    for report in body_report.values():
        for construct, count in report["constructs"].items():  # type: ignore[union-attr]
            constructs[construct] = constructs.get(construct, 0) + int(count)
        conflicts += int(report["holes_at_type_conflicts"])  # type: ignore[arg-type]
    print(
        f"wrote {program_path} ({len(vine_functions)} fns, {len(pygraph['leaves'])} leaf kernels, "
        f"{len(pygraph['nodes'])} py nodes, {len(pygraph['dataflow_edges'])} dataflow edges, "
        f"{len(context.structs)} structs); {conflicts} holes at type conflicts, "
        f"{len(pygraph['type_conflicts'])} unification conflicts"
    )
    print("constructs:", ", ".join(f"{k}={v}" for k, v in sorted(constructs.items())))
    print(f"wrote {manifest_path} and {pygraph_path}")


if __name__ == "__main__":
    main()
