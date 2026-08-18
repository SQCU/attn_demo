"""Emit a Vine program that mirrors the image-encoder kernel call graph.

The static call graph comes from :mod:`tools.report_encoder_callgraph_loc`
(the ``ast``-only walk rooted at the SIT encoder execution entry).  Every
reachable Python function becomes one Vine ``fn`` whose parameter and return
types are the Vine images of the Python annotations; every ``NamedTuple``
class reachable from those annotations becomes a Vine ``struct`` over an
object type; every other class or external annotation becomes an opaque
``struct``.  Each static call edge becomes one Vine call whose arguments are
locals of the same Vine type when the caller has one, and inference holes
(``_``) otherwise, so Vine's resolver has to infer the hole types from the
callee signatures and its ``Default`` machinery has to lower them.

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
    _collect_symbols,
    _display_path,
    _local_types,
    _parse_modules,
    _populate_calls,
    _populate_class_attributes,
    _populate_class_bases,
    _reachable,
    _resolve_callable,
    _source_files,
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
            class_key = _annotation_type(annotation, module, self.functions, self.classes)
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
        class_key = _annotation_type(annotation, module, self.functions, self.classes)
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
    modules: dict[str, SourceModule],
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


LOOP_HOLE = "_[List[N32]]"
COND_HOLE = "_[Bool]"


class BodyEmitter:
    """Mirror one Python function body's control flow around its call edges.

    Statements are walked in source order.  ``if``/``match``/``try`` become
    Vine ``if`` chains on ``Bool`` holes, ``for``/``while``/comprehensions
    become Vine ``for``/``while`` loops on holes, ``return``/``raise`` become
    ``return _``, ``break``/``continue`` are kept.  Every call that resolves
    to a function in the reachable set is emitted at the position it occurs
    in Python evaluation order (arguments before the call), with same-typed
    locals as arguments and holes elsewhere.  ``let`` results are scoped to
    the Vine block that binds them.
    """

    def __init__(
        self,
        function: VineFunction,
        by_key: dict[str, VineFunction],
        functions: dict[str, FunctionSymbol],
        classes: dict[str, ClassSymbol],
    ) -> None:
        self.function = function
        self.by_key = by_key
        self.functions = functions
        self.classes = classes
        self.symbol = function.symbol
        self.local_types = _local_types(self.symbol, functions, classes)
        self.lines: list[str] = []
        self.counter = 0
        self.edges: list[str] = []
        self.constructs: dict[str, int] = {}

    # -- helpers ------------------------------------------------------

    def _count(self, construct: str) -> None:
        self.constructs[construct] = self.constructs.get(construct, 0) + 1

    def _resolve(self, call: ast.Call) -> VineFunction | None:
        resolved = _resolve_callable(
            call.func,
            self.symbol.module,
            self.symbol.owner_class,
            self.local_types,
            self.functions,
            self.classes,
        )
        if resolved in self.classes:
            resolved = self.classes[resolved].methods.get("__init__")
        if resolved is None or resolved not in self.by_key:
            return None
        return self.by_key[resolved]

    def _emit_call(self, callee: VineFunction, pool: list[tuple[str, str]], indent: str) -> None:
        arguments = [
            next((name for name, ty in pool if ty == wanted), "_")
            for _, wanted in callee.params
        ]
        if callee.vine_module == self.function.vine_module:
            target = callee.vine_name
        else:
            target = f"{callee.vine_module}::{callee.vine_name}"
        name = f"r_{self.counter}"
        self.counter += 1
        self.lines.append(f"{indent}let {name} = {target}({', '.join(arguments)});")
        pool.append((name, callee.ret))
        self.edges.append(callee.key)

    # -- expressions --------------------------------------------------

    def expr(self, node: ast.AST | None, pool: list[tuple[str, str]], indent: str) -> None:
        if node is None:
            return
        if isinstance(node, ast.Call):
            self.expr(node.func, pool, indent)
            for argument in node.args:
                self.expr(argument, pool, indent)
            for keyword in node.keywords:
                self.expr(keyword.value, pool, indent)
            callee = self._resolve(node)
            if callee is not None:
                self._emit_call(callee, pool, indent)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            for generator in node.generators:
                self.expr(generator.iter, pool, indent)
            self._count("comprehension_loop")
            self.lines.append(f"{indent}for _ in {LOOP_HOLE} {{")
            inner = list(pool)
            for generator in node.generators:
                for condition in generator.ifs:
                    self.expr(condition, inner, indent + "  ")
            if isinstance(node, ast.DictComp):
                self.expr(node.key, inner, indent + "  ")
                self.expr(node.value, inner, indent + "  ")
            else:
                self.expr(node.elt, inner, indent + "  ")
            self.lines.append(f"{indent}}}")
            return
        if isinstance(node, ast.IfExp):
            self.expr(node.test, pool, indent)
            self._count("if_expression")
            self.lines.append(f"{indent}if {COND_HOLE} {{")
            self.expr(node.body, list(pool), indent + "  ")
            self.lines.append(f"{indent}}} else {{")
            self.expr(node.orelse, list(pool), indent + "  ")
            self.lines.append(f"{indent}}}")
            return
        if isinstance(node, ast.BoolOp):
            self.expr(node.values[0], pool, indent)
            rest = node.values[1:]
            if any(contains_call(value) for value in rest):
                self._count("short_circuit")
                self.lines.append(f"{indent}if {COND_HOLE} {{")
                inner = list(pool)
                for value in rest:
                    self.expr(value, inner, indent + "  ")
                self.lines.append(f"{indent}}}")
            return
        if isinstance(node, ast.Lambda):
            return
        for child in ast.iter_child_nodes(node):
            self.expr(child, pool, indent)

    # -- statements ---------------------------------------------------

    def block(self, statements: list[ast.stmt], pool: list[tuple[str, str]], indent: str) -> None:
        for statement in statements:
            self.statement(statement, pool, indent)

    def _if_chain(
        self,
        test: ast.AST | None,
        body: list[ast.stmt],
        orelse: list[ast.stmt],
        pool: list[tuple[str, str]],
        indent: str,
    ) -> None:
        self.expr(test, pool, indent)
        self._count("if")
        self.lines.append(f"{indent}if {COND_HOLE} {{")
        self.block(body, list(pool), indent + "  ")
        if orelse:
            self.lines.append(f"{indent}}} else {{")
            self.block(orelse, list(pool), indent + "  ")
        self.lines.append(f"{indent}}}")

    def statement(self, node: ast.stmt, pool: list[tuple[str, str]], indent: str) -> None:
        if isinstance(node, ast.If):
            self._if_chain(node.test, node.body, node.orelse, pool, indent)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            self.expr(node.iter, pool, indent)
            self._count("for")
            self.lines.append(f"{indent}for _ in {LOOP_HOLE} {{")
            self.block(node.body, list(pool), indent + "  ")
            self.lines.append(f"{indent}}}")
            if node.orelse:
                self.block(node.orelse, pool, indent)
        elif isinstance(node, ast.While):
            self.expr(node.test, pool, indent)
            self._count("while")
            self.lines.append(f"{indent}while {COND_HOLE} {{")
            self.block(node.body, list(pool), indent + "  ")
            self.lines.append(f"{indent}}}")
            if node.orelse:
                self.block(node.orelse, pool, indent)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.expr(item.context_expr, pool, indent)
            self.block(node.body, pool, indent)
        elif isinstance(node, ast.Try):
            self.block(node.body, pool, indent)
            for handler in node.handlers:
                self._count("except")
                self.lines.append(f"{indent}if {COND_HOLE} {{")
                self.block(handler.body, list(pool), indent + "  ")
                self.lines.append(f"{indent}}}")
            self.block(node.orelse, pool, indent)
            self.block(node.finalbody, pool, indent)
        elif isinstance(node, ast.Match):
            self.expr(node.subject, pool, indent)
            for case in node.cases:
                self._count("match_case")
                self.expr(case.guard, pool, indent)
                self.lines.append(f"{indent}if {COND_HOLE} {{")
                self.block(case.body, list(pool), indent + "  ")
                self.lines.append(f"{indent}}}")
        elif isinstance(node, ast.Return):
            self.expr(node.value, pool, indent)
            self._count("return")
            self.lines.append(f"{indent}return _;")
        elif isinstance(node, ast.Raise):
            self.expr(node.exc, pool, indent)
            self.expr(node.cause, pool, indent)
            self._count("raise")
            self.lines.append(f"{indent}return _;")
        elif isinstance(node, ast.Break):
            self._count("break")
            self.lines.append(f"{indent}break;")
        elif isinstance(node, ast.Continue):
            self._count("continue")
            self.lines.append(f"{indent}continue;")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self._count("nested_definition_skipped")
        elif isinstance(node, (ast.Assert, ast.Pass, ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom)):
            return
        else:
            for child in ast.iter_child_nodes(node):
                self.expr(child, pool, indent)

    def emit(self, indent: str) -> list[str]:
        pool: list[tuple[str, str]] = list(self.function.params)
        body = list(self.symbol.node.body)
        # A trailing top-level `return` is the fn's tail hole; drop it so the
        # Vine body does not end in unreachable code.
        if body and isinstance(body[-1], ast.Return):
            tail = body.pop()
            self.block(body, pool, indent)
            self.expr(tail.value, pool, indent)
        else:
            self.block(body, pool, indent)
        self.lines.append(f"{indent}_")
        return self.lines


def contains_call(node: ast.AST) -> bool:
    return any(isinstance(child, ast.Call) for child in ast.walk(node))


def emit_program(
    functions: list[VineFunction],
    entries: list[str],
    context: TypeContext,
    python_functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
    *,
    flat: bool,
    body_report: dict[str, dict[str, object]],
) -> str:
    by_key = {function.key: function for function in functions}
    lines: list[str] = []
    lines.append("// Generated by tools/emit_encoder_callgraph_vine.py.")
    if flat:
        lines.append("// One Vine fn per reachable Python function; one call per static")
        lines.append("// call edge; NamedTuple annotations become structs over objects.")
    else:
        lines.append("// One Vine fn per reachable Python function; Python control flow")
        lines.append("// mirrored as Vine if/for/while/return around each call edge;")
        lines.append("// NamedTuple annotations become structs over objects.")
    lines.append("")
    for name in sorted(context.structs):
        definition, origin = context.structs[name]
        lines.append(f"// {origin}")
        lines.append(definition)
        lines.append("")

    modules: dict[str, list[VineFunction]] = {}
    for function in functions:
        modules.setdefault(function.vine_module, []).append(function)

    for vine_module in sorted(modules):
        lines.append(f"// {modules[vine_module][0].module}")
        lines.append(f"mod {vine_module} {{")
        for function in sorted(modules[vine_module], key=lambda item: item.vine_name):
            lines.append(f"  // {function.source}:{function.line} depth {function.depth}")
            signature = ", ".join(f"{name}: {ty}" for name, ty in function.params)
            ret = "" if function.ret == "()" else f" -> {function.ret}"
            lines.append(f"  pub fn {function.vine_name}({signature}){ret} {{")
            if flat:
                pool: list[tuple[str, str]] = list(function.params)
                for index, callee_key in enumerate(function.callees):
                    callee = by_key[callee_key]
                    arguments: list[str] = []
                    for _, wanted in callee.params:
                        chosen = next((name for name, ty in pool if ty == wanted), "_")
                        arguments.append(chosen)
                    if callee.vine_module == function.vine_module:
                        target = callee.vine_name
                    else:
                        target = f"{callee.vine_module}::{callee.vine_name}"
                    lines.append(
                        f"    let r_{index} = {target}({', '.join(arguments)});"
                    )
                    pool.append((f"r_{index}", callee.ret))
                lines.append("    _")
            else:
                emitter = BodyEmitter(function, by_key, python_functions, classes)
                lines.extend(emitter.emit("    "))
                body_report[function.key] = {
                    "constructs": dict(sorted(emitter.constructs.items())),
                    "call_sites": len(emitter.edges),
                    "distinct_callees": len(set(emitter.edges)),
                    "static_edges": len(function.callees),
                }
            lines.append("  }")
            lines.append("")
        lines.append("}")
        lines.append("")

    lines.append("pub fn main(&io: &IO) {")
    for index, entry in enumerate(entries):
        function = by_key[entry]
        holes = ", ".join("_" for _ in function.params)
        lines.append(f"  let r_{index} = {function.vine_module}::{function.vine_name}({holes});")
    lines.append('  io.println("encoder call graph lowered");')
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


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
    parser.add_argument(
        "--flat",
        action="store_true",
        help="emit one call per static edge with no control flow (the original mirror)",
    )
    parser.add_argument("--name", default=None)
    arguments = parser.parse_args()
    name = arguments.name or ("encoder_callgraph" if arguments.flat else "encoder_callgraph_cf")

    paths = _source_files(PROJECT_ROOT, arguments.source_root)
    modules = _parse_modules(paths)
    functions, classes = _collect_symbols(modules)
    _populate_class_bases(modules, classes)
    _populate_class_attributes(functions, classes)
    _populate_calls(functions, classes)
    entries = arguments.entries or [DEFAULT_ENTRY]
    context = TypeContext(modules, functions, classes)
    vine_functions = build_functions(entries, modules, functions, classes, context)
    body_report: dict[str, dict[str, object]] = {}
    program = emit_program(
        vine_functions,
        entries,
        context,
        functions,
        classes,
        flat=arguments.flat,
        body_report=body_report,
    )

    arguments.out_dir.mkdir(parents=True, exist_ok=True)
    program_path = arguments.out_dir / f"{name}.vi"
    program_path.write_text(program, encoding="utf-8")
    manifest = {
        "entries": entries,
        "flat": arguments.flat,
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
        "unmapped_annotations": dict(sorted(context.unmapped.items())),
    }
    manifest_path = arguments.out_dir / f"{name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    edges = sum(len(function.callees) for function in vine_functions)
    call_sites = sum(int(report["call_sites"]) for report in body_report.values())
    constructs: dict[str, int] = {}
    for report in body_report.values():
        for construct, count in report["constructs"].items():  # type: ignore[union-attr]
            constructs[construct] = constructs.get(construct, 0) + int(count)
    print(
        f"wrote {program_path} ({len(vine_functions)} fns, {edges} static edges, "
        f"{call_sites} call sites, {len(context.structs)} structs) and {manifest_path}"
    )
    if constructs:
        print("control flow:", ", ".join(f"{k}={v}" for k, v in sorted(constructs.items())))


if __name__ == "__main__":
    main()
