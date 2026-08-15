"""Report logarithmic source size for the trainer encoder call graph.

This is a static health check.  It parses source with :mod:`ast`; it never
imports the trainer, model, CUDA extensions, or their dependencies.
"""

from __future__ import annotations

from argparse import ArgumentParser
import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field
import importlib.util
import math
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALLER = "tools.train_sit_sparse_multilod:train"
DEFAULT_ENTRY = "codec.sit_capacity_execution:execute_sit_with_capacity_growth"


@dataclass(frozen=True)
class ImportedName:
    module: str
    member: str | None = None


@dataclass
class SourceModule:
    name: str
    path: Path
    source: str
    tree: ast.Module
    imports: dict[str, ImportedName] = field(default_factory=dict)


@dataclass
class FunctionSymbol:
    key: str
    module: SourceModule
    qualname: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    owner_class: str | None
    calls: set[str] = field(default_factory=set)
    unresolved_calls: set[str] = field(default_factory=set)


@dataclass
class ClassSymbol:
    key: str
    module: SourceModule
    name: str
    methods: dict[str, str] = field(default_factory=dict)
    attribute_types: dict[str, str] = field(default_factory=dict)


def _module_name(path: Path, source_parent: Path) -> str:
    relative = path.relative_to(source_parent)
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _candidate_source_parents(project_root: Path) -> list[Path]:
    parents = [project_root]
    for site_packages in sorted((project_root / ".venv" / "lib").glob(
        "python*/site-packages"
    )):
        parents.append(site_packages)
    return parents


def _source_files(project_root: Path, extra_roots: list[Path]) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    project_namespaces = ("tools", "codec", "src")
    dependency_namespaces = ("de_fault_transformer", "dc_attention", "quack")
    for parent in _candidate_source_parents(project_root):
        namespaces = (
            project_namespaces if parent == project_root else dependency_namespaces
        )
        for namespace in namespaces:
            root = parent / namespace
            if not root.exists():
                continue
            for path in root.rglob("*.py"):
                sources[_module_name(path, parent)] = path
    for root in extra_roots:
        root = root.resolve()
        parent = root.parent
        for path in root.rglob("*.py"):
            sources[_module_name(path, parent)] = path
    return sources


def _resolve_relative_import(module: SourceModule, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    package = module.name if module.path.name == "__init__.py" else module.name.rpartition(".")[0]
    return importlib.util.resolve_name("." * node.level + (node.module or ""), package)


def _parse_modules(paths: dict[str, Path]) -> dict[str, SourceModule]:
    modules: dict[str, SourceModule] = {}
    for name, path in paths.items():
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except (OSError, SyntaxError, UnicodeDecodeError) as error:
            print(f"warning: cannot parse {path}: {error}", file=sys.stderr)
            continue
        module = SourceModule(name=name, path=path, source=source, tree=tree)
        for statement in tree.body:
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    imported = alias.name if alias.asname else bound
                    module.imports[bound] = ImportedName(imported)
            elif isinstance(statement, ast.ImportFrom):
                imported_module = _resolve_relative_import(module, statement)
                for alias in statement.names:
                    if alias.name == "*":
                        continue
                    module.imports[alias.asname or alias.name] = ImportedName(
                        imported_module, alias.name
                    )
        modules[name] = module
    return modules


def _collect_symbols(
    modules: dict[str, SourceModule],
) -> tuple[dict[str, FunctionSymbol], dict[str, ClassSymbol]]:
    functions: dict[str, FunctionSymbol] = {}
    classes: dict[str, ClassSymbol] = {}
    for module in modules.values():
        for statement in module.tree.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                key = f"{module.name}:{statement.name}"
                functions[key] = FunctionSymbol(
                    key, module, statement.name, statement, None
                )
            elif isinstance(statement, ast.ClassDef):
                class_key = f"{module.name}:{statement.name}"
                symbol = ClassSymbol(class_key, module, statement.name)
                classes[class_key] = symbol
                for member in statement.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        key = f"{module.name}:{statement.name}.{member.name}"
                        functions[key] = FunctionSymbol(
                            key,
                            module,
                            f"{statement.name}.{member.name}",
                            member,
                            class_key,
                        )
                        symbol.methods[member.name] = key
    return functions, classes


def _imported_key(
    module: SourceModule,
    name: str,
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
) -> str | None:
    imported = module.imports.get(name)
    if imported is None:
        local = f"{module.name}:{name}"
        return local if local in functions or local in classes else None
    if imported.member is None:
        return imported.module
    key = f"{imported.module}:{imported.member}"
    if key in functions or key in classes:
        return key
    submodule = f"{imported.module}.{imported.member}"
    return submodule


def _annotation_type(
    annotation: ast.expr | None,
    module: SourceModule,
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
) -> str | None:
    if annotation is None:
        return None
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(annotation, ast.Name):
        key = _imported_key(module, annotation.id, functions, classes)
        return key if key in classes else None
    if isinstance(annotation, ast.Attribute):
        parts = _attribute_parts(annotation)
        if parts:
            key = _resolve_qualified(parts, module, functions, classes)
            return key if key in classes else None
    if isinstance(annotation, ast.Subscript):
        return _annotation_type(annotation.slice, module, functions, classes)
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _annotation_type(
            annotation.left, module, functions, classes
        ) or _annotation_type(annotation.right, module, functions, classes)
    return None


def _attribute_parts(node: ast.expr) -> list[str] | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    parts.reverse()
    return parts


def _resolve_qualified(
    parts: list[str],
    module: SourceModule,
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
) -> str | None:
    if not parts:
        return None
    imported = module.imports.get(parts[0])
    if imported is None:
        candidate_module = module.name
        members = parts
    else:
        candidate_module = imported.module
        members = ([imported.member] if imported.member else []) + parts[1:]
    if not members:
        return candidate_module
    for split in range(len(members), 0, -1):
        owner = ".".join([candidate_module, *members[:split - 1]])
        member = members[split - 1]
        key = f"{owner}:{member}"
        if key in functions or key in classes:
            return key
    return None


def _expression_type(
    expression: ast.expr,
    module: SourceModule,
    local_types: dict[str, str],
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
) -> str | None:
    if isinstance(expression, ast.Call):
        if isinstance(expression.func, ast.Name) and expression.func.id == "cast":
            if expression.args:
                return _annotation_type(expression.args[0], module, functions, classes)
        resolved = _resolve_callable(
            expression.func,
            module,
            None,
            local_types,
            functions,
            classes,
        )
        return resolved if resolved in classes else None
    return None


def _walk_attribute_type(
    initial_type: str,
    attributes: list[str],
    classes: dict[str, ClassSymbol],
) -> tuple[str | None, str | None]:
    current_type = initial_type
    for index, attribute in enumerate(attributes):
        class_symbol = classes.get(current_type)
        if class_symbol is None:
            return None, None
        if index == len(attributes) - 1 and attribute in class_symbol.methods:
            return class_symbol.methods[attribute], None
        current_type = class_symbol.attribute_types.get(attribute, "")
        if not current_type:
            return None, None
    return None, current_type


def _resolve_callable(
    callable_node: ast.expr,
    module: SourceModule,
    owner_class: str | None,
    local_types: dict[str, str],
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
) -> str | None:
    if isinstance(callable_node, ast.Name):
        variable_type = local_types.get(callable_node.id)
        if variable_type is not None:
            class_symbol = classes.get(variable_type)
            if class_symbol is not None:
                return class_symbol.methods.get("forward") or class_symbol.methods.get(
                    "__call__"
                )
        return _imported_key(module, callable_node.id, functions, classes)
    parts = _attribute_parts(callable_node)
    if not parts:
        return None
    if parts[0] == "self" and owner_class is not None:
        resolved, final_type = _walk_attribute_type(
            owner_class, parts[1:], classes
        )
        if resolved is not None:
            return resolved
        if final_type in classes:
            symbol = classes[final_type]
            return symbol.methods.get("forward") or symbol.methods.get("__call__")
        return None
    variable_type = local_types.get(parts[0])
    if variable_type is not None:
        resolved, final_type = _walk_attribute_type(
            variable_type, parts[1:], classes
        )
        if resolved is not None:
            return resolved
        if final_type in classes:
            symbol = classes[final_type]
            return symbol.methods.get("forward") or symbol.methods.get("__call__")
    return _resolve_qualified(parts, module, functions, classes)


def _local_types(
    symbol: FunctionSymbol,
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
) -> dict[str, str]:
    result: dict[str, str] = {}
    arguments = [
        *symbol.node.args.posonlyargs,
        *symbol.node.args.args,
        *symbol.node.args.kwonlyargs,
    ]
    for argument in arguments:
        inferred = _annotation_type(
            argument.annotation, symbol.module, functions, classes
        )
        if inferred is not None:
            result[argument.arg] = inferred
    for node in ast.walk(symbol.node):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            inferred = _annotation_type(
                node.annotation, symbol.module, functions, classes
            )
            if inferred is not None:
                result[node.target.id] = inferred
        elif isinstance(node, ast.Assign):
            inferred = _expression_type(
                node.value,
                symbol.module,
                result,
                functions,
                classes,
            )
            if inferred is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        result[target.id] = inferred
    return result


def _populate_class_attributes(
    functions: dict[str, FunctionSymbol], classes: dict[str, ClassSymbol]
) -> None:
    for class_symbol in classes.values():
        initializer_key = class_symbol.methods.get("__init__")
        if initializer_key is None:
            continue
        initializer = functions[initializer_key]
        local_types = _local_types(initializer, functions, classes)
        for node in ast.walk(initializer.node):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if value is None:
                continue
            inferred = _expression_type(
                value,
                initializer.module,
                local_types,
                functions,
                classes,
            )
            if inferred is None:
                continue
            for target in targets:
                parts = _attribute_parts(target)
                if parts is not None and len(parts) == 2 and parts[0] == "self":
                    class_symbol.attribute_types[parts[1]] = inferred


def _populate_calls(
    functions: dict[str, FunctionSymbol], classes: dict[str, ClassSymbol]
) -> None:
    for symbol in functions.values():
        local_types = _local_types(symbol, functions, classes)
        for node in ast.walk(symbol.node):
            if not isinstance(node, ast.Call):
                continue
            resolved = _resolve_callable(
                node.func,
                symbol.module,
                symbol.owner_class,
                local_types,
                functions,
                classes,
            )
            if resolved in classes:
                initializer = classes[resolved].methods.get("__init__")
                if initializer is not None:
                    symbol.calls.add(initializer)
            elif resolved in functions:
                symbol.calls.add(resolved)
            else:
                try:
                    symbol.unresolved_calls.add(ast.unparse(node.func))
                except Exception:
                    symbol.unresolved_calls.add(type(node.func).__name__)


def _reachable(
    entries: list[str], functions: dict[str, FunctionSymbol]
) -> tuple[dict[str, int], dict[str, str | None]]:
    depth: dict[str, int] = {}
    parent: dict[str, str | None] = {}
    queue: deque[str] = deque()
    for entry in entries:
        if entry not in functions:
            raise SystemExit(f"unknown entry symbol: {entry}")
        depth[entry] = 0
        parent[entry] = None
        queue.append(entry)
    while queue:
        source = queue.popleft()
        for destination in functions[source].calls:
            candidate_depth = depth[source] + 1
            if destination in depth and depth[destination] <= candidate_depth:
                continue
            depth[destination] = candidate_depth
            parent[destination] = source
            queue.append(destination)
    return depth, parent


def _display_path(path: Path, project_root: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def _line_counts(source: str) -> tuple[int, int]:
    lines = source.splitlines()
    source_lines = sum(
        1 for line in lines if line.strip() and not line.lstrip().startswith("#")
    )
    return len(lines), source_lines


def _report(
    caller: str | None,
    entries: list[str],
    modules: dict[str, SourceModule],
    functions: dict[str, FunctionSymbol],
    depth: dict[str, int],
    project_root: Path,
    *,
    show_edges: bool,
    show_unresolved: bool,
) -> None:
    file_functions: dict[Path, set[str]] = defaultdict(set)
    file_depth: dict[Path, int] = {}
    file_edges: dict[Path, set[Path]] = defaultdict(set)
    for key, symbol_depth in depth.items():
        symbol = functions[key]
        file_functions[symbol.module.path].add(key)
        file_depth[symbol.module.path] = min(
            symbol_depth, file_depth.get(symbol.module.path, symbol_depth)
        )
        for callee in symbol.calls:
            if callee not in depth:
                continue
            target_path = functions[callee].module.path
            if target_path != symbol.module.path:
                file_edges[symbol.module.path].add(target_path)
    if caller is not None:
        if caller not in functions:
            raise SystemExit(f"unknown caller symbol: {caller}")
        caller_path = functions[caller].module.path
        file_functions[caller_path].add(caller)
        file_depth[caller_path] = -1

    rows = []
    for path, symbols in file_functions.items():
        module = next(module for module in modules.values() if module.path == path)
        loc, sloc = _line_counts(module.source)
        rows.append((loc, sloc, file_depth[path], path, symbols))
    rows.sort(key=lambda row: (-row[0], _display_path(row[3], project_root)))
    total_loc = sum(row[0] for row in rows)
    total_sloc = sum(row[1] for row in rows)

    print(f"caller: {caller or '-'}")
    print("entry:  " + ", ".join(entries))
    print(
        f"reachable: {len(depth)} functions in {len(rows)} files; "
        f"{total_loc} physical LOC, {total_sloc} nonblank/noncomment LOC"
    )
    print()
    print("  LOC   SLOC DEPTH FUNCS  LOG2(LOC+1)  FILE")
    for loc, sloc, symbol_depth, path, symbols in rows:
        magnitude = math.log2(loc + 1)
        bar = "█" * max(1, math.ceil(magnitude * 3.0))
        depth_label = "call" if symbol_depth < 0 else str(symbol_depth)
        print(
            f"{loc:5d} {sloc:6d} {depth_label:>5} {len(symbols):5d}  "
            f"{magnitude:10.3f} {bar}  {_display_path(path, project_root)}"
        )

    if show_edges:
        print("\nfile edges:")
        for source in sorted(file_edges, key=lambda path: str(path)):
            for destination in sorted(file_edges[source], key=lambda path: str(path)):
                print(
                    f"  {_display_path(source, project_root)} -> "
                    f"{_display_path(destination, project_root)}"
                )
    if show_unresolved:
        print("\nunresolved dynamic/external calls:")
        for key in sorted(depth):
            unresolved = functions[key].unresolved_calls
            if unresolved:
                print(f"  {key}: {', '.join(sorted(unresolved))}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--caller",
        default=DEFAULT_CALLER,
        help="upstream caller shown in the report but not recursively traversed",
    )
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
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--unresolved", action="store_true")
    arguments = parser.parse_args()

    paths = _source_files(PROJECT_ROOT, arguments.source_root)
    modules = _parse_modules(paths)
    functions, classes = _collect_symbols(modules)
    _populate_class_attributes(functions, classes)
    _populate_calls(functions, classes)
    entries = arguments.entries or [DEFAULT_ENTRY]
    depth, _ = _reachable(entries, functions)
    _report(
        arguments.caller or None,
        entries,
        modules,
        functions,
        depth,
        PROJECT_ROOT,
        show_edges=arguments.edges,
        show_unresolved=arguments.unresolved,
    )


if __name__ == "__main__":
    main()
