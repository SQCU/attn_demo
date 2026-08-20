"""Symbol tables and call-graph resolution for the trainer encoder call graph.

The original LOC-report CLI is retired; this module is the ``ast``-only
symbol library behind ``tools/emit_encoder_callgraph_vine.py``.  It parses
source with :mod:`ast`; it never imports the trainer, model, CUDA
extensions, or their dependencies.
"""

from __future__ import annotations

import ast
from collections import deque
import importlib.util
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENTRY = "codec.sit_capacity_execution:execute_sit_with_capacity_growth"


class ImportedName:
    def __init__(self, module: str, member: str | None = None) -> None:
        self.module = module
        self.member = member


class SourceModule:
    def __init__(
        self,
        name: str,
        path: Path,
        source: str,
        tree: ast.Module,
    ) -> None:
        self.name = name
        self.path = path
        self.source = source
        self.tree = tree
        self.imports: dict[str, ImportedName] = {}


class FunctionSymbol:
    def __init__(
        self,
        key: str,
        module: SourceModule,
        qualname: str,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        owner_class: str | None,
    ) -> None:
        self.key = key
        self.module = module
        self.qualname = qualname
        self.node = node
        self.owner_class = owner_class
        self.calls: set[str] = set()
        self.unresolved_calls: set[str] = set()


class ClassSymbol:
    def __init__(self, key: str, module: SourceModule, name: str) -> None:
        self.key = key
        self.module = module
        self.name = name
        self.methods: dict[str, str] = {}
        self.attribute_types: dict[str, str] = {}
        self.bases: list[str] = []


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
    try:
        return importlib.util.resolve_name("." * node.level + (node.module or ""), package)
    except ImportError:
        # Foreign trees carry files whose relative imports escape their
        # apparent top-level package (vendored code, tooling stubs); the
        # import degrades to unresolved instead of aborting the walk.
        return ""


def safe_unparse(node: ast.AST) -> str:
    """``ast.unparse`` for labels; degrade to the node class name on failure."""
    try:
        return ast.unparse(node)
    except (ValueError, TypeError, AttributeError, RecursionError):
        # TypeError/AttributeError: ast.unparse on malformed or synthesized
        # nodes must degrade, not crash a whole sample's emit stage.
        return type(node).__name__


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


def _populate_class_bases(
    modules: dict[str, SourceModule], classes: dict[str, ClassSymbol]
) -> None:
    class_nodes = {
        f"{module.name}:{statement.name}": statement
        for module in modules.values()
        for statement in module.tree.body
        if isinstance(statement, ast.ClassDef)
    }
    for key, class_symbol in classes.items():
        for base in class_nodes[key].bases:
            resolved = _annotation_type(base, class_symbol.module, {}, classes, modules)
            if resolved is not None:
                class_symbol.bases.append(resolved)


def _class_method(
    class_key: str,
    method: str,
    classes: dict[str, ClassSymbol],
    visited: set[str] | None = None,
) -> str | None:
    visited = set() if visited is None else visited
    if class_key in visited or class_key not in classes:
        return None
    visited.add(class_key)
    symbol = classes[class_key]
    if method in symbol.methods:
        return symbol.methods[method]
    for base in symbol.bases:
        inherited = _class_method(base, method, classes, visited)
        if inherited is not None:
            return inherited
    return None


def _class_attribute_type(
    class_key: str,
    attribute: str,
    classes: dict[str, ClassSymbol],
    visited: set[str] | None = None,
) -> str | None:
    visited = set() if visited is None else visited
    if class_key in visited or class_key not in classes:
        return None
    visited.add(class_key)
    symbol = classes[class_key]
    if attribute in symbol.attribute_types:
        return symbol.attribute_types[attribute]
    for base in symbol.bases:
        inherited = _class_attribute_type(base, attribute, classes, visited)
        if inherited is not None:
            return inherited
    return None


def _imported_key(
    module: SourceModule,
    name: str,
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
    modules: dict[str, SourceModule],
) -> str | None:
    imported = module.imports.get(name)
    if imported is None:
        local = f"{module.name}:{name}"
        return local if local in functions or local in classes else None
    if imported.member is None:
        return imported.module
    # Chase re-export headers: a module that only imports the member from a
    # sibling forwards resolution there (transitively, cycle-guarded).
    seen: set[tuple[str, str]] = set()
    current_module, member = imported.module, imported.member
    while (current_module, member) not in seen:
        seen.add((current_module, member))
        key = f"{current_module}:{member}"
        if key in functions or key in classes:
            return key
        target = modules.get(current_module)
        if target is None:
            break
        nested = target.imports.get(member)
        if nested is None or nested.member is None:
            break
        current_module, member = nested.module, nested.member
    key = f"{imported.module}:{imported.member}"
    if key in functions or key in classes:
        return key
    reexports = [
        candidate
        for candidate in (*functions, *classes)
        if candidate.rpartition(":")[2] == imported.member
        and candidate.partition(":")[0].startswith(imported.module + ".")
    ]
    if len(reexports) == 1:
        return reexports[0]
    submodule = f"{imported.module}.{imported.member}"
    return submodule


def _annotation_type(
    annotation: ast.expr | None,
    module: SourceModule,
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
    modules: dict[str, SourceModule],
) -> str | None:
    if annotation is None:
        return None
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(annotation, ast.Name):
        key = _imported_key(module, annotation.id, functions, classes, modules)
        return key if key in classes else None
    if isinstance(annotation, ast.Attribute):
        parts = _attribute_parts(annotation)
        if parts:
            key = _resolve_qualified(parts, module, functions, classes)
            return key if key in classes else None
    if isinstance(annotation, ast.Subscript):
        return _annotation_type(annotation.slice, module, functions, classes, modules)
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _annotation_type(
            annotation.left, module, functions, classes, modules
        ) or _annotation_type(annotation.right, module, functions, classes, modules)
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
    modules: dict[str, SourceModule],
) -> str | None:
    if isinstance(expression, ast.IfExp):
        return _expression_type(
            expression.body, module, local_types, functions, classes, modules
        ) or _expression_type(
            expression.orelse, module, local_types, functions, classes, modules
        )
    if isinstance(expression, ast.Attribute) and expression.attr[:1].isupper():
        # Bare external class reference ("linear_layer = nn.Linear").
        return "external:" + expression.attr
    if isinstance(expression, ast.Name) and expression.id[:1].isupper():
        candidate = local_types.get(expression.id)
        if candidate is None and expression.id not in ("True", "False", "None"):
            return "external:" + expression.id
    if isinstance(expression, ast.Call):
        if isinstance(expression.func, ast.Name):
            factory = local_types.get(expression.func.id)
            if factory and factory.startswith("external:"):
                # Calling a factory-typed local constructs that class.
                return factory
        if isinstance(expression.func, ast.Name) and expression.func.id == "cast":
            if expression.args:
                return _annotation_type(
                    expression.args[0], module, functions, classes, modules
                )
        if isinstance(expression.func, ast.Attribute) and expression.func.attr in {
            "to",
            "train",
            "eval",
        }:
            return _expression_type(
                expression.func.value, module, local_types, functions, classes, modules
            )
        resolved = _resolve_callable(
            expression.func,
            module,
            None,
            local_types,
            functions,
            classes,
            modules,
        )
        if resolved in classes:
            return resolved
        callable_parts = _attribute_parts(expression.func)
        is_module_container = bool(
            callable_parts
            and callable_parts[-1] in {"ModuleList", "Sequential"}
        )
        if is_module_container:
            for candidate in ast.walk(expression):
                if candidate is expression or not isinstance(candidate, ast.Call):
                    continue
                contained = _resolve_callable(
                    candidate.func,
                    module,
                    None,
                    local_types,
                    functions,
                    classes,
                    modules,
                )
                if contained in classes:
                    return contained
        if resolved in functions:
            return "module@" + functions[resolved].module.name
        # External constructor (nn.Linear, nn.LayerNorm, ...): a call to a
        # capitalized external name types the attribute nominally, so the
        # pair carries e.g. external:Linear for module members instead of
        # nothing. Consumers map it to an opaque named struct.
        if callable_parts:
            head = callable_parts[-1]
            if head[:1].isupper() and resolved is None:
                return "external:" + head
    return None


def _walk_attribute_type(
    initial_type: str,
    attributes: list[str],
    classes: dict[str, ClassSymbol],
) -> tuple[str | None, str | None]:
    current_type = initial_type
    for index, attribute in enumerate(attributes):
        if current_type.startswith("module@"):
            module_name = current_type.removeprefix("module@")
            candidates = [
                symbol_key
                for class_symbol in classes.values()
                if class_symbol.module.name == module_name
                for method_name, symbol_key in class_symbol.methods.items()
                if method_name == attribute
            ]
            if index == len(attributes) - 1 and len(candidates) == 1:
                return candidates[0], None
            return None, None
        if index == len(attributes) - 1:
            method = _class_method(current_type, attribute, classes)
            if method is not None:
                return method, None
        current_type = _class_attribute_type(
            current_type, attribute, classes
        ) or ""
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
    modules: dict[str, SourceModule],
) -> str | None:
    if isinstance(callable_node, ast.Name):
        variable_type = local_types.get(callable_node.id)
        if variable_type is not None:
            forward = _class_method(variable_type, "forward", classes)
            if forward is not None:
                return forward
            call = _class_method(variable_type, "__call__", classes)
            if call is not None:
                return call
        return _imported_key(module, callable_node.id, functions, classes, modules)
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
            return _class_method(
                final_type, "forward", classes
            ) or _class_method(final_type, "__call__", classes)
        return None
    variable_type = local_types.get(parts[0])
    if variable_type is not None:
        resolved, final_type = _walk_attribute_type(
            variable_type, parts[1:], classes
        )
        if resolved is not None:
            return resolved
        if final_type in classes:
            return _class_method(
                final_type, "forward", classes
            ) or _class_method(final_type, "__call__", classes)
    return _resolve_qualified(parts, module, functions, classes)


def _local_types(
    symbol: FunctionSymbol,
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
    modules: dict[str, SourceModule],
) -> dict[str, str]:
    result: dict[str, str] = {}
    arguments = [
        *symbol.node.args.posonlyargs,
        *symbol.node.args.args,
        *symbol.node.args.kwonlyargs,
    ]
    for argument in arguments:
        inferred = _annotation_type(
            argument.annotation, symbol.module, functions, classes, modules
        )
        if inferred is not None:
            result[argument.arg] = inferred
    # Default-informed typing: factory parameters carry their class in the
    # default value ("act_layer=nn.GELU", "norm_layer=LayerNorm") -- use it
    # as nominal evidence when the annotation gave nothing.
    positional = [*symbol.node.args.posonlyargs, *symbol.node.args.args]
    defaults = symbol.node.args.defaults
    paired_defaults = list(zip(positional[len(positional) - len(defaults):], defaults))
    paired_defaults += [
        (argument, default)
        for argument, default in zip(symbol.node.args.kwonlyargs, symbol.node.args.kw_defaults)
        if default is not None
    ]
    for argument, default in paired_defaults:
        if argument.arg in result:
            continue
        name = None
        if isinstance(default, ast.Attribute):
            name = default.attr
        elif isinstance(default, ast.Name):
            name = default.id
        if name and name[:1].isupper():
            result[argument.arg] = f"external:{name}"
    for node in ast.walk(symbol.node):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            inferred = _annotation_type(
                node.annotation, symbol.module, functions, classes, modules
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
                modules,
            )
            if inferred is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        result[target.id] = inferred
        elif isinstance(node, ast.For):
            target_names = (
                [part.id for part in node.target.elts if isinstance(part, ast.Name)]
                if isinstance(node.target, ast.Tuple)
                else [node.target.id] if isinstance(node.target, ast.Name) else []
            )
            iterable_parts = (
                list(node.iter.args)
                if isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "zip"
                else [node.iter]
            )
            for target_name, iterable in zip(target_names, iterable_parts):
                parts = _attribute_parts(iterable)
                if parts is None or not parts:
                    continue
                if parts[0] == "self" and symbol.owner_class is not None:
                    _, inferred = _walk_attribute_type(
                        symbol.owner_class, parts[1:], classes
                    )
                else:
                    inferred = result.get(parts[0])
                if inferred is not None:
                    result[target_name] = inferred
    return result


def _populate_class_attributes(
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
    modules: dict[str, SourceModule],
) -> None:
    for class_symbol in classes.values():
        initializer_key = class_symbol.methods.get("__init__")
        if initializer_key is None:
            continue
        initializer = functions[initializer_key]
        local_types = _local_types(initializer, functions, classes, modules)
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
                modules,
            )
            if inferred is None:
                continue
            for target in targets:
                parts = _attribute_parts(target)
                if parts is not None and len(parts) == 2 and parts[0] == "self":
                    class_symbol.attribute_types[parts[1]] = inferred


def _populate_calls(
    functions: dict[str, FunctionSymbol],
    classes: dict[str, ClassSymbol],
    modules: dict[str, SourceModule],
) -> None:
    for symbol in functions.values():
        local_types = _local_types(symbol, functions, classes, modules)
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
                modules,
            )
            if (
                resolved in classes
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "apply"
                and "forward" in classes[resolved].methods
            ):
                # torch.autograd.Function.apply dispatches to forward (and
                # backward under autograd); both are call-graph edges.
                symbol.calls.add(classes[resolved].methods["forward"])
                backward = classes[resolved].methods.get("backward")
                if backward is not None:
                    symbol.calls.add(backward)
            elif resolved in classes:
                initializer = classes[resolved].methods.get("__init__")
                if initializer is not None:
                    symbol.calls.add(initializer)
            elif resolved in functions:
                symbol.calls.add(resolved)
            else:
                symbol.unresolved_calls.add(safe_unparse(node.func))


def build_symbols(
    paths: dict[str, Path],
) -> tuple[
    dict[str, SourceModule], dict[str, FunctionSymbol], dict[str, ClassSymbol]
]:
    """Parse sources and cross-link the symbol tables in one pass.

    The populate passes mutate the symbol objects in place and must run
    exactly once, in this order; building everything here makes that
    cardinality contract structural instead of a call-site convention.
    """
    modules = _parse_modules(paths)
    functions, classes = _collect_symbols(modules)
    _populate_class_bases(modules, classes)
    _populate_class_attributes(functions, classes, modules)
    _populate_calls(functions, classes, modules)
    return modules, functions, classes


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
