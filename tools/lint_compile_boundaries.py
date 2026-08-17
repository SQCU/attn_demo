"""Reject compilation of trainer, data, evaluation, or orchestration programs."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCANNED = (
    ROOT / "codec",
    ROOT / "src" / "data",
    ROOT / "tools" / "train_sit_sparse_multilod.py",
)
ALLOWED_MODULE_COMPILE = set()
ALLOWED_MODULE_COMPILE_FUNCTIONS = {
    ("codec/compiled_execution.py", "compile_codec_model"),
}


class CompileVisitor(ast.NodeVisitor):
    def __init__(self, relative_path: str) -> None:
        self.relative_path = relative_path
        self.functions = []
        self.violations = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append(node.name)
        self.generic_visit(node)
        self.functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        function = node.func
        if isinstance(function, ast.Attribute) and function.attr == "compile":
            owner = function.value
            owner_name = owner.id if isinstance(owner, ast.Name) else None
            if owner_name == "cute":
                self.generic_visit(node)
                return
            current_function = self.functions[-1] if self.functions else "<module>"
            allowed = (
                self.relative_path,
                current_function,
                owner_name,
            ) in ALLOWED_MODULE_COMPILE or (
                self.relative_path,
                current_function,
            ) in ALLOWED_MODULE_COMPILE_FUNCTIONS
            if not allowed:
                self.violations.append(
                    f"{self.relative_path}:{node.lineno}: compile outside an "
                    "approved repeated DNN-module scope"
                )
        self.generic_visit(node)


def _paths():
    for root in SCANNED:
        if root.is_file():
            yield root
        else:
            yield from root.rglob("*.py")


def main() -> None:
    violations = []
    for path in _paths():
        relative = str(path.relative_to(ROOT))
        visitor = CompileVisitor(relative)
        visitor.visit(ast.parse(path.read_text(), filename=relative))
        violations.extend(visitor.violations)
    if violations:
        raise SystemExit("\n".join(violations))
    print("compile boundaries: trainer/data control flow remains eager")


if __name__ == "__main__":
    main()
