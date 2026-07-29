#!/usr/bin/env python
# lint_no_literals.py -- a model file contains no hyperparameter, and that is CHECKABLE.
#
# WHAT THIS EXISTS TO STOP.  A hyperparameter written into a module is a claim that the
# number is a property of the architecture rather than of the study, and it is a claim made
# in the one place nobody re-reads.  This repo has already paid for that twice: a glyph size
# from a RETIRED corpus outlived the corpus and was cited over the source comment that
# contradicted it, and `slots = 32` sat in a schema doc for weeks meaning "the smallest image
# this codec can emit is 32 tokens" without anyone reading it that way.
#
# So the rule is total, and it is deliberately more aggressive than "no magic numbers":
#
#     Inside the scoped folders, no numeric, string or bytes literal may appear ANYWHERE.
#
# `0` and `1` included, axis indices included, DOCSTRINGS INCLUDED.  Comments are not
# literals and are untouched, so the commentary in this repo moves from `"""` to `#` and
# loses nothing -- and a docstring is the one place a magic number reliably hides in prose.
# Every scalar comes off a spec object loaded from a config, which lives OUTSIDE the scope
# because that is where literals are supposed to live.
#
# TWO SEVERITIES, because two different things are wrong in two different ways.
#
#   WARN   any file under a scoped folder holds a literal, or imports a module that does.
#          Reported for every file in scope INCLUDING ONES NOTHING IMPORTS: a dirty file
#          sitting unused in src/models/ is a latent violation and the scan says so.
#
#   FATAL  the IMPORT CLOSURE of an entry point contains a violating module.  This crashes
#          the script, with a logged error, before anything runs.  Reaching a violation
#          through an import is not a style problem -- it means the program about to
#          execute has a hardcoded hyperparameter inside it.
#
# TRANSITIVITY STOPS AT site-packages.  torch is full of strings and bytes and always will
# be; following into it would make the rule unsatisfiable, and an unsatisfiable rule is
# switched off within a week.  Third-party roots are an explicit allowlist, and an import
# from inside the scope of something not on that list is itself a finding.
#
# DETECTION IS AST, NOT REGEX.  A regex over source trips on comments and misses
# `getattr(x, chr(...))`; the ast is what the interpreter actually sees.
#
# usage:
#   uv run python lint_no_literals.py                        # scan the scoped folders
#   uv run python lint_no_literals.py --entry train.py       # + fatal import-closure check
#   uv run python lint_no_literals.py --json
#
# from a script, as the guard that crashes before training:
#   import lint_no_literals; lint_no_literals.enforce(__file__)

import argparse
import ast
import json
import logging
import os
import sys

LOG = logging.getLogger("lint_no_literals")

# the folders under which the ban applies. a folder, not a file list, so a new model file
# is covered the moment it is created rather than when somebody remembers to add it.
SCOPED_DIRS = ("src/models",)

# third-party roots a scoped file may import. the ban is not followed into these -- see the
# header. anything NOT here, imported from inside the scope, is reported.
ALLOWED_THIRD_PARTY = ("torch", "numpy", "math", "typing", "dataclasses", "__future__",
                       "abc", "collections", "functools", "itertools", "operator")

# ast.Constant covers these too, and they are not numbers, strings or bytes.
ALLOWED_CONSTANTS = (type(None), bool, type(Ellipsis))

LITERAL_TYPES = (int, float, complex, str, bytes)


def repo_root():
    return os.path.dirname(os.path.abspath(__file__))


# ---- the ast pass --------------------------------------------------------------------
class _Scan(ast.NodeVisitor):
    def __init__(self):
        self.literals = []      # (lineno, col, kind, repr)
        self.imports = []       # (lineno, module_name)

    def visit_Constant(self, node):
        v = node.value
        # bool is a subclass of int, so it must be tested BEFORE the numeric check or every
        # True in the tree reports as an integer literal.
        if isinstance(v, ALLOWED_CONSTANTS):
            return
        if isinstance(v, LITERAL_TYPES):
            r = repr(v)
            self.literals.append((node.lineno, node.col_offset, type(v).__name__,
                                  r if len(r) <= 40 else r[:37] + "..."))
        self.generic_visit(node)

    def visit_JoinedStr(self, node):
        # an f-string's literal segments are Constants inside it and are caught by the
        # generic walk; the f-string itself is recorded so the finding names the construct
        # rather than three fragments of it.
        self.literals.append((node.lineno, node.col_offset, "fstring", "f'...'"))
        self.generic_visit(node)

    def visit_Import(self, node):
        for a in node.names:
            self.imports.append((node.lineno, a.name))
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        # a relative import has no module name of its own; resolve it against the package
        # the file sits in, which the caller does since only it knows the path.
        mod = node.module or ""
        self.imports.append((node.lineno, ("." * (node.level or 0)) + mod))
        self.generic_visit(node)


def scan_file(path):
    """-> (literals, imports). raises SyntaxError for a file that does not parse."""
    with open(path, "rb") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=path)
    s = _Scan()
    s.visit(tree)
    return s.literals, s.imports


# ---- import resolution ---------------------------------------------------------------
def resolve(module, importer, root):
    """module name as written -> an absolute path inside `root`, or None.

    None means "not a repo module": either third-party or unresolvable. The caller decides
    what that means, because 'stops at site-packages' is a policy and this is a lookup.

    AN ABSOLUTE IMPORT IS TRIED AGAINST THE IMPORTER'S OWN DIRECTORY FIRST, then the repo
    root -- because that is what python does. Running `dirty/entry.py` puts `dirty/` on
    sys.path, so `from models.leaky import ...` means `dirty/models/leaky.py`, not
    `<root>/models/leaky.py`. Resolving only against the root made every absolute import
    unresolvable, which made the import-closure check find nothing and PASS -- a check that
    cannot fail, which is the failure mode this whole file exists to prevent. Caught by the
    selftest's own no-vacuous-pass assertion, which is why that assertion is there."""
    if module.startswith("."):
        base = os.path.dirname(importer)
        up = len(module) - len(module.lstrip("."))
        for _ in range(max(up - 1, 0)):
            base = os.path.dirname(base)
        rest = module.lstrip(".")
        bases, parts = [base], (rest.split(".") if rest else [])
    else:
        bases = [os.path.dirname(os.path.abspath(importer)), root]
        parts = module.split(".")
    for base in bases:
        cand = os.path.join(base, *parts)
        for p in (cand + ".py", os.path.join(cand, "__init__.py")):
            if os.path.isfile(p) and os.path.abspath(p).startswith(os.path.abspath(root)):
                return os.path.abspath(p)
    return None


def top_level(module):
    return module.lstrip(".").split(".")[0]


def in_scope(path, root, scoped_dirs):
    rel = os.path.relpath(path, root)
    return any(rel == d or rel.startswith(d + os.sep) for d in scoped_dirs)


# ---- the two checks ------------------------------------------------------------------
def scan_scope(root=None, scoped_dirs=SCOPED_DIRS, allowed=ALLOWED_THIRD_PARTY):
    """WARN severity: every file under the scoped folders, imported or not."""
    root = root or repo_root()
    findings = []
    files = []
    for d in scoped_dirs:
        full = os.path.join(root, d)
        for dirpath, _, names in os.walk(full):
            for n in sorted(names):
                if n.endswith(".py"):
                    files.append(os.path.join(dirpath, n))
    for path in sorted(files):
        rel = os.path.relpath(path, root)
        try:
            lits, imps = scan_file(path)
        except SyntaxError as exc:
            findings.append(("warn", rel, f"does not parse: {exc}"))
            continue
        for lineno, col, kind, r in lits:
            findings.append(("warn", f"{rel}:{lineno}:{col}",
                             f"{kind} literal {r}"))
        for lineno, mod in imps:
            tgt = resolve(mod, path, root)
            if tgt is None:
                if top_level(mod) not in allowed:
                    findings.append(("warn", f"{rel}:{lineno}",
                                     f"imports {mod!r}, which is neither a repo module nor "
                                     f"on the third-party allowlist"))
                continue
            # transitive: a scoped file that imports a dirty repo module is itself a finding
            sub = _closure_violations(tgt, root, allowed)
            for vpath, why in sub:
                findings.append(("warn", f"{rel}:{lineno}",
                                 f"imports {mod!r} -> {os.path.relpath(vpath, root)}: {why}"))
    return findings, files


def _closure_violations(entry, root, allowed, seen=None):
    """the violating modules reachable from `entry` by repo-local imports, entry included."""
    seen = set() if seen is None else seen
    entry = os.path.abspath(entry)
    if entry in seen:
        return []
    seen.add(entry)
    out = []
    try:
        lits, imps = scan_file(entry)
    except SyntaxError as exc:
        return [(entry, f"does not parse: {exc}")]
    if lits:
        lineno, col, kind, r = lits[0]
        out.append((entry, f"{kind} literal {r} at line {lineno}"
                           + (f" (+{len(lits) - 1} more)" if len(lits) > 1 else "")))
    for _, mod in imps:
        tgt = resolve(mod, entry, root)
        if tgt is not None:
            out.extend(_closure_violations(tgt, root, allowed, seen))
    return out


def check_closure(entry, root=None, scoped_dirs=SCOPED_DIRS, allowed=ALLOWED_THIRD_PARTY):
    """FATAL severity: only modules that are actually IN SCOPE and actually IMPORTED count.

    An entry point outside the scope is allowed to hold literals -- it is a script, not a
    model -- so the closure is walked from it but only scoped files are judged."""
    root = root or repo_root()
    entry = os.path.abspath(entry)
    bad = [(p, why) for p, why in _closure_violations(entry, root, allowed)
           if in_scope(p, root, scoped_dirs)]
    return [("fatal", os.path.relpath(p, root), why) for p, why in bad]


def enforce(entry, root=None, scoped_dirs=SCOPED_DIRS, allowed=ALLOWED_THIRD_PARTY):
    """the guard a script calls at startup. CRASHES, with a logged error, on any violation
    reachable through its own imports."""
    findings = check_closure(entry, root, scoped_dirs, allowed)
    if findings:
        for _, where, why in findings:
            LOG.error("hardcoded literal reachable from %s: %s: %s",
                      os.path.basename(entry), where, why)
        raise SystemExit(
            f"lint_no_literals: {len(findings)} module(s) in the import closure of "
            f"{os.path.basename(entry)} contain literals; refusing to run")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", default=None,
                    help="also run the FATAL import-closure check from this entry point")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    findings, files = scan_scope()
    if a.entry:
        findings = findings + check_closure(a.entry)
    if a.json:
        print(json.dumps({"findings": findings, "files_scanned": len(files)}, indent=2))
    else:
        print(f"scanned {len(files)} file(s) under {', '.join(SCOPED_DIRS)}")
        if not files:
            print("  (the scoped folders do not exist yet -- nothing to check)")
        for sev, where, why in findings:
            print(f"  [{sev}] {where}: {why}")
        if not findings:
            print("no violations: the scoped tree contains no hyperparameter.")
    return 1 if any(s == "fatal" for s, _, _ in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
