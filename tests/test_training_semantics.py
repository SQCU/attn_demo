"""the source-level lint that guards the device-sync work.

no checks and no work in hot paths, and no per-step device->host syncs. that is stated
repeatedly and it has been costly every time it was violated, so it is checked
mechanically -- a newly introduced `.item()` in an inner loop is caught by a pass over
source instead of by reading a diff.

the lint has a planted violation, for the same reason the lints in test_lints.py do: a
pass that finds nothing because it is broken passes every test.
"""
import ast
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent

SYNC_CALLS = {"item", "tolist", "numpy", "cpu"}


def _sync_calls_in(node):
    """attribute calls on this node that force a device->host transfer."""
    found = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in SYNC_CALLS:
                found.append((n.lineno, n.func.attr))
            elif n.func.attr == "synchronize":
                found.append((n.lineno, "cuda.synchronize"))
    return found


def _innermost_loops(func):
    """for-loops in `func` that contain no further for-loop: the inner loops."""
    loops = [n for n in ast.walk(func) if isinstance(n, ast.For)]
    return [l for l in loops
            if not any(isinstance(c, ast.For) and c is not l for c in ast.walk(l))]


def test_no_unaccounted_host_syncs_in_the_training_inner_loops():
    src = (REPO / "loader.py").read_text()
    tree = ast.parse(src)
    main = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "main")

    offenders = []
    for loop in _innermost_loops(main):
        # the micro-step loop and the validation loop are the hot ones.
        offenders += _sync_calls_in(loop)
    assert not offenders, (
        "device->host transfers inside an inner training loop in loader.main(): "
        f"{offenders}. if one of these is genuinely required, hoist it out of the loop "
        "or gate it on an interval and say why in a comment.")


def test_the_lint_itself_detects_a_planted_sync():
    """check the instrument. this repo's whole failure mode is an unchecked instrument, and
    a lint that passes because it finds nothing anywhere is exactly that."""
    planted = ast.parse(
        "def main():\n"
        "    for step in range(10):\n"
        "        for micro in range(4):\n"
        "            print(loss.item())\n"
        "            torch.cuda.synchronize()\n")
    fn = next(n for n in ast.walk(planted) if isinstance(n, ast.FunctionDef))
    hits = [w for loop in _innermost_loops(fn) for _, w in _sync_calls_in(loop)]
    assert "item" in hits and "cuda.synchronize" in hits

    clean = ast.parse(
        "def main():\n"
        "    for step in range(10):\n"
        "        for micro in range(4):\n"
        "            acc += loss.detach()\n"
        "    print(acc.item())\n")
    fn = next(n for n in ast.walk(clean) if isinstance(n, ast.FunctionDef))
    assert not [w for loop in _innermost_loops(fn) for _, w in _sync_calls_in(loop)]


def test_sampler_utils_inner_loop_has_exactly_one_gated_sync():
    src = (REPO / "sampler_utils.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "ar_sample")
    for loop in _innermost_loops(fn):
        assert not _sync_calls_in(loop), _sync_calls_in(loop)
    # the one stop check is a bool() on an interval, and the interval test guards it
    assert "stop_check_every" in src


def test_no_codec_forward_path_calls_a_host_sync_primitive():
    """the same rule over srvq.py, where the per-step path is every function that is not
    documented as loader-construction work. `.item()`, `.cpu()`, `.tolist()` and
    `torch.cuda.synchronize()` on a per-step path are host-device syncs; this repo puts
    that class of validation in __init__ or in dataset prep instead."""
    OFF_HOT_PATH = {"validate_raster_batch"}  # loader-construction only, by contract
    tree = ast.parse((REPO / "srvq.py").read_text())
    hits = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if fn.name in OFF_HOT_PATH:
            continue
        for lineno, what in _sync_calls_in(fn):
            hits.append(f"{fn.name}:{lineno} .{what}()")
    assert not hits, "host-sync calls on a forward path: " + ", ".join(hits)
