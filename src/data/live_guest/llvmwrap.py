"""Build, recognize and execute the two transparent LLVM machines."""

from functools import lru_cache
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import sys
from .wire import Op, Step, Emitter, parse

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"


def run(*args, data=None):
    job = subprocess.run(args, input=data, capture_output=True)
    if job.returncode:
        raise RuntimeError(f"{args[0]} exited {job.returncode}\n{job.stderr.decode(errors='replace')}")
    return job


@lru_cache
def llvm():
    requested = os.environ.get("LLVM_CONFIG")
    choices = [requested] if requested else [
        "llvm-config-21", "/opt/homebrew/opt/llvm@21/bin/llvm-config",
        "llvm-config", "/usr/local/opt/llvm@21/bin/llvm-config",
    ]
    config = next((shutil.which(p) for p in choices if shutil.which(p)), None)
    if not config:
        raise RuntimeError("set LLVM_CONFIG to a working LLVM llvm-config executable")
    return Path(run(config, "--bindir").stdout.decode().strip())


def version():
    return run(llvm() / "llvm-config", "--version").stdout.decode().strip()


def current(target, *sources):
    return target.exists() and all(source.stat().st_mtime_ns <= target.stat().st_mtime_ns
                                   for source in sources)


def compiler(cpp=False):
    cmd = [llvm() / ("clang++" if cpp else "clang")]
    if sys.platform == "darwin":
        cmd.extend(["-isysroot", run("xcrun", "--show-sdk-path").stdout.decode().strip()])
    return cmd


def recover(path):
    """Use LLVM's parser, not a text pattern or a sidecar. Never execute the file."""
    BUILD.mkdir(exist_ok=True)
    source, executable = ROOT / "recover.cpp", BUILD / "recover"
    if not current(executable, source, Path(__file__)):
        flags = run(llvm() / "llvm-config", "--cxxflags", "--ldflags", "--libs",
                    "core", "irreader", "analysis", "--system-libs").stdout.decode()
        run(*compiler(True), source, "-o", executable, *shlex.split(flags), "-O1")
    job = run(executable, path)
    return job.stdout, job.stderr.decode().strip()


def build(program, explicit, folder, shuffle=37):
    """Generate actual LLVM IR and bitcode with a visible, data-driven switch loop."""
    folder.mkdir(parents=True, exist_ok=True)
    mode = "explicit" if explicit else "implicit"
    runtime = BUILD / (mode + ".ll")
    src = ROOT / "interpreter.c"
    BUILD.mkdir(exist_ok=True)
    if not current(runtime, src, Path(__file__)):
        run(*compiler(), "-O1", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-fno-discard-value-names", "-S", "-emit-llvm", f"-DEXPLICIT={int(explicit)}",
            src, "-o", runtime)
    raw = program.explicit(shuffle) if explicit else program.implicit()
    return link_data(raw, folder, mode, runtime)


def build_score(raw, folder):
    folder.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    runtime = BUILD / "score.ll"
    sources = [ROOT/name for name in ("score.c", "stage.c", "interpreter.c")]
    if not current(runtime, *sources, Path(__file__)):
        run(*compiler(), "-O1", "-std=c11", "-fno-discard-value-names", "-S", "-emit-llvm",
            sources[0], "-o", runtime)
    return link_data(raw, folder, "score", runtime)


def link_data(raw, folder, mode, runtime):
    (folder / (mode + ".bin")).write_bytes(raw)
    module = folder / (mode + "-data.ll")
    header = [line for line in runtime.read_text().splitlines() if line.startswith("target ")]
    literal = "".join(f"\\{v:02X}" for v in raw)
    module.write_text("\n".join(header + [
        f'@enclosure_bytecode = constant [{len(raw)} x i8] c"{literal}", align 1',
        f'@enclosure_size = constant i64 {len(raw)}', "",
    ]))
    bc = folder / (mode + ".bc")
    ll = bc.with_suffix(".ll")
    run(llvm() / "llvm-link", runtime, module, "-o", bc)
    run(llvm() / "opt", "-passes=verify", "-disable-output", bc)
    run(llvm() / "llvm-dis", bc, "-o", ll)
    return bc


def execute_generated(bc, program):
    """Run only modules just produced by build. Compare all events per tick."""
    transcript = run(llvm() / "lli", bc).stdout.decode()
    bc.with_suffix(".trace").write_text(transcript)
    frames = []
    for tick in range(program.ticks):
        frames.append({"order": [], "inputs": {}, "outlets": {}, "result": None,
                       "writer": Emitter(program.seed, program.ticks)})
    now = 0
    for line in transcript.splitlines():
        tag, *fields = line.split()
        t, *values = map(int, fields)
        if t != now:
            raise ValueError("noncausal clock transition")
        f = frames[t]
        if tag == "O":
            p, op, arg, mask, x = values
            f["order"].append(p)
            f["inputs"][p] = x
            f["writer"].accept(p, Step(Op(op), arg, mask))
        elif tag == "T":
            p, y = values
            if p in f["outlets"]:
                raise ValueError("duplicate terminal")
            f["outlets"][p] = y
        elif tag == "S":
            f["result"], = values
            now += 1
        else:
            raise ValueError("unrecognized trace line")
    if now != program.ticks:
        raise ValueError("incomplete clock trace")
    for f in frames:
        writer = f.pop("writer")
        if writer.finish() != program.implicit():
            raise ValueError("instruction order or values lost during replay")
        f["waiting"] = writer.peak_waiting
    return frames


def machines(program, folder, shuffle=37):
    reports = {}
    for explicit in (False, True):
        bc = build(program, explicit, folder, shuffle)
        raw, detection = recover(bc)
        recovered = parse(raw)
        if recovered != program or raw != bc.with_suffix(".bin").read_bytes():
            raise ValueError("LLVM array did not recover the declared program")
        reports[bc.stem] = {
            "detection": detection, "bytes": len(raw),
            "ticks": execute_generated(bc, recovered),
        }
    return reports
