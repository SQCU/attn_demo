"""CPU ISA bytecode lowerer directly from `IR_for_lower`.

Lowers each `IR_for_lower` Kernel into LLVM 21 textual IR (vectorizable loop over
`tid = 0 .. n-1` using hardware `llvm.ctpop` / `llvm.cttz`), then compiles via
`opt -O3` -> `llc -mcpu=native` -> native ARM64/x86_64 `.dylib` (executable via ctypes)
plus native ISA disassembly.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path

from .ir_for_lower import Access, Kernel, Op, Scalar

_BINOP = {
    Op.ADD: "add", Op.SUB: "sub", Op.MUL: "mul",
    Op.SHL: "shl", Op.LSHR: "lshr", Op.ASHR: "ashr",
    Op.AND: "and", Op.OR: "or", Op.XOR: "xor",
}
_ICMP = {Op.ICMP_EQ: "eq", Op.ICMP_NE: "ne", Op.ICMP_ULT: "ult", Op.ICMP_ULE: "ule"}
_CAST = {Op.TRUNC: "trunc", Op.ZEXT: "zext"}


def _llty(s: Scalar) -> str:
    return f"i{s.value}"


def _find_llvm_tool(name: str) -> str:
    brew = Path(f"/opt/homebrew/opt/llvm@21/bin/{name}")
    if brew.exists():
        return str(brew)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"LLVM tool {name!r} not found")


def lower_llvm_ir(kernels: tuple[Kernel, ...]) -> str:
    """Lower `IR_for_lower` kernels to clean LLVM 21 IR with explicit outer `tid` loops."""
    lines = [
        "; Lowered directly from src/data/cca/ir_for_lower.py",
        "declare i64 @llvm.ctpop.i64(i64)",
        "declare i64 @llvm.cttz.i64(i64, i1 immarg)",
        "declare i32 @llvm.ctpop.i32(i32)",
        "declare i32 @llvm.cttz.i32(i32, i1 immarg)",
        "",
    ]

    for k in kernels:
        # C ABI: void <name>(ptr %p0, ptr %p1, ..., i32 %grid_n)
        sig = ", ".join(
            f"ptr noalias {'readonly ' if p.access == Access.READ else ''}%p_{i}"
            for i, p in enumerate(k.params)
        )
        lines.append(f"define void @{k.name}({sig}, i32 %grid_n) local_unnamed_addr {{")
        lines.append("grid.entry:")
        lines.append("  %grid.empty = icmp eq i32 %grid_n, 0")
        lines.append("  br i1 %grid.empty, label %grid.exit, label %grid.hdr")
        lines.append("grid.hdr:")
        lines.append("  %grid.tid = phi i32 [ 0, %grid.entry ], [ %grid.next, %grid.latch ]")
        lines.append(f"  br label %bb_{k.blocks[0].label}")

        # Track reg -> LLVM operand string; CONST/TID become inline values.
        reg_val: dict[int, str] = {}
        for blk in k.blocks:
            for ins in blk.insts:
                if ins.dst is None:
                    continue
                if ins.op == Op.CONST:
                    reg_val[ins.dst] = str(ins.args[0])
                elif ins.op == Op.TID:
                    reg_val[ins.dst] = "%grid.tid"
                else:
                    reg_val[ins.dst] = f"%r{ins.dst}"

        gep_seq = 0
        for blk in k.blocks:
            lines.append(f"bb_{blk.label}:")
            for ins in blk.insts:
                op = ins.op
                if op in (Op.CONST, Op.TID):
                    continue
                d = f"%r{ins.dst}" if ins.dst is not None else ""
                if op in _BINOP:
                    t = _llty(ins.ty)
                    lines.append(f"  {d} = {_BINOP[op]} {t} {reg_val[ins.args[0]]}, {reg_val[ins.args[1]]}")
                elif op in _ICMP:
                    t = _llty(k.reg_types[ins.args[0]])
                    lines.append(f"  {d} = icmp {_ICMP[op]} {t} {reg_val[ins.args[0]]}, {reg_val[ins.args[1]]}")
                elif op in _CAST:
                    st = _llty(k.reg_types[ins.args[0]])
                    dt = _llty(ins.ty)
                    lines.append(f"  {d} = {_CAST[op]} {st} {reg_val[ins.args[0]]} to {dt}")
                elif op == Op.SELECT:
                    t = _llty(ins.ty)
                    lines.append(f"  {d} = select i1 {reg_val[ins.args[0]]}, {t} {reg_val[ins.args[1]]}, {t} {reg_val[ins.args[2]]}")
                elif op == Op.LOAD:
                    p_idx, idx_r = ins.args
                    et = _llty(k.params[p_idx].elem)
                    g = f"%g{gep_seq}"; gep_seq += 1
                    idx64 = f"%ix{gep_seq}"; gep_seq += 1
                    lines.append(f"  {idx64} = zext i32 {reg_val[idx_r]} to i64")
                    lines.append(f"  {g} = getelementptr inbounds {et}, ptr %p_{p_idx}, i64 {idx64}")
                    lines.append(f"  {d} = load {et}, ptr {g}, align {k.params[p_idx].elem.value // 8}")
                elif op == Op.STORE:
                    p_idx, idx_r, val_r = ins.args
                    et = _llty(k.params[p_idx].elem)
                    g = f"%g{gep_seq}"; gep_seq += 1
                    idx64 = f"%ix{gep_seq}"; gep_seq += 1
                    lines.append(f"  {idx64} = zext i32 {reg_val[idx_r]} to i64")
                    lines.append(f"  {g} = getelementptr inbounds {et}, ptr %p_{p_idx}, i64 {idx64}")
                    lines.append(f"  store {et} {reg_val[val_r]}, ptr {g}, align {k.params[p_idx].elem.value // 8}")
                elif op == Op.POPCNT:
                    t = _llty(ins.ty)
                    lines.append(f"  {d} = call {t} @llvm.ctpop.{t}({t} {reg_val[ins.args[0]]})")
                elif op == Op.CTZ:
                    t = _llty(ins.ty)
                    lines.append(f"  {d} = call {t} @llvm.cttz.{t}({t} {reg_val[ins.args[0]]}, i1 true)")
                elif op == Op.PHI:
                    t = _llty(ins.ty)
                    inc = ", ".join(f"[ {reg_val[v]}, %bb_{k.blocks[bb].label} ]" for v, bb in ins.args)
                    lines.append(f"  {d} = phi {t} {inc}")
                elif op == Op.BR:
                    lines.append(f"  br label %bb_{k.blocks[ins.args[0]].label}")
                elif op == Op.CONDBR:
                    c, tb, fb = ins.args
                    lines.append(f"  br i1 {reg_val[c]}, label %bb_{k.blocks[tb].label}, label %bb_{k.blocks[fb].label}")
                elif op == Op.RET:
                    lines.append("  br label %grid.latch")
                else:
                    raise ValueError(f"unsupported CPU IR op: {op}")

        lines.append("grid.latch:")
        lines.append("  %grid.next = add nuw nsw i32 %grid.tid, 1")
        lines.append("  %grid.more = icmp ult i32 %grid.next, %grid_n")
        lines.append("  br i1 %grid.more, label %grid.hdr, label %grid.exit")
        lines.append("grid.exit:")
        lines.append("  ret void")
        lines.append("}")
        lines.append("")

    return "\n".join(lines)


def compile_cpu_dylib(kernels: tuple[Kernel, ...], out_dir: Path | None = None) -> tuple[Path, str, ctypes.CDLL]:
    """Lower IR_for_lower -> LLVM 21 -> opt -O3 -> llc native ARM64/x86_64 `.dylib` + asm."""
    work = Path(tempfile.mkdtemp(prefix="cca_cpu_")) if out_dir is None else Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    ll_path  = work / "cca_kernels.ll"
    opt_path = work / "cca_kernels.opt.bc"
    asm_path = work / "cca_kernels.s"
    obj_path = work / "cca_kernels.o"
    lib_path = work / "libcca_kernels.dylib"

    ll_path.write_text(lower_llvm_ir(kernels), encoding="utf-8")
    opt = _find_llvm_tool("opt")
    llc = _find_llvm_tool("llc")
    subprocess.run([opt, "-O3", str(ll_path), "-o", str(opt_path)], check=True)
    subprocess.run([llc, "-O3", "-mcpu=native", "-filetype=asm", str(opt_path), "-o", str(asm_path)], check=True)
    subprocess.run([llc, "-O3", "-mcpu=native", "-relocation-model=pic", "-filetype=obj",
                    str(opt_path), "-o", str(obj_path)], check=True)
    subprocess.run(["clang", "-shared", str(obj_path), "-o", str(lib_path)], check=True)

    lib = ctypes.CDLL(str(lib_path))
    for k in kernels:
        fn = getattr(lib, k.name)
        fn.argtypes = [ctypes.c_void_p] * len(k.params) + [ctypes.c_uint32]
        fn.restype = None
    return lib_path, asm_path.read_text(encoding="utf-8"), lib
