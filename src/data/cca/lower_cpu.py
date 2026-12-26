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

from .ir_for_lower import Access, Inst, Kernel, Op, Scalar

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


def _ll_align(s: Scalar) -> int:
    return max(1, s.value // 8)


def _inst_normal_uses(ins: Inst) -> tuple[int, ...]:
    op = ins.op
    if op in (Op.CONST, Op.TID, Op.BR, Op.RET):
        return ()
    if op == Op.LOAD:
        return (ins.args[1],)
    if op == Op.STORE:
        return (ins.args[1], ins.args[2])
    if op == Op.CONDBR:
        return (ins.args[0],)
    if op == Op.PHI:
        return tuple(v for v, _ in ins.args)
    if op == Op.SHFL_XOR:
        return (ins.args[1],)
    return tuple(ins.args)


def _emit_inst(
    k: Kernel,
    ins: Inst,
    reg_val: dict[int, str],
    ret_target: str,
    seq: list[int],
    lines: list[str],
) -> None:
    op = ins.op
    if op in (Op.CONST, Op.TID):
        return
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
        g = f"%g{seq[0]}"; seq[0] += 1
        idx64 = f"%ix{seq[0]}"; seq[0] += 1
        lines.append(f"  {idx64} = zext i32 {reg_val[idx_r]} to i64")
        lines.append(f"  {g} = getelementptr inbounds {et}, ptr %p_{p_idx}, i64 {idx64}")
        lines.append(f"  {d} = load {et}, ptr {g}, align {_ll_align(k.params[p_idx].elem)}")
    elif op == Op.STORE:
        p_idx, idx_r, val_r = ins.args
        et = _llty(k.params[p_idx].elem)
        g = f"%g{seq[0]}"; seq[0] += 1
        idx64 = f"%ix{seq[0]}"; seq[0] += 1
        lines.append(f"  {idx64} = zext i32 {reg_val[idx_r]} to i64")
        lines.append(f"  {g} = getelementptr inbounds {et}, ptr %p_{p_idx}, i64 {idx64}")
        lines.append(f"  store {et} {reg_val[val_r]}, ptr {g}, align {_ll_align(k.params[p_idx].elem)}")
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
        lines.append(f"  br label %{ret_target}")
    else:
        raise ValueError(f"unsupported CPU IR op: {op}")


def _lower_shfl_kernel(k: Kernel, lines: list[str]) -> None:
    """Lower a kernel containing convergent `Op.SHFL_XOR` via 32-lane warp-staged loops."""
    if any(ins.op == Op.SHFL_XOR for blk in k.blocks[1:] for ins in blk.insts):
        raise ValueError(f"Op.SHFL_XOR in non-entry block is not supported in CPU lowering: {k.name}")

    const_int: dict[int, int] = {}
    tid_regs: set[int] = set()
    for blk in k.blocks:
        for ins in blk.insts:
            if ins.dst is None:
                continue
            if ins.op == Op.CONST:
                const_int[ins.dst] = int(ins.args[0])
            elif ins.op == Op.TID:
                tid_regs.add(ins.dst)

    # Split entry block into convergent stages separated at each SHFL_XOR.
    stages: list[list[Inst]] = [[]]
    for ins in k.blocks[0].insts:
        if ins.op == Op.SHFL_XOR:
            stages.append([ins])
        else:
            stages[-1].append(ins)
    last_stage = len(stages) - 1

    # Track defining stage and cross-stage / shuffle uses to allocate [32 x T] warp slots.
    def_stage: dict[int, int] = {}
    for s, st_insts in enumerate(stages):
        for ins in st_insts:
            if ins.dst is not None and ins.op not in (Op.CONST, Op.TID):
                def_stage[ins.dst] = s
    for blk in k.blocks[1:]:
        for ins in blk.insts:
            if ins.dst is not None and ins.op not in (Op.CONST, Op.TID):
                def_stage[ins.dst] = last_stage

    slotted_regs: set[int] = set()
    loads_in_stage: list[set[int]] = [set() for _ in stages]

    def record_stage_insts(s: int, insts) -> None:
        for ins in insts:
            if ins.op == Op.SHFL_XOR:
                val_r = ins.args[0]
                if val_r in def_stage:
                    slotted_regs.add(val_r)
            for u in _inst_normal_uses(ins):
                if u in def_stage and def_stage[u] < s:
                    slotted_regs.add(u)
                    loads_in_stage[s].add(u)

    for s, st_insts in enumerate(stages):
        record_stage_insts(s, st_insts)
    for blk in k.blocks[1:]:
        record_stage_insts(last_stage, blk.insts)

    seq = [0]
    lines.append("grid.entry:")
    for r in sorted(slotted_regs):
        t = _llty(k.reg_types[r])
        lines.append(f"  %slot_{r} = alloca [32 x {t}], align 16")
    lines.append("  %grid.empty = icmp eq i32 %grid_n, 0")
    lines.append("  %grid.n64 = zext i32 %grid_n to i64")
    lines.append("  br i1 %grid.empty, label %grid.exit, label %warp.hdr")

    lines.append("warp.hdr:")
    lines.append("  %warp.base64 = phi i64 [ 0, %grid.entry ], [ %warp.next64, %warp.latch ]")
    lines.append("  %warp.base = trunc i64 %warp.base64 to i32")
    lines.append("  br label %st0.hdr")

    for s, st_insts in enumerate(stages):
        prev_pred = "warp.hdr" if s == 0 else f"st{s - 1}.latch"
        next_target = f"st{s + 1}.hdr" if s < last_stage else "warp.latch"
        latch_lbl = f"st{s}.latch"

        lines.append(f"st{s}.hdr:")
        lines.append(f"  %st{s}.lane = phi i32 [ 0, %{prev_pred} ], [ %st{s}.lane.next, %{latch_lbl} ]")
        lines.append(f"  %st{s}.lane64 = zext i32 %st{s}.lane to i64")
        lines.append(f"  %st{s}.tid = add i32 %warp.base, %st{s}.lane")

        reg_val: dict[int, str] = {r: str(v) for r, v in const_int.items()}
        for r in tid_regs:
            reg_val[r] = f"%st{s}.tid"
        for r in sorted(loads_in_stage[s]):
            t = _llty(k.reg_types[r])
            p = f"%slp{seq[0]}"; seq[0] += 1
            lines.append(f"  {p} = getelementptr inbounds [32 x {t}], ptr %slot_{r}, i64 0, i64 %st{s}.lane64")
            lines.append(f"  %st{s}.r{r} = load {t}, ptr {p}, align {_ll_align(k.reg_types[r])}")
            reg_val[r] = f"%st{s}.r{r}"
        for ins in st_insts:
            if ins.dst is not None and ins.op not in (Op.CONST, Op.TID):
                reg_val[ins.dst] = f"%r{ins.dst}"
        if s == last_stage:
            for blk in k.blocks[1:]:
                for ins in blk.insts:
                    if ins.dst is not None and ins.op not in (Op.CONST, Op.TID):
                        reg_val[ins.dst] = f"%r{ins.dst}"
            lines.append(f"  br label %bb_{k.blocks[0].label}")
            lines.append(f"bb_{k.blocks[0].label}:")

        for ins in st_insts:
            if ins.op == Op.SHFL_XOR:
                val_r, delta_r = ins.args
                shl = f"%shl{seq[0]}"; seq[0] += 1
                if delta_r in const_int:
                    lines.append(f"  {shl} = xor i32 %st{s}.lane, {const_int[delta_r] & 31}")
                else:
                    d32 = f"%shd{seq[0]}"; seq[0] += 1
                    d5 = f"%shm{seq[0]}"; seq[0] += 1
                    lines.append(f"  {d32} = zext i16 {reg_val[delta_r]} to i32")
                    lines.append(f"  {d5} = and i32 {d32}, 31")
                    lines.append(f"  {shl} = xor i32 %st{s}.lane, {d5}")
                d = f"%r{ins.dst}"
                if val_r in const_int:
                    lines.append(f"  {d} = add i32 0, {const_int[val_r]}")
                elif val_r in tid_regs:
                    lines.append(f"  {d} = add i32 %warp.base, {shl}")
                else:
                    shl64 = f"%shl64_{seq[0]}"; seq[0] += 1
                    shp = f"%shp{seq[0]}"; seq[0] += 1
                    lines.append(f"  {shl64} = zext i32 {shl} to i64")
                    lines.append(f"  {shp} = getelementptr inbounds [32 x i32], ptr %slot_{val_r}, i64 0, i64 {shl64}")
                    lines.append(f"  {d} = load i32, ptr {shp}, align 4")
            else:
                _emit_inst(k, ins, reg_val, latch_lbl, seq, lines)

            if ins.dst is not None and ins.dst in slotted_regs and def_stage.get(ins.dst) == s:
                t = _llty(k.reg_types[ins.dst])
                p = f"%slp{seq[0]}"; seq[0] += 1
                lines.append(f"  {p} = getelementptr inbounds [32 x {t}], ptr %slot_{ins.dst}, i64 0, i64 %st{s}.lane64")
                lines.append(f"  store {t} %r{ins.dst}, ptr {p}, align {_ll_align(k.reg_types[ins.dst])}")

        if s < last_stage:
            lines.append(f"  br label %{latch_lbl}")
        else:
            for blk in k.blocks[1:]:
                lines.append(f"bb_{blk.label}:")
                for ins in blk.insts:
                    _emit_inst(k, ins, reg_val, latch_lbl, seq, lines)

        lines.append(f"{latch_lbl}:")
        lines.append(f"  %st{s}.lane.next = add nuw nsw i32 %st{s}.lane, 1")
        lines.append(f"  %st{s}.more = icmp ult i32 %st{s}.lane.next, 32")
        lines.append(f"  br i1 %st{s}.more, label %st{s}.hdr, label %{next_target}")

    lines.append("warp.latch:")
    lines.append("  %warp.next64 = add nuw i64 %warp.base64, 32")
    lines.append("  %warp.more = icmp ult i64 %warp.next64, %grid.n64")
    lines.append("  br i1 %warp.more, label %warp.hdr, label %grid.exit")
    lines.append("grid.exit:")
    lines.append("  ret void")


def lower_llvm_ir(kernels: tuple[Kernel, ...]) -> str:
    """Lower `IR_for_lower` kernels to clean LLVM 21 IR with explicit outer `tid` / 32-lane warp loops."""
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
        if any(ins.op == Op.SHFL_XOR for blk in k.blocks for ins in blk.insts):
            _lower_shfl_kernel(k, lines)
            lines.append("}")
            lines.append("")
            continue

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

        seq = [0]
        for blk in k.blocks:
            lines.append(f"bb_{blk.label}:")
            for ins in blk.insts:
                _emit_inst(k, ins, reg_val, "grid.latch", seq, lines)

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
