"""Standalone NVIDIA SM90/SM100 SASS lowerer directly from `IR_for_lower`.

Lowers the shared SSA IR to explicit register-allocated SM90/SM100 SASS instructions
with 128-bit `(lo64, hi64)` binary encoding (including `ctrl` stall/yield/barrier bits)
and readable SASS disassembly.
"""
from __future__ import annotations

from typing import NamedTuple

from .ir_for_lower import Kernel, Op, Scalar

RZ = 255
PT = 7

# SM90/SM100 instruction family major opcodes (low 12 bits of lo64).
_OPC = {
    "S2R":       0x919,
    "MOV":       0x202,
    "IMAD":      0x224,
    "IADD3":     0x210,
    "LOP3":      0x212,
    "PLOP3":     0x81C,
    "SHF":       0x219,
    "POPC":      0x309,
    "BREV":      0x308,
    "FLO":       0x300,
    "ISETP":     0x20C,
    "SEL":       0x207,
    "LDG":       0x381,
    "STG":       0x386,
    "SHFL":      0x389,
    "BRA":       0x947,
    "EXIT":      0x94D,
}

# LOP3 truth-table immediates for (A, B, C=0): A=0xF0, B=0xCC.
_LOP3_AND = 0xC0
_LOP3_OR  = 0xFC
_LOP3_XOR = 0x3C


class SASSInst(NamedTuple):
    text: str
    lo: int
    hi: int


class SASSKernel(NamedTuple):
    name: str
    num_regs: int
    num_preds: int
    insts: tuple[SASSInst, ...]

    def asm(self) -> str:
        lines = [f"// .kernel {self.name} (R={self.num_regs}, P={self.num_preds})"]
        for pc, ins in enumerate(self.insts):
            lines.append(f"  /*{pc * 16:04x}*/ {ins.text:<48s} /* 0x{ins.hi:016x}_{ins.lo:016x} */")
        return "\n".join(lines)


def _encode_ctrl(stall: int = 1, yield_: bool = True, wr_bar: int = 7,
                 rd_bar: int = 7, wait_mask: int = 0) -> int:
    bits = (stall & 0xF) | ((0 if yield_ else 1) << 4) | ((wr_bar & 7) << 5) | ((rd_bar & 7) << 8) | ((wait_mask & 0x3F) << 11)
    return bits << 41


def _pack_inst(op: str, dst: int = RZ, s0: int = RZ, s1: int = RZ, s2: int = RZ,
               imm: int = 0, pred: int = PT, neg: bool = False, **ctrl_kw) -> tuple[int, int]:
    opc = _OPC[op]
    guard = ((1 if neg else 0) << 3) | (pred & 7)
    lo = (opc & 0xFFF) | (guard << 12) | ((dst & 0xFF) << 16) | ((s0 & 0xFF) << 24) | ((imm & 0xFFFFFFFF) << 32)
    hi = (s1 & 0xFF) | ((s2 & 0xFF) << 8) | _encode_ctrl(**ctrl_kw)
    return lo & 0xFFFFFFFFFFFFFFFF, hi & 0xFFFFFFFFFFFFFFFF


def lower_sass(kernel: Kernel) -> SASSKernel:
    """Lower one `IR_for_lower` Kernel into SM90/SM100 SASS instructions + 128-bit words."""
    # Linear-scan register assignment: I64 -> aligned even pair (R_lo, R_lo+1); I1 -> P0..P6; else R.
    next_r = 0
    next_p = 0
    reg_map: dict[int, int] = {}

    def alloc_r(wide: bool = False) -> int:
        nonlocal next_r
        if wide and (next_r & 1):
            next_r += 1
        r = next_r
        next_r += 2 if wide else 1
        return r

    def alloc_p() -> int:
        nonlocal next_p
        p = next_p % 7
        next_p += 1
        return p

    # Reserve parameter base pointer pairs in constant bank c[0x0][0x160 + 8*i] -> loaded into R pairs.
    param_regs = [alloc_r(wide=True) for _ in kernel.params]
    for rid, ty in enumerate(kernel.reg_types):
        reg_map[rid] = alloc_p() if ty == Scalar.I1 else alloc_r(wide=(ty == Scalar.I64))

    out: list[SASSInst] = []
    block_pc: dict[int, int] = {}
    branch_patches: list[tuple[int, int, str, int, bool]] = []

    def emit(text: str, op: str, **kw) -> None:
        lo, hi = _pack_inst(op, **kw)
        out.append(SASSInst(text, lo, hi))

    # Prologue: materialize kernel parameter 64-bit device pointers from constant bank.
    for i, p in enumerate(kernel.params):
        r = param_regs[i]
        off = 0x160 + i * 8
        emit(f"MOV R{r}, c[0x0][0x{off:x}] ; // {p.name}.lo", "MOV", dst=r, imm=off)
        emit(f"MOV R{r + 1}, c[0x0][0x{off + 4:x}] ; // {p.name}.hi", "MOV", dst=r + 1, imm=off + 4)

    # Pre-collect PHI copies per (pred_bb -> target_bb) edge.
    edge_copies: dict[tuple[int, int], list[tuple[int, int, Scalar]]] = {}
    for bb_idx, blk in enumerate(kernel.blocks):
        for ins in blk.insts:
            if ins.op == Op.PHI:
                for src_r, pred_bb in ins.args:
                    edge_copies.setdefault((pred_bb, bb_idx), []).append((ins.dst, src_r, ins.ty))

    def emit_edge_copies(from_bb: int, to_bb: int) -> None:
        for dst_ir, src_ir, ty in edge_copies.get((from_bb, to_bb), ()):
            d, s = reg_map[dst_ir], reg_map[src_ir]
            if ty == Scalar.I64:
                emit(f"MOV R{d}, R{s}", "MOV", dst=d, s0=s)
                emit(f"MOV R{d + 1}, R{s + 1}", "MOV", dst=d + 1, s0=s + 1)
            else:
                emit(f"MOV R{d}, R{s}", "MOV", dst=d, s0=s)

    for bb_idx, blk in enumerate(kernel.blocks):
        block_pc[bb_idx] = len(out)
        for ins in blk.insts:
            op = ins.op
            if op == Op.PHI:
                continue
            d = reg_map[ins.dst] if ins.dst is not None else RZ
            match op:
                case Op.CONST:
                    v = ins.args[0] & ((1 << ins.ty.value) - 1)
                    if ins.ty == Scalar.I64:
                        emit(f"MOV R{d}, 0x{v & 0xFFFFFFFF:x}", "MOV", dst=d, imm=v & 0xFFFFFFFF)
                        emit(f"MOV R{d + 1}, 0x{v >> 32:x}", "MOV", dst=d + 1, imm=v >> 32)
                    else:
                        emit(f"MOV R{d}, 0x{v:x}", "MOV", dst=d, imm=v)
                case Op.TID:
                    t_cta = alloc_r()
                    t_ntid = alloc_r()
                    emit(f"S2R R{d}, SR_TID.X", "S2R", dst=d, imm=0, wr_bar=0)
                    emit(f"S2R R{t_cta}, SR_CTAID.X", "S2R", dst=t_cta, imm=1, wr_bar=0)
                    emit(f"MOV R{t_ntid}, c[0x0][0x0] ; // NTID.X", "MOV", dst=t_ntid, imm=0)
                    emit(f"IMAD R{d}, R{t_cta}, R{t_ntid}, R{d}", "IMAD", dst=d, s0=t_cta, s1=t_ntid, s2=d, wait_mask=1)
                case Op.LOAD:
                    p_idx, idx_ir = ins.args
                    elem = kernel.params[p_idx].elem
                    ebytes = elem.value // 8
                    base_r, idx_r = param_regs[p_idx], reg_map[idx_ir]
                    addr = alloc_r(wide=True)
                    emit(f"IMAD.WIDE.U32 R{addr}, R{idx_r}, {ebytes}, R{base_r}", "IMAD",
                         dst=addr, s0=idx_r, s1=base_r, imm=ebytes)
                    sfx = {8: ".U8", 16: ".U16", 32: "", 64: ".64"}[elem.value]
                    emit(f"LDG.E{sfx} R{d}, [R{addr}.64]", "LDG", dst=d, s0=addr, wr_bar=1, stall=4)
                case Op.STORE:
                    p_idx, idx_ir, val_ir = ins.args
                    elem = kernel.params[p_idx].elem
                    ebytes = elem.value // 8
                    base_r, idx_r, val_r = param_regs[p_idx], reg_map[idx_ir], reg_map[val_ir]
                    addr = alloc_r(wide=True)
                    emit(f"IMAD.WIDE.U32 R{addr}, R{idx_r}, {ebytes}, R{base_r}", "IMAD",
                         dst=addr, s0=idx_r, s1=base_r, imm=ebytes)
                    sfx = {8: ".U8", 16: ".U16", 32: "", 64: ".64"}[elem.value]
                    emit(f"STG.E{sfx} [R{addr}.64], R{val_r}", "STG", s0=addr, s1=val_r, wait_mask=2)
                case Op.ADD | Op.SUB:
                    a, c = reg_map[ins.args[0]], reg_map[ins.args[1]]
                    neg_s = "-" if op == Op.SUB else ""
                    if ins.ty == Scalar.I64:
                        emit(f"IADD3 R{d}, P6, R{a}, {neg_s}R{c}, RZ", "IADD3", dst=d, s0=a, s1=c, wait_mask=2)
                        emit(f"IADD3.X R{d + 1}, R{a + 1}, {neg_s}R{c + 1}, RZ, P6, !PT", "IADD3",
                             dst=d + 1, s0=a + 1, s1=c + 1)
                    else:
                        emit(f"IADD3 R{d}, R{a}, {neg_s}R{c}, RZ", "IADD3", dst=d, s0=a, s1=c, wait_mask=2)
                case Op.MUL:
                    a, c = reg_map[ins.args[0]], reg_map[ins.args[1]]
                    emit(f"IMAD R{d}, R{a}, R{c}, RZ", "IMAD", dst=d, s0=a, s1=c)
                case Op.AND | Op.OR | Op.XOR:
                    a, c = reg_map[ins.args[0]], reg_map[ins.args[1]]
                    if ins.ty == Scalar.I1:
                        plut = {Op.AND: 0x80, Op.OR: 0xA8, Op.XOR: 0x28}[op]
                        emit(f"PLOP3.LUT P{d}, PT, P{a}, P{c}, PT, 0x{plut:x}, 0x0",
                             "PLOP3", dst=d, s0=a, s1=c, imm=plut)
                    else:
                        lut = {Op.AND: _LOP3_AND, Op.OR: _LOP3_OR, Op.XOR: _LOP3_XOR}[op]
                        emit(f"LOP3.LUT R{d}, R{a}, R{c}, RZ, 0x{lut:x}", "LOP3", dst=d, s0=a, s1=c, imm=lut)
                        if ins.ty == Scalar.I64:
                            emit(f"LOP3.LUT R{d + 1}, R{a + 1}, R{c + 1}, RZ, 0x{lut:x}",
                                 "LOP3", dst=d + 1, s0=a + 1, s1=c + 1, imm=lut)
                case Op.SHL | Op.LSHR | Op.ASHR:
                    a, c = reg_map[ins.args[0]], reg_map[ins.args[1]]
                    mode = {Op.SHL: "L.W", Op.LSHR: "R.U32", Op.ASHR: "R.S32"}[op]
                    if ins.ty == Scalar.I64:
                        if op == Op.SHL:
                            emit(f"SHF.L.W.U64 R{d + 1}, R{a}, R{c}, R{a + 1}", "SHF", dst=d + 1, s0=a, s1=c, s2=a + 1)
                            emit(f"SHF.L.W.U32 R{d}, RZ, R{c}, R{a}", "SHF", dst=d, s0=RZ, s1=c, s2=a)
                        else:
                            s_mode = "R.S64" if op == Op.ASHR else "R.U64"
                            emit(f"SHF.{s_mode} R{d}, R{a}, R{c}, R{a + 1}", "SHF", dst=d, s0=a, s1=c, s2=a + 1)
                            emit(f"SHF.{mode} R{d + 1}, R{a + 1}, R{c}, RZ", "SHF", dst=d + 1, s0=a + 1, s1=c)
                    else:
                        emit(f"SHF.{mode} R{d}, R{a}, R{c}, RZ", "SHF", dst=d, s0=a, s1=c)
                case Op.POPCNT:
                    a = reg_map[ins.args[0]]
                    if ins.ty == Scalar.I64:
                        t_hi = alloc_r()
                        emit(f"POPC R{d}, R{a}", "POPC", dst=d, s0=a, wait_mask=2)
                        emit(f"POPC R{t_hi}, R{a + 1}", "POPC", dst=t_hi, s0=a + 1)
                        emit(f"IADD3 R{d}, R{d}, R{t_hi}, RZ", "IADD3", dst=d, s0=d, s1=t_hi)
                        emit(f"MOV R{d + 1}, RZ", "MOV", dst=d + 1, s0=RZ)
                    else:
                        emit(f"POPC R{d}, R{a}", "POPC", dst=d, s0=a)
                case Op.CTZ:
                    # SM90/100 CTZ64 = BREV + FLO.U32 on lo/hi halves with predicated select.
                    a = reg_map[ins.args[0]]
                    br_lo, br_hi, tz_hi = alloc_r(), alloc_r(), alloc_r()
                    p_z = alloc_p()
                    emit(f"BREV R{br_lo}, R{a}", "BREV", dst=br_lo, s0=a)
                    emit(f"FLO.U32.SH R{d}, R{br_lo}", "FLO", dst=d, s0=br_lo)
                    emit(f"ISETP.EQ.AND P{p_z}, PT, R{a}, RZ, PT", "ISETP", dst=p_z, s0=a, s1=RZ)
                    emit(f"BREV R{br_hi}, R{a + 1}", "BREV", dst=br_hi, s0=a + 1)
                    emit(f"FLO.U32.SH R{tz_hi}, R{br_hi}", "FLO", dst=tz_hi, s0=br_hi)
                    emit(f"IADD3 R{tz_hi}, R{tz_hi}, 32, RZ", "IADD3", dst=tz_hi, s0=tz_hi, imm=32)
                    emit(f"SEL R{d}, R{tz_hi}, R{d}, P{p_z}", "SEL", dst=d, s0=tz_hi, s1=d, pred=p_z)
                    emit(f"MOV R{d + 1}, RZ", "MOV", dst=d + 1, s0=RZ)
                case Op.ICMP_EQ | Op.ICMP_NE | Op.ICMP_ULT | Op.ICMP_ULE:
                    a, c = reg_map[ins.args[0]], reg_map[ins.args[1]]
                    cmp_s = {Op.ICMP_EQ: "EQ", Op.ICMP_NE: "NE", Op.ICMP_ULT: "LT.U32", Op.ICMP_ULE: "LE.U32"}[op]
                    if kernel.reg_types[ins.args[0]] == Scalar.I64:
                        if op in (Op.ICMP_ULT, Op.ICMP_ULE):
                            p_lo = alloc_p()
                            emit(f"ISETP.{cmp_s}.AND P{p_lo}, PT, R{a}, R{c}, PT", "ISETP", dst=p_lo, s0=a, s1=c, wait_mask=2)
                            emit(f"ISETP.EQ.AND P{p_lo}, PT, R{a + 1}, R{c + 1}, P{p_lo}", "ISETP", dst=p_lo, s0=a + 1, s1=c + 1, pred=p_lo)
                            emit(f"ISETP.LT.U32.OR P{d}, PT, R{a + 1}, R{c + 1}, P{p_lo}", "ISETP", dst=d, s0=a + 1, s1=c + 1, pred=p_lo)
                        else:
                            comb = "OR" if op == Op.ICMP_NE else "AND"
                            emit(f"ISETP.{cmp_s}.AND P{d}, PT, R{a}, R{c}, PT", "ISETP", dst=d, s0=a, s1=c, wait_mask=2)
                            emit(f"ISETP.{cmp_s}.{comb} P{d}, PT, R{a + 1}, R{c + 1}, P{d}",
                                 "ISETP", dst=d, s0=a + 1, s1=c + 1, pred=d)
                    else:
                        emit(f"ISETP.{cmp_s}.AND P{d}, PT, R{a}, R{c}, PT", "ISETP", dst=d, s0=a, s1=c, wait_mask=2)
                case Op.SELECT:
                    pr, t, f = reg_map[ins.args[0]], reg_map[ins.args[1]], reg_map[ins.args[2]]
                    emit(f"SEL R{d}, R{t}, R{f}, P{pr}", "SEL", dst=d, s0=t, s1=f, pred=pr)
                    if ins.ty == Scalar.I64:
                        emit(f"SEL R{d + 1}, R{t + 1}, R{f + 1}, P{pr}", "SEL", dst=d + 1, s0=t + 1, s1=f + 1, pred=pr)
                case Op.ZEXT:
                    src_ir = ins.args[0]
                    s = reg_map[src_ir]
                    if kernel.reg_types[src_ir] == Scalar.I1:
                        emit(f"SEL R{d}, 1, RZ, P{s}", "SEL", dst=d, imm=1, s1=RZ, pred=s)
                    else:
                        emit(f"MOV R{d}, R{s}", "MOV", dst=d, s0=s)
                    if ins.ty == Scalar.I64:
                        emit(f"MOV R{d + 1}, RZ", "MOV", dst=d + 1, s0=RZ)
                case Op.TRUNC:
                    s = reg_map[ins.args[0]]
                    emit(f"MOV R{d}, R{s}", "MOV", dst=d, s0=s)
                case Op.SHFL_XOR:
                    a, delta = reg_map[ins.args[0]], reg_map[ins.args[1]]
                    emit(f"SHFL.BFLY PT, R{d}, R{a}, R{delta}, 0x1f", "SHFL", dst=d, s0=a, s1=delta, imm=0x1F)
                case Op.BR:
                    tgt = ins.args[0]
                    emit_edge_copies(bb_idx, tgt)
                    branch_patches.append((len(out), tgt, f"BRA {kernel.blocks[tgt].label}", PT, False))
                    emit(f"BRA {kernel.blocks[tgt].label}", "BRA")
                case Op.CONDBR:
                    cond_p, t_bb, f_bb = reg_map[ins.args[0]], ins.args[1], ins.args[2]
                    emit_edge_copies(bb_idx, t_bb)
                    branch_patches.append((len(out), t_bb, f"@P{cond_p} BRA {kernel.blocks[t_bb].label}", cond_p, False))
                    emit(f"@P{cond_p} BRA {kernel.blocks[t_bb].label}", "BRA", pred=cond_p)
                    emit_edge_copies(bb_idx, f_bb)
                    branch_patches.append((len(out), f_bb, f"BRA {kernel.blocks[f_bb].label}", PT, False))
                    emit(f"BRA {kernel.blocks[f_bb].label}", "BRA")
                case Op.RET:
                    emit("EXIT", "EXIT", stall=1, yield_=False)

    # Backpatch relative byte offsets on BRA instructions.
    for pc, tgt_bb, text, pr, neg in branch_patches:
        rel_bytes = (block_pc[tgt_bb] - (pc + 1)) * 16
        lo, hi = _pack_inst("BRA", imm=rel_bytes & 0xFFFFFFFF, pred=pr, neg=neg)
        out[pc] = SASSInst(f"{text} /* -> 0x{block_pc[tgt_bb] * 16:04x} */", lo, hi)

    return SASSKernel(kernel.name, next_r, min(next_p, 7), tuple(out))
