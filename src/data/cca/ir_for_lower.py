"""Shared register-transfer SSA IR (`IR_for_lower`) and the nine CCA1 algebraic kernels.

Designed to lower 1-to-1 with zero rewrites into:
  - Apple Silicon GPU AIR (binary LLVM-14 bitcode + MTLB .metallib)
  - NVIDIA SM90/SM100 SASS (assembly + 128-bit binary instruction words)
  - Native CPU ISA machine code (LLVM 21 IR -> opt/llc -> ARM64/x86_64 .dylib)
"""
from __future__ import annotations

from enum import Enum
from typing import NamedTuple


class Scalar(Enum):
    I1  = 1
    I8  = 8
    I16 = 16
    I32 = 32
    I64 = 64


class Access(Enum):
    READ  = "read"
    WRITE = "write"


class Op(Enum):
    CONST    = "const"     # args: (int_val,)
    TID      = "tid"       # args: () -> I32 global lane id
    LOAD     = "load"      # args: (param_idx, index_val)
    STORE    = "store"     # args: (param_idx, index_val, val)
    ADD      = "add"
    SUB      = "sub"
    MUL      = "mul"
    SHL      = "shl"
    LSHR     = "lshr"
    ASHR     = "ashr"
    AND      = "and"
    OR       = "or"
    XOR      = "xor"
    POPCNT   = "popcnt"    # args: (val,) -> same int width
    CTZ      = "ctz"       # args: (val,) -> same int width (undef on 0)
    ICMP_EQ  = "icmp_eq"
    ICMP_NE  = "icmp_ne"
    ICMP_ULT = "icmp_ult"
    ICMP_ULE = "icmp_ule"
    SELECT   = "select"    # args: (cond_i1, t_val, f_val)
    ZEXT     = "zext"      # args: (val,) -> ty
    TRUNC    = "trunc"     # args: (val,) -> ty
    SHFL_XOR = "shfl_xor"  # args: (val_i32, delta_i16) -> I32
    PHI      = "phi"       # args: ((val, bb_idx), ...)
    BR       = "br"        # args: (target_bb,)
    CONDBR   = "condbr"    # args: (cond_i1, true_bb, false_bb)
    RET      = "ret"       # args: ()


class Param(NamedTuple):
    name: str
    elem: Scalar
    access: Access


class Inst(NamedTuple):
    dst: int | None
    op: Op
    ty: Scalar | None
    args: tuple


class Block(NamedTuple):
    label: str
    insts: tuple[Inst, ...]


class Kernel(NamedTuple):
    name: str
    params: tuple[Param, ...]
    blocks: tuple[Block, ...]
    reg_types: tuple[Scalar, ...]
    threads: int = 256


class Builder:
    """Minimal structured SSA builder targeting `IR_for_lower`."""

    def __init__(self, name: str, params: list[tuple[str, Scalar, Access]], threads: int = 256):
        self.name = name
        self.params = tuple(Param(n, t, a) for n, t, a in params)
        self.threads = threads
        self._reg_types: list[Scalar] = []
        self._blocks: list[tuple[str, list[Inst]]] = [("entry", [])]
        self._cur = 0

    def new_block(self, label: str) -> int:
        idx = len(self._blocks)
        self._blocks.append((label, []))
        return idx

    def switch(self, bb: int) -> None:
        self._cur = bb

    @property
    def cur_bb(self) -> int:
        return self._cur

    def emit(self, op: Op, ty: Scalar | None, *args) -> int | None:
        dst = None
        if ty is not None:
            dst = len(self._reg_types)
            self._reg_types.append(ty)
        self._blocks[self._cur][1].append(Inst(dst, op, ty, args))
        return dst

    def const(self, ty: Scalar, val: int) -> int:
        return self.emit(Op.CONST, ty, int(val))

    def tid(self) -> int:
        return self.emit(Op.TID, Scalar.I32)

    def load(self, p_idx: int, idx_reg: int) -> int:
        return self.emit(Op.LOAD, self.params[p_idx].elem, p_idx, idx_reg)

    def store(self, p_idx: int, idx_reg: int, val_reg: int) -> None:
        self.emit(Op.STORE, None, p_idx, idx_reg, val_reg)

    def br(self, target: int) -> None:
        self.emit(Op.BR, None, target)

    def condbr(self, cond: int, t_bb: int, f_bb: int) -> None:
        self.emit(Op.CONDBR, None, cond, t_bb, f_bb)

    def ret(self) -> None:
        self.emit(Op.RET, None)

    def if_then(self, cond: int, body_fn) -> None:
        then_bb = self.new_block(f"then_{len(self._blocks)}")
        done_bb = self.new_block(f"endif_{len(self._blocks)}")
        self.condbr(cond, then_bb, done_bb)
        self.switch(then_bb)
        body_fn()
        self.br(done_bb)
        self.switch(done_bb)

    def while_loop(self, init_vals: tuple[tuple[Scalar, int], ...], cond_fn, body_fn) -> tuple[int, ...]:
        """Structured SSA loop with explicit PHIs; returns final loop-carried values."""
        pre_bb  = self._cur
        hdr_bb  = self.new_block(f"loop_hdr_{len(self._blocks)}")
        body_bb = self.new_block(f"loop_body_{len(self._blocks)}")
        exit_bb = self.new_block(f"loop_exit_{len(self._blocks)}")
        self.br(hdr_bb)

        # Allocate header PHI placeholders (back-edge filled after body).
        self.switch(hdr_bb)
        phi_regs: list[int] = []
        phi_pos: list[int] = []
        for ty, init_r in init_vals:
            phi_pos.append(len(self._blocks[hdr_bb][1]))
            phi_regs.append(self.emit(Op.PHI, ty, (init_r, pre_bb)))
        cond_r = cond_fn(tuple(phi_regs))
        self.condbr(cond_r, body_bb, exit_bb)

        self.switch(body_bb)
        next_vals = body_fn(tuple(phi_regs))
        latch_bb = self._cur
        self.br(hdr_bb)

        # Patch back-edges onto header PHIs.
        hdr_insts = self._blocks[hdr_bb][1]
        for k, (pos, (_, init_r)) in enumerate(zip(phi_pos, init_vals)):
            old = hdr_insts[pos]
            hdr_insts[pos] = Inst(old.dst, Op.PHI, old.ty, ((init_r, pre_bb), (next_vals[k], latch_bb)))

        self.switch(exit_bb)
        return tuple(phi_regs)

    def build(self) -> Kernel:
        return Kernel(
            name=self.name,
            params=self.params,
            blocks=tuple(Block(lbl, tuple(ins)) for lbl, ins in self._blocks),
            reg_types=tuple(self._reg_types),
            threads=self.threads,
        )


# ---------------------------------------------------------------------------
# The Nine CCA1 Algebraic Kernels Written ONCE in `IR_for_lower`
# ---------------------------------------------------------------------------

def _shfl_xor_scan32(b: Builder, val_i32: int, lane_i32: int) -> tuple[int, int]:
    """5-step butterfly SHFL_XOR exclusive prefix scan across 32 lanes -> (offset, warp_total).

    Must execute convergently across all 32 lanes of every active warp/SIMDgroup.
    """
    c0_32 = b.const(Scalar.I32, 0)
    offset = c0_32
    running = val_i32
    for delta in (1, 2, 4, 8, 16):
        other = b.emit(Op.SHFL_XOR, Scalar.I32, running, b.const(Scalar.I16, delta))
        hi = b.emit(
            Op.ICMP_NE, Scalar.I1,
            b.emit(Op.AND, Scalar.I32, lane_i32, b.const(Scalar.I32, delta)),
            c0_32,
        )
        offset = b.emit(Op.ADD, Scalar.I32, offset, b.emit(Op.SELECT, Scalar.I32, hi, other, c0_32))
        running = b.emit(Op.ADD, Scalar.I32, running, other)
    return offset, running

def _k_mask_u8_64() -> Kernel:
    """Pack 64 contiguous bytes into 1 uint64 nonzero bitmask per lane."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_mask_u8_64", [
        ("src", Scalar.I8, R),
        ("dst", Scalar.I64, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    n = b.load(2, b.const(Scalar.I32, 0))
    ok = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)

    def body():
        base = b.emit(Op.SHL, Scalar.I32, tid, b.const(Scalar.I32, 6))
        c0_32 = b.const(Scalar.I32, 0)
        c1_32 = b.const(Scalar.I32, 1)
        c64_32 = b.const(Scalar.I32, 64)
        c0_8 = b.const(Scalar.I8, 0)
        c0_64 = b.const(Scalar.I64, 0)

        def step(vals):
            k, acc = vals
            byte = b.load(0, b.emit(Op.ADD, Scalar.I32, base, k))
            nz = b.emit(Op.ICMP_NE, Scalar.I1, byte, c0_8)
            bit = b.emit(Op.SHL, Scalar.I64, b.emit(Op.ZEXT, Scalar.I64, nz),
                         b.emit(Op.ZEXT, Scalar.I64, k))
            return (b.emit(Op.ADD, Scalar.I32, k, c1_32),
                    b.emit(Op.OR, Scalar.I64, acc, bit))

        _, mask = b.while_loop(
            ((Scalar.I32, c0_32), (Scalar.I64, c0_64)),
            lambda v: b.emit(Op.ICMP_ULT, Scalar.I1, v[0], c64_32),
            step,
        )
        b.store(1, tid, mask)

    b.if_then(ok, body)
    b.ret()
    return b.build()


def _k_mask_u64_64() -> Kernel:
    """Reduce 64 child uint64 mask words into 1 parent uint64 nonzero bitmask per lane."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_mask_u64_64", [
        ("src", Scalar.I64, R),
        ("dst", Scalar.I64, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    n = b.load(2, b.const(Scalar.I32, 0))
    ok = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)

    def body():
        base = b.emit(Op.SHL, Scalar.I32, tid, b.const(Scalar.I32, 6))
        c0_32 = b.const(Scalar.I32, 0)
        c1_32 = b.const(Scalar.I32, 1)
        c64_32 = b.const(Scalar.I32, 64)
        c0_64 = b.const(Scalar.I64, 0)

        def step(vals):
            k, acc = vals
            w = b.load(0, b.emit(Op.ADD, Scalar.I32, base, k))
            nz = b.emit(Op.ICMP_NE, Scalar.I1, w, c0_64)
            bit = b.emit(Op.SHL, Scalar.I64, b.emit(Op.ZEXT, Scalar.I64, nz),
                         b.emit(Op.ZEXT, Scalar.I64, k))
            return (b.emit(Op.ADD, Scalar.I32, k, c1_32),
                    b.emit(Op.OR, Scalar.I64, acc, bit))

        _, mask = b.while_loop(
            ((Scalar.I32, c0_32), (Scalar.I64, c0_64)),
            lambda v: b.emit(Op.ICMP_ULT, Scalar.I1, v[0], c64_32),
            step,
        )
        b.store(1, tid, mask)

    b.if_then(ok, body)
    b.ret()
    return b.build()


def _k_popcnt_u64() -> Kernel:
    """Per-word hardware POPCNT over uint64 support words -> uint32 counts."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_popcnt_u64", [
        ("masks", Scalar.I64, R),
        ("counts", Scalar.I32, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    n = b.load(2, b.const(Scalar.I32, 0))
    ok = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)

    def body():
        w = b.load(0, tid)
        c = b.emit(Op.TRUNC, Scalar.I32, b.emit(Op.POPCNT, Scalar.I64, w))
        b.store(1, tid, c)

    b.if_then(ok, body)
    b.ret()
    return b.build()


def _k_zigzag_encode() -> Kernel:
    """Branchless nonzero signed zigzag: ((v << 1) ^ (v >> 63)) - 1."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_zigzag_encode", [
        ("src", Scalar.I64, R),
        ("dst", Scalar.I64, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    n = b.load(2, b.const(Scalar.I32, 0))
    ok = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)

    def body():
        v = b.load(0, tid)
        shl1 = b.emit(Op.SHL, Scalar.I64, v, b.const(Scalar.I64, 1))
        sign = b.emit(Op.ASHR, Scalar.I64, v, b.const(Scalar.I64, 63))
        z = b.emit(Op.SUB, Scalar.I64, b.emit(Op.XOR, Scalar.I64, shl1, sign),
                   b.const(Scalar.I64, 1))
        b.store(1, tid, z)

    b.if_then(ok, body)
    b.ret()
    return b.build()


def _k_zigzag_decode() -> Kernel:
    """Branchless nonzero signed zigzag inverse: z = u + 1; (z >> 1) ^ (0 - (z & 1))."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_zigzag_decode", [
        ("src", Scalar.I64, R),
        ("dst", Scalar.I64, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    n = b.load(2, b.const(Scalar.I32, 0))
    ok = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)

    def body():
        u = b.load(0, tid)
        z = b.emit(Op.ADD, Scalar.I64, u, b.const(Scalar.I64, 1))
        half = b.emit(Op.LSHR, Scalar.I64, z, b.const(Scalar.I64, 1))
        lsb = b.emit(Op.AND, Scalar.I64, z, b.const(Scalar.I64, 1))
        neg = b.emit(Op.SUB, Scalar.I64, b.const(Scalar.I64, 0), lsb)
        v = b.emit(Op.XOR, Scalar.I64, half, neg)
        b.store(1, tid, v)

    b.if_then(ok, body)
    b.ret()
    return b.build()


def _k_expand_level() -> Kernel:
    """Parallel bit-vector pyramid expansion: scatter base + (ctz(bits) << shift) via exclusive offsets."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_expand_level", [
        ("masks", Scalar.I64, R),
        ("bases", Scalar.I64, R),
        ("offsets", Scalar.I32, R),
        ("shift", Scalar.I32, R),
        ("out_bases", Scalar.I64, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    c0_32 = b.const(Scalar.I32, 0)
    n = b.load(5, c0_32)
    ok = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)

    def body():
        bits0 = b.load(0, tid)
        base  = b.load(1, tid)
        off0  = b.load(2, tid)
        sh    = b.emit(Op.ZEXT, Scalar.I64, b.load(3, c0_32))
        c0_64 = b.const(Scalar.I64, 0)
        c1_64 = b.const(Scalar.I64, 1)
        c1_32 = b.const(Scalar.I32, 1)

        def step(vals):
            bits, pos = vals
            tz = b.emit(Op.CTZ, Scalar.I64, bits)
            site = b.emit(Op.ADD, Scalar.I64, base, b.emit(Op.SHL, Scalar.I64, tz, sh))
            b.store(4, pos, site)
            cleared = b.emit(Op.AND, Scalar.I64, bits, b.emit(Op.SUB, Scalar.I64, bits, c1_64))
            return cleared, b.emit(Op.ADD, Scalar.I32, pos, c1_32)

        b.while_loop(
            ((Scalar.I64, bits0), (Scalar.I32, off0)),
            lambda v: b.emit(Op.ICMP_NE, Scalar.I1, v[0], c0_64),
            step,
        )

    b.if_then(ok, body)
    b.ret()
    return b.build()


def _k_popcnt_scan32() -> Kernel:
    """Fused hardware POPCNT(uint64) + 32-lane SHFL_XOR exclusive prefix scan -> (local_offs, group_sums)."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_popcnt_scan32", [
        ("masks", Scalar.I64, R),
        ("local_offs", Scalar.I32, W),
        ("group_sums", Scalar.I32, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    c0_32 = b.const(Scalar.I32, 0)
    n = b.load(3, c0_32)
    in_bounds = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)
    safe_tid = b.emit(Op.SELECT, Scalar.I32, in_bounds, tid, c0_32)
    w = b.load(0, safe_tid)
    c_raw = b.emit(Op.TRUNC, Scalar.I32, b.emit(Op.POPCNT, Scalar.I64, w))
    c = b.emit(Op.SELECT, Scalar.I32, in_bounds, c_raw, c0_32)
    lane = b.emit(Op.AND, Scalar.I32, tid, b.const(Scalar.I32, 31))
    offset, total = _shfl_xor_scan32(b, c, lane)

    b.if_then(in_bounds, lambda: b.store(1, tid, offset))
    is_lane0 = b.emit(Op.ICMP_EQ, Scalar.I1, lane, c0_32)
    emit_sum = b.emit(Op.AND, Scalar.I1, is_lane0, in_bounds)
    b.if_then(emit_sum, lambda: b.store(2, b.emit(Op.LSHR, Scalar.I32, tid, b.const(Scalar.I32, 5)), total))
    b.ret()
    return b.build()


def _k_scan32_u32() -> Kernel:
    """Convergent 32-lane SHFL_XOR exclusive prefix scan over uint32 -> (local_offs, group_sums)."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_scan32_u32", [
        ("src", Scalar.I32, R),
        ("local_offs", Scalar.I32, W),
        ("group_sums", Scalar.I32, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    c0_32 = b.const(Scalar.I32, 0)
    n = b.load(3, c0_32)
    in_bounds = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)
    safe_tid = b.emit(Op.SELECT, Scalar.I32, in_bounds, tid, c0_32)
    v_raw = b.load(0, safe_tid)
    v = b.emit(Op.SELECT, Scalar.I32, in_bounds, v_raw, c0_32)
    lane = b.emit(Op.AND, Scalar.I32, tid, b.const(Scalar.I32, 31))
    offset, total = _shfl_xor_scan32(b, v, lane)

    b.if_then(in_bounds, lambda: b.store(1, tid, offset))
    is_lane0 = b.emit(Op.ICMP_EQ, Scalar.I1, lane, c0_32)
    emit_sum = b.emit(Op.AND, Scalar.I1, is_lane0, in_bounds)
    b.if_then(emit_sum, lambda: b.store(2, b.emit(Op.LSHR, Scalar.I32, tid, b.const(Scalar.I32, 5)), total))
    b.ret()
    return b.build()


def _k_add_group_offs() -> Kernel:
    """Propagate 32-lane group prefix offsets: out_offs[tid] = local_offs[tid] + group_offs[tid >> 5]."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_add_group_offs", [
        ("local_offs", Scalar.I32, R),
        ("group_offs", Scalar.I32, R),
        ("out_offs", Scalar.I32, W),
        ("count", Scalar.I32, R),
    ])
    tid = b.tid()
    c0_32 = b.const(Scalar.I32, 0)
    n = b.load(3, c0_32)
    ok = b.emit(Op.ICMP_ULT, Scalar.I1, tid, n)

    def body():
        lo = b.load(0, tid)
        go = b.load(1, b.emit(Op.LSHR, Scalar.I32, tid, b.const(Scalar.I32, 5)))
        b.store(2, tid, b.emit(Op.ADD, Scalar.I32, lo, go))

    b.if_then(ok, body)
    b.ret()
    return b.build()


def _k_tropical_matmul16() -> Kernel:
    """Batch 16x16 tropical (min, +) matrix multiply: C[b,u,v] = min_w (A[b,u,w] + B[b,w,v]).

    Uses `while_loop` over w = 0..15 so register pressure stays <= 45 on SM90/AIR.
    Costs are packed uint64 (count << 32 | penalty32) with INF = 0x3FFFFFFFFFFFFFFF.
    """
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_tropical_matmul16", [
        ("mat_a", Scalar.I64, R),
        ("mat_b", Scalar.I64, R),
        ("mat_c", Scalar.I64, W),
        ("total_elems", Scalar.I32, R),  # batch * 256
    ])
    tid = b.tid()
    c0, c1, c4, c8, c15, c16 = (b.const(Scalar.I32, x) for x in (0, 1, 4, 8, 15, 16))
    inf64 = b.const(Scalar.I64, 0x3FFF_FFFF_FFFF_FFFF)
    n = b.load(3, c0)

    def body():
        batch_base = b.emit(Op.SHL, Scalar.I32, b.emit(Op.LSHR, Scalar.I32, tid, c8), c8)
        u = b.emit(Op.AND, Scalar.I32, b.emit(Op.LSHR, Scalar.I32, tid, c4), c15)
        v = b.emit(Op.AND, Scalar.I32, tid, c15)
        row_a = b.emit(Op.ADD, Scalar.I32, batch_base, b.emit(Op.SHL, Scalar.I32, u, c4))

        def step(st):
            w, acc = st
            va = b.load(0, b.emit(Op.ADD, Scalar.I32, row_a, w))
            vb = b.load(1, b.emit(Op.ADD, Scalar.I32, batch_base,
                                  b.emit(Op.ADD, Scalar.I32, b.emit(Op.SHL, Scalar.I32, w, c4), v)))
            s = b.emit(Op.ADD, Scalar.I64, va, vb)
            acc_n = b.emit(Op.SELECT, Scalar.I64, b.emit(Op.ICMP_ULT, Scalar.I1, s, acc), s, acc)
            return (b.emit(Op.ADD, Scalar.I32, w, c1), acc_n)

        _, acc_final = b.while_loop(
            ((Scalar.I32, c0), (Scalar.I64, inf64)),
            lambda st: b.emit(Op.ICMP_ULT, Scalar.I1, st[0], c16),
            step,
        )
        b.store(2, tid, acc_final)

    b.if_then(b.emit(Op.ICMP_ULT, Scalar.I1, tid, n), body)
    b.ret()
    return b.build()


def _k_vocab_probe16() -> Kernel:
    """Parallel CCV1 dictionary edge probe: 1 thread/byte computes packed tropical edge
    costs edge_cost[i*16 + k-1] and token IDs edge_id[i*16 + k-1] for k in 1..16."""
    R, W = Access.READ, Access.WRITE
    b = Builder("cca_vocab_probe16", [
        ("src", Scalar.I8, R),
        ("ht_key", Scalar.I64, R),
        ("ht_cost", Scalar.I64, R),
        ("ht_id", Scalar.I32, R),
        ("edge_cost", Scalar.I64, W),
        ("edge_id", Scalar.I32, W),
        ("params", Scalar.I32, R),  # [0]=n_bytes, [1]=ht_mask, [2]=max_len
    ])
    tid = b.tid()
    c0, c1, c2, c4, c16 = (b.const(Scalar.I32, x) for x in (0, 1, 2, 4, 16))
    c32_64 = b.const(Scalar.I64, 32)
    inf64 = b.const(Scalar.I64, 0x3FFF_FFFF_FFFF_FFFF)
    p1, p2 = b.const(Scalar.I32, 0x01000193), b.const(Scalar.I32, 0x9E3779B1)
    h1_0, h2_0 = b.const(Scalar.I32, 0x811C9DC5), b.const(Scalar.I32, 0x243F6A88)
    n = b.load(6, c0)

    def body():
        ht_mask = b.load(6, c1)
        max_len = b.load(6, c2)
        out_base = b.emit(Op.SHL, Scalar.I32, tid, c4)

        def k_step(kst):
            k_idx, h1, h2 = kst
            ck = b.emit(Op.ADD, Scalar.I32, k_idx, c1)
            pos = b.emit(Op.ADD, Scalar.I32, tid, k_idx)
            valid_pos = b.emit(Op.ICMP_ULT, Scalar.I1, pos, n)
            valid = b.emit(Op.AND, Scalar.I1, valid_pos, b.emit(Op.ICMP_ULE, Scalar.I1, ck, max_len))
            safe_pos = b.emit(Op.SELECT, Scalar.I32, valid_pos, pos, c0)
            byte_v = b.emit(Op.ZEXT, Scalar.I32, b.load(0, safe_pos))
            h1_n = b.emit(Op.MUL, Scalar.I32, b.emit(Op.XOR, Scalar.I32, h1, byte_v), p1)
            h2_n = b.emit(Op.MUL, Scalar.I32, b.emit(Op.XOR, Scalar.I32, h2, byte_v), p2)
            h1_s = b.emit(Op.XOR, Scalar.I32, h1_n, ck)
            key64 = b.emit(Op.OR, Scalar.I64,
                           b.emit(Op.SHL, Scalar.I64, b.emit(Op.ZEXT, Scalar.I64, h1_s), c32_64),
                           b.emit(Op.ZEXT, Scalar.I64, h2_n))
            slot0 = b.emit(Op.AND, Scalar.I32, h1_s, ht_mask)

            def p_step(pst):
                pr, sl, bc, bi = pst
                hit = b.emit(Op.AND, Scalar.I1, valid, b.emit(Op.ICMP_EQ, Scalar.I1, b.load(1, sl), key64))
                return (
                    b.emit(Op.ADD, Scalar.I32, pr, c1),
                    b.emit(Op.AND, Scalar.I32, b.emit(Op.ADD, Scalar.I32, sl, c1), ht_mask),
                    b.emit(Op.SELECT, Scalar.I64, hit, b.load(2, sl), bc),
                    b.emit(Op.SELECT, Scalar.I32, hit, b.load(3, sl), bi),
                )

            _, _, best_c, best_id = b.while_loop(
                ((Scalar.I32, c0), (Scalar.I32, slot0), (Scalar.I64, inf64), (Scalar.I32, c0)),
                lambda pst: b.emit(Op.ICMP_ULT, Scalar.I1, pst[0], c4),
                p_step,
            )
            o_idx = b.emit(Op.ADD, Scalar.I32, out_base, k_idx)
            b.store(4, o_idx, best_c)
            b.store(5, o_idx, best_id)
            return (ck, h1_n, h2_n)

        b.while_loop(
            ((Scalar.I32, c0), (Scalar.I32, h1_0), (Scalar.I32, h2_0)),
            lambda kst: b.emit(Op.ICMP_ULT, Scalar.I1, kst[0], c16),
            k_step,
        )

    b.if_then(b.emit(Op.ICMP_ULT, Scalar.I1, tid, n), body)
    b.ret()
    return b.build()


def cca_kernels() -> tuple[Kernel, ...]:
    """Return all eleven canonical CCA1 kernels in `IR_for_lower`."""
    return (
        _k_mask_u8_64(),
        _k_mask_u64_64(),
        _k_popcnt_u64(),
        _k_zigzag_encode(),
        _k_zigzag_decode(),
        _k_expand_level(),
        _k_popcnt_scan32(),
        _k_scan32_u32(),
        _k_add_group_offs(),
        _k_tropical_matmul16(),
        _k_vocab_probe16(),
    )
