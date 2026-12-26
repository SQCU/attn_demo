"""Shared register-transfer SSA IR (`IR_for_lower`) and CCA3 algebraic kernels.

Designed to lower 1-to-1 with zero rewrites into:
  - Apple Silicon GPU AIR (binary LLVM-14 bitcode + MTLB .metallib)
  - NVIDIA SM90/SM100 SASS (assembly + 128-bit binary instruction words)
  - Native CPU ISA machine code (LLVM 21 IR -> opt/llc -> ARM64/x86_64 .dylib)
"""
from __future__ import annotations

from enum import Enum
import struct
from typing import NamedTuple

import numpy as np


TROPICAL_INF_U64 = 0x3FFF_FFFF_FFFF_FFFF
VOCAB_INF_U64    = 0xFFFF_FFFF_FFFF_FFFF
VOCAB_NO_ID      = 0xFFFF_FFFF
_H1_INIT         = 0x811C9DC5
_H2_INIT         = 0x243F6A88
_H1_PRIME        = 0x01000193
_H2_PRIME        = 0x9E3779B1


def float64_to_ordered_u64(val: float) -> int:
    """Exact 64-bit IEEE-754 binary64 -> order-preserving uint64 bijection (0 truncation).

    For all non-NaN binary64 values a, b: a < b  <=>  float64_to_ordered_u64(a) < float64_to_ordered_u64(b).
    """
    u = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
    if u & 0x8000_0000_0000_0000:
        return u ^ 0xFFFF_FFFF_FFFF_FFFF
    return u ^ 0x8000_0000_0000_0000


def ordered_u64_to_float64(key: int) -> float:
    """Exact inverse of `float64_to_ordered_u64`."""
    u = int(key) & 0xFFFF_FFFF_FFFF_FFFF
    if u & 0x8000_0000_0000_0000:
        raw = u ^ 0x8000_0000_0000_0000
    else:
        raw = u ^ 0xFFFF_FFFF_FFFF_FFFF
    return struct.unpack("<d", struct.pack("<Q", raw))[0]


def vocab_hash64(word: bytes) -> tuple[int, int, int]:
    """Compute `(h1_s, h2, key64)` matching `cca_vocab_probe16` bit-for-bit."""
    h1 = _H1_INIT
    h2 = _H2_INIT
    for bv in word:
        h1 = ((h1 ^ bv) * _H1_PRIME) & 0xFFFF_FFFF
        h2 = ((h2 ^ bv) * _H2_PRIME) & 0xFFFF_FFFF
    h1_s = (h1 ^ len(word)) & 0xFFFF_FFFF
    key64 = (h1_s << 32) | h2
    return h1_s, h2, key64


class VocabTable(NamedTuple):
    """2-choice Cuckoo / bounded-displacement CCV1 probe table with 0 dropped keys."""
    method: int
    vocab_size: int
    max_len: int
    table_size: int
    ht_mask: int
    max_probe: int
    dropped_keys: int
    ht_key: np.ndarray
    ht_cost: np.ndarray
    ht_id: np.ndarray
    scores_f64: np.ndarray


def build_cuckoo_vocab_table(
    ccv1_bytes: bytes,
    *,
    method: int | None = None,
    load_factor_inv: int = 4,
) -> VocabTable:
    """Build a 0-drop 2-choice Cuckoo hash table for `cca_vocab_probe16` over any CCV1 (V <= 65536).

    - `method == 1` (`mingram-last`): stores exact integer edge cost `(1 << 32)` (0 floating-point ties).
    - Methods 2, 3 and 4 (MinGram, clodtok and clodtok with CAPS): stores exact 64-bit IEEE-754 order-preserving key
      `float64_to_ordered_u64(-score)` (smaller uint64 <=> strictly larger binary64 score, 0 truncation).
    """
    from ..header import clodtok

    hdr_method, pieces, scores = clodtok.unpack_ccv1(bytes(ccv1_bytes))
    eff_method = hdr_method if method is None else int(method)
    if eff_method not in (1, 2, 3, 4):
        raise ValueError(f"unsupported CCV1 method {eff_method}")
    v_cnt = len(pieces)
    entries: list[tuple[int, int, int, int, int]] = []  # (key64, h1_s, h2, cost64, tok_id)
    scores_f64 = np.asarray(scores, dtype=np.float64)
    max_len = max(map(len, pieces))
    if max_len > 16:
        raise ValueError(f"cca_vocab_probe16 cannot represent length {max_len}")
    seen_keys: set[int] = set()
    for tok_id, (pw, sc) in enumerate(zip(pieces, scores, strict=True)):
        h1_s, h2, key64 = vocab_hash64(pw)
        if key64 == 0:
            raise ValueError(f"reserved zero hash key for token {tok_id}")
        if key64 in seen_keys:
            raise ValueError(f"64-bit hash collision at token {tok_id}")
        seen_keys.add(key64)
        cost64 = (1 << 32) if eff_method == 1 else float64_to_ordered_u64(-sc)
        entries.append((key64, h1_s, h2, cost64, tok_id))

    min_cap = max(512, v_cnt * max(2, int(load_factor_inv)))
    table_size = 1 << (min_cap - 1).bit_length()
    max_cap = max(table_size, 1 << 20)

    while True:
        ht_mask = table_size - 1
        ht_key = np.zeros(table_size, dtype=np.uint64)
        ht_cost = np.full(table_size, VOCAB_INF_U64, dtype=np.uint64)
        ht_id = np.full(table_size, VOCAB_NO_ID, dtype=np.uint32)
        slot_entry: list[tuple[int, int, int, int, int] | None] = [None] * table_size
        cuckoo_ok = True
        max_kicks = max(64, v_cnt)

        for ent in entries:
            cur = ent
            placed = False
            use_alt = False
            for _ in range(max_kicks):
                sl = (cur[2] if use_alt else cur[1]) & ht_mask
                existing = slot_entry[sl]
                if existing is None:
                    slot_entry[sl] = cur
                    placed = True
                    break
                # Try the alternate slot before evicting when starting at primary.
                if not use_alt:
                    alt = cur[2] & ht_mask
                    if slot_entry[alt] is None:
                        slot_entry[alt] = cur
                        placed = True
                        break
                # Evict occupant and push it to its alternate choice.
                slot_entry[sl] = cur
                cur = existing
                use_alt = (sl == (cur[1] & ht_mask))
            if not placed:
                cuckoo_ok = False
                break

        if cuckoo_ok:
            for sl, item in enumerate(slot_entry):
                if item is not None:
                    ht_key[sl] = item[0]
                    ht_cost[sl] = item[3]
                    ht_id[sl] = item[4]
            break

        if table_size < max_cap:
            table_size <<= 1
            continue

        # Bounded-displacement linear fallback if table_size reached max_cap: still 0 dropped keys!
        ht_key.fill(0)
        ht_cost.fill(VOCAB_INF_U64)
        ht_id.fill(VOCAB_NO_ID)
        for key64, h1_s, _h2, cost64, tok_id in entries:
            sl = h1_s & ht_mask
            while int(ht_key[sl]) != 0:
                sl = (sl + 1) & ht_mask
            ht_key[sl] = key64
            ht_cost[sl] = cost64
            ht_id[sl] = tok_id
        break

    # Verify exact 0-drop invariant using the exact `cca_vocab_probe16` lookup law!
    max_probe = 1
    dropped = 0
    for key64, h1_s, h2, cost64, tok_id in entries:
        sl0 = h1_s & ht_mask
        sl1 = h2 & ht_mask
        if int(ht_key[sl0]) == key64 and int(ht_id[sl0]) == tok_id and int(ht_cost[sl0]) == cost64:
            continue
        if int(ht_key[sl1]) == key64 and int(ht_id[sl1]) == tok_id and int(ht_cost[sl1]) == cost64:
            if max_probe < 2:
                max_probe = 2
            continue
        # Fallback linear chain starting at sl0 + 1
        found = False
        pr = 1
        sl = (sl0 + 1) & ht_mask
        while pr <= ht_mask:
            lk = int(ht_key[sl])
            if lk == key64 and int(ht_id[sl]) == tok_id and int(ht_cost[sl]) == cost64:
                found = True
                if pr + 1 > max_probe:
                    max_probe = pr + 1
                break
            if lk == 0:
                break
            sl = (sl + 1) & ht_mask
            pr += 1
        if not found:
            dropped += 1

    if dropped != 0:
        raise RuntimeError(f"build_cuckoo_vocab_table invariant violated: {dropped} dropped keys")

    return VocabTable(
        method=eff_method,
        vocab_size=v_cnt,
        max_len=max_len,
        table_size=table_size,
        ht_mask=ht_mask,
        max_probe=max_probe,
        dropped_keys=0,
        ht_key=ht_key,
        ht_cost=ht_cost,
        ht_id=ht_id,
        scores_f64=scores_f64,
    )


def tile_from_vocab_edges(
    edge_cost: np.ndarray,
    edge_id: np.ndarray,
    method: int,
) -> list[int]:
    """Exact reference DP over `cca_vocab_probe16` outputs matching CPU `CCAVocab::tile` bit-for-bit.

    - `method == 1` (`mingram-last`): pure exact integer DP minimizing token count with deterministic
      last/longest-piece tie-breaking (0 floating-point ties!).
    - Methods 2, 3 and 4 (MinGram, Land and Land47): exact binary64 score comparison recovered losslessly from the
      64-bit IEEE-754 order-preserving `edge_cost` key (`ordered_u64_to_float64`).
    """
    n = int(edge_id.shape[0])
    if n == 0:
        return []
    if method == 1:
        inf_c = n + 1
        dp_cnt = [inf_c] * (n + 1)
        choice = [0] * (n + 1)
        width = [1] * (n + 1)
        dp_cnt[0] = 0
        for end in range(1, n + 1):
            max_k = min(16, end)
            best_c = inf_c
            best_id = 0
            best_k = 1
            for k in range(1, max_k + 1):
                start = end - k
                tid = int(edge_id[start, k - 1])
                if tid == VOCAB_NO_ID or int(edge_cost[start, k - 1]) == VOCAB_INF_U64:
                    continue
                cand_c = dp_cnt[start] + int(int(edge_cost[start, k - 1]) >> 32)
                if cand_c <= best_c:
                    best_c = cand_c
                    best_id = tid
                    best_k = k
            dp_cnt[end] = best_c
            choice[end] = best_id
            width[end] = best_k
        out: list[int] = []
        pos = n
        while pos > 0:
            out.append(choice[pos])
            pos -= width[pos]
        out.reverse()
        return out

    if method in (2, 3, 4):
        # Each edge is inside a clodtok spelling interval. Atom IDs equal the exact
        # input octets, including markers, so column zero determines digit runs.
        digit_ties = method in (3, 4)
        inf_c = n + 1
        neg_inf = float("-inf")
        dp_cnt = [inf_c] * (n + 1)
        dp_sc = [neg_inf] * (n + 1)
        choice = [0] * n
        width = [1] * n
        dp_cnt[n] = 0
        dp_sc[n] = 0.0
        for i in range(n - 1, -1, -1):
            max_k = min(16, n - i)
            best_c = inf_c
            best_sc = neg_inf
            best_id = 0
            best_k = 1
            numeric = digit_ties
            for k in range(1, max_k + 1):
                numeric = numeric and 48 <= int(edge_id[i + k - 1, 0]) <= 57
                tid = int(edge_id[i, k - 1])
                c_u64 = int(edge_cost[i, k - 1])
                if tid == VOCAB_NO_ID or c_u64 == VOCAB_INF_U64:
                    continue
                cand_c = dp_cnt[i + k] + 1
                if cand_c > best_c:
                    continue
                cand_sc = dp_sc[i + k] + (-ordered_u64_to_float64(c_u64))
                if numeric and cand_c == best_c and cand_sc == best_sc:
                    continue
                if cand_c < best_c or cand_sc >= best_sc:
                    best_c = cand_c
                    best_sc = cand_sc
                    best_id = tid
                    best_k = k
            dp_cnt[i] = best_c
            dp_sc[i] = best_sc
            choice[i] = best_id
            width[i] = best_k
        out = []
        pos = 0
        while pos < n:
            out.append(choice[pos])
            pos += width[pos]
        return out

    raise ValueError(f"unsupported CCV1 method {method}")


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
        for k, (pos, (_, init_r)) in enumerate(zip(phi_pos, init_vals, strict=True)):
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
        zero = b.const(Scalar.I64, 0)
        nonzero = b.emit(Op.ICMP_NE, Scalar.I1, v, zero)
        b.store(1, tid, b.emit(Op.SELECT, Scalar.I64, nonzero, z, zero))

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
    """Parallel CCV1 dictionary edge probe with 0-drop 2-choice Cuckoo + unbounded fallback probing.

    1 thread/byte computes exact 64-bit `edge_cost[i*16 + k-1]` (exact integer `(1 << 32)` for
    `method=1` mingram-last or exact 64-bit IEEE-754 order-preserving `u64` key for `method=2`
    binary64 scores — zero f32/u32 truncation) and `edge_id[i*16 + k-1]` for `k in 1..16`.
    Probes both cuckoo slots `(h1_s & ht_mask)` and `(h2 & ht_mask)` in O(1), then follows any
    open-addressed displacement chain until hit, empty slot `0`, or `ht_mask` (0 dropped keys).
    """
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
    c0_64 = b.const(Scalar.I64, 0)
    c32_64 = b.const(Scalar.I64, 32)
    inf64 = b.const(Scalar.I64, VOCAB_INF_U64)
    no_id = b.const(Scalar.I32, VOCAB_NO_ID)
    p1, p2 = b.const(Scalar.I32, _H1_PRIME), b.const(Scalar.I32, _H2_PRIME)
    h1_0, h2_0 = b.const(Scalar.I32, _H1_INIT), b.const(Scalar.I32, _H2_INIT)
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

            # O(1) 2-choice Cuckoo probe at slot0 = h1_s & ht_mask and slot1 = h2_n & ht_mask.
            slot0 = b.emit(Op.AND, Scalar.I32, h1_s, ht_mask)
            slot1 = b.emit(Op.AND, Scalar.I32, h2_n, ht_mask)
            k0 = b.load(1, slot0)
            k1 = b.load(1, slot1)
            hit0 = b.emit(Op.AND, Scalar.I1, valid, b.emit(Op.ICMP_EQ, Scalar.I1, k0, key64))
            hit1 = b.emit(Op.AND, Scalar.I1, valid, b.emit(Op.ICMP_EQ, Scalar.I1, k1, key64))
            c_after1 = b.emit(Op.SELECT, Scalar.I64, hit1, b.load(2, slot1), inf64)
            i_after1 = b.emit(Op.SELECT, Scalar.I32, hit1, b.load(3, slot1), no_id)
            c_init = b.emit(Op.SELECT, Scalar.I64, hit0, b.load(2, slot0), c_after1)
            i_init = b.emit(Op.SELECT, Scalar.I32, hit0, b.load(3, slot0), i_after1)

            # Fallback linear displacement walk ONLY if valid, not found in Cuckoo, and slot0 != 0.
            found_cuckoo = b.emit(Op.OR, Scalar.I1, hit0, hit1)
            not_found = b.emit(Op.ICMP_EQ, Scalar.I1, b.emit(Op.ZEXT, Scalar.I32, found_cuckoo), c0)
            k0_nz = b.emit(Op.ICMP_NE, Scalar.I1, k0, c0_64)
            need_walk = b.emit(Op.AND, Scalar.I1, b.emit(Op.AND, Scalar.I1, valid, not_found), k0_nz)
            active0 = b.emit(Op.ZEXT, Scalar.I32, need_walk)
            sl_start = b.emit(Op.AND, Scalar.I32, b.emit(Op.ADD, Scalar.I32, slot0, c1), ht_mask)

            def p_step(pst):
                pr, sl, _act, bc, bi = pst
                lk = b.load(1, sl)
                is_hit = b.emit(Op.ICMP_EQ, Scalar.I1, lk, key64)
                is_empty = b.emit(Op.ICMP_EQ, Scalar.I1, lk, c0_64)
                stop = b.emit(Op.OR, Scalar.I1, is_hit, is_empty)
                return (
                    b.emit(Op.ADD, Scalar.I32, pr, c1),
                    b.emit(Op.AND, Scalar.I32, b.emit(Op.ADD, Scalar.I32, sl, c1), ht_mask),
                    b.emit(Op.SELECT, Scalar.I32, stop, c0, c1),
                    b.emit(Op.SELECT, Scalar.I64, is_hit, b.load(2, sl), bc),
                    b.emit(Op.SELECT, Scalar.I32, is_hit, b.load(3, sl), bi),
                )

            _, _, _, best_c, best_id = b.while_loop(
                (
                    (Scalar.I32, c1),
                    (Scalar.I32, sl_start),
                    (Scalar.I32, active0),
                    (Scalar.I64, c_init),
                    (Scalar.I32, i_init),
                ),
                lambda pst: b.emit(
                    Op.AND, Scalar.I1,
                    b.emit(Op.ICMP_NE, Scalar.I1, pst[2], c0),
                    b.emit(Op.ICMP_ULE, Scalar.I1, pst[0], ht_mask),
                ),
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
