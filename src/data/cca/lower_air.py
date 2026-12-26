"""Standalone Apple Silicon AIR (binary LLVM-14 bitcode + MTLB .metallib) emitter from IR_for_lower.

Zero xcrun/metal CLI dependency. Produces valid Apple Metal 4 / AIR v2.8 `.metallib`
binaries that load and execute directly via `MTLCreateSystemDefaultDevice().newLibraryWithData:`.
"""
from __future__ import annotations

import hashlib
import struct
from typing import NamedTuple

from .ir_for_lower import Access, Kernel, Op, Scalar

_TRIPLE = "air64_v28-apple-macosx26.0.0"
_DATALAYOUT = (
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-"
    "f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-"
    "v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-"
    "v512:512:512-v1024:1024:1024-n8:16:32"
)

_BINOP = {
    Op.ADD: 0, Op.SUB: 1, Op.MUL: 2,
    Op.SHL: 7, Op.LSHR: 8, Op.ASHR: 9, Op.AND: 10, Op.OR: 11, Op.XOR: 12,
}
_ICMP = {Op.ICMP_EQ: 32, Op.ICMP_NE: 33, Op.ICMP_ULT: 36, Op.ICMP_ULE: 37}
_CAST = {Op.TRUNC: 0, Op.ZEXT: 1}
_METAL_TYPE = {
    Scalar.I8:  ("uchar", 1),
    Scalar.I16: ("ushort", 2),
    Scalar.I32: ("uint", 4),
    Scalar.I64: ("ulong", 8),
}


class _Bitstream:
    """Minimal LLVM bitstream writer (VBR, fixed, subblocks, blobs, word backpatch)."""

    def __init__(self):
        self.buf = bytearray()
        self.cur = 0
        self.nbits = 0
        self.widths = [2]
        self.starts: list[tuple[int, int]] = []

    @property
    def bit_pos(self) -> int:
        return len(self.buf) * 8 + self.nbits

    def emit(self, val: int, bits: int) -> None:
        self.cur |= (val & ((1 << bits) - 1)) << self.nbits
        self.nbits += bits
        while self.nbits >= 8:
            self.buf.append(self.cur & 0xFF)
            self.cur >>= 8
            self.nbits -= 8

    def emit_vbr(self, val: int, width: int) -> None:
        thresh = 1 << (width - 1)
        mask = thresh - 1
        while val >= thresh:
            self.emit((val & mask) | thresh, width)
            val >>= width - 1
        self.emit(val, width)

    def align32(self) -> None:
        rem = self.bit_pos & 31
        if rem:
            self.emit(0, 32 - rem)

    def patch_u32(self, bit_off: int, val: int) -> None:
        for i in range(32):
            pos = bit_off + i
            byte_i, bit_i = pos >> 3, pos & 7
            if (val >> i) & 1:
                self.buf[byte_i] |= 1 << bit_i
            else:
                self.buf[byte_i] &= ~(1 << bit_i)

    def emit_code(self, code: int) -> None:
        self.emit(code, self.widths[-1])

    def enter_subblock(self, block_id: int, new_width: int) -> None:
        self.emit_code(1)  # ENTER_SUBBLOCK
        self.emit_vbr(block_id, 8)
        self.emit_vbr(new_width, 4)
        self.align32()
        len_pos = self.bit_pos
        self.emit(0, 32)
        self.starts.append((len_pos, self.bit_pos))
        self.widths.append(new_width)

    def exit_block(self) -> None:
        self.emit_code(0)  # END_BLOCK
        self.align32()
        self.widths.pop()
        len_pos, body_start = self.starts.pop()
        self.patch_u32(len_pos, (self.bit_pos - body_start) >> 5)

    def emit_record(self, code: int, vals: list[int]) -> None:
        self.emit_code(3)  # UNABBREV_RECORD
        self.emit_vbr(code, 6)
        self.emit_vbr(len(vals), 6)
        for v in vals:
            self.emit_vbr(v, 6)

    def emit_str_record(self, code: int, s: str) -> None:
        self.emit_record(code, list(s.encode("ascii")))

    def define_abbrev(self, ops: list[tuple[str, int]]) -> None:
        self.emit_code(2)  # DEFINE_ABBREV
        self.emit_vbr(len(ops), 5)
        for kind, arg in ops:
            match kind:
                case "lit":
                    self.emit(1, 1)
                    self.emit_vbr(arg, 8)
                case "fixed":
                    self.emit(0, 1)
                    self.emit(1, 3)
                    self.emit_vbr(arg, 5)
                case "vbr":
                    self.emit(0, 1)
                    self.emit(2, 3)
                    self.emit_vbr(arg, 5)
                case "blob":
                    self.emit(0, 1)
                    self.emit(5, 3)

    def emit_blob(self, data: bytes) -> None:
        self.emit_vbr(len(data), 6)
        self.align32()
        self.buf.extend(data)
        self.align32()

    def finish(self) -> bytes:
        self.align32()
        return bytes(self.buf)


def _svbr(v: int) -> int:
    return (v << 1) if v >= 0 else ((-v) << 1) | 1


def _enc_align(a: int) -> int:
    return 0 if a <= 0 else (a.bit_length())


# Canonical LLVM-14 type tuple tags: ("void",), ("int", w), ("ptr", elem, sp), ("fn", ret, params)
def _t_void(): return ("void",)
def _t_int(w: int): return ("int", w)
def _t_ptr(e, sp: int = 1): return ("ptr", e, sp)
def _t_fn(r, ps: tuple): return ("fn", r, ps)


class _AIRInst(NamedTuple):
    dst: int | None
    kind: str
    args: tuple


def emit_air_bitcode(kernel: Kernel) -> bytes:
    """Lower one `IR_for_lower` Kernel into Apple Metal AIR LLVM-14 binary bitcode."""
    # Type & constant interning tables.
    types: list[tuple] = []
    ty_map: dict[tuple, int] = {}

    def intern_ty(t: tuple) -> int:
        if t in ty_map:
            return ty_map[t]
        match t[0]:
            case "ptr":
                intern_ty(t[1])
            case "fn":
                intern_ty(t[1])
                for p in t[2]:
                    intern_ty(p)
        tid = len(types)
        types.append(t)
        ty_map[t] = tid
        return tid

    # Kernel signature: device buffer pointers (addrspace 1) + trailing uint32 tid builtin.
    buf_tys = tuple(_t_ptr(_t_int(p.elem.value), 1) for p in kernel.params)
    k_param_tys = buf_tys + (_t_int(32),)
    k_fn_ty = _t_fn(_t_void(), k_param_tys)
    tid_arg_idx = len(kernel.params)

    # Declare only the LLVM/AIR intrinsics actually referenced by this kernel.
    intrinsics: list[tuple[str, tuple]] = []
    intr_map: dict[str, int] = {}

    def use_intr(name: str, ret_ty: tuple, arg_tys: tuple) -> tuple[int, tuple]:
        ft = _t_fn(ret_ty, arg_tys)
        if name not in intr_map:
            intr_map[name] = len(intrinsics)
            intrinsics.append((name, ft))
        return intr_map[name], ft

    # Lower IR_for_lower blocks -> flat AIR instructions (expanding LOAD/STORE into GEP+LOAD/STORE).
    f_consts: list[tuple[int, int]] = []  # (bit_width, signed_val)
    fc_map: dict[tuple[int, int], int] = {}

    def intern_fc(w: int, v: int) -> tuple[str, int]:
        # Mask to unsigned width, then keep signed representation for i1/i8/i16/i32/i64.
        key = (w, v & ((1 << w) - 1))
        if key not in fc_map:
            fc_map[key] = len(f_consts)
            f_consts.append(key)
        return ("const", fc_map[key])

    # Map IR register -> AIR operand: ("arg", i) | ("const", ci) | ("reg", ri)
    reg_op: dict[int, tuple[str, int]] = {}
    next_reg = 0

    def alloc_reg() -> int:
        nonlocal next_reg
        r = next_reg
        next_reg += 1
        return r

    # Pre-assign AIR virtual registers for all non-CONST/non-TID SSA values (needed for forward PHIs).
    for blk in kernel.blocks:
        for ins in blk.insts:
            if ins.dst is None:
                continue
            if ins.op == Op.CONST:
                reg_op[ins.dst] = intern_fc(ins.ty.value, ins.args[0])
            elif ins.op == Op.TID:
                reg_op[ins.dst] = ("arg", tid_arg_idx)
            else:
                reg_op[ins.dst] = ("reg", alloc_reg())

    air_blocks: list[list[_AIRInst]] = []
    for blk in kernel.blocks:
        out: list[_AIRInst] = []
        for ins in blk.insts:
            op = ins.op
            if op in (Op.CONST, Op.TID):
                continue
            dst_r = reg_op[ins.dst][1] if ins.dst is not None else None
            if op in _BINOP:
                out.append(_AIRInst(dst_r, "binop", (_BINOP[op], reg_op[ins.args[0]], reg_op[ins.args[1]])))
            elif op in _ICMP:
                out.append(_AIRInst(dst_r, "icmp", (_ICMP[op], reg_op[ins.args[0]], reg_op[ins.args[1]])))
            elif op in _CAST:
                dt = _t_int(ins.ty.value)
                intern_ty(dt)
                out.append(_AIRInst(dst_r, "cast", (_CAST[op], reg_op[ins.args[0]], dt)))
            elif op == Op.SELECT:
                out.append(_AIRInst(dst_r, "select", (reg_op[ins.args[0]], reg_op[ins.args[1]], reg_op[ins.args[2]])))
            elif op == Op.LOAD:
                p_idx, idx_r = ins.args
                elem_ty = _t_int(kernel.params[p_idx].elem.value)
                align = kernel.params[p_idx].elem.value // 8
                gep_r = alloc_reg()
                out.append(_AIRInst(gep_r, "gep", (elem_ty, ("arg", p_idx), reg_op[idx_r])))
                out.append(_AIRInst(dst_r, "load", (elem_ty, ("reg", gep_r), align)))
            elif op == Op.STORE:
                p_idx, idx_r, val_r = ins.args
                elem_ty = _t_int(kernel.params[p_idx].elem.value)
                align = kernel.params[p_idx].elem.value // 8
                gep_r = alloc_reg()
                out.append(_AIRInst(gep_r, "gep", (elem_ty, ("arg", p_idx), reg_op[idx_r])))
                out.append(_AIRInst(None, "store", (("reg", gep_r), reg_op[val_r], align)))
            elif op == Op.POPCNT:
                w = ins.ty.value
                it = _t_int(w)
                cid, ft = use_intr(f"llvm.ctpop.i{w}", it, (it,))
                out.append(_AIRInst(dst_r, "call", (cid, ft, (reg_op[ins.args[0]],))))
            elif op == Op.CTZ:
                w = ins.ty.value
                it = _t_int(w)
                cid, ft = use_intr(f"llvm.cttz.i{w}", it, (it, _t_int(1)))
                c_true = intern_fc(1, 1)
                out.append(_AIRInst(dst_r, "call", (cid, ft, (reg_op[ins.args[0]], c_true))))
            elif op == Op.SHFL_XOR:
                cid, ft = use_intr("air.simd_shuffle_xor.i32", _t_int(32), (_t_int(32), _t_int(16)))
                out.append(_AIRInst(dst_r, "call", (cid, ft, (reg_op[ins.args[0]], reg_op[ins.args[1]]))))
            elif op == Op.PHI:
                pt = _t_int(ins.ty.value)
                intern_ty(pt)
                inc = tuple((reg_op[v], bb) for v, bb in ins.args)
                out.append(_AIRInst(dst_r, "phi", (pt, inc)))
            elif op == Op.BR:
                out.append(_AIRInst(None, "br", (ins.args[0],)))
            elif op == Op.CONDBR:
                out.append(_AIRInst(None, "condbr", (reg_op[ins.args[0]], ins.args[1], ins.args[2])))
            elif op == Op.RET:
                out.append(_AIRInst(None, "ret", ()))
            else:
                raise ValueError(f"unsupported AIR op: {op}")
        air_blocks.append(out)

    # Functions table: [intrinsics..., kernel].
    kernel_fn_idx = len(intrinsics)
    all_funcs = [(name, ft, True) for name, ft in intrinsics] + [(kernel.name, k_fn_ty, False)]
    for _, ft, _ in all_funcs:
        intern_ty(ft)
    for w, _ in f_consts:
        intern_ty(_t_int(w))
    intern_ty(_t_int(32))
    k_fn_ptr_ty = _t_ptr(k_fn_ty, 0)
    intern_ty(k_fn_ptr_ty)

    # Module-level constants for metadata integers.
    mod_consts: list[int] = []
    mc_map: dict[int, int] = {}

    def intern_mc(val: int) -> int:
        if val not in mc_map:
            mc_map[val] = len(all_funcs) + len(mod_consts)
            mod_consts.append(val)
        return mc_map[val]

    # Build AIR metadata tables.
    md_strs: list[str] = []
    mds_map: dict[str, int] = {}

    def md_str(s: str) -> tuple[str, int]:
        if s not in mds_map:
            mds_map[s] = len(md_strs) + 1  # 1-based metadata ID
            md_strs.append(s)
        return ("str", mds_map[s])

    md_nodes: list[tuple] = []

    def md_val(ty: tuple, vid: int) -> tuple[str, int]:
        idx = len(md_nodes)
        md_nodes.append(("val", ty, vid))
        return ("node", idx)

    def md_i32(n: int) -> tuple[str, int]:
        return md_val(_t_int(32), intern_mc(n))

    def md_tuple(elts: list[tuple[str, int]]) -> tuple[str, int]:
        idx = len(md_nodes)
        md_nodes.append(("tuple", elts))
        return ("node", idx)

    def flag(k: int, s: str, v: int):
        return md_tuple([md_i32(k), md_str(s), md_i32(v)])

    mod_flags = [
        flag(1, "wchar_size", 4),
        flag(7, "frame-pointer", 2),
        flag(7, "air.max_device_buffers", 31),
        flag(7, "air.max_constant_buffers", 31),
        flag(7, "air.max_threadgroup_buffers", 31),
        flag(7, "air.max_textures", 128),
        flag(7, "air.max_read_write_textures", 8),
        flag(7, "air.max_samplers", 16),
    ]
    compile_opts = [
        md_tuple([md_str("air.compile.denorms_disable")]),
        md_tuple([md_str("air.compile.fast_math_disable")]),
        md_tuple([md_str("air.compile.framebuffer_fetch_enable")]),
    ]
    air_ver = [md_tuple([md_i32(2), md_i32(8), md_i32(0)])]
    air_lang = [md_tuple([md_str("Metal"), md_i32(4), md_i32(0), md_i32(0)])]
    empty_md = md_tuple([])

    param_mds = []
    for idx, p in enumerate(kernel.params):
        mname, msz = _METAL_TYPE[p.elem]
        mode = "air.read" if p.access == Access.READ else "air.read_write"
        param_mds.append(md_tuple([
            md_i32(idx), md_str("air.buffer"),
            md_str("air.location_index"), md_i32(idx), md_i32(1),
            md_str(mode), md_str("air.address_space"), md_i32(1),
            md_str("air.arg_type_size"), md_i32(msz),
            md_str("air.arg_type_align_size"), md_i32(msz),
            md_str("air.arg_type_name"), md_str(mname),
            md_str("air.arg_name"), md_str(p.name),
        ]))
    param_mds.append(md_tuple([
        md_i32(tid_arg_idx), md_str("air.thread_position_in_grid"),
        md_str("air.arg_type_name"), md_str("uint"),
        md_str("air.arg_name"), md_str("tid"),
    ]))
    air_kernel = [md_tuple([
        md_val(k_fn_ptr_ty, kernel_fn_idx),
        empty_md,
        md_tuple(param_mds),
        md_tuple([md_str("air.max_work_group_size"), md_i32(kernel.threads)]),
    ])]

    n_mds = len(md_strs)
    res1 = lambda x: x[1] if x[0] == "str" else n_mds + x[1] + 1
    res0 = lambda x: x[1] - 1 if x[0] == "str" else n_mds + x[1]

    named_mds = [
        ("llvm.module.flags", [res0(x) for x in mod_flags]),
        ("air.compile_options", [res0(x) for x in compile_opts]),
        ("air.version", [res0(x) for x in air_ver]),
        ("air.language_version", [res0(x) for x in air_lang]),
        ("air.kernel", [res0(x) for x in air_kernel]),
    ]

    # String table for function names.
    strtab = bytearray()

    def add_str(s: str) -> tuple[int, int]:
        b = s.encode("ascii")
        off = len(strtab)
        strtab.extend(b)
        return off, len(b)

    # Emit LLVM-14 bitstream.
    bs = _Bitstream()
    bs.emit(ord("B"), 8); bs.emit(ord("C"), 8)
    bs.emit(0x0, 4); bs.emit(0xC, 4); bs.emit(0xE, 4); bs.emit(0xD, 4)

    bs.enter_subblock(13, 5)  # IDENTIFICATION_BLOCK
    bs.emit_str_record(1, "LLVM14.0.6")
    bs.emit_record(2, [0])
    bs.exit_block()

    bs.enter_subblock(8, 3)  # MODULE_BLOCK
    bs.emit_record(1, [2])

    bs.enter_subblock(17, 4)  # TYPE_BLOCK_ID_NEW
    bs.emit_record(1, [len(types)])
    for t in types:
        match t[0]:
            case "void": bs.emit_record(2, [])
            case "int":  bs.emit_record(7, [t[1]])
            case "ptr":  bs.emit_record(8, [ty_map[t[1]], t[2]])
            case "fn":   bs.emit_record(21, [0, ty_map[t[1]], *(ty_map[p] for p in t[2])])
    bs.exit_block()

    bs.emit_str_record(2, _TRIPLE)
    bs.emit_str_record(3, _DATALAYOUT)

    for name, ft, is_proto in all_funcs:
        off, ln = add_str(name)
        bs.emit_record(8, [off, ln, ty_map[ft], 0, int(is_proto), 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

    bs.define_abbrev([("lit", 13), ("fixed", 32)])
    bs.emit_code(4)
    vst_patch = bs.bit_pos
    bs.emit(0, 32)

    if mod_consts:
        bs.enter_subblock(11, 4)  # CONSTANTS_BLOCK
        bs.emit_record(1, [ty_map[_t_int(32)]])
        for val in mod_consts:
            if val == 0:
                bs.emit_record(2, [])
            else:
                bs.emit_record(4, [_svbr(val)])
        bs.exit_block()

    bs.enter_subblock(15, 4)  # METADATA_BLOCK
    if n_mds:
        bs.define_abbrev([("lit", 35), ("vbr", 6), ("vbr", 6), ("blob", 0)])
        sz_bs = _Bitstream()
        for s in md_strs:
            sz_bs.emit_vbr(len(s), 6)
        sz_bytes = bytes(sz_bs.buf) + (bytes([sz_bs.cur]) if sz_bs.nbits else b"")
        blob = sz_bytes + b"".join(s.encode("ascii") for s in md_strs)
        bs.emit_code(4)
        bs.emit_vbr(n_mds, 6)
        bs.emit_vbr(len(sz_bytes), 6)
        bs.emit_blob(blob)
    for node in md_nodes:
        if node[0] == "val":
            bs.emit_record(2, [ty_map[node[1]], node[2]])
        else:
            bs.emit_record(3, [res1(x) for x in node[1]])
    for name, ids in named_mds:
        bs.emit_str_record(4, name)
        bs.emit_record(10, ids)
    bs.exit_block()

    # Emit kernel FUNCTION_BLOCK.
    num_mod_vals = len(all_funcs) + len(mod_consts)
    first_fc = num_mod_vals + len(k_param_tys)
    first_inst = first_fc + len(f_consts)

    reg_vid = [-1] * next_reg
    cur_vid = first_inst
    for blk in air_blocks:
        for ins in blk:
            if ins.dst is not None:
                reg_vid[ins.dst] = cur_vid
                cur_vid += 1

    def vid(op: tuple[str, int]) -> int:
        k, i = op
        if k == "arg":   return num_mod_vals + i
        if k == "const": return first_fc + i
        return reg_vid[i]

    bs.align32()
    fn_word_off = bs.bit_pos >> 5
    bs.enter_subblock(12, 4)  # FUNCTION_BLOCK
    bs.emit_record(1, [len(air_blocks)])

    if f_consts:
        bs.enter_subblock(11, 4)
        last_w = -1
        for w, v in f_consts:
            if w != last_w:
                bs.emit_record(1, [ty_map[_t_int(w)]])
                last_w = w
            if v == 0:
                bs.emit_record(2, [])
            else:
                bs.emit_record(4, [_svbr(v)])
        bs.exit_block()

    cur_id = first_inst
    for blk in air_blocks:
        for ins in blk:
            rel = lambda o: cur_id - vid(o)
            match ins.kind:
                case "binop":
                    code, a, c = ins.args
                    bs.emit_record(2, [rel(a), rel(c), code])
                case "cast":
                    code, a, dt = ins.args
                    bs.emit_record(3, [rel(a), ty_map[dt], code])
                case "icmp":
                    code, a, c = ins.args
                    bs.emit_record(28, [rel(a), rel(c), code])
                case "select":
                    cond, t, f = ins.args
                    bs.emit_record(29, [rel(t), rel(f), rel(cond)])
                case "gep":
                    elem_ty, ptr, idx = ins.args
                    bs.emit_record(43, [1, ty_map[elem_ty], rel(ptr), rel(idx)])
                case "load":
                    elem_ty, ptr, align = ins.args
                    bs.emit_record(20, [rel(ptr), ty_map[elem_ty], _enc_align(align), 0])
                case "store":
                    ptr, val, align = ins.args
                    bs.emit_record(44, [rel(ptr), rel(val), _enc_align(align), 0])
                case "call":
                    cid, ft, args = ins.args
                    bs.emit_record(34, [0, 1 << 15, ty_map[ft], cur_id - cid, *(rel(a) for a in args)])
                case "phi":
                    pt, inc = ins.args
                    vals = [ty_map[pt]]
                    for v, bb in inc:
                        vals.append(_svbr(cur_id - vid(v)))
                        vals.append(bb)
                    bs.emit_record(16, vals)
                case "br":
                    bs.emit_record(11, [ins.args[0]])
                case "condbr":
                    cond, t_bb, f_bb = ins.args
                    bs.emit_record(11, [t_bb, f_bb, rel(cond)])
                case "ret":
                    bs.emit_record(10, [])
            if ins.dst is not None:
                cur_id += 1

    bs.enter_subblock(14, 4)  # Function VALUE_SYMTAB_BLOCK
    for idx, pname in enumerate([p.name for p in kernel.params] + ["tid"]):
        bs.emit_record(1, [num_mod_vals + idx, *pname.encode("ascii")])
    bs.exit_block()
    bs.exit_block()  # FUNCTION_BLOCK

    bs.align32()
    bs.patch_u32(vst_patch, bs.bit_pos >> 5)
    bs.enter_subblock(14, 4)  # Module VALUE_SYMTAB_BLOCK
    bs.emit_record(3, [kernel_fn_idx, fn_word_off])
    bs.exit_block()

    bs.exit_block()  # MODULE_BLOCK

    bs.enter_subblock(23, 3)  # STRTAB_BLOCK
    bs.define_abbrev([("lit", 1), ("blob", 0)])
    bs.emit_code(4)
    bs.emit_blob(bytes(strtab))
    bs.exit_block()

    raw = bs.finish()
    padded = (20 + len(raw) + 15) & ~15
    wrap = bytearray(padded)
    struct.pack_into("<5I", wrap, 0, 0x0B17C0DE, 0, 20, len(raw), 0xFFFFFFFF)
    wrap[20:20 + len(raw)] = raw
    return bytes(wrap)


def emit_metallib(kernels: tuple[Kernel, ...]) -> bytes:
    """Emit a complete Apple `MTLB` `.metallib` containing all lowered kernels."""
    ver = struct.pack("<4H", 2, 8, 4, 0)  # AIR 2.8, Metal 4.0
    entries, records, bits = bytearray(), bytearray(), bytearray()

    for k in kernels:
        bc = emit_air_bitcode(k)
        digest = hashlib.sha256(bc).digest()
        name_b = k.name.encode("ascii") + b"\x00"
        body = bytearray()
        body += b"NAME" + struct.pack("<H", len(name_b)) + name_b
        body += b"TYPE" + struct.pack("<HB", 1, 2)
        body += b"HASH" + struct.pack("<H", len(digest)) + digest
        body += b"MDSZ" + struct.pack("<HQ", 8, len(bc))
        body += b"OFFT" + struct.pack("<H3Q", 24, len(records), len(records), len(bits))
        body += b"VERS" + struct.pack("<H", len(ver)) + ver
        body += b"ENDT"
        entries += struct.pack("<I", len(body) + 4) + body
        records += struct.pack("<I", 4) + b"ENDT"
        bits += bc

    public = 88 + 4 + len(entries) + 4
    private = public + len(records)
    code = private + len(records)
    size = code + len(bits)
    header = (
        b"MTLB"
        + struct.pack("<6H", 0x8001, 2, 9, 0x8100, 26, 3)
        + struct.pack("<9Q", size, 88, len(entries), public, len(records), private, len(records), code, len(bits))
        + struct.pack("<I", len(kernels))
    )
    return bytes(header + entries + b"ENDT" + records + records + bits)
