"""Fused whole-slab View & Associative-Scan DAG for ccctok (CCA3/CC01) and parametric clodtok (CCV1).

All memory is pre-pinned once at engine boot into one unified Apple Silicon Arena
plus one shared IOSurface aliased zero-copy across AGX (MTLBuffer) and ANE
(_ANEIOSurfaceObject). Every operand is an offsetted View(offset, shape, strides,
dtype) over Arena — zero C/C++, zero numpy, zero dataclasses.
"""
from __future__ import annotations
from array import array
import ctypes, os, struct, sys, tempfile, time
from pathlib import Path
from typing import NamedTuple
import torch

from src.data.ccctok import (
    CCAForest, FieldView, SPAN_ENCLOSURE, SPAN_STREAM, SPAN_VALUES,
    _sc_before, detokenize as cca3_detokenize, detokenize_outer_bytes as cca3_detokenize_outer_bytes,
    encode_cc01_field, read_cc01_field, tokenize_spans as cca3_tokenize_spans,
    ycocg_forward_view, ycocg_inverse_view,
)

_DTYPE_MAP = {"u8": (torch.uint8, 1), "u16": (torch.uint16, 2), "i16": (torch.int16, 2), "i32": (torch.int32, 4), "i64": (torch.int64, 8), "f16": (torch.float16, 2)}

Arena = NamedTuple("Arena", [("byte_size", int), ("mtl_buf", int), ("cpu_ptr", int), ("slab_u8", torch.Tensor), ("ane_in_surf", int), ("ane_out_surf", int), ("ane_in_mtl", int), ("ane_out_mtl", int), ("ane_in_obj", int), ("ane_out_obj", int)])
Load = NamedTuple("Load", [("view", "View")])
Map = NamedTuple("Map", [("fn", str), ("args", tuple)])
AssocScan = NamedTuple("AssocScan", [("monoid", str), ("arg", object), ("axis", int), ("reverse", bool)])
FoldDyadic = NamedTuple("FoldDyadic", [("levels", tuple), ("fn", str), ("arg", object)])
ANEConv1x1 = NamedTuple("ANEConv1x1", [("arg", object), ("weights_name", str)])
Scatter = NamedTuple("Scatter", [("value", object), ("mask", object), ("offsets", object), ("dst", "View")])
EncodedBatch = NamedTuple("EncodedBatch", [("ccc_wire", torch.Tensor), ("stream_bounds", torch.Tensor), ("spans", torch.Tensor), ("ids_u16", torch.Tensor), ("scopes_u16", torch.Tensor), ("id_bounds", torch.Tensor), ("ane_planes", int), ("gpu_commits", int), ("elapsed_s", float)])


class View(NamedTuple):
    offset: int; shape: tuple[int, ...]; strides: tuple[int, ...]; dtype: str

    def reshape(self, shape: tuple[int, ...], strides: tuple[int, ...]) -> View:
        return self._replace(shape=shape, strides=strides)

    def slice(self, start: int, size: int, axis: int = 0) -> View:
        return self._replace(offset=self.offset + start * self.strides[axis], shape=self.shape[:axis] + (size,) + self.shape[axis + 1:])

    def shift(self, k: int, axis: int = 0) -> View:
        return self.slice(max(0, k), max(0, self.shape[axis] - abs(k)), axis)

    def tensor(self, arena: Arena) -> torch.Tensor:
        tdt, esz = _DTYPE_MAP[self.dtype]
        tb = max((s - 1) * st for s, st in zip(self.shape, self.strides) if s > 0) + esz if all(self.shape) else 0
        return torch.as_strided(arena.slab_u8[self.offset:self.offset + max(esz, tb)].view(tdt), size=self.shape, stride=tuple(st // esz for st in self.strides))


TileView = View


def tensor_bytes(t: torch.Tensor) -> bytes:
    c = t.contiguous().view(torch.uint8)
    return ctypes.string_at(c.data_ptr(), c.numel()) if c.numel() else b""


class VocabTables(NamedTuple):
    method: int; vocab_size: int; max_len: int; atom_order: int
    b1_bloom: torch.Tensor; pair_tab: torch.Tensor; piece_meta: torch.Tensor
    piece_deltas: torch.Tensor; id_offsets: torch.Tensor; all_bytes: torch.Tensor
    match_bytes: torch.Tensor; pad_words: torch.Tensor; pad_masks: torch.Tensor
    words: tuple[bytes, ...]

    @property
    def size(self) -> int:
        return self.vocab_size

    def tile(self, data) -> bytes:
        raw = bytes(data)
        if not raw:
            return b""
        ids_t, _, _ = default_engine().encode_spans_viterbi(torch.frombuffer(bytearray(raw), dtype=torch.uint8), torch.tensor([(0, len(raw), 6, 0)], dtype=torch.int32), torch.zeros(len(raw), dtype=torch.uint16), self, rounds=1)
        return tensor_bytes(ids_t)


class ActionWindow:
    __slots__ = ("_ids", "_sc", "prompt_ids", "raw_bytes", "_cur")

    def __init__(self, ids_u16: bytes, scopes_u16: bytes, prompt_ids: int, raw_bytes: int) -> None:
        self._ids, self._sc = array("H"), array("H")
        self._ids.frombytes(ids_u16); self._sc.frombytes(scopes_u16)
        self.prompt_ids, self.raw_bytes, self._cur = int(prompt_ids), int(raw_bytes), 0

    @property
    def pairs(self) -> int:
        return max(0, len(self._ids) - 1)

    def copy_into(self, xm, ym, sm, mm) -> None:
        n = len(xm); lo = self._cur; hi = lo + n
        xm[:] = self._ids[lo:hi]; ym[:] = self._ids[lo + 1:hi + 1]; sm[:] = self._sc[lo:hi]
        p = self.prompt_ids
        if p <= lo + 1:
            mm[:] = array("f", [1.0]) * n
        elif p >= hi + 1:
            mm[:] = array("f", [0.0]) * n
        else:
            z = p - (lo + 1); mm[:z] = array("f", [0.0]) * z; mm[z:] = array("f", [1.0]) * (n - z)
        self._cur = hi


def build_tokenizer_dag(raw_in: View, wire_io: View, ids_out: View, scopes_out: View, engrams_out: View):
    pay_v = AssocScan("M_SUBBLOCK", Load(raw_in), 0, False)
    bgra = Map("palette_gather", (AssocScan("M_LZW_EPOCH", pay_v, 0, False),))
    ycocg = Map("lift_ycocg_r", (Map("temporal_delta", (AssocScan("M_DISPOSAL", bgra, 0, False),)),))
    zz = Map("zigzag_nonzero_255varint", (FoldDyadic(("dt", "ds"), "clipped_s_haar", ycocg),))
    pyr = FoldDyadic((64,), "bitpack_u64_stage_shell", zz)
    enc_len = Map("cc01_stage_len", (pyr, zz))
    wire_w = Scatter(Map("pack_cc01_stage", (pyr, zz)), Map("nz", (enc_len,)), AssocScan("M_ADD_U32", enc_len, 0, False), wire_io)
    t_suf = AssocScan("M_TROPICAL_PARAMETRIC", Map("pack_tropical", (wire_w, ANEConv1x1(wire_w, "ccv1_conv16x16"))), 0, True)
    keep = Map("hits_zero", (AssocScan("M_STEP", Map("argmin_step", (t_suf,)), 0, False),))
    toff = AssocScan("M_ADD_U32", keep, 0, False)
    return (Scatter(Map("best_id", (t_suf,)), keep, toff, ids_out), Scatter(Map("pre_scope_u16", (pyr,)), keep, toff, scopes_out),
            Scatter(Map("splitmix64_24head", (Load(ids_out), Load(scopes_out))), keep, toff, engrams_out))


def splitmix64_tensor(x: torch.Tensor) -> torch.Tensor:
    u = x + (-7046029254386353131)
    u = (u ^ ((u >> 30) & 0x3FFFFFFFF)) * (-4658895280553007687)
    u = (u ^ ((u >> 27) & 0x1FFFFFFFFF)) * (-7723592293110705685)
    return u ^ ((u >> 31) & 0x1FFFFFFFF)


def engram_keys_view(ids_u16: torch.Tensor, scopes_u16: torch.Tensor, num_buckets: int = 131072) -> tuple[torch.Tensor, torch.Tensor]:
    n = ids_u16.numel()
    if n == 0:
        return torch.zeros((0, 24), dtype=torch.int64), torch.zeros((0, 24), dtype=torch.int32)
    dev = ids_u16.device
    x0, s0 = ids_u16.view(torch.int16).to(torch.int64) & 0xFFFF, scopes_u16.view(torch.int16).to(torch.int64) & 0xFFFF
    x1 = torch.cat((torch.tensor([0x10001], dtype=torch.int64, device=dev), x0[:-1]))
    x2 = torch.cat((torch.tensor([0x10002, 0x10001][:min(2, n)], dtype=torch.int64, device=dev), x0[:-2])) if n >= 2 else torch.full_like(x0, 0x10002)
    x3 = torch.cat((torch.tensor([0x10003, 0x10002, 0x10001][:min(3, n)], dtype=torch.int64, device=dev), x0[:-3])) if n >= 3 else torch.tensor([0x10003, 0x10003][:n], dtype=torch.int64, device=dev)
    s1 = torch.cat((torch.tensor([0x20001], dtype=torch.int64, device=dev), s0[:-1]))
    s2 = torch.cat((torch.tensor([0x20002, 0x20001][:min(2, n)], dtype=torch.int64, device=dev), s0[:-2])) if n >= 2 else torch.full_like(s0, 0x20002)
    ord_s = torch.argsort(s0, stable=True); ss, xs = s0[ord_s], x0[ord_s]
    e1_s = torch.where(torch.cat((torch.zeros(1, dtype=torch.bool, device=dev), ss[1:] == ss[:-1])), torch.cat((xs[:1], xs[:-1])), torch.full_like(xs, 0x30001))
    e2_s = torch.where(torch.cat((torch.zeros(2, dtype=torch.bool, device=dev)[:min(2, n)], ss[2:] == ss[:-2])) if n >= 2 else torch.zeros(n, dtype=torch.bool, device=dev), torch.cat((xs[:2], xs[:-2])) if n >= 2 else xs, torch.full_like(xs, 0x30002))
    e1, e2 = torch.empty_like(x0), torch.empty_like(x0); e1[ord_s] = e1_s; e2[ord_s] = e2_s
    s2_k, s3_k, s4_k = splitmix64_tensor((x1 << 20) | x0), splitmix64_tensor((x2 << 40) | (x1 << 20) | x0), splitmix64_tensor((x3 << 48) ^ (x2 << 32) ^ (x1 << 16) ^ x0)
    e2_k, e3_k, e4_k, ep_k = splitmix64_tensor((s0 << 20) | e1), splitmix64_tensor((s0 << 40) | (e2 << 20) | e1), splitmix64_tensor((s2 << 40) ^ (s1 << 20) ^ (s0 << 4) ^ e1), splitmix64_tensor((s1 << 32) | (s0 << 16) | e1)
    m3_k, m4_k, ms_k, m5_k = splitmix64_tensor((s0 << 40) | (x1 << 20) | x0), splitmix64_tensor((s0 << 48) ^ (x2 << 32) ^ (x1 << 16) ^ x0), splitmix64_tensor((s2 << 48) ^ (s1 << 32) ^ (s0 << 16) ^ x0), splitmix64_tensor((s1 << 48) ^ (s0 << 32) ^ (e1 << 16) ^ x0)
    salts = torch.arange(1, 25, dtype=torch.int64, device=dev) * (-7046029254386353131)
    base = torch.stack((s2_k, s2_k, s2_k, s2_k, s3_k, s3_k, s3_k, s3_k, s4_k, s4_k, s4_k, s4_k, e2_k, e2_k, e3_k, e3_k, e4_k, e4_k, ep_k, ep_k, m3_k, m4_k, ms_k, m5_k), dim=-1)
    keys64 = splitmix64_tensor(base ^ salts); nb = int(num_buckets)
    if nb <= 0:
        b32 = torch.zeros_like(keys64, dtype=torch.int32)
    elif (nb & (nb - 1)) == 0:
        b32 = (keys64 & (nb - 1)).to(torch.int32)
    else:
        b32 = (((((keys64 >> 1) & 0x7FFFFFFFFFFFFFFF) % nb) * 2 + (keys64 & 1)) % nb).to(torch.int32)
    return keys64, b32


def _is_text_u8_enc(forest: CCAForest, enc_idx: int) -> bool:
    if not (0 <= enc_idx < len(forest.enclosures)):
        return False
    e = forest.enclosures[enc_idx]
    return ((e.val_spec & 7) == 4) and not (e.val_spec & 0x28) and (e.meta_hi - e.meta_lo >= 4) and (forest.wire[e.meta_lo:e.meta_lo + 4] in (b"TEXT", b"CHAT"))


def detokenize_ids_view(ids_u16: torch.Tensor, vocab: VocabTables, *, use_mps: bool = False) -> torch.Tensor:
    n = ids_u16.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.uint8)
    if use_mps and torch.backends.mps.is_available() and vocab.max_len <= 64:
        dev = torch.device("mps"); pw, pm = vocab.pad_words.to(dev), vocab.pad_masks.to(dev)
        parts = [pw[idx][pm[idx]] for i in range(0, n, 16_777_216) for idx in (ids_u16[i:i + 16_777_216].view(torch.int16).to(dev, torch.int64) & 0xFFFF,)]
        return (parts[0] if len(parts) == 1 else torch.cat(parts)).cpu()
    ids = ids_u16.view(torch.int16).to(dtype=torch.int64) & 0xFFFF
    starts = vocab.id_offsets[ids].to(torch.int64); lens = vocab.id_offsets[ids + 1].to(torch.int64) - starts; out_starts = torch.cumsum(lens, dim=0) - lens
    tot = int((out_starts[-1] + lens[-1]).item())
    return vocab.all_bytes[torch.arange(tot, dtype=torch.int64) + torch.repeat_interleave(starts - out_starts, lens)] if tot else torch.empty(0, dtype=torch.uint8)


def _pack_tail4(w: bytes) -> int:
    v = 0
    for k in range(2, min(len(w), 6)):
        v |= w[k] << (8 * (k - 2))
    return v if v < (1 << 31) else v - (1 << 32)


def pack_ccv1_tables(ccv1_bytes: bytes) -> VocabTables:
    magic, method, count = struct.unpack_from("<4sBI", ccv1_bytes, 0)
    if magic != b"CCV1" or method not in (0, 1, 2, 3, 4) or not (256 <= count <= 65536):
        raise ValueError("invalid CCV1 dictionary header")
    pos, raw_words, raw_bits = 9, [], []
    for _ in range(count):
        wlen, bits = struct.unpack_from("<IQ", ccv1_bytes, pos); pos += 12
        raw_words.append(ccv1_bytes[pos:pos + wlen]); raw_bits.append(bits if bits < (1 << 63) else bits - (1 << 64)); pos += wlen
    bits_t = torch.tensor(raw_bits, dtype=torch.int64)
    exps = ((bits_t >> 52) & 0x7FF).clamp_min(1); shifts = (int(exps.max().item()) - exps).clamp(0, 63)
    mant = (bits_t & ((1 << 52) - 1)) | ((((bits_t >> 52) & 0x7FF) != 0).to(torch.int64) << 52)
    weights = torch.where(shifts >= 63, torch.zeros_like(mant), (mant << 9) >> shifts)
    s_list = torch.where(bits_t < 0, -weights, weights).tolist(); step64 = 1 << 48
    deltas = torch.tensor([step64] * 256 + [step64 - (0 if method == 1 else (s_list[i] - sum(s_list[b] for b in raw_words[i])) >> 30) for i in range(256, count)], dtype=torch.int64)
    id_lens = torch.tensor([len(w) for w in raw_words], dtype=torch.int32)
    id_offs = torch.zeros(count + 1, dtype=torch.int32); id_offs[1:] = torch.cumsum(id_lens, dim=0)
    match_words = [w[::-1] for w in raw_words] if method == 1 else raw_words
    all_b = torch.frombuffer(bytearray(b"".join(raw_words)), dtype=torch.uint8).clone()
    match_b = torch.frombuffer(bytearray(b"".join(match_words)), dtype=torch.uint8).clone() if method == 1 else all_b
    comp_ids, bloom_l, pair_ml = torch.arange(256, count, dtype=torch.int32), [0] * 256, [0] * 65536
    if comp_ids.numel() and method > 0:
        for i in range(256, count):
            mw = match_words[i]; b0, b1 = mw[0], mw[1]; bloom_l[b0] |= 1 << (b1 & 31); pk = (b0 << 8) | b1
            if len(mw) > pair_ml[pk]:
                pair_ml[pk] = min(65535, len(mw))
        pairs = torch.tensor([(match_words[i][0] << 8) | match_words[i][1] for i in range(256, count)], dtype=torch.int64)
        order = torch.argsort(pairs, stable=True); sorted_id = comp_ids[order]; s_ids = sorted_id.tolist()
        id_ln = torch.tensor([i | (len(match_words[i]) << 16) for i in s_ids], dtype=torch.int32)
        ord_rank = torch.tensor([128 + len(raw_words[i]) if (method >= 3 and all(48 <= c <= 57 for c in raw_words[i])) else 128 - len(raw_words[i]) for i in s_ids], dtype=torch.int32)
        pmeta = torch.stack((id_ln, ord_rank, torch.tensor([_pack_tail4(match_words[i]) for i in s_ids], dtype=torch.int32), id_offs[sorted_id.to(torch.int64)]), dim=-1).contiguous()
        cnts = torch.bincount(pairs[order], minlength=65536).to(torch.int32); starts = torch.cumsum(cnts, dim=0) - cnts
        pair_tab = torch.stack((starts, (cnts & 0xFFFF) | (torch.tensor(pair_ml, dtype=torch.int32) << 16)), dim=-1).contiguous()
    else:
        pmeta, pair_tab = torch.zeros((0, 4), dtype=torch.int32), torch.zeros((65536, 2), dtype=torch.int32)
    ml = max(1, int(id_lens.max().item()))
    if ml <= 64:
        pw, pm = torch.zeros((count, ml), dtype=torch.uint8), torch.zeros((count, ml), dtype=torch.bool)
        for i, w in enumerate(raw_words):
            if w:
                pw[i, :len(w)] = torch.frombuffer(bytearray(w), dtype=torch.uint8); pm[i, :len(w)] = True
    else:
        pw, pm = torch.empty((0, 0), dtype=torch.uint8), torch.empty((0, 0), dtype=torch.bool)
    return VocabTables(method, count, ml, 127, torch.tensor([v if v < (1 << 31) else v - (1 << 32) for v in bloom_l], dtype=torch.int32), pair_tab, pmeta, deltas, id_offs, all_b, match_b, pw, pm, tuple(raw_words))


class _MTLSize(ctypes.Structure):
    _fields_ = [("w", ctypes.c_ulong), ("h", ctypes.c_ulong), ("d", ctypes.c_ulong)]


class _BlockDesc(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ulong), ("size", ctypes.c_ulong)]


class _ObjCGlobalBlock(ctypes.Structure):
    _fields_ = [("isa", ctypes.c_void_p), ("flags", ctypes.c_int), ("reserved", ctypes.c_int), ("invoke", ctypes.c_void_p), ("descriptor", ctypes.POINTER(_BlockDesc))]


_OFF_RAW, _OFF_PAY, _OFF_META, _OFF_EQ, _OFF_SCR = 0x000000000, 0x008000000, 0x010000000, 0x014000000, 0x015000000
_OFF_PIX, _OFF_WORK, _OFF_EPOOL, _OFF_LLGRID, _OFF_DPOOL = 0x019000000, 0x031000000, 0x051000000, 0x131000000, 0x141000000
_OFF_PYR, _OFF_DIRTY, _OFF_TOUT, _OFF_TPOOL, _OFF_WIRE = 0x221000000, 0x231000000, 0x233000000, 0x235000000, 0x24D000000
_OFF_WSCOPE, _OFF_SPANS, _OFF_SQUEUE, _OFF_DP_PK, _OFF_DP_CS = 0x27D000000, 0x2DD000000, 0x2E5000000, 0x2ED000000, 0x32D000000
_OFF_IDS, _OFF_SCOPES, _OFF_VMETA, _OFF_VPOOL, _ARENA_BYTES = 0x34D000000, 0x36D000000, 0x38D000000, 0x38E000000, 0x390000000
_M_STREAMS, _M_COUNTS, _M_FT, _M_TTAB, _M_ATAB = _OFF_META, _OFF_META + 0x0100000, _OFF_META + 0x0300000, _OFF_META + 0x0700000, _OFF_META + 0x0F00000
_M_STAB, _M_WDOFF, _M_SMETA, _M_AMETA, _M_IBOUNDS = _OFF_META + 0x1300000, _OFF_META + 0x1B00000, _OFF_META + 0x2300000, _OFF_META + 0x2400000, _OFF_META + 0x2800000
_M_KR, _M_KA, _M_IND, _M_P0, _M_P1 = _OFF_META + 0x2900000, _OFF_META + 0x2A00000, _OFF_META + 0x2C00000, _OFF_META + 0x2C10000, _OFF_META + 0x2C14000


class AppleTileEngine:
    def __init__(self, metallib_path: Path) -> None:
        self._objc, self._metal = ctypes.CDLL("/usr/lib/libobjc.A.dylib"), ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        self._sys, self._cf = ctypes.CDLL("/usr/lib/libSystem.B.dylib"), ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        self._ios = ctypes.CDLL("/System/Library/Frameworks/IOSurface.framework/IOSurface")
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        self._cf.CFRetain.argtypes, self._ane_lib = [ctypes.c_void_p], None
        try:
            self._ane_lib = ctypes.CDLL("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine")
        except OSError:
            pass
        self._objc.objc_getClass.argtypes, self._objc.objc_getClass.restype = [ctypes.c_char_p], ctypes.c_void_p
        self._objc.sel_registerName.argtypes, self._objc.sel_registerName.restype = [ctypes.c_char_p], ctypes.c_void_p
        self._msg_addr = ctypes.cast(self._objc.objc_msgSend, ctypes.c_void_p).value
        self._metal.MTLCreateSystemDefaultDevice.argtypes, self._metal.MTLCreateSystemDefaultDevice.restype = [], ctypes.c_void_p
        self.device, self._sels, self._fns = self._metal.MTLCreateSystemDefaultDevice(), {}, {}
        self.queue = self._call(ctypes.c_void_p, self.device, b"newCommandQueue")
        self.queue_b = self._call(ctypes.c_void_p, self.device, b"newCommandQueue")
        self.shared_ev = self._call(ctypes.c_void_p, self.device, b"newSharedEvent"); self._cf.CFRetain(self.shared_ev); self._ev_counter = 0
        raw_lib = metallib_path.read_bytes(); self._lib_buf = (ctypes.c_char * len(raw_lib)).from_buffer_copy(raw_lib)
        self._sys.dispatch_data_create.argtypes, self._sys.dispatch_data_create.restype = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_void_p
        ddata, err = self._sys.dispatch_data_create(ctypes.addressof(self._lib_buf), len(raw_lib), None, None), ctypes.c_void_p(0)
        self.library = self._call(ctypes.c_void_p, self.device, b"newLibraryWithData:error:", (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), ddata, ctypes.byref(err))
        if not self.library:
            raise RuntimeError(f"Failed to load AIR metallib: {self._ns_err(err)}")
        self.pipelines: dict[str, int] = {}
        for name in ("round_reset", "gif_scan", "scan_counts", "lzw_deframe", "lzw_decode", "canvas_roll", "haar_fold", "pack_stage_cca3", "stream_layout", "pack_streams", "clodtok_viterbi", "scan_spans", "clodtok_emit"):
            fn, perr = self._call(ctypes.c_void_p, self.library, b"newFunctionWithName:", (ctypes.c_void_p,), self._ns_str(name)), ctypes.c_void_p(0)
            pso = self._call(ctypes.c_void_p, self.device, b"newComputePipelineStateWithFunction:error:", (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), fn, ctypes.byref(perr))
            if not pso:
                raise RuntimeError(f"Failed to materialize {name}: {self._ns_err(perr)}")
            self.pipelines[name] = pso
        self.arena = self._init_arena(_ARENA_BYTES, 2048)
        self.arena.slab_u8[_M_P0:_M_P0 + 4].view(torch.int32).fill_(0); self.arena.slab_u8[_M_P1:_M_P1 + 4].view(torch.int32).fill_(1)
        self._vcache_id = -1; self._init_ane_fw2fw(2048)

    def _sel(self, name: bytes) -> int:
        s = self._sels.get(name)
        if s is None:
            s = self._sels[name] = self._objc.sel_registerName(name)
        return s

    def _call(self, restype, obj: int, sel_name: bytes, argtypes: tuple = (), *args):
        key = (restype, argtypes); fn = self._fns.get(key)
        if fn is None:
            fn = self._fns[key] = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(self._msg_addr)
        return fn(obj, self._sel(sel_name), *args)

    def _ns_str(self, s: str) -> int:
        return self._call(ctypes.c_void_p, self._objc.objc_getClass(b"NSString"), b"stringWithUTF8String:", (ctypes.c_char_p,), s.encode("utf-8"))

    def _ns_err(self, err_ptr: ctypes.c_void_p) -> str:
        if not err_ptr.value:
            return "unknown"
        cstr = self._call(ctypes.c_char_p, self._call(ctypes.c_void_p, err_ptr.value, b"localizedDescription"), b"UTF8String")
        return cstr.decode("utf-8", errors="replace") if cstr else "error"

    def _ns_dict(self, pairs: list[tuple[int, int]]) -> int:
        cls, n = self._objc.objc_getClass(b"NSDictionary"), len(pairs)
        if n == 0:
            return self._call(ctypes.c_void_p, cls, b"dictionary")
        vals, keys = (ctypes.c_void_p * n)(*(v for _, v in pairs)), (ctypes.c_void_p * n)(*(k for k, _ in pairs))
        return self._call(ctypes.c_void_p, cls, b"dictionaryWithObjects:forKeys:count:", (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong), ctypes.addressof(vals), ctypes.addressof(keys), n)

    def _init_arena(self, byte_size: int, ane_cols: int) -> Arena:
        mtl_buf = self._call(ctypes.c_void_p, self.device, b"newBufferWithLength:options:", (ctypes.c_ulong, ctypes.c_ulong), byte_size, 0x100)
        self._cf.CFRetain(mtl_buf); ptr = self._call(ctypes.c_void_p, mtl_buf, b"contents")
        slab = torch.frombuffer((ctypes.c_uint8 * byte_size).from_address(ptr), dtype=torch.uint8)
        surf_bytes = ((16 * ane_cols * 2) + 16383) & ~16383
        self._ios.IOSurfaceCreate.argtypes, self._ios.IOSurfaceCreate.restype = [ctypes.c_void_p], ctypes.c_void_p
        self._ios.IOSurfaceLock.argtypes, self._ios.IOSurfaceLock.restype = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p], ctypes.c_int
        self._ios.IOSurfaceUnlock.argtypes, self._ios.IOSurfaceUnlock.restype = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p], ctypes.c_int
        self._ios.IOSurfaceGetBaseAddress.argtypes, self._ios.IOSurfaceGetBaseAddress.restype = [ctypes.c_void_p], ctypes.c_void_p
        ns_num = self._objc.objc_getClass(b"NSNumber")
        n_sb, n_one, n_zero = (self._call(ctypes.c_void_p, ns_num, b"numberWithInt:", (ctypes.c_int,), v) for v in (surf_bytes, 1, 0))
        sdict = self._ns_dict([(self._ns_str("IOSurfaceWidth"), n_sb), (self._ns_str("IOSurfaceHeight"), n_one), (self._ns_str("IOSurfaceBytesPerElement"), n_one), (self._ns_str("IOSurfaceBytesPerRow"), n_sb), (self._ns_str("IOSurfaceAllocSize"), n_sb), (self._ns_str("IOSurfacePixelFormat"), n_zero)])
        s_in, s_out, ane_io_cls = self._ios.IOSurfaceCreate(sdict), self._ios.IOSurfaceCreate(sdict), self._objc.objc_getClass(b"_ANEIOSurfaceObject")
        b_in = b_out = o_in = o_out = 0
        if s_in and s_out:
            for s in (s_in, s_out):
                self._ios.IOSurfaceLock(s, 0, None); self._ios.IOSurfaceUnlock(s, 0, None)
            b_in = self._call(ctypes.c_void_p, self.device, b"newBufferWithBytesNoCopy:length:options:deallocator:", (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p), self._ios.IOSurfaceGetBaseAddress(s_in), surf_bytes, 0x100, None)
            b_out = self._call(ctypes.c_void_p, self.device, b"newBufferWithBytesNoCopy:length:options:deallocator:", (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p), self._ios.IOSurfaceGetBaseAddress(s_out), surf_bytes, 0x100, None)
            self._cf.CFRetain(b_in); self._cf.CFRetain(b_out)
            if ane_io_cls:
                o_in = self._call(ctypes.c_void_p, ane_io_cls, b"objectWithIOSurface:", (ctypes.c_void_p,), s_in)
                o_out = self._call(ctypes.c_void_p, ane_io_cls, b"objectWithIOSurface:", (ctypes.c_void_p,), s_out)
                self._cf.CFRetain(o_in); self._cf.CFRetain(o_out)
        return Arena(byte_size, mtl_buf, ptr, slab, s_in, s_out, b_in, b_out, o_in, o_out)

    def _init_ane_fw2fw(self, cols: int) -> None:
        self.ane_model = self.ane_client = self.ane_inner = self.ane_fw_opts = self.ane_isse = self._ane_sync_req = 0
        ane_desc, ane_mdl, ane_req, ane_cli = (self._objc.objc_getClass(n) for n in (b"_ANEInMemoryModelDescriptor", b"_ANEInMemoryModel", b"_ANERequest", b"_ANEClient"))
        if not (self._ane_lib and ane_desc and ane_mdl and ane_req and self.arena.ane_in_obj):
            return
        mil = (
            'program(1.3)\n[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}})]\n{\n'
            f'  func main<ios18>(tensor<fp16, [1, 16, 1, {cols}]> x) {{\n'
            '    string pt = const()[name=string("pt"), val=string("valid")];\n    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1, 1])];\n'
            '    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1, 1])];\n'
            '    int32 gr = const()[name=string("gr"), val=int32(1)];\n    tensor<fp16, [16, 16, 1, 1]> w = const()[name=string("w"), val=tensor<fp16, [16, 16, 1, 1]>(BLOBFILE(path=string("@model_path/weights/p.bin"), offset=uint64(64)))];\n'
            f'    tensor<fp16, [1, 16, 1, {cols}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string("ngram16")];\n  }} -> (y);\n}}\n'
        ).encode("utf-8")
        w_bytes = bytes(torch.tril(torch.ones((16, 16), dtype=torch.float16)).contiguous().view(torch.uint8).reshape(-1).tolist())
        blob = bytearray(128 + len(w_bytes)); blob[0], blob[4], blob[64:69], blob[80], blob[128:] = 1, 2, b"\xef\xbe\xad\xde\x01", 128, w_bytes
        struct.pack_into("<Q", blob, 72, len(w_bytes))
        ns_data, ns_num, ns_arr = (self._objc.objc_getClass(n) for n in (b"NSData", b"NSNumber", b"NSArray"))
        mil_d = self._call(ctypes.c_void_p, ns_data, b"dataWithBytes:length:", (ctypes.c_char_p, ctypes.c_ulong), mil, len(mil))
        w_d = self._call(ctypes.c_void_p, ns_data, b"dataWithBytes:length:", (ctypes.c_char_p, ctypes.c_ulong), bytes(blob), len(blob))
        zero_n, yes_n = self._call(ctypes.c_void_p, ns_num, b"numberWithInt:", (ctypes.c_int,), 0), self._call(ctypes.c_void_p, ns_num, b"numberWithBool:", (ctypes.c_bool,), True)
        w_dict = self._ns_dict([(self._ns_str("@model_path/weights/p.bin"), self._ns_dict([(self._ns_str("offset"), zero_n), (self._ns_str("data"), w_d)]))])
        desc = self._call(ctypes.c_void_p, ane_desc, b"modelWithMILText:weights:optionsPlist:", (ctypes.c_void_p,) * 3, mil_d, w_dict, None)
        model = self._call(ctypes.c_void_p, ane_mdl, b"inMemoryModelWithDescriptor:", (ctypes.c_void_p,), desc) if desc else 0
        if not model:
            return
        hex_ns = self._call(ctypes.c_void_p, model, b"hexStringIdentifier")
        hex_c = self._call(ctypes.c_char_p, hex_ns, b"UTF8String") if hex_ns else None
        if hex_c:
            cdir = Path(tempfile.gettempdir()) / hex_c.decode("utf-8")
            if not (cdir / "weights/p.bin").is_file():
                (cdir / "weights").mkdir(parents=True, exist_ok=True); (cdir / "model.mil").write_bytes(mil); (cdir / "weights/p.bin").write_bytes(bytes(blob))
        err, empty_d = ctypes.c_void_p(0), self._ns_dict([])
        if not (self._call(ctypes.c_bool, model, b"compileWithQoS:options:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, empty_d, ctypes.byref(err)) and self._call(ctypes.c_bool, model, b"loadWithQoS:options:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, empty_d, ctypes.byref(err))):
            return
        self._cf.CFRetain(model); self._cf.CFRetain(empty_d); self.ane_model, self._empty_d = model, empty_d
        self.ane_inner, self.ane_client = self._call(ctypes.c_void_p, model, b"model"), (self._call(ctypes.c_void_p, ane_cli, b"sharedConnection") if ane_cli else 0)
        self._a_in = self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), self.arena.ane_in_obj)
        self._a_out = self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), self.arena.ane_out_obj)
        self._a_zero, self._zero_n = self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), zero_n), zero_n
        for ref in (self._a_in, self._a_out, self._a_zero, zero_n):
            self._cf.CFRetain(ref)
        self._ane_sync_req = self._call(ctypes.c_void_p, ane_req, b"requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:", (ctypes.c_void_p,) * 5, self._a_in, self._a_zero, self._a_out, self._a_zero, zero_n)
        self._cf.CFRetain(self._ane_sync_req)
        if self.ane_client and self.ane_inner:
            self._call(ctypes.c_bool, self.ane_client, b"mapIOSurfacesWithModel:request:cacheInference:error:", (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)), self.ane_inner, self._ane_sync_req, True, ctypes.byref(err))
        try:
            k_df = ctypes.c_void_p.in_dll(self._ane_lib, "kANEFDisableIOFencesUseSharedEventsKey").value
            k_fw = ctypes.c_void_p.in_dll(self._ane_lib, "kANEFEnableFWToFWSignal").value
            isse = self._call(ctypes.c_void_p, self.shared_ev, b"IOSurfaceSharedEvent")
            if k_df and k_fw and isse:
                self.ane_fw_opts = self._ns_dict([(k_df, yes_n), (k_fw, yes_n)]); self._cf.CFRetain(self.ane_fw_opts); self._cf.CFRetain(isse); self.ane_isse = isse
                self._blk_cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_bool, ctypes.c_void_p)(lambda b, ok, e: None)
                self._blk_desc = _BlockDesc(0, ctypes.sizeof(_ObjCGlobalBlock))
                self._ane_block = _ObjCGlobalBlock(ctypes.addressof(ctypes.c_void_p.in_dll(self._sys, "_NSConcreteGlobalBlock")), 1 << 28, 0, ctypes.cast(self._blk_cb, ctypes.c_void_p).value, ctypes.pointer(self._blk_desc))
        except (ValueError, OSError):
            pass

    def _enqueue_ane_fw2fw(self, wait_val: int, sig_val: int) -> tuple[bool, int]:
        if not self.ane_model:
            return False, 0
        w_cls, s_cls, sh_cls, r_cls, ns_arr = (self._objc.objc_getClass(n) for n in (b"_ANESharedWaitEvent", b"_ANESharedSignalEvent", b"_ANESharedEvents", b"_ANERequest", b"NSArray"))
        if self.ane_isse and self.ane_fw_opts and w_cls and s_cls and sh_cls:
            wk = self._call(ctypes.c_void_p, w_cls, b"waitEventWithValue:sharedEvent:", (ctypes.c_uint64, ctypes.c_void_p), wait_val, self.ane_isse)
            sk = self._call(ctypes.c_void_p, s_cls, b"signalEventWithValue:symbolIndex:eventType:sharedEvent:", (ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int64, ctypes.c_void_p), sig_val, 0, 0, self.ane_isse)
            sh = self._call(ctypes.c_void_p, sh_cls, b"sharedEventsWithSignalEvents:waitEvents:", (ctypes.c_void_p, ctypes.c_void_p), self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), sk), self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), wk))
            req = self._call(ctypes.c_void_p, r_cls, b"requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:", (ctypes.c_void_p,) * 8, self._a_in, self._a_zero, self._a_out, self._a_zero, None, None, self._zero_n, sh)
            if req and self.ane_client and self.ane_inner:
                err = ctypes.c_void_p(0)
                if self._call(ctypes.c_bool, self.ane_client, b"mapIOSurfacesWithModel:request:cacheInference:error:", (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)), self.ane_inner, req, True, ctypes.byref(err)):
                    self._cf.CFRetain(req); self._call(None, req, b"setCompletionHandler:", (ctypes.c_void_p,), ctypes.addressof(self._ane_block))
                    if self._call(ctypes.c_bool, self.ane_model, b"evaluateWithQoS:options:request:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, self.ane_fw_opts, req, ctypes.byref(err)):
                        return True, req
                    self._call(None, self.ane_client, b"unmapIOSurfacesWithModel:request:", (ctypes.c_void_p, ctypes.c_void_p), self.ane_inner, req)
        return False, 0

    def _bind_views(self, enc: int, kernel: str, views: tuple[tuple[int, int], ...]) -> None:
        self._call(None, enc, b"setComputePipelineState:", (ctypes.c_void_p,), self.pipelines[kernel])
        for i, (buf, off) in enumerate(views):
            self._call(None, enc, b"setBuffer:offset:atIndex:", (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong), buf, off, i)

    def _dispatch(self, enc: int, kernel: str, views: tuple[tuple[int, int], ...], groups: int, tg: int) -> None:
        if groups > 0:
            self._bind_views(enc, kernel, views)
            self._call(None, enc, b"dispatchThreadgroups:threadsPerThreadgroup:", (_MTLSize, _MTLSize), _MTLSize(groups, 1, 1), _MTLSize(tg, 1, 1))

    def _dispatch_indirect(self, enc: int, kernel: str, views: tuple[tuple[int, int], ...], ind_buf: int, ind_off: int, tg: int) -> None:
        self._bind_views(enc, kernel, views)
        self._call(None, enc, b"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:", (ctypes.c_void_p, ctypes.c_ulong, _MTLSize), ind_buf, ind_off, _MTLSize(tg, 1, 1))

    def _barrier(self, enc: int) -> None:
        self._call(None, enc, b"memoryBarrierWithScope:", (ctypes.c_ulong,), 1)

    def pin_vocab(self, vocab: VocabTables) -> None:
        if self._vcache_id == id(vocab):
            return
        hdr = torch.tensor([vocab.method, vocab.vocab_size, vocab.max_len, vocab.piece_meta.shape[0]], dtype=torch.int32)
        meta_i32 = torch.cat((hdr, vocab.b1_bloom, vocab.pair_tab.reshape(-1), torch.tensor([vocab.atom_order, 0], dtype=torch.int32), vocab.piece_deltas.view(torch.int32), vocab.piece_meta.reshape(-1))).contiguous()
        self.arena.slab_u8[_OFF_VMETA:_OFF_VMETA + meta_i32.numel() * 4].view(torch.int32).copy_(meta_i32)
        self.arena.slab_u8[_OFF_VPOOL:_OFF_VPOOL + vocab.match_bytes.numel()].copy_(vocab.match_bytes); self._vcache_id = id(vocab)

    def pin_gif_corpus(self, gif_blobs: list[bytes]) -> tuple[View, int, View, int]:
        joined, s_count = b"".join(gif_blobs), len(gif_blobs); n_raw = len(joined)
        if n_raw:
            self.arena.slab_u8[_OFF_RAW:_OFF_RAW + n_raw].copy_(torch.frombuffer(bytearray(joined), dtype=torch.uint8))
        offs, cur = [], 0
        for b in gif_blobs:
            offs.append((cur, len(b), len(offs), 0)); cur += len(b)
        if offs:
            self.arena.slab_u8[_M_STREAMS:_M_STREAMS + s_count * 16].view(torch.int32).copy_(torch.tensor(offs, dtype=torch.int32).reshape(-1))
        return View(_OFF_RAW, (n_raw,), (1,), "u8"), self.arena.mtl_buf, View(_M_STREAMS, (s_count, 4), (16, 4), "i32"), self.arena.mtl_buf

    def encode_gif_batch(self, raw_view: View, _rm: int, streams_view: View, _sm: int, vocab: VocabTables | None = None, want_ids: bool = True, rounds: int = 1, arrival_window: int = 16) -> EncodedBatch:
        s_count = streams_view.shape[0]; mcap = max(1, min(64, int(arrival_window)))
        if s_count == 0:
            z8, z16, z32 = torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.uint16), torch.zeros((0, 2), dtype=torch.int32)
            return EncodedBatch(z8, z32, torch.zeros((0, 4), dtype=torch.int32), z16, z16, z32, 0, 0, 0.0)
        ab, ane_in_b, ane_in_o = self.arena.mtl_buf, (self.arena.ane_in_mtl or self.arena.mtl_buf), (0 if self.arena.ane_in_mtl else _OFF_TPOOL)
        if want_ids and vocab is not None:
            self.pin_vocab(vocab)
        self.arena.slab_u8[_M_FT:_M_FT + 32].view(torch.int32).copy_(torch.tensor([s_count, mcap, 0, 0, 0, 0, 0, 0], dtype=torch.int32))
        hdr_sm = torch.tensor([0, 0, s_count, 0], dtype=torch.int32)
        self.arena.slab_u8[_M_SMETA:_M_SMETA + 16].view(torch.int32).copy_(hdr_sm)
        self.arena.slab_u8[_M_SMETA + 0x80000:_M_SMETA + 0x80010].view(torch.int32).copy_(hdr_sm)
        self.arena.slab_u8[_OFF_SQUEUE:_OFF_SQUEUE + 32].zero_()
        lzw_warps, cbs, mapped_reqs, ane_planes, ev_a, ev_b = min(1280, max(32, s_count * 16)), [], [], 0, [], []
        gscan_views = ((ab, _OFF_RAW), (ab, _M_STREAMS), (ab, _M_COUNTS), (ab, _M_FT), (ab, _M_TTAB), (ab, _M_ATAB), (ab, _M_STAB), (ab, _M_WDOFF))
        t0 = time.perf_counter()
        for r_idx in range(rounds):
            sl = r_idx & 1
            w_o, ws_o, sp_o, sm_o, isp_o = _OFF_WIRE + sl * 0x18000000, _OFF_WSCOPE + sl * 0x30000000, _OFF_SPANS + sl * 0x04000000, _M_SMETA + sl * 0x80000, _M_IND + 48 + sl * 16
            cb0 = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
            if r_idx > 0:
                self._call(None, cb0, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev_a[r_idx - 1])
            elif self._ev_counter > 0:
                self._call(None, cb0, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter)
            if r_idx >= 2 and ev_b:
                self._call(None, cb0, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev_b[r_idx - 2])
            enc0 = self._call(ctypes.c_void_p, cb0, b"computeCommandEncoder")
            if r_idx == 0:
                self._dispatch(enc0, "gif_scan", gscan_views, (s_count + 31) // 32, 32); self._barrier(enc0)
                self._dispatch(enc0, "scan_counts", ((ab, _M_COUNTS), (ab, _M_FT), (ab, _M_IND)), 1, 32); self._barrier(enc0)
                self._dispatch(enc0, "gif_scan", gscan_views, (s_count + 31) // 32, 32); self._barrier(enc0)
            self._dispatch(enc0, "round_reset", ((ab, _M_FT), (ab, _OFF_TOUT), (ab, _OFF_EQ), (ab, _OFF_DPOOL), (ab, _OFF_LLGRID)), 512, 32); self._barrier(enc0)
            self._dispatch_indirect(enc0, "lzw_deframe", ((ab, _OFF_RAW), (ab, _M_FT), (ab, _OFF_PAY), (ab, _OFF_EQ)), ab, _M_IND, 32); self._barrier(enc0)
            self._dispatch(enc0, "lzw_decode", ((ab, _OFF_RAW), (ab, _OFF_PAY), (ab, _M_FT), (ab, _OFF_EQ), (ab, _M_P0), (ab, _OFF_PIX), (ab, _OFF_SCR)), lzw_warps, 32); self._barrier(enc0)
            self._dispatch(enc0, "lzw_decode", ((ab, _OFF_RAW), (ab, _OFF_PAY), (ab, _M_FT), (ab, _OFF_EQ), (ab, _M_P1), (ab, _OFF_PIX), (ab, _OFF_SCR)), lzw_warps, 32); self._barrier(enc0)
            self._dispatch_indirect(enc0, "canvas_roll", ((ab, _OFF_RAW), (ab, _M_FT), (ab, _OFF_PIX), (ab, _M_COUNTS), (ab, _M_TTAB), (ab, _M_ATAB), (ab, _OFF_WORK), (ab, _OFF_EPOOL), (ab, _OFF_DIRTY), (ab, _OFF_TOUT)), ab, _M_IND + 12, 32); self._barrier(enc0)
            self._dispatch_indirect(enc0, "haar_fold", ((ab, _M_P0), (ab, _M_COUNTS), (ab, _M_FT), (ab, _M_TTAB), (ab, _M_ATAB), (ab, _OFF_DIRTY), (ab, _M_WDOFF), (ab, _OFF_EPOOL), (ab, _OFF_DPOOL), (ab, _OFF_LLGRID)), ab, _OFF_TOUT + 4, 32); self._barrier(enc0)
            self._dispatch_indirect(enc0, "haar_fold", ((ab, _M_P1), (ab, _M_COUNTS), (ab, _M_FT), (ab, _M_TTAB), (ab, _M_ATAB), (ab, _OFF_DIRTY), (ab, _M_WDOFF), (ab, _OFF_EPOOL), (ab, _OFF_DPOOL), (ab, _OFF_LLGRID)), ab, _M_IND, 32); self._barrier(enc0)
            self._dispatch(enc0, "pack_stage_cca3", ((ab, _M_P0), (ab, _OFF_DPOOL), (ab, _M_STAB), (ab, _OFF_PYR), (ab, _OFF_TPOOL), (ab, _OFF_TOUT)), 1024, 32); self._barrier(enc0)
            self._dispatch_indirect(enc0, "pack_stage_cca3", ((ab, _M_P1), (ab, _OFF_DPOOL), (ab, _M_STAB), (ab, _OFF_PYR), (ab, _OFF_TPOOL), (ab, _OFF_TOUT)), ab, _M_IND + 24, 32); self._barrier(enc0)
            self._dispatch(enc0, "stream_layout", ((ab, _M_COUNTS), (ab, _M_ATAB), (ab, _M_P0), (ab, _M_STAB), (ab, _OFF_TOUT), (ab, sm_o), (ab, _M_AMETA), (ab, _M_KR), (ab, _M_KA), (ab, w_o), (ab, ws_o), (ab, sp_o), (ab, isp_o)), s_count, 32); self._barrier(enc0)
            self._dispatch(enc0, "stream_layout", ((ab, _M_COUNTS), (ab, _M_ATAB), (ab, _M_P1), (ab, _M_STAB), (ab, _OFF_TOUT), (ab, sm_o), (ab, _M_AMETA), (ab, _M_KR), (ab, _M_KA), (ab, w_o), (ab, ws_o), (ab, sp_o), (ab, isp_o)), 1, 32); self._barrier(enc0)
            self._dispatch_indirect(enc0, "pack_streams", ((ab, _M_STAB), (ab, _M_ATAB), (ab, _OFF_TOUT), (ab, _OFF_TPOOL), (ab, sm_o), (ab, _M_KA), (ab, w_o), (ab, ws_o), (ab, sp_o), (ane_in_b, ane_in_o)), ab, _M_IND + 24, 32)
            if want_ids and vocab is not None:
                ev0, ev1, ev2 = self._ev_counter + 1, self._ev_counter + 2, self._ev_counter + 3
                self._call(None, enc0, b"endEncoding"); self._call(None, cb0, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev0); self._call(None, cb0, b"commit"); cbs.append(cb0); ev_a.append(ev0)
                fw_ok, req_h = self._enqueue_ane_fw2fw(ev0, ev1)
                if fw_ok:
                    ane_planes += 1; mapped_reqs.append(req_h); w_ev = ev1
                else:
                    w_ev = ev0
                    if self.ane_model and self._ane_sync_req:
                        err = ctypes.c_void_p(0)
                        ane_planes += int(bool(self._call(ctypes.c_bool, self.ane_model, b"evaluateWithQoS:options:request:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, self._empty_d, self._ane_sync_req, ctypes.byref(err))))
                cb1 = self._call(ctypes.c_void_p, self.queue_b, b"commandBuffer")
                self._call(None, cb1, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev0)
                if r_idx > 0:
                    self._call(None, cb1, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev_b[r_idx - 1])
                enc1 = self._call(ctypes.c_void_p, cb1, b"computeCommandEncoder")
                self._dispatch_indirect(enc1, "clodtok_viterbi", ((ab, w_o), (ab, sm_o), (ab, _OFF_VMETA), (ab, _OFF_VPOOL), (ab, _M_P0), (ab, sp_o), (ab, _OFF_SQUEUE), (ab, _OFF_DP_PK), (ab, _OFF_DP_CS)), ab, isp_o, 32); self._barrier(enc1)
                self._dispatch(enc1, "clodtok_viterbi", ((ab, w_o), (ab, sm_o), (ab, _OFF_VMETA), (ab, _OFF_VPOOL), (ab, _M_P1), (ab, sp_o), (ab, _OFF_SQUEUE), (ab, _OFF_DP_PK), (ab, _OFF_DP_CS)), 640, 32); self._barrier(enc1)
                self._dispatch(enc1, "scan_spans", ((ab, _M_P0), (ab, sm_o), (ab, sp_o), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE)), s_count, 32); self._barrier(enc1)
                self._dispatch(enc1, "scan_spans", ((ab, _M_P1), (ab, sm_o), (ab, sp_o), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE)), 1, 32); self._barrier(enc1)
                self._dispatch_indirect(enc1, "clodtok_emit", ((ab, _OFF_VMETA), (ab, sm_o), (ab, sp_o), (ab, _M_IBOUNDS), (ab, _OFF_DP_PK), (ab, ws_o), (ab, _OFF_IDS), (ab, _OFF_SCOPES)), ab, isp_o, 32)
                self._call(None, enc1, b"endEncoding")
                self._call(None, cb1, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, w_ev)
                self._call(None, cb1, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev2); self._call(None, cb1, b"commit")
                cbs.append(cb1); ev_b.append(ev2); self._ev_counter = ev2
            else:
                self._ev_counter += 1; self._call(None, enc0, b"endEncoding"); self._call(None, cb0, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter); self._call(None, cb0, b"commit"); cbs.append(cb0); ev_a.append(self._ev_counter)
        self._call(None, cbs[-1], b"waitUntilCompleted"); elapsed = time.perf_counter() - t0
        for req_h in mapped_reqs:
            self._call(None, self.ane_client, b"unmapIOSurfacesWithModel:request:", (ctypes.c_void_p, ctypes.c_void_p), self.ane_inner, req_h)
        lsl = (rounds - 1) & 1; sm_f, sp_f, w_f = _M_SMETA + lsl * 0x80000, _OFF_SPANS + lsl * 0x04000000, _OFF_WIRE + lsl * 0x18000000
        slab = self.arena.slab_u8; sm_hdr = slab[sm_f:sm_f + 16].view(torch.int32)
        total_wire, n_spans_out, total_toks = int(sm_hdr[0].item()), int(sm_hdr[1].item()), int(sm_hdr[3].item())
        s_bounds = slab[sm_f + 16:sm_f + 16 + s_count * 16].view(torch.int32).reshape(s_count, 4)[:, :2].contiguous()
        spans_out = slab[sp_f:sp_f + n_spans_out * 16].view(torch.int32).reshape(n_spans_out, 4)
        wire_v = View(w_f, (total_wire,), (1,), "u8").tensor(self.arena)
        if want_ids and vocab is not None:
            ids_v, sc_v = View(_OFF_IDS, (total_toks,), (2,), "u16").tensor(self.arena), View(_OFF_SCOPES, (total_toks,), (2,), "u16").tensor(self.arena)
            ib_v = slab[_M_IBOUNDS:_M_IBOUNDS + s_count * 8].view(torch.int32).reshape(s_count, 2)
        else:
            ids_v = sc_v = torch.empty(0, dtype=torch.uint16); ib_v = torch.zeros((s_count, 2), dtype=torch.int32)
        return EncodedBatch(wire_v, s_bounds, spans_out, ids_v, sc_v, ib_v, ane_planes, rounds, elapsed)

    def encode_spans_viterbi(self, wire_u8: torch.Tensor, spans_i32: torch.Tensor, wscope_u16: torch.Tensor, vocab: VocabTables, rounds: int = 1) -> tuple[torch.Tensor, torch.Tensor, float]:
        w_len, n_sp = int(wire_u8.numel()), int(spans_i32.shape[0])
        if w_len == 0 or n_sp == 0:
            z = torch.empty(0, dtype=torch.uint16); return z, z, 0.0
        self.pin_vocab(vocab); ab, slab = self.arena.mtl_buf, self.arena.slab_u8
        slab[_OFF_WIRE:_OFF_WIRE + w_len].copy_(wire_u8); slab[_OFF_WSCOPE:_OFF_WSCOPE + w_len * 2].view(torch.uint16).copy_(wscope_u16)
        slab[_M_SMETA:_M_SMETA + 32].view(torch.int32).copy_(torch.tensor([w_len, n_sp, 1, 0, 0, w_len, 0, n_sp], dtype=torch.int32))
        slab[_OFF_SPANS:_OFF_SPANS + n_sp * 16].view(torch.int32).copy_(spans_i32.to(torch.int32).contiguous().reshape(-1)); slab[_OFF_SQUEUE:_OFF_SQUEUE + 32].zero_()
        sp32, w_gr, cbs, t0 = max(1, (n_sp + 31) // 32), min(1280, max(1, ((w_len >> 8) + n_sp + 31) // 32)), [], time.perf_counter()
        for r_idx in range(rounds):
            cb = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
            if r_idx > 0:
                self._call(None, cb, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter)
            enc = self._call(ctypes.c_void_p, cb, b"computeCommandEncoder")
            self._dispatch(enc, "clodtok_viterbi", ((ab, _OFF_WIRE), (ab, _M_SMETA), (ab, _OFF_VMETA), (ab, _OFF_VPOOL), (ab, _M_P0), (ab, _OFF_SPANS), (ab, _OFF_SQUEUE), (ab, _OFF_DP_PK), (ab, _OFF_DP_CS)), sp32, 32); self._barrier(enc)
            self._dispatch(enc, "clodtok_viterbi", ((ab, _OFF_WIRE), (ab, _M_SMETA), (ab, _OFF_VMETA), (ab, _OFF_VPOOL), (ab, _M_P1), (ab, _OFF_SPANS), (ab, _OFF_SQUEUE), (ab, _OFF_DP_PK), (ab, _OFF_DP_CS)), w_gr, 32); self._barrier(enc)
            self._dispatch(enc, "scan_spans", ((ab, _M_P0), (ab, _M_SMETA), (ab, _OFF_SPANS), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE)), 1, 32); self._barrier(enc)
            self._dispatch(enc, "scan_spans", ((ab, _M_P1), (ab, _M_SMETA), (ab, _OFF_SPANS), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE)), 1, 32); self._barrier(enc)
            self._dispatch(enc, "clodtok_emit", ((ab, _OFF_VMETA), (ab, _M_SMETA), (ab, _OFF_SPANS), (ab, _M_IBOUNDS), (ab, _OFF_DP_PK), (ab, _OFF_WSCOPE), (ab, _OFF_IDS), (ab, _OFF_SCOPES)), sp32, 32)
            self._call(None, enc, b"endEncoding"); self._ev_counter += 1
            self._call(None, cb, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter); self._call(None, cb, b"commit"); cbs.append(cb)
        self._call(None, cbs[-1], b"waitUntilCompleted"); dt = time.perf_counter() - t0
        tot = int(slab[_M_SMETA:_M_SMETA + 16].view(torch.int32)[3].item())
        return slab[_OFF_IDS:_OFF_IDS + tot * 2].view(torch.uint16).clone(), slab[_OFF_SCOPES:_OFF_SCOPES + tot * 2].view(torch.uint16).clone(), dt


_ENGINE: AppleTileEngine | None = None
_VOCAB_CACHE: dict[int, VocabTables] = {}


def default_engine() -> AppleTileEngine:
    global _ENGINE
    if _ENGINE is None:
        root = Path(__file__).resolve().parents[3]
        lib_path = next((p for p in (Path(os.environ.get("CCCTOK_METALLIB", "")), root / ".venv/lib/.tile_build/ccctok_fused.metallib", root / "build/ccctok_fused.metallib") if p.is_file()), None)
        if lib_path is None:
            raise FileNotFoundError("ccctok_fused.metallib not built; run sh src/data/build_tile_device.sh .venv/lib/.tile_build")
        _ENGINE = AppleTileEngine(lib_path)
    return _ENGINE


def get_vocab_tables(v: VocabTables | bytes) -> VocabTables:
    if isinstance(v, VocabTables) or hasattr(v, "piece_deltas"):
        return v
    k = hash(v); vt = _VOCAB_CACHE.get(k)
    if vt is None:
        vt = _VOCAB_CACHE[k] = pack_ccv1_tables(bytes(v))
    return vt


def tokenize_gif_field_fused(data: bytes, *, cuts: bool = False, arrival_window: int = 16):
    eng = default_engine(); rv, rm, sv, sm = eng.pin_gif_corpus([bytes(data)])
    wire = tensor_bytes(eng.encode_gif_batch(rv, rm, sv, sm, vocab=None, want_ids=False, rounds=1, arrival_window=arrival_window).ccc_wire)
    return (wire, [(0, len(wire))]) if cuts else wire


def tokenize_gif_ids_fused(data: bytes, vocab_or_bytes: VocabTables | bytes, *, cuts: bool = False, arrival_window: int = 16):
    eng, vt = default_engine(), get_vocab_tables(vocab_or_bytes); rv, rm, sv, sm = eng.pin_gif_corpus([bytes(data)])
    res = eng.encode_gif_batch(rv, rm, sv, sm, vocab=vt, want_ids=True, rounds=1, arrival_window=arrival_window)
    ids_b, sc_b = tensor_bytes(res.ids_u16), tensor_bytes(res.scopes_u16)
    return (ids_b, sc_b, [(0, res.ids_u16.numel())]) if cuts else (ids_b, sc_b)


def encode_wire_to_ids_fused(wire: bytes, vocab_or_bytes: VocabTables | bytes, release_byte: int | None = None):
    vt, forest = get_vocab_tables(vocab_or_bytes), cca3_detokenize(wire)
    leaves = [s for s in forest.spans if s.wire_hi > s.wire_lo and s.kind not in (SPAN_STREAM, SPAN_ENCLOSURE)]
    if not leaves:
        return (b"", b"", 0) if release_byte is not None else (b"", b"")
    has_txt = (vt.method in (3, 4)) and any(s.kind == SPAN_VALUES and _is_text_u8_enc(forest, s.owner) for s in leaves)
    if not has_txt:
        sp_l = [(s.wire_lo, s.wire_hi - s.wire_lo, s.kind, 0) for s in leaves]
        ids_u16, sc_u16, _ = default_engine().encode_spans_viterbi(torch.frombuffer(bytearray(forest.wire), dtype=torch.uint8), torch.tensor(sp_l, dtype=torch.int32), forest.wscope_u16, vt, rounds=1)
        ids_b, sc_b = tensor_bytes(ids_u16), tensor_bytes(sc_u16)
        if release_byte is None:
            return ids_b, sc_b
        if int(release_byte) <= 0:
            return ids_b, sc_b, 0
        idx64 = ids_u16.view(torch.int16).to(torch.int64) & 0xFFFF
        ends = torch.cumsum(vt.id_offsets[idx64 + 1] - vt.id_offsets[idx64], dim=0)
        return ids_b, sc_b, int((ends <= int(release_byte)).sum().item())
    from src.data.clodtok import spelling_intervals_bytes
    buf_w, buf_sc, sp_l, sp_meta = bytearray(), array("H"), [], []
    ws_list, w_len_orig, sc_after_end = forest.wscope_u16.tolist(), len(forest.wire), _sc_before(0, 2, 0, 1)
    for s in leaves:
        is_txt = s.kind == SPAN_VALUES and _is_text_u8_enc(forest, s.owner)
        parts = spelling_intervals_bytes(forest.wire[s.wire_lo:s.wire_hi], is_txt, vt.method)
        for pi, ch in enumerate(parts):
            o0 = len(buf_w); buf_w.extend(ch); buf_sc.extend([s.scope_u16] * len(ch) if is_txt else ws_list[s.wire_lo:s.wire_hi])
            sp_l.append((o0, len(ch), s.kind, 0))
            sp_meta.append((s.wire_hi, is_txt and (pi == len(parts) - 1) and (forest.wire[s.wire_hi - 1] != 0xF6), ws_list[s.wire_hi] if s.wire_hi < w_len_orig else sc_after_end))
    eng = default_engine()
    ids_u16, sc_u16, _ = eng.encode_spans_viterbi(torch.frombuffer(buf_w, dtype=torch.uint8), torch.tensor(sp_l, dtype=torch.int32), torch.frombuffer(buf_sc, dtype=torch.uint16), vt, rounds=1)
    n_sp, slab = len(sp_l), eng.arena.slab_u8
    sp_offs = slab[_OFF_SPANS:_OFF_SPANS + n_sp * 16].view(torch.int32).reshape(n_sp, 4)[:, 2].tolist() + [int(ids_u16.numel())]
    prompt, rel = 0, (int(release_byte) if release_byte is not None else 0)
    for idx_sp, (whi, trail_chk, nxt_sc) in enumerate(sp_meta):
        t0, t1 = sp_offs[idx_sp], sp_offs[idx_sp + 1]
        if trail_chk and t1 > t0 and int(ids_u16[t1 - 1].view(torch.int16).item() & 0xFFFF) == 0xF6:
            sc_u16[t1 - 1] = nxt_sc
        if rel > 0 and whi <= rel:
            prompt = t1
    ids_b, sc_b = tensor_bytes(ids_u16), tensor_bytes(sc_u16)
    return (ids_b, sc_b, prompt) if release_byte is not None else (ids_b, sc_b)


def _ref_viterbi_span(span_bytes: bytes, vt: VocabTables) -> list[int]:
    n, zero_k, aord, is_rev = len(span_bytes), 0x00007FFFFFFFFFFF, vt.atom_order, (vt.method == 1)
    src = span_bytes[::-1] if is_rev else span_bytes
    dp_k, dp_id, dp_ln = [zero_k] * (n + 1), [0] * n, [1] * n
    deltas, ptab, pmeta, mb = vt.piece_deltas.tolist(), vt.pair_tab.tolist(), vt.piece_meta.tolist(), tensor_bytes(vt.match_bytes)
    for i in range(n - 1, -1, -1):
        fb = src[i]; bk, bo, bid, bln = dp_k[i + 1] + (1 << 48), aord, fb, 1
        if vt.method > 0 and i + 1 < n:
            p0, cnt_ml = ptab[(fb << 8) | src[i + 1]]
            for p in range(p0, p0 + (cnt_ml & 0xFFFF)):
                id_ln, pord, _, poff = pmeta[p]; pid, pln = id_ln & 0xFFFF, (id_ln >> 16) & 0xFFFF
                if i + pln <= n and src[i:i + pln] == mb[poff:poff + pln]:
                    ck = dp_k[i + pln] + deltas[pid]
                    if ck < bk or (ck == bk and pord < bo):
                        bk, bo, bid, bln = ck, pord, pid, pln
        dp_k[i], dp_id[i], dp_ln[i] = bk, bid, bln
    out, cur = [], 0
    while cur < n:
        out.append(dp_id[cur]); cur += dp_ln[cur]
    return out[::-1] if is_rev else out


if __name__ == "__main__":
    from src.data.clodtok import StreamingIDTransducer, VocabTrainConfig, detokenize_ids_forest, fit_joint, pack_ccv1
    roster_path, asset_root, ccv_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    gifs = [(asset_root / ln.strip()).read_bytes() for ln in roster_path.read_text().splitlines() if ln.strip()]
    vt, eng = pack_ccv1_tables(ccv_path.read_bytes()), default_engine()
    rv, rm, sv, sm = eng.pin_gif_corpus(gifs)
    _ = eng.encode_gif_batch(rv, rm, sv, sm, vocab=vt, want_ids=True, rounds=1, arrival_window=16)
    batch = eng.encode_gif_batch(rv, rm, sv, sm, vocab=vt, want_ids=True, rounds=rounds, arrival_window=16)
    wire_exact = bool(torch.equal(detokenize_ids_view(batch.ids_u16, vt, use_mps=True), batch.ccc_wire))
    n_audit = min(16, len(gifs)); strict_ok = zero_lifted = id_mismatches = scope_mismatches = 0
    for i in range(n_audit):
        wo, wl, io = int(batch.stream_bounds[i, 0].item()), int(batch.stream_bounds[i, 1].item()), int(batch.id_bounds[i, 0].item())
        forest = cca3_detokenize(tensor_bytes(batch.ccc_wire[wo:wo + wl]))
        strict_ok += int(forest.strict_valid and forest.closed); zero_lifted += int(forest.lifted_count == 0)
        ref_ids, ref_sc, lc = [], [], 0
        for sp in forest.spans:
            if sp.wire_hi > sp.wire_lo and sp.kind not in (SPAN_STREAM, SPAN_ENCLOSURE):
                pos_b = sp.wire_lo
                for tid in _ref_viterbi_span(forest.wire[sp.wire_lo:sp.wire_hi], vt):
                    ref_ids.append(tid); ref_sc.append(int(forest.wscope_u16[pos_b].item()))
                    pos_b += int((vt.id_offsets[tid + 1] - vt.id_offsets[tid]).item())
                lc += 1
                if lc >= 24:
                    break
        k_c = len(ref_ids)
        id_mismatches += int((batch.ids_u16[io:io + k_c].view(torch.int16).to(torch.int32) & 0xFFFF).tolist() != ref_ids)
        scope_mismatches += int((batch.scopes_u16[io:io + k_c].view(torch.int16).to(torch.int32) & 0xFFFF).tolist() != ref_sc)
    w0_bytes = tensor_bytes(batch.ccc_wire[int(batch.stream_bounds[0, 0]):int(batch.stream_bounds[0, 0] + batch.stream_bounds[0, 1])])
    f_full, f_quarter = read_cc01_field(w0_bytes), read_cc01_field(w0_bytes, through=max(64, len(w0_bytes) // 4))
    f_hi = read_cc01_field(tokenize_gif_field_fused(gifs[0], arrival_window=1))
    pix_exact = bool(torch.equal(f_full.frames_bgra, f_hi.frames_bgra))
    prefix_causal = (f_quarter.frames_bgra.shape[1:] == f_full.frames_bgra.shape[1:]) and (f_quarter.frames_bgra.shape[0] >= 1)
    hs_sample = b'<span style="color: #0715cd">EB: HELLO THERE world!</span>\n<span style="color: #b536da">TT: Nested closure check.</span>'
    hs_spans = [(0, 29, -1, 0x4F544147), (29, 51, 0, 0x54584554), (51, 59, 0, 0x43544147), (59, 88, -1, 0x4F544147), (88, 113, 3, 0x54584554), (113, 120, 3, 0x43544147)]
    hs_wire, param_ok = cca3_tokenize_spans(hs_sample, hs_spans, retain_tags=True), True
    for m_id, v_sz, mx_l in ((0, 256, 1), (1, 768, 12), (2, 2048, 16), (3, 768, 12), (4, 1024, 36)):
        p_f = ccv_path.parent / f"{ {1:'mingram-last',2:'mingram',3:'clodtok'}.get(m_id, 'x') }-{v_sz}.ccv"
        if m_id in (1, 2, 3) and p_f.is_file():
            vt_m = pack_ccv1_tables(p_f.read_bytes())
        elif m_id == 0:
            vt_m = pack_ccv1_tables(pack_ccv1(0, tuple(bytes((b,)) for b in range(256)), (-6.0,) * 256))
        else:
            art = fit_joint(((hs_wire, w0_bytes[:4096]),), (1.0,), VocabTrainConfig(vocab_size=v_sz - 1, max_piece_len=16, em_iters=1), method=4)
            _, ps, scs = struct.unpack_from("<4sBI", art.ccv1_bytes, 0), [], []
            from src.data.clodtok import unpack_ccv1
            _, ps_t, sc_t = unpack_ccv1(art.ccv1_bytes)
            long_p = b"\xf8\xf5" + b"unseenlongcapspiececheck" * 2
            vt_m = pack_ccv1_tables(pack_ccv1(4, ps_t + ((long_p[:mx_l],) if long_p[:mx_l] not in ps_t else ()), sc_t + ((-1.0,) if long_p[:mx_l] not in ps_t else ())))
        ib, sb = encode_wire_to_ids_fused(hs_wire, vt_m); f_rt = detokenize_ids_forest(ib, vt_m)
        tx, id_arr, sc_arr = StreamingIDTransducer(vt_m), array("H"), array("H"); id_arr.frombytes(ib); sc_arr.frombytes(sb)
        sc_ok = all(tx.current_scope_u16 == s_exp and (tx.push_id(t_id) or True) for t_id, s_exp in zip(id_arr, sc_arr))
        param_ok = param_ok and (f_rt.wire == hs_wire) and (cca3_detokenize_outer_bytes(f_rt.wire) == hs_sample) and sc_ok
    _, b32 = engram_keys_view(batch.ids_u16[:min(65536, batch.ids_u16.numel())], batch.scopes_u16[:min(65536, batch.ids_u16.numel())])
    in_bytes, wire_bytes, tok_count, dt = rv.shape[0] * rounds, batch.ccc_wire.numel() * rounds, batch.ids_u16.numel() * rounds, batch.elapsed_s
    print(
        f"streams={len(gifs)} rounds={rounds} total_gifs={len(gifs)*rounds} elapsed_s={dt:.6f} commits={batch.gpu_commits} ane_planes={batch.ane_planes}\n"
        f"in_MB={in_bytes/1e6:.2f} in_GBps={in_bytes/dt/1e9:.3f} wire_MB={wire_bytes/1e6:.2f} wire_GBps={wire_bytes/dt/1e9:.3f} "
        f"toks_M={tok_count/1e6:.3f} Mtok_s={tok_count/dt/1e6:.2f} ID_GBps={tok_count*2/dt/1e9:.3f}\n"
        f"wire_roundtrip_exact={wire_exact} strict_valid={strict_ok}/{n_audit} zero_lifted={zero_lifted}/{n_audit} "
        f"id_mismatches={id_mismatches} scope_mismatches={scope_mismatches} field0_frames={tuple(f_full.frames_bgra.shape)} "
        f"hi_vs_lo_pixel_exact={pix_exact} prefix_25pct_causal={prefix_causal} parametric_methods_0_to_4_exact={param_ok} engram_shape={tuple(b32.shape)}"
    )
