"""Fused whole-slab View & Associative-Scan DAG for ccctok (CCA3/CC01) and parametric clodtok (CCV1)."""
from __future__ import annotations
from array import array
import ctypes, os, struct, sys, tempfile, time
from pathlib import Path
from threading import RLock
from typing import NamedTuple
import torch
from src.data.ccctok import (
    ByteRoot, CCAForest, CC01_TAG, DeclaredClosure, FieldRoot, SPAN_ENCLOSURE, SPAN_STREAM,
    build_closure_prologue, build_land_bmp as _build_land_bmp, detokenize as cca3_detokenize,
    detokenize_outer_bytes as cca3_detokenize_outer_bytes, encode_closure, read_cc01_field,
    tokenize_spans as cca3_tokenize_spans,
)
from src.data.finite_schedule import build_unitary_chirp_q13_table as _build_chirp_q13
from src.data.source_sampling import mix_uint64 as splitmix64_tensor

_DTYPE_MAP = {"u8": (torch.uint8, 1), "u16": (torch.uint16, 2), "i16": (torch.int16, 2), "i32": (torch.int32, 4), "i64": (torch.int64, 8), "f16": (torch.float16, 2)}

Arena = NamedTuple("Arena", [("byte_size", int), ("mtl_buf", int), ("cpu_ptr", int), ("slab_u8", torch.Tensor), ("ane_in_surf", int), ("ane_out_surf", int), ("ane_in_mtl", int), ("ane_out_mtl", int), ("ane_in_obj", int), ("ane_out_obj", int)])
Load = NamedTuple("Load", [("view", "View")])
Map = NamedTuple("Map", [("fn", str), ("args", tuple)])
AssocScan = NamedTuple("AssocScan", [("monoid", str), ("arg", object), ("axis", int), ("reverse", bool)])
FoldDyadic = NamedTuple("FoldDyadic", [("levels", tuple), ("fn", str), ("arg", object)])
ANEConv1x1 = NamedTuple("ANEConv1x1", [("arg", object), ("weights_name", str)])
Scatter = NamedTuple("Scatter", [("value", object), ("mask", object), ("offsets", object), ("dst", "View")])
EncodedBatch = NamedTuple("EncodedBatch", [("ccc_wire", torch.Tensor), ("stream_bounds", torch.Tensor), ("prompt_cuts", torch.Tensor), ("spans", torch.Tensor), ("ids_u16", torch.Tensor), ("scopes_u16", torch.Tensor), ("id_bounds", torch.Tensor), ("ane_planes", int), ("gpu_commits", int), ("elapsed_s", float)])


class View(NamedTuple):
    offset: int; shape: tuple[int, ...]; strides: tuple[int, ...]; dtype: str

    def reshape(self, shape: tuple[int, ...], strides: tuple[int, ...]) -> View: return self._replace(shape=shape, strides=strides)
    def slice(self, start: int, size: int, axis: int = 0) -> View: return self._replace(offset=self.offset + start * self.strides[axis], shape=self.shape[:axis] + (size,) + self.shape[axis + 1:])
    def shift(self, k: int, axis: int = 0) -> View: return self.slice(max(0, k), max(0, self.shape[axis] - abs(k)), axis)
    def tensor(self, arena: Arena) -> torch.Tensor:
        tdt, esz = _DTYPE_MAP[self.dtype]; tb = max((s - 1) * st for s, st in zip(self.shape, self.strides) if s > 0) + esz if all(self.shape) else 0
        return torch.as_strided(arena.slab_u8[self.offset:self.offset + max(esz, tb)].view(tdt), size=self.shape, stride=tuple(st // esz for st in self.strides))

TileView = View

def tensor_bytes(t: torch.Tensor) -> bytes:
    c = t.contiguous().view(torch.uint8); return ctypes.string_at(c.data_ptr(), c.numel()) if c.numel() else b""


class VocabTables(NamedTuple):
    method: int; vocab_size: int; max_len: int; atom_order: int
    b1_bloom: torch.Tensor; pair_tab: torch.Tensor; piece_meta: torch.Tensor
    piece_deltas: torch.Tensor; id_offsets: torch.Tensor; all_bytes: torch.Tensor
    match_bytes: torch.Tensor; pad_words: torch.Tensor; pad_masks: torch.Tensor
    words: tuple[bytes, ...]

    @property
    def size(self) -> int: return self.vocab_size
    def tile(self, data) -> bytes:
        raw = bytes(data)
        if not raw: return b""
        ids_t, _, _ = default_engine().encode_spans_viterbi(torch.frombuffer(bytearray(raw), dtype=torch.uint8), torch.tensor([(0, len(raw), 6, 0)], dtype=torch.int32), torch.zeros(len(raw), dtype=torch.uint16), self, rounds=1)
        return tensor_bytes(ids_t)

class ActionWindow:
    __slots__ = ("_ids", "_sc", "prompt_ids", "raw_bytes", "_cur")
    def __init__(self, ids_u16: bytes, scopes_u16: bytes, prompt_ids: int, raw_bytes: int) -> None:
        self._ids, self._sc = array("H"), array("H"); self._ids.frombytes(ids_u16); self._sc.frombytes(scopes_u16)
        self.prompt_ids, self.raw_bytes, self._cur = int(prompt_ids), int(raw_bytes), 0
    @property
    def pairs(self) -> int: return max(0, len(self._ids) - 1)
    def copy_into(self, xm, ym, sm, mm) -> None:
        n = len(xm); lo = self._cur; hi = lo + n; p = self.prompt_ids
        xm[:] = self._ids[lo:hi]; ym[:] = self._ids[lo + 1:hi + 1]; sm[:] = self._sc[lo:hi]
        if p <= lo + 1: mm[:] = array("f", [1.0]) * n
        elif p >= hi + 1: mm[:] = array("f", [0.0]) * n
        else: z = p - (lo + 1); mm[:z] = array("f", [0.0]) * z; mm[z:] = array("f", [1.0]) * (n - z)
        self._cur = hi


def build_tokenizer_dag(samples_in: View, wire_io: View, ids_out: View, scopes_out: View, engrams_out: View):
    ycocg = Map("nd_ycocg_or_raw", (Map("temporal_arrival_delta", (Load(samples_in),)),))
    bands = Map("radix_256_8_1_bands", (FoldDyadic(("dt", "ds"), "nd_unitary_chirp_haar", ycocg),))
    pyr = FoldDyadic((64,), "sram_64k_chunk_pyramid", bands)
    prio_off = AssocScan("M_RADIX32_PARSEVAL_PRIO", Map("ccls_leaf_len_and_prio", (pyr, bands)), 0, False)
    wire_w = Scatter(Map("pack_ccls_prologue_and_leaves", (pyr, bands)), Map("nz", (prio_off,)), prio_off, wire_io)
    marked_w = Map("cca3_pervade_and_utf8_land_mark", (wire_w,))
    t_suf = AssocScan("M_TROPICAL_PARAMETRIC", Map("pack_tropical", (marked_w, ANEConv1x1(marked_w, "ccv1_conv16x16"))), 0, True)
    keep = Map("hits_zero", (AssocScan("M_STEP", Map("argmin_step", (t_suf,)), 0, False),))
    toff = AssocScan("M_ADD_U32", keep, 0, False)
    return (Scatter(Map("best_id", (t_suf,)), keep, toff, ids_out), Scatter(Map("pre_scope_u16", (marked_w,)), keep, toff, scopes_out),
            Scatter(Map("splitmix64_24head", (Load(ids_out), Load(scopes_out))), keep, toff, engrams_out))


def engram_keys_view(ids_u16: torch.Tensor, scopes_u16: torch.Tensor, num_buckets: int = 131072) -> tuple[torch.Tensor, torch.Tensor]:
    n = ids_u16.numel()
    if n == 0: return torch.zeros((0, 24), dtype=torch.int64), torch.zeros((0, 24), dtype=torch.int32)
    dev = ids_u16.device; x0, s0 = ids_u16.view(torch.int16).to(torch.int64) & 0xFFFF, scopes_u16.view(torch.int16).to(torch.int64) & 0xFFFF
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
    keys64 = splitmix64_tensor(torch.stack((s2_k, s2_k, s2_k, s2_k, s3_k, s3_k, s3_k, s3_k, s4_k, s4_k, s4_k, s4_k, e2_k, e2_k, e3_k, e3_k, e4_k, e4_k, ep_k, ep_k, m3_k, m4_k, ms_k, m5_k), dim=-1) ^ salts)
    nb = int(num_buckets)
    b32 = torch.zeros_like(keys64, dtype=torch.int32) if nb <= 0 else ((keys64 & (nb - 1)).to(torch.int32) if (nb & (nb - 1)) == 0 else (((((keys64 >> 1) & 0x7FFFFFFFFFFFFFFF) % nb) * 2 + (keys64 & 1)) % nb).to(torch.int32))
    return keys64, b32

def _is_text_u8_enc(forest: CCAForest, enc_idx: int) -> bool:
    if not (0 <= enc_idx < len(forest.enclosures)): return False
    e = forest.enclosures[enc_idx]
    return ((e.val_spec & 7) == 4) and not (e.val_spec & 0x28) and (e.meta_hi - e.meta_lo >= 4) and (forest.wire[e.meta_lo:e.meta_lo + 4] in (b"TEXT", b"CHAT"))

def detokenize_ids_view(ids_u16: torch.Tensor, vocab: VocabTables, *, use_mps: bool = False) -> torch.Tensor:
    n = ids_u16.numel()
    if n == 0: return torch.empty(0, dtype=torch.uint8)
    if use_mps and torch.backends.mps.is_available() and vocab.pad_words.numel() > 0:
        dev = torch.device("mps"); pw, pm = vocab.pad_words.to(dev), vocab.pad_masks.to(dev)
        parts = [pw[idx][pm[idx]] for i in range(0, n, 16_777_216) for idx in (ids_u16[i:i + 16_777_216].view(torch.int16).to(dev, torch.int64) & 0xFFFF,)]
        return (parts[0] if len(parts) == 1 else torch.cat(parts)).cpu()
    ids = ids_u16.view(torch.int16).to(dtype=torch.int64) & 0xFFFF; starts = vocab.id_offsets[ids].to(torch.int64); lens = vocab.id_offsets[ids + 1].to(torch.int64) - starts; out_starts = torch.cumsum(lens, dim=0) - lens
    tot = int((out_starts[-1] + lens[-1]).item())
    return vocab.all_bytes[torch.arange(tot, dtype=torch.int64) + torch.repeat_interleave(starts - out_starts, lens)] if tot else torch.empty(0, dtype=torch.uint8)


def pack_ccv1_tables(ccv1_bytes: bytes) -> VocabTables:
    magic, method, count = struct.unpack_from("<4sBI", ccv1_bytes, 0)
    if magic != b"CCV1" or method not in (0, 1, 2, 3, 4) or not (256 <= count <= 65536): raise ValueError("invalid CCV1 dictionary header")
    pos, raw_words, raw_bits, id_l, unpack_iq = 9, [b""] * count, array("q", [0]) * count, array("i", [0]) * count, struct.Struct("<Iq").unpack_from
    for idx_w in range(count):
        wlen, bits = unpack_iq(ccv1_bytes, pos); pos += 12; raw_words[idx_w], raw_bits[idx_w], id_l[idx_w] = ccv1_bytes[pos:pos + wlen], bits, wlen; pos += wlen
    bits_t, id_lens = torch.frombuffer(raw_bits, dtype=torch.int64).clone(), torch.frombuffer(id_l, dtype=torch.int32).clone()
    exps = ((bits_t >> 52) & 0x7FF).clamp_min(1); shifts = (int(exps.max().item()) - exps).clamp(0, 63)
    mant = (bits_t & ((1 << 52) - 1)) | ((((bits_t >> 52) & 0x7FF) != 0).to(torch.int64) << 52)
    weights = torch.where(shifts >= 63, torch.zeros_like(mant), (mant << 3) >> shifts)
    s_t = torch.where(bits_t < 0, -weights, weights); step64 = 1 << 48
    id_offs = torch.zeros(count + 1, dtype=torch.int32); id_offs[1:] = torch.cumsum(id_lens, dim=0)
    match_words = [w[::-1] for w in raw_words] if method == 1 else raw_words
    all_b = torch.frombuffer(bytearray(b"".join(raw_words)), dtype=torch.uint8).clone()
    match_b = torch.frombuffer(bytearray(b"".join(match_words)), dtype=torch.uint8).clone() if method == 1 else all_b
    deltas = torch.full((count,), step64, dtype=torch.int64)
    if count > 256 and method != 1:
        c_offs = id_offs[256:count].to(torch.int64); c_lens = id_lens[256:count].to(torch.int64)
        owners = torch.repeat_interleave(torch.arange(count - 256, dtype=torch.int64), c_lens)
        atom_sum = torch.zeros(count - 256, dtype=torch.int64)
        if owners.numel():
            b_idx = torch.arange(owners.numel(), dtype=torch.int64) + torch.repeat_interleave(c_offs - (torch.cumsum(c_lens, dim=0) - c_lens), c_lens)
            atom_sum.scatter_add_(0, owners, s_t[all_b[b_idx].to(torch.int64)])
        deltas[256:] = step64 - ((s_t[256:] - atom_sum) >> (27 if method == 2 else 24))
    n_comp = count - 256
    if n_comp > 0 and method > 0:
        c_offs = id_offs[256:count].to(torch.int64); c_lens = id_lens[256:count].to(torch.int64)
        b0 = match_b[c_offs].to(torch.int64); b1 = match_b[c_offs + 1].to(torch.int64); pairs = (b0 << 8) | b1
        bloom = torch.zeros(256, dtype=torch.int64)
        for bit_k in range(32):
            m_k = (b1 & 31) == bit_k
            if bool(m_k.any()): hit = torch.zeros(256, dtype=torch.int64); hit[b0[m_k]] = 1 << bit_k; bloom |= hit
        pair_ml = torch.zeros(65536, dtype=torch.int32); pair_ml.scatter_reduce_(0, pairs, c_lens.clamp_max(65535).to(torch.int32), reduce="amax", include_self=True)
        order = torch.argsort(pairs, stable=True); comp_ids = torch.arange(256, count, dtype=torch.int32)[order]
        soffs, slens, tot_mb = c_offs[order], c_lens[order], int(match_b.numel())
        mb_pad = torch.cat((match_b, torch.zeros(6, dtype=torch.uint8))) if tot_mb else torch.zeros(6, dtype=torch.uint8)
        t4 = torch.zeros(n_comp, dtype=torch.int64)
        for k in range(4): t4 |= torch.where(slens > (k + 2), mb_pad[soffs + (k + 2)].to(torch.int64), 0) << (8 * k)
        is_dig = torch.zeros(n_comp, dtype=torch.bool)
        if method >= 3:
            s_id64 = comp_ids.to(torch.int64); r_offs, r_lens = id_offs[s_id64].to(torch.int64), id_lens[s_id64].to(torch.int64)
            ow = torch.repeat_interleave(torch.arange(n_comp, dtype=torch.int64), r_lens)
            if ow.numel():
                bi = torch.arange(ow.numel(), dtype=torch.int64) + torch.repeat_interleave(r_offs - (torch.cumsum(r_lens, dim=0) - r_lens), r_lens)
                nd = torch.zeros(n_comp, dtype=torch.int32); nd.scatter_add_(0, ow, ((all_b[bi] < 48) | (all_b[bi] > 57)).to(torch.int32))
                is_dig = (nd == 0) & (r_lens > 0)
        sl32 = slens.to(torch.int32)
        pmeta = torch.stack((comp_ids | (sl32 << 16), torch.where(is_dig, 128 + sl32, 128 - sl32), t4.to(torch.int32), soffs.to(torch.int32)), dim=-1).contiguous()
        cnts = torch.bincount(pairs[order], minlength=65536).to(torch.int32); starts = torch.cumsum(cnts, dim=0) - cnts
        pair_tab = torch.stack((starts, (cnts & 0xFFFF) | (pair_ml << 16)), dim=-1).contiguous()
        b1_bloom = bloom.to(torch.int32)
    else:
        pmeta, pair_tab, b1_bloom = torch.zeros((0, 4), dtype=torch.int32), torch.zeros((65536, 2), dtype=torch.int32), torch.zeros(256, dtype=torch.int32)
    ml = max(1, int(id_lens.max().item()))
    if ml <= 64 and count <= 8192:
        pw, pm = torch.zeros((count, ml), dtype=torch.uint8), torch.zeros((count, ml), dtype=torch.bool)
        for i, w in enumerate(raw_words):
            if w: pw[i, :len(w)] = torch.frombuffer(bytearray(w), dtype=torch.uint8); pm[i, :len(w)] = True
    else: pw, pm = torch.empty((0, 0), dtype=torch.uint8), torch.empty((0, 0), dtype=torch.bool)
    return VocabTables(method, count, ml, 127, b1_bloom, pair_tab, pmeta, deltas, id_offs, all_b, match_b, pw, pm, tuple(raw_words))


class _MTLSize(ctypes.Structure): _fields_ = [("w", ctypes.c_ulong), ("h", ctypes.c_ulong), ("d", ctypes.c_ulong)]
class _BlockDesc(ctypes.Structure): _fields_ = [("reserved", ctypes.c_ulong), ("size", ctypes.c_ulong)]
class _ObjCGlobalBlock(ctypes.Structure): _fields_ = [("isa", ctypes.c_void_p), ("flags", ctypes.c_int), ("reserved", ctypes.c_int), ("invoke", ctypes.c_void_p), ("descriptor", ctypes.POINTER(_BlockDesc))]


_OFF_RAW, _OFF_PAY, _OFF_META, _OFF_EQ, _OFF_SCR = 0x00000000, 0x01000000, 0x02000000, 0x05000000, 0x05400000
_OFF_PIX, _OFF_WORK, _OFF_EPOOL, _OFF_LLGRID, _OFF_DPOOL = 0x08400000, 0x10400000, 0x18400000, 0x38400000, 0x48400000
_OFF_PYR, _OFF_DIRTY, _OFF_TOUT, _OFF_TPOOL, _OFF_WIRE = 0x68400000, 0x6B400000, 0x6B800000, 0x6C000000, 0x70000000
_OFF_WSCOPE, _OFF_SPANS, _OFF_SQUEUE, _OFF_DP_PK, _OFF_DP_CS = 0x78000000, 0x88000000, 0x8A000000, 0x8C000000, 0x9C000000
_OFF_IDS, _OFF_SCOPES, _OFF_VMETA, _OFF_VPOOL, _OFF_SLICES = 0xA4000000, 0xAC000000, 0xB4000000, 0xB4400000, 0xB5000000
_OFF_SAMPLES, _ARENA_BYTES = 0xB6000000, 0xBE000000
_OFF_PROPOOL = _OFF_TPOOL + 0x03000000
_M_FDESC, _M_COUNTS, _M_FT, _M_TTAB, _M_ATAB = _OFF_META, _OFF_META + 0x0100000, _OFF_META + 0x0300000, _OFF_META + 0x0700000, _OFF_META + 0x0F00000
_M_STAB, _M_WDOFF, _M_SMETA, _M_AMETA, _M_IBOUNDS = _OFF_META + 0x1300000, _OFF_META + 0x1B00000, _OFF_META + 0x2300000, _OFF_META + 0x2400000, _OFF_META + 0x2800000
_M_KR, _M_KA, _M_CHIRP, _M_IND, _M_P0, _M_P1 = _OFF_META + 0x2900000, _OFF_META + 0x2A00000, _OFF_META + 0x2A80000, _OFF_META + 0x2C00000, _OFF_META + 0x2C10000, _OFF_META + 0x2C14000
_M_P2, _M_P3, _M_P4, _M_LANDBMP, _M_CTAB = _OFF_META + 0x2C18000, _OFF_META + 0x2C1C000, _OFF_META + 0x2C20000, _OFF_META + 0x2C30000, _OFF_META + 0x2D00000


class AppleTileEngine:
    def __init__(self, metallib_path: Path) -> None:
        self._objc, self._metal = ctypes.CDLL("/usr/lib/libobjc.A.dylib"), ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        self._sys, self._cf = ctypes.CDLL("/usr/lib/libSystem.B.dylib"), ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        self._ios = ctypes.CDLL("/System/Library/Frameworks/IOSurface.framework/IOSurface")
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        self._cf.CFRetain.argtypes, self._cf.CFRelease.argtypes, self._ane_lib = [ctypes.c_void_p], [ctypes.c_void_p], None
        self._objc.objc_autoreleasePoolPush.restype, self._objc.objc_autoreleasePoolPop.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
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
        for name in ("round_reset", "field_scan", "scan_counts", "lzw_deframe", "lzw_decode", "nd_sample_roll", "nd_haar_fold", "pack_stage_cca3", "stream_layout", "pack_streams", "cca3_scan", "utf8_land_mark", "scan_spans", "clodtok_viterbi", "clodtok_emit"):
            fn, perr = self._call(ctypes.c_void_p, self.library, b"newFunctionWithName:", (ctypes.c_void_p,), self._ns_str(name)), ctypes.c_void_p(0)
            pso = self._call(ctypes.c_void_p, self.device, b"newComputePipelineStateWithFunction:error:", (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), fn, ctypes.byref(perr))
            if not pso:
                raise RuntimeError(f"Failed to materialize {name}: {self._ns_err(perr)}")
            self.pipelines[name] = pso
        self.arena = self._init_arena(_ARENA_BYTES, 2048)
        for p_off, val in ((_M_P0, 0), (_M_P1, 1), (_M_P2, 2), (_M_P3, 3), (_M_P4, 4)):
            self.arena.slab_u8[p_off:p_off + 4].view(torch.int32).fill_(val)
        self.arena.slab_u8[_M_LANDBMP:_M_LANDBMP + 262144].view(torch.int32).copy_(_build_land_bmp())
        self.arena.slab_u8[_M_CHIRP:_M_CHIRP + 0x100000].view(torch.int32).copy_(_build_chirp_q13())
        self._vcache_key, self._lock = (-1, -1), RLock(); self._init_ane_fw2fw(2048)

    def _sel(self, name: bytes) -> int:
        s = self._sels.get(name)
        if s is None: s = self._sels[name] = self._objc.sel_registerName(name)
        return s
    def _call(self, restype, obj: int, sel_name: bytes, argtypes: tuple = (), *args):
        key = (restype, argtypes); fn = self._fns.get(key)
        if fn is None: fn = self._fns[key] = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(self._msg_addr)
        return fn(obj, self._sel(sel_name), *args)
    def _ns_str(self, s: str) -> int: return self._call(ctypes.c_void_p, self._objc.objc_getClass(b"NSString"), b"stringWithUTF8String:", (ctypes.c_char_p,), s.encode("utf-8"))
    def _ns_err(self, err_ptr: ctypes.c_void_p) -> str:
        if not err_ptr.value: return "unknown"
        cstr = self._call(ctypes.c_char_p, self._call(ctypes.c_void_p, err_ptr.value, b"localizedDescription"), b"UTF8String")
        return cstr.decode("utf-8", errors="replace") if cstr else "error"
    def _ns_dict(self, pairs: list[tuple[int, int]]) -> int:
        cls, n = self._objc.objc_getClass(b"NSDictionary"), len(pairs)
        if n == 0: return self._call(ctypes.c_void_p, cls, b"dictionary")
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
            for s in (s_in, s_out): self._ios.IOSurfaceLock(s, 0, None); self._ios.IOSurfaceUnlock(s, 0, None)
            b_in = self._call(ctypes.c_void_p, self.device, b"newBufferWithBytesNoCopy:length:options:deallocator:", (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p), self._ios.IOSurfaceGetBaseAddress(s_in), surf_bytes, 0x100, None)
            b_out = self._call(ctypes.c_void_p, self.device, b"newBufferWithBytesNoCopy:length:options:deallocator:", (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p), self._ios.IOSurfaceGetBaseAddress(s_out), surf_bytes, 0x100, None)
            self._cf.CFRetain(b_in); self._cf.CFRetain(b_out)
            if ane_io_cls:
                o_in, o_out = self._call(ctypes.c_void_p, ane_io_cls, b"objectWithIOSurface:", (ctypes.c_void_p,), s_in), self._call(ctypes.c_void_p, ane_io_cls, b"objectWithIOSurface:", (ctypes.c_void_p,), s_out)
                self._cf.CFRetain(o_in); self._cf.CFRetain(o_out)
        return Arena(byte_size, mtl_buf, ptr, slab, s_in, s_out, b_in, b_out, o_in, o_out)

    def _init_ane_fw2fw(self, cols: int) -> None:
        self.ane_model = self.ane_client = self.ane_inner = self.ane_fw_opts = self.ane_isse = self._ane_sync_req = 0
        ane_desc, ane_mdl, ane_req, ane_cli = (self._objc.objc_getClass(n) for n in (b"_ANEInMemoryModelDescriptor", b"_ANEInMemoryModel", b"_ANERequest", b"_ANEClient"))
        if not (self._ane_lib and ane_desc and ane_mdl and ane_req and self.arena.ane_in_obj): return
        mil = ('program(1.3)\n[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}})]\n{\n' + f'  func main<ios18>(tensor<fp16, [1, 16, 1, {cols}]> x) {{\n'
               '    string pt = const()[name=string("pt"), val=string("valid")];\n    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1, 1])];\n'
               '    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1, 1])];\n'
               '    int32 gr = const()[name=string("gr"), val=int32(1)];\n    tensor<fp16, [16, 16, 1, 1]> w = const()[name=string("w"), val=tensor<fp16, [16, 16, 1, 1]>(BLOBFILE(path=string("@model_path/weights/p.bin"), offset=uint64(64)))];\n'
               f'    tensor<fp16, [1, 16, 1, {cols}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string("ngram16")];\n  }} -> (y);\n}}\n').encode("utf-8")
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
        if not model: return
        hex_ns = self._call(ctypes.c_void_p, model, b"hexStringIdentifier")
        hex_c = self._call(ctypes.c_char_p, hex_ns, b"UTF8String") if hex_ns else None
        if hex_c:
            cdir = Path(tempfile.gettempdir()) / hex_c.decode("utf-8")
            if not (cdir / "weights/p.bin").is_file():
                (cdir / "weights").mkdir(parents=True, exist_ok=True); (cdir / "model.mil").write_bytes(mil); (cdir / "weights/p.bin").write_bytes(bytes(blob))
        err, empty_d = ctypes.c_void_p(0), self._ns_dict([])
        if not (self._call(ctypes.c_bool, model, b"compileWithQoS:options:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, empty_d, ctypes.byref(err)) and self._call(ctypes.c_bool, model, b"loadWithQoS:options:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, empty_d, ctypes.byref(err))): return
        self._cf.CFRetain(model); self._cf.CFRetain(empty_d); self.ane_model, self._empty_d = model, empty_d
        self.ane_inner, self.ane_client = self._call(ctypes.c_void_p, model, b"model"), (self._call(ctypes.c_void_p, ane_cli, b"sharedConnection") if ane_cli else 0)
        self._a_in, self._a_out = self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), self.arena.ane_in_obj), self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), self.arena.ane_out_obj)
        self._a_zero, self._zero_n = self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), zero_n), zero_n
        for ref in (self._a_in, self._a_out, self._a_zero, zero_n): self._cf.CFRetain(ref)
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
                if self._call(ctypes.c_bool, self.ane_client, b"mapIOSurfacesWithModel:request:cacheInference:error:", (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)), self.ane_inner, req, False, ctypes.byref(err)):
                    self._cf.CFRetain(req); self._call(None, req, b"setCompletionHandler:", (ctypes.c_void_p,), ctypes.addressof(self._ane_block))
                    if self._call(ctypes.c_bool, self.ane_model, b"evaluateWithQoS:options:request:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, self.ane_fw_opts, req, ctypes.byref(err)):
                        return True, req
                    self._call(None, self.ane_client, b"unmapIOSurfacesWithModel:request:", (ctypes.c_void_p, ctypes.c_void_p), self.ane_inner, req); self._cf.CFRelease(req)
        return False, 0

    def _bind_views(self, enc: int, kernel: str, views: tuple[tuple[int, int], ...]) -> None:
        self._call(None, enc, b"setComputePipelineState:", (ctypes.c_void_p,), self.pipelines[kernel])
        for i, (buf, off) in enumerate(views): self._call(None, enc, b"setBuffer:offset:atIndex:", (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong), buf, off, i)
    def _dispatch(self, enc: int, kernel: str, views: tuple[tuple[int, int], ...], groups: int, tg: int) -> None:
        if groups > 0: self._bind_views(enc, kernel, views); self._call(None, enc, b"dispatchThreadgroups:threadsPerThreadgroup:", (_MTLSize, _MTLSize), _MTLSize(groups, 1, 1), _MTLSize(tg, 1, 1))
    def _dispatch_indirect(self, enc: int, kernel: str, views: tuple[tuple[int, int], ...], ind_buf: int, ind_off: int, tg: int) -> None:
        self._bind_views(enc, kernel, views); self._call(None, enc, b"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:", (ctypes.c_void_p, ctypes.c_ulong, _MTLSize), ind_buf, ind_off, _MTLSize(tg, 1, 1))
    def _barrier(self, enc: int) -> None: self._call(None, enc, b"memoryBarrierWithScope:", (ctypes.c_ulong,), 1)

    def _encode_viterbi_tail(self, enc: int, s_count: int, w_o: int, ws_o: int, sp_o: int, sm_o: int, isp_o: int, iq_o: int) -> None:
        ab = self.arena.mtl_buf
        self._dispatch(enc, "scan_spans", ((ab, _M_P0), (ab, _OFF_VMETA), (ab, sm_o), (ab, sp_o), (ab, _OFF_SLICES), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE), (ab, iq_o)), s_count, 32); self._barrier(enc)
        self._dispatch(enc, "scan_spans", ((ab, _M_P1), (ab, _OFF_VMETA), (ab, sm_o), (ab, sp_o), (ab, _OFF_SLICES), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE), (ab, iq_o)), 1, 32); self._barrier(enc)
        self._dispatch_indirect(enc, "scan_spans", ((ab, _M_P2), (ab, _OFF_VMETA), (ab, sm_o), (ab, sp_o), (ab, _OFF_SLICES), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE), (ab, iq_o)), ab, isp_o, 32); self._barrier(enc)
        self._dispatch_indirect(enc, "clodtok_viterbi", ((ab, w_o), (ab, sm_o), (ab, _OFF_VMETA), (ab, _OFF_VPOOL), (ab, _M_P0), (ab, sp_o), (ab, iq_o), (ab, _OFF_SLICES), (ab, _OFF_SQUEUE), (ab, _OFF_DP_PK), (ab, _OFF_DP_CS)), ab, iq_o, 32); self._barrier(enc)
        self._dispatch(enc, "clodtok_viterbi", ((ab, w_o), (ab, sm_o), (ab, _OFF_VMETA), (ab, _OFF_VPOOL), (ab, _M_P1), (ab, sp_o), (ab, iq_o), (ab, _OFF_SLICES), (ab, _OFF_SQUEUE), (ab, _OFF_DP_PK), (ab, _OFF_DP_CS)), 640, 32); self._barrier(enc)
        self._dispatch(enc, "scan_spans", ((ab, _M_P3), (ab, _OFF_VMETA), (ab, sm_o), (ab, sp_o), (ab, _OFF_SLICES), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE), (ab, iq_o)), s_count, 32); self._barrier(enc)
        self._dispatch(enc, "scan_spans", ((ab, _M_P4), (ab, _OFF_VMETA), (ab, sm_o), (ab, sp_o), (ab, _OFF_SLICES), (ab, _M_IBOUNDS), (ab, _OFF_SQUEUE), (ab, iq_o)), 1, 32); self._barrier(enc)
        self._dispatch_indirect(enc, "clodtok_emit", ((ab, _OFF_VMETA), (ab, iq_o), (ab, _OFF_SLICES), (ab, _M_IBOUNDS), (ab, _OFF_DP_PK), (ab, ws_o), (ab, _OFF_IDS), (ab, _OFF_SCOPES)), ab, iq_o, 32)

    def pin_vocab(self, vocab: VocabTables) -> None:
        vkey = (id(vocab), int(vocab.piece_deltas.data_ptr()))
        if self._vcache_key == vkey: return
        self._vcache_ref, self._vcache_key = vocab, vkey
        hdr = torch.tensor([vocab.method, vocab.vocab_size, vocab.max_len, vocab.piece_meta.shape[0]], dtype=torch.int32)
        meta_i32 = torch.cat((hdr, vocab.b1_bloom, vocab.pair_tab.reshape(-1), torch.tensor([vocab.atom_order, 0], dtype=torch.int32), vocab.piece_deltas.view(torch.int32), vocab.piece_meta.reshape(-1))).contiguous()
        self.arena.slab_u8[_OFF_VMETA:_OFF_VMETA + meta_i32.numel() * 4].view(torch.int32).copy_(meta_i32)
        self.arena.slab_u8[_OFF_VPOOL:_OFF_VPOOL + vocab.match_bytes.numel()].copy_(vocab.match_bytes)

    def pin_gif_corpus(self, gif_blobs: list[bytes], arrival_window: int = 16, release_fraction: float = -1.0, *, chirplet: bool = True, chirp_rate_idx: int = 1, quant_shift: int = 0, deadzone: int = 0) -> tuple[View, int, View, int]:
        joined, n_docs, mcap = b"".join(gif_blobs), len(gif_blobs), max(1, min(32 if chirplet else 64, int(arrival_window)))
        flg = ((int(quant_shift) & 7) << 1) | ((max(0, int(deadzone)) & 0xFFF) << 4) | ((1 << 16) if chirplet else 0) | ((int(chirp_rate_idx) & 7) << 17)
        rel_q8 = max(1, min(255, round(float(release_fraction) * 256))) if float(release_fraction) >= 0.0 else 0
        n_raw = len(joined); slab = self.arena.slab_u8
        if n_raw:
            slab[_OFF_RAW:_OFF_RAW + n_raw].copy_(torch.frombuffer(bytearray(joined), dtype=torch.uint8))
        dummy_fr = FieldRoot(b"GIF0", torch.empty((0, 0, 0, 4), dtype=torch.uint8), b"", 2, (1, 100), mcap, quant_shift, deadzone, True, chirplet, chirp_rate_idx, False)
        pro_b, gif_off, _, _ = build_closure_prologue(DeclaredClosure(b"GIF1", b"", (dummy_fr,), release_fraction), raw_gif=True)
        pro_all = pro_b * n_docs; plen = len(pro_b)
        if pro_all:
            slab[_OFF_PROPOOL:_OFF_PROPOOL + len(pro_all)].copy_(torch.frombuffer(bytearray(pro_all), dtype=torch.uint8))
        f_rows, d_rows, cur = [], [n_docs, 0, 0, 0], 0
        for d, b in enumerate(gif_blobs):
            f_rows.append((cur, len(b), 0, 0, 4, 2, mcap, flg, 1 | (d << 16), 100, rel_q8, 1)); cur += len(b)
            d_rows.extend((d * plen, plen, d, d + 1, rel_q8, gif_off, 0, 0))
        if f_rows:
            slab[_M_FDESC:_M_FDESC + n_docs * 48].view(torch.int32).copy_(torch.tensor(f_rows, dtype=torch.int32).reshape(-1))
        slab[_M_AMETA:_M_AMETA + len(d_rows) * 4].view(torch.int32).copy_(torch.tensor(d_rows, dtype=torch.int32))
        self._batch_ndocs, self._batch_text = n_docs, False
        return View(_OFF_RAW, (n_raw,), (1,), "u8"), self.arena.mtl_buf, View(_M_FDESC, (n_docs, 12), (48, 4), "i32"), self.arena.mtl_buf

    def pin_closures(self, closures: list[DeclaredClosure], *, r_ord_offset: int = 0) -> tuple[View, int, View, int]:
        n_docs, f_rows, d_rows, chunks, pro_buf, cur_s, has_txt = len(closures), [], [len(closures), 0, 0, 0], [], bytearray(), 0, False
        for d, cl in enumerate(closures):
            pro_b, _, h_txt, _ = build_closure_prologue(cl, raw_gif=False)
            has_txt = has_txt or h_txt; p_off = len(pro_buf); pro_buf.extend(pro_b); s_lo = len(f_rows)
            rel_q8 = max(1, min(255, round(float(cl.release_fraction) * 256))) if float(cl.release_fraction) >= 0.0 else 0
            f_roots = [r for r in cl.roots if isinstance(r, FieldRoot)]
            for r_local, fr in enumerate(f_roots):
                r_ord = r_ord_offset + r_local; sr = int(fr.s_rank); t = fr.frames
                nf, ch, cw, c_tot = (int(t.shape[0]), int(t.shape[1]), int(t.shape[2]), int(t.shape[3])) if sr == 2 else (int(t.shape[0]), 1, int(t.shape[1]), int(t.shape[2]))
                ach = bool(fr.chirplet) and nf > 1; mcap = max(1, min(32 if ach else 64, int(fr.arrival_window)))
                use_yc = bool(fr.ycocg) and c_tot in (3, 4); n_cb = (c_tot + 3) // 4
                bprio = 1 if fr.requires else 0
                for cblk in range(n_cb):
                    c0 = cblk * 4; c_in = min(4, c_tot - c0)
                    sub = t[..., c0:c0 + c_in] if n_cb > 1 else t
                    t16 = sub.to(torch.int16).contiguous().reshape(-1)
                    flg = (0 if use_yc else 1) | ((int(fr.quant_shift) & 7) << 1) | ((max(0, int(fr.deadzone)) & 0xFFF) << 4) | ((1 << 16) if ach else 0) | ((int(fr.chirp_rate_idx) & 7) << 17) | ((1 << 20) if fr.windowed_ola else 0)
                    f8 = (int(fr.time_base[0]) & 0xFFFF) | (d << 16)
                    f9 = (int(fr.time_base[1]) & 0xFFFF) | ((r_ord & 0xFFF) << 16) | ((cblk & 0xF) << 28)
                    f10 = rel_q8 | ((bprio & 0xFF) << 8)
                    f_rows.append((cur_s, nf, ch, cw, c_in, sr, mcap, flg, f8, f9, f10, 0))
                    chunks.append(t16); cur_s += int(t16.numel())
            d_rows.extend((p_off, len(pro_b), s_lo, len(f_rows), rel_q8, -1, 0, 0))
        slab = self.arena.slab_u8
        if pro_buf: slab[_OFF_PROPOOL:_OFF_PROPOOL + len(pro_buf)].copy_(torch.frombuffer(pro_buf, dtype=torch.uint8))
        if cur_s: slab[_OFF_SAMPLES:_OFF_SAMPLES + cur_s * 2].view(torch.int16).copy_(chunks[0] if len(chunks) == 1 else torch.cat(chunks))
        if f_rows: slab[_M_FDESC:_M_FDESC + len(f_rows) * 48].view(torch.int32).copy_(torch.tensor(f_rows, dtype=torch.int32).reshape(-1))
        slab[_M_AMETA:_M_AMETA + len(d_rows) * 4].view(torch.int32).copy_(torch.tensor(d_rows, dtype=torch.int32))
        self._batch_ndocs, self._batch_text = n_docs, has_txt
        return View(_OFF_SAMPLES, (cur_s,), (2,), "i16"), self.arena.mtl_buf, View(_M_FDESC, (len(f_rows), 12), (48, 4), "i32"), self.arena.mtl_buf

    def encode_field_batch(self, _in_view: View, _im: int, fdesc_view: View, _fm: int, vocab: VocabTables | None = None, want_ids: bool = True, rounds: int = 1, *, any_gif: bool = True) -> EncodedBatch:
        s_count, n_docs, has_txt = fdesc_view.shape[0], getattr(self, "_batch_ndocs", fdesc_view.shape[0]), getattr(self, "_batch_text", False)
        if n_docs == 0:
            z8, z16, z32 = torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.uint16), torch.zeros((0, 2), dtype=torch.int32)
            return EncodedBatch(z8, z32, torch.empty(0, dtype=torch.int32), torch.zeros((0, 4), dtype=torch.int32), z16, z16, torch.zeros((0, 3), dtype=torch.int32), 0, 0, 0.0)
        ab, ane_in_b, ane_in_o = self.arena.mtl_buf, (self.arena.ane_in_mtl or self.arena.mtl_buf), (0 if self.arena.ane_in_mtl else _OFF_TPOOL)
        if want_ids and vocab is not None: self.pin_vocab(vocab)
        self.arena.slab_u8[_M_FT:_M_FT + 36].view(torch.int32).copy_(torch.tensor([s_count, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32))
        hdr_sm = torch.tensor([0, 0, n_docs, 0], dtype=torch.int32)
        self.arena.slab_u8[_M_SMETA:_M_SMETA + 16].view(torch.int32).copy_(hdr_sm); self.arena.slab_u8[_M_SMETA + 0x80000:_M_SMETA + 0x80010].view(torch.int32).copy_(hdr_sm)
        lzw_warps, cbs, mapped_reqs, ane_planes, ev_a, ev_b = min(1280, max(32, max(1, s_count) * 16)), [], [], 0, [], []
        fscan_v, t0, pool = ((ab, _OFF_RAW), (ab, _M_FDESC), (ab, _M_COUNTS), (ab, _M_FT), (ab, _M_TTAB), (ab, _M_ATAB), (ab, _M_STAB), (ab, _M_WDOFF), (ab, _M_CTAB)), time.perf_counter(), self._objc.objc_autoreleasePoolPush()
        try:
            for r_idx in range(rounds):
                sl = r_idx & 1; w_o, ws_o, sp_o, sm_o, db_o = _OFF_WIRE + sl * 0x04000000, _OFF_WSCOPE + sl * 0x08000000, _OFF_SPANS + sl * 0x01000000, _M_SMETA + sl * 0x80000, _M_KR + sl * 0x80000
                ind_c, iq_o = _M_IND + 112, _M_IND + 80 + sl * 16
                cb0 = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
                if r_idx > 0 or self._ev_counter > 0:
                    self._call(None, cb0, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev_a[r_idx - 1] if r_idx > 0 else self._ev_counter)
                if r_idx >= 2 and ev_b: self._call(None, cb0, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev_b[r_idx - 2])
                enc0 = self._call(ctypes.c_void_p, cb0, b"computeCommandEncoder")
                if r_idx == 0 and s_count > 0:
                    self._dispatch(enc0, "field_scan", fscan_v, (s_count + 31) // 32, 32); self._barrier(enc0)
                    self._dispatch(enc0, "scan_counts", ((ab, _M_COUNTS), (ab, _M_FT), (ab, _M_IND)), 1, 32); self._barrier(enc0)
                    self._dispatch(enc0, "field_scan", fscan_v, (s_count + 31) // 32, 32); self._barrier(enc0)
                self._dispatch(enc0, "round_reset", ((ab, _M_FT), (ab, _OFF_TOUT), (ab, _OFF_EQ), (ab, _OFF_DPOOL), (ab, _OFF_LLGRID)), 512, 32); self._barrier(enc0)
                if s_count > 0:
                    if any_gif:
                        self._dispatch_indirect(enc0, "lzw_deframe", ((ab, _OFF_RAW), (ab, _M_FT), (ab, _OFF_PAY), (ab, _OFF_EQ)), ab, _M_IND, 32); self._barrier(enc0)
                        self._dispatch(enc0, "lzw_decode", ((ab, _OFF_RAW), (ab, _OFF_PAY), (ab, _M_FT), (ab, _OFF_EQ), (ab, _M_P0), (ab, _OFF_PIX), (ab, _OFF_SCR)), lzw_warps, 32); self._barrier(enc0)
                        self._dispatch(enc0, "lzw_decode", ((ab, _OFF_RAW), (ab, _OFF_PAY), (ab, _M_FT), (ab, _OFF_EQ), (ab, _M_P1), (ab, _OFF_PIX), (ab, _OFF_SCR)), lzw_warps, 32); self._barrier(enc0)
                    self._dispatch_indirect(enc0, "nd_sample_roll", ((ab, _OFF_RAW), (ab, _OFF_SAMPLES), (ab, _M_FDESC), (ab, _M_FT), (ab, _OFF_PIX), (ab, _M_COUNTS), (ab, _M_TTAB), (ab, _M_ATAB), (ab, _OFF_WORK), (ab, _OFF_EPOOL), (ab, _OFF_DIRTY), (ab, _OFF_TOUT)), ab, _M_IND + 12, 32); self._barrier(enc0)
                    self._dispatch_indirect(enc0, "nd_haar_fold", ((ab, _M_P0), (ab, _M_FDESC), (ab, _M_COUNTS), (ab, _M_FT), (ab, _M_TTAB), (ab, _M_ATAB), (ab, _OFF_DIRTY), (ab, _M_WDOFF), (ab, _OFF_EPOOL), (ab, _OFF_DPOOL), (ab, _OFF_LLGRID)), ab, _OFF_TOUT + 4, 32); self._barrier(enc0)
                    self._dispatch_indirect(enc0, "nd_haar_fold", ((ab, _M_P1), (ab, _M_FDESC), (ab, _M_COUNTS), (ab, _M_FT), (ab, _M_TTAB), (ab, _M_ATAB), (ab, _OFF_DIRTY), (ab, _M_WDOFF), (ab, _OFF_EPOOL), (ab, _OFF_DPOOL), (ab, _OFF_LLGRID)), ab, _M_IND, 32); self._barrier(enc0)
                    self._dispatch_indirect(enc0, "pack_stage_cca3", ((ab, _OFF_DPOOL), (ab, _M_FDESC), (ab, _M_ATAB), (ab, _M_STAB), (ab, _M_CTAB), (ab, _M_FT), (ab, _OFF_PYR), (ab, _OFF_TPOOL), (ab, _OFF_TOUT)), ab, _M_IND + 36, 32); self._barrier(enc0)
                sl_v = lambda p_off: ((ab, _M_FDESC), (ab, _M_COUNTS), (ab, _M_FT), (ab, _M_ATAB), (ab, _M_STAB), (ab, p_off), (ab, _M_AMETA), (ab, _OFF_TPOOL), (ab, _OFF_PYR), (ab, db_o), (ab, sm_o), (ab, w_o))
                self._dispatch(enc0, "stream_layout", sl_v(_M_P0), n_docs, 32); self._barrier(enc0)
                self._dispatch(enc0, "stream_layout", sl_v(_M_P1), 1, 32); self._barrier(enc0)
                self._dispatch(enc0, "stream_layout", sl_v(_M_P2), n_docs, 32); self._barrier(enc0)
                if s_count > 0:
                    self._dispatch_indirect(enc0, "pack_streams", ((ab, _M_FT), (ab, _OFF_PYR), (ab, db_o), (ab, _OFF_TPOOL), (ab, w_o), (ane_in_b, ane_in_o)), ab, _M_IND + 36, 32)
                if want_ids and vocab is not None:
                    ev0, ev1, ev2 = self._ev_counter + 1, self._ev_counter + 2, self._ev_counter + 3
                    self._call(None, enc0, b"endEncoding"); self._call(None, cb0, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev0); self._call(None, cb0, b"commit"); cbs.append(cb0); ev_a.append(ev0)
                    fw_ok, req_h = (self._enqueue_ane_fw2fw(ev0, ev1) if rounds > 1 else (False, 0))
                    w_ev = ev1 if fw_ok else ev0
                    if fw_ok: ane_planes += 1; mapped_reqs.append(req_h)
                    cb1 = self._call(ctypes.c_void_p, self.queue_b, b"commandBuffer")
                    self._call(None, cb1, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev0)
                    if r_idx > 0: self._call(None, cb1, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev_b[r_idx - 1])
                    enc1 = self._call(ctypes.c_void_p, cb1, b"computeCommandEncoder")
                    for p_off, grp in ((_M_P0, n_docs), (_M_P1, 1), (_M_P2, n_docs)):
                        self._dispatch(enc1, "cca3_scan", ((ab, w_o), (ab, db_o), (ab, _OFF_VMETA), (ab, p_off), (ab, sm_o), (ab, ws_o), (ab, sp_o), (ab, ind_c)), grp, 32); self._barrier(enc1)
                    if has_txt and vocab.method in (3, 4) and rounds == 1:
                        w1, ws1, sp1, sm1 = _OFF_WIRE + 0x04000000, _OFF_WSCOPE + 0x08000000, _OFF_SPANS + 0x01000000, _M_SMETA + 0x80000
                        lv = lambda p_off: ((ab, w_o), (ab, ws_o), (ab, sp_o), (ab, _M_LANDBMP), (ab, _OFF_VMETA), (ab, p_off), (ab, sm_o), (ab, _M_CTAB), (ab, w1), (ab, ws1), (ab, sp1), (ab, sm1), (ab, ind_c))
                        self._dispatch_indirect(enc1, "utf8_land_mark", lv(_M_P0), ab, ind_c, 32); self._barrier(enc1)
                        self._dispatch(enc1, "utf8_land_mark", lv(_M_P1), n_docs, 32); self._barrier(enc1)
                        self._dispatch(enc1, "utf8_land_mark", lv(_M_P2), 1, 32); self._barrier(enc1)
                        self._dispatch_indirect(enc1, "utf8_land_mark", lv(_M_P3), ab, ind_c + 12, 32); self._barrier(enc1)
                        self._encode_viterbi_tail(enc1, n_docs, w1, ws1, sp1, sm1, ind_c + 24, iq_o); sm_tok_slot = 1
                    else:
                        self._encode_viterbi_tail(enc1, n_docs, w_o, ws_o, sp_o, sm_o, ind_c + 12, iq_o); sm_tok_slot = sl
                    self._call(None, enc1, b"endEncoding")
                    if fw_ok: self._call(None, cb1, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, w_ev)
                    self._call(None, cb1, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, ev2); self._call(None, cb1, b"commit")
                    if not fw_ok and self.ane_model and self._ane_sync_req:
                        err = ctypes.c_void_p(0); ane_planes += int(bool(self._call(ctypes.c_bool, self.ane_model, b"evaluateWithQoS:options:request:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, self._empty_d, self._ane_sync_req, ctypes.byref(err))))
                    cbs.append(cb1); ev_b.append(ev2); self._ev_counter = ev2
                else:
                    sm_tok_slot = sl
                    self._ev_counter += 1; self._call(None, enc0, b"endEncoding"); self._call(None, cb0, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter); self._call(None, cb0, b"commit"); cbs.append(cb0); ev_a.append(self._ev_counter)
            self._call(None, cbs[-1], b"waitUntilCompleted"); elapsed = time.perf_counter() - t0
            for req_h in mapped_reqs:
                self._call(None, self.ane_client, b"unmapIOSurfacesWithModel:request:", (ctypes.c_void_p, ctypes.c_void_p), self.ane_inner, req_h); self._cf.CFRelease(req_h)
        finally:
            self._objc.objc_autoreleasePoolPop(pool)
        lsl = (rounds - 1) & 1; sm_f, sp_f, w_f, db_f = _M_SMETA + sm_tok_slot * 0x80000, _OFF_SPANS + lsl * 0x01000000, _OFF_WIRE + lsl * 0x04000000, _M_KR + lsl * 0x80000
        slab = self.arena.slab_u8; sm_hdr = slab[sm_f:sm_f + 16].view(torch.int32)
        n_spans_out, total_toks = int(sm_hdr[1].item()), int(sm_hdr[3].item())
        d_rows = slab[db_f:db_f + n_docs * 16].view(torch.int32).reshape(n_docs, 4)
        s_bounds = d_rows[:, :2].contiguous(); p_cuts = d_rows[:, 2].contiguous()
        total_wire = int((d_rows[-1, 0] + d_rows[-1, 1]).item()) if n_docs else 0
        spans_out = slab[sp_f:sp_f + n_spans_out * 16].view(torch.int32).reshape(n_spans_out, 4) if n_spans_out else torch.zeros((0, 4), dtype=torch.int32)
        wire_v = View(w_f, (total_wire,), (1,), "u8").tensor(self.arena)
        if want_ids and vocab is not None:
            ids_v, sc_v = View(_OFF_IDS, (total_toks,), (2,), "u16").tensor(self.arena), View(_OFF_SCOPES, (total_toks,), (2,), "u16").tensor(self.arena)
            ib_v = slab[_M_IBOUNDS:_M_IBOUNDS + n_docs * 16].view(torch.int32).reshape(n_docs, 4)[:, :3].contiguous()
        else:
            ids_v = sc_v = torch.empty(0, dtype=torch.uint16); ib_v = torch.zeros((n_docs, 3), dtype=torch.int32)
        return EncodedBatch(wire_v, s_bounds, p_cuts, spans_out, ids_v, sc_v, ib_v, ane_planes, rounds, elapsed)

    def _encode_spans_viterbi_chunk(self, wire_u8: torch.Tensor, sp: torch.Tensor, wscope_u16: torch.Tensor | None, vocab: VocabTables, rounds: int = 1, *, count_only: bool = False) -> tuple[torch.Tensor, torch.Tensor, float]:
        w_len, n_sp = int(wire_u8.numel()), int(sp.shape[0]); self.pin_vocab(vocab); slab = self.arena.slab_u8
        slab[_OFF_WIRE:_OFF_WIRE + w_len].copy_(wire_u8)
        if wscope_u16 is not None: slab[_OFF_WSCOPE:_OFF_WSCOPE + w_len * 2].view(torch.uint16).copy_(wscope_u16)
        elif not count_only: slab[_OFF_WSCOPE:_OFF_WSCOPE + w_len * 2].zero_()
        slab[_M_SMETA:_M_SMETA + 32].view(torch.int32).copy_(torch.tensor([w_len, n_sp, 1, 0, 0, w_len, 0, n_sp], dtype=torch.int32))
        slab[_M_IND + 48:_M_IND + 60].view(torch.int32).copy_(torch.tensor([n_sp, 1, 1], dtype=torch.int32))
        sp_flat = slab[_OFF_SPANS:_OFF_SPANS + n_sp * 16].view(torch.int32).reshape(n_sp, 4); sp_flat.copy_(sp); sp_flat[:, 3] &= -1073741824
        cbs, t0, pool = [], time.perf_counter(), self._objc.objc_autoreleasePoolPush()
        try:
            for r_idx in range(rounds):
                cb = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
                if r_idx > 0 or self._ev_counter > 0: self._call(None, cb, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter)
                enc = self._call(ctypes.c_void_p, cb, b"computeCommandEncoder"); self._encode_viterbi_tail(enc, 1, _OFF_WIRE, _OFF_WSCOPE, _OFF_SPANS, _M_SMETA, _M_IND + 48, _M_IND + 80)
                self._call(None, enc, b"endEncoding"); self._ev_counter += 1
                self._call(None, cb, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter); self._call(None, cb, b"commit"); cbs.append(cb)
            self._call(None, cbs[-1], b"waitUntilCompleted"); dt = time.perf_counter() - t0
        finally:
            self._objc.objc_autoreleasePoolPop(pool)
        tot = int(slab[_M_SMETA:_M_SMETA + 16].view(torch.int32)[3].item())
        ids_c = slab[_OFF_IDS:_OFF_IDS + tot * 2].view(torch.uint16).clone()
        return (ids_c, torch.empty(0, dtype=torch.uint16), dt) if count_only else (ids_c, slab[_OFF_SCOPES:_OFF_SCOPES + tot * 2].view(torch.uint16).clone(), dt)

    def encode_spans_viterbi(self, wire_u8: torch.Tensor, spans_i32: torch.Tensor, wscope_u16: torch.Tensor | None, vocab: VocabTables, rounds: int = 1, *, count_only: bool = False) -> tuple[torch.Tensor, torch.Tensor, float]:
        w_len, sp = int(wire_u8.numel()), spans_i32.to(torch.int32).contiguous().reshape(-1, 4); n_sp = int(sp.shape[0])
        if w_len == 0 or n_sp == 0: z = torch.empty(0, dtype=torch.uint16); return z, z, 0.0
        if n_sp <= 450_000 and w_len <= 16_000_000 and (n_sp + (int(sp[:, 1].sum().item()) >> 8)) <= 600_000:
            return self._encode_spans_viterbi_chunk(wire_u8, sp, wscope_u16, vocab, rounds, count_only=count_only)
        if int(sp[:, 1].max().item()) > 12_000_000:
            phi, ml, rev, rows = (vocab.pair_tab[:, 1] >> 16).tolist(), vocab.max_len, (vocab.method == 1), []
            for wo, wl, flg, spr in sp.tolist():
                while wl > 12_000_000:
                    x0 = wo + ((12_000_000 - ml - 1) & ~255); wb = wire_u8[x0 - ml:x0 + 512 + ml].tolist(); b0 = x0 - ml
                    cut = next((x0 + k for k in range(512) if all(phi[(wb[(x0 + k + d - 1 - b0) if rev else (x0 + k - d - b0)] << 8) | wb[(x0 + k + d - 2 - b0) if rev else (x0 + k - d + 1 - b0)]] <= d for d in range(1, ml))), x0)
                    rows.append((wo, cut - wo, flg, spr)); wl -= (cut - wo); wo = cut
                if wl > 0: rows.append((wo, wl, flg, spr))
            sp = torch.tensor(rows, dtype=torch.int32); n_sp = int(sp.shape[0])
        ids_l, sc_l, dt_s, i = [], [], 0.0, 0
        while i < n_sp:
            j = min(n_sp, i + 450_000)
            while j > i + 1:
                sub = sp[i:j]; lo_b, hi_b = int(sub[:, 0].min().item()), int((sub[:, 0] + sub[:, 1]).max().item())
                if (hi_b - lo_b) <= 16_000_000 and ((j - i) + (int(sub[:, 1].sum().item()) >> 8)) <= 600_000: break
                j = i + max(1, (j - i) // 2)
            sub = sp[i:j].clone(); lo_b, hi_b = int(sub[:, 0].min().item()), int((sub[:, 0] + sub[:, 1]).max().item()); sub[:, 0] -= lo_b
            ci, cs, dt = self._encode_spans_viterbi_chunk(wire_u8[lo_b:hi_b], sub, None if wscope_u16 is None else wscope_u16[lo_b:hi_b], vocab, rounds, count_only=count_only)
            ids_l.append(ci); sc_l.append(cs); dt_s += dt; i = j
        return torch.cat(ids_l), (torch.empty(0, dtype=torch.uint16) if count_only else torch.cat(sc_l)), dt_s

    def _encode_wires_chunk(self, wires: list[bytes], vocab: VocabTables, release_bytes: list[int] | None = None, *, count_only: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        s_count = len(wires)
        if s_count == 0:
            z16 = torch.empty(0, dtype=torch.uint16); return z16, z16, torch.zeros((0, 3), dtype=torch.int32), 0.0
        joined = b"".join(wires); n_raw = len(joined)
        if n_raw == 0:
            z16 = torch.empty(0, dtype=torch.uint16); return z16, z16, torch.zeros((s_count, 3), dtype=torch.int32), 0.0
        self.pin_vocab(vocab); ab, slab = self.arena.mtl_buf, self.arena.slab_u8
        slab[_OFF_WIRE:_OFF_WIRE + n_raw].copy_(torch.frombuffer(bytearray(joined), dtype=torch.uint8))
        docs, cur = [], 0
        for i, w in enumerate(wires):
            rel = int(release_bytes[i]) if (release_bytes is not None and i < len(release_bytes)) else 0
            docs.append((cur, len(w), max(0, rel), 0)); cur += len(w)
        slab[_M_FDESC:_M_FDESC + s_count * 16].view(torch.int32).copy_(torch.tensor(docs, dtype=torch.int32).reshape(-1))
        sm0, sm1, sp0, sp1 = _M_SMETA, _M_SMETA + 0x80000, _OFF_SPANS, _OFF_SPANS + 0x01000000
        w1, ws1, ind_c, iq_o = _OFF_WIRE + 0x04000000, _OFF_WSCOPE + 0x08000000, _M_IND + 112, _M_IND + 80
        slab[sm0:sm0 + 16].view(torch.int32).copy_(torch.tensor([0, 0, s_count, 0], dtype=torch.int32))
        t0, pool = time.perf_counter(), self._objc.objc_autoreleasePoolPush()
        try:
            cb = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
            if self._ev_counter > 0: self._call(None, cb, b"encodeWaitForEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter)
            enc = self._call(ctypes.c_void_p, cb, b"computeCommandEncoder")
            for p_off, grp in ((_M_P0, s_count), (_M_P1, 1), (_M_P2, s_count)):
                self._dispatch(enc, "cca3_scan", ((ab, _OFF_WIRE), (ab, _M_FDESC), (ab, _OFF_VMETA), (ab, p_off), (ab, sm0), (ab, _OFF_WSCOPE), (ab, sp0), (ab, ind_c)), grp, 32); self._barrier(enc)
            if vocab.method in (3, 4):
                lv = lambda p_off: ((ab, _OFF_WIRE), (ab, _OFF_WSCOPE), (ab, sp0), (ab, _M_LANDBMP), (ab, _OFF_VMETA), (ab, p_off), (ab, sm0), (ab, _M_CTAB), (ab, w1), (ab, ws1), (ab, sp1), (ab, sm1), (ab, ind_c))
                self._dispatch_indirect(enc, "utf8_land_mark", lv(_M_P0), ab, ind_c, 32); self._barrier(enc)
                self._dispatch(enc, "utf8_land_mark", lv(_M_P1), s_count, 32); self._barrier(enc)
                self._dispatch(enc, "utf8_land_mark", lv(_M_P2), 1, 32); self._barrier(enc)
                self._dispatch_indirect(enc, "utf8_land_mark", lv(_M_P3), ab, ind_c + 12, 32); self._barrier(enc)
                self._encode_viterbi_tail(enc, s_count, w1, ws1, sp1, sm1, ind_c + 24, iq_o); sm_f = sm1
            else:
                self._encode_viterbi_tail(enc, s_count, _OFF_WIRE, _OFF_WSCOPE, sp0, sm0, ind_c + 12, iq_o); sm_f = sm0
            self._call(None, enc, b"endEncoding"); self._ev_counter += 1
            self._call(None, cb, b"encodeSignalEvent:value:", (ctypes.c_void_p, ctypes.c_uint64), self.shared_ev, self._ev_counter); self._call(None, cb, b"commit")
            self._call(None, cb, b"waitUntilCompleted"); dt = time.perf_counter() - t0
        finally:
            self._objc.objc_autoreleasePoolPop(pool)
        tot = int(slab[sm_f:sm_f + 16].view(torch.int32)[3].item())
        if count_only: return slab[_OFF_IDS:_OFF_IDS + tot * 2].view(torch.uint16), torch.empty(0, dtype=torch.uint16), torch.empty((0, 3), dtype=torch.int32), dt
        ib = slab[_M_IBOUNDS:_M_IBOUNDS + s_count * 16].view(torch.int32).reshape(s_count, 4)[:, :3].clone()
        return slab[_OFF_IDS:_OFF_IDS + tot * 2].view(torch.uint16).clone(), slab[_OFF_SCOPES:_OFF_SCOPES + tot * 2].view(torch.uint16).clone(), ib, dt

    def encode_wires_batch(self, wires: list[bytes], vocab: VocabTables, release_bytes: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        cap = 1_800_000 if vocab.method in (3, 4) else (8_000_000 if vocab.max_len > 16 else 24_000_000)
        if len(wires) <= 8192 and sum(map(len, wires)) <= cap: return self._encode_wires_chunk(wires, vocab, release_bytes)
        ids_l, sc_l, ib_l, dt_s, toff, i, n = [], [], [], 0.0, 0, 0, len(wires)
        while i < n:
            j, cb = i, 0
            while j < n and (j - i) < 8192 and (cb == 0 or cb + len(wires[j]) <= cap): cb += len(wires[j]); j += 1
            c_ids, c_sc, c_ib, dt = self._encode_wires_chunk(wires[i:j], vocab, release_bytes[i:j] if release_bytes is not None else None)
            if toff and c_ib.numel(): c_ib[:, 0] += toff
            toff += int(c_ids.numel()); dt_s += dt; ids_l.append(c_ids); sc_l.append(c_sc); ib_l.append(c_ib); i = j
        return torch.cat(ids_l), torch.cat(sc_l), torch.cat(ib_l), dt_s

    def prepare_marked_wire_spans(self, wires: list[bytes], atom_vt: VocabTables) -> tuple[bytes, list[tuple[int, int, int, int]]]:
        raw_parts, sp_all, w_off, i, n, cap = [], [], 0, 0, len(wires), (1_500_000 if atom_vt.method in (3, 4) else 8_000_000)
        with self._lock:
            slab, (sm_o, w_o, sp_o) = self.arena.slab_u8, ((_M_SMETA + 0x80000, _OFF_WIRE + 0x04000000, _OFF_SPANS + 0x01000000) if atom_vt.method in (3, 4) else (_M_SMETA, _OFF_WIRE, _OFF_SPANS))
            while i < n:
                j, cb = i, 0
                while j < n and (j - i) < 4096 and (cb == 0 or cb + len(wires[j]) <= cap): cb += len(wires[j]); j += 1
                self._encode_wires_chunk(wires[i:j], atom_vt, count_only=True); i = j
                w_tot, n_sp = slab[sm_o:sm_o + 8].view(torch.int32).tolist()
                if w_tot > 0 and n_sp > 0:
                    raw_parts.append(tensor_bytes(slab[w_o:w_o + w_tot])); sp_all.extend((r[0] + w_off, r[1], r[2], 0) for r in slab[sp_o:sp_o + n_sp * 16].view(torch.int32).reshape(n_sp, 4).tolist() if r[1] > 0); w_off += w_tot
        return b"".join(raw_parts), sp_all

_ENGINE: AppleTileEngine | None = None
_VOCAB_CACHE: dict[int, VocabTables] = {}

def default_engine() -> AppleTileEngine:
    global _ENGINE
    if _ENGINE is None:
        root = Path(__file__).resolve().parents[3]
        lp = next((p for p in (Path(os.environ.get("CCCTOK_METALLIB", "")), root / ".venv/lib/.tile_build/ccctok_fused.metallib", root / "build/ccctok_fused.metallib") if p.is_file()), None)
        if lp is None: raise FileNotFoundError("ccctok_fused.metallib not built; run sh src/data/build_tile_device.sh .venv/lib/.tile_build")
        _ENGINE = AppleTileEngine(lp)
    return _ENGINE

def get_vocab_tables(v: VocabTables | bytes) -> VocabTables:
    if isinstance(v, VocabTables) or hasattr(v, "piece_deltas"): return v
    k = hash(v); vt = _VOCAB_CACHE.get(k)
    if vt is None: vt = _VOCAB_CACHE[k] = pack_ccv1_tables(bytes(v))
    return vt

def _closure_frame_sample_cost(cl: DeclaredClosure) -> tuple[int, int, int]:
    nf = ns = p_bytes = 0
    for r in cl.roots:
        if isinstance(r, FieldRoot):
            c_tot = int(r.frames.shape[-1]); n_cb = (c_tot + 3) // 4
            nf += int(r.frames.shape[0]) * n_cb; ns += int(r.frames.numel())
        elif isinstance(r, ByteRoot):
            p_bytes += len(r.payload) + 64
    return nf, ns, p_bytes + len(cl.meta) + 128

def _encode_giant_closure(eng: AppleTileEngine, cl: DeclaredClosure) -> tuple[bytes, int]:
    pro_b, _, _, _ = build_closure_prologue(cl, raw_gif=False)
    f_roots, buckets = [r for r in cl.roots if isinstance(r, FieldRoot)], [bytearray() for _ in range(32)]
    i, n = 0, len(f_roots)
    while i < n:
        j, nf, ns = i, 0, 0
        while j < n:
            rj = f_roots[j]; fj, sj = int(rj.frames.shape[0]) * ((int(rj.frames.shape[-1]) + 3) // 4), int(rj.frames.numel())
            if j > i and (nf + fj > 28_000 or ns + sj > 24_000_000): break
            nf += fj; ns += sj; j += 1
        with eng._lock:
            sv, sm, fv, fm = eng.pin_closures([DeclaredClosure(cl.kind4, b"", tuple(f_roots[i:j]), -1.0)], r_ord_offset=i)
            eng.encode_field_batch(sv, sm, fv, fm, vocab=None, want_ids=False, rounds=1, any_gif=False)
            slab = eng.arena.slab_u8; nlv = int(slab[_M_FT:_M_FT + 36].view(torch.int32)[8].item())
            if nlv > 0:
                lt = slab[_OFF_PYR:_OFF_PYR + nlv * 16].view(torch.int32).reshape(nlv, 4); nz = lt[lt[:, 1] > 0]
                tp_b = tensor_bytes(slab[_OFF_TPOOL:_OFF_TPOOL + int(slab[_OFF_TOUT:_OFF_TOUT + 4].view(torch.int32)[0].item())])
                for poff, el, pk, _ in nz[torch.argsort(nz[:, 3], stable=True)].tolist(): buckets[pk & 0xFF].extend(tp_b[poff:poff + el])
        i = j
    out = bytearray(pro_b)
    for b_arr in buckets: out.extend(b_arr)
    out.extend(b"\x00\x00")
    rcut = max(len(pro_b), int(len(pro_b) + (len(out) - 2 - len(pro_b)) * float(cl.release_fraction))) if float(cl.release_fraction) > 0.0 else 0
    return bytes(out), rcut

def _attach_post_roots(cl: DeclaredClosure, wire: bytes, cut: int) -> tuple[bytes, int]:
    from src.data.ccctok import SPEC_S8, _append_byte_root, _partition_closure_byte_roots
    _, post = _partition_closure_byte_roots(cl)
    if not post: return wire, cut
    b = bytearray(wire[:-2] if wire.endswith(b"\x00\x00") else wire); pcut = len(b)
    for br in post: _append_byte_root(b, br, inh_spec=SPEC_S8, as_bare_root=False)
    b.extend(b"\x00\x00"); return bytes(b), (cut if cut > 0 else pcut)

def encode_closures_fused(closures: list[DeclaredClosure], *, eng: AppleTileEngine | None = None) -> list[tuple[bytes, int]]:
    if not closures: return []
    engine, out, q_idx, q_cls, q_nf, q_ns, q_pb = eng or default_engine(), [(b"", 0)] * len(closures), [], [], 0, 0, 0
    def flush() -> None:
        nonlocal q_nf, q_ns, q_pb
        if not q_cls: return
        with engine._lock:
            sv, sm, fv, fm = engine.pin_closures(q_cls)
            res = engine.encode_field_batch(sv, sm, fv, fm, vocab=None, want_ids=False, rounds=1, any_gif=False)
            wb, sb, pc = tensor_bytes(res.ccc_wire), res.stream_bounds.tolist(), res.prompt_cuts.tolist()
        for k, dst_i in enumerate(q_idx): out[dst_i] = _attach_post_roots(closures[dst_i], wb[sb[k][0]:sb[k][0] + sb[k][1]], pc[k])
        q_idx.clear(); q_cls.clear(); q_nf = q_ns = q_pb = 0
    for idx, cl in enumerate(closures):
        if not any(isinstance(r, FieldRoot) for r in cl.roots): out[idx] = encode_closure(cl); continue
        nf, ns, pb = _closure_frame_sample_cost(cl)
        if nf > 28_000 or ns > 28_000_000 or pb > 12_000_000: flush(); out[idx] = _attach_post_roots(cl, *_encode_giant_closure(engine, cl)); continue
        if q_cls and (len(q_cls) >= 64 or q_nf + nf > 28_000 or q_ns + ns > 24_000_000 or q_pb + pb > 12_000_000): flush()
        q_idx.append(idx); q_cls.append(cl); q_nf += nf; q_ns += ns; q_pb += pb
    flush(); return out

def encode_cc01_field_fused(frames: torch.Tensor, *, s_rank: int = 2, time_base: tuple[int, int] = (1, 100), arrival_window: int = 16, quant_shift: int = 0, deadzone: int = 0, ycocg: bool = False, release_fraction: float | None = None, chirplet: bool = True, chirp_rate_idx: int = 1, windowed_ola: bool = False) -> tuple[bytes, int, bool]:
    cl = DeclaredClosure(CC01_TAG, b"", (FieldRoot(CC01_TAG, frames, b"", int(s_rank), (int(time_base[0]), int(time_base[1])), int(arrival_window), int(quant_shift), int(deadzone), bool(ycocg), bool(chirplet), int(chirp_rate_idx), bool(windowed_ola)),), -1.0 if release_fraction is None else float(release_fraction))
    wire, cut = encode_closures_fused([cl])[0]; return wire, cut, len(wire) > len(build_closure_prologue(cl, raw_gif=False)[0]) + 2

def tokenize_gif_field_fused(data: bytes, *, cuts: bool = False, arrival_window: int = 16, release_fraction: float = -1.0, chirplet: bool = True, chirp_rate_idx: int = 1, quant_shift: int = 0, deadzone: int = 0):
    eng = default_engine()
    with eng._lock:
        res = eng.encode_field_batch(*eng.pin_gif_corpus([bytes(data)], arrival_window=arrival_window, release_fraction=release_fraction, chirplet=chirplet, chirp_rate_idx=chirp_rate_idx, quant_shift=quant_shift, deadzone=deadzone), vocab=None, want_ids=False, rounds=1, any_gif=True)
        wire, cut = tensor_bytes(res.ccc_wire), int(res.prompt_cuts[0].item())
    return (wire, cut) if float(release_fraction) >= 0.0 else ((wire, [(0, len(wire))]) if cuts else wire)

def tokenize_gif_ids_fused(data: bytes, vocab_or_bytes: VocabTables | bytes, *, cuts: bool = False, arrival_window: int = 16, chirplet: bool = True, chirp_rate_idx: int = 1, quant_shift: int = 0, deadzone: int = 0):
    eng, vt = default_engine(), get_vocab_tables(vocab_or_bytes)
    with eng._lock:
        res = eng.encode_field_batch(*eng.pin_gif_corpus([bytes(data)], arrival_window=arrival_window, chirplet=chirplet, chirp_rate_idx=chirp_rate_idx, quant_shift=quant_shift, deadzone=deadzone), vocab=vt, want_ids=True, rounds=1, any_gif=True)
        ids_b, sc_b, nt = tensor_bytes(res.ids_u16), tensor_bytes(res.scopes_u16), res.ids_u16.numel()
    return (ids_b, sc_b, [(0, nt)]) if cuts else (ids_b, sc_b)

def encode_wires_batch_fused(wires: list[bytes], vocab_or_bytes: VocabTables | bytes, release_bytes: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    eng = default_engine()
    with eng._lock: return eng.encode_wires_batch([bytes(w) for w in wires], get_vocab_tables(vocab_or_bytes), release_bytes)

def encode_wire_to_ids_fused(wire: bytes, vocab_or_bytes: VocabTables | bytes, release_byte: int | None = None):
    raw = bytes(wire)
    if not raw: return (b"", b"", 0) if release_byte is not None else (b"", b"")
    rel, eng = ([max(0, int(release_byte))] if release_byte is not None else None), default_engine()
    with eng._lock: ids_u16, sc_u16, ib, _ = eng.encode_wires_batch([raw], get_vocab_tables(vocab_or_bytes), rel)
    ids_b, sc_b = tensor_bytes(ids_u16), tensor_bytes(sc_u16)
    return (ids_b, sc_b, int(ib[0, 2].item())) if release_byte is not None else (ids_b, sc_b)

def stream_large_slice_viterbi(eng: AppleTileEngine, vt: VocabTables, fd: int, sl, byte_len: int, kind_tag: int) -> tuple[int, int]:
    from src.data.ccctok import bare_byte_header
    (hdr, meta), pair_hi, ml = bare_byte_header(byte_len, kind_tag), (vt.pair_tab[:, 1] >> 16).tolist(), vt.max_len
    with eng._lock:
        ids_hm, _, _ = eng.encode_spans_viterbi(torch.frombuffer(bytearray(hdr + meta), dtype=torch.uint8), torch.tensor([(0, len(hdr), 3, 0), (len(hdr), len(meta), 4, 0)], dtype=torch.int32), None, vt, count_only=True)
        wire_b, tok_n = len(hdr) + len(meta), int(ids_hm.numel())
    def tile_chunks(chunks, sp_kind: int) -> None:
        nonlocal wire_b, tok_n
        buf = bytearray()
        for ch in chunks:
            if not ch: continue
            wire_b += len(ch); buf.extend(ch)
            while len(buf) > 8_388_608:
                x0 = (len(buf) - ml - 1) & ~255
                cut = next((cnd for cnd in range(x0, len(buf) - ml) if all(pair_hi[(buf[cnd - d] << 8) | buf[cnd - d + 1]] <= d for d in range(1, ml))), x0)
                with eng._lock: tok_n += int(eng.encode_spans_viterbi(torch.frombuffer(memoryview(buf)[:cut], dtype=torch.uint8), torch.tensor([(0, cut, sp_kind, 0)], dtype=torch.int32), None, vt, count_only=True)[0].numel())
                del buf[:cut]
        if buf:
            with eng._lock: tok_n += int(eng.encode_spans_viterbi(torch.frombuffer(buf, dtype=torch.uint8), torch.tensor([(0, len(buf), sp_kind, 0)], dtype=torch.int32), None, vt, count_only=True)[0].numel())
    if byte_len > 1:
        lvls, cur, ff8 = [], byte_len, b"\xff" * 8_388_608
        while cur > 1: lvls.append((cur >> 6, cur & 63)); cur = (cur >> 6) + int((cur & 63) > 0)
        tile_chunks((c for fw, rem in reversed(lvls) for c in ([ff8] * ((fw << 3) >> 23) + ([ff8[:(fw << 3) & 0x7FFFFF]] if ((fw << 3) & 0x7FFFFF) else []) + ([((1 << rem) - 1).to_bytes(8, "little")] if rem else []))), 5)
    if sl.deflate_bytes:
        dco = __import__("zlib").decompressobj(-15); tile_chunks((dco.decompress(os.pread(fd, min(8_388_608, sl.deflate_bytes - o), sl.offset + o)) for o in range(0, sl.deflate_bytes, 8_388_608)), 6)
    else: tile_chunks((os.pread(fd, min(8_388_608, byte_len - o), sl.offset + o) for o in range(0, byte_len, 8_388_608)), 6)
    return wire_b, tok_n

def __getattr__(name: str):
    if name in ("retokenize_homestuck_mspa", "retokenize_slice_stream", "retokenize_zip_stream", "retokenize_asset_pack"):
        return getattr(__import__("src.data.cca.corpus_stores", fromlist=[name]), name)
    raise AttributeError(name)

if __name__ == "__main__":
    from src.data.cca.corpus_stores import run_retokenize_cli; run_retokenize_cli(sys.argv[1:])
