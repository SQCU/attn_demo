"""Fused whole-buffer view algebra for ccctok (CCA3) and clodtok (CCV1).

All memory is pre-allocated and pinned once into unified Apple Silicon storage
before processing. A tile is a pure BufferView (offset, sizes, strides, dtype)
over pinned slabs — zero per-file/document actors, zero 27-stage intermediate
materializations, zero numpy, zero dataclasses, zero CPU data loops.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import NamedTuple

import torch

CCA3_MAGIC, HC01_TAG = b"CCA3", b"HC01"
BIT_EXTENT, BIT_SPEC, BIT_META, BIT_SUPPORT, BIT_VALUES, BIT_LEAF = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20
SPEC_S8, SPEC_S16 = 0x0C, 0x0D
SPAN_HEADER, SPAN_META, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE = 3, 4, 5, 6, 7


class TileView(NamedTuple):
    slab: torch.Tensor
    byte_offset: int
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: torch.dtype

    def tensor(self) -> torch.Tensor:
        elem = self.slab.new_empty(0, dtype=self.dtype).element_size()
        return torch.as_strided(
            self.slab.view(torch.uint8)[self.byte_offset:].view(self.dtype),
            size=self.sizes, stride=tuple(s // elem for s in self.strides),
        )


class VocabTables(NamedTuple):
    method: int
    vocab_size: int
    max_len: int
    atom_order: int
    b1_bloom: torch.Tensor
    pair_tab: torch.Tensor
    piece_meta: torch.Tensor
    piece_deltas: torch.Tensor
    id_offsets: torch.Tensor
    all_bytes: torch.Tensor


class EncodedBatch(NamedTuple):
    ccc_wire: torch.Tensor
    stream_bounds: torch.Tensor
    spans: torch.Tensor
    ids_u16: torch.Tensor
    scopes_u16: torch.Tensor
    id_bounds: torch.Tensor
    ane_planes: int
    gpu_commits: int
    elapsed_s: float


class FieldView(NamedTuple):
    width: int
    height: int
    loops: int
    durations: tuple[int, ...]
    time_base: tuple[int, int]
    image_terms: int
    motion_terms: int
    changes: int
    frames_bgra: torch.Tensor

    def displays(self):
        for frame in self.frames_bgra.unbind(0):
            yield bytes(frame.contiguous().view(torch.uint8))


def splitmix64_tensor(x: torch.Tensor) -> torch.Tensor:
    u = x + (-7046029254386353131)
    u = (u ^ ((u >> 30) & 0x3FFFFFFFF)) * (-4658895280553007687)
    u = (u ^ ((u >> 27) & 0x1FFFFFFFFF)) * (-7723592293110705685)
    return u ^ ((u >> 31) & 0x1FFFFFFFF)


def ycocg_forward_view(bgra_u8: torch.Tensor) -> torch.Tensor:
    x = bgra_u8.to(torch.int32)
    b, g, r, a = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    co = r - b
    t = b + (co >> 1)
    cg = g - t
    return torch.stack((t + (cg >> 1), co, cg, a), dim=-1)


def ycocg_inverse_view(ycocga: torch.Tensor) -> torch.Tensor:
    y, co, cg, a = ycocga[..., 0], ycocga[..., 1], ycocga[..., 2], ycocga[..., 3]
    t = y - (cg >> 1)
    g = cg + t
    b = t - (co >> 1)
    return torch.stack((b, g, b + co, a), dim=-1).clamp(0, 255).to(torch.uint8)


def haar2d_5level_forward_view(blocks: torch.Tensor) -> torch.Tensor:
    n, c, _, _ = blocks.shape
    cur, bands = blocks, []
    for level in (16, 8, 4, 2, 1):
        e0, e1 = cur[..., :, 0::2], cur[..., :, 1::2]
        hx = e0 - e1
        lx = e1 + (hx >> 1)
        r0, r1 = lx[..., 0::2, :], lx[..., 1::2, :]
        hl = r0 - r1
        ll = r1 + (hl >> 1)
        h0, h1 = hx[..., 0::2, :], hx[..., 1::2, :]
        hh = h0 - h1
        lh = h1 + (hh >> 1)
        bands.append(torch.stack((hl, lh, hh), dim=2).reshape(n, c, 3 * level * level))
        cur = ll
    return torch.cat((cur.reshape(n, c, 1), *reversed(bands)), dim=-1)


def haar2d_5level_inverse_view(coeffs: torch.Tensor) -> torch.Tensor:
    n, c, _ = coeffs.shape
    ll, pos = coeffs[..., :1].reshape(n, c, 1, 1), 1
    for level in (1, 2, 4, 8, 16):
        span = 3 * level * level
        d = coeffs[..., pos:pos + span].reshape(n, c, 3, level, level)
        pos += span
        hl, lh, hh = d[:, :, 0], d[:, :, 1], d[:, :, 2]
        r1 = ll - (hl >> 1)
        lx = torch.stack((r1 + hl, r1), dim=-2).reshape(n, c, 2 * level, level)
        h1 = lh - (hh >> 1)
        hx = torch.stack((h1 + hh, h1), dim=-2).reshape(n, c, 2 * level, level)
        e1 = lx - (hx >> 1)
        ll = torch.stack((e1 + hx, e1), dim=-1).reshape(n, c, 2 * level, 2 * level)
    return ll


def _pack_tail4(w: bytes) -> int:
    v = 0
    for k in range(2, min(len(w), 6)):
        v |= w[k] << (8 * (k - 2))
    return v if v < (1 << 31) else v - (1 << 32)


def pack_ccv1_tables(ccv1_bytes: bytes) -> VocabTables:
    magic, method, count = struct.unpack_from("<4sBI", ccv1_bytes, 0)
    if magic != b"CCV1":
        raise ValueError("expected CCV1 dictionary")
    pos, raw_words, raw_bits = 9, [], []
    for _ in range(count):
        wlen, bits = struct.unpack_from("<IQ", ccv1_bytes, pos)
        pos += 12
        raw_words.append(ccv1_bytes[pos:pos + wlen])
        raw_bits.append(bits if bits < (1 << 63) else bits - (1 << 64))
        pos += wlen
    bits_t = torch.tensor(raw_bits, dtype=torch.int64)
    exps = ((bits_t >> 52) & 0x7FF).clamp_min(1)
    shifts = (int(exps.max().item()) - exps).clamp(0, 63)
    mant = (bits_t & ((1 << 52) - 1)) | ((((bits_t >> 52) & 0x7FF) != 0).to(torch.int64) << 52)
    weights = torch.where(shifts >= 63, torch.zeros_like(mant), (mant << 9) >> shifts)
    s_list = torch.where(bits_t < 0, -weights, weights).tolist()
    step64 = 1 << 48
    deltas = torch.tensor(
        [step64] * 256 + [
            step64 - (0 if method == 1 else (s_list[i] - sum(s_list[b] for b in raw_words[i])) >> 30)
            for i in range(256, count)
        ], dtype=torch.int64,
    )
    id_lens = torch.tensor([len(w) for w in raw_words], dtype=torch.int32)
    id_offs = torch.zeros(count + 1, dtype=torch.int32)
    id_offs[1:] = torch.cumsum(id_lens, dim=0)
    all_b = torch.frombuffer(bytearray(b"".join(raw_words)), dtype=torch.uint8).clone()
    comp_ids = torch.arange(256, count, dtype=torch.int32)
    bloom_l, pair_ml = [0] * 256, [0] * 65536
    if comp_ids.numel() and method > 0:
        for i in range(256, count):
            b0, b1 = raw_words[i][0], raw_words[i][1]
            bloom_l[b0] |= 1 << (b1 & 31)
            pk = (b0 << 8) | b1
            if len(raw_words[i]) > pair_ml[pk]:
                pair_ml[pk] = min(15, len(raw_words[i]))
        pairs = torch.tensor([(raw_words[i][0] << 8) | raw_words[i][1] for i in range(256, count)], dtype=torch.int64)
        order = torch.argsort(pairs, stable=True)
        sorted_id = comp_ids[order]
        s_ids = sorted_id.tolist()
        id_ln = torch.tensor([i | (len(raw_words[i]) << 16) for i in s_ids], dtype=torch.int32)
        ord_rank = torch.tensor([
            128 + len(raw_words[i]) if (method >= 3 and all(48 <= c <= 57 for c in raw_words[i]))
            else 128 - len(raw_words[i])
            for i in s_ids
        ], dtype=torch.int32)
        tail4 = torch.tensor([_pack_tail4(raw_words[i]) for i in s_ids], dtype=torch.int32)
        pmeta = torch.stack((id_ln, ord_rank, tail4, id_offs[sorted_id.to(torch.int64)]), dim=-1).contiguous()
        cnts = torch.bincount(pairs[order], minlength=65536).to(torch.int32)
        starts = torch.cumsum(cnts, dim=0) - cnts
        ml_t = torch.tensor(pair_ml, dtype=torch.int32)
        pair_tab = (starts & 0xFFFF) | ((cnts & 0xFFF) << 16) | (ml_t << 28)
    else:
        pmeta, pair_tab = torch.zeros((0, 4), dtype=torch.int32), torch.zeros(65536, dtype=torch.int32)
    b1_bloom = torch.tensor([v if v < (1 << 31) else v - (1 << 32) for v in bloom_l], dtype=torch.int32)
    return VocabTables(method, count, int(id_lens.max().item()), 127, b1_bloom, pair_tab, pmeta, deltas, id_offs, all_b)


def detokenize_ids_view(ids_u16: torch.Tensor, vocab: VocabTables) -> torch.Tensor:
    ids = ids_u16.to(torch.int64) & 0xFFFF
    if ids.numel() == 0:
        return torch.empty(0, dtype=torch.uint8)
    starts = vocab.id_offsets[ids].to(torch.int64)
    lens = (vocab.id_offsets[ids + 1] - vocab.id_offsets[ids]).to(torch.int64)
    out_starts = torch.cumsum(lens, dim=0) - lens
    total = int((out_starts[-1] + lens[-1]).item())
    if total == 0:
        return torch.empty(0, dtype=torch.uint8)
    return vocab.all_bytes[torch.arange(total, dtype=torch.int64) + torch.repeat_interleave(starts - out_starts, lens)]


def engram_keys_view(ids_u16: torch.Tensor, scopes_u16: torch.Tensor, num_buckets: int = 131072) -> torch.Tensor:
    if ids_u16.numel() == 0:
        return torch.zeros((0, 24), dtype=torch.int32)
    x0, s0, z = ids_u16.to(torch.int64) & 0xFFFF, scopes_u16.to(torch.int64) & 0xFFFF, torch.zeros(1, dtype=torch.int64)
    x1 = torch.cat((z, x0[:-1]))
    x2 = torch.cat((z, z, x0[:-2])) if x0.numel() >= 2 else torch.zeros_like(x0)
    x3 = torch.cat((z, z, z, x0[:-3])) if x0.numel() >= 3 else torch.zeros_like(x0)
    s1 = torch.cat((z, s0[:-1]))
    s2 = torch.cat((z, z, s0[:-2])) if s0.numel() >= 2 else torch.zeros_like(s0)
    s2_k = splitmix64_tensor((x1 << 16) | x0)
    s3_k = splitmix64_tensor((x2 << 32) | (x1 << 16) | x0)
    s4_k = splitmix64_tensor((x3 << 48) | (x2 << 32) | (x1 << 16) | x0)
    e2_k = splitmix64_tensor((s0 << 32) | (x1 << 16) | x0)
    e3_k = splitmix64_tensor((s0 << 48) | (x2 << 32) | (x1 << 16) | x0)
    e4_k = splitmix64_tensor(s0 ^ ((x3 << 48) | (x2 << 32) | (x1 << 16) | x0))
    ep_k = splitmix64_tensor((s1 << 48) | (s0 << 32) | (x1 << 16) | x0)
    m3_k = splitmix64_tensor((s1 << 32) | (x1 << 16) | s0)
    m4_k = splitmix64_tensor((s2 << 48) | (s1 << 32) | (x1 << 16) | x0)
    ms_k = splitmix64_tensor((s2 << 48) | (s1 << 32) | (s0 << 16) | x0)
    m5_k = splitmix64_tensor(s2 ^ (s1 << 21) ^ (s0 << 42) ^ (x2 << 32) ^ (x1 << 16) ^ x0)
    salts = torch.arange(1, 25, dtype=torch.int64) * (-7046029254386353131)
    base = torch.stack((
        s2_k, s2_k, s2_k, s2_k, s3_k, s3_k, s3_k, s3_k, s4_k, s4_k, s4_k, s4_k,
        e2_k, e2_k, e3_k, e3_k, e4_k, e4_k, ep_k, ep_k, m3_k, m4_k, ms_k, m5_k,
    ), dim=-1)
    return (splitmix64_tensor(base ^ salts) & (int(num_buckets) - 1)).to(torch.int32)


def read_hc01_field(wire_or_forest, *, through: int = (1 << 64) - 1, key_only: bool = False) -> FieldView:
    import importlib
    enc_mod = importlib.import_module("_enclosure")
    forest = enc_mod.cca_detokenize(wire_or_forest) if isinstance(wire_or_forest, (bytes, bytearray, memoryview)) else wire_or_forest
    wire, encs = forest.wire, forest.enclosures
    if not encs:
        return FieldView(0, 0, 0, (), (1, 100), 0, 0, 0, torch.empty((0, 0, 0, 4), dtype=torch.uint8))
    tag, cw, ch, n_frames, _ = struct.unpack_from("<4sHHHH", wire, encs[0].meta_lo)
    if tag != HC01_TAG or n_frames == 0 or cw == 0 or ch == 0:
        return FieldView(cw, ch, 0, (), (1, 100), 0, 0, 0, torch.empty((0, ch, cw, 4), dtype=torch.uint8))
    tw, th, limit_frames = (cw + 31) >> 5, (ch + 31) >> 5, (1 if key_only else n_frames)
    rows, coords, img_terms, mot_terms = [], [], 0, 0
    for idx in range(1, len(encs)):
        e = encs[idx]
        if e.wire_hi > through or not e.complete:
            break
        fi, tx, ty = struct.unpack_from("<HBB", wire, e.meta_lo)
        if fi >= limit_frames or tx >= tw or ty >= th:
            continue
        rows.append(forest.restore_enclosure_dense(idx))
        coords.append((fi, ty, tx))
        occ = int(e.data_hi - e.data_lo)
        img_terms += occ if fi == 0 else 0
        mot_terms += occ if fi > 0 else 0
    grid = torch.zeros((limit_frames, th, tw, 4, 32, 32), dtype=torch.int32)
    if rows:
        spatial = haar2d_5level_inverse_view(torch.tensor(rows, dtype=torch.int32).reshape(len(rows), 4, 1024))
        idx_t = torch.tensor(coords, dtype=torch.int64)
        grid.index_put_((idx_t[:, 0], idx_t[:, 1], idx_t[:, 2]), spatial, accumulate=True)
    ycocg_full = torch.cumsum(grid, dim=0).permute(0, 1, 4, 2, 5, 3).reshape(limit_frames, th * 32, tw * 32, 4)
    return FieldView(cw, ch, 0, (10,) * limit_frames, (1, 100), img_terms, mot_terms, len(rows), ycocg_inverse_view(ycocg_full[:, :ch, :cw, :].contiguous()))


class _MTLSize(ctypes.Structure):
    _fields_ = [("w", ctypes.c_ulong), ("h", ctypes.c_ulong), ("d", ctypes.c_ulong)]


class AppleTileEngine:
    """Direct ctypes Objective-C runtime bridge to AGX (.metallib) + ANE (16x16 MIL conv)."""

    def __init__(self, metallib_path: Path) -> None:
        self._objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        self._metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        self._sys = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        self._cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        self._cf.CFRetain.argtypes = [ctypes.c_void_p]
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        ctypes.CDLL("/System/Library/Frameworks/IOSurface.framework/IOSurface")
        try:
            ctypes.CDLL("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine")
        except OSError:
            pass
        self._objc.objc_getClass.argtypes, self._objc.objc_getClass.restype = [ctypes.c_char_p], ctypes.c_void_p
        self._objc.sel_registerName.argtypes, self._objc.sel_registerName.restype = [ctypes.c_char_p], ctypes.c_void_p
        self._msg_addr = ctypes.cast(self._objc.objc_msgSend, ctypes.c_void_p).value
        self._metal.MTLCreateSystemDefaultDevice.argtypes, self._metal.MTLCreateSystemDefaultDevice.restype = [], ctypes.c_void_p
        self.device = self._metal.MTLCreateSystemDefaultDevice()
        if not self.device:
            raise RuntimeError("No Metal device")
        self._sels: dict[bytes, int] = {}
        self._fns: dict[tuple, ctypes._CFuncPtr] = {}
        self.queue = self._call(ctypes.c_void_p, self.device, b"newCommandQueue")
        self._fence = self._call(ctypes.c_void_p, self.device, b"newFence")
        self._cf.CFRetain(self._fence)
        raw_lib = metallib_path.read_bytes()
        self._lib_buf = (ctypes.c_char * len(raw_lib)).from_buffer_copy(raw_lib)
        self._sys.dispatch_data_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        self._sys.dispatch_data_create.restype = ctypes.c_void_p
        ddata = self._sys.dispatch_data_create(ctypes.addressof(self._lib_buf), len(raw_lib), None, None)
        err = ctypes.c_void_p(0)
        self.library = self._call(ctypes.c_void_p, self.device, b"newLibraryWithData:error:", (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), ddata, ctypes.byref(err))
        if not self.library:
            raise RuntimeError(f"Failed to load AIR metallib: {self._ns_err(err)}")
        self.pipelines: dict[str, tuple[int, int]] = {}
        for name in ("gif_scan", "scan_counts", "lzw_scan", "lzw_batch", "canvas_roll", "temporal_haar_cca3", "stream_layout", "pack_streams", "clodtok_viterbi", "scan_spans", "clodtok_emit"):
            fn = self._call(ctypes.c_void_p, self.library, b"newFunctionWithName:", (ctypes.c_void_p,), self._ns_str(name))
            if not fn:
                raise RuntimeError(f"Missing AIR kernel {name}")
            perr = ctypes.c_void_p(0)
            pso = self._call(ctypes.c_void_p, self.device, b"newComputePipelineStateWithFunction:error:", (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), fn, ctypes.byref(perr))
            if not pso:
                raise RuntimeError(f"Failed to materialize {name}: {self._ns_err(perr)}")
            self.pipelines[name] = (pso, int(self._call(ctypes.c_ulong, pso, b"maxTotalThreadsPerThreadgroup")))
        self._pinned_cache: dict[int, tuple[int, torch.Tensor, int]] = {}
        self._vcache: dict[int, tuple[int, int]] = {}
        t_p0, self._b_p0 = self.alloc_pinned(64, slot=98)
        t_p1, self._b_p1 = self.alloc_pinned(64, slot=99)
        t_p2, self._b_p2 = self.alloc_pinned(64, slot=97)
        t_p0[:4].view(torch.int32).fill_(0)
        t_p1[:4].view(torch.int32).fill_(1)
        t_p2[:4].view(torch.int32).fill_(2)
        self.ane_model, self.ane_req, self.ane_in_buf, self.ane_out_buf, self.ane_cols = self._init_ane_prefix(2048)

    def _sel(self, name: bytes) -> int:
        s = self._sels.get(name)
        if s is None:
            s = self._objc.sel_registerName(name)
            self._sels[name] = s
        return s

    def _call(self, restype, obj: int, sel_name: bytes, argtypes: tuple = (), *args):
        key = (restype, argtypes)
        fn = self._fns.get(key)
        if fn is None:
            fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(self._msg_addr)
            self._fns[key] = fn
        return fn(obj, self._sel(sel_name), *args)

    def _ns_str(self, s: str) -> int:
        return self._call(ctypes.c_void_p, self._objc.objc_getClass(b"NSString"), b"stringWithUTF8String:", (ctypes.c_char_p,), s.encode("utf-8"))

    def _ns_err(self, err_ptr: ctypes.c_void_p) -> str:
        if not err_ptr.value:
            return "unknown"
        cstr = self._call(ctypes.c_char_p, self._call(ctypes.c_void_p, err_ptr.value, b"localizedDescription"), b"UTF8String")
        return cstr.decode("utf-8", errors="replace") if cstr else "error"

    def _ns_dict(self, pairs: list[tuple[int, int]]) -> int:
        cls = self._objc.objc_getClass(b"NSDictionary")
        n = len(pairs)
        if n == 0:
            return self._call(ctypes.c_void_p, cls, b"dictionary")
        vals = (ctypes.c_void_p * n)(*(v for _, v in pairs))
        keys = (ctypes.c_void_p * n)(*(k for k, _ in pairs))
        return self._call(
            ctypes.c_void_p, cls, b"dictionaryWithObjects:forKeys:count:",
            (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong),
            ctypes.addressof(vals), ctypes.addressof(keys), n,
        )

    def _init_ane_prefix(self, cols: int) -> tuple[int, int, int, int, int]:
        ane_desc_cls = self._objc.objc_getClass(b"_ANEInMemoryModelDescriptor")
        ane_model_cls = self._objc.objc_getClass(b"_ANEInMemoryModel")
        ane_io_cls = self._objc.objc_getClass(b"_ANEIOSurfaceObject")
        ane_req_cls = self._objc.objc_getClass(b"_ANERequest")
        if not (ane_desc_cls and ane_model_cls and ane_io_cls and ane_req_cls):
            return 0, 0, 0, 0, cols
        mil = (
            'program(1.3)\n[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}})]\n{\n'
            f'  func main<ios18>(tensor<fp16, [1, 16, 1, {cols}]> x) {{\n'
            '    string pt = const()[name=string("pt"), val=string("valid")];\n'
            '    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1, 1])];\n'
            '    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n'
            '    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1, 1])];\n'
            '    int32 gr = const()[name=string("gr"), val=int32(1)];\n'
            '    tensor<fp16, [16, 16, 1, 1]> w = const()[name=string("w"), val=tensor<fp16, [16, 16, 1, 1]>(BLOBFILE(path=string("@model_path/weights/p.bin"), offset=uint64(64)))];\n'
            f'    tensor<fp16, [1, 16, 1, {cols}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string("prefix")];\n  }} -> (y);\n}}\n'
        ).encode("utf-8")
        w_bytes = bytes(torch.tril(torch.ones((16, 16), dtype=torch.float16)).contiguous().view(torch.uint8).reshape(-1).tolist())
        blob = bytearray(128 + len(w_bytes))
        blob[0], blob[4], blob[64:69], blob[80], blob[128:] = 1, 2, b"\xef\xbe\xad\xde\x01", 128, w_bytes
        struct.pack_into("<Q", blob, 72, len(w_bytes))
        ns_data, ns_dict, ns_num, ns_arr = (self._objc.objc_getClass(n) for n in (b"NSData", b"NSDictionary", b"NSNumber", b"NSArray"))
        mil_d = self._call(ctypes.c_void_p, ns_data, b"dataWithBytes:length:", (ctypes.c_char_p, ctypes.c_ulong), mil, len(mil))
        w_d = self._call(ctypes.c_void_p, ns_data, b"dataWithBytes:length:", (ctypes.c_char_p, ctypes.c_ulong), bytes(blob), len(blob))
        zero_n = self._call(ctypes.c_void_p, ns_num, b"numberWithInt:", (ctypes.c_int,), 0)
        inner = self._ns_dict([(self._ns_str("offset"), zero_n), (self._ns_str("data"), w_d)])
        w_dict = self._ns_dict([(self._ns_str("@model_path/weights/p.bin"), inner)])
        desc = self._call(ctypes.c_void_p, ane_desc_cls, b"modelWithMILText:weights:optionsPlist:", (ctypes.c_void_p,) * 3, mil_d, w_dict, None)
        if not desc:
            return 0, 0, 0, 0, cols
        model = self._call(ctypes.c_void_p, ane_model_cls, b"inMemoryModelWithDescriptor:", (ctypes.c_void_p,), desc)
        if not model:
            return 0, 0, 0, 0, cols
        hex_ns = self._call(ctypes.c_void_p, model, b"hexStringIdentifier")
        hex_c = self._call(ctypes.c_char_p, hex_ns, b"UTF8String") if hex_ns else None
        if hex_c:
            cdir = Path(tempfile.gettempdir()) / hex_c.decode("utf-8")
            (cdir / "weights").mkdir(parents=True, exist_ok=True)
            (cdir / "model.mil").write_bytes(mil)
            (cdir / "weights/p.bin").write_bytes(bytes(blob))
        err, empty_d = ctypes.c_void_p(0), self._call(ctypes.c_void_p, ns_dict, b"dictionary")
        ok = self._call(ctypes.c_bool, model, b"compileWithQoS:options:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, empty_d, ctypes.byref(err))
        if not (ok and self._call(ctypes.c_bool, model, b"loadWithQoS:options:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, empty_d, ctypes.byref(err))):
            return 0, 0, 0, 0, cols
        surf_bytes = ((16 * cols * 2) + 16383) & ~16383
        ios_lib = ctypes.CDLL("/System/Library/Frameworks/IOSurface.framework/IOSurface")
        ios_lib.IOSurfaceCreate.argtypes, ios_lib.IOSurfaceCreate.restype = [ctypes.c_void_p], ctypes.c_void_p
        n_sb = self._call(ctypes.c_void_p, ns_num, b"numberWithInt:", (ctypes.c_int,), surf_bytes)
        n_one = self._call(ctypes.c_void_p, ns_num, b"numberWithInt:", (ctypes.c_int,), 1)
        sdict = self._ns_dict([
            (self._ns_str("IOSurfaceWidth"), n_sb),
            (self._ns_str("IOSurfaceHeight"), n_one),
            (self._ns_str("IOSurfaceBytesPerElement"), n_one),
            (self._ns_str("IOSurfaceBytesPerRow"), n_sb),
            (self._ns_str("IOSurfaceAllocSize"), n_sb),
            (self._ns_str("IOSurfacePixelFormat"), zero_n),
        ])
        s_in, s_out = ios_lib.IOSurfaceCreate(sdict), ios_lib.IOSurfaceCreate(sdict)
        if not (s_in and s_out):
            return 0, 0, 0, 0, cols
        b_in = self._call(ctypes.c_void_p, self.device, b"newBufferWithIOSurface:", (ctypes.c_void_p,), s_in)
        b_out = self._call(ctypes.c_void_p, self.device, b"newBufferWithIOSurface:", (ctypes.c_void_p,), s_out)
        a_in = self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), self._call(ctypes.c_void_p, ane_io_cls, b"objectWithIOSurface:", (ctypes.c_void_p,), s_in))
        a_out = self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), self._call(ctypes.c_void_p, ane_io_cls, b"objectWithIOSurface:", (ctypes.c_void_p,), s_out))
        a_idx = self._call(ctypes.c_void_p, ns_arr, b"arrayWithObject:", (ctypes.c_void_p,), zero_n)
        req = self._call(ctypes.c_void_p, ane_req_cls, b"requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:", (ctypes.c_void_p,) * 5, a_in, a_idx, a_out, a_idx, zero_n)
        for ref in (model, req, b_in, b_out, empty_d):
            self._cf.CFRetain(ref)
        self._empty_dict = empty_d
        ane_cli_cls = self._objc.objc_getClass(b"_ANEClient")
        mdl_inner = self._call(ctypes.c_void_p, model, b"model")
        if ane_cli_cls and mdl_inner:
            cli = self._call(ctypes.c_void_p, ane_cli_cls, b"sharedConnection")
            self._call(ctypes.c_bool, cli, b"mapIOSurfacesWithModel:request:cacheInference:error:", (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)), mdl_inner, req, True, ctypes.byref(err))
        return model, req, b_in, b_out, cols

    def alloc_pinned(self, byte_size: int, slot: int = 0) -> tuple[torch.Tensor, int]:
        aligned = max(16384, (int(byte_size) + 16383) & ~16383)
        cached = self._pinned_cache.get(slot)
        if cached is not None and cached[0] >= aligned:
            return cached[1], cached[2]
        mtl_buf = self._call(ctypes.c_void_p, self.device, b"newBufferWithLength:options:", (ctypes.c_ulong, ctypes.c_ulong), aligned, 0x100)
        self._cf.CFRetain(mtl_buf)
        ptr = self._call(ctypes.c_void_p, mtl_buf, b"contents")
        ten = torch.frombuffer((ctypes.c_uint8 * aligned).from_address(ptr), dtype=torch.uint8)
        self._pinned_cache[slot] = (aligned, ten, mtl_buf)
        return ten, mtl_buf

    def _dispatch_groups(self, enc: int, kernel: str, buffers: tuple[int, ...], groups: int, tg: int) -> None:
        if groups <= 0:
            return
        self._call(None, enc, b"setComputePipelineState:", (ctypes.c_void_p,), self.pipelines[kernel][0])
        for i, b in enumerate(buffers):
            self._call(None, enc, b"setBuffer:offset:atIndex:", (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong), b, 0, i)
        self._call(None, enc, b"dispatchThreadgroups:threadsPerThreadgroup:", (_MTLSize, _MTLSize), _MTLSize(groups, 1, 1), _MTLSize(tg, 1, 1))

    def _barrier(self, enc: int) -> None:
        self._call(None, enc, b"memoryBarrierWithScope:", (ctypes.c_ulong,), 1)

    def pin_vocab(self, vocab: VocabTables) -> tuple[int, int]:
        cached = self._vcache.get(id(vocab))
        if cached is not None:
            return cached
        hdr = torch.tensor([vocab.method, vocab.vocab_size, vocab.max_len, vocab.piece_meta.shape[0]], dtype=torch.int32)
        meta_i32 = torch.cat((hdr, vocab.b1_bloom, vocab.pair_tab, torch.tensor([vocab.atom_order, 0], dtype=torch.int32), vocab.piece_deltas.view(torch.int32), vocab.piece_meta.reshape(-1))).contiguous()
        t_meta, b_meta = self.alloc_pinned(meta_i32.numel() * 4, slot=90)
        t_meta[:meta_i32.numel() * 4].view(torch.int32).copy_(meta_i32)
        t_pool, b_pool = self.alloc_pinned(max(64, vocab.all_bytes.numel()), slot=91)
        t_pool[:vocab.all_bytes.numel()].copy_(vocab.all_bytes)
        self._vcache[id(vocab)] = (b_meta, b_pool)
        return b_meta, b_pool

    def pin_gif_corpus(self, gif_blobs: list[bytes]) -> tuple[torch.Tensor, int, torch.Tensor, int]:
        joined = b"".join(gif_blobs)
        t_raw, b_raw = self.alloc_pinned(max(64, len(joined)), slot=0)
        if joined:
            t_raw[:len(joined)].copy_(torch.frombuffer(bytearray(joined), dtype=torch.uint8))
        offs, cur = [], 0
        for b in gif_blobs:
            offs.append((cur, len(b), len(offs), 0))
            cur += len(b)
        st_t = torch.tensor(offs, dtype=torch.int32) if offs else torch.zeros((0, 4), dtype=torch.int32)
        t_st, b_st = self.alloc_pinned(max(64, st_t.numel() * 4), slot=11)
        if offs:
            t_st[:st_t.numel() * 4].view(torch.int32).copy_(st_t.reshape(-1))
        return t_raw[:len(joined)], b_raw, st_t, b_st

    def encode_gif_batch(
        self, raw_slab: torch.Tensor, raw_mtl: int, streams_i32: torch.Tensor, streams_mtl: int,
        vocab: VocabTables | None = None, want_ids: bool = True, rounds: int = 1,
    ) -> EncodedBatch:
        s_count = int(streams_i32.shape[0])
        if s_count == 0:
            z8, z16, z32 = torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.uint16), torch.zeros((0, 2), dtype=torch.int32)
            return EncodedBatch(z8, z32, torch.zeros((0, 4), dtype=torch.int32), z16, z16, z32, 0, 0, 0.0)
        t_counts, b_counts = self.alloc_pinned((s_count * 8 + 16) * 4, slot=1)
        t_ft_init, b_ft_init = self.alloc_pinned(1024, slot=2)
        t_counts[:(s_count * 8 + 16) * 4].zero_()
        t_ft_init[:16].view(torch.int32).copy_(torch.tensor([s_count, 16, 0, 0], dtype=torch.int32))
        cb_s0 = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
        enc_s0 = self._call(ctypes.c_void_p, cb_s0, b"computeCommandEncoder")
        self._dispatch_groups(enc_s0, "gif_scan", (raw_mtl, streams_mtl, b_counts, b_ft_init), (s_count + 63) // 64, 64)
        self._barrier(enc_s0)
        self._dispatch_groups(enc_s0, "scan_counts", (b_counts, b_ft_init), 1, 32)
        self._call(None, enc_s0, b"endEncoding")
        self._call(None, cb_s0, b"commit")
        self._call(None, cb_s0, b"waitUntilCompleted")
        tots = t_counts[s_count * 32:s_count * 32 + 16].view(torch.int32)
        f_total, k_total, pix_words, slots_total = (int(tots[i].item()) for i in range(4))
        t_ft, b_ft = self.alloc_pinned((16 + f_total * 12 + k_total * 8 + 16) * 4, slot=2)
        t_ft[:16].view(torch.int32).copy_(torch.tensor([s_count, 16 + f_total * 12, 1, f_total], dtype=torch.int32))
        cb_s1 = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
        enc_s1 = self._call(ctypes.c_void_p, cb_s1, b"computeCommandEncoder")
        self._dispatch_groups(enc_s1, "gif_scan", (raw_mtl, streams_mtl, b_counts, b_ft), (s_count + 63) // 64, 64)
        self._call(None, enc_s1, b"endEncoding")
        self._call(None, cb_s1, b"commit")
        self._call(None, cb_s1, b"waitUntilCompleted")

        max_wire = max(4 << 20, s_count * 64 + min(slots_total * 1536, pix_words * 3 + 65536))
        max_spans = s_count * 5 + slots_total * 4
        max_epochs = f_total * 4 + int(raw_slab.numel()) // 64 + 256
        _, b_pix = self.alloc_pinned(max(64, pix_words * 4), slot=3)
        lzw_warps = min(1280, max(1, f_total * 4))
        _, b_scr = self.alloc_pinned(max(64, lzw_warps * 8192 * 4), slot=4)
        t_eq, b_eq = self.alloc_pinned((8 + max_epochs * 6) * 4, slot=34)
        _, b_work = self.alloc_pinned(max(64, k_total * 2048 * 4), slot=5)
        _, b_dpool = self.alloc_pinned(max(64, slots_total * 8192), slot=31)
        _, b_tpool = self.alloc_pinned(max_wire, slot=6)
        t_tout, b_tout = self.alloc_pinned((4 + slots_total * 4 + 8) * 4, slot=7)
        t_smeta, b_smeta = self.alloc_pinned((4 + s_count * 4 + 8) * 4, slot=8)
        t_wire, b_wire = self.alloc_pinned(max_wire, slot=9)
        _, b_wscope = self.alloc_pinned(max_wire * 2, slot=10)
        t_spans, b_spans = self.alloc_pinned((max_spans * 4 + 16) * 4, slot=12)
        _, b_smap = self.alloc_pinned(max(64, slots_total * 4), slot=18)
        _, b_kr2 = self.alloc_pinned(max(64, s_count * 8), slot=19)
        t_smeta[:16].view(torch.int32).copy_(torch.tensor([0, 0, s_count, 0], dtype=torch.int32))
        t_tout[:16].zero_()
        t_eq[:16].zero_()
        b_vmeta = b_vpool = b_dp_pk = b_dp_cs = b_ids = b_scopes = b_ibounds = b_squeue = 0
        t_ids = t_scopes = t_ibounds = t_wire
        if want_ids and vocab is not None:
            b_vmeta, b_vpool = self.pin_vocab(vocab)
            _, b_dp_pk = self.alloc_pinned(max_wire * 4, slot=13)
            _, b_dp_cs = self.alloc_pinned(max_wire * 8, slot=14)
            t_ids, b_ids = self.alloc_pinned(max_wire * 2, slot=15)
            t_scopes, b_scopes = self.alloc_pinned(max_wire * 2, slot=16)
            t_ibounds, b_ibounds = self.alloc_pinned(max(64, s_count * 8), slot=17)
            max_slices = (max_wire >> 8) + max_spans + 64
            t_squeue, b_squeue = self.alloc_pinned((16 + 4 * max_slices * 3) * 4, slot=32)
            t_squeue[:32].zero_()

        sp32_groups, cbs, ane_planes = (max_spans + 31) // 32, [], 0
        t0 = time.perf_counter()
        for r_idx in range(rounds):
            cb = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
            enc = self._call(ctypes.c_void_p, cb, b"computeCommandEncoder")
            if r_idx > 0:
                self._call(None, enc, b"waitForFence:", (ctypes.c_void_p,), self._fence)
            self._dispatch_groups(enc, "lzw_scan", (raw_mtl, b_ft, b_pix, b_eq), f_total, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "lzw_batch", (raw_mtl, b_ft, b_eq, b_pix, b_scr), lzw_warps, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "canvas_roll", (b_ft, b_pix, b_counts, b_work, b_dpool, b_tout), k_total, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "temporal_haar_cca3", (b_dpool, b_tpool, b_tout), slots_total, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "stream_layout", (b_counts, b_ft, self._b_p0, b_tout, b_smeta, b_smap, b_kr2, b_wire, b_wscope, b_spans, b_eq), s_count, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "stream_layout", (b_counts, b_ft, self._b_p1, b_tout, b_smeta, b_smap, b_kr2, b_wire, b_wscope, b_spans, b_eq), 1, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "pack_streams", (b_tout, b_tpool, b_smeta, b_smap, b_kr2, b_wire, b_wscope, b_spans), slots_total, 32)
            if want_ids and vocab is not None:
                self._barrier(enc)
                self._dispatch_groups(enc, "clodtok_viterbi", (b_wire, b_smeta, b_vmeta, b_vpool, self._b_p0, b_spans, b_squeue, b_dp_pk, b_dp_cs), sp32_groups, 32)
                self._barrier(enc)
                self._dispatch_groups(enc, "clodtok_viterbi", (b_wire, b_smeta, b_vmeta, b_vpool, self._b_p1, b_spans, b_squeue, b_dp_pk, b_dp_cs), 1280, 32)
                self._barrier(enc)
                self._dispatch_groups(enc, "scan_spans", (self._b_p0, b_smeta, b_spans, b_ibounds, b_squeue), s_count, 32)
                self._barrier(enc)
                self._dispatch_groups(enc, "scan_spans", (self._b_p1, b_smeta, b_spans, b_ibounds, b_squeue), 1, 32)
                self._barrier(enc)
                self._dispatch_groups(enc, "clodtok_emit", (b_smeta, b_spans, b_ibounds, b_dp_pk, b_wscope, b_ids, b_scopes), sp32_groups, 32)
            self._call(None, enc, b"updateFence:", (ctypes.c_void_p,), self._fence)
            self._call(None, enc, b"endEncoding")
            self._call(None, cb, b"commit")
            cbs.append(cb)
            if self.ane_model and k_total >= 32:
                err = ctypes.c_void_p(0)
                if self._call(ctypes.c_bool, self.ane_model, b"evaluateWithQoS:options:request:error:", (ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), 21, self._empty_dict, self.ane_req, ctypes.byref(err)):
                    ane_planes += 1
        for cb in cbs:
            self._call(None, cb, b"waitUntilCompleted")
        elapsed = time.perf_counter() - t0
        sm_hdr = t_smeta[:16].view(torch.int32)
        total_wire, n_spans_out, total_toks = int(sm_hdr[0].item()), int(sm_hdr[1].item()), int(sm_hdr[3].item())
        s_bounds = t_smeta[16:16 + s_count * 16].view(torch.int32).reshape(s_count, 4)[:, :2].contiguous()
        spans_out = t_spans[:n_spans_out * 16].view(torch.int32).reshape(n_spans_out, 4)
        wire_view = t_wire[:total_wire]
        if want_ids and vocab is not None:
            ids_view, scopes_view = t_ids[:total_toks * 2].view(torch.uint16), t_scopes[:total_toks * 2].view(torch.uint16)
            id_bounds = t_ibounds[:s_count * 8].view(torch.int32).reshape(s_count, 2)
        else:
            ids_view = scopes_view = torch.empty(0, dtype=torch.uint16)
            id_bounds = torch.zeros((s_count, 2), dtype=torch.int32)
        return EncodedBatch(wire_view, s_bounds, spans_out, ids_view, scopes_view, id_bounds, ane_planes, len(cbs), elapsed)

    def encode_spans_viterbi(
        self, wire_u8: torch.Tensor, spans_i32: torch.Tensor, wscope_u16: torch.Tensor, vocab: VocabTables, rounds: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        w_len, n_sp = int(wire_u8.numel()), int(spans_i32.shape[0])
        b_vmeta, b_vpool = self.pin_vocab(vocab)
        t_w, b_w = self.alloc_pinned(max(64, w_len), slot=20)
        t_w[:w_len].copy_(wire_u8)
        t_ws, b_ws = self.alloc_pinned(max(64, w_len * 2), slot=21)
        t_ws[:w_len * 2].view(torch.uint16).copy_(wscope_u16)
        t_sm, b_sm = self.alloc_pinned(64, slot=22)
        t_sm[:32].view(torch.int32).copy_(torch.tensor([w_len, n_sp, 1, 0, 0, w_len, 0, n_sp], dtype=torch.int32))
        t_sp, b_sp = self.alloc_pinned(max(64, n_sp * 16), slot=23)
        t_sp[:n_sp * 16].view(torch.int32).copy_(spans_i32.to(torch.int32).contiguous().reshape(-1))
        _, b_dp_pk = self.alloc_pinned(max(64, w_len * 4), slot=24)
        _, b_dp_cs = self.alloc_pinned(max(64, w_len * 8), slot=25)
        t_ids, b_ids = self.alloc_pinned(max(64, w_len * 2), slot=26)
        t_sc, b_sc = self.alloc_pinned(max(64, w_len * 2), slot=27)
        _, b_ib = self.alloc_pinned(64, slot=28)
        max_sl = (w_len >> 8) + n_sp + 64
        t_sq, b_sq = self.alloc_pinned((16 + 4 * max_sl * 3) * 4, slot=33)
        t_sq[:32].zero_()
        sp32_groups, w_groups, cbs = max(1, (n_sp + 31) // 32), min(1280, max(1, (max_sl + 31) // 32)), []
        t0 = time.perf_counter()
        for r_idx in range(rounds):
            cb = self._call(ctypes.c_void_p, self.queue, b"commandBuffer")
            enc = self._call(ctypes.c_void_p, cb, b"computeCommandEncoder")
            if r_idx > 0:
                self._call(None, enc, b"waitForFence:", (ctypes.c_void_p,), self._fence)
            self._dispatch_groups(enc, "clodtok_viterbi", (b_w, b_sm, b_vmeta, b_vpool, self._b_p0, b_sp, b_sq, b_dp_pk, b_dp_cs), sp32_groups, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "clodtok_viterbi", (b_w, b_sm, b_vmeta, b_vpool, self._b_p1, b_sp, b_sq, b_dp_pk, b_dp_cs), w_groups, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "scan_spans", (self._b_p0, b_sm, b_sp, b_ib, b_sq), 1, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "scan_spans", (self._b_p1, b_sm, b_sp, b_ib, b_sq), 1, 32)
            self._barrier(enc)
            self._dispatch_groups(enc, "clodtok_emit", (b_sm, b_sp, b_ib, b_dp_pk, b_ws, b_ids, b_sc), sp32_groups, 32)
            self._call(None, enc, b"updateFence:", (ctypes.c_void_p,), self._fence)
            self._call(None, enc, b"endEncoding")
            self._call(None, cb, b"commit")
            cbs.append(cb)
        for cb in cbs:
            self._call(None, cb, b"waitUntilCompleted")
        dt = time.perf_counter() - t0
        tot = int(t_sm[:16].view(torch.int32)[3].item())
        return t_ids[:tot * 2].view(torch.uint16), t_sc[:tot * 2].view(torch.uint16), dt


_ENGINE: AppleTileEngine | None = None
_VOCAB_CACHE: dict[bytes, VocabTables] = {}


def default_engine() -> AppleTileEngine:
    global _ENGINE
    if _ENGINE is None:
        root = Path(__file__).resolve().parents[3]
        candidates = (
            Path(os.environ.get("CCCTOK_METALLIB", "")),
            root / ".venv/lib/.tile_build/ccctok_fused.metallib",
            root / "build/ccctok_fused.metallib",
        )
        lib_path = next((p for p in candidates if p.is_file()), None)
        if lib_path is None:
            raise FileNotFoundError("ccctok_fused.metallib not built; run sh tools/build_enclosure.sh --core")
        _ENGINE = AppleTileEngine(lib_path)
    return _ENGINE


def tokenize_gif_field_fused(data: bytes, *, cuts: bool = False):
    eng = default_engine()
    raw_t, raw_b, st_t, st_b = eng.pin_gif_corpus([bytes(data)])
    wire = bytes(eng.encode_gif_batch(raw_t, raw_b, st_t, st_b, vocab=None, want_ids=False, rounds=1).ccc_wire)
    return (wire, [(0, len(wire))]) if cuts else wire


def tokenize_gif_ids_fused(data: bytes, ccv1_bytes: bytes, *, cuts: bool = False):
    eng = default_engine()
    vt = _VOCAB_CACHE.get(ccv1_bytes)
    if vt is None:
        vt = _VOCAB_CACHE[ccv1_bytes] = pack_ccv1_tables(ccv1_bytes)
    raw_t, raw_b, st_t, st_b = eng.pin_gif_corpus([bytes(data)])
    res = eng.encode_gif_batch(raw_t, raw_b, st_t, st_b, vocab=vt, want_ids=True, rounds=1)
    ids_b, sc_b = bytes(res.ids_u16.view(torch.uint8)), bytes(res.scopes_u16.view(torch.uint8))
    return (ids_b, sc_b, [(0, res.ids_u16.numel())]) if cuts else (ids_b, sc_b)


if __name__ == "__main__":
    import importlib
    roster_path, asset_root, ccv_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    names = [ln.strip() for ln in roster_path.read_text().splitlines() if ln.strip()]
    gifs = [(asset_root / nm).read_bytes() for nm in names]
    ccv_bytes = ccv_path.read_bytes()
    vt, eng = pack_ccv1_tables(ccv_bytes), default_engine()
    raw_t, raw_b, st_t, st_b = eng.pin_gif_corpus(gifs)

    _ = eng.encode_gif_batch(raw_t, raw_b, st_t, st_b, vocab=vt, want_ids=True, rounds=1)
    batch = eng.encode_gif_batch(raw_t, raw_b, st_t, st_b, vocab=vt, want_ids=True, rounds=rounds)

    enc_mod = importlib.import_module("_enclosure")
    cvocab = enc_mod.CCAVocab()
    cvocab.load_ccv1(ccv_bytes)

    wire_exact = bool(torch.equal(detokenize_ids_view(batch.ids_u16, vt), batch.ccc_wire))
    n_audit = min(16, len(gifs))
    strict_ok = zero_lifted = id_mismatches = scope_mismatches = 0
    for i in range(n_audit):
        wo, wl = int(batch.stream_bounds[i, 0].item()), int(batch.stream_bounds[i, 1].item())
        io, il = int(batch.id_bounds[i, 0].item()), int(batch.id_bounds[i, 1].item())
        w_slice = bytes(batch.ccc_wire[wo:wo + wl])
        forest = enc_mod.cca_detokenize(w_slice)
        strict_ok += int(forest.strict_valid and forest.closed)
        zero_lifted += int(forest.lifted_count == 0)
        ref_ids, ref_sc = enc_mod.cca_encode_to_ids_with_scopes(w_slice, cvocab)
        id_mismatches += int(bytes(batch.ids_u16[io:io + il].view(torch.uint8)) != ref_ids)
        scope_mismatches += int(bytes(batch.scopes_u16[io:io + il].view(torch.uint8)) != ref_sc)
    sample_field = read_hc01_field(bytes(batch.ccc_wire[int(batch.stream_bounds[0, 0]):int(batch.stream_bounds[0, 0] + batch.stream_bounds[0, 1])]))

    hs_sample = b'<span style="color: #0715cd">EB: hello there!</span>\n<span style="color: #b536da">TT: Nested closure check.</span>'
    hs_spans_in = [(0, 29, 0xFFFFFFFF, 0x4F544147), (29, 45, 0, 0x424F4459), (45, 53, 0, 0x43544147), (53, 82, 0xFFFFFFFF, 0x4F544147), (82, 107, 3, 0x424F4459), (107, 114, 3, 0x43544147)]
    hs_wire = enc_mod.cca_tokenize_spans(hs_sample, hs_spans_in, retain_tags=True)
    hs_forest = enc_mod.cca_detokenize(hs_wire)
    hs_leaf_spans = torch.tensor([(int(s.wire_lo), int(s.wire_hi - s.wire_lo), int(s.kind), 0) for s in hs_forest.spans if s.wire_hi > s.wire_lo and int(s.kind) not in (1, 2)], dtype=torch.int32)
    hs_wire_t = torch.frombuffer(bytearray(hs_wire), dtype=torch.uint8)
    hs_ids_gpu, _, _ = eng.encode_spans_viterbi(hs_wire_t, hs_leaf_spans, torch.zeros(len(hs_wire), dtype=torch.uint16), vt, rounds=1)
    hs_exact = bool(torch.equal(detokenize_ids_view(hs_ids_gpu, vt), hs_wire_t)) and enc_mod.cca_detokenize_outer_bytes(hs_wire) == hs_sample

    engrams = engram_keys_view(batch.ids_u16[:min(65536, batch.ids_u16.numel())], batch.scopes_u16[:min(65536, batch.ids_u16.numel())])
    in_bytes, wire_bytes, tok_count, dt = len(raw_t) * rounds, batch.ccc_wire.numel() * rounds, batch.ids_u16.numel() * rounds, batch.elapsed_s
    print(
        f"streams={len(gifs)} rounds={rounds} total_gifs={len(gifs)*rounds} elapsed_s={dt:.6f} "
        f"commits={batch.gpu_commits} ane_planes={batch.ane_planes}\n"
        f"in_MB={in_bytes/1e6:.2f} in_GBps={in_bytes/dt/1e9:.3f} "
        f"wire_MB={wire_bytes/1e6:.2f} wire_GBps={wire_bytes/dt/1e9:.3f} "
        f"toks_M={tok_count/1e6:.3f} Mtok_s={tok_count/dt/1e6:.2f} ID_GBps={tok_count*2/dt/1e9:.3f}\n"
        f"wire_roundtrip_exact={wire_exact} strict_valid={strict_ok}/{n_audit} "
        f"zero_lifted={zero_lifted}/{n_audit} id_mismatches={id_mismatches} "
        f"scope_mismatches={scope_mismatches} field0_frames={tuple(sample_field.frames_bgra.shape)} "
        f"homestuck_markup_exact={hs_exact} engram_shape={tuple(engrams.shape)}"
    )
