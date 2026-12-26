"""Plan-9 open-domain octet-stream namespace for CCA1 tokenization & Bricken beams.

Zero hardcoded sources, zero static demo domains, zero subprocesses, zero temp
files. Every request is a pure in-process octet lookup:

    ns = BeamNamespace.from_toml("configs/data/cca_open_sources.toml")
    resp = ns.read("/items/docs:0000/beam/outline/play")   # OctetResponse(data, mime)

A thin optional HTTP mount (`serve`) delegates 100% of requests straight to
`ns.read(path)` so any browser or tool can inspect and play arbitrary beams over
any TOML-declared folder, Parquet table, or in-memory SQLite media database.
"""
from __future__ import annotations

import argparse
import importlib
import io
import json
import math
import struct
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from src.data.cca.loader import DataCatalog, OctetRecord
from src.data.cca.mp3_closure import (
    MP3ClosureDoc,
    TAG_FRMH,
    TAG_M3HD,
    decode_band_tag,
    encode_mp3_closure,
    repack_mp3_from_beam_wire,
)
from src.data.cca.stripper import ROOT_PARENT, ByteSpan, strip_auto, tag4
from src.data.header import (
    beam,
    beam_sites,
    close_ancestors,
    detokenize,
    tokenize_spans,
    tokenize_stages,
)

SPAN_SUPPORT = 6
SPAN_VALUES = 7


class OctetResponse(NamedTuple):
    data: bytes
    mime: str
    status: int = 200


class BeamSpec(NamedTuple):
    name: str
    label: str
    kind: str  # "image" | "video" | "audio" | "text" | "meta" | "haar"
    mask: tuple[int, ...] = ()
    haar_modes: tuple[int, ...] = ()
    ext_shift_r: int = 64


# ---------------------------------------------------------------------------
# Reversible 2D Integer Haar Lifting (In-Process NumPy, Zero Subprocess)
# ---------------------------------------------------------------------------

def haar2d_fwd(img: np.ndarray, levels: int = 5) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    cur = img.astype(np.int64)
    details: list[np.ndarray] = []
    shapes: list[tuple[int, int]] = []
    for _ in range(levels):
        h, w, c = cur.shape
        shapes.append((h, w))
        hp, wp = h + (h & 1), w + (w & 1)
        if hp != h or wp != w:
            pad = np.zeros((hp, wp, c), dtype=np.int64)
            pad[:h, :w] = cur
            if hp > h: pad[h, :w] = cur[h - 1]
            if wp > w: pad[:h, w] = cur[:, w - 1]
            if hp > h and wp > w: pad[h, w] = cur[h - 1, w - 1]
            cur = pad
        d_r = cur[:, 1::2] - cur[:, 0::2]
        s_r = cur[:, 0::2] + (d_r >> 1)
        d_ll = s_r[1::2] - s_r[0::2]
        ll   = s_r[0::2] + (d_ll >> 1)
        d_hl = d_r[1::2] - d_r[0::2]
        hl   = d_r[0::2] + (d_hl >> 1)
        details.append(np.stack((d_ll, hl, d_hl), axis=0))
        cur = ll
    return [cur] + list(reversed(details)), list(reversed(shapes))


def haar2d_inv(stages: list[np.ndarray], shapes: list[tuple[int, int]]) -> np.ndarray:
    cur = stages[0]
    for det, (h, w) in zip(stages[1:], shapes):
        d_ll, hl, d_hl = det[0], det[1], det[2]
        s_r0 = cur - (d_ll >> 1)
        s_r1 = d_ll + s_r0
        d_r0 = hl - (d_hl >> 1)
        d_r1 = d_hl + d_r0
        hp, wp = s_r0.shape[0] * 2, s_r0.shape[1] * 2
        c = cur.shape[2]
        s_r = np.empty((hp, wp // 2, c), dtype=np.int64)
        s_r[0::2], s_r[1::2] = s_r0, s_r1
        d_r = np.empty((hp, wp // 2, c), dtype=np.int64)
        d_r[0::2], d_r[1::2] = d_r0, d_r1
        x0 = s_r - (d_r >> 1)
        x1 = d_r + x0
        rec = np.empty((hp, wp, c), dtype=np.int64)
        rec[:, 0::2], rec[:, 1::2] = x0, x1
        cur = rec[:h, :w]
    return np.clip(cur, 0, 255).astype(np.uint8)


def haar_roi_sites(shapes: list[tuple[int, int]], levels: int, roi: tuple[int, int, int, int], c: int) -> list[list[int]]:
    y0, x0, y1, x1 = roi
    per_stage: list[list[int]] = [[]]
    for idx, (h, w) in enumerate(shapes):
        scale = 1 << (levels - idx)
        dh, dw = (h + 1) // 2, (w + 1) // 2
        ry0, ry1 = max(0, y0 // scale), min(dh, (y1 + scale - 1) // scale)
        rx0, rx1 = max(0, x0 // scale), min(dw, (x1 + scale - 1) // scale)
        b_g, y_g, x_g, c_g = np.meshgrid(
            np.arange(3, dtype=np.int64),
            np.arange(ry0, ry1, dtype=np.int64),
            np.arange(rx0, rx1, dtype=np.int64),
            np.arange(c, dtype=np.int64),
            indexing="ij",
        )
        per_stage.append((((b_g * dh + y_g) * dw + x_g) * c + c_g).ravel().tolist())
    return per_stage


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)


def _media():
    return importlib.import_module("_cca_media")


def stage_payload_bytes(forest) -> list[int]:
    rec = forest.records[0]
    n_st = rec.stage_hi - rec.stage_lo
    out = [0] * n_st
    for sp in forest.spans:
        if sp.kind in (SPAN_SUPPORT, SPAN_VALUES) and rec.stage_lo <= sp.owner < rec.stage_hi:
            out[sp.owner - rec.stage_lo] += sp.wire_hi - sp.wire_lo
    return out


def slice_stages_by_tag(forest, allowed_tags: set[int]) -> bytes:
    """Slice raw bytes for stages matching `allowed_tags` directly from a CCA1
    Forest in O(N) without touching the original source file."""
    raw_all = forest.restore_bytes(0)
    rec = forest.records[0]
    stages = forest.stages
    out = bytearray()
    off = 0
    for g in range(rec.stage_lo, rec.stage_hi):
        st = stages[g]
        nxt = off + st.extent
        if st.stride in allowed_tags:
            out.extend(raw_all[off:nxt])
        off = nxt
    return bytes(out)


def _zero_fill_beam(raw: bytes, spans: list[ByteSpan], closed: list[int]) -> bytes:
    buf = bytearray(len(raw))
    for i, keep in enumerate(closed):
        if keep:
            lo, hi = spans[i].lo, spans[i].hi
            buf[lo:hi] = raw[lo:hi]
    return bytes(buf)


# ---------------------------------------------------------------------------
# Auto-Derived Semantic Beam Menus (Pure Format Dispatch, Zero Source Names)
# ---------------------------------------------------------------------------

def _auto_beams(fmt: str, spans: list[ByteSpan]) -> list[BeamSpec]:
    n = len(spans)
    full = tuple([1] * n)
    match fmt:
        case "jpeg":
            sos_t, eoi_t, dht_t = tag4(b"SOS "), tag4(b"EOI "), tag4(b"DHT ")
            sos_idx = [i for i, sp in enumerate(spans) if sp.tag == sos_t]
            eoi_idx = {i for i, sp in enumerate(spans) if sp.tag == eoi_t}
            if not sos_idx:
                return [BeamSpec("full", "full JPEG", "image", full)]
            first_sos = sos_idx[0]
            out: list[BeamSpec] = []
            picks = sorted(set([1, 2, 3, max(1, len(sos_idx) // 2), max(1, (3 * len(sos_idx)) // 4), len(sos_idx)]))
            for k in picks:
                if k > len(sos_idx):
                    continue
                cutoff = sos_idx[k] if k < len(sos_idx) else (min(eoi_idx) if eoi_idx else n)
                end_i = cutoff
                while end_i > first_sos and spans[end_i - 1].tag == dht_t:
                    end_i -= 1
                mask = tuple(1 if (i < end_i or i in eoi_idx) else 0 for i in range(n))
                lbl = f"scans 1..{k}" if k < len(sos_idx) else f"all {k} scans (exact)"
                out.append(BeamSpec(f"scans_{k}", lbl, "image", mask))
            return out

        case "mpeg":
            t_pack, t_sysh, t_seqh, t_goph = tag4(b"PACK"), tag4(b"SYSH"), tag4(b"SEQH"), tag4(b"GOPH")
            t_pici, t_slic, t_apes, t_pesd = tag4(b"PICI"), tag4(b"SLIC"), tag4(b"APES"), tag4(b"PESD")
            is_i = [sp.tag == t_pici for sp in spans]
            i_slices: dict[int, list[int]] = {}
            for i, sp in enumerate(spans):
                if sp.tag == t_slic and sp.parent != ROOT_PARENT and is_i[sp.parent]:
                    i_slices.setdefault(sp.parent, []).append(i)
            m_hdr = tuple(1 if sp.tag in (t_pack, t_sysh, t_seqh, t_goph, t_pici) else 0 for sp in spans)
            m_aud = tuple(1 if (sp.tag == t_apes or (sp.tag == t_pesd and sp.parent != ROOT_PARENT and spans[sp.parent].tag == t_apes)) else 0 for sp in spans)
            mid_set = {idx for sl in i_slices.values() for idx in sl[len(sl) // 3 : (2 * len(sl)) // 3]}
            all_i_set = {idx for sl in i_slices.values() for idx in sl}
            m_mid = tuple(1 if (m_hdr[i] or i in mid_set) else 0 for i in range(n))
            m_i   = tuple(1 if (m_hdr[i] or i in all_i_set) else 0 for i in range(n))
            beams = [BeamSpec("headers", "headers-only (Seq/GOP/I)", "meta", m_hdr)]
            if any(m_aud):
                beams.append(BeamSpec("audio_only", "audio-only (video ZTC=0)", "audio", m_aud))
            if mid_set:
                beams.append(BeamSpec("i_mid_roi", "I-frame middle-1/3 slice ROI", "video", m_mid))
            if all_i_set:
                beams.append(BeamSpec("i_only", "I-frames only (P/B ZTC=0)", "video", m_i))
            beams.append(BeamSpec("full", "full lossless MPEG-2", "video", full))
            return beams

        case "mp4":
            t_mdat, t_vchk, t_achk, t_mgap = tag4(b"mdat"), tag4(b"VCHK"), tag4(b"ACHK"), tag4(b"MGAP")
            media_i = [i for i, sp in enumerate(spans) if sp.tag in (t_vchk, t_achk, t_mgap)]
            m_idx = tuple(0 if sp.tag in (t_mdat, t_vchk, t_achk, t_mgap) else 1 for sp in spans)
            m_aud = tuple(1 if (m_idx[i] or spans[i].tag == t_achk) else 0 for i in range(n))
            beams = [BeamSpec("index_only", "index-only (ftyp+moov, mdat=0)", "meta", m_idx)]
            if any(sp.tag == t_achk for sp in spans):
                beams.append(BeamSpec("audio_only", "audio-track-only (ACHK)", "audio", m_aud))
            if media_i:
                c25 = set(media_i[: max(1, len(media_i) // 4)])
                c50 = set(media_i[: max(1, len(media_i) // 2)])
                beams.append(BeamSpec("first_25", "first 25% media chunks", "video", tuple(1 if (m_idx[i] or i in c25) else 0 for i in range(n))))
                beams.append(BeamSpec("first_50", "first 50% media chunks", "video", tuple(1 if (m_idx[i] or i in c50) else 0 for i in range(n))))
            beams.append(BeamSpec("full", "full lossless MP4", "video", full))
            return beams

        case "mp3":
            # Closure-causal MP3 beams are constructed from MP3ClosureDoc in _MountedItem.ensure_loaded.
            return [BeamSpec("full", "full lossless MP3", "audio", full)]

        case "text":
            h_tags = {tag4(f"H{k}  ".encode()) for k in range(1, 7)}
            t_code, t_h2 = tag4(b"CODE"), tag4(b"H2  ")
            depths = []
            for i, sp in enumerate(spans):
                depths.append(0 if sp.parent == ROOT_PARENT else depths[sp.parent] + 1)
            m_out = tuple(1 if sp.tag in h_tags else 0 for sp in spans)
            h2s = [i for i, sp in enumerate(spans) if sp.tag == t_h2]
            beams = []
            if any(m_out):
                beams.append(BeamSpec("outline", "outline-only (H1..H6)", "text", m_out))
            if h2s:
                tgt = h2s[min(2, len(h2s) - 1)]
                in_sec = [False] * n
                in_sec[tgt] = True
                for i, sp in enumerate(spans):
                    if sp.parent != ROOT_PARENT and in_sec[sp.parent]:
                        in_sec[i] = True
                beams.append(BeamSpec("one_section", "outline + 1 requested section", "text",
                                      tuple(1 if (m_out[i] or in_sec[i]) else 0 for i in range(n))))
            beams.extend([
                BeamSpec("depth_1", "depth <= 1", "text", tuple(1 if depths[i] <= 1 else 0 for i in range(n))),
                BeamSpec("depth_2", "depth <= 2", "text", tuple(1 if depths[i] <= 2 else 0 for i in range(n))),
                BeamSpec("prose_no_code", "prose only (CODE ZTC=0)", "text", tuple(0 if sp.tag == t_code else 1 for sp in spans)),
                BeamSpec("full", "full lossless document", "text", full),
            ])
            return beams

        case _:
            return [
                BeamSpec("first_25", "first 25% spans", "meta", tuple(1 if i < max(1, n // 4) else 0 for i in range(n))),
                BeamSpec("first_50", "first 50% spans", "meta", tuple(1 if i < max(1, n // 2) else 0 for i in range(n))),
                BeamSpec("full", "full lossless stream", "meta", full),
            ]


class _MountedItem:
    """Lazily tokenized CCA1 DAG or Haar field for one catalog record."""

    def __init__(self, rec: OctetRecord, raw_override: bytes | None = None, fmt_override: str = ""):
        self.rec = rec
        self._raw = raw_override
        self._fmt_override = fmt_override
        self._loaded = False
        self.fmt = ""
        self.spans: list[ByteSpan] = []
        self.full_wire = b""
        self.full_forest = None
        self.stage_bytes: list[int] = []
        self.beams: dict[str, BeamSpec] = {}
        # Optional 2D Haar state for raster image items
        self.haar_img: np.ndarray | None = None
        self.haar_stages: list[np.ndarray] = []
        self.haar_shapes: list[tuple[int, int]] = []
        self.haar_wire = b""
        self.haar_forest = None
        self.haar_roi: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.haar_roi_sites: list[list[int]] = []
        self.mp3_doc: MP3ClosureDoc | None = None

    @property
    def raw(self) -> bytes:
        if self._raw is None:
            self._raw = self.rec.read_bytes()
        return self._raw

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        data = self.raw
        fmt, spans = strip_auto(data)
        self.fmt = self._fmt_override or fmt

        if self.fmt == "mp3":
            doc = encode_mp3_closure(data)
            if doc is not None:
                self.mp3_doc = doc
                self.full_wire = doc.wire
                self.full_forest = detokenize(doc.wire)
                self.stage_bytes = stage_payload_bytes(self.full_forest)
                # Build data- & compression-conditioned closure beams (zero blind temporal slicing!):
                # Compute median granule p23_bits directly from the encoder's own bit allocation.
                p23_vals = sorted(m[4] for m in doc.stage_meta if m[3] == 0 and m[4] > 0)
                med_p23 = p23_vals[len(p23_vals) // 2] if p23_vals else 512

                def mk_mask(pred) -> tuple[int, ...]:
                    out = []
                    for tag, meta in zip(doc.stage_tags, doc.stage_meta):
                        if tag in (TAG_M3HD, TAG_FRMH):
                            out.append(1)
                        else:
                            dec = decode_band_tag(tag)
                            out.append(1 if (dec is not None and pred(dec[0], dec[1], dec[2], meta[4])) else 0)
                    return tuple(out)

                n_st = len(doc.stage_tags)
                # Pure structural DAG beams:
                #   mid_low         <- mid_core <- mid_full    <- full
                #   mid_low         <- mid_core <- stereo_core <- full
                #   mid_low         <- psycho_adaptive         <- full
                self.beams = {b.name: b for b in (
                    BeamSpec("mid_low",         "Mid low-freq spectral base (Side+mid/hi ZTC=0)",       "audio",
                             mk_mask(lambda band, ch, tr, p23: ch == 0 and band <= 1)),
                    BeamSpec("mid_core",        "Mid low+mid spectral core (Side+hi ZTC=0)",            "audio",
                             mk_mask(lambda band, ch, tr, p23: ch == 0 and band <= 2)),
                    BeamSpec("mid_full",        "Mid full-bandwidth (Joint-Stereo Side ZTC=0)",         "audio",
                             mk_mask(lambda band, ch, tr, p23: ch == 0)),
                    BeamSpec("stereo_core",     "Stereo Mid+Side low+mid (high-freq/count1 ZTC=0)",     "audio",
                             mk_mask(lambda band, ch, tr, p23: band <= 2)),
                    BeamSpec("psycho_adaptive", "Psychoacoustic transient+energy adaptive beam",        "audio",
                             mk_mask(lambda band, ch, tr, p23: (ch == 0 and band <= 1) or tr or (p23 >= med_p23))),
                    BeamSpec("full",            "Full lossless ISO Layer III closure MP3",              "audio",
                             tuple([1] * n_st)),
                )}
                self.spans = []
                return

        self.spans = spans
        self.full_wire = tokenize_spans(data, spans)
        self.full_forest = detokenize(self.full_wire)
        self.stage_bytes = stage_payload_bytes(self.full_forest)

        if self.fmt == "png":
            # Raster image: mount 5-level 2D Haar Bricken beam algebra directly!
            img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            h, w, c = img.shape
            levels = 5
            st, sh = haar2d_fwd(img, levels)
            meta = struct.pack("<IIII", h, w, c, levels)
            self.haar_img = img
            self.haar_stages = st
            self.haar_shapes = sh
            self.haar_wire = tokenize_stages(tag4(b"HAAR"), meta, [np.ascontiguousarray(x.ravel(), dtype=np.int64) for x in st])
            self.haar_forest = detokenize(self.haar_wire)
            rh, rw = min(256, h // 2), min(256, w // 2)
            y0, x0 = (h - rh) // 2, (w - rw) // 2
            self.haar_roi = (y0, x0, y0 + rh, x0 + rw)
            self.haar_roi_sites = haar_roi_sites(sh, levels, self.haar_roi, c)
            haar_specs = [
                BeamSpec("depth_0",  "coarse depth<=0 (LL only)",     "haar", haar_modes=(2, 0, 0, 0, 0, 0), ext_shift_r=64),
                BeamSpec("depth_1",  "coarse depth<=1",               "haar", haar_modes=(2, 2, 0, 0, 0, 0), ext_shift_r=64),
                BeamSpec("roi_ztc0", "base<=1 + exact ROI (ZTC=0)",   "haar", haar_modes=(2, 2, 1, 1, 1, 1), ext_shift_r=64),
                BeamSpec("roi_r5",   "base<=1 + exact ROI (shift=5)", "haar", haar_modes=(2, 2, 1, 1, 1, 1), ext_shift_r=5),
                BeamSpec("roi_r3",   "base<=1 + exact ROI (shift=3)", "haar", haar_modes=(2, 2, 1, 1, 1, 1), ext_shift_r=3),
                BeamSpec("roi_r1",   "base<=1 + exact ROI (shift=1)", "haar", haar_modes=(2, 2, 1, 1, 1, 1), ext_shift_r=1),
                BeamSpec("full",     "full lossless 2D Haar CCA1",    "haar", haar_modes=(2, 2, 2, 2, 2, 2), ext_shift_r=0),
            ]
            self.beams = {b.name: b for b in haar_specs}
        else:
            self.beams = {b.name: b for b in _auto_beams(self.fmt, spans)}

    def summary(self) -> dict:
        self.ensure_loaded()
        if self.fmt == "png" and self.haar_img is not None:
            h, w, c = self.haar_img.shape
            beams_meta = []
            for b in self.beams.values():
                wb = beam_sites(self.haar_forest, list(b.haar_modes), self.haar_roi_sites, ext_shift_r=b.ext_shift_r)
                beams_meta.append({
                    "name": b.name, "label": b.label, "kind": b.kind,
                    "wire_bytes": len(wb), "pct_cca1": round(100.0 * len(wb) / len(self.haar_wire), 2),
                    "pruned_bytes": 0,
                })
            return {
                "item_id": self.rec.item_id, "source": self.rec.source, "name": self.rec.name,
                "uri": self.rec.uri, "format": "haar", "raw_bytes": self.haar_img.nbytes,
                "wire_bytes": len(self.haar_wire), "num_spans": len(self.haar_stages),
                "width": w, "height": h, "roi": list(self.haar_roi), "beams": beams_meta,
            }
        beams_meta = []
        n_total_stages = len(self.mp3_doc.stage_tags) if self.mp3_doc is not None else len(self.spans)
        for b in self.beams.values():
            closed = list(close_ancestors(self.full_forest, list(b.mask)))
            wb = beam(self.full_forest, list(b.mask), drop_pruned=True, ext_shift_r=64)
            nk = sum(closed)
            kr = (sum(self.spans[i].hi - self.spans[i].lo for i, c in enumerate(closed) if c)
                  if self.spans else len(detokenize(wb).restore_bytes(0)))
            beams_meta.append({
                "name": b.name, "label": b.label, "kind": b.kind,
                "kept_spans": nk, "total_spans": n_total_stages,
                "wire_bytes": len(wb), "kept_raw": kr,
                "pct_cca1": round(100.0 * len(wb) / len(self.full_wire), 2),
                "pruned_bytes": 0,
            })
        info = {
            "item_id": self.rec.item_id, "source": self.rec.source, "name": self.rec.name,
            "uri": self.rec.uri, "format": self.fmt, "raw_bytes": len(self.raw),
            "wire_bytes": len(self.full_wire), "num_spans": n_total_stages, "beams": beams_meta,
        }
        if self.mp3_doc is not None:
            info["mp3_closure"] = {
                "frames": self.mp3_doc.num_frames,
                "reservoir_edges": self.mp3_doc.reservoir_edges,
                "scfsi_edges": self.mp3_doc.scfsi_edges,
                "transient_granules": self.mp3_doc.transient_granules,
            }
        return info


# ---------------------------------------------------------------------------
# Plan-9 Octet-Stream Namespace (`BeamNamespace`)
# ---------------------------------------------------------------------------

class BeamNamespace:
    """Open-domain Plan-9 octet-stream namespace backed exclusively by a TOML DataCatalog."""

    def __init__(self, catalog: DataCatalog, synthesize_derived: bool = True):
        self.catalog = catalog
        self._items: dict[str, _MountedItem] = {}
        for rec in catalog.records:
            # Skip raw unframed f32 audio windows as standalone items unless directly queried
            if rec.mime == "audio/x-raw-f32le":
                continue
            self._items[rec.item_id] = _MountedItem(rec)
        if synthesize_derived:
            self._mount_derived_containers()

    @classmethod
    def from_toml(cls, path: str | Path, synthesize_derived: bool = True) -> "BeamNamespace":
        return cls(DataCatalog.from_toml(path), synthesize_derived=synthesize_derived)

    def _mount_derived_containers(self) -> None:
        """If the TOML catalog provides raster stills or raw PCM windows (discovered purely
        by MIME type — zero hardcoded source names!), mount live in-RAM progressive JPEG,
        MPEG-2 PS, MP4, and MP3 streams using in-process Pillow & _cca_media AVIOContext."""
        stills = [r for r in self.catalog.records if r.mime in ("image/png", "image/jpeg")]
        pcms   = [r for r in self.catalog.records if r.mime == "audio/x-raw-f32le"]
        if stills:
            first_img = Image.open(io.BytesIO(stills[0].read_bytes())).convert("RGB")
            jbuf = io.BytesIO()
            first_img.save(jbuf, format="JPEG", quality=85, progressive=True)
            jraw = jbuf.getvalue()
            jrec = OctetRecord("derived:progressive_jpeg", "derived", f"{Path(stills[0].name).stem}_progressive.jpg",
                               f"derived://progressive-jpeg/{stills[0].item_id}", "image/jpeg", len(jraw), lambda b=jraw: b)
            self._items[jrec.item_id] = _MountedItem(jrec, raw_override=jraw)

        # In-process AVIOContext RAM muxing (zero subprocess, zero temp files!)
        if stills or pcms:
            try:
                med = _media()
            except ImportError:
                return
            pcm_buf = b""
            if pcms:
                arr = np.concatenate([np.frombuffer(r.read_bytes(), dtype=np.float32) for r in pcms[:16]])
                peak = float(np.max(np.abs(arr))) or 1.0
                pcm_buf = (arr * min(8.0, 0.7 / peak)).astype(np.float32).tobytes()
            rgb_buf = b""
            n_frames, fh, fw = 0, 540, 960
            if stills:
                frames = [
                    np.asarray(Image.open(io.BytesIO(r.read_bytes())).convert("RGB").resize((fw, fh), Image.Resampling.BILINEAR), dtype=np.uint8)
                    for r in stills[:16]
                ]
                n_frames = len(frames)
                rgb_buf = b"".join(f.tobytes() for f in frames)

            if n_frames:
                mpg_raw = med.encode_media(rgb_buf, n_frames, fh, fw, pcm_buf, 48000, 2, 6, "mpeg")
                mrec = OctetRecord("derived:mpeg2_ps", "derived", "stream_mpeg2_ps.mpg",
                                   "derived://in-process-avio/mpeg2-ps", "video/mpeg", len(mpg_raw), lambda b=mpg_raw: b)
                self._items[mrec.item_id] = _MountedItem(mrec, raw_override=mpg_raw)

                mp4_raw = med.encode_media(rgb_buf, n_frames, fh, fw, pcm_buf, 48000, 2, 6, "mp4")
                vrec = OctetRecord("derived:mp4_h264_aac", "derived", "stream_h264_aac.mp4",
                                   "derived://in-process-avio/mp4", "video/mp4", len(mp4_raw), lambda b=mp4_raw: b)
                self._items[vrec.item_id] = _MountedItem(vrec, raw_override=mp4_raw)

            if pcm_buf:
                mp3_raw = med.encode_media(b"", 0, 0, 0, pcm_buf, 48000, 2, 1, "mp3")
                arec = OctetRecord("derived:mp3_stereo", "derived", "stream_stereo_128k.mp3",
                                   "derived://in-process-avio/mp3", "audio/mpeg", len(mp3_raw), lambda b=mp3_raw: b)
                self._items[arec.item_id] = _MountedItem(arec, raw_override=mp3_raw)

    def _render_playable(self, item: _MountedItem, spec: BeamSpec, wire_b: bytes) -> OctetResponse:
        if spec.kind == "haar" and item.haar_img is not None:
            fb = detokenize(wire_b)
            rec_st = [np.asarray(fb.restore_stage_dense(s), dtype=np.int64).reshape(item.haar_stages[s].shape)
                      for s in range(len(item.haar_stages))]
            img = haar2d_inv(rec_st, item.haar_shapes)
            out = io.BytesIO()
            Image.fromarray(img).save(out, format="PNG", compress_level=1)
            return OctetResponse(out.getvalue(), "image/png")

        fb = detokenize(wire_b)
        restored = fb.restore_bytes(0)
        match item.fmt:
            case "jpeg":
                return OctetResponse(restored, "image/jpeg")
            case "mp3":
                if item.mp3_doc is not None:
                    return OctetResponse(repack_mp3_from_beam_wire(wire_b), "audio/mpeg")
                return OctetResponse(restored, "audio/mpeg")
            case "text":
                return OctetResponse(restored, "text/markdown; charset=utf-8")
            case "mpeg":
                if spec.kind == "meta":
                    return OctetResponse(restored, "application/octet-stream")
                med = _media()
                if spec.kind == "audio":
                    mp2 = slice_stages_by_tag(fb, {tag4(b"PESD")})
                    return OctetResponse(med.transcode_audio_mp3(mp2, ""), "audio/mpeg")
                if spec.name == "full":
                    return OctetResponse(med.transcode_video_mp4(restored, "mpeg", 0, 0.0), "video/mp4")
                es_tags = {tag4(b"SEQH"), tag4(b"SEQE"), tag4(b"GOPH"), tag4(b"PICI"),
                           tag4(b"PICP"), tag4(b"PICB"), tag4(b"PICH"), tag4(b"SLIC"),
                           tag4(b"ESEX"), tag4(b"ESCT")}
                m2v = slice_stages_by_tag(fb, es_tags)
                return OctetResponse(med.transcode_video_mp4(m2v, "mpegvideo", 1, 0.0), "video/mp4")
            case "mp4":
                if spec.kind == "meta":
                    return OctetResponse(restored, "application/octet-stream")
                if spec.name == "full":
                    return OctetResponse(restored, "video/mp4")
                med = _media()
                closed = list(close_ancestors(item.full_forest, list(spec.mask)))
                zf = _zero_fill_beam(item.raw, item.spans, closed)
                if spec.kind == "audio":
                    return OctetResponse(med.remux_audio_m4a(zf), "audio/mp4")
                max_s = 0.7 if spec.name == "first_25" else (1.35 if spec.name == "first_50" else 0.0)
                return OctetResponse(med.transcode_video_mp4(zf, "mp4", 0, max_s), "video/mp4")
            case _:
                return OctetResponse(restored, "application/octet-stream")

    def read(self, raw_path: str) -> OctetResponse:
        """Pure Plan-9 octet-stream read against the mounted open-domain namespace."""
        parsed = urllib.parse.urlsplit(raw_path)
        path = urllib.parse.unquote(parsed.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("", "/", "/index.html"):
            return OctetResponse(_OPEN_UI_HTML.encode("utf-8"), "text/html; charset=utf-8")

        if path == "/catalog.json":
            # Expose concise list first (metadata loads lazily per selected item or all small items)
            entries = []
            for iid, it in self._items.items():
                entries.append({
                    "item_id": iid, "source": it.rec.source, "name": it.rec.name,
                    "uri": it.rec.uri, "mime": it.rec.mime, "byte_length": it.rec.byte_length,
                })
            body = json.dumps({"title": self.catalog.title, "count": len(entries), "items": entries}).encode("utf-8")
            return OctetResponse(body, "application/json")

        parts = [p for p in path.split("/") if p]
        if len(parts) < 3 or parts[0] != "items":
            return OctetResponse(b"not found\n", "text/plain", 404)
        iid = parts[1]
        if iid not in self._items:
            return OctetResponse(f"unknown item: {iid}\n".encode(), "text/plain", 404)
        it = self._items[iid]
        it.ensure_loaded()

        match parts[2:]:
            case ["info.json"]:
                return OctetResponse(json.dumps(it.summary()).encode("utf-8"), "application/json")
            case ["raw"]:
                return OctetResponse(it.raw, it.rec.mime)
            case ["wire"]:
                return OctetResponse(it.haar_wire if it.fmt == "png" else it.full_wire, "application/octet-stream")
            case ["spans.json"]:
                rows = [{"idx": i, "lo": s.lo, "hi": s.hi, "parent": s.parent,
                         "tag": s.tag.to_bytes(4, "little").decode("ascii", "replace").strip()}
                        for i, s in enumerate(it.spans)]
                return OctetResponse(json.dumps(rows).encode("utf-8"), "application/json")
            case ["beam", "custom", target]:
                # Arbitrary user-selected semantic pruning query!
                if it.fmt == "png" and it.haar_img is not None:
                    bd = int(qs.get("base_depth", ["1"])[0])
                    r_sh = int(qs.get("ext_shift", ["64"])[0])
                    roi_str = qs.get("roi", [""])[0]
                    if roi_str:
                        y0, x0, y1, x1 = (int(v) for v in roi_str.split(","))
                        rsites = haar_roi_sites(it.haar_shapes, 5, (y0, x0, y1, x1), 3)
                    else:
                        rsites = it.haar_roi_sites
                    modes = [2 if s <= bd else 1 for s in range(len(it.haar_stages))]
                    wb = beam_sites(it.haar_forest, modes, rsites, ext_shift_r=r_sh)
                    if target == "wire":
                        return OctetResponse(wb, "application/octet-stream")
                    return self._render_playable(it, BeamSpec("custom", "custom", "haar"), wb)
                keep_csv = qs.get("keep", [""])[0]
                keep_set = {int(x) for x in keep_csv.split(",") if x.strip().isdigit()}
                mask = [1 if i in keep_set else 0 for i in range(len(it.spans))]
                wb = beam(it.full_forest, mask, drop_pruned=True, ext_shift_r=64)
                if target == "wire":
                    return OctetResponse(wb, "application/octet-stream")
                if target == "bytes":
                    return OctetResponse(detokenize(wb).restore_bytes(0), "application/octet-stream")
                return self._render_playable(it, BeamSpec("custom", "custom", "meta", tuple(mask)), wb)
            case ["beam", policy, target]:
                if policy not in it.beams:
                    return OctetResponse(f"unknown beam: {policy}\n".encode(), "text/plain", 404)
                spec = it.beams[policy]
                if spec.kind == "haar":
                    wb = beam_sites(it.haar_forest, list(spec.haar_modes), it.haar_roi_sites, ext_shift_r=spec.ext_shift_r)
                else:
                    wb = beam(it.full_forest, list(spec.mask), drop_pruned=True, ext_shift_r=64)
                match target:
                    case "wire": return OctetResponse(wb, "application/octet-stream")
                    case "bytes": return OctetResponse(detokenize(wb).restore_bytes(0) if spec.kind != "haar" else wb, "application/octet-stream")
                    case "play": return self._render_playable(it, spec, wb)
                    case "crop" if spec.kind == "haar" and it.haar_img is not None:
                        fb = detokenize(wb)
                        rec_st = [np.asarray(fb.restore_stage_dense(s), dtype=np.int64).reshape(it.haar_stages[s].shape)
                                  for s in range(len(it.haar_stages))]
                        img = haar2d_inv(rec_st, it.haar_shapes)
                        y0, x0, y1, x1 = it.haar_roi
                        crop = img[max(0, y0 - 32):min(img.shape[0], y1 + 32), max(0, x0 - 32):min(img.shape[1], x1 + 32)]
                        out = io.BytesIO()
                        Image.fromarray(crop).save(out, format="PNG", compress_level=1)
                        return OctetResponse(out.getvalue(), "image/png")
            case _:
                pass
        return OctetResponse(b"not found\n", "text/plain", 404)


# ---------------------------------------------------------------------------
# Open-Domain Interactive Viewer (Zero Hardcoded Items — Queries /catalog.json)
# ---------------------------------------------------------------------------

_OPEN_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CCA1 Plan-9 Open-Domain Bricken Beam Namespace</title>
<style>
  :root { --bg:#0d1015; --card:#141922; --line:#253042; --fg:#e6ecf5; --mut:#8c9ab0; --acc:#5cb8ff; --ok:#52d18c; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:13px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text",system-ui,sans-serif; display:grid; grid-template-columns:290px 1fr; min-height:100vh; }
  aside { border-right:1px solid var(--line); padding:14px; overflow:auto; background:#0f131b; }
  main { padding:18px 22px; overflow:auto; }
  h1 { margin:0 0 6px; font-size:15px; }
  h2 { margin:0 0 8px; font-size:15px; color:var(--acc); }
  .mut { color:var(--mut); font-size:11px; }
  code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px; background:#1c2330; padding:1px 4px; border-radius:3px; }
  .item-btn { display:block; width:100%; text-align:left; background:transparent; color:var(--fg); border:1px solid transparent; border-radius:6px; padding:7px 8px; margin:3px 0; cursor:pointer; }
  .item-btn:hover { background:#18202c; }
  .item-btn.active { background:#1c2b40; border-color:var(--acc); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px; margin-top:12px; }
  .ctrl { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin:8px 0 12px; }
  input[type=range] { flex:1; min-width:180px; accent-color:var(--acc); }
  .pill { padding:2px 7px; border-radius:4px; background:#1c2432; border:1px solid var(--line); font-family:ui-monospace,monospace; font-size:11px; }
  .ok { color:var(--ok); border-color:#244a38; }
  .stage { position:relative; background:#07090d; border:1px solid var(--line); border-radius:6px; overflow:hidden; }
  .stage img, .stage video { display:block; width:100%; max-height:72vh; object-fit:contain; background:#000; }
  .stage audio { width:100%; margin:14px 0; }
  .roi { position:absolute; border:2px solid #52d18c; pointer-events:none; }
  pre { margin:0; padding:12px; max-height:68vh; overflow:auto; background:#090c11; border:1px solid var(--line); border-radius:6px; font:12px/1.45 ui-monospace,monospace; white-space:pre-wrap; }
  .tabs { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px; }
  button.tab { background:#1c2330; color:var(--fg); border:1px solid var(--line); border-radius:4px; padding:4px 9px; cursor:pointer; font-size:12px; }
  button.tab.active { background:#223854; border-color:var(--acc); color:#fff; }
  a { color:var(--acc); }
</style>
</head>
<body>
<aside>
  <h1 id="cat-title">CCA1 Namespace</h1>
  <div class="mut" style="margin-bottom:10px;">Live Plan-9 octet mount · TOML-backed · zero static demos · zero subprocesses</div>
  <div id="list"></div>
</aside>
<main>
  <h2 id="title">Select an item from the mounted TOML catalog</h2>
  <div id="sub" class="mut"></div>
  <div id="view" class="card" style="display:none;"></div>
</main>
<script>
let catalog = null;
async function boot() {
  catalog = await (await fetch('/catalog.json')).json();
  document.getElementById('cat-title').textContent = catalog.title;
  const list = document.getElementById('list');
  // Put derived progressive/video/audio streams + first still + docs up front for instant access
  catalog.items.forEach((it, idx) => {
    const b = document.createElement('button');
    b.className = 'item-btn';
    b.dataset.id = it.item_id;
    b.innerHTML = `<div><strong>${it.name}</strong></div><div class="mut">${it.source} · ${it.mime} · ${it.byte_length.toLocaleString()} B</div>`;
    b.onclick = () => openItem(it.item_id);
    list.appendChild(b);
  });
  const first = catalog.items.find(x => x.source === 'derived') || catalog.items[0];
  if (first) openItem(first.item_id);
}

async function openItem(id) {
  document.querySelectorAll('.item-btn').forEach(b => b.classList.toggle('active', b.dataset.id === id));
  const info = await (await fetch(`/items/${encodeURIComponent(id)}/info.json`)).json();
  document.getElementById('title').textContent = `${info.name} (${info.format})`;
  document.getElementById('sub').innerHTML =
    `<code>${info.item_id}</code> · uri=<code>${info.uri}</code> · raw=${info.raw_bytes.toLocaleString()} B · full CCA1=${info.wire_bytes.toLocaleString()} B · spans=${info.num_spans} · <a href="/items/${encodeURIComponent(id)}/wire">download CCA1 wire</a>`;
  const view = document.getElementById('view');
  view.style.display = 'block';
  view.innerHTML = `<div class="tabs" id="btabs"></div><div id="bmeta" class="ctrl"></div><div id="bstage" class="stage"></div>`;
  const tabs = document.getElementById('btabs');

  async function selectBeam(idx) {
    const b = info.beams[idx];
    [...tabs.children].forEach((el, i) => el.classList.toggle('active', i === idx));
    const urlPlay = `/items/${encodeURIComponent(id)}/beam/${encodeURIComponent(b.name)}/play`;
    const urlWire = `/items/${encodeURIComponent(id)}/beam/${encodeURIComponent(b.name)}/wire`;
    document.getElementById('bmeta').innerHTML =
      `<span class="pill">${b.label}</span>` +
      (b.kept_spans !== undefined ? `<span class="pill">|C|=${b.kept_spans}/${b.total_spans}</span>` : '') +
      `<span class="pill">wire=${b.wire_bytes.toLocaleString()} B (${b.pct_cca1}% CCA1)</span>` +
      `<span class="pill ok">pruned=0 B</span>` +
      `<a href="${urlWire}">beam.cca1</a> · <a href="${urlPlay}">playable octets</a>`;
    const st = document.getElementById('bstage');
    if (b.kind === 'haar' || b.kind === 'image') {
      st.innerHTML = `<img src="${urlPlay}" alt="${b.label}">`;
    } else if (b.kind === 'video') {
      st.innerHTML = `<video controls loop playsinline autoplay muted src="${urlPlay}"></video>`;
    } else if (b.kind === 'audio') {
      st.innerHTML = `<div style="padding:14px;"><audio controls autoplay src="${urlPlay}"></audio></div>`;
    } else if (b.kind === 'text') {
      const txt = await (await fetch(urlPlay)).text();
      st.innerHTML = `<pre></pre>`;
      st.querySelector('pre').textContent = txt.slice(0, 30000);
    } else {
      const buf = await (await fetch(urlPlay)).arrayBuffer();
      const u8 = new Uint8Array(buf.slice(0, 512));
      const hex = [...u8].map(x => x.toString(16).padStart(2, '0')).join(' ');
      st.innerHTML = `<pre>Framing/metadata-only beam (${buf.byteLength.toLocaleString()} B; all media payloads zero-tree omitted):\n\n${hex}</pre>`;
    }
  }

  info.beams.forEach((b, idx) => {
    const btn = document.createElement('button');
    btn.className = 'tab';
    btn.textContent = `${b.label} (${b.pct_cca1}%)`;
    btn.onclick = () => selectBeam(idx);
    tabs.appendChild(btn);
  });
  selectBeam(Math.min(1, info.beams.length - 1));
}
boot();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Thin Optional Plan-9 HTTP Mount (Delegates 100% to `ns.read(path)`)
# ---------------------------------------------------------------------------

def serve(ns: BeamNamespace, host: str = "127.0.0.1", port: int = 8765) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            resp = ns.read(self.path)
            data = resp.data
            rng = self.headers.get("Range")
            if resp.status == 200 and rng and rng.startswith("bytes="):
                spec = rng[6:].split(",", 1)[0].strip()
                lo_s, hi_s = spec.split("-", 1)
                lo = int(lo_s) if lo_s else 0
                hi = int(hi_s) if hi_s else (len(data) - 1)
                hi = min(hi, len(data) - 1)
                if 0 <= lo <= hi < len(data):
                    chunk = data[lo : hi + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", resp.mime)
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args) -> None:
            pass

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"BeamNamespace mounted at http://{host}:{port}/ ({len(ns._items)} items from TOML)", flush=True)
    srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan-9 open-domain CCA1 Bricken Beam namespace")
    ap.add_argument("--config", type=Path, required=True, help="TOML data catalog path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-derived", action="store_true", help="Do not synthesize derived streams from stills/PCM")
    args = ap.parse_args()
    ns = BeamNamespace.from_toml(args.config, synthesize_derived=not args.no_derived)
    serve(ns, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
