"""Faster-than-realtime egocentric rollout drivers for HTML5 Sburb worlds, Tier-1 SWF timelines & Tier-2/3 SWF graphs.

Executes:
  1. Uncapped multi-character HTML5 Sburb worlds (Openbound Parts 1-3: 05260, 05305, 05395) with fixed-point
     remote XML portal closure and cycle-checked full-dialog draining.
  2. Full-timeline deterministic Ruffle WASM rasterization (`rollout_swf_timeline`) across all Tier-1 cinematic
     `[S]` Flash animations (`0 .. num_frames - 1` + multi-SWF child segments), emitting `(T=1, R=3)` STG0 motion
     chirplets, synchronized >95%-Opus AUD0 audio chirplets, and visually grounded TEXT.
  3. Novelty-terminated directed State-Affordance frontier exploration (`rollout_swf_graph`) with full dialog
     pagination, corridor ray-walks, deterministic virtual-clock prefix replay backtracking, and Inkling-2-Mini
     semantic tie-breaking across Tier-2/3 interactive SWFs.

Uses a zero-base64 binary RGBA localhost sink (`POST /__frame_sink` -> `MAP_SHARED` unified memory) and merges
dynamically loaded child `.swf` / `.xml` text catalogs on the fly.
"""
from __future__ import annotations

import base64
from collections import deque
from collections.abc import Callable
import csv
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from typing import NamedTuple
import urllib.parse
import urllib.request
import zlib

from PIL import Image
import torch
import torch.nn.functional as F

from src.artifact_publication import bytes_sha256

from ..source_sampling import mix_uint64_scalar as splitmix64
from .computer_use import (
    BTN_LEFT,
    CU01RolloutConfig,
    ComputerUseAction,
    EgocentricEpoch,
    HID_KEY_DOWN,
    HID_KEY_ENTER,
    HID_KEY_LEFT,
    HID_KEY_RIGHT,
    HID_KEY_SPACE,
    HID_KEY_UP,
    MILD_OCR_CU01_CONFIG,
    encode_cu01_rollout_wire,
)
from .corpus_stores import FileSlice, iter_uhc_pack_slices, iter_zip_stream_slices
from .page_renderer import ground_stage_text_to_image
from .slab_db import _alloc_shared_u8, pread_file_slice
from .source_codecs import MuxReencodeConfig, _pcm_to_wav_bytes, opus_reference_transcode_pcm
from .swf_inspect import SWFTextAndAffordances, classify_swf_engine_tier, extract_swf_text_and_buttons

DEFAULT_CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_RUFFLE_WEB_DIR = Path(
    "/Users/mdot/datasets/uhc-v2-works-ccctok-768-20261226/flash/Flash Atlas.app/Contents/Resources"
)
OPENBOUND_ENTRIES: tuple[str, ...] = (
    "storyfiles/hs2/05260/05260.html",
    "storyfiles/hs2/05305/05305.html",
    "storyfiles/hs2/05395/05395.html",
)

_TWIN_SUFFIX_RE = re.compile(r"_(?:bolin_hqbaked|bolin_hq|hqbaked|hq|bolin|soluslunes)(?=\.swf$)", re.IGNORECASE)
_SPEAKER_RE = re.compile(r"\b([A-Z][A-Z0-9_]{2,15})\s*:")
_XML_TEXT_RE = re.compile(r">([^<>]{4,400})<")
_NON_STORY_CHROME = frozenset({"volcontrol", "sounderz", "reset", "zooms2", "hitzone"})

ChoicePolicyFn = Callable[[torch.Tensor, list[dict[str, object]], dict[str, object]], int]


class ArchiveWork(NamedTuple):
    canon_id: str
    rel_path: str
    engine: str
    tier: int
    primary_slice: FileSlice
    byte_length: int
    twin_slices: tuple[tuple[str, int, FileSlice], ...]
    swf_info: SWFTextAndAffordances | None


class AffordanceEdge(NamedTuple):
    kind: str
    x: int
    y: int
    key_name: str
    hold_ticks: int
    label: str
    pointer: bool = False


class FrontierNode(NamedTuple):
    state_key: int
    replay_prefix: tuple[AffordanceEdge, ...]
    unvisited_edges: tuple[AffordanceEdge, ...]


class RolloutCapture(NamedTuple):
    source_id: str
    engine: str
    viewport_wh: tuple[int, int]
    fps: float
    virtual_ticks: int
    wall_elapsed_s: float
    epochs: tuple[EgocentricEpoch, ...]
    wire: bytes
    prompt_cut: int
    rooms_visited: tuple[str, ...]
    speakers_seen: tuple[str, ...]


def _hash_bytes64(raw: bytes) -> int:
    h = 0x9E3779B97F4A7C15
    for i in range(0, len(raw), 8):
        chunk = int.from_bytes(raw[i:i + 8], "little")
        h = splitmix64(h ^ chunk)
    return splitmix64(h ^ len(raw))


def compute_stage_state_key(
    obs_frame: int,
    child_urls: tuple[str, ...] | list[str],
    rgb_u8: torch.Tensor | None,
    grounded_txt: str = "",
) -> int:
    """Compute a 64-bit visual + structural state fingerprint (frame, child loads, 8x9 luma dHash, grounded text)."""
    dhash = 0
    if rgb_u8 is not None and rgb_u8.numel() > 0:
        t = rgb_u8[0] if rgb_u8.ndim == 4 else rgb_u8
        f32 = t[..., :3].to(torch.float32)
        luma = (0.299 * f32[..., 0] + 0.587 * f32[..., 1] + 0.114 * f32[..., 2]).unsqueeze(0).unsqueeze(0)
        small = F.adaptive_avg_pool2d(luma, (8, 9))[0, 0]
        bits = (small[:, 1:] > small[:, :-1]).reshape(-1).tolist()
        for b_i, bit in enumerate(bits):
            if bit:
                dhash |= 1 << b_i
    ch_h = _hash_bytes64("|".join(sorted(set(child_urls))).encode("utf-8", errors="replace"))
    tx_h = _hash_bytes64(" ".join(grounded_txt.split()).encode("utf-8", errors="replace"))
    return splitmix64(int(obs_frame) ^ splitmix64(dhash ^ ch_h) ^ tx_h)


def _mean_frame_l1(a: torch.Tensor | None, b: torch.Tensor | None) -> float:
    if a is None or b is None or a.numel() == 0 or b.numel() == 0 or a.shape != b.shape:
        return 255.0
    sa = a[..., ::2, ::2, :] if a.ndim == 4 else a[::2, ::2, :]
    sb = b[..., ::2, ::2, :] if b.ndim == 4 else b[::2, ::2, :]
    return float((sa.to(torch.int16) - sb.to(torch.int16)).abs().to(torch.float32).mean().item())


def _has_glyph_band_change(cur: torch.Tensor | None, prev: torch.Tensor | None) -> bool:
    """Fast horizontal high-frequency edge detector so unchanging graphic pans skip redundant Vision OCR."""
    if cur is None or cur.numel() == 0:
        return False
    if prev is None or prev.shape != cur.shape:
        return True
    c = cur[0] if cur.ndim == 4 else cur
    p = prev[0] if prev.ndim == 4 else prev
    diff = (c[::2, ::2, :3].to(torch.int16) - p[::2, ::2, :3].to(torch.int16)).abs()
    if float(diff.to(torch.float32).mean().item()) < 0.8:
        return False
    horiz_edge = (c[::2, 1::2, 1].to(torch.int16) - c[::2, :-1:2, 1].to(torch.int16)).abs()
    return float((horiz_edge > 42).to(torch.float32).mean().item()) >= 0.008


def _is_corner_chrome(cx: int, cy: int, h_st: int, lbl: str = "") -> bool:
    low = lbl.lower()
    if low in _NON_STORY_CHROME or any(k in low for k in ("volcontrol", "sounderz", "mute", "zooms2")):
        return True
    return cx < 52 and (cy < 40 or cy > h_st - 40)


def _read_work_bytes(sl: FileSlice, byte_length: int) -> bytes:
    sz = byte_length if byte_length > 0 else (sl.path.stat().st_size if sl.deflate_bytes == 0 and sl.offset == 0 else 0)
    return pread_file_slice(sl.path, sl.offset, sz, sl.deflate_bytes, sl.gzip_offset)


def discover_all_flash_and_sburb_works(
    pack_root: Path,
    archive_zip: Path | None = None,
    atlas_root: Path | None = None,
) -> list[ArchiveWork]:
    """Discover all Openbound HTML5 worlds + all distinct SWFs across `Asset_Pack` U `homestuckarchive.zip`."""
    pack_root = pack_root.resolve()
    atlas_tiers: dict[str, int] = {}
    if atlas_root is not None and (atlas_root / "public/swf.tsv").is_file():
        plays = {}
        comps = {}
        if (atlas_root / "public/playback.tsv").is_file():
            with (atlas_root / "public/playback.tsv").open("r", encoding="utf-8") as f:
                plays = {r["path"]: r for r in csv.DictReader(f, delimiter="\t")}
        if (atlas_root / "flash/comparison.tsv").is_file():
            with (atlas_root / "flash/comparison.tsv").open("r", encoding="utf-8") as f:
                comps = {r["root"]: r for r in csv.DictReader(f, delimiter="\t")}
        with (atlas_root / "public/swf.tsv").open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                p = r["path"]
                rel = p[5:] if p.startswith("pack/") else p
                pl = plays.get(p, {})
                cm = comps.get(p, {})
                abc_m, back_e = int(r.get("abc_methods", 0)), int(r.get("back_edges", 0))
                kids = max(int(cm.get("idle_children", 0)), int(cm.get("click_children", 0)))
                if (abc_m >= 24 and back_e >= 12) or back_e >= 50 or kids > 0:
                    atlas_tiers[rel] = 3
                elif (
                    abc_m > 0 or back_e > 0 or int(r.get("clip_actions", 0)) > 0
                    or int(pl.get("observations", 0)) > 1 or int(pl.get("frame_sequences", 0)) > 1
                    or int(cm.get("first_output_diff", 0)) > 0 or int(r.get("button_actions", 0)) >= 10
                    or int(r.get("splits", 0)) >= 20
                ):
                    atlas_tiers[rel] = 2
                else:
                    atlas_tiers[rel] = 1

    seen_sha: set[str] = set()
    swf_entries: list[tuple[str, int, FileSlice]] = []

    for rel, sz, sl in iter_uhc_pack_slices(pack_root):
        if rel.lower().endswith(".swf") and sz >= 32:
            raw = pread_file_slice(sl.path, sl.offset, sz, sl.deflate_bytes, sl.gzip_offset)
            if raw[:3] in (b"FWS", b"CWS", b"ZWS"):
                seen_sha.add(bytes_sha256(raw))
                swf_entries.append((rel, sz, sl))

    if archive_zip is not None and archive_zip.is_file():
        for nm, usz, sl in iter_zip_stream_slices(archive_zip):
            if nm.lower().endswith(".swf") and 32 <= usz <= 128_000_000:
                raw = pread_file_slice(sl.path, sl.offset, usz, sl.deflate_bytes, sl.gzip_offset)
                if raw[:3] in (b"FWS", b"CWS", b"ZWS"):
                    dg = bytes_sha256(raw)
                    if dg not in seen_sha:
                        seen_sha.add(dg)
                        swf_entries.append((f"__zip__/{nm}", usz, sl))

    all_rels = {rel: (rel, sz, sl) for rel, sz, sl in swf_entries}
    groups: dict[str, list[tuple[str, int, FileSlice]]] = {}
    for rel, sz, sl in swf_entries:
        cand_base = _TWIN_SUFFIX_RE.sub("", rel)
        canon_rel = cand_base if cand_base in all_rels else rel
        groups.setdefault(canon_rel, []).append((rel, sz, sl))

    works: list[ArchiveWork] = []
    for ob_rel in OPENBOUND_ENTRIES:
        fp = pack_root / ob_rel
        if fp.is_file():
            works.append(ArchiveWork(
                canon_id=Path(ob_rel).stem,
                rel_path=ob_rel,
                engine="sburb_html5",
                tier=3,
                primary_slice=FileSlice(fp),
                byte_length=fp.stat().st_size,
                twin_slices=(),
                swf_info=None,
            ))

    for canon_rel, members in sorted(groups.items()):
        prim = next((m for m in members if m[0] == canon_rel), members[0])
        twins = tuple(m for m in members if m[0] != prim[0])
        raw_p = _read_work_bytes(prim[2], prim[1])
        info = extract_swf_text_and_buttons(raw_p)
        if info is None:
            continue
        bc_eng, bc_tier = classify_swf_engine_tier(info)
        if prim[0] in atlas_tiers:
            at_t = atlas_tiers[prim[0]]
            # If bytecode detects >=3 root stops, Upgrade Tier-1 -> Tier-2 interactive just as classify_all_471_swfs did
            if at_t == 1 and len(info.stop_frames) >= 3:
                at_t = 2
            tier = at_t
            eng = "ruffle_graph" if tier >= 2 else "ruffle_timeline"
        else:
            eng, tier = bc_eng, bc_tier
        cid = Path(prim[0]).stem
        if prim[0].startswith("__zip__/"):
            cid = f"zip_{cid}"
        works.append(ArchiveWork(
            canon_id=cid,
            rel_path=prim[0],
            engine=eng,
            tier=tier,
            primary_slice=prim[2],
            byte_length=prim[1],
            twin_slices=twins,
            swf_info=info,
        ))
    return works


_SBURB_HOST_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><style>*{margin:0;padding:0;overflow:hidden;background:#000;}</style>
<script>
window.__sburbUpdate = null;
window.__sburbDraw = null;
window.__origSetInterval = window.setInterval.bind(window);
window.setInterval = function(fn, ms) {
  if (typeof fn === "function") {
    if (fn.name === "update") { window.__sburbUpdate = fn; }
    if (fn.name === "draw") { window.__sburbDraw = fn; }
  }
  return window.__origSetInterval(fn, ms);
};
window.__capCanvas = document.createElement("canvas");
window.__postCanvasRgba = async function(src, tw, th) {
  if (!src) return -1;
  const w = tw || src.width || 650, h = th || src.height || 450;
  window.__capCanvas.width = w; window.__capCanvas.height = h;
  const ctx = window.__capCanvas.getContext("2d", {willReadFrequently: true});
  ctx.drawImage(src, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);
  const resp = await fetch("/__frame_sink?w=" + w + "&h=" + h, {method: "POST", body: img.data});
  const j = await resp.json();
  return j.slot;
};
</script></head><body><div id="JterniaDeploy"></div></body></html>
"""

_RUFFLE_HOST_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><style>*{margin:0;padding:0;overflow:hidden;background:#000;}</style>
<script>
(function() {
  const origGetContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, attrs) {
    if (type === "webgl" || type === "webgl2" || type === "experimental-webgl") {
      attrs = Object.assign({}, attrs || {}, {preserveDrawingBuffer: true});
    }
    return origGetContext.call(this, type, attrs);
  };
  window.__rafCbs = [];
  window.requestAnimationFrame = function(cb) { window.__rafCbs.push(cb); return window.__rafCbs.length; };
  window.__pumpRaf = function(dt) {
    window.__vNow = (window.__vNow || 16.0) + (dt || 40.0);
    const cbs = window.__rafCbs.splice(0, window.__rafCbs.length);
    for (const cb of cbs) { try { cb(window.__vNow); } catch (e) {} }
    return cbs.length;
  };
  window.__pendingLoads = 0;
  window.__genCycle = 1;
  window.__nextPlan = null;
  window.__lastObs = null;
  window.__navLinks = [];
  window.atlasPending = function(cycle) {
    if (!cycle) { window.__pendingLoads++; }
    else if (cycle === window.__genCycle) { window.__pendingLoads = Math.max(0, window.__pendingLoads - 1); }
    return window.__genCycle;
  };
  window.atlasNavigate = function(url) { window.__navLinks.push(url); };
  window.atlasPlan = function() {
    if (window.__pendingLoads > 0 || !window.__nextPlan) return undefined;
    const p = window.__nextPlan; window.__nextPlan = null; return p;
  };
  window.atlasObserve = function(control, events, children) {
    let entries = 0, branches = 0;
    for (let i = 0; i < events.length; i += 5) {
      if (events[i] === 1 || events[i] === 3) entries++;
      else if (events[i] !== 7) branches++;
    }
    const frame = control[control.length - 1] || 0;
    window.__lastObs = {frame, steps: control[1], entries, branches, children: children || []};
  };
  window.__capCanvas = document.createElement("canvas");
  window.__getRuffleCursor = function() {
    const pl = window.__player;
    if (!pl) return "";
    const sr = pl.shadowRoot;
    const cv = sr ? sr.querySelector("canvas") : pl.querySelector("canvas");
    return ((cv && cv.style && cv.style.cursor) || (pl.style && pl.style.cursor) || "");
  };
  window.__probeAffordances = function(pts, w, h) {
    const hits = [];
    for (const pt of pts) {
      window.__lastObs = null;
      window.__nextPlan = [0.0, 0, w, h, 1.0, [{MouseMove: {x: pt[0], y: pt[1]}}], [[0, true]], true];
      for (let r = 0; r < 4 && !window.__lastObs; r++) { window.__pumpRaf(0.0); }
      const cur = window.__getRuffleCursor();
      const obs = window.__lastObs || {entries: 0, branches: 0};
      if (cur === "pointer" || obs.entries > 0 || obs.branches > 0) {
        hits.push({x: pt[0], y: pt[1], label: pt[2] || "probe", pointer: cur === "pointer", entries: obs.entries, branches: obs.branches});
      }
    }
    return hits;
  };
  window.__postRuffleRgba = async function(tw, th) {
    const pl = window.__player;
    if (!pl) return -1;
    const sr = pl.shadowRoot;
    const cv = sr ? sr.querySelector("canvas") : pl.querySelector("canvas");
    if (!cv) return -1;
    const w = tw || cv.width || 650, h = th || cv.height || 450;
    window.__capCanvas.width = w; window.__capCanvas.height = h;
    const ctx = window.__capCanvas.getContext("2d", {willReadFrequently: true});
    ctx.drawImage(cv, 0, 0, w, h);
    const img = ctx.getImageData(0, 0, w, h);
    const resp = await fetch("/__frame_sink?w=" + w + "&h=" + h, {method: "POST", body: img.data});
    const j = await resp.json();
    return j.slot;
  };
})();
</script>
<script src="/ruffle/ruffle.js"></script>
</head><body><div id="stage"></div></body></html>
"""


class _CDPClient:
    """Minimal RFC-6455 WebSocket CDP client over localhost TCP."""

    def __init__(self, ws_url: str) -> None:
        u = urllib.parse.urlparse(ws_url)
        host, port = u.hostname or "127.0.0.1", u.port or 80
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        self._sock = socket.create_connection((host, port), timeout=30.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            ch = self._sock.recv(4096)
            if not ch:
                raise RuntimeError("CDP WebSocket handshake closed")
            buf.extend(ch)
        self._buf = bytearray(buf.split(b"\r\n\r\n", 1)[1])
        self._msg_id = 0

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            ch = self._sock.recv(65536)
            if not ch:
                raise EOFError("CDP socket closed")
            self._buf.extend(ch)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _recv_frame(self) -> str:
        while True:
            b0, b1 = self._recv_exact(2)
            opcode, masked, ln = b0 & 0x0F, (b1 & 0x80) != 0, b1 & 0x7F
            if ln == 126:
                ln = struct.unpack(">H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack(">Q", self._recv_exact(8))[0]
            mask_k = self._recv_exact(4) if masked else b""
            pay = bytearray(self._recv_exact(ln))
            if masked:
                for i in range(ln):
                    pay[i] ^= mask_k[i & 3]
            if opcode == 0x8:
                raise EOFError("CDP WebSocket closed")
            if opcode == 0x9:
                self._send_raw(0xA, bytes(pay))
                continue
            if opcode in (0x1, 0x2):
                return pay.decode("utf-8", errors="replace")

    def _send_raw(self, opcode: int, payload: bytes) -> None:
        mask_k = os.urandom(4)
        hdr = bytearray([0x80 | opcode])
        ln = len(payload)
        if ln < 126:
            hdr.append(0x80 | ln)
        elif ln < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack(">H", ln))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack(">Q", ln))
        hdr.extend(mask_k)
        masked = bytearray(payload)
        for i in range(ln):
            masked[i] ^= mask_k[i & 3]
        self._sock.sendall(hdr + masked)

    def call(self, method: str, params: dict | None = None, *, session_id: str = "") -> dict:
        self._msg_id += 1
        mid = self._msg_id
        msg: dict[str, object] = {"id": mid, "method": method, "params": params or {}}
        if session_id:
            msg["sessionId"] = session_id
        self._send_raw(0x1, json.dumps(msg).encode("utf-8"))
        while True:
            resp = json.loads(self._recv_frame())
            if resp.get("id") == mid:
                if "error" in resp:
                    raise RuntimeError(f"CDP {method} error: {resp['error']}")
                return resp.get("result", {})

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class HeadlessInteractiveSession:
    """Localhost archive + binary RGBA MAP_SHARED frame sink server + headless Chrome CDP driver."""

    def __init__(
        self,
        pack_root: Path,
        *,
        ruffle_dir: Path = DEFAULT_RUFFLE_WEB_DIR,
        chrome_bin: str = DEFAULT_CHROME_BIN,
        frame_arena_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        self.pack_root = pack_root.resolve()
        self.ruffle_dir = ruffle_dir.resolve()
        self.chrome_bin = chrome_bin
        self._tmp_dir = tempfile.mkdtemp(prefix="cca_rollout_cdp_")
        self._frame_slab_u8, _ = _alloc_shared_u8(frame_arena_bytes)
        self._frame_used = 0
        self._frame_slots: list[tuple[int, int, int]] = []
        self._sink_lock = threading.Lock()
        self._mounted_blobs: dict[str, bytes] = {}
        self.dynamic_texts: list[str] = []
        self._dynamic_text_set: set[str] = set()
        self.dynamic_audio_rels: list[str] = []
        self._httpd = self._start_http_server()
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._proc = subprocess.Popen(
            [
                self.chrome_bin,
                "--headless=new",
                "--disable-gpu-vsync",
                "--mute-audio",
                "--autoplay-policy=no-user-gesture-required",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--remote-debugging-port=0",
                f"--user-data-dir={self._tmp_dir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        ws_url = ""
        for _ in range(120):
            line = self._proc.stderr.readline() if self._proc.stderr else ""
            if "DevTools listening on " in line:
                ws_url = line.strip().split("DevTools listening on ", 1)[1]
                break
        if not ws_url:
            self.close()
            raise RuntimeError("Failed to start headless Chrome CDP endpoint")
        self._cdp = _CDPClient(ws_url)
        tid = self._cdp.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        self._sid = self._cdp.call("Target.attachToTarget", {"targetId": tid, "flatten": True})["sessionId"]
        self._cdp.call("Page.enable", session_id=self._sid)
        self._cdp.call("Runtime.enable", session_id=self._sid)

    def reset_work_state(self) -> None:
        with self._sink_lock:
            self._frame_used = 0
            self._frame_slots.clear()
            self._mounted_blobs.clear()
            self.dynamic_texts.clear()
            self._dynamic_text_set.clear()
            self.dynamic_audio_rels.clear()

    def mount_virtual_swf(self, name: str, raw: bytes) -> str:
        vpath = f"/__virtual__/{name}"
        with self._sink_lock:
            self._mounted_blobs[vpath] = raw
        return vpath

    def _record_dynamic_asset(self, rel: str, raw: bytes) -> None:
        ext = rel.rsplit(".", 1)[-1].lower() if "." in rel else ""
        if ext in ("mp3", "ogg", "oga", "wav", "m4a", "flac"):
            with self._sink_lock:
                if rel not in self.dynamic_audio_rels:
                    self.dynamic_audio_rels.append(rel)
        elif ext == "swf":
            inf = extract_swf_text_and_buttons(raw)
            if inf is not None:
                with self._sink_lock:
                    for ln in (*inf.static_texts, *inf.edit_texts, *inf.avm_dialogue):
                        if ln not in self._dynamic_text_set:
                            self._dynamic_text_set.add(ln)
                            self.dynamic_texts.append(ln)
        elif ext in ("xml", "txt"):
            txt_s = raw.decode("utf-8", errors="replace")
            cands = [m.group(1).strip() for m in _XML_TEXT_RE.finditer(txt_s)] if ext == "xml" else txt_s.splitlines()
            with self._sink_lock:
                for ln in cands:
                    cln = " ".join(ln.split())
                    if len(cln) >= 4 and any(c.isalpha() for c in cln) and cln not in self._dynamic_text_set:
                        self._dynamic_text_set.add(cln)
                        self.dynamic_texts.append(cln)

    def merged_catalog(self, base_texts: tuple[str, ...]) -> tuple[str, ...]:
        with self._sink_lock:
            if not self.dynamic_texts:
                return base_texts
            seen = set(base_texts)
            extra = [t for t in self.dynamic_texts if t not in seen]
            return (*base_texts, *extra) if extra else base_texts

    def read_frame_slot_rgb(self, slot: int) -> torch.Tensor | None:
        if slot < 0:
            return None
        with self._sink_lock:
            if slot >= len(self._frame_slots):
                return None
            off, w, h = self._frame_slots[slot]
            nbytes = w * h * 4
            rgba = self._frame_slab_u8[off:off + nbytes].view(1, h, w, 4)
            return rgba[..., :3].contiguous().clone()

    def _push_rgba_bytes(self, w: int, h: int, raw_rgba: bytes) -> int:
        nbytes = w * h * 4
        if len(raw_rgba) < nbytes or w <= 0 or h <= 0:
            return -1
        with self._sink_lock:
            need = self._frame_used + nbytes
            if need > int(self._frame_slab_u8.numel()):
                grown, _ = _alloc_shared_u8(max(need, int(self._frame_slab_u8.numel()) * 2))
                if self._frame_used > 0:
                    grown[:self._frame_used].copy_(self._frame_slab_u8[:self._frame_used])
                self._frame_slab_u8 = grown
            off = self._frame_used
            ctypes.memmove(int(self._frame_slab_u8.data_ptr()) + off, raw_rgba, nbytes)
            self._frame_used += nbytes
            slot = len(self._frame_slots)
            self._frame_slots.append((off, w, h))
            return slot

    def _start_http_server(self) -> ThreadingHTTPServer:
        owner = self
        pack_root, ruffle_dir = self.pack_root, self.ruffle_dir

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                return

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/__frame_sink":
                    qs = urllib.parse.parse_qs(parsed.query)
                    w = int(qs.get("w", ["0"])[0])
                    h = int(qs.get("h", ["0"])[0])
                    clen = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(clen) if clen > 0 else b""
                    slot = owner._push_rgba_bytes(w, h, raw)
                    self._reply(200, "application/json", json.dumps({"slot": slot}).encode("utf-8"))
                    return
                self._reply(404, "text/plain", b"not found")

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                p = urllib.parse.unquote(parsed.path)
                if p == "/__sburb_host.html":
                    self._reply(200, "text/html; charset=utf-8", _SBURB_HOST_HTML.encode("utf-8"))
                    return
                if p == "/__swf_host.html":
                    self._reply(200, "text/html; charset=utf-8", _RUFFLE_HOST_HTML.encode("utf-8"))
                    return
                if p.startswith("/__virtual__/"):
                    with owner._sink_lock:
                        vblob = owner._mounted_blobs.get(p)
                    if vblob is not None:
                        self._reply(200, "application/x-shockwave-flash", vblob)
                        return
                    self._reply(404, "text/plain", b"not found")
                    return
                if p.startswith("/ruffle/"):
                    fp = (ruffle_dir / p[len("/ruffle/"):]).resolve()
                    if fp.is_file() and str(fp).startswith(str(ruffle_dir)):
                        mt = "application/wasm" if fp.suffix == ".wasm" else (mimetypes.guess_type(fp.name)[0] or "application/javascript")
                        self._reply(200, mt, fp.read_bytes())
                        return
                    self._reply(404, "text/plain", b"not found")
                    return
                rel = p[len("/pack/"):] if p.startswith("/pack/") else p.lstrip("/")
                rel = rel.replace("/Sfiles/", "/")
                fp = (pack_root / rel).resolve()
                if not fp.is_file() or not str(fp).startswith(str(pack_root)):
                    self._reply(404, "text/plain", b"not found")
                    return
                raw = fp.read_bytes()
                owner._record_dynamic_asset(rel, raw)
                mt = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
                if fp.suffix.lower() in (".xml", ".html", ".js"):
                    raw = raw.replace(b"assets://", b"/pack/")
                self._reply(200, mt, raw)

            def _reply(self, code: int, ctype: str, data: bytes) -> None:
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def navigate(self, path_or_url: str) -> None:
        url = path_or_url if path_or_url.startswith("http") else f"{self.base_url}{path_or_url}"
        self._cdp.call("Page.navigate", {"url": url}, session_id=self._sid)
        for _ in range(100):
            st = self.eval_js("document.readyState")
            if st == "complete":
                break
            time.sleep(0.02)

    def eval_js(self, expr: str, *, await_promise: bool = True):
        res = self._cdp.call(
            "Runtime.evaluate",
            {"expression": expr, "awaitPromise": await_promise, "returnByValue": True},
            session_id=self._sid,
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def close(self) -> None:
        if hasattr(self, "_cdp"):
            self._cdp.close()
        if hasattr(self, "_proc") and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if hasattr(self, "_httpd"):
            self._httpd.shutdown()
            self._httpd.server_close()
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def __enter__(self) -> "HeadlessInteractiveSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _slice_looped_pcm(pcm: torch.Tensor | None, pos: int, dt_ms: int, sr: int) -> tuple[torch.Tensor | None, int]:
    if pcm is None or pcm.numel() == 0 or dt_ms <= 0:
        return None, pos
    n_tot = int(pcm.shape[0])
    want = max(256, round((dt_ms / 1000.0) * sr))
    if pos >= n_tot:
        pos %= n_tot
    if pos + want <= n_tot:
        return pcm[pos:pos + want].clone(), (pos + want) % n_tot
    parts = [pcm[pos:]]
    rem = want - int(parts[0].shape[0])
    while rem > 0:
        take = min(rem, n_tot)
        parts.append(pcm[:take])
        rem -= take
    return torch.cat(parts, dim=0), (pos + want) % n_tot


def _extract_swf_audio_pcm(
    swf_bytes: bytes,
    pack_root: Path,
    child_urls: list[str],
    cfg: MuxReencodeConfig,
) -> torch.Tensor | None:
    """Extract >95%-Opus perceptual reference PCM across ALL external child audio tracks or embedded SWF sound."""
    ext_segments: list[torch.Tensor] = []
    seen_ext: set[str] = set()
    for u in child_urls:
        rel = urllib.parse.urlparse(u).path
        rel = rel[len("/pack/"):] if rel.startswith("/pack/") else rel.lstrip("/")
        rel = rel.replace("/Sfiles/", "/")
        if rel in seen_ext:
            continue
        fp = (pack_root / rel).resolve()
        if fp.is_file() and fp.suffix.lower() in (".mp3", ".ogg", ".oga", ".wav", ".m4a", ".flac"):
            seen_ext.add(rel)
            tr = opus_reference_transcode_pcm(fp, fp.suffix.lstrip(".").lower(), cfg)
            if tr is not None and tr[0].numel() > 0:
                p1 = tr[0][:, 0] if tr[0].ndim == 2 else tr[0].reshape(-1)
                ext_segments.append(p1)
        elif fp.is_file() and fp.suffix.lower() == ".swf":
            seen_ext.add(rel)
            sub_aud = _extract_swf_audio_pcm(fp.read_bytes(), pack_root, [], cfg)
            if sub_aud is not None and sub_aud.numel() > 0:
                ext_segments.append(sub_aud[:, 0] if sub_aud.ndim == 2 else sub_aud.reshape(-1))
    if ext_segments:
        return torch.cat(ext_segments, dim=0) if len(ext_segments) > 1 else ext_segments[0]

    if len(swf_bytes) < 12 or swf_bytes[:3] not in (b"FWS", b"CWS", b"ZWS"):
        return None
    try:
        if swf_bytes[:3] == b"FWS":
            body = swf_bytes[8:]
        elif swf_bytes[:3] == b"CWS":
            body = zlib.decompress(swf_bytes[8:])
        else:
            import lzma
            body = lzma.LZMADecompressor().decompress(swf_bytes[12:])
    except Exception:
        return None
    nbits = body[0] >> 3
    pos = ((5 + 4 * nbits + 7) >> 3) + 4
    n = len(body)
    sr_tab = (5512, 11025, 22050, 44100)
    strm_chunks: list[bytes] = []
    strm_fmt, strm_sr, strm_ch, strm_bits = -1, 22050, 1, 16
    best_def: tuple[int, bytes, str] = (0, b"", "")
    while pos + 2 <= n:
        th = struct.unpack_from("<H", body, pos)[0]
        pos += 2
        tt, tl = th >> 6, th & 0x3F
        if tl == 0x3F:
            if pos + 4 > n:
                break
            tl = struct.unpack_from("<I", body, pos)[0]
            pos += 4
        if pos + tl > n or tt == 0:
            break
        pay = body[pos:pos + tl]
        pos += tl
        if tt in (18, 45) and len(pay) >= 4:
            fh = pay[1]
            strm_fmt, strm_sr = fh >> 4, sr_tab[(fh >> 2) & 3]
            strm_bits, strm_ch = (16 if (fh & 2) else 8), (2 if (fh & 1) else 1)
        elif tt == 19 and len(pay) > 4 and strm_fmt in (0, 2, 3):
            strm_chunks.append(pay[4:] if strm_fmt == 2 else pay)
        elif tt == 14 and len(pay) > 7 and len(pay) > best_def[0]:
            _, fs = struct.unpack_from("<HB", pay, 0)
            sf, ssr, s16, sch = fs >> 4, sr_tab[(fs >> 2) & 3], (16 if (fs & 2) else 8), (2 if (fs & 1) else 1)
            ad = pay[7:]
            if sf == 2 and len(ad) > 4:
                best_def = (len(pay), ad[2:], "mp3")
            elif sf in (0, 3):
                best_def = (len(pay), _pcm_to_wav_bytes(ad, ssr, sch, s16), "wav")
    if strm_chunks:
        joined = b"".join(strm_chunks)
        raw_in, ext_s = (joined, "mp3") if strm_fmt == 2 else (_pcm_to_wav_bytes(joined, strm_sr, strm_ch, strm_bits), "wav")
        tr = opus_reference_transcode_pcm(raw_in, ext_s, cfg)
        if tr is not None and tr[0].numel() > 0:
            return tr[0]
    if best_def[1]:
        tr = opus_reference_transcode_pcm(best_def[1], best_def[2], cfg)
        if tr is not None and tr[0].numel() > 0:
            return tr[0]
    return None


def _bind_audio_to_epochs(
    epochs: list[EgocentricEpoch],
    swf_bytes: bytes,
    sess: HeadlessInteractiveSession,
    child_urls: list[str],
    mux_cfg: MuxReencodeConfig,
) -> list[EgocentricEpoch]:
    merged_urls = list(dict.fromkeys([*sess.dynamic_audio_rels, *child_urls]))
    aud_pcm = _extract_swf_audio_pcm(swf_bytes, sess.pack_root, merged_urls, mux_cfg)
    if aud_pcm is None or aud_pcm.numel() == 0:
        return epochs
    p1 = aud_pcm[:, 0] if aud_pcm.ndim == 2 else aud_pcm.reshape(-1)
    sr_a, cur_a = int(mux_cfg.audio_sample_rate), 0
    out: list[EgocentricEpoch] = []
    for ep in epochs:
        sl_a, cur_a = _slice_looped_pcm(p1, cur_a, ep.action.dt_ms, sr_a)
        out.append(ep._replace(audio_pcm_i16=sl_a))
    return out


def make_inkling2_choice_policy(
    endpoint: str = "",
    *,
    model: str = "thinkingmachines/Inkling-2-Mini",
    timeout_s: float = 2.5,
    strict: bool = False,
) -> ChoicePolicyFn:
    """Build a ChoicePolicyFn targeting local `inkling2_server.py` (/v1/chat/completions) with novelty/pointer fallback."""
    ep_url = (endpoint or os.environ.get("INKLING2_ENDPOINT", "")).rstrip("/")
    live_http = False
    if ep_url:
        try:
            with urllib.request.urlopen(f"{ep_url}/health", timeout=min(1.0, timeout_s)) as r:
                live_http = r.status == 200
        except Exception:
            if strict:
                raise
            live_http = False
    visit_counts: dict[str, int] = {}

    def _choose(stage_rgb: torch.Tensor, candidates: list[dict[str, object]], ctx: dict[str, object]) -> int:
        if not candidates:
            return 0
        src_key = str(ctx.get("source_id", ""))
        if live_http and ep_url and stage_rgb is not None and stage_rgb.numel() > 0:
            try:
                t = stage_rgb[0] if stage_rgb.ndim == 4 else stage_rgb
                raw_rgb = ctypes.string_at(int(t.contiguous().data_ptr()), int(t.numel()))
                im = Image.frombytes("RGB", (int(t.shape[1]), int(t.shape[0])), raw_rgb).resize((320, 240), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                opts = "\n".join(
                    f"{i}: {c.get('kind')} {c.get('label', '')} pointer={bool(c.get('pointer'))} visits={visit_counts.get(src_key + '|' + str(c.get('label', '')), 0)}"
                    for i, c in enumerate(candidates[:20])
                )
                prompt = (
                    f"Interactive Flash stage (frame={ctx.get('frame', 0)}, step={ctx.get('step', 0)}). "
                    f"Pick the single best unvisited button, [PLAY]/advance control, or movement key index (0..{min(len(candidates), 20) - 1}) "
                    f"to explore new rooms/dialogue. Reply ONLY with the integer index.\n{opts}"
                )
                body = json.dumps({
                    "model": model,
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ]}],
                    "max_tokens": 6,
                    "temperature": 0.0,
                }).encode("utf-8")
                req = urllib.request.Request(f"{ep_url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    j = json.loads(resp.read().decode("utf-8", errors="replace"))
                txt = str(j["choices"][0]["message"]["content"]).strip()
                m = re.search(r"\b(\d+)\b", txt)
                if m is not None:
                    idx = int(m.group(1))
                    if 0 <= idx < len(candidates):
                        lbl_c = f"{src_key}|{candidates[idx].get('label')}"
                        visit_counts[lbl_c] = visit_counts.get(lbl_c, 0) + 1
                        ctx["policy_used"] = "inkling2_http"
                        return idx
            except Exception:
                if strict:
                    raise
        best_i, best_sc = 0, -1e18
        step_n = int(ctx.get("step", 1))
        for i, c in enumerate(candidates):
            lbl = str(c.get("label", ""))
            k_vis = f"{src_key}|{lbl}"
            vis = visit_counts.get(k_vis, 0)
            low = lbl.lower()
            kw_bonus = 6.0 if any(w in low for w in ("play", "start", "enter", "next", "skip", "go", "talk", "cont")) else 0.0
            ptr_bonus = 8.0 if c.get("pointer") else (3.0 if c.get("hover") else 0.0)
            btn_bonus = 4.0 if lbl.startswith("btn_") else (2.0 if lbl.startswith("mc_") else 0.0)
            walk_bonus = 3.5 if (c.get("kind") in ("key", "ray_walk") and step_n >= 2) else 0.0
            sc = ptr_bonus + kw_bonus + btn_bonus + walk_bonus - 5.5 * vis - 0.05 * i
            if sc > best_sc:
                best_sc, best_i = sc, i
        k_best = f"{src_key}|{candidates[best_i].get('label', '')}"
        visit_counts[k_best] = visit_counts.get(k_best, 0) + 1
        ctx["policy_used"] = "affordance_novelty"
        return best_i

    return _choose


# ---------------------------------------------------------------------------
# Engine C: Uncapped Multi-Character HTML5 Sburb Openbound World Dumper
# ---------------------------------------------------------------------------

def rollout_sburb_walkaround(
    sess: HeadlessInteractiveSession,
    html_rel: str,
    *,
    max_dialogs: int = 0,
    max_dialog_boxes: int = 0,
    capture_every_box: bool = True,
    capture_wh: tuple[int, int] = (650, 450),
    cu01_cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
) -> RolloutCapture:
    """Traverse an HTML5 Sburb walkaround faster than realtime (`max_dialogs=0` => uncapped full world)."""
    t0 = time.perf_counter()
    sess.reset_work_state()
    html_raw = (sess.pack_root / html_rel).read_text(encoding="utf-8", errors="replace").replace("assets://", "/pack/")
    m_script = re.search(r'src="([^"]+Sburb\.min\.js)"', html_raw)
    m_init = re.search(r"Sburb\.initialize\s*\(\s*'([^']+)'\s*,\s*'([^']+)'", html_raw)
    if not m_script or not m_init:
        raise ValueError(f"Unrecognized Sburb entry HTML: {html_rel}")
    script_url, div_id, xml_url = m_script.group(1), m_init.group(1), m_init.group(2)

    sess.navigate("/__sburb_host.html")
    boot_js = f"""
    new Promise((resolve, reject) => {{
      const s = document.createElement("script");
      s.src = {json.dumps(script_url)};
      s.onload = () => {{
        Sburb.initialize({json.dumps(div_id)}, {json.dumps(xml_url)}, false);
        const poll = () => {{
          if (window.__sburbUpdate && window.__sburbDraw && Sburb.curRoom && Sburb.char && Sburb.dialoger) {{
            if (Sburb.updateLoop) {{ clearInterval(Sburb.updateLoop); Sburb.updateLoop = null; }}
            if (Sburb.drawLoop) {{ clearInterval(Sburb.drawLoop); Sburb.drawLoop = null; }}
            Sburb.Stage.fade = 0; Sburb.fading = false;
            resolve({{
              fps: Sburb.Stage.fps || 30,
              w: Sburb.Stage.width || 650,
              h: Sburb.Stage.height || 450,
              rooms: Object.keys(Sburb.rooms || {{}}),
              startChar: Sburb.char.name
            }});
          }} else {{
            setTimeout(poll, 15);
          }}
        }};
        poll();
      }};
      s.onerror = (e) => reject("Failed loading " + s.src);
      document.head.appendChild(s);
    }})
    """
    boot_info = sess.eval_js(boot_js)
    fps = float(boot_info.get("fps", 30.0))
    cw, ch = int(capture_wh[0]), int(capture_wh[1])

    traverse_js = f"""
    (async () => {{
      const maxDialogs = {int(max_dialogs)}, maxBoxes = {int(max_dialog_boxes)};
      const capEvery = {json.dumps(bool(capture_every_box))};
      const cw = {cw}, ch = {ch};
      const epochs = [];
      const roomsVisited = new Set();
      let vTicks = 0;
      const clearLoops = () => {{
        if (Sburb.updateLoop) {{ clearInterval(Sburb.updateLoop); Sburb.updateLoop = null; }}
        if (Sburb.drawLoop) {{ clearInterval(Sburb.drawLoop); Sburb.drawLoop = null; }}
      }};
      const stepN = (n) => {{
        clearLoops();
        for (let i = 0; i < n; i++) {{
          Sburb.Stage.fade = 0; Sburb.fading = false;
          window.__sburbUpdate(); vTicks++;
        }}
      }};

      // Fixed-point remote XML portal closure (zero wave=10 limit)
      const loadedXmls = new Set();
      const getActInfo = (a) => {{
        if (!a) return "";
        try {{
          if (typeof a.info === "function") return String(a.info() || "");
          return String(a._info || a.info || "");
        }} catch (e) {{ return String(a._info || ""); }}
      }};
      const collectRemotePortals = (act, out) => {{
        for (let cur = act; cur; cur = cur.followUp) {{
          const cmd = (cur.command || "").trim();
          const inf = getActInfo(cur);
          if ((cmd === "changeRoomRemote" || cmd === "teleportRemote") && inf) {{
            const parts = inf.split(",").map(s => s.trim());
            if (parts.length >= 2) out.push({{xml: parts[0], room: parts[1]}});
          }}
        }}
      }};
      while (true) {{
        const portals = [];
        for (const rm of Object.values(Sburb.rooms || {{}})) {{
          for (const tr of (rm.triggers || [])) {{ if (tr.action) collectRemotePortals(tr.action, portals); }}
          for (const sp of Object.values(rm.sprites || {{}})) {{
            for (const act of (sp.actions || [])) collectRemotePortals(act, portals);
          }}
        }}
        let added = 0;
        for (const p of portals) {{
          if (loadedXmls.has(p.xml) || (Sburb.rooms && Sburb.rooms[p.room])) continue;
          loadedXmls.add(p.xml);
          try {{
            Sburb.performAction(new Sburb.Action("loadStateFile", p.xml + ",true"));
            for (let w = 0; w < 150 && !(Sburb.rooms && Sburb.rooms[p.room]); w++) {{
              await new Promise(r => setTimeout(r, 12));
              if (window.__sburbUpdate) window.__sburbUpdate();
            }}
            for (let w = 0; w < 80 && Sburb.assets && Sburb.assets.areAssetsLoaded && !Sburb.assets.areAssetsLoaded(); w++) {{
              await new Promise(r => setTimeout(r, 10));
            }}
            clearLoops();
            if (Sburb.rooms && Sburb.rooms[p.room]) added++;
          }} catch (e) {{}}
        }}
        if (!added) break;
      }}

      const getBgmSrc = () => {{
        try {{
          const a = Sburb.bgm && Sburb.bgm.asset;
          if (!a) return "";
          if (a.currentSrc) return String(a.currentSrc);
          if (a.src) return String(a.src);
          if (a.children && a.children.length > 0 && a.children[0].src) return String(a.children[0].src);
          if (a.originalVals && a.originalVals.length > 0) return String(a.originalVals[0]);
          if (a.srcs && a.srcs.length > 0) return String(a.srcs[0]);
        }} catch (e) {{}}
        return "";
      }};

      const stageCanvas = document.getElementById("SBURBStage");
      stepN(10); window.__sburbDraw();
      const bootSlot = await window.__postCanvasRgba(stageCanvas, cw, ch);
      epochs.push({{
        kind: "boot", dt_ms: Math.round(10 * 1000 / {fps}),
        dx: 0, dy: 0, x: Math.round(Sburb.char.x || 325), y: Math.round(Sburb.char.y || 225),
        dir: "", label: "room:" + Sburb.curRoom.name, text: "", bgm: getBgmSrc(),
        slot: bootSlot
      }});

      const seenTalk = new Set();
      const seenChars = new Set([Sburb.char.name]);
      const charSprites = [];
      for (const rn of Object.keys(Sburb.rooms || {{}})) {{
        const rm = Sburb.rooms[rn];
        for (const sp of Object.values(rm.sprites || {{}})) {{
          for (const act of (sp.actions || [])) {{
            if (act.command === "changeChar" || (act.name && act.name.startsWith("Be "))) {{
              charSprites.push({{room: rn, sprite: sp.name, act}});
            }}
          }}
        }}
      }}

      const hitBoxLimit = () => (maxBoxes > 0 && epochs.length >= maxBoxes);
      const hitDlgLimit = (dCnt) => (maxDialogs > 0 && dCnt >= maxDialogs);

      const drainDialog = async (label) => {{
        const boxSeen = new Set();
        let captured = 0;
        while (Sburb.dialoger.talking && !hitBoxLimit()) {{
          for (let k = 0; k < 45 && !Sburb.dialoger.inPosition; k++) {{ stepN(1); }}
          Sburb.dialoger.inPosition = true;
          if (!Sburb.dialoger.dialog.isShowingAll()) {{
            Sburb.dialoger.nudge(); stepN(1);
          }}
          const dlg = Sburb.dialoger.dialog;
          const sIdx = dlg.start || 0, eIdx = dlg.end || (dlg.lines || []).length;
          const lines = (dlg.lines || []).slice(sIdx, eIdx);
          const hashes = (Sburb.dialoger.hashes && Sburb.dialoger.hashes.lines) ? Sburb.dialoger.hashes.lines.join(" ") : "";
          const rawTxt = (lines.join(" ") + (hashes ? " " + hashes : "")).trim();
          const sigBox = sIdx + ":" + eIdx + ":" + rawTxt;
          if (boxSeen.has(sigBox)) break;
          boxSeen.add(sigBox);

          const shouldGrab = capEvery || (captured === 0) || (epochs.length % 4 === 0);
          let slot = -1;
          let txt = "";
          if (shouldGrab && rawTxt) {{
            window.__sburbDraw();
            slot = await window.__postCanvasRgba(stageCanvas, cw, ch);
            txt = rawTxt;
          }}
          epochs.push({{
            kind: "space", dt_ms: Math.round(6 * 1000 / {fps}),
            dx: 0, dy: 0, x: Math.round(Sburb.char.x || 0), y: Math.round(Sburb.char.y || 0),
            dir: "Space", label, text: txt, bgm: getBgmSrc(), slot
          }});
          captured++;
          Sburb.dialoger.nudge(); stepN(2);
        }}
        if (Sburb.dialoger.talking) {{ Sburb.dialoger.skipAll(); stepN(2); }}
      }};

      const roomNames = Object.keys(Sburb.rooms || {{}});
      let dialogsRun = 0;
      const charQueue = [null, ...charSprites];
      for (const cEntry of charQueue) {{
        if (hitDlgLimit(dialogsRun) || hitBoxLimit()) break;
        if (cEntry) {{
          const targetRoom = Sburb.rooms[cEntry.room];
          if (targetRoom && Sburb.curRoom !== targetRoom) {{
            Sburb.moveSprite(Sburb.char, Sburb.curRoom, targetRoom);
            Sburb.curRoom = targetRoom;
          }}
          Sburb.performAction(cEntry.act);
          stepN(8);
          if (Sburb.dialoger.talking) await drainDialog("switch:" + (cEntry.act.name || cEntry.sprite));
          if (seenChars.has(Sburb.char.name) && cEntry.act.command === "changeChar") continue;
          seenChars.add(Sburb.char.name);
        }}
        for (const rn of roomNames) {{
          if (hitDlgLimit(dialogsRun) || hitBoxLimit()) break;
          const rm = Sburb.rooms[rn];
          if (!rm) continue;
          if (Sburb.curRoom !== rm) {{
            Sburb.moveSprite(Sburb.char, Sburb.curRoom, rm);
            Sburb.curRoom = rm; stepN(4);
          }}
          roomsVisited.add(rn);
          for (const sp of Object.values(rm.sprites || {{}})) {{
            if (hitDlgLimit(dialogsRun) || hitBoxLimit()) break;
            for (const act of (sp.actions || [])) {{
              if (hitDlgLimit(dialogsRun) || hitBoxLimit()) break;
              const cmd = (act.command || "").trim();
              const aInfo = getActInfo(act);
              if (cmd !== "talk" && cmd !== "macro" && !aInfo.includes("@")) continue;
              if (act.sprite && act.sprite !== Sburb.char.name && act.sprite !== "!important") continue;
              const sig = rn + "|" + sp.name + "|" + (act.name || cmd) + "|" + aInfo.slice(0, 64);
              if (seenTalk.has(sig)) continue;
              seenTalk.add(sig);
              const ox = Sburb.char.x || 0, oy = Sburb.char.y || 0;
              const tx = (sp.x || ox) + 24, ty = (sp.y || oy) + 24;
              const dx = Math.round(tx - ox), dy = Math.round(ty - oy);
              Sburb.char.x = tx; Sburb.char.y = ty;
              const dir = Math.abs(dx) >= Math.abs(dy) ? (dx >= 0 ? "ArrowRight" : "ArrowLeft") : (dy >= 0 ? "ArrowDown" : "ArrowUp");
              stepN(6);
              epochs.push({{
                kind: "walk", dt_ms: Math.round(12 * 1000 / {fps}),
                dx, dy, x: Math.round(tx), y: Math.round(ty),
                dir, label: "walk:" + rn + "/" + sp.name, text: "", bgm: getBgmSrc(), slot: -1
              }});
              Sburb.performAction(act);
              stepN(4);
              if (Sburb.dialoger.talking) {{
                dialogsRun++;
                await drainDialog((Sburb.char.name || "char") + "->" + (act.name || sp.name));
              }}
            }}
          }}
        }}
      }}
      return {{vTicks, rooms: Array.from(roomsVisited), epochs}};
    }})()
    """
    res = sess.eval_js(traverse_js)
    dir_map = {
        "ArrowRight": (HID_KEY_RIGHT,),
        "ArrowLeft": (HID_KEY_LEFT,),
        "ArrowDown": (HID_KEY_DOWN,),
        "ArrowUp": (HID_KEY_UP,),
        "Space": (HID_KEY_SPACE,),
    }
    ego_epochs: list[EgocentricEpoch] = []
    speakers: set[str] = set()
    bgm_cache: dict[str, torch.Tensor | None] = {}
    bgm_cursors: dict[str, int] = {}
    sr_aud = int(cu01_cfg.mux_cfg.audio_sample_rate)
    for i, ep in enumerate(res.get("epochs", ())):
        kd = dir_map.get(ep.get("dir", ""), ())
        txt = str(ep.get("text", "") or "")
        for m_sp in _SPEAKER_RE.finditer(txt):
            speakers.add(m_sp.group(1))
        dt_ep = int(ep.get("dt_ms", 33))
        act = ComputerUseAction(
            dt_ms=dt_ep,
            x=int(ep.get("x", 0)),
            y=int(ep.get("y", 0)),
            dx=int(ep.get("dx", 0)),
            dy=int(ep.get("dy", 0)),
            cursor_affordance=4 if ep.get("kind") == "walk" else 1,
            keys_down=kd,
            keys_up=kd,
            affordance_label=str(ep.get("label", "")),
        )
        aud_slice = None
        bgm_u = str(ep.get("bgm", "") or "")
        if bgm_u:
            if bgm_u not in bgm_cache:
                rel_a = urllib.parse.urlparse(bgm_u).path
                rel_a = rel_a[len("/pack/"):] if rel_a.startswith("/pack/") else rel_a.lstrip("/")
                rel_a = rel_a.replace("/Sfiles/", "/")
                fp_a = (sess.pack_root / rel_a).resolve()
                tr_a = opus_reference_transcode_pcm(fp_a, fp_a.suffix.lstrip(".").lower(), cu01_cfg.mux_cfg) if fp_a.is_file() else None
                bgm_cache[bgm_u] = tr_a[0] if tr_a is not None else None
            aud_slice, bgm_cursors[bgm_u] = _slice_looped_pcm(bgm_cache[bgm_u], bgm_cursors.get(bgm_u, 0), dt_ep, sr_aud)
        rgb = sess.read_frame_slot_rgb(int(ep.get("slot", -1)))
        ego_epochs.append(EgocentricEpoch(action=act, stage_rgb_u8=rgb, audio_pcm_i16=aud_slice, surfaced_text=txt, frame_ordinal=i))

    sess.reset_work_state()
    source_id = Path(html_rel).stem
    fps_q8 = round(fps * 256.0)
    wire, cut = encode_cu01_rollout_wire(source_id, ego_epochs, viewport_wh=(cw, ch), fps_q8=fps_q8, cfg=cu01_cfg)
    return RolloutCapture(
        source_id=source_id,
        engine="sburb_html5",
        viewport_wh=(cw, ch),
        fps=fps,
        virtual_ticks=int(res.get("vTicks", 0)),
        wall_elapsed_s=round(time.perf_counter() - t0, 3),
        epochs=tuple(ego_epochs),
        wire=wire,
        prompt_cut=cut,
        rooms_visited=tuple(res.get("rooms", ())),
        speakers_seen=tuple(sorted(speakers)),
    )


# ---------------------------------------------------------------------------
# Shared Ruffle Boot & Deterministic Virtual-Clock Primitives
# ---------------------------------------------------------------------------

def _boot_ruffle_player(
    sess: HeadlessInteractiveSession,
    swf_url_path: str,
    swf_name: str,
    info: SWFTextAndAffordances,
) -> None:
    dt_ms = max(10, round(1000.0 / max(1.0, info.fps)))
    sess.navigate("/__swf_host.html")
    load_js = f"""
    (async () => {{
      const url = new URL({json.dumps(swf_url_path)}, location.href);
      const resp = await fetch(url);
      const data = new Uint8Array(await resp.arrayBuffer());
      const player = window.RufflePlayer.newest().createPlayer();
      player.style.width = "{info.stage_wh[0]}px";
      player.style.height = "{info.stage_wh[1]}px";
      document.getElementById("stage").replaceChildren(player);
      window.__player = player;
      const api = player.ruffle();
      window.__api = api;
      const basePack = new URL("/pack/", location.href).href;
      const rewrites = [
        [/^https?:\\/\\/(?:(?:cdn|www)\\.)?mspaintadventures\\.com\\//i, basePack],
        [/^https?:\\/\\/asset\\.uhc\\//i, basePack],
        [/^https?:\\/\\/(?:www\\.)?sweetcred\\.com\\//i, basePack + "archive/sweetcred/"],
        [/^https?:\\/\\/(?:www\\.)?timelesschaos\\.com\\/transferFiles\\//i, basePack + "storyfiles/hs2/03318/"],
        [/^https?:\\/\\/(?:www\\.turner\\.com\\/planet\\/mp3|fozzy42\\.com\\/SoundClips\\/Themes\\/Movies|pasko\\.webs\\.com\\/foreign)\\//i, basePack + "storyfiles/hs2/00338/"],
        [/^assets:\\/\\//i, basePack]
      ];
      const p = api.load({{
        data,
        swfFileName: {json.dumps(swf_name)},
        base: new URL(".", url).href,
        urlRewriteRules: rewrites,
        allowScriptAccess: false,
        allowNetworking: "internal",
        openUrlMode: "deny",
        autoplay: "on",
        unmuteOverlay: "hidden",
        splashScreen: false,
        logLevel: "error",
        volume: 0
      }});
      for (let i = 0; i < 16; i++) {{ window.__pumpRaf({dt_ms}); await new Promise(r => setTimeout(r, 5)); }}
      await p;
      api.volume = 0; api.resume();
      for (let i = 0; i < 8; i++) {{ window.__pumpRaf({dt_ms}); }}
      return true;
    }})()
    """
    sess.eval_js(load_js)


def _ruffle_step_burst(
    sess: HeadlessInteractiveSession,
    info: SWFTextAndAffordances,
    sw: int,
    sh: int,
    events_down: list,
    events_up: list,
    n_ticks: int,
    grab: bool,
    *,
    hold_key: bool = False,
    early_halt: bool = True,
    min_halt_frame: int = 0,
    hold_replay: bool = True,
) -> dict:
    up_tick = max(2, int(n_ticks) - 2) if hold_key else 2
    js = f"""
    (async () => {{
      const dt = {1000.0 / max(1.0, info.fps)};
      const w = {info.stage_wh[0]}, h = {info.stage_wh[1]};
      const evDown = {json.dumps(events_down)}, evUp = {json.dumps(events_up)};
      let ticksRun = 0, lastFrame = -1, sameCount = 0;
      const childAcc = [];
      for (let i = 0; i < {int(n_ticks)}; i++) {{
        for (let wq = 0; wq < 40 && window.__pendingLoads > 0; wq++) {{
          window.__pumpRaf(dt); await new Promise(r => setTimeout(r, 5));
        }}
        const evs = (i === 0) ? evDown : ((i === {up_tick}) ? evUp : []);
        const ptrs = (i === 0 && evDown.length > 0 && evDown[0].MouseMove) ? [[0, true]] : [];
        window.__lastObs = null;
        window.__nextPlan = [dt, 1, w, h, 1.0, evs, ptrs, {json.dumps(bool(hold_replay))}];
        for (let r = 0; r < 4 && !window.__lastObs; r++) {{ window.__pumpRaf(dt); }}
        ticksRun++;
        if (window.__lastObs) {{
          if (window.__lastObs.children && window.__lastObs.children.length) {{
            for (const ch of window.__lastObs.children) childAcc.push(String(ch[1] || ch));
          }}
          const cf = window.__lastObs.frame;
          if (cf === lastFrame) sameCount++; else sameCount = 0;
          if ({json.dumps(bool(early_halt))} && cf >= {int(min_halt_frame)} && i >= 6 && sameCount >= 4) break;
          lastFrame = cf;
        }}
      }}
      const slot = {json.dumps(bool(grab))} ? (await window.__postRuffleRgba({sw}, {sh})) : -1;
      return {{ticksRun, obs: window.__lastObs, children: childAcc, nav: window.__navLinks.slice(-4), slot}};
    }})()
    """
    return sess.eval_js(js)


def _seed_swf_affordances(info: SWFTextAndAffordances) -> tuple[list[dict[str, object]], list[tuple[int, int, str]]]:
    w_st, h_st = info.stage_wh
    candidates: list[dict[str, object]] = [
        {"kind": "click", "x": cx, "y": cy, "label": f"btn_{cid}@({cx},{cy})"}
        for _, cid, cx, cy in info.button_targets
        if not _is_corner_chrome(cx, cy, h_st)
    ][:28]
    seen_xy = {(int(c["x"]) >> 3, int(c["y"]) >> 3) for c in candidates}
    for _, _, cx, cy, sname in info.sprite_targets[:32]:
        if _is_corner_chrome(cx, cy, h_st, sname):
            continue
        if (cx >> 3, cy >> 3) not in seen_xy:
            seen_xy.add((cx >> 3, cy >> 3))
            candidates.append({"kind": "click", "x": cx, "y": cy, "label": f"{sname}@({cx},{cy})"})
    grid_probes = [
        (w_st // 2, round(h_st * 0.38), "preloader_mid_hi"),
        (w_st // 2, h_st // 2, "center_click"),
        (w_st // 2, round(h_st * 0.65), "preloader_mid_lo"),
        (w_st // 2, round(h_st * 0.78), "play_lower"),
        (w_st // 2, round(h_st * 0.88), "bottom_bar"),
        (round(w_st * 0.85), round(h_st * 0.88), "next_corner"),
        (round(w_st * 0.15), round(h_st * 0.88), "back_corner"),
        (round(w_st * 0.25), h_st // 2, "mid_left"),
        (round(w_st * 0.75), h_st // 2, "mid_right"),
    ]
    if not candidates:
        for gx, gy, gl in grid_probes[:6]:
            candidates.append({"kind": "click", "x": gx, "y": gy, "label": gl})
    return candidates, grid_probes


def _probe_live_hits(
    sess: HeadlessInteractiveSession,
    info: SWFTextAndAffordances,
    candidates: list[dict[str, object]],
    grid_probes: list[tuple[int, int, str]],
) -> None:
    w_st, h_st = info.stage_wh
    probe_pts = [[int(c["x"]), int(c["y"]), str(c["label"])] for c in candidates if c["kind"] == "click"][:28]
    for gx, gy, gl in grid_probes:
        probe_pts.append([gx, gy, gl])
    hits = sess.eval_js(f"window.__probeAffordances({json.dumps(probe_pts)}, {w_st}, {h_st})") or []
    by_xy = {(int(c["x"]) >> 3, int(c["y"]) >> 3): c for c in candidates if c["kind"] == "click"}
    new_front: list[dict[str, object]] = []
    for h in hits:
        hx, hy = int(h["x"]), int(h["y"])
        if _is_corner_chrome(hx, hy, h_st, str(h.get("label", ""))):
            continue
        key = (hx >> 3, hy >> 3)
        if key in by_xy:
            by_xy[key]["pointer"] = bool(h.get("pointer")) or bool(by_xy[key].get("pointer"))
            by_xy[key]["hover"] = True
        else:
            entry = {
                "kind": "click", "x": hx, "y": hy,
                "label": f"live_{h.get('label', 'hit')}@({hx},{hy})",
                "pointer": bool(h.get("pointer")), "hover": True,
            }
            by_xy[key] = entry
            new_front.append(entry)
    if new_front:
        candidates[:0] = new_front


# ---------------------------------------------------------------------------
# Engine A: Tier-1 Linear/Preloader Full-Timeline Virtual-Clock Rasterizer
# ---------------------------------------------------------------------------

def rollout_swf_timeline(
    sess: HeadlessInteractiveSession,
    swf_rel_or_work: str | ArchiveWork,
    *,
    tick_stride: int = 3,
    max_total_ticks: int = 18_000,
    capture_wh: tuple[int, int] | None = None,
    cu01_cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
) -> RolloutCapture:
    """Rasterize an entire Tier-1 `[S]` animation timeline (`0 .. num_frames - 1` + child segments) into CU01."""
    t0 = time.perf_counter()
    sess.reset_work_state()
    if isinstance(swf_rel_or_work, ArchiveWork):
        work = swf_rel_or_work
        swf_bytes = _read_work_bytes(work.primary_slice, work.byte_length)
        info = work.swf_info or extract_swf_text_and_buttons(swf_bytes)
        source_id = work.canon_id
        swf_url = (
            sess.mount_virtual_swf(f"{source_id}.swf", swf_bytes)
            if work.rel_path.startswith("__zip__/")
            else f"/pack/{work.rel_path.lstrip('/')}"
        )
        swf_name = Path(work.rel_path).name
    else:
        swf_path = sess.pack_root / swf_rel_or_work
        swf_bytes = swf_path.read_bytes()
        info = extract_swf_text_and_buttons(swf_bytes)
        source_id = swf_path.stem
        swf_url = f"/pack/{swf_rel_or_work.lstrip('/')}"
        swf_name = swf_path.name
    if info is None:
        raise ValueError(f"Invalid SWF header: {source_id}")

    sw, sh = capture_wh or info.stage_wh
    fps = info.fps
    dt_ms = max(10, round(1000.0 / max(1.0, fps)))
    base_texts = tuple([*info.static_texts, *info.edit_texts, *info.avm_dialogue])

    _boot_ruffle_player(sess, swf_url, swf_name, info)
    candidates, grid_probes = _seed_swf_affordances(info)

    ego_epochs: list[EgocentricEpoch] = []
    speakers: set[str] = set()
    child_urls: list[str] = []
    total_ticks = 0
    px = py = 0

    # 1. Advance to initial stop frame (preloader / [PLAY] gate) if present near start
    first_stop = info.stop_frames[0] if info.stop_frames else 0
    has_early_stop = 0 < first_stop <= max(24, info.num_frames // 5)
    boot_ticks = (first_stop + 8) if has_early_stop else max(4, min(16, max(1, info.num_frames)))
    r0 = _ruffle_step_burst(sess, info, sw, sh, [], [], boot_ticks, True, early_halt=has_early_stop, min_halt_frame=max(1, first_stop))
    for cu in r0.get("children", ()):
        if cu and cu not in child_urls:
            child_urls.append(cu)
    tr0 = max(1, int(r0.get("ticksRun", 1)))
    total_ticks += tr0
    cur_frame = int((r0.get("obs") or {}).get("frame", 0))
    rgb_prev = sess.read_frame_slot_rgb(int(r0.get("slot", -1)))
    txt0, _ = ground_stage_text_to_image(rgb_prev, sess.merged_catalog(base_texts))
    for m_sp in _SPEAKER_RE.finditer(txt0):
        speakers.add(m_sp.group(1))
    ego_epochs.append(EgocentricEpoch(
        action=ComputerUseAction(dt_ms=tr0 * dt_ms, affordance_label=f"boot@f{cur_frame}"),
        stage_rgb_u8=rgb_prev,
        surfaced_text=txt0,
        frame_ordinal=cur_frame,
    ))

    def _try_click_play_or_advance(tag: str) -> bool:
        nonlocal px, py, total_ticks, cur_frame, rgb_prev
        _probe_live_hits(sess, info, candidates, grid_probes)
        best_c = None
        for c in candidates:
            if c["kind"] != "click":
                continue
            low = str(c.get("label", "")).lower()
            if c.get("pointer") or any(k in low for k in ("play", "start", "enter", "next", "btn_", "preloader", "center")):
                best_c = c
                break
        if best_c is None:
            return False
        tx, ty = int(best_c["x"]), int(best_c["y"])
        dx, dy = tx - px, ty - py
        px, py = tx, ty
        pt = {"x": float(tx), "y": float(ty)}
        ev_dn = [{"MouseMove": pt}, {"MouseDown": {"x": float(tx), "y": float(ty), "button": "Left", "index": 0}}]
        ev_up = [{"MouseUp": {"x": float(tx), "y": float(ty), "button": "Left"}}]
        rc = _ruffle_step_burst(sess, info, sw, sh, ev_dn, ev_up, 8, True, early_halt=False)
        for cu in rc.get("children", ()):
            if cu and cu not in child_urls:
                child_urls.append(cu)
        tr_c = max(1, int(rc.get("ticksRun", 1)))
        total_ticks += tr_c
        cur_frame = int((rc.get("obs") or {}).get("frame", cur_frame))
        rgb_c = sess.read_frame_slot_rgb(int(rc.get("slot", -1)))
        txt_c, _ = ground_stage_text_to_image(rgb_c, sess.merged_catalog(base_texts))
        for m_sp in _SPEAKER_RE.finditer(txt_c):
            speakers.add(m_sp.group(1))
        ego_epochs.append(EgocentricEpoch(
            action=ComputerUseAction(
                dt_ms=tr_c * dt_ms, x=tx, y=ty, dx=dx, dy=dy,
                cursor_affordance=2 if best_c.get("pointer") else 1,
                buttons_down=BTN_LEFT, buttons_up=BTN_LEFT,
                affordance_label=f"{tag}:{best_c['label']}",
            ),
            stage_rgb_u8=rgb_c,
            surfaced_text=txt_c,
            frame_ordinal=cur_frame,
        ))
        rgb_prev = rgb_c
        candidates.remove(best_c)
        return True

    if has_early_stop or info.num_frames <= 4:
        _try_click_play_or_advance("play")

    # 2. Step through entire uncut timeline (coalescing static hold ticks, capturing continuous motion GOPs)
    stride = max(1, int(tick_stride))
    stagnant_Visual = 0
    stop_clicks = 0
    last_ocr_step = 0
    step_k = 0
    while total_ticks < max_total_ticks:
        step_k += 1
        rs = _ruffle_step_burst(sess, info, sw, sh, [], [], stride, True, early_halt=False)
        new_child = False
        for cu in rs.get("children", ()):
            if cu and cu not in child_urls:
                child_urls.append(cu)
                new_child = True
        tr = max(1, int(rs.get("ticksRun", 1)))
        total_ticks += tr
        nxt_f = int((rs.get("obs") or {}).get("frame", cur_frame))
        rgb_cur = sess.read_frame_slot_rgb(int(rs.get("slot", -1)))
        diff_l1 = _mean_frame_l1(rgb_cur, rgb_prev)

        if diff_l1 < 0.6 and nxt_f == cur_frame and not new_child:
            stagnant_Visual += 1
            prev_ep = ego_epochs[-1]
            ego_epochs[-1] = prev_ep._replace(action=prev_ep.action._replace(dt_ms=prev_ep.action.dt_ms + tr * dt_ms))
            if stagnant_Visual >= 6:
                if stop_clicks < 4 and _try_click_play_or_advance("advance"):
                    stop_clicks += 1
                    stagnant_Visual = 0
                    continue
                break
            continue

        stagnant_Visual = 0
        # End of single-SWF linear timeline once last frame is reached and no external child SWFs are playing
        at_end = info.num_frames > 4 and nxt_f >= info.num_frames - 1 and not child_urls
        do_ocr = new_child or at_end or (step_k - last_ocr_step >= 16 and _has_glyph_band_change(rgb_cur, rgb_prev))
        txt_s = ""
        if do_ocr:
            txt_s, _ = ground_stage_text_to_image(rgb_cur, sess.merged_catalog(base_texts))
            last_ocr_step = step_k
            for m_sp in _SPEAKER_RE.finditer(txt_s):
                speakers.add(m_sp.group(1))
        cur_frame = nxt_f
        rgb_prev = rgb_cur
        ego_epochs.append(EgocentricEpoch(
            action=ComputerUseAction(dt_ms=tr * dt_ms, x=px, y=py, affordance_label=f"timeline@f{cur_frame}"),
            stage_rgb_u8=rgb_cur,
            surfaced_text=txt_s,
            frame_ordinal=cur_frame,
        ))
        if at_end:
            break

    ego_epochs = _bind_audio_to_epochs(ego_epochs, swf_bytes, sess, child_urls, cu01_cfg.mux_cfg)
    sess.reset_work_state()
    wire, cut = encode_cu01_rollout_wire(source_id, ego_epochs, viewport_wh=(sw, sh), fps_q8=round(fps * 256.0), cfg=cu01_cfg)
    return RolloutCapture(
        source_id=source_id,
        engine="ruffle_timeline",
        viewport_wh=(sw, sh),
        fps=fps,
        virtual_ticks=total_ticks,
        wall_elapsed_s=round(time.perf_counter() - t0, 3),
        epochs=tuple(ego_epochs),
        wire=wire,
        prompt_cut=cut,
        rooms_visited=(f"frames:0..{cur_frame}/{info.num_frames}",),
        speakers_seen=tuple(sorted(speakers)),
    )


# ---------------------------------------------------------------------------
# Engine B: Tier-2/3 Directed State-Affordance Frontier Graph Explorer
# ---------------------------------------------------------------------------

_KEY_HID_MAP = {
    "Space": HID_KEY_SPACE,
    "Enter": HID_KEY_ENTER,
    "ArrowRight": HID_KEY_RIGHT,
    "ArrowLeft": HID_KEY_LEFT,
    "ArrowDown": HID_KEY_DOWN,
    "ArrowUp": HID_KEY_UP,
}
_KEY_VK_MAP = {
    "Space": (" ", 32),
    "Enter": ("\r", 13),
    "ArrowLeft": ("ArrowLeft", 37),
    "ArrowUp": ("ArrowUp", 38),
    "ArrowRight": ("ArrowRight", 39),
    "ArrowDown": ("ArrowDown", 40),
}


def rollout_swf_graph(
    sess: HeadlessInteractiveSession,
    swf_rel_or_work: str | ArchiveWork,
    *,
    ticks_per_burst: int = 80,
    stall_limit: int = 24,
    max_graph_steps: int = 160,
    capture_wh: tuple[int, int] | None = None,
    policy_fn: ChoicePolicyFn | None = None,
    cu01_cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
) -> RolloutCapture:
    """Explore a Tier-2/3 interactive SWF as a directed (StateKey, AffordanceEdge) graph with prefix backtracking."""
    t0 = time.perf_counter()
    sess.reset_work_state()
    if isinstance(swf_rel_or_work, ArchiveWork):
        work = swf_rel_or_work
        swf_bytes = _read_work_bytes(work.primary_slice, work.byte_length)
        info = work.swf_info or extract_swf_text_and_buttons(swf_bytes)
        source_id = work.canon_id
        swf_url = (
            sess.mount_virtual_swf(f"{source_id}.swf", swf_bytes)
            if work.rel_path.startswith("__zip__/")
            else f"/pack/{work.rel_path.lstrip('/')}"
        )
        swf_name = Path(work.rel_path).name
    else:
        swf_path = sess.pack_root / swf_rel_or_work
        swf_bytes = swf_path.read_bytes()
        info = extract_swf_text_and_buttons(swf_bytes)
        source_id = swf_path.stem
        swf_url = f"/pack/{swf_rel_or_work.lstrip('/')}"
        swf_name = swf_path.name
    if info is None:
        raise ValueError(f"Invalid SWF header: {source_id}")

    sw, sh = capture_wh or info.stage_wh
    w_st, h_st = info.stage_wh
    fps = info.fps
    dt_ms = max(10, round(1000.0 / max(1.0, fps)))
    base_texts = tuple([*info.static_texts, *info.edit_texts, *info.avm_dialogue])
    is_walkaround = info.num_frames <= 64 and (
        len(info.avm_dialogue) >= 6 or info.num_frames <= 12 or len(info.sprite_targets) >= 10 or info.clip_action_count >= 2
    )
    active_policy = policy_fn or make_inkling2_choice_policy()

    ego_epochs: list[EgocentricEpoch] = []
    speakers: set[str] = set()
    child_urls: list[str] = []
    total_ticks = 0
    px = py = 0

    def _boot_to_root(grab: bool) -> tuple[int, int, torch.Tensor | None]:
        nonlocal total_ticks
        _boot_ruffle_player(sess, swf_url, swf_name, info)
        first_stop = info.stop_frames[0] if (not is_walkaround and info.stop_frames) else 0
        boot_budget = min(2200, max(64, first_stop + 24)) if first_stop > 0 else 72
        rb = _ruffle_step_burst(sess, info, sw, sh, [], [], boot_budget, grab, early_halt=(first_stop > 0), min_halt_frame=max(1, first_stop))
        ticks_b = max(1, int(rb.get("ticksRun", 1)))
        if is_walkaround:
            sess.eval_js("""
            (() => {
              const pl = window.__player;
              const cv = pl && pl.shadowRoot ? pl.shadowRoot.querySelector("canvas") : null;
              if (cv) cv.focus();
              return true;
            })()
            """)
            sess._cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": w_st // 2, "y": h_st // 2, "button": "left", "clickCount": 1}, session_id=sess._sid)
            _ruffle_step_burst(sess, info, sw, sh, [], [], 2, False, early_halt=False, hold_replay=False)
            sess._cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": w_st // 2, "y": h_st // 2, "button": "left", "clickCount": 1}, session_id=sess._sid)
            rf = _ruffle_step_burst(sess, info, sw, sh, [], [], 8, grab, early_halt=False, hold_replay=False)
            ticks_b += 10
            if int(rf.get("slot", -1)) >= 0:
                rb = rf
        for cu in rb.get("children", ()):
            if cu and cu not in child_urls:
                child_urls.append(cu)
        total_ticks += ticks_b
        fr_b = int((rb.get("obs") or {}).get("frame", 0))
        rgb_b = sess.read_frame_slot_rgb(int(rb.get("slot", -1))) if grab else None
        return ticks_b, fr_b, rgb_b

    def _exec_edge(edge: AffordanceEdge, grab: bool) -> tuple[ComputerUseAction, int, torch.Tensor | None]:
        nonlocal px, py, total_ticks
        if edge.kind == "click":
            tx, ty = edge.x, edge.y
            dx, dy = tx - px, ty - py
            px, py = tx, ty
            pt = {"x": float(tx), "y": float(ty)}
            ev_dn = [{"MouseMove": pt}, {"MouseDown": {"x": float(tx), "y": float(ty), "button": "Left", "index": 0}}]
            ev_up = [{"MouseUp": {"x": float(tx), "y": float(ty), "button": "Left"}}]
            rs = _ruffle_step_burst(sess, info, sw, sh, ev_dn, ev_up, edge.hold_ticks, grab, early_halt=not is_walkaround)
            for cu in rs.get("children", ()):
                if cu and cu not in child_urls:
                    child_urls.append(cu)
            tr = max(1, int(rs.get("ticksRun", 1)))
            total_ticks += tr
            fr = int((rs.get("obs") or {}).get("frame", 0))
            act = ComputerUseAction(
                dt_ms=tr * dt_ms, x=tx, y=ty, dx=dx, dy=dy,
                cursor_affordance=2 if edge.pointer else 1,
                buttons_down=BTN_LEFT, buttons_up=BTN_LEFT, affordance_label=edge.label,
            )
            return act, fr, (sess.read_frame_slot_rgb(int(rs.get("slot", -1))) if grab else None)

        kn = edge.key_name
        hk = _KEY_HID_MAP.get(kn, HID_KEY_SPACE)
        k_char, vk = _KEY_VK_MAP.get(kn, (" ", 32))
        is_arrow = kn.startswith("Arrow")
        hold_n = edge.hold_ticks if is_arrow else 3
        wait_n = 8 if is_arrow else max(16, edge.hold_ticks)
        sess._cdp.call(
            "Input.dispatchKeyEvent",
            {"type": "rawKeyDown", "key": k_char, "code": kn, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk},
            session_id=sess._sid,
        )
        r_h = _ruffle_step_burst(sess, info, sw, sh, [], [], hold_n, False, early_halt=False, hold_replay=False)
        sess._cdp.call(
            "Input.dispatchKeyEvent",
            {"type": "keyUp", "key": k_char, "code": kn, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk},
            session_id=sess._sid,
        )
        r_w = _ruffle_step_burst(sess, info, sw, sh, [], [], wait_n, grab, early_halt=False, hold_replay=False)
        for cu in (*(r_h.get("children") or ()), *(r_w.get("children") or ())):
            if cu and cu not in child_urls:
                child_urls.append(cu)
        tr = max(1, int(r_h.get("ticksRun", 0)) + int(r_w.get("ticksRun", 0)))
        total_ticks += tr
        obs_w = r_w.get("obs") or r_h.get("obs") or {}
        fr = int(obs_w.get("frame", 0))
        act = ComputerUseAction(
            dt_ms=tr * dt_ms, x=px, y=py, cursor_affordance=4,
            keys_down=(hk,), keys_up=(hk,), affordance_label=edge.label,
        )
        return act, fr, (sess.read_frame_slot_rgb(int(r_w.get("slot", -1))) if grab else None)

    def _discover_edges() -> tuple[AffordanceEdge, ...]:
        cands, g_probes = _seed_swf_affordances(info)
        _probe_live_hits(sess, info, cands, g_probes)
        edges: list[AffordanceEdge] = []
        if is_walkaround:
            edges.append(AffordanceEdge("key_tap", 0, 0, "Space", 24, "key:Space"))
            for d_nm in ("ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp"):
                edges.append(AffordanceEdge("ray_walk", 0, 0, d_nm, 44, f"ray:{d_nm}"))
            for c in cands:
                lbl = str(c.get("label", ""))
                if c.get("pointer") or "control" in lbl.lower() or lbl.startswith("btn_"):
                    edges.append(AffordanceEdge("click", int(c["x"]), int(c["y"]), "", ticks_per_burst, lbl, bool(c.get("pointer"))))
                    if len(edges) >= 11:
                        break
        else:
            for c in cands[:18]:
                edges.append(AffordanceEdge("click", int(c["x"]), int(c["y"]), "", ticks_per_burst, str(c["label"]), bool(c.get("pointer"))))
        return tuple(edges)

    visited_states: dict[int, list] = {}  # state_key -> [replay_prefix, deque[AffordanceEdge]]
    visited_edges: set[tuple[int, str]] = set()
    frontier: deque[int] = deque()

    def _observe_and_paginate(
        act: ComputerUseAction,
        fr: int,
        rgb: torch.Tensor | None,
        prefix: tuple[AffordanceEdge, ...],
    ) -> int:
        txt, _ = ground_stage_text_to_image(rgb, sess.merged_catalog(base_texts))
        for m_sp in _SPEAKER_RE.finditer(txt):
            speakers.add(m_sp.group(1))
        ego_epochs.append(EgocentricEpoch(action=act, stage_rgb_u8=rgb, surfaced_text=txt, frame_ordinal=fr))

        # Full dialog-box pagination: if multi-line dialogue surfaced in a walkaround/dialog state, pulse Space until dialog closes/stabilizes
        if is_walkaround and len(txt) >= 16:
            seen_dlg = {txt}
            for p_idx in range(1, 16):
                d_edge = AffordanceEdge("key_tap", 0, 0, "Space", 20, f"dialog_page_{p_idx}")
                d_act, d_fr, d_rgb = _exec_edge(d_edge, True)
                d_txt, _ = ground_stage_text_to_image(d_rgb, sess.merged_catalog(base_texts))
                for m_sp in _SPEAKER_RE.finditer(d_txt):
                    speakers.add(m_sp.group(1))
                if not d_txt or d_txt in seen_dlg:
                    if _mean_frame_l1(d_rgb, rgb) >= 1.5:
                        ego_epochs.append(EgocentricEpoch(action=d_act, stage_rgb_u8=d_rgb, surfaced_text="", frame_ordinal=d_fr))
                        rgb, fr, txt = d_rgb, d_fr, ""
                    break
                seen_dlg.add(d_txt)
                ego_epochs.append(EgocentricEpoch(action=d_act, stage_rgb_u8=d_rgb, surfaced_text=d_txt, frame_ordinal=d_fr))
                rgb, fr, txt = d_rgb, d_fr, d_txt
                prefix = (*prefix, d_edge)

        s_key = compute_stage_state_key(fr, child_urls, rgb, txt)
        if s_key not in visited_states:
            edges = _discover_edges()
            visited_states[s_key] = [prefix, deque(edges)]
            if edges:
                frontier.append(s_key)
        return s_key

    tr0, fr0, rgb0 = _boot_to_root(True)
    cur_state = _observe_and_paginate(
        ComputerUseAction(dt_ms=tr0 * dt_ms, affordance_label=f"boot@f{fr0}"),
        fr0, rgb0, (),
    )
    cur_prefix: tuple[AffordanceEdge, ...] = visited_states[cur_state][0]

    zero_novelty = 0
    steps_taken = 0
    backtracks = 0
    while frontier and steps_taken < max_graph_steps:
        if not is_walkaround and info.num_frames > 5 and ego_epochs[-1].frame_ordinal >= info.num_frames - 1 and steps_taken >= 2 and len(visited_states) <= 2:
            break

        if cur_state in visited_states and visited_states[cur_state][1]:
            target_key = cur_state
        else:
            target_key = None
            while frontier:
                cand_k = frontier.popleft()
                rem_q = visited_states[cand_k][1]
                if any((cand_k, e.label) not in visited_edges for e in rem_q):
                    target_key = cand_k
                    break
            if target_key is None or backtracks >= 6:
                break
            backtracks += 1
            rep_prefix: tuple[AffordanceEdge, ...] = visited_states[target_key][0]
            tb_r, fr_r, _ = _boot_to_root(False)
            for p_edge in rep_prefix[:-1]:
                _exec_edge(p_edge, False)
            if rep_prefix:
                r_act, fr_r, rgb_r = _exec_edge(rep_prefix[-1], True)
            else:
                _, fr_r, rgb_r = _boot_to_root(True)
                r_act = ComputerUseAction(dt_ms=tb_r * dt_ms, affordance_label="replay_root")
            ego_epochs.append(EgocentricEpoch(
                action=r_act._replace(affordance_label=f"backtrack->{target_key & 0xFFFF:04x}"),
                stage_rgb_u8=rgb_r, surfaced_text="", frame_ordinal=fr_r,
            ))
            cur_state, cur_prefix = target_key, rep_prefix

        rem_deque: deque[AffordanceEdge] = visited_states[cur_state][1]
        cands_e = [e for e in rem_deque if (cur_state, e.label) not in visited_edges]
        rem_deque.clear()
        if not cands_e:
            continue

        last_img = next((e.stage_rgb_u8 for e in reversed(ego_epochs) if e.stage_rgb_u8 is not None), None)
        if len(cands_e) >= 2 and last_img is not None:
            cand_dicts = [
                {"kind": "key" if e.kind != "click" else "click", "x": e.x, "y": e.y, "label": e.label, "pointer": e.pointer}
                for e in cands_e
            ]
            c_idx = int(active_policy(last_img, cand_dicts, {"frame": ego_epochs[-1].frame_ordinal, "step": steps_taken + 1, "source_id": source_id})) % len(cands_e)
        else:
            c_idx = 0

        edge = cands_e.pop(c_idx)
        for rem_e in cands_e:
            rem_deque.append(rem_e)
        if rem_deque:
            frontier.append(cur_state)

        visited_edges.add((cur_state, edge.label))
        steps_taken += 1
        prev_n_states = len(visited_states)

        act_n, fr_n, rgb_n = _exec_edge(edge, True)
        nxt_prefix = (*cur_prefix, edge)
        cur_state = _observe_and_paginate(act_n, fr_n, rgb_n, nxt_prefix)
        cur_prefix = visited_states[cur_state][0]

        if len(visited_states) > prev_n_states:
            zero_novelty = 0
        else:
            zero_novelty += 1
            has_unvisited_ptr = any(
                e.pointer and (sk, e.label) not in visited_edges
                for sk in frontier for e in visited_states[sk][1]
            )
            if zero_novelty >= stall_limit and not has_unvisited_ptr:
                break

    ego_epochs = _bind_audio_to_epochs(ego_epochs, swf_bytes, sess, child_urls, cu01_cfg.mux_cfg)
    sess.reset_work_state()
    wire, cut = encode_cu01_rollout_wire(source_id, ego_epochs, viewport_wh=(sw, sh), fps_q8=round(fps * 256.0), cfg=cu01_cfg)
    f_hi = max((e.frame_ordinal for e in ego_epochs), default=0)
    return RolloutCapture(
        source_id=source_id,
        engine="ruffle_wasm",
        viewport_wh=(sw, sh),
        fps=fps,
        virtual_ticks=total_ticks,
        wall_elapsed_s=round(time.perf_counter() - t0, 3),
        epochs=tuple(ego_epochs),
        wire=wire,
        prompt_cut=cut,
        rooms_visited=(f"states:{len(visited_states)}|frames:0..{f_hi}/{info.num_frames}",),
        speakers_seen=tuple(sorted(speakers)),
    )


def rollout_swf_interactive(
    sess: HeadlessInteractiveSession,
    swf_rel: str,
    *,
    max_decisions: int = 0,
    ticks_per_burst: int = 80,
    capture_wh: tuple[int, int] | None = None,
    policy_fn: ChoicePolicyFn | None = None,
    cu01_cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
) -> RolloutCapture:
    """Unified SWF rollout entry point (`max_decisions=0` => full novelty-terminated graph exploration)."""
    steps_cap = 160 if max_decisions <= 0 else int(max_decisions)
    stall_cap = 24 if max_decisions <= 0 else max(8, int(max_decisions) // 2)
    return rollout_swf_graph(
        sess,
        swf_rel,
        ticks_per_burst=ticks_per_burst,
        stall_limit=stall_cap,
        max_graph_steps=steps_cap,
        capture_wh=capture_wh,
        policy_fn=policy_fn,
        cu01_cfg=cu01_cfg,
    )
