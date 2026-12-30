"""Faster-than-realtime egocentric rollout drivers for HTML5 Sburb walkarounds & Ruffle SWFs.

Executes real Sburb.min.js HTML5 worlds (Openbound Parts 1-3: 05260, 05308, 05395)
and real Ruffle WASM SWFs (via the deterministic atlasPlan / atlasObserve virtual
clock) inside a clean headless Chromium CDP session with virtualized timers and
on-demand canvas capture, emitting canonical CU01 DeclaredClosures. Also provides
pure-Python SWF glyph/EditText/AVM dialogue & button-coordinate extraction.
"""
from __future__ import annotations

import base64
from collections.abc import Callable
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

from .computer_use import (
    BTN_LEFT,
    CU01RolloutConfig,
    ComputerUseAction,
    EgocentricEpoch,
    HID_KEY_DOWN,
    HID_KEY_LEFT,
    HID_KEY_RIGHT,
    HID_KEY_SPACE,
    HID_KEY_UP,
    MILD_OCR_CU01_CONFIG,
    encode_cu01_rollout_wire,
)
from .page_renderer import ground_stage_text_to_image
from .source_codecs import MuxReencodeConfig, _pcm_to_wav_bytes, opus_reference_transcode_pcm
from .swf_inspect import SWFTextAndAffordances, extract_swf_text_and_buttons

DEFAULT_CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_RUFFLE_WEB_DIR = Path(
    "/Users/mdot/datasets/uhc-v2-works-ccctok-768-20261226/flash/Flash Atlas.app/Contents/Resources"
)
OPENBOUND_ENTRIES: tuple[str, ...] = (
    "storyfiles/hs2/05260/05260.html",
    "storyfiles/hs2/05305/05305.html",
    "storyfiles/hs2/05395/05395.html",
)

ChoicePolicyFn = Callable[[torch.Tensor, list[dict[str, object]], dict[str, object]], int]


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
window.__grabCanvasPng = function(src, tw, th) {
  if (!src) return "";
  const w = tw || src.width || 650, h = th || src.height || 450;
  window.__capCanvas.width = w; window.__capCanvas.height = h;
  const ctx = window.__capCanvas.getContext("2d");
  ctx.drawImage(src, 0, 0, w, h);
  return window.__capCanvas.toDataURL("image/png").slice(22);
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
  window.__grabRufflePng = function(tw, th) {
    const pl = window.__player;
    if (!pl) return "";
    const sr = pl.shadowRoot;
    const cv = sr ? sr.querySelector("canvas") : pl.querySelector("canvas");
    if (!cv) return "";
    const w = tw || cv.width || 650, h = th || cv.height || 450;
    window.__capCanvas.width = w; window.__capCanvas.height = h;
    const ctx = window.__capCanvas.getContext("2d");
    ctx.drawImage(cv, 0, 0, w, h);
    return window.__capCanvas.toDataURL("image/png").slice(22);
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
        out = bytes(self._buf[:n]); del self._buf[:n]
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
                self._send_raw(0xA, bytes(pay)); continue
            if opcode in (0x1, 0x2):
                return pay.decode("utf-8", errors="replace")

    def _send_raw(self, opcode: int, payload: bytes) -> None:
        mask_k = os.urandom(4)
        hdr = bytearray([0x80 | opcode])
        ln = len(payload)
        if ln < 126:
            hdr.append(0x80 | ln)
        elif ln < 65536:
            hdr.append(0x80 | 126); hdr.extend(struct.pack(">H", ln))
        else:
            hdr.append(0x80 | 127); hdr.extend(struct.pack(">Q", ln))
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
    """Ephemeral localhost archive HTTP server + headless Chrome CDP driver."""

    def __init__(
        self,
        pack_root: Path,
        *,
        ruffle_dir: Path = DEFAULT_RUFFLE_WEB_DIR,
        chrome_bin: str = DEFAULT_CHROME_BIN,
    ) -> None:
        self.pack_root = pack_root.resolve()
        self.ruffle_dir = ruffle_dir.resolve()
        self.chrome_bin = chrome_bin
        self._tmp_dir = tempfile.mkdtemp(prefix="cca_rollout_cdp_")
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
                ws_url = line.strip().split("DevTools listening on ", 1)[1]; break
        if not ws_url:
            self.close()
            raise RuntimeError("Failed to start headless Chrome CDP endpoint")
        self._cdp = _CDPClient(ws_url)
        tid = self._cdp.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        self._sid = self._cdp.call("Target.attachToTarget", {"targetId": tid, "flatten": True})["sessionId"]
        self._cdp.call("Page.enable", session_id=self._sid)
        self._cdp.call("Runtime.enable", session_id=self._sid)

    def _start_http_server(self) -> ThreadingHTTPServer:
        pack_root, ruffle_dir = self.pack_root, self.ruffle_dir

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                return

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                p = urllib.parse.unquote(parsed.path)
                if p == "/__sburb_host.html":
                    body = _SBURB_HOST_HTML.encode("utf-8")
                    self._reply(200, "text/html; charset=utf-8", body); return
                if p == "/__swf_host.html":
                    body = _RUFFLE_HOST_HTML.encode("utf-8")
                    self._reply(200, "text/html; charset=utf-8", body); return
                if p.startswith("/ruffle/"):
                    fp = (ruffle_dir / p[len("/ruffle/"):]).resolve()
                    if fp.is_file() and str(fp).startswith(str(ruffle_dir)):
                        mt = "application/wasm" if fp.suffix == ".wasm" else (mimetypes.guess_type(fp.name)[0] or "application/javascript")
                        self._reply(200, mt, fp.read_bytes()); return
                    self._reply(404, "text/plain", b"not found"); return
                rel = p[len("/pack/"):] if p.startswith("/pack/") else p.lstrip("/")
                rel = rel.replace("/Sfiles/", "/")
                fp = (pack_root / rel).resolve()
                if not fp.is_file() or not str(fp).startswith(str(pack_root)):
                    self._reply(404, "text/plain", b"not found"); return
                raw = fp.read_bytes()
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
            self._httpd.shutdown(); self._httpd.server_close()
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def __enter__(self) -> "HeadlessInteractiveSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _png_b64_to_rgb_tensor(b64: str) -> torch.Tensor | None:
    if not b64:
        return None
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(1, img.height, img.width, 3).clone()


_SPEAKER_RE = re.compile(r"\b([A-Z][A-Z0-9_]{2,15})\s*:")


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
        parts.append(pcm[:take]); rem -= take
    return torch.cat(parts, dim=0), (pos + want) % n_tot


def _extract_swf_audio_pcm(
    swf_bytes: bytes,
    pack_root: Path,
    child_urls: list[str],
    cfg: MuxReencodeConfig,
) -> torch.Tensor | None:
    """Extract >95%-Opus perceptual reference PCM from external child audio or embedded SWF stream/event sound."""
    for u in child_urls:
        rel = urllib.parse.urlparse(u).path
        rel = rel[len("/pack/"):] if rel.startswith("/pack/") else rel.lstrip("/")
        fp = (pack_root / rel).resolve()
        if fp.is_file() and fp.suffix.lower() in (".mp3", ".ogg", ".oga", ".wav", ".m4a"):
            tr = opus_reference_transcode_pcm(fp, fp.suffix.lstrip(".").lower(), cfg)
            if tr is not None and tr[0].numel() > 0:
                return tr[0]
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
    nbits = body[0] >> 3; pos = ((5 + 4 * nbits + 7) >> 3) + 4; n = len(body)
    sr_tab = (5512, 11025, 22050, 44100)
    strm_chunks: list[bytes] = []; strm_fmt, strm_sr, strm_ch, strm_bits = -1, 22050, 1, 16
    best_def: tuple[int, bytes, str] = (0, b"", "")
    while pos + 2 <= n:
        th = struct.unpack_from("<H", body, pos)[0]; pos += 2
        tt, tl = th >> 6, th & 0x3F
        if tl == 0x3F:
            if pos + 4 > n:
                break
            tl = struct.unpack_from("<I", body, pos)[0]; pos += 4
        if pos + tl > n or tt == 0:
            break
        pay = body[pos:pos + tl]; pos += tl
        if tt in (18, 45) and len(pay) >= 4:
            fh = pay[1]; strm_fmt, strm_sr = fh >> 4, sr_tab[(fh >> 2) & 3]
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
                live_http = (r.status == 200)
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
                im = Image.frombytes("RGB", (int(t.shape[1]), int(t.shape[0])), bytes(bytearray(t.contiguous().view(-1).tolist())))
                im = im.resize((320, 240), Image.Resampling.BILINEAR)
                buf = io.BytesIO(); im.save(buf, format="PNG")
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
            kw_bonus = 6.0 if any(w in low for w in ("play", "start", "enter", "next", "skip", "go", "talk")) else 0.0
            ptr_bonus = 8.0 if c.get("pointer") else (3.0 if c.get("hover") else 0.0)
            btn_bonus = 4.0 if lbl.startswith("btn_") else (2.0 if lbl.startswith("mc_") else 0.0)
            walk_bonus = 3.5 if (c.get("kind") == "key" and step_n >= 3) else 0.0
            sc = ptr_bonus + kw_bonus + btn_bonus + walk_bonus - 5.5 * vis - 0.05 * i
            if sc > best_sc:
                best_sc, best_i = sc, i
        k_best = f"{src_key}|{candidates[best_i].get('label', '')}"
        visit_counts[k_best] = visit_counts.get(k_best, 0) + 1
        ctx["policy_used"] = "affordance_novelty"
        return best_i

    return _choose


def rollout_sburb_walkaround(
    sess: HeadlessInteractiveSession,
    html_rel: str,
    *,
    max_dialogs: int = 48,
    max_dialog_boxes: int = 160,
    capture_wh: tuple[int, int] = (650, 450),
    cu01_cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
) -> RolloutCapture:
    """Traverse an HTML5 Sburb walkaround (e.g. Openbound 05260/05308/05395) faster than realtime."""
    t0 = time.perf_counter()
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

      // Follow changeRoomRemote / teleportRemote portals across all reachable rooms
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
      for (let wave = 0; wave < 10; wave++) {{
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
            for (let w = 0; w < 120 && !(Sburb.rooms && Sburb.rooms[p.room]); w++) {{
              await new Promise(r => setTimeout(r, 15));
              if (window.__sburbUpdate) window.__sburbUpdate();
            }}
            for (let w = 0; w < 60 && Sburb.assets && Sburb.assets.areAssetsLoaded && !Sburb.assets.areAssetsLoaded(); w++) {{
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

      stepN(10); window.__sburbDraw();
      epochs.push({{
        kind: "boot", dt_ms: Math.round(10 * 1000 / {fps}),
        dx: 0, dy: 0, x: Math.round(Sburb.char.x || 325), y: Math.round(Sburb.char.y || 225),
        dir: "", label: "room:" + Sburb.curRoom.name, text: "", bgm: getBgmSrc(),
        png: window.__grabCanvasPng(document.getElementById("SBURBStage"), cw, ch)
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

      const drainDialog = (label) => {{
        let guard = 0, captured = 0;
        while (Sburb.dialoger.talking && guard < 12 && epochs.length < maxBoxes + 16) {{
          guard++;
          for (let k = 0; k < 45 && !Sburb.dialoger.inPosition; k++) {{ stepN(1); }}
          Sburb.dialoger.inPosition = true;
          if (!Sburb.dialoger.dialog.isShowingAll()) {{
            Sburb.dialoger.nudge(); stepN(1);
          }}
          const dlg = Sburb.dialoger.dialog;
          const lines = (dlg.lines || []).slice(dlg.start || 0, dlg.end || (dlg.lines || []).length);
          const hashes = (Sburb.dialoger.hashes && Sburb.dialoger.hashes.lines) ? Sburb.dialoger.hashes.lines.join(" ") : "";
          const rawTxt = (lines.join(" ") + (hashes ? " " + hashes : "")).trim();
          const shouldGrab = (captured === 0) || (epochs.length % 4 === 0);
          let png = "";
          let txt = "";
          if (shouldGrab && rawTxt) {{
            window.__sburbDraw();
            png = window.__grabCanvasPng(document.getElementById("SBURBStage"), cw, ch);
            txt = rawTxt;
          }}
          epochs.push({{
            kind: "space", dt_ms: Math.round(6 * 1000 / {fps}),
            dx: 0, dy: 0, x: Math.round(Sburb.char.x || 0), y: Math.round(Sburb.char.y || 0),
            dir: "Space", label, text: txt, bgm: getBgmSrc(), png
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
        if (dialogsRun >= maxDialogs || epochs.length >= maxBoxes) break;
        if (cEntry) {{
          const targetRoom = Sburb.rooms[cEntry.room];
          if (targetRoom && Sburb.curRoom !== targetRoom) {{
            Sburb.moveSprite(Sburb.char, Sburb.curRoom, targetRoom);
            Sburb.curRoom = targetRoom;
          }}
          Sburb.performAction(cEntry.act);
          stepN(8);
          if (Sburb.dialoger.talking) drainDialog("switch:" + (cEntry.act.name || cEntry.sprite));
          if (seenChars.has(Sburb.char.name) && cEntry.act.command === "changeChar") continue;
          seenChars.add(Sburb.char.name);
        }}
        for (const rn of roomNames) {{
          if (dialogsRun >= maxDialogs || epochs.length >= maxBoxes) break;
          const rm = Sburb.rooms[rn];
          if (!rm) continue;
          if (Sburb.curRoom !== rm) {{
            Sburb.moveSprite(Sburb.char, Sburb.curRoom, rm);
            Sburb.curRoom = rm; stepN(4);
          }}
          roomsVisited.add(rn);
          for (const sp of Object.values(rm.sprites || {{}})) {{
            if (dialogsRun >= maxDialogs || epochs.length >= maxBoxes) break;
            for (const act of (sp.actions || [])) {{
              if (dialogsRun >= maxDialogs || epochs.length >= maxBoxes) break;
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
                dir, label: "walk:" + rn + "/" + sp.name, text: "", bgm: getBgmSrc(), png: ""
              }});
              Sburb.performAction(act);
              stepN(4);
              if (Sburb.dialoger.talking) {{
                dialogsRun++;
                drainDialog((Sburb.char.name || "char") + "->" + (act.name || sp.name));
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
        rgb = _png_b64_to_rgb_tensor(ep.get("png", ""))
        ego_epochs.append(EgocentricEpoch(action=act, stage_rgb_u8=rgb, audio_pcm_i16=aud_slice, surfaced_text=txt, frame_ordinal=i))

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


def rollout_swf_interactive(
    sess: HeadlessInteractiveSession,
    swf_rel: str,
    *,
    max_decisions: int = 24,
    ticks_per_burst: int = 120,
    capture_wh: tuple[int, int] | None = None,
    policy_fn: ChoicePolicyFn | None = None,
    cu01_cfg: CU01RolloutConfig = MILD_OCR_CU01_CONFIG,
) -> RolloutCapture:
    """Drive an archived .swf faster than realtime through Ruffle's deterministic atlasPlan clock."""
    t0 = time.perf_counter()
    swf_path = sess.pack_root / swf_rel
    swf_bytes = swf_path.read_bytes()
    info = extract_swf_text_and_buttons(swf_bytes)
    if info is None:
        raise ValueError(f"Invalid SWF header: {swf_rel}")
    sw, sh = capture_wh or info.stage_wh
    fps = info.fps
    dt_ms = max(10, round(1000.0 / max(1.0, fps)))

    sess.navigate("/__swf_host.html")
    load_js = f"""
    (async () => {{
      const url = new URL({json.dumps('/pack/' + swf_rel.lstrip('/'))}, location.href);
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
        swfFileName: {json.dumps(swf_path.name)},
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

    w_st, h_st = info.stage_wh
    non_story_names = frozenset({"volcontrol", "sounderz", "reset", "zooms2", "hitzone"})

    def _is_corner_chrome(cx: int, cy: int, lbl: str = "") -> bool:
        if lbl.lower() in non_story_names:
            return True
        if cx < 52 and (cy < 40 or cy > h_st - 40):
            return True
        return False

    candidates: list[dict[str, object]] = [
        {"kind": "click", "x": cx, "y": cy, "label": f"btn_{cid}@({cx},{cy})"}
        for _, cid, cx, cy in info.button_targets
        if not _is_corner_chrome(cx, cy)
    ][:24]
    seen_xy = {(int(c["x"]) >> 3, int(c["y"]) >> 3) for c in candidates}
    for _, scid, cx, cy, sname in info.sprite_targets[:28]:
        if _is_corner_chrome(cx, cy, sname):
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
    is_walkaround = info.num_frames <= 64 and (
        len(info.avm_dialogue) >= 8 or info.num_frames <= 12 or len(info.sprite_targets) >= 12
    )
    if is_walkaround:
        key_cands = [
            {"kind": "key", "key": k_nm, "label": f"key:{k_nm}"}
            for k_nm in ("Space", "ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp")
        ]
        # Keep keyboard navigation + any real HUD controls (e.g. 'control' cartridge), dropping decorative sprites
        hud_clicks = [c for c in candidates if "control" in str(c.get("label", "")).lower() or str(c.get("label", "")).startswith("btn_")][:4]
        candidates = key_cands + hud_clicks

    all_texts = tuple([*info.static_texts, *info.edit_texts, *info.avm_dialogue])

    ego_epochs: list[EgocentricEpoch] = []
    speakers: set[str] = set()
    child_urls: list[str] = []
    total_ticks = 0
    px = py = 0
    active_policy = policy_fn or make_inkling2_choice_policy()

    def refresh_stage_probes() -> None:
        probe_pts = [[int(c["x"]), int(c["y"]), str(c["label"])] for c in candidates if c["kind"] == "click"][:24]
        for gx, gy, gl in grid_probes:
            probe_pts.append([gx, gy, gl])
        hits = sess.eval_js(f"window.__probeAffordances({json.dumps(probe_pts)}, {w_st}, {h_st})") or []
        by_xy = {(int(c["x"]) >> 3, int(c["y"]) >> 3): c for c in candidates if c["kind"] == "click"}
        new_front: list[dict[str, object]] = []
        for h in hits:
            hx, hy = int(h["x"]), int(h["y"])
            if _is_corner_chrome(hx, hy, str(h.get("label", ""))):
                continue
            key = (hx >> 3, hy >> 3)
            if key in by_xy:
                by_xy[key]["pointer"] = bool(h.get("pointer")) or bool(by_xy[key].get("pointer"))
                by_xy[key]["hover"] = True
            else:
                entry = {"kind": "click", "x": hx, "y": hy, "label": f"live_{h.get('label', 'hit')}@({hx},{hy})", "pointer": bool(h.get("pointer")), "hover": True}
                by_xy[key] = entry; new_front.append(entry)
        if new_front:
            candidates[:0] = new_front

    def step_burst(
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
        can_halt = early_halt and (not is_walkaround) and (not hold_key)
        js = f"""
        (async () => {{
          const dt = {1000.0 / max(1.0, fps)};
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
              if ({json.dumps(can_halt)} && cf >= {int(min_halt_frame)} && i >= 6 && sameCount >= 4) break;
              lastFrame = cf;
            }}
          }}
          const png = {json.dumps(grab)} ? window.__grabRufflePng({sw}, {sh}) : "";
          return {{ticksRun, obs: window.__lastObs, children: childAcc, nav: window.__navLinks.slice(-4), png}};
        }})()
        """
        return sess.eval_js(js)

    first_stop = info.stop_frames[0] if (not is_walkaround and info.stop_frames) else 0
    boot_budget = min(2200, max(64, first_stop + 24)) if first_stop > 0 else 72
    r0 = step_burst([], [], boot_budget, True, early_halt=(first_stop > 0), min_halt_frame=max(1, first_stop))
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
        step_burst([], [], 2, False, early_halt=False, hold_replay=False)
        sess._cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": w_st // 2, "y": h_st // 2, "button": "left", "clickCount": 1}, session_id=sess._sid)
        r0_focus = step_burst([], [], 8, True, early_halt=False, hold_replay=False)
        if r0_focus.get("png"):
            r0 = r0_focus

    for cu in r0.get("children", ()):
        if cu and cu not in child_urls:
            child_urls.append(cu)
    refresh_stage_probes()
    total_ticks += int(r0.get("ticksRun", 0))
    cur_frame = int((r0.get("obs") or {}).get("frame", 0))
    rgb0 = _png_b64_to_rgb_tensor(r0.get("png", ""))
    t_chunk0, _ = ground_stage_text_to_image(rgb0, all_texts)
    for m_sp in _SPEAKER_RE.finditer(t_chunk0):
        speakers.add(m_sp.group(1))
    ego_epochs.append(EgocentricEpoch(
        action=ComputerUseAction(dt_ms=int(r0.get("ticksRun", 1)) * dt_ms, affordance_label=f"boot@f{cur_frame}"),
        stage_rgb_u8=rgb0,
        surfaced_text=t_chunk0,
        frame_ordinal=cur_frame,
    ))

    key_hid = {
        "Space": HID_KEY_SPACE,
        "ArrowRight": HID_KEY_RIGHT,
        "ArrowLeft": HID_KEY_LEFT,
        "ArrowDown": HID_KEY_DOWN,
        "ArrowUp": HID_KEY_UP,
    }
    key_vk = {
        "Space": (" ", 32),
        "ArrowLeft": ("ArrowLeft", 37),
        "ArrowUp": ("ArrowUp", 38),
        "ArrowRight": ("ArrowRight", 39),
        "ArrowDown": ("ArrowDown", 40),
    }
    source_id = swf_path.stem

    for step_i in range(1, max_decisions):
        if not is_walkaround and info.num_frames > 5 and cur_frame >= info.num_frames - 1 and step_i > 2:
            break
        last_img = next((e.stage_rgb_u8 for e in reversed(ego_epochs) if e.stage_rgb_u8 is not None), None)
        if len(candidates) >= 2 and last_img is not None:
            c_idx = int(active_policy(last_img, candidates, {"frame": cur_frame, "step": step_i, "source_id": source_id})) % len(candidates)
        else:
            c_idx = (step_i - 1) % len(candidates)
        choice = candidates[c_idx]
        grab_now = (step_i <= 6) or (step_i % 2 == 0)
        if choice["kind"] == "click":
            tx, ty = int(choice["x"]), int(choice["y"])
            dx, dy = tx - px, ty - py
            px, py = tx, ty
            pt = {"x": float(tx), "y": float(ty)}
            ev_dn = [{"MouseMove": pt}, {"MouseDown": {"x": float(tx), "y": float(ty), "button": "Left", "index": 0}}]
            ev_up = [{"MouseUp": {"x": float(tx), "y": float(ty), "button": "Left"}}]
            act_proto = ComputerUseAction(
                dt_ms=0, x=tx, y=ty, dx=dx, dy=dy, cursor_affordance=2 if choice.get("pointer") else 1,
                buttons_down=BTN_LEFT, buttons_up=BTN_LEFT, affordance_label=str(choice["label"]),
            )
            rs = step_burst(ev_dn, ev_up, ticks_per_burst, grab_now, hold_key=False)
        else:
            kn = str(choice["key"])
            hold_key = kn.startswith("Arrow")
            hk = key_hid.get(kn, HID_KEY_SPACE)
            act_proto = ComputerUseAction(
                dt_ms=0, x=px, y=py, cursor_affordance=4,
                keys_down=(hk,), keys_up=(hk,), affordance_label=str(choice["label"]),
            )
            k_char, vk = key_vk.get(kn, (" ", 32))
            hold_n = 28 if hold_key else 3
            wait_n = 6 if hold_key else 28
            sess._cdp.call(
                "Input.dispatchKeyEvent",
                {"type": "rawKeyDown", "key": k_char, "code": kn, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk},
                session_id=sess._sid,
            )
            r_h = step_burst([], [], hold_n, False, early_halt=False, hold_replay=False)
            sess._cdp.call(
                "Input.dispatchKeyEvent",
                {"type": "keyUp", "key": k_char, "code": kn, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk},
                session_id=sess._sid,
            )
            r_w = step_burst([], [], wait_n, grab_now, early_halt=False, hold_replay=False)
            rs = {
                "ticksRun": int(r_h.get("ticksRun", 0)) + int(r_w.get("ticksRun", 0)),
                "obs": r_w.get("obs") or r_h.get("obs"),
                "children": [*(r_h.get("children") or ()), *(r_w.get("children") or ())],
                "png": r_w.get("png", ""),
            }
        for cu in rs.get("children", ()):
            if cu and cu not in child_urls:
                child_urls.append(cu)
        trun = max(1, int(rs.get("ticksRun", 1)))
        total_ticks += trun
        nxt_frame = int((rs.get("obs") or {}).get("frame", cur_frame))
        if nxt_frame != cur_frame:
            cur_frame = nxt_frame
            refresh_stage_probes()
        rgb_step = _png_b64_to_rgb_tensor(rs.get("png", ""))
        t_chunk, _ = ground_stage_text_to_image(rgb_step, all_texts)
        for m_sp in _SPEAKER_RE.finditer(t_chunk):
            speakers.add(m_sp.group(1))
        ego_epochs.append(EgocentricEpoch(
            action=act_proto._replace(dt_ms=trun * dt_ms),
            stage_rgb_u8=rgb_step,
            surfaced_text=t_chunk,
            frame_ordinal=cur_frame,
        ))

    aud_pcm = _extract_swf_audio_pcm(swf_bytes, sess.pack_root, child_urls, cu01_cfg.mux_cfg)
    if aud_pcm is not None and aud_pcm.numel() > 0:
        sr_a, cur_a = int(cu01_cfg.mux_cfg.audio_sample_rate), 0
        with_aud: list[EgocentricEpoch] = []
        for ep in ego_epochs:
            sl_a, cur_a = _slice_looped_pcm(aud_pcm, cur_a, ep.action.dt_ms, sr_a)
            with_aud.append(ep._replace(audio_pcm_i16=sl_a))
        ego_epochs = with_aud
    wire, cut = encode_cu01_rollout_wire(
        source_id, ego_epochs, viewport_wh=(sw, sh), fps_q8=round(fps * 256.0), cfg=cu01_cfg,
    )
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
        rooms_visited=(f"frames:0..{cur_frame}/{info.num_frames}",),
        speakers_seen=tuple(sorted(speakers)),
    )
