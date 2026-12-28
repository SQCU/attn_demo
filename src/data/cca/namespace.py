"""Compact Plan-9 open-domain octet-stream namespace backed by TOML + LLVM-IR stripping.

Zero hand-written format parsers, zero hardcoded source names, zero subprocesses.
All closures come from real upstream compilers/demuxers:
  - `_cca_llvm.instrument_bitcode_jit`: LLVM-21 ClosureStripperPass over compiled C IR
  - `_cca_llvm.strip_llvm_bitcode`:     LLVM-21 BitstreamCursor over `.bc` modules
  - `_cca_media.demux_packet_spans`:    in-process libavformat AVIOContext demuxer
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple

from src.artifact_publication import canonical_json_dumps

if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root), str(root / ".venv/lib")]

from src.data.header import LiveCorpusLoader, beam, close_ancestors, detokenize, tokenize_spans

_VIDK, _AUDK = 0x4B444956, 0x4B445541  # upstream libavformat video-keyframe / audio tags


class OctetResponse(NamedTuple):
    data: bytes
    mime: str
    status: int = 200


class UpstreamIRStripper:
    """Format-blind LLVM-21 IR ClosureStripperPass runner over compiled upstream bitcode."""

    def __init__(self, bc_bytes: bytes, entry_sym: str, cursor_subs: list[str], skip_subs: list[str]):
        self._llvm = importlib.import_module("_cca_llvm")
        self.handle = self._llvm.instrument_bitcode_jit(bc_bytes, cursor_subs, skip_subs, True)
        self.entry_addr = self.handle.symbol(entry_sym)
        self.func_names = tuple(self.handle.func_names)

    def strip_buffer(self, data: bytes) -> list[tuple[int, int, int, int]]:
        """Execute JIT-instrumented upstream bitcode on `data` to yank its causal closure DAG."""
        fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)(self.entry_addr)
        ptr = (
            ctypes.c_char_p(data)
            if isinstance(data, bytes)
            else ctypes.byref((ctypes.c_ubyte * len(data)).from_buffer_copy(data))
        )
        self._llvm.trace_begin(self.handle, len(data))
        fn(ptr, len(data))
        return list(self._llvm.trace_finish(len(data)))


def strip_via_upstream(data: bytes, mime: str, ir_stripper: UpstreamIRStripper | None = None) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Extract causal ByteSpan DAG strictly from real upstream IR / bitcode / libavformat."""
    if len(data) >= 4 and (data[:4] == b"BC\xc0\xde" or data[:4] == b"\xde\xc0\x17\x0b"):
        llvm_mod = importlib.import_module("_cca_llvm")
        return "llvm-bc", list(llvm_mod.strip_llvm_bitcode(data))
    if ir_stripper is not None and (data[:2] == b"\xff\xd8" or data[:8] == b"\x89PNG\r\n\x1a\n"):
        return ("jpeg" if data[:2] == b"\xff\xd8" else "png"), ir_stripper.strip_buffer(data)
    if mime.startswith(("video/", "audio/")) and not mime.startswith(("video/x-raw", "audio/x-raw")):
        med = importlib.import_module("_cca_media")
        return mime.split("/", 1)[1], list(med.demux_packet_spans(data))
    return "raw", ([(0, len(data), 0xFFFFFFFF, 0x20574152)] if data else [])


class BeamNamespace:
    """Plan-9 open-domain octet namespace (`ns.read(path)`) over live corpus records."""

    def __init__(self, loader: LiveCorpusLoader, ir_stripper: UpstreamIRStripper | None = None):
        self.loader = loader
        self.ir_stripper = ir_stripper
        self._cache: dict[str, tuple[str, bytes, list[tuple[int, int, int, int]], bytes, object]] = {}

    @classmethod
    def from_toml(cls, path: str | Path, ir_stripper: UpstreamIRStripper | None = None) -> "BeamNamespace":
        return cls(LiveCorpusLoader.from_toml(path, vocab_dir=None), ir_stripper=ir_stripper)

    def _load(self, rec):
        iid = rec.item_id
        if iid not in self._cache:
            raw = rec.read_bytes()
            fmt, spans = strip_via_upstream(raw, rec.mime, self.ir_stripper)
            wire = tokenize_spans(raw, spans)
            self._cache[iid] = (fmt, raw, spans, wire, detokenize(wire))
        return self._cache[iid]

    @staticmethod
    def _span_mask(spans, selected):
        # A muxed packet can depend on an earlier, already closed source span.
        # Close those edges before mapping span i to native enclosure i + 1.
        mask = [1, *selected]
        for i in range(len(spans) - 1, -1, -1):
            parent = spans[i][2]
            if mask[i + 1] and 0 <= parent < i:
                mask[parent + 1] = 1
        return mask

    def _beams(self, fmt: str, spans: list[tuple[int, int, int, int]]) -> dict[str, tuple[str, list[int]]]:
        n = len(spans)
        if n <= 1:
            return {"full": ("full lossless", self._span_mask(spans, [1] * n))}
        out: dict[str, tuple[str, list[int]]] = {
            "header_only": ("root/header closure only", [1 if i == 0 else 0 for i in range(n)]),
        }
        if any(s[3] == _VIDK for s in spans):
            out["keyframes_only"] = ("keyframes only (inter-frames ZTC=0)", [1 if s[3] == _VIDK else 0 for s in spans])
        if any(s[3] == _AUDK for s in spans):
            out["audio_only"] = ("audio packets only (video ZTC=0)", [1 if s[3] == _AUDK else 0 for s in spans])
        out["prefix_25"] = ("first 25% causal closures", [1 if i < max(1, n // 4) else 0 for i in range(n)])
        out["prefix_50"] = ("first 50% causal closures", [1 if i < max(1, n // 2) else 0 for i in range(n)])
        out["full"] = ("full lossless", [1] * n)
        # CCA3 enclosure zero is the container. Public span IDs stay zero-based.
        return {name: (label, self._span_mask(spans, mask)) for name, (label, mask) in out.items()}

    def read(self, raw_path: str) -> OctetResponse:
        parsed = urllib.parse.urlsplit(raw_path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if path in ("", "/", "/index.html"):
            return OctetResponse(_UI.encode(), "text/html; charset=utf-8")
        if path == "/catalog.json":
            items = [{"item_id": r.item_id, "source": r.source, "name": r.name, "mime": r.mime, "byte_length": r.byte_length}
                     for r in self.loader.records]
            return OctetResponse(canonical_json_dumps({"title": self.loader.title, "items": items}).encode(), "application/json")
        parts = [urllib.parse.unquote(p) for p in path.split("/") if p]
        if len(parts) < 3 or parts[0] != "items":
            return OctetResponse(b"not found\n", "text/plain", 404)
        iid = parts[1]
        try:
            rec = self.loader.get(iid)
        except KeyError:
            return OctetResponse(b"not found\n", "text/plain", 404)
        if parts[2:] == ["raw"]:
            return OctetResponse(rec.read_bytes(), rec.mime)
        fmt, raw, spans, wire, forest = self._load(rec)
        if parts[2:4] == ["beam", "custom"]:
            ks = {int(x) for x in qs.get("keep", [""])[0].split(",") if x.strip().isdigit()}
            beams = {"custom": ("custom", self._span_mask(spans, (i in ks for i in range(len(spans)))))}
        else:
            beams = self._beams(fmt, spans)
        match parts[2:]:
            case ["info.json"]:
                bmeta = []
                for name, (lbl, mask) in beams.items():
                    c = list(close_ancestors(forest, mask))
                    wb = beam(forest, c)
                    bmeta.append({"name": name, "label": lbl, "kept": sum(c[1:]), "total": len(spans),
                                  "wire_bytes": len(wb), "pct": round(100.0 * len(wb) / len(wire), 2) if wire else 0.0})
                return OctetResponse(canonical_json_dumps({"item_id": iid, "name": rec.name, "format": fmt,
                                                           "raw_bytes": len(raw), "wire_bytes": len(wire),
                                                           "spans": len(spans), "beams": bmeta}).encode(), "application/json")
            case ["wire"]: return OctetResponse(wire, "application/octet-stream")
            case ["beam", policy, target] if policy in beams and target in ("raw", "wire"):
                wb = beam(forest, beams[policy][1])
                return OctetResponse(wb if target == "wire" else detokenize(wb).restore_bytes(0, limit=len(raw)),
                                     "application/octet-stream" if target == "wire" else rec.mime)
        return OctetResponse(b"not found\n", "text/plain", 404)


_UI = """<!DOCTYPE html><meta charset="utf-8"><title>CCA3 Plan-9 Namespace</title>
<style>body{margin:0;background:#0d1015;color:#e6ecf5;font:13px/1.45 system-ui;display:grid;grid-template-columns:260px 1fr;min-height:100vh}
aside{border-right:1px solid #253042;padding:12px;overflow:auto}main{padding:16px}button{display:block;width:100%;text-align:left;background:#141922;color:#e6ecf5;border:1px solid #253042;border-radius:4px;padding:6px;margin:4px 0;cursor:pointer}
.tabs button{display:inline-block;width:auto;margin:3px}pre{background:#090c11;padding:10px;border-radius:6px;overflow:auto;max-height:70vh}</style>
<aside><strong id="t">CCA3</strong><div id="l"></div></aside><main><h3 id="h">Select item</h3><div class="tabs" id="b"></div><pre id="p"></pre></main>
<script>
fetch('/catalog.json').then(r=>r.json()).then(c=>{t.textContent=c.title;c.items.forEach(it=>{
  const bt=document.createElement('button');bt.textContent=`${it.name} (${it.source})`;
  bt.onclick=async()=>{const info=await(await fetch(`/items/${encodeURIComponent(it.item_id)}/info.json`)).json();
    h.textContent=`${info.name} · ${info.format} · ${info.spans} closures · ${info.wire_bytes.toLocaleString()} B`;b.innerHTML='';
    info.beams.forEach(bm=>{const bb=document.createElement('button');bb.textContent=`${bm.label} (${bm.pct}%)`;
      bb.onclick=()=>p.textContent=JSON.stringify(bm,null,2);b.appendChild(bb);});
    p.textContent=JSON.stringify(info,null,2);};l.appendChild(bt);});});
</script>"""


def serve(ns: BeamNamespace, host: str = "127.0.0.1", port: int = 8771) -> None:
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            r = ns.read(self.path)
            self.send_response(r.status); self.send_header("Content-Type", r.mime)
            self.send_header("Content-Length", str(len(r.data))); self.end_headers(); self.wfile.write(r.data)
        def log_message(self, *a): pass
    ThreadingHTTPServer((host, port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8771)
    a = ap.parse_args()
    serve(BeamNamespace.from_toml(a.config), port=a.port)
