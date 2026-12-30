"""Plan-9 open-domain octet-stream namespace backed by configured muxing, chirplet/Haar reencoding, and LLVM bitcode closures."""
from __future__ import annotations

import argparse
import struct
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple

from src.artifact_publication import canonical_json_dumps

if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[3]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from src.data.cca.fused_views import tensor_bytes
from src.data.cca.source_codecs import (
    DEFAULT_MUX_REENCODE_CONFIG,
    MuxReencodeConfig,
    decode_mux_reencoded_wire,
    mux_reencode_octets,
)
from src.data.header import LiveCorpusLoader, beam, close_ancestors, detokenize, tokenize_spans


class OctetResponse(NamedTuple):
    data: bytes
    mime: str
    status: int = 200


def strip_llvm_bitcode_spans(data: bytes) -> list[tuple[int, int, int, int]]:
    """Extract hierarchical causal ByteSpan DAG directly from an LLVM Bitstream (.bc) module."""
    n_bytes = len(data)
    if n_bytes < 4:
        return [(0, n_bytes, 0xFFFF, 0x20574152)] if n_bytes else []
    off = 0
    spans: list[tuple[int, int, int, int]] = []
    root_par = 0xFFFF
    if data[:4] == b"\xde\xc0\x17\x0b" and n_bytes >= 20:
        off, _ = struct.unpack_from("<II", data, 8)
        if 0 < off <= n_bytes - 4 and data[off:off + 4] == b"BC\xc0\xde":
            spans.append((0, off, 0xFFFF, 0x50415257))
            root_par = 0
        else:
            off = 0
    if off + 4 > n_bytes or data[off:off + 4] != b"BC\xc0\xde":
        return [(0, n_bytes, 0xFFFF, 0x20574152)]
    total_bits = n_bytes * 8
    bit_pos = (off + 4) * 8
    cur_byte = off

    def read_fixed(w: int) -> int:
        nonlocal bit_pos
        if w <= 0 or bit_pos + w > total_bits:
            bit_pos = total_bits
            return 0
        b0 = bit_pos >> 3
        sh = bit_pos & 7
        nb = ((sh + w + 7) >> 3)
        val = int.from_bytes(data[b0:min(n_bytes, b0 + nb)], "little") >> sh
        bit_pos += w
        return val & ((1 << w) - 1)

    def read_vbr(w: int) -> int:
        if w <= 1:
            return read_fixed(w)
        mask, shift, acc = (1 << (w - 1)) - 1, 0, 0
        while bit_pos < total_bits:
            piece = read_fixed(w)
            acc |= (piece & mask) << shift
            if not (piece & (1 << (w - 1))):
                return acc
            shift += w - 1
        return acc

    def align32() -> None:
        nonlocal bit_pos
        bit_pos = min(total_bits, (bit_pos + 31) & ~31)

    def read_abbrev_op():
        if read_fixed(1):
            return ("lit", read_vbr(8))
        enc = read_fixed(3)
        if enc in (1, 2):
            return ("fix" if enc == 1 else "vbr", read_vbr(5))
        if enc == 3:
            return ("arr", None)
        if enc == 4:
            return ("ch6", 0)
        return ("blb", 0)

    def skip_op(op) -> None:
        nonlocal bit_pos
        kind, arg = op
        if kind == "fix":
            bit_pos = min(total_bits, bit_pos + int(arg))
        elif kind == "vbr":
            read_vbr(int(arg))
        elif kind == "ch6":
            bit_pos = min(total_bits, bit_pos + 6)
        elif kind == "arr":
            cnt = read_vbr(6)
            for _ in range(cnt):
                skip_op(arg)
        elif kind == "blb":
            cnt = read_vbr(6)
            align32()
            bit_pos = min(total_bits, bit_pos + ((cnt + 3) & ~3) * 8)

    def emit_to(b_end: int, par: int, tag: int) -> int:
        nonlocal cur_byte
        b_end = min(n_bytes, max(cur_byte, b_end))
        if b_end > cur_byte:
            idx = len(spans)
            spans.append((cur_byte, b_end, par, tag))
            cur_byte = b_end
            return idx
        return par

    blockinfo: dict[int, list[tuple]] = {}
    stack: list[tuple[int, int, int, list[tuple], int]] = []
    abbrev_len, cur_par, cur_bid, cur_end = 2, root_par, -1, total_bits
    abbrevs: list[tuple] = []
    binfo_target = -1

    while bit_pos < total_bits:
        if bit_pos >= cur_end and stack:
            bit_pos = cur_end
            emit_to(bit_pos >> 3, cur_par, 0x4B4C4245)
            abbrev_len, cur_par, cur_bid, abbrevs, cur_end = stack.pop()
            continue
        code = read_fixed(abbrev_len)
        if code == 0:  # END_BLOCK
            align32()
            if stack:
                if bit_pos < cur_end:
                    bit_pos = cur_end
                emit_to(bit_pos >> 3, cur_par, 0x4B4C4245)
                abbrev_len, cur_par, cur_bid, abbrevs, cur_end = stack.pop()
            else:
                emit_to(bit_pos >> 3, cur_par, 0x444E4542)
                break
        elif code == 1:  # ENTER_SUBBLOCK
            bid = read_vbr(8)
            new_al = read_vbr(4)
            align32()
            bwords = read_fixed(32)
            sub_end = min(total_bits, bit_pos + bwords * 32)
            tag = 0x304B4C42 + ((bid & 0xFF) << 24)
            hdr_idx = emit_to(bit_pos >> 3, cur_par, tag)
            stack.append((abbrev_len, cur_par, cur_bid, abbrevs, cur_end))
            abbrev_len, cur_par, cur_bid, cur_end = new_al, hdr_idx, bid, sub_end
            abbrevs = list(blockinfo.get(bid, ()))
            if bid == 0:
                binfo_target = -1
        elif code == 2:  # DEFINE_ABBREV
            n_ops = read_vbr(5)
            raw_ops = [read_abbrev_op() for _ in range(n_ops)]
            parsed_ops = []
            k = 0
            while k < len(raw_ops):
                if raw_ops[k][0] == "arr" and k + 1 < len(raw_ops):
                    parsed_ops.append(("arr", raw_ops[k + 1]))
                    k += 2
                else:
                    parsed_ops.append(raw_ops[k])
                    k += 1
            ab_t = tuple(parsed_ops)
            if cur_bid == 0 and binfo_target >= 0:
                blockinfo.setdefault(binfo_target, []).append(ab_t)
            else:
                abbrevs.append(ab_t)
        elif code == 3:  # UNABBREV_RECORD
            rcode = read_vbr(6)
            n_ops = read_vbr(6)
            vals = [read_vbr(6) for _ in range(n_ops)]
            if cur_bid == 0 and rcode == 1 and vals:
                binfo_target = vals[0]
            if cur_bid in (8, 12, 17, 15) and ((bit_pos >> 3) - cur_byte) >= 64:
                emit_to(bit_pos >> 3, cur_par, 0x43455255)
        else:
            a_idx = code - 4
            if 0 <= a_idx < len(abbrevs):
                for op in abbrevs[a_idx]:
                    skip_op(op)
                if cur_bid in (8, 12, 17, 15) and ((bit_pos >> 3) - cur_byte) >= 64:
                    emit_to(bit_pos >> 3, cur_par, 0x41434552)
            elif stack:
                bit_pos = cur_end
            else:
                break
    if cur_byte < n_bytes:
        spans.append((cur_byte, n_bytes, cur_par if cur_par != 0xFFFF else root_par, 0x4C494154))
    return spans


class BeamNamespace:
    """Plan-9 open-domain octet namespace (`ns.read(path)`) over configured muxed CCA3 closures."""

    def __init__(self, loader: LiveCorpusLoader, mux_config: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG):
        self.loader = loader
        self.mux_config = mux_config
        self._cache: dict[str, tuple[str, bytes, bytes, object]] = {}

    @classmethod
    def from_toml(cls, path: str | Path, mux_config: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG) -> "BeamNamespace":
        return cls(LiveCorpusLoader.from_toml(path, vocab_dir=None), mux_config=mux_config)

    def _load(self, rec):
        iid = rec.item_id
        if iid not in self._cache:
            raw = rec.read_bytes()
            if len(raw) >= 4 and raw[:4] in (b"BC\xc0\xde", b"\xde\xc0\x17\x0b"):
                spans = strip_llvm_bitcode_spans(raw)
                wire = tokenize_spans(raw, spans)
                fmt = "llvm-bc"
            else:
                wire, fmt = mux_reencode_octets(raw, rec.name, self.mux_config)
            self._cache[iid] = (fmt, raw, wire, detokenize(wire))
        return self._cache[iid]

    @staticmethod
    def _beams(forest) -> dict[str, tuple[str, list[int]]]:
        n_enc = len(forest.enclosures)
        if n_enc <= 1:
            return {"full": ("full closure", [1] * max(1, n_enc))}
        raw_masks = {
            "header_only": ("root/coarsest closure only", [1 if i <= 1 else 0 for i in range(n_enc)]),
            "prefix_25": ("first 25% causal closures", [1 if i < max(2, (n_enc + 3) // 4) else 0 for i in range(n_enc)]),
            "prefix_50": ("first 50% causal closures", [1 if i < max(2, (n_enc + 1) // 2) else 0 for i in range(n_enc)]),
            "full": ("full closure", [1] * n_enc),
        }
        return {name: (lbl, list(close_ancestors(forest, m))) for name, (lbl, m) in raw_masks.items()}

    @staticmethod
    def _decode_beam_payload(fmt: str, wb: bytes, raw_len: int) -> bytes:
        fb = detokenize(wb)
        if fmt in ("llvm-bc", "text", "binary"):
            return fb.restore_bytes(0, limit=raw_len)
        if not fb.enclosures:
            return b""
        dec = decode_mux_reencoded_wire(wb)
        if isinstance(dec, (bytes, bytearray)):
            return bytes(dec)[:raw_len]
        if isinstance(dec, tuple):
            return b"".join(tensor_bytes(x) for x in dec if hasattr(x, "numel"))
        if hasattr(dec, "frames_bgra"):
            return tensor_bytes(dec.frames_bgra)
        if isinstance(dec, dict):
            parts = []
            for k in ("vgph", "avm1", "avm2", "frames"):
                v = dec.get(k)
                if isinstance(v, (bytes, bytearray)):
                    parts.append(bytes(v))
                elif hasattr(v, "numel"):
                    parts.append(tensor_bytes(v))
            for item in dec.get("rasters", ()):
                parts.append(tensor_bytes(item[1]))
            for item in dec.get("sounds", ()):
                parts.append(tensor_bytes(item[1]))
            return b"".join(parts)
        if hasattr(dec, "numel"):
            return tensor_bytes(dec)
        return wb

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
        fmt, raw, wire, forest = self._load(rec)
        n_enc = len(forest.enclosures)
        if parts[2:4] == ["beam", "custom"]:
            ks = {int(x) for x in qs.get("keep", [""])[0].split(",") if x.strip().isdigit()}
            m = [1 if (i == 0 or (i - 1) in ks) else 0 for i in range(n_enc)]
            beams = {"custom": ("custom", list(close_ancestors(forest, m)))}
        else:
            beams = self._beams(forest)
        match parts[2:]:
            case ["info.json"]:
                bmeta = []
                for name, (lbl, mask) in beams.items():
                    wb = beam(forest, mask)
                    bmeta.append({"name": name, "label": lbl, "kept": max(0, sum(mask) - 1), "total": max(0, n_enc - 1),
                                  "wire_bytes": len(wb), "pct": round(100.0 * len(wb) / len(wire), 2) if wire else 0.0})
                return OctetResponse(canonical_json_dumps({"item_id": iid, "name": rec.name, "format": fmt,
                                                           "raw_bytes": len(raw), "wire_bytes": len(wire),
                                                           "closures": max(0, n_enc - 1), "beams": bmeta}).encode(), "application/json")
            case ["wire"]:
                return OctetResponse(wire, "application/octet-stream")
            case ["beam", policy, target] if policy in beams and target in ("raw", "wire"):
                wb = beam(forest, beams[policy][1])
                if target == "wire":
                    return OctetResponse(wb, "application/octet-stream")
                out_b = self._decode_beam_payload(fmt, wb, len(raw))
                out_mime = rec.mime if fmt in ("llvm-bc", "text", "binary") else "application/octet-stream"
                return OctetResponse(out_b, out_mime)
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
    h.textContent=`${info.name} · ${info.format} · ${info.closures} closures · ${info.wire_bytes.toLocaleString()} B`;b.innerHTML='';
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
