"""Pure deterministic byte & media codecs lowering octets <-> DeclaredClosure (zero curriculum or corpus I/O)."""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import NamedTuple
import zlib

import torch

from ..audio_opus_donor import transcode_opus_perceptual_reference_pcm
from ..ccctok import ByteRoot, DeclaredClosure, FieldRoot, decode_closure, encode_closure, tokenize, window_ola_analysis
from ..finite_schedule import cola_window_synthesize

REPO_ROOT = Path(__file__).resolve().parents[3]


def fourcc(tag: str) -> int:
    b = tag.encode("ascii")
    if len(b) != 4:
        raise ValueError(f"fourcc must be 4 ASCII bytes, got {tag!r}")
    return int.from_bytes(b, "little")


FOURCC_TEXT = fourcc("TEXT")
FOURCC_BYTE = fourcc("BYTE")


def fits_top_haar_sram(w: int, h: int = 1, *, s_rank: int = 2) -> bool:
    """Exact closed-form bound for `nd_haar_fold` `is_top` 32 KiB (`8,192` i32) threadgroup SRAM (`0 / 5460 / 7100`)."""
    tw = ((int(w) + 31) >> 5) if s_rank == 2 else ((int(w) + 1023) >> 10)
    th = ((int(h) + 31) >> 5) if s_rank == 2 else 1
    return tw > 0 and th > 0 and (tw * th <= 5460) and (((tw + 1) >> 1) * ((th + 1) >> 1) <= 1640)

_TAG_DELIMS = (b"</", b" />", b"/>", b'="', b'">')
_READING_TAG_RE = re.compile(rb"<(?:br /|/?span(?: [^<>]*)?|/?a(?: [^<>]*)?|img [^<>]*)>")


def strip_homestuck_reading_view(raw: bytes) -> bytes:
    u = _READING_TAG_RE.sub(b"", raw.replace(b"<br />", b"\n"))
    for ent, lit in ((b"&lt;", b"<"), (b"&gt;", b">"), (b"&quot;", b'"'), (b"&amp;", b"&")):
        u = u.replace(ent, lit)
    return u


def _scan_markup_tag(x: bytes | bytearray, i: int, mode: str) -> tuple[int, int, int, bool, bool]:
    n = len(x)
    if i >= n or x[i] != 60:
        return 0, 0, 0, False, False
    a = i; i += 1; end = i < n and x[i] == 47; i += int(end); nm0 = i
    if i == n or not ((65 <= x[i] <= 90) or (97 <= x[i] <= 122)):
        return 0, 0, 0, False, False
    while i < n and ((65 <= x[i] <= 90) or (97 <= x[i] <= 122) or (48 <= x[i] <= 57) or x[i] in (58, 95, 45, 46)):
        i += 1
    nm_l = i - nm0
    if i == n or (x[i] != 62 and (end or (x[i] not in (32, 10, 9, 13) and x[i] != 47))):
        return 0, 0, 0, False, False
    q = 0
    while i < n:
        c = x[i]
        if c == 60 or c >= 0xFA:
            break
        if q:
            if c == q:
                q = 0
        elif c in (39, 34):
            q = c
        elif c == 62:
            emp = x[i - 1] == 47; st = i + 1; sz = st - a
            if mode == "label" and not end and not emp and st < n and ((65 <= x[st] <= 90) or (97 <= x[st] <= 122)):
                j = st + 1
                while j < n and j - st < 32 and ((65 <= x[j] <= 90) or (97 <= x[j] <= 122) or (48 <= x[j] <= 57) or x[j] in (95, 32)):
                    j += 1
                if j < n and x[j] == 58:
                    sz += j + 1 - st
            return a, sz, nm_l, end, emp
        i += 1
    return 0, 0, 0, False, False


def encode_homestuck_markup(src: bytes, mode: str) -> bytes:
    if mode == "literal":
        return src
    if mode == "reading":
        return strip_homestuck_reading_view(src)
    out, cache, active, i, n = bytearray(), [(0, 0)] * 4, [], 0, len(src)
    is_rec = mode in ("recent", "nested", "delta", "label"); is_dlt = mode in ("delta", "label")
    while i < n:
        c = src[i]
        if mode == "delimiters" and c in (60, 32, 47, 61, 34):
            hit = next((r for r, p in enumerate(_TAG_DELIMS) if src.startswith(p, i)), -1)
            if hit >= 0:
                out.append(0xFA + hit); i += len(_TAG_DELIMS[hit]); continue
        elif is_rec and c == 60:
            t_st, t_sz, t_nm, t_end, t_emp = _scan_markup_tag(src, i, mode)
            if t_sz:
                if t_end:
                    if active and src[t_st + 2:t_st + 2 + t_nm] == src[active[-1][0] + 1:active[-1][0] + 1 + active[-1][2]]:
                        out.append(0xFE); active.pop()
                    else:
                        out.extend(src[t_st:t_st + t_sz])
                else:
                    nxt = src[t_st:t_st + t_sz]; r, b_sl, b_l, b_r, b_m = 0, 0, 0, 0, 0
                    while r < 4 and cache[r][1]:
                        old = src[cache[r][0]:cache[r][0] + cache[r][1]]
                        if old == nxt:
                            break
                        if is_dlt:
                            la = lb = 0; kl = min(len(old), len(nxt))
                            while la < kl and old[la] == nxt[la]:
                                la += 1
                            while la + lb < kl and old[len(old) - 1 - lb] == nxt[len(nxt) - 1 - lb]:
                                lb += 1
                            dm = len(nxt) - la - lb
                            if max(la, lb, dm) <= 121 and la + lb > max(5, b_l + b_r):
                                b_sl, b_l, b_r, b_m = r, la, lb, dm
                        r += 1
                    if r < 4 and cache[r][1]:
                        out.append(0xFA + r)
                    elif b_l + b_r:
                        out.extend((0xFF, 1 + b_sl, 128 + b_l, 128 + b_r, 128 + b_m)); out.extend(nxt[b_l:b_l + b_m])
                    else:
                        out.extend(nxt)
                    pr = min(3, r)
                    for k in range(pr, 0, -1):
                        cache[k] = cache[k - 1]
                    cache[0] = (t_st, t_sz)
                    if not t_emp:
                        if mode == "recent":
                            active.clear()
                        active.append((t_st, t_sz, t_nm))
                i += t_sz; continue
        if c >= 0xFA:
            out.append(0xFF)
        out.append(c); i += 1
    return bytes(out)


def decode_homestuck_markup(src: bytes, mode: str) -> bytes:
    if mode in ("literal", "reading"):
        return src
    out, cache, active, i, n = bytearray(), [(0, 0, 0, False)] * 4, [], 0, len(src)
    is_dlt = mode in ("delta", "label")
    while i < n:
        c = src[i]; i += 1
        if c == 0xFF and i < n and src[i] >= 0xFA:
            out.append(src[i]); i += 1; continue
        if mode == "delimiters":
            out.extend(_TAG_DELIMS[c - 0xFA] if 0xFA <= c <= 0xFE else (c,)); continue
        pos, t_sz, t_nm, t_emp, rank = len(out), 0, 0, False, 3
        if c == 60:
            _, t_sz, t_nm, t_end, t_emp = _scan_markup_tag(src, i - 1, mode)
            if t_sz:
                out.extend(src[i - 1:i - 1 + t_sz]); i += t_sz - 1
                if t_end:
                    continue
        elif 0xFA <= c < 0xFE and cache[c - 0xFA][1]:
            rank = c - 0xFA; c_st, t_sz, t_nm, t_emp = cache[rank]
            out.extend(out[c_st:c_st + t_sz])
        elif c == 0xFE and active:
            a_st, _, a_nm = active.pop(); out.extend(b"</"); out.extend(out[a_st + 1:a_st + 1 + a_nm]); out.append(62); continue
        elif is_dlt and c == 0xFF and i + 4 <= n and 1 <= src[i] <= 4 and cache[src[i] - 1][1]:
            f_st, f_sz, _, _ = cache[src[i] - 1]; la, lb, dm = src[i + 1] - 128, src[i + 2] - 128, src[i + 3] - 128
            if 0 <= min(la, lb, dm) and max(la, lb, dm) <= 121 and la + lb <= f_sz and dm <= n - i - 4:
                out.extend(out[f_st:f_st + la]); out.extend(src[i + 4:i + 4 + dm]); out.extend(out[f_st + f_sz - lb:f_st + f_sz])
                _, s_sz, t_nm, s_end, t_emp = _scan_markup_tag(out, pos, mode)
                if s_sz == la + lb + dm and not s_end:
                    t_sz = s_sz; i += 4 + dm
                else:
                    del out[pos:]
        if t_sz:
            for k in range(rank, 0, -1):
                cache[k] = cache[k - 1]
            cache[0] = (pos, t_sz, t_nm, t_emp)
            if not t_emp:
                if mode == "recent":
                    active.clear()
                active.append((pos, t_sz, t_nm))
        else:
            out.append(c)
    return bytes(out)


class MuxReencodeConfig(NamedTuple):
    """Explicit parameterized demux, perceptual reference stream-reencoding, and remux policy."""
    audio_opus_bitrate_bps: int = 24000
    audio_sample_rate: int = 24000
    audio_channels: int = 1
    audio_window: int = 32
    audio_arrival_windows: int = 256
    audio_chirp_rate_idx: int = 1
    audio_quant_shift: int = 5
    audio_deadzone: int = 3
    motion_fps: int = 12
    motion_max_dim: int = 320
    motion_arrival_window: int = 16
    motion_chirp_rate_idx: int = 1
    motion_quant_shift: int = 1
    motion_deadzone: int = 2
    motion_chunk_frames: int = 64
    image_quant_shift: int = 0
    timeseries_window: int = 32
    timeseries_arrival_windows: int = 128
    timeseries_chirp_rate_idx: int = 1
    streaming_regime: str = "balanced"
    ffmpeg_bin: str = "ffmpeg"


DEFAULT_MUX_REENCODE_CONFIG = MuxReencodeConfig()
HIGHSTREAMING_MUX_CONFIG = MuxReencodeConfig(audio_arrival_windows=8, motion_arrival_window=4, timeseries_arrival_windows=8, streaming_regime="highstreaminguinely")
LOWSTREAMING_MUX_CONFIG = MuxReencodeConfig(audio_arrival_windows=1024, motion_arrival_window=32, timeseries_arrival_windows=512, streaming_regime="lowstreaminguinely")

_RASTER_EXTS = frozenset({"png", "jpg", "jpeg", "webp", "bmp", "ico", "dds", "tif", "tiff", "tga"})
_AUDIO_EXTS = frozenset({"wav", "mp3", "ogg", "oga", "m4a", "flac", "aac", "opus", "mpga", "wma", "aif", "aiff"})
_VIDEO_EXTS = frozenset({"mp4", "webm", "flv", "mov", "wmv", "avi", "mkv", "mpg", "mpeg", "m4v", "ogv"})
_TEXT_EXTS = frozenset({"html", "htm", "txt", "md", "js", "css", "json", "xml", "lua", "py", "yaml", "yml", "ini", "sh", "gexf", "svg", "rtf", "aspx", "config", "log", "info", "gitignore"})


def classify_stream_kind(head: bytes, ext: str, base: str = "") -> str:
    n = len(head)
    if n >= 6 and head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if n >= 12 and head[:3] in (b"FWS", b"CWS", b"ZWS") and 1 <= head[3] <= 50:
        return "swf"
    if n >= 8 and head[:8] == b"\x89PNG\r\n\x1a\n":
        return "video" if b"acTL" in head[:256] else "raster"
    if n >= 3 and head[:3] == b"\xff\xd8\xff":
        return "raster"
    if n >= 12 and head[:4] == b"RIFF":
        tag4 = head[8:12]
        if tag4 == b"WEBP":
            return "video" if b"ANIM" in head[:128] else "raster"
        if tag4 == b"WAVE":
            return "audio"
        if tag4 == b"AVI ":
            return "video"
    if n >= 4 and (head[:4] == b"DDS " or head[:4] == b"\x00\x00\x01\x00" or (head[:2] == b"BM" and ext == "bmp")):
        return "raster"
    if n >= 4 and (head[:4] in (b"fLaC", b"OggS") or head[:3] == b"ID3" or (n >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0 and ext in _AUDIO_EXTS)):
        if head[:4] == b"OggS" and (b"theora" in head[:256] or ext == "ogv"):
            return "video"
        return "audio"
    if n >= 12 and head[4:8] == b"ftyp":
        return "audio" if head[8:12] in (b"M4A ", b"M4B ") or ext == "m4a" else "video"
    if n >= 4 and (head[:4] == b"\x1a\x45\xdf\xa3" or head[:4] == b"FLV\x01" or head[:4] == b"\x30\x26\xb2\x75"):
        return "video"
    if ext == "swf":
        return "swf"
    if ext in _AUDIO_EXTS:
        return "audio"
    if ext in _VIDEO_EXTS:
        return "video"
    if ext in _RASTER_EXTS:
        return "raster"
    if ext in ("csv", "tsv"):
        return "table"
    if ext in _TEXT_EXTS or base in ("text", "text2") or head.lstrip()[:14].upper() == b"<!DOCTYPE HTML":
        return "text"
    return "binary"


def opus_reference_transcode_pcm(
    raw_or_path: bytes | Path, ext: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, max_duration_s: float = 0.0, seek_s: float = 0.0,
) -> tuple[torch.Tensor, int] | None:
    """Transcode audio through perceptual libopus (>95% compression reference) and decode to reference int16 PCM."""
    return transcode_opus_perceptual_reference_pcm(
        raw_or_path, executable=cfg.ffmpeg_bin, sample_rate=cfg.audio_sample_rate,
        channel_count=cfg.audio_channels, bitrate_bps=cfg.audio_opus_bitrate_bps,
        ext=ext, seek_s=seek_s, max_duration_s=max_duration_s,
    )


def pcm_to_chirplet_roots(
    pcm: torch.Tensor, cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, requires: tuple[int, ...] = (), tag4: bytes = b"AUD0", meta_prefix: bytes = b"",
) -> tuple[tuple[FieldRoot, ...], tuple[int, ...], int]:
    """Frame continuous PCM into pure-data (T=1, R=1) COLA chirplet FieldRoots (zero wire bytes emitted)."""
    x = pcm.to(torch.int16)
    if x.ndim == 1:
        x = x.unsqueeze(-1)
    n_tot, m_win = int(x.shape[0]), max(4, min(32, int(cfg.audio_window) & ~1))
    b_win = max(1, int(cfg.audio_arrival_windows))
    seg_cap = min(524_288, 512 * b_win * max(1, m_win >> 1))
    sr = max(1, min(65535, int(cfg.audio_sample_rate)))
    roots, seg_lens = [], []
    for s0 in range(0, max(1, n_tot), seg_cap):
        chunk = x[s0:min(n_tot, s0 + seg_cap)]
        field, n_orig = window_ola_analysis(chunk, window=m_win, arrival_windows=b_win)
        roots.append(FieldRoot(
            tag4, field, meta_prefix + struct.pack("<I", n_orig), 1, (1, sr), m_win,
            int(cfg.audio_quant_shift), int(cfg.audio_deadzone), False,
            True, int(cfg.audio_chirp_rate_idx), True, requires,
        ))
        seg_lens.append(n_orig)
    return tuple(roots), tuple(seg_lens), seg_cap


def audio_chirplet_closure(
    raw_or_path: bytes | Path, ext: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, release_fraction: float = -1.0,
) -> tuple[DeclaredClosure, int, int] | None:
    """Declare a multi-segment perceptual >95%-Opus (T=1, R=1) COLA chirplet closure (AUD1)."""
    tr = opus_reference_transcode_pcm(raw_or_path, ext, cfg)
    if tr is None:
        return None
    pcm, opus_len = tr
    n_samp, n_ch = int(pcm.shape[0]), int(pcm.shape[1])
    m_win = max(4, min(32, int(cfg.audio_window) & ~1))
    roots, _, seg_cap = pcm_to_chirplet_roots(pcm, cfg)
    meta = struct.pack("<IIIHH", n_samp, seg_cap, int(cfg.audio_sample_rate), n_ch, m_win)
    return DeclaredClosure(b"AUD1", meta, roots, float(release_fraction)), opus_len, n_samp


def encode_audio_chirplet_wire(
    raw_or_path: bytes | Path, ext: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, release_fraction: float = -1.0, eng=None,
) -> tuple[bytes, int, int] | None:
    res = audio_chirplet_closure(raw_or_path, ext, cfg, release_fraction=release_fraction)
    if res is None:
        return None
    cl, opus_len, n_samp = res
    from .fused_views import encode_closures_fused
    return encode_closures_fused([cl], eng=eng)[0][0], opus_len, n_samp


def restore_audio_chirplet_wire(
    wire: bytes, *, orig_samples: int = 0, window: int = 32, through: int = (1 << 64) - 1,
) -> torch.Tensor:
    """Synthesize continuous full-duration PCM from any byte prefix `through` of an AUD1/CC01 closure."""
    dc = decode_closure(wire, through=through)
    if not dc.field_roots:
        return torch.zeros((max(0, orig_samples), 1), dtype=torch.int16)
    n_tot, seg_cap, m_win = orig_samples, 524_288, max(4, min(32, int(window) & ~1))
    if dc.kind4 == b"AUD1" and len(dc.meta) >= 20:
        n_hdr, seg_cap, _, _, m_win = struct.unpack_from("<IIIHH", dc.meta, 0)
        n_tot = orig_samples or n_hdr
    parts = []
    for fr in dc.field_roots:
        seg_n = struct.unpack_from("<I", fr.meta, 0)[0] if len(fr.meta) >= 4 else (min(seg_cap, max(0, n_tot - sum(int(p.shape[0]) for p in parts))) if n_tot else 0)
        parts.append(cola_window_synthesize(fr.frames, orig_samples=seg_n, window=m_win))
    cat = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
    return cat[:n_tot] if (n_tot and int(cat.shape[0]) > n_tot) else cat


def decode_nd_media_field(raw: bytes, ext: str, cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG) -> FieldRoot | None:
    kind = classify_stream_kind(raw[:256], ext)
    if kind == "raster" and len(raw) >= 16:
        img = None
        if ext in ("png", "jpg", "jpeg") or raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:3] == b"\xff\xd8\xff":
            try:
                from torchvision.io import decode_image
                t = decode_image(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                if t.ndim == 3 and int(t.shape[0]) in (1, 2, 3, 4):
                    img = t
            except Exception:
                img = None
        if img is None:
            try:
                from PIL import Image
                im = Image.open(io.BytesIO(raw))
                im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "PA") else "RGB")
                c_p = 4 if im.mode == "RGBA" else 3
                img = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(im.height, im.width, c_p).permute(2, 0, 1).clone()
            except Exception:
                img = None
        if img is None:
            try:
                pr = subprocess.run(
                    [cfg.ffmpeg_bin, "-nostdin", "-loglevel", "error", "-threads", "1", "-i", "pipe:0",
                     "-vframes", "1", "-vf", "scale='min(2048,iw)':'min(2048,ih)'", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                    input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, check=False,
                )
            except OSError:
                pr = None
            if pr is not None and pr.returncode == 0 and pr.stdout:
                try:
                    from torchvision.io import decode_image
                    t = decode_image(torch.frombuffer(bytearray(pr.stdout), dtype=torch.uint8))
                    if t.ndim == 3 and int(t.shape[0]) in (1, 2, 3, 4):
                        img = t
                except Exception:
                    img = None
        if img is None:
            return None
        c, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
        if h <= 0 or w <= 0:
            return None
        while not fits_top_haar_sram(w, h) or (3 * h * w * c) // 4 > 16_000_000:
            sc = min(0.85, math.sqrt(8_000_000.0 / float(max(1, h * w))))
            nh, nw = max(1, min(h - (1 if h > 1 else 0), int(h * sc))), max(1, min(w - (1 if w > 1 else 0), int(w * sc)))
            img = torch.nn.functional.interpolate(img.unsqueeze(0).to(torch.float32), size=(nh, nw), mode="bilinear", align_corners=False).round().clamp(0, 255).to(torch.uint8).squeeze(0)
            c, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
        return FieldRoot(b"IMG0", img.permute(1, 2, 0).unsqueeze(0), b"", 2, (1, 1), 1, int(cfg.image_quant_shift), 0, c >= 3, False, 0, False)
    if kind == "audio":
        tr = opus_reference_transcode_pcm(raw, ext, cfg)
        if tr is None:
            return None
        roots, _, _ = pcm_to_chirplet_roots(tr[0], cfg)
        return roots[0] if len(roots) == 1 else None
    return None


def video_mux_closure(
    raw_or_path: bytes | Path, ext: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, release_fraction: float = -1.0,
) -> tuple[DeclaredClosure, int, int] | None:
    """Demux multi-track video into pure-data (T=1,R=3) Motion + >95%-Opus (T=1,R=1) Audio FieldRoots -> MUX1 closure."""
    fps, mdim, c_frames = max(1, int(cfg.motion_fps)), max(32, int(cfg.motion_max_dim) & ~1), max(4, int(cfg.motion_chunk_frames))
    tmp_p: Path | None = None
    try:
        if isinstance(raw_or_path, Path):
            in_path = raw_or_path
        else:
            if not raw_or_path:
                return None
            tf = tempfile.NamedTemporaryFile(suffix=f".{ext or 'mp4'}", delete=False)
            tf.write(raw_or_path); tf.close(); tmp_p = in_path = Path(tf.name)
        probe = subprocess.run(
            [cfg.ffmpeg_bin.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(in_path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=15, check=False,
        )
        w0, h0 = 320, 240
        if probe.returncode == 0 and "x" in probe.stdout:
            pts = probe.stdout.strip().splitlines()[0].split("x")
            if len(pts) >= 2 and pts[0].isdigit() and pts[1].isdigit():
                pw, ph = int(pts[0]), int(pts[1])
                if pw > 0 and ph > 0:
                    sc = min(1.0, float(mdim) / float(max(pw, ph)))
                    w0, h0 = max(2, int(round(pw * sc)) & ~1), max(2, int(round(ph * sc)) & ~1)
        aud_tr = opus_reference_transcode_pcm(in_path, ext, cfg)
        aud_pcm, opus_b = (aud_tr[0], aud_tr[1]) if aud_tr is not None else (None, 0)
        sr, m_win = int(cfg.audio_sample_rate), max(4, min(32, int(cfg.audio_window) & ~1))
        samp_per_chunk = int(round((c_frames / float(fps)) * sr))
        vproc = subprocess.Popen(
            [cfg.ffmpeg_bin, "-nostdin", "-loglevel", "error", "-threads", "2", "-i", str(in_path),
             "-an", "-sn", "-vf", f"fps={fps},scale={w0}:{h0}:flags=bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        fbytes = w0 * h0 * 3; chunk_bytes = c_frames * fbytes
        roots: list[FieldRoot] = []
        tot_frames, a_pos, idx_i = 0, 0, 0
        try:
            while True:
                buf = bytearray()
                while len(buf) < chunk_bytes:
                    part = vproc.stdout.read(chunk_bytes - len(buf)) if vproc.stdout else b""
                    if not part:
                        break
                    buf.extend(part)
                nf = len(buf) // fbytes
                if nf == 0:
                    break
                fr_t = torch.frombuffer(memoryview(buf)[:nf * fbytes], dtype=torch.uint8).clone().reshape(nf, h0, w0, 3)
                roots.append(FieldRoot(b"VID0", fr_t, struct.pack("<I", idx_i), 2, (1, fps), min(nf, max(2, min(32, int(cfg.motion_arrival_window)))), int(cfg.motion_quant_shift), int(cfg.motion_deadzone), True, nf > 1, int(cfg.motion_chirp_rate_idx), False))
                if aud_pcm is not None and a_pos < int(aud_pcm.shape[0]):
                    take = int(aud_pcm.shape[0]) - a_pos if nf < c_frames else min(int(aud_pcm.shape[0]) - a_pos, samp_per_chunk)
                    if take > 0:
                        a_rts, _, _ = pcm_to_chirplet_roots(aud_pcm[a_pos:a_pos + take], cfg, tag4=b"AUD0")
                        roots.extend(a_rts); a_pos += take
                tot_frames += nf; idx_i += 1
                if nf < c_frames:
                    break
        finally:
            if vproc.stdout:
                vproc.stdout.close()
            vproc.wait(timeout=15)
        if not roots and aud_pcm is None:
            return None
        if aud_pcm is not None and a_pos < int(aud_pcm.shape[0]):
            tail_rts, _, _ = pcm_to_chirplet_roots(aud_pcm[a_pos:], cfg, tag4=b"AUD0")
            roots.extend(tail_rts)
        aud_n = int(aud_pcm.shape[0]) if aud_pcm is not None else 0
        meta = struct.pack("<HHHHIIH", w0, h0, fps, sr // 100, tot_frames, aud_n, m_win)
        return DeclaredClosure(b"MUX1", meta, tuple(roots), float(release_fraction)), opus_b, tot_frames
    finally:
        if tmp_p is not None:
            try:
                tmp_p.unlink()
            except OSError:
                pass


def encode_video_mux_wire(
    raw_or_path: bytes | Path, ext: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, release_fraction: float = -1.0, eng=None,
) -> tuple[bytes, int, int] | None:
    res = video_mux_closure(raw_or_path, ext, cfg, release_fraction=release_fraction)
    if res is None:
        return None
    cl, opus_b, tot_frames = res
    from .fused_views import encode_closures_fused
    return encode_closures_fused([cl], eng=eng)[0][0], opus_b, tot_frames


def restore_video_mux_wire(
    wire: bytes, *, through: int = (1 << 64) - 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert any byte prefix `through` of a MUX1 video+audio closure to `(video_frames_u8, audio_pcm_i16)`."""
    dc = decode_closure(wire, through=through)
    w0, h0, aud_n, m_win = 0, 0, 0, 32
    if len(dc.meta) >= 18:
        w0, h0, _, _, _, aud_n, m_win = struct.unpack_from("<HHHHIIH", dc.meta, 0)
    elif len(dc.meta) >= 16:
        w0, h0, _, _, _, aud_n = struct.unpack_from("<HHHHII", dc.meta, 0)
    v_parts, a_parts = [], []
    for fr in dc.field_roots:
        if fr.tag4 == b"VID0":
            v_parts.append(fr.frames)
        elif fr.tag4 == b"AUD0":
            seg_n = struct.unpack_from("<I", fr.meta, 0)[0] if len(fr.meta) >= 4 else 0
            a_parts.append(cola_window_synthesize(fr.frames, orig_samples=seg_n, window=m_win))
    v_t = torch.cat(v_parts, dim=0) if v_parts else torch.empty((0, h0, w0, 3), dtype=torch.uint8)
    a_t = torch.cat(a_parts, dim=0) if a_parts else torch.zeros((max(0, aud_n), 1), dtype=torch.int16)
    return v_t, (a_t[:aud_n] if (aud_n and int(a_t.shape[0]) > aud_n) else a_t)


def _swf_clean_jpeg(data: bytes, jtables: bytes) -> bytes:
    b = data.replace(b"\xff\xd9\xff\xd8", b"")
    if jtables and not b.startswith(b"\xff\xd8"):
        b = jtables + b
    if jtables and b.startswith(b"\xff\xd8") and b"\xff\xdb" not in b[:256]:
        jt = jtables[2:] if jtables.startswith(b"\xff\xd8") else jtables
        jt = jt[:-2] if jt.endswith(b"\xff\xd9") else jt
        b = b"\xff\xd8" + jt + b[2:]
    return b


def _swf_lossless_bitmap(payload: bytes, tag_type: int) -> FieldRoot | None:
    if len(payload) < 8:
        return None
    cid, fmt, w, h = struct.unpack_from("<HBHH", payload, 0)
    if w == 0 or h == 0 or w > 4096 or h > 4096:
        return None
    off = 7 + (1 if fmt == 3 else 0)
    try:
        raw = zlib.decompress(payload[off:])
    except zlib.error:
        return None
    is_a = (tag_type == 36)
    if fmt == 3:
        ncol = payload[7] + 1; csz = 4 if is_a else 3
        if len(raw) < ncol * csz + h * ((w + 3) & ~3):
            return None
        pal = torch.frombuffer(bytearray(raw[:ncol * csz]), dtype=torch.uint8).reshape(ncol, csz)
        idx = torch.frombuffer(bytearray(raw[ncol * csz:ncol * csz + h * ((w + 3) & ~3)]), dtype=torch.uint8).reshape(h, (w + 3) & ~3)[:, :w].to(torch.int64).clamp_max(ncol - 1)
        img = pal[idx]
    elif fmt == 5:
        if len(raw) < w * h * 4:
            return None
        px = torch.frombuffer(bytearray(raw[:w * h * 4]), dtype=torch.uint8).reshape(h, w, 4)
        img = torch.stack((px[..., 1], px[..., 2], px[..., 3], px[..., 0]), dim=-1) if is_a else px[..., 1:4]
    else:
        return None
    while not fits_top_haar_sram(w, h):
        nh, nw = max(1, int(h * 0.85)), max(1, int(w * 0.85))
        img = torch.nn.functional.interpolate(img.permute(2, 0, 1).unsqueeze(0).to(torch.float32), size=(nh, nw), mode="bilinear", align_corners=False).round().clamp(0, 255).to(torch.uint8).squeeze(0).permute(1, 2, 0)
        h, w = int(img.shape[0]), int(img.shape[1])
    return FieldRoot(b"IMG0", img.unsqueeze(0), struct.pack("<H", cid), 2, (1, 1), 1, 0, 0, True, False, 0, False, (0,))


def _pcm_to_wav_bytes(pcm_raw: bytes, sr: int, nch: int, bits: int) -> bytes:
    ba = nch * (bits // 8)
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm_raw), b"WAVE", b"fmt ", 16, 1, nch, sr, sr * ba, ba, bits, b"data", len(pcm_raw)) + pcm_raw


def swf_mux_closure(
    swf_bytes: bytes, cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG, *, release_fraction: float = -1.0,
) -> tuple[DeclaredClosure, dict[str, int]] | None:
    """Demux FWS/CWS/ZWS SWF into stage-0 prerequisite VGPH/AVM ByteRoots + dependent (requires=(0,)) raster/sound FieldRoots."""
    if len(swf_bytes) < 12 or swf_bytes[:3] not in (b"FWS", b"CWS", b"ZWS"):
        return None
    sig, ver, ulen = swf_bytes[:3], swf_bytes[3], struct.unpack_from("<I", swf_bytes, 4)[0]
    try:
        if sig == b"FWS":
            body = swf_bytes[8:]
        elif sig == b"CWS":
            body = zlib.decompress(swf_bytes[8:])
        else:
            import lzma
            body = lzma.LZMADecompressor().decompress(swf_bytes[12:])
    except Exception:
        return None
    if len(body) < 9:
        return None
    nbits = body[0] >> 3; rbytes = (5 + 4 * nbits + 7) >> 3
    if len(body) < rbytes + 4:
        return None
    fps_q8, fcnt = struct.unpack_from("<HH", body, rbytes)
    pos, n = rbytes + 4, len(body)
    jtables = b""
    avm1_buf, avm2_buf, vgph_buf = bytearray(), bytearray(), bytearray(body[:pos])
    media_roots: list[FieldRoot] = []
    strm_chunks: list[bytes] = []; strm_fmt, strm_sr, strm_ch, strm_bits = -1, 22050, 1, 16
    n_rasters = n_sounds = n_avm = opus_tot = 0
    sr_tab = (5512, 11025, 22050, 44100)
    while pos + 2 <= n:
        th = struct.unpack_from("<H", body, pos)[0]; pos += 2
        tt, tl = th >> 6, th & 0x3F
        if tl == 0x3F:
            if pos + 4 > n:
                break
            tl = struct.unpack_from("<I", body, pos)[0]; pos += 4
        if pos + tl > n or tt == 0:
            break
        pay = body[pos:pos + tl]; t_raw = body[pos - (6 if (th & 0x3F) == 0x3F else 2):pos + tl]; pos += tl
        if tt == 8:
            jtables = pay
        elif tt in (6, 21, 35, 90) and len(pay) >= 6:
            cid = struct.unpack_from("<H", pay, 0)[0]
            jb = pay[2:]
            if tt in (35, 90) and len(pay) >= 6:
                ao = struct.unpack_from("<I", pay, 2)[0]
                jb = pay[6:6 + ao] if 0 < ao <= len(pay) - 6 else pay[6:]
            fr = decode_nd_media_field(_swf_clean_jpeg(jb, jtables if tt == 6 else b""), "jpg", cfg)
            if fr is not None:
                media_roots.append(fr._replace(tag4=b"IMG0", meta=struct.pack("<H", cid), requires=(0,))); n_rasters += 1
            else:
                vgph_buf.extend(t_raw)
        elif tt in (20, 36):
            fr = _swf_lossless_bitmap(pay, tt)
            if fr is not None:
                media_roots.append(fr); n_rasters += 1
            else:
                vgph_buf.extend(t_raw)
        elif tt == 14 and len(pay) > 7:
            sid, flg_s = struct.unpack_from("<HB", pay, 0)
            sfmt, ssr, s16, sster = flg_s >> 4, sr_tab[(flg_s >> 2) & 3], (16 if (flg_s & 2) else 8), (2 if (flg_s & 1) else 1)
            adata = pay[7:]
            raw_in, ext_s = ((adata[2:], "mp3") if (sfmt == 2 and len(adata) > 4) else ((_pcm_to_wav_bytes(adata, ssr, sster, s16), "wav") if sfmt in (0, 3) else (b"", "")))
            tr = opus_reference_transcode_pcm(raw_in, ext_s, cfg) if raw_in else None
            if tr is not None:
                opus_tot += tr[1]; n_sounds += 1
                rts, _, _ = pcm_to_chirplet_roots(tr[0], cfg, requires=(0,), tag4=b"AUD0", meta_prefix=struct.pack("<H", sid))
                media_roots.extend(rts)
            else:
                vgph_buf.extend(t_raw)
        elif tt in (18, 45) and len(pay) >= 4:
            flg_h = pay[1]; strm_fmt = flg_h >> 4; strm_sr = sr_tab[(flg_h >> 2) & 3]
            strm_bits = 16 if (flg_h & 2) else 8; strm_ch = 2 if (flg_h & 1) else 1
        elif tt == 19 and len(pay) > 4 and strm_fmt in (0, 2, 3):
            strm_chunks.append(pay[4:] if strm_fmt == 2 else pay)
        elif tt in (12, 59):
            avm1_buf.extend(t_raw); n_avm += 1
        elif tt in (72, 82):
            avm2_buf.extend(t_raw); n_avm += 1
        else:
            vgph_buf.extend(t_raw)
    if strm_chunks:
        joined = b"".join(strm_chunks)
        raw_in, ext_s = ((joined, "mp3") if strm_fmt == 2 else (_pcm_to_wav_bytes(joined, strm_sr, strm_ch, strm_bits), "wav"))
        tr = opus_reference_transcode_pcm(raw_in, ext_s, cfg)
        if tr is not None:
            opus_tot += tr[1]; n_sounds += 1
            rts, _, _ = pcm_to_chirplet_roots(tr[0], cfg, requires=(0,), tag4=b"AUD0", meta_prefix=struct.pack("<H", 0xFFFF))
            media_roots.extend(rts)
    prereq: list[ByteRoot] = [ByteRoot(b"VGPH", b"", bytes(vgph_buf))]
    if avm1_buf:
        prereq.append(ByteRoot(b"AVM1", b"", bytes(avm1_buf)))
    if avm2_buf:
        prereq.append(ByteRoot(b"AVM2", b"", bytes(avm2_buf)))
    from .swf_inspect import extract_swf_text_and_buttons
    swf_txt = extract_swf_text_and_buttons(swf_bytes)
    txt_bytes = b""
    if swf_txt is not None:
        lines = [*swf_txt.static_texts, *swf_txt.edit_texts, *swf_txt.avm_dialogue]
        if lines:
            txt_bytes = "\n".join(lines).encode("utf-8", errors="replace")
            prereq.append(ByteRoot(b"TEXT", b"SWFT", txt_bytes))
    meta = struct.pack("<BBHIHH", ver, sig[0], fps_q8, ulen, fcnt, len(media_roots))
    return DeclaredClosure(b"SWF1", meta, (*prereq, *media_roots), float(release_fraction)), {
        "rasters": n_rasters, "sounds": n_sounds, "avm": n_avm, "frames": fcnt,
        "opus_bytes": opus_tot, "text_bytes": len(txt_bytes),
    }


def demux_reencode_swf_wire(
    swf_bytes: bytes, cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG, *, eng=None,
) -> tuple[bytes, dict[str, int]] | None:
    res = swf_mux_closure(swf_bytes, cfg)
    if res is None:
        return None
    cl, stats = res
    from .fused_views import encode_closures_fused
    return encode_closures_fused([cl], eng=eng)[0][0], stats


def restore_swf_mux_wire(wire: bytes, *, through: int = (1 << 64) - 1) -> dict[str, object]:
    """Invert any byte prefix `through` of an SWF1 closure: prerequisite VGPH/AVM bytecode arrives at stage 0."""
    dc = decode_closure(wire, through=through)
    vgph = avm1 = avm2 = text_b = b""
    for br in dc.byte_roots:
        if br.tag4 == b"VGPH":
            vgph = br.payload
        elif br.tag4 == b"AVM1":
            avm1 = br.payload
        elif br.tag4 == b"AVM2":
            avm2 = br.payload
        elif br.tag4 == b"TEXT":
            text_b = br.payload
    rasters: list[tuple[int, torch.Tensor]] = []
    snd_groups: dict[int, list[torch.Tensor]] = {}
    for fr in dc.field_roots:
        if fr.tag4 == b"IMG0":
            cid = struct.unpack_from("<H", fr.meta, 0)[0] if len(fr.meta) >= 2 else 0
            rasters.append((cid, fr.frames))
        elif fr.tag4 == b"AUD0":
            sid = struct.unpack_from("<H", fr.meta, 0)[0] if len(fr.meta) >= 2 else 0
            seg_n = struct.unpack_from("<I", fr.meta, 2)[0] if len(fr.meta) >= 6 else 0
            snd_groups.setdefault(sid, []).append(cola_window_synthesize(fr.frames, orig_samples=seg_n, window=32))
    sounds = [(sid, torch.cat(ps, dim=0) if len(ps) > 1 else ps[0]) for sid, ps in snd_groups.items()]
    return {"vgph": vgph, "avm1": avm1, "avm2": avm2, "text": text_b.decode("utf-8", errors="replace"), "rasters": rasters, "sounds": sounds}


def timeseries_chirplet_closure(
    raw: bytes, ext: str = "csv", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG, *, release_fraction: float = -1.0,
) -> DeclaredClosure | None:
    """Encode an arbitrary-C-channel numeric CSV/TSV into ONE progressive C-channel (T=1, R=1) chirplet FieldRoot."""
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    delim = "\t" if ext == "tsv" or ("\t" in txt[:512] and "," not in txt[:512]) else ","
    rows: list[list[float]] = []
    n_cols = 0
    for row in csv.reader(io.StringIO(txt), delimiter=delim):
        if not row or all(not c.strip() for c in row):
            continue
        vals = []
        for c in row:
            s = c.strip()
            try:
                v = float(s)
                if math.isfinite(v):
                    vals.append(v)
            except ValueError:
                vals = []; break
        if not vals:
            if not rows:
                continue
            return None
        if n_cols == 0:
            n_cols = len(vals)
        elif len(vals) != n_cols:
            return None
        rows.append(vals)
        if len(rows) >= 262_144:
            break
    if len(rows) < 8 or n_cols == 0 or n_cols > 240:
        return None
    x = torch.tensor(rows, dtype=torch.float64)
    n_steps = int(x.shape[0])
    means = x.mean(dim=0)
    centered = x - means
    peaks = centered.abs().amax(dim=0)
    scales = torch.where(peaks > 1e-12, peaks / 16384.0, torch.ones_like(peaks))
    q_i16 = torch.round(centered / scales).clamp(-32767, 32767).to(torch.int16)
    m_win = min(max(4, min(32, int(cfg.timeseries_window) & ~1)), max(4, (n_steps // 2) & ~1))
    b_win = max(1, int(cfg.timeseries_arrival_windows))
    field, _ = window_ola_analysis(q_i16, window=m_win, arrival_windows=b_win)
    hdr = bytearray(struct.pack("<4sIHH", b"TSR1", n_steps, n_cols, m_win))
    for c_i in range(n_cols):
        hdr.extend(struct.pack("<dd", float(means[c_i].item()), float(scales[c_i].item())))
    fr = FieldRoot(b"TSR0", field, b"", 1, (1, 1), m_win, 0, 0, False, True, int(cfg.timeseries_chirp_rate_idx), True)
    return DeclaredClosure(b"TSR1", bytes(hdr), (fr,), float(release_fraction))


def encode_timeseries_chirplet_wire(
    raw: bytes, ext: str = "csv", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG, *, eng=None,
) -> bytes | None:
    cl = timeseries_chirplet_closure(raw, ext, cfg)
    if cl is None:
        return None
    from .fused_views import encode_closures_fused
    return encode_closures_fused([cl], eng=eng)[0][0]


def decode_timeseries_chirplet_wire(wire: bytes, *, through: int = (1 << 64) - 1) -> torch.Tensor:
    """Invert any byte prefix `through` of a TSR1 closure with all C channels active at every prefix cut."""
    dc = decode_closure(wire, through=through)
    if len(dc.meta) < 12 or dc.meta[:4] != b"TSR1":
        return torch.empty((0, 0), dtype=torch.float64)
    n_steps, n_cols, m_win = struct.unpack_from("<IHH", dc.meta, 4)
    if len(dc.meta) < 12 + n_cols * 16:
        return torch.empty((0, 0), dtype=torch.float64)
    means = torch.tensor([struct.unpack_from("<dd", dc.meta, 12 + c * 16)[0] for c in range(n_cols)], dtype=torch.float64)
    scales = torch.tensor([struct.unpack_from("<dd", dc.meta, 12 + c * 16)[1] for c in range(n_cols)], dtype=torch.float64)
    if not dc.field_roots:
        return means.unsqueeze(0).expand(n_steps, n_cols).clone()
    rec_q = cola_window_synthesize(dc.field_roots[0].frames, orig_samples=n_steps, window=m_win).to(torch.float64)
    if int(rec_q.shape[-1]) < n_cols:
        rec_q = torch.nn.functional.pad(rec_q, (0, n_cols - int(rec_q.shape[-1])))
    elif int(rec_q.shape[-1]) > n_cols:
        rec_q = rec_q[:, :n_cols]
    return rec_q * scales.unsqueeze(0) + means.unsqueeze(0)


def decode_mux_reencoded_wire(wire: bytes, *, through: int = (1 << 64) - 1):
    """Universal prefix-monotone inverse dispatching structurally over any muxed CCA3 closure."""
    dc = decode_closure(wire, through=through)
    match dc.kind4:
        case b"AUD1":
            return restore_audio_chirplet_wire(wire, through=through)
        case b"MUX1":
            return restore_video_mux_wire(wire, through=through)
        case b"SWF1":
            return restore_swf_mux_wire(wire, through=through)
        case b"CU01":
            from .computer_use import decode_cu01_rollout_closure
            return decode_cu01_rollout_closure(dc)
        case b"TSR1":
            return decode_timeseries_chirplet_wire(wire, through=through)
        case _ if dc.field_roots:
            return dc.field_roots[0].frames
        case _ if dc.byte_roots:
            return b"".join(br.payload for br in dc.byte_roots)
        case _:
            return b""


def mux_reencode_octets(
    raw: bytes, name: str = "", cfg: MuxReencodeConfig = DEFAULT_MUX_REENCODE_CONFIG,
    *, release_fraction: float = -1.0, eng=None,
) -> tuple[bytes, str]:
    """Universal deterministic demux / perceptual-Opus / (T,R,C)-chirplet re-encode / remux over arbitrary octets."""
    if len(raw) >= 16 and raw[:4] == b"CCA3":
        dc = decode_closure(raw, through=min(len(raw), 256))
        k_map = {
            b"CU01": "computer_use", b"PAGE": "page_ocr", b"SWF1": "swf_mux",
            b"MUX1": "motion", b"MOT1": "motion", b"CC01": "motion",
            b"AUD1": "audio", b"IMG1": "image", b"TSR1": "timeseries",
            b"CHAT": "chat", b"TEXT": "text",
        }
        return raw, k_map.get(dc.kind4, "binary")
    from .fused_views import encode_closures_fused, tokenize_gif_field_fused
    base = name.rsplit("/", 1)[-1]
    ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
    kind = classify_stream_kind(raw[:256], ext, base)
    if kind == "gif" and len(raw) >= 14 and 0x2C in raw[13:]:
        gw, gh = struct.unpack_from("<HH", raw, 6)
        is_anim = raw.find(b",", raw.find(b",", 13) + 1) >= 0
        if fits_top_haar_sram(gw, gh) and len(raw) <= 8_000_000:
            qs, dz = (cfg.motion_quant_shift, cfg.motion_deadzone) if is_anim else (cfg.image_quant_shift, 0)
            res = tokenize_gif_field_fused(raw, arrival_window=cfg.motion_arrival_window, release_fraction=release_fraction, chirplet=is_anim, chirp_rate_idx=cfg.motion_chirp_rate_idx, quant_shift=qs, deadzone=dz)
            return (res[0] if isinstance(res, tuple) else res), ("motion" if is_anim else "image")
        vr = encode_video_mux_wire(raw, "gif", cfg, release_fraction=release_fraction, eng=eng) if is_anim else None
        if vr is not None:
            return vr[0], "motion"
        fr = decode_nd_media_field(raw, "gif", cfg)
        if fr is not None:
            return encode_closures_fused([DeclaredClosure(b"IMG1", b"", (fr,), float(release_fraction))], eng=eng)[0][0], "image"
    if kind == "raster":
        fr = decode_nd_media_field(raw, ext, cfg)
        if fr is not None:
            return encode_closures_fused([DeclaredClosure(b"IMG1", b"", (fr,), float(release_fraction))], eng=eng)[0][0], "image"
    if kind == "audio":
        ar = encode_audio_chirplet_wire(raw, ext, cfg, release_fraction=release_fraction, eng=eng)
        if ar is not None:
            return ar[0], "audio"
    if kind == "video":
        vr = encode_video_mux_wire(raw, ext, cfg, release_fraction=release_fraction, eng=eng)
        if vr is not None:
            return vr[0], "motion"
    if kind == "swf":
        sr = demux_reencode_swf_wire(raw, cfg, eng=eng)
        if sr is not None:
            return sr[0], "swf_mux"
    if kind == "table":
        tw = encode_timeseries_chirplet_wire(raw, ext, cfg, eng=eng)
        if tw is not None:
            return tw, "timeseries"
        return encode_closure(DeclaredClosure(b"TEXT", b"", (ByteRoot(b"TEXT", b"", raw),), float(release_fraction)))[0], "text"
    if kind == "text":
        return encode_closure(DeclaredClosure(b"TEXT", b"", (ByteRoot(b"TEXT", b"", raw),), float(release_fraction)))[0], "text"
    return encode_closure(DeclaredClosure(b"BYTE", b"", (ByteRoot(b"BYTE", b"", raw),), float(release_fraction)))[0], "binary"
