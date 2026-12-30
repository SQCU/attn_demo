"""Canonical Homestuck typeset page renderer, PAGE DeclaredClosure codec, and OCR metrics.

Renders complete mspa.json records (theme palette, title, embedded Asset_Pack panel,
prattle / pesterlog / spritelog / dialoglog / authorlog box, character hex spans,
Doc Scratch low-contrast span reveal, and navigation command links) into (R=2, T=0, C=3)
sampled fields lowered strictly through ccctok.DeclaredClosure ("PAGE").
"""
from __future__ import annotations

from html.parser import HTMLParser
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont
import torch

from ..ccctok import (
    ByteRoot,
    DecodedClosure,
    DeclaredClosure,
    FieldRoot,
    decode_closure,
    encode_closure,
)
from .source_codecs import decode_homestuck_markup, encode_homestuck_markup

FOURCC_PAGE = b"PAGE"
FOURCC_PGIM = b"PGIM"
FOURCC_PGTX = b"TEXT"
_PAGE_META = struct.Struct("<6sHHHHHHBB")
_LOG_TAG_RE = re.compile(r"^\s*\|([^|]{1,32})\|\s*(?:<br\s*/?>)?\s*", re.IGNORECASE)
_COLOR_RE = re.compile(r"color\s*:\s*#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})")

_NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "blue": (0, 0, 238),
    "green": (0, 128, 0),
}


class PageTheme(NamedTuple):
    name: str
    body_rgb: tuple[int, int, int]
    frame_rgb: tuple[int, int, int]
    border_rgb: tuple[int, int, int]
    content_rgb: tuple[int, int, int]
    log_bg_rgb: tuple[int, int, int]
    log_border_rgb: tuple[int, int, int]
    font_default_rgb: tuple[int, int, int]
    font_header_rgb: tuple[int, int, int]
    font_log_rgb: tuple[int, int, int]
    link_rgb: tuple[int, int, int]
    highlight_bg_rgb: tuple[int, int, int] = (14, 70, 3)
    frame_width: int = 950
    content_width: int = 650


THEMES: dict[str, PageTheme] = {
    "mspa": PageTheme("mspa", (83, 83, 83), (198, 198, 198), (198, 198, 198), (238, 238, 238), (238, 238, 238), (128, 128, 128), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 238)),
    "scratch": PageTheme("scratch", (0, 0, 0), (8, 42, 0), (8, 42, 0), (14, 70, 3), (0, 0, 0), (128, 128, 128), (255, 255, 255), (255, 255, 255), (255, 255, 255), (44, 255, 75), (14, 70, 3), 940, 650),
    "dark": PageTheme("dark", (0, 0, 0), (38, 38, 38), (38, 38, 38), (57, 57, 57), (0, 0, 0), (128, 128, 128), (255, 255, 255), (255, 255, 255), (255, 255, 255), (85, 153, 255)),
    "cascade": PageTheme("cascade", (0, 0, 0), (38, 38, 38), (106, 106, 106), (38, 38, 38), (0, 0, 0), (106, 106, 106), (255, 255, 255), (255, 255, 255), (255, 255, 255), (85, 153, 255)),
    "collide": PageTheme("collide", (0, 0, 0), (69, 69, 69), (69, 69, 69), (54, 54, 54), (24, 24, 24), (128, 128, 128), (255, 255, 255), (255, 255, 255), (255, 255, 255), (255, 48, 48)),
    "A6A6": PageTheme("A6A6", (4, 35, 0), (22, 133, 0), (22, 133, 0), (7, 60, 0), (0, 0, 0), (22, 133, 0), (46, 215, 58), (255, 255, 255), (46, 215, 58), (46, 215, 58)),
    "trickster": PageTheme("trickster", (255, 216, 0), (0, 25, 184), (0, 17, 126), (255, 115, 253), (255, 115, 253), (0, 17, 126), (249, 253, 107), (249, 253, 107), (0, 0, 0), (251, 6, 11), (0, 17, 126)),
    "sbahj": PageTheme("sbahj", (7, 7, 236), (244, 0, 236), (244, 0, 236), (20, 255, 35), (238, 238, 238), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 238)),
    "retro": PageTheme("retro", (221, 221, 221), (238, 238, 238), (238, 238, 238), (255, 255, 255), (255, 255, 255), (128, 128, 128), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 238)),
    "pxs": PageTheme("pxs", (0, 16, 26), (0, 45, 77), (0, 45, 77), (9, 84, 134), (238, 238, 238), (128, 128, 128), (255, 255, 255), (255, 255, 255), (0, 0, 0), (114, 171, 210)),
}


def _default_body_font() -> str:
    env = os.environ.get("HOMESTUCK_BODY_FONT", "")
    for cand in (
        env,
        "/Users/mdot/Downloads/unofficial-homestuck-collection-2.5.7/src/css/fonts/courier-prime/Courier Prime Bold.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    ):
        if cand and Path(cand).is_file():
            return cand
    return "/System/Library/Fonts/Supplemental/Courier New.ttf"


def _default_header_font() -> str:
    env = os.environ.get("HOMESTUCK_HEADER_FONT", "")
    for cand in (
        env,
        "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
        _default_body_font(),
    ):
        if cand and Path(cand).is_file():
            return cand
    return _default_body_font()


class PageRenderConfig(NamedTuple):
    body_font_path: str = _default_body_font()
    header_font_path: str = _default_header_font()
    title_px: int = 30
    body_px: int = 20
    button_px: int = 18
    cmd_px: int = 22
    line_gap_px: int = 8
    include_panel: bool = True
    reveal_hidden_spans: bool = True
    log_open: bool = True
    quant_shift: int = 0
    deadzone: int = 0
    ycocg: bool = True
    markup_mode: str = "label"
    max_root_height: int = 7040
    tesseract_bin: str = "/opt/homebrew/bin/tesseract"


class StyledToken(NamedTuple):
    text: str
    rgb: tuple[int, int, int]
    is_newline: bool = False
    img_src: str = ""


class RenderedHomestuckPage(NamedTuple):
    page_id: str
    theme_name: str
    text_type: str
    rgb_u8: torch.Tensor
    title_y_span: tuple[int, int]
    body_y_span: tuple[int, int]
    inner_x_span: tuple[int, int]
    expected_lines: tuple[str, ...]
    canonical_text: str
    raw_markup: bytes


class OcrMetrics(NamedTuple):
    char_edits: int
    char_total: int
    cer: float
    word_edits: int
    word_total: int
    wer: float
    exact_chars: bool
    exact_lines: bool
    recognized_text: str
    expected_text: str
    ocr_ms: float


def _parse_css_color(style_attr: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    m = _COLOR_RE.search(style_attr)
    if m:
        hx = m.group(1)
        if len(hx) == 3:
            hx = "".join(ch * 2 for ch in hx)
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
    low = style_attr.lower()
    for name, rgb in _NAMED_COLORS.items():
        if f"color:{name}" in low.replace(" ", ""):
            return rgb
    return fallback


class _HomestuckHTMLParser(HTMLParser):
    def __init__(self, default_rgb: tuple[int, int, int], link_rgb: tuple[int, int, int]) -> None:
        super().__init__(convert_charrefs=True)
        self._stack: list[tuple[int, int, int]] = [default_rgb]
        self._link_rgb = link_rgb
        self.tokens: list[StyledToken] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        if t == "br":
            self.tokens.append(StyledToken("\n", self._stack[-1], is_newline=True))
        elif t == "img":
            if src := ad.get("src", "").strip():
                self.tokens.append(StyledToken("", self._stack[-1], img_src=src))
        elif t in ("span", "font"):
            col = _parse_css_color(ad.get("style", ""), self._stack[-1])
            if "color" in ad and not ad.get("style"):
                col = _parse_css_color(f"color: {ad['color']}", col)
            self._stack.append(col)
        elif t == "a":
            self._stack.append(_parse_css_color(ad.get("style", ""), self._link_rgb))

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("span", "font", "a") and len(self._stack) > 1:
            self._stack.pop()

    def handle_data(self, data: str) -> None:
        cleaned = data.replace("\r\n", "\n").replace("\r", "\n")
        parts = cleaned.split("\n")
        for idx, part in enumerate(parts):
            if part:
                self.tokens.append(StyledToken(part, self._stack[-1]))
            if idx + 1 < len(parts):
                self.tokens.append(StyledToken("\n", self._stack[-1], is_newline=True))


def _luminance(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _classify_page_content(content: str) -> tuple[str, str, str]:
    if not content or not content.strip():
        return "empty", "", ""
    m = _LOG_TAG_RE.match(content)
    if not m:
        return "prattle", "", content
    raw_tag = m.group(1).strip()
    body = content[m.end():]
    if raw_tag.upper() == "AUTHORLOG":
        return "authorlog", "", body
    low = raw_tag.lower()
    if "p4ssword h1nt" in low:
        label = raw_tag
    elif "trkstrlog" in low:
        label = "tricksterlog"
    elif "sriousbiz" in low:
        label = "serious business"
    else:
        label = low
    return "log", label, body


def _wrap_styled_paragraphs(
    tokens: list[StyledToken],
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[list[tuple[str, tuple[int, int, int]]]]:
    """Wrap styled HTML spans into visual lines while recording exact text per visual line."""
    paragraphs: list[list[tuple[str, tuple[int, int, int]]]] = [[]]
    for tok in tokens:
        if tok.is_newline:
            paragraphs.append([])
        elif tok.text:
            paragraphs[-1].append((tok.text, tok.rgb))
    visual_lines: list[list[tuple[str, tuple[int, int, int]]]] = []
    space_w = float(font.getlength(" "))
    for para in paragraphs:
        if not para:
            continue
        words: list[tuple[str, tuple[int, int, int]]] = []
        for seg_text, rgb in para:
            norm = re.sub(r"[ \t]+", " ", seg_text)
            for piece in re.findall(r"[^ ]+| +", norm):
                if piece == " ":
                    words.append((" ", rgb))
                elif piece.strip():
                    words.append((piece, rgb))
        while words and words[0][0] == " ":
            words.pop(0)
        while words and words[-1][0] == " ":
            words.pop()
        if not words:
            continue
        cur_line: list[tuple[str, tuple[int, int, int]]] = []
        cur_w = 0.0
        pending_space: tuple[str, tuple[int, int, int]] | None = None
        for w_txt, w_rgb in words:
            if w_txt == " ":
                if cur_line:
                    pending_space = (" ", w_rgb)
                continue
            ww = float(font.getlength(w_txt))
            need = (space_w if pending_space else 0.0) + ww
            if cur_line and cur_w + need > max_width:
                visual_lines.append(cur_line)
                cur_line = []
                cur_w = 0.0
                pending_space = None
            if ww > max_width and not cur_line:
                chunk = ""
                for ch in w_txt:
                    if chunk and float(font.getlength(chunk + ch)) > max_width:
                        visual_lines.append([(chunk, w_rgb)])
                        chunk = ch
                    else:
                        chunk += ch
                if chunk:
                    cur_line = [(chunk, w_rgb)]
                    cur_w = float(font.getlength(chunk))
                continue
            if pending_space is not None:
                cur_line.append(pending_space)
                cur_w += space_w
                pending_space = None
            cur_line.append((w_txt, w_rgb))
            cur_w += ww
        if cur_line:
            visual_lines.append(cur_line)
    return visual_lines


def _wrap_plain_line(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []
    out: list[str] = []
    cur = ""
    for word in clean.split(" "):
        cand = f"{cur} {word}".strip() if cur else word
        if cur and float(font.getlength(cand)) > max_width:
            out.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


def _load_panel_image(media_list: list[str], pack_root: Path | None, max_w: int) -> Image.Image | None:
    if pack_root is None or not media_list:
        return None
    rel = media_list[0]
    for pfx in ("http://www.mspaintadventures.com/", "http://mspaintadventures.com/", "assets://", "/"):
        if rel.startswith(pfx):
            rel = rel[len(pfx):]
            break
    rel = rel.replace("/Sfiles/", "/")
    fp = pack_root / rel
    if not fp.is_file() or fp.suffix.lower() not in (".gif", ".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        return None
    with Image.open(fp) as im:
        im.seek(0)
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (238, 238, 238, 255))
        rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        if rgb.width > max_w:
            nh = max(1, round(rgb.height * (max_w / float(rgb.width))))
            rgb = rgb.resize((max_w, nh), Image.Resampling.BILINEAR)
        return rgb


def render_homestuck_page(
    page_id: str,
    mspa_story: dict[str, dict],
    *,
    pack_root: Path | None = None,
    cfg: PageRenderConfig = PageRenderConfig(),
) -> RenderedHomestuckPage:
    """Typeset a complete Homestuck mspa.json page record into a canonical [1, H, W, 3] RGB field."""
    rec = mspa_story[page_id]
    theme_key = str(rec.get("theme") or "mspa")
    theme = THEMES.get(theme_key, THEMES["mspa"])
    f_title = ImageFont.truetype(cfg.header_font_path, cfg.title_px)
    f_body = ImageFont.truetype(cfg.body_font_path, cfg.body_px)
    f_btn = ImageFont.truetype(cfg.header_font_path, cfg.button_px)
    f_cmd = ImageFont.truetype(cfg.header_font_path, cfg.cmd_px)

    fw = theme.frame_width
    cw = max(theme.content_width, 760)
    frame_x0 = (fw - cw) // 2
    box_w = cw - 60
    box_x0 = frame_x0 + 30
    pad_x = 32
    text_max_w = box_w - 2 * pad_x

    title_raw = str(rec.get("title") or "").strip()
    title_lines = _wrap_plain_line(title_raw, f_title, text_max_w)
    panel_img = _load_panel_image(list(rec.get("media") or ()), pack_root, cw - 40) if cfg.include_panel else None

    content_raw = str(rec.get("content") or "")
    text_type, log_name, body_html = _classify_page_content(content_raw)
    box_bg = (255, 255, 255) if text_type == "authorlog" else (theme.log_bg_rgb if text_type == "log" else theme.content_rgb)
    base_fg = (0, 0, 0) if text_type == "authorlog" else (theme.font_log_rgb if text_type == "log" else theme.font_default_rgb)

    btn_label = ""
    if text_type == "log" and log_name:
        if "p4ssword h1nt" in log_name.lower():
            btn_label = log_name
        else:
            btn_label = f"{'Hide' if cfg.log_open else 'Show'} {log_name}"

    body_visual_lines: list[list[tuple[str, tuple[int, int, int]]]] = []
    if text_type != "empty" and (text_type != "log" or cfg.log_open):
        parser = _HomestuckHTMLParser(base_fg, theme.link_rgb)
        parser.feed(body_html)
        parser.close()
        body_visual_lines = _wrap_styled_paragraphs(parser.tokens, f_body, text_max_w)

    cmd_lines: list[str] = []
    for nxt_id in (rec.get("next") or ()):
        nxt_rec = mspa_story.get(str(nxt_id))
        nxt_title = str((nxt_rec or {}).get("title") or str(nxt_id)).strip()
        if nxt_title:
            cmd_lines.extend(_wrap_plain_line(f"> {nxt_title}", f_cmd, text_max_w))

    title_lh = cfg.title_px + 10
    body_lh = cfg.body_px + cfg.line_gap_px
    cmd_lh = cfg.cmd_px + 10

    y = 24
    title_y0 = y
    y += len(title_lines) * title_lh + (16 if title_lines else 0)
    title_y1 = y

    panel_y0 = y
    if panel_img is not None:
        y += panel_img.height + 24

    body_y0 = y
    log_box_y0 = y
    if text_type in ("log", "authorlog"):
        y += 22
        if btn_label:
            y += cfg.button_px + 22
        if body_visual_lines:
            y += len(body_visual_lines) * body_lh + 18
        else:
            y += 12
        log_box_y1 = y
        y += 22
    elif body_visual_lines:
        y += 12 + len(body_visual_lines) * body_lh + 20
        log_box_y1 = y
    else:
        log_box_y1 = y

    cmd_y0 = y
    if cmd_lines:
        y += len(cmd_lines) * cmd_lh + 20
    body_y1 = y
    total_h = ((y + 31) // 32) * 32

    canvas = Image.new("RGB", (fw, total_h), theme.body_rgb)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([16, 8, fw - 17, total_h - 9], fill=theme.frame_rgb)
    draw.rectangle([frame_x0, 14, frame_x0 + cw - 1, total_h - 15], fill=theme.content_rgb)

    expected: list[str] = []
    cy = title_y0
    for tl in title_lines:
        tw = float(f_title.getlength(tl))
        draw.text((frame_x0 + (cw - tw) * 0.5, cy), tl, fill=theme.font_header_rgb, font=f_title)
        expected.append(tl)
        cy += title_lh

    if panel_img is not None:
        px0 = frame_x0 + (cw - panel_img.width) // 2
        canvas.paste(panel_img, (px0, panel_y0))

    if text_type in ("log", "authorlog"):
        bw_px = 3 if text_type == "authorlog" else 1
        b_col = theme.border_rgb if text_type == "authorlog" else theme.log_border_rgb
        draw.rectangle([box_x0, log_box_y0, box_x0 + box_w - 1, log_box_y1 - 1], fill=box_bg, outline=b_col, width=bw_px)
        by = log_box_y0 + 22
        if btn_label:
            btw = float(f_btn.getlength(btn_label))
            draw.text((box_x0 + (box_w - btw) * 0.5, by), btn_label, fill=base_fg, font=f_btn)
            expected.append(btn_label)
            by += cfg.button_px + 22
        bg_lum = _luminance(box_bg)
        for segs in body_visual_lines:
            line_str = "".join(s for s, _ in segs)
            low_contrast = any(abs(_luminance(rgb) - bg_lum) < 48.0 for s, rgb in segs if s.strip())
            if cfg.reveal_hidden_spans and low_contrast:
                draw.rectangle([box_x0 + 6, by - 3, box_x0 + box_w - 7, by + cfg.body_px + 4], fill=theme.highlight_bg_rgb)
            cx = float(box_x0 + pad_x)
            for s, rgb in segs:
                fg = (255, 255, 255) if (cfg.reveal_hidden_spans and low_contrast and abs(_luminance(rgb) - _luminance(theme.highlight_bg_rgb)) < 48.0) else rgb
                draw.text((cx, by), s, fill=fg, font=f_body)
                cx += float(f_body.getlength(s))
            expected.append(line_str)
            by += body_lh
    elif body_visual_lines:
        by = log_box_y0 + 12
        bg_lum = _luminance(theme.content_rgb)
        for segs in body_visual_lines:
            line_str = "".join(s for s, _ in segs)
            lw = sum(float(f_body.getlength(s)) for s, _ in segs)
            low_contrast = any(abs(_luminance(rgb) - bg_lum) < 48.0 for s, rgb in segs if s.strip())
            if cfg.reveal_hidden_spans and low_contrast:
                draw.rectangle([box_x0 + 6, by - 3, box_x0 + box_w - 7, by + cfg.body_px + 4], fill=theme.highlight_bg_rgb)
            cx = float(box_x0 + (box_w - lw) * 0.5)
            for s, rgb in segs:
                draw.text((cx, by), s, fill=rgb, font=f_body)
                cx += float(f_body.getlength(s))
            expected.append(line_str)
            by += body_lh

    cy = cmd_y0
    for cl in cmd_lines:
        draw.text((box_x0 + pad_x, cy), cl, fill=theme.link_rgb, font=f_cmd)
        expected.append(cl)
        cy += cmd_lh

    raw_rgb = bytearray(canvas.tobytes())
    rgb_t = torch.frombuffer(raw_rgb, dtype=torch.uint8).view(1, total_h, fw, 3)
    raw_markup = f"{title_raw}\n{content_raw}\n" + "\n".join(cmd_lines)
    inner_x = (box_x0 + 12, box_x0 + box_w - 12)
    return RenderedHomestuckPage(
        page_id=page_id,
        theme_name=theme.name,
        text_type=text_type,
        rgb_u8=rgb_t,
        title_y_span=(max(0, title_y0 - 8), min(total_h, title_y1 + 4)),
        body_y_span=(max(0, body_y0 - 4), min(total_h, body_y1 + 8)),
        inner_x_span=inner_x,
        expected_lines=tuple(expected),
        canonical_text="\n".join(expected),
        raw_markup=raw_markup.encode("utf-8"),
    )


def homestuck_page_closure(
    page_id: str,
    mspa_story: dict[str, dict],
    *,
    pack_root: Path | None = None,
    cfg: PageRenderConfig = PageRenderConfig(),
    order: str = "visual_only",
    release_fraction: float = -1.0,
) -> tuple[DeclaredClosure, RenderedHomestuckPage]:
    """Build a canonical single-permission PAGE DeclaredClosure for a typeset Homestuck page."""
    rendered = render_homestuck_page(page_id, mspa_story, pack_root=pack_root, cfg=cfg)
    _, h, w, _ = rendered.rgb_u8.shape
    pid_b = page_id.encode("ascii", errors="replace")[:6].ljust(6, b" ")
    ord_code = {"visual_only": 0, "visual_first": 1, "markup_first": 2}[order]
    meta = _PAGE_META.pack(
        pid_b, w, h,
        rendered.title_y_span[0], rendered.title_y_span[1],
        rendered.body_y_span[0], rendered.body_y_span[1],
        rendered.inner_x_span[0] // 4, ord_code,
    )
    band_h = max(32, (cfg.max_root_height // 32) * 32)
    f_roots: list[FieldRoot] = []
    for y0 in range(0, h, band_h):
        y1 = min(h, y0 + band_h)
        req = (0,) if order == "markup_first" else ()
        f_roots.append(FieldRoot(
            tag4=FOURCC_PGIM,
            frames=rendered.rgb_u8[:, y0:y1, :, :].contiguous(),
            meta=struct.pack("<HH", y0, y1),
            s_rank=2,
            time_base=(1, 1),
            arrival_window=1,
            quant_shift=cfg.quant_shift,
            deadzone=cfg.deadzone,
            ycocg=cfg.ycocg,
            chirplet=False,
            chirp_rate_idx=0,
            windowed_ola=False,
            requires=req,
        ))
    if order == "visual_only":
        roots: tuple[ByteRoot | FieldRoot, ...] = tuple(f_roots)
    else:
        rew = encode_homestuck_markup(rendered.raw_markup, cfg.markup_mode)
        b_meta = cfg.markup_mode.encode("ascii")[:8].ljust(8, b" ")
        if order == "visual_first":
            b_root = ByteRoot(FOURCC_PGTX, b_meta, rew, requires=tuple(range(len(f_roots))))
            roots = (*f_roots, b_root)
        else:
            b_root = ByteRoot(FOURCC_PGTX, b_meta, rew)
            roots = (b_root, *f_roots)
    return DeclaredClosure(FOURCC_PAGE, meta, roots, release_fraction=release_fraction), rendered


def decode_homestuck_page_closure(
    wire_or_decoded: bytes | DecodedClosure,
    *,
    through: int = (1 << 64) - 1,
) -> tuple[torch.Tensor, bytes, dict[str, object]]:
    """Invert any full or byte/token-truncated PAGE CCA3 wire back to [1, H, W, 3] RGB + markup."""
    dc = wire_or_decoded if isinstance(wire_or_decoded, DecodedClosure) else decode_closure(wire_or_decoded, through=through)
    info: dict[str, object] = {"kind": dc.kind4.decode("latin1", errors="replace")}
    if len(dc.meta) >= _PAGE_META.size:
        pid_b, w, h, ty0, ty1, by0, by1, ix_q4, ord_code = _PAGE_META.unpack_from(dc.meta, 0)
        ix0 = ix_q4 * 4
        info.update({
            "page_id": pid_b.decode("ascii", errors="replace").strip(),
            "width": w, "height": h,
            "title_y_span": (ty0, ty1),
            "body_y_span": (by0, by1),
            "inner_x_span": (ix0, w - ix0),
            "order_code": ord_code,
        })
    bands = [fr.frames for fr in dc.field_roots if fr.frames.numel() > 0]
    rgb = torch.cat(bands, dim=1) if len(bands) > 1 else (bands[0] if bands else torch.empty((0, 0, 0, 3), dtype=torch.uint8))
    markup = b""
    if dc.byte_roots:
        br = dc.byte_roots[0]
        mode = br.meta[:8].decode("ascii", errors="replace").strip() or "label"
        markup = decode_homestuck_markup(br.payload, mode) if mode != "literal" else br.payload
    return rgb, markup, info


def _project_region_to_ink_u8(region_rgb_u8: torch.Tensor) -> torch.Tensor:
    """Color- and theme-invariant row-median ink contrast projection -> black ink on white paper."""
    if region_rgb_u8.numel() == 0:
        return torch.empty((0, 0), dtype=torch.uint8)
    t = region_rgb_u8.to(torch.int32)
    row_bg = t.median(dim=1, keepdim=True).values
    ink = ((t - row_bg).abs().amax(dim=-1) * 9) >> 2
    ink = ink.clamp(0, 255)
    rule_rows = (ink > 48).to(torch.float32).mean(dim=1) > 0.72
    if bool(rule_rows.any()):
        ink[rule_rows] = 0
    return (255 - ink).to(torch.uint8)


def tesseract_ocr_rgb_tensor(
    rgb_u8: torch.Tensor,
    *,
    y_spans: tuple[tuple[int, int], ...] | None = None,
    x_span: tuple[int, int] | None = None,
    tesseract_bin: str = "/opt/homebrew/bin/tesseract",
) -> tuple[str, tuple[str, ...], float]:
    """Run Tesseract 5.5 LSTM OCR (with dictionary hallucination disabled) on a [1,H,W,3] or [H,W,3] tensor."""
    t0 = time.perf_counter()
    if rgb_u8.numel() == 0:
        return "", (), 0.0
    img_t = rgb_u8[0] if rgb_u8.ndim == 4 else rgb_u8
    h, w = int(img_t.shape[0]), int(img_t.shape[1])
    x0, x1 = (max(0, x_span[0]), min(w, x_span[1])) if x_span is not None else (0, w)
    spans = y_spans if y_spans is not None else ((0, h),)
    strips: list[torch.Tensor] = []
    spacer = torch.full((20, max(1, x1 - x0)), 255, dtype=torch.uint8)
    for y0, y1 in spans:
        ya, yb = max(0, int(y0)), min(h, int(y1))
        if yb > ya and x1 > x0:
            strips.append(_project_region_to_ink_u8(img_t[ya:yb, x0:x1, :3]))
            strips.append(spacer)
    if not strips:
        return "", (), (time.perf_counter() - t0) * 1000.0
    bw = torch.cat(strips, dim=0)
    pil_l = Image.frombytes("L", (int(bw.shape[1]), int(bw.shape[0])), bytes(bw.contiguous().view(-1).tolist()))
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        pil_l.save(tf.name)
        proc = subprocess.run(
            [
                tesseract_bin, tf.name, "stdout",
                "--oem", "1", "--psm", "6", "-l", "eng",
                "-c", "load_system_dawg=0",
                "-c", "load_freq_dawg=0",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    lines = tuple(" ".join(ln.split()) for ln in proc.stdout.splitlines() if ln.strip())
    return "\n".join(lines), lines, (time.perf_counter() - t0) * 1000.0


def _levenshtein_seq(a: list | str, b: list | str) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    cur = [0] * (m + 1)
    for i in range(1, n + 1):
        cur[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            v_del = prev[j] + 1
            v_ins = cur[j - 1] + 1
            v_sub = prev[j - 1] + cost
            cur[j] = v_del if v_del < v_ins else v_ins
            if v_sub < cur[j]:
                cur[j] = v_sub
        prev, cur = cur, prev
    return prev[m]


def ocr_edit_metrics(
    expected_lines: tuple[str, ...],
    recognized_lines: tuple[str, ...],
    ocr_ms: float = 0.0,
) -> OcrMetrics:
    exp_norm_lines = tuple(" ".join(ln.split()) for ln in expected_lines if ln.strip())
    rec_norm_lines = tuple(" ".join(ln.split()) for ln in recognized_lines if ln.strip())
    exp_flat = " ".join(exp_norm_lines)
    rec_flat = " ".join(rec_norm_lines)
    c_ed = _levenshtein_seq(exp_flat, rec_flat)
    c_tot = max(1, len(exp_flat))
    exp_words = exp_flat.split()
    rec_words = rec_flat.split()
    w_ed = _levenshtein_seq(exp_words, rec_words)
    w_tot = max(1, len(exp_words))
    return OcrMetrics(
        char_edits=c_ed,
        char_total=len(exp_flat),
        cer=c_ed / float(c_tot),
        word_edits=w_ed,
        word_total=len(exp_words),
        wer=w_ed / float(w_tot),
        exact_chars=(c_ed == 0),
        exact_lines=(exp_norm_lines == rec_norm_lines),
        recognized_text="\n".join(rec_norm_lines),
        expected_text="\n".join(exp_norm_lines),
        ocr_ms=round(ocr_ms, 2),
    )
