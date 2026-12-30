"""Canonical Homestuck typeset page renderer, PAGE DeclaredClosure codec, and ANE Vision OCR.

Renders complete mspa.json records (theme palette, title, embedded Asset_Pack panel,
prattle / pesterlog / spritelog / dialoglog / authorlog box, character hex spans,
Doc Scratch low-contrast span reveal, and navigation command links) into (R=2, T=0, C=3)
sampled fields lowered strictly through ccctok.DeclaredClosure ("PAGE").
"""
from __future__ import annotations

import ctypes
from html.parser import HTMLParser
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from typing import NamedTuple
import unicodedata

from PIL import Image, ImageDraw
import torch

from ..ccctok import (
    ByteRoot,
    DecodedClosure,
    DeclaredClosure,
    FieldRoot,
    SPEC_S8,
    beam,
    decode_closure,
    detokenize,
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
    frame_width: int = 960
    content_width: int = 820


THEMES: dict[str, PageTheme] = {
    "mspa": PageTheme("mspa", (83, 83, 83), (198, 198, 198), (198, 198, 198), (238, 238, 238), (238, 238, 238), (128, 128, 128), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 238)),
    "scratch": PageTheme("scratch", (0, 0, 0), (8, 42, 0), (8, 42, 0), (14, 70, 3), (0, 0, 0), (128, 128, 128), (255, 255, 255), (255, 255, 255), (255, 255, 255), (44, 255, 75), (14, 70, 3), 960, 820),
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
        "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    ):
        if cand and Path(cand).is_file():
            return cand
    return "/System/Library/Fonts/Supplemental/Courier New.ttf"


def _default_header_font() -> str:
    env = os.environ.get("HOMESTUCK_HEADER_FONT", "")
    for cand in (
        env,
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
    ):
        if cand and Path(cand).is_file():
            return cand
    return _default_body_font()


class PageRenderConfig(NamedTuple):
    body_font_path: str = _default_body_font()
    header_font_path: str = _default_body_font()
    title_px: int = 30
    body_px: int = 24
    button_px: int = 22
    cmd_px: int = 28
    line_gap_px: int = 12
    include_panel: bool = True
    reveal_hidden_spans: bool = True
    log_open: bool = True
    quant_shift: int = 0
    deadzone: int = 0
    drop_finest_levels: int = 0
    max_band: int = 2
    ycocg: bool = True
    markup_mode: str = "label"
    max_root_height: int = 2048
    tesseract_bin: str = "/opt/homebrew/bin/tesseract"


MILD_OCR_PAGE_CONFIG = PageRenderConfig(drop_finest_levels=2, max_band=2)
DEEP_MILD_OCR_PAGE_CONFIG = PageRenderConfig(drop_finest_levels=2, max_band=1)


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


DEFAULT_VISION_LANGUAGES: tuple[str, ...] = (
    "en-US", "ja-JP", "ru-RU", "fr-FR", "de-DE", "es-ES", "zh-Hans", "ko-KR",
)


class Utf8ByteProfile(NamedTuple):
    utf8_bytes: int
    codepoints: int
    grapheme_clusters: int
    ascii_1byte_bytes: int
    utf8_2byte_bytes: int
    utf8_3byte_bytes: int
    utf8_4byte_bytes: int
    utf8_2byte_share: float
    utf8_3byte_share: float
    multibyte_utf8_share: float
    clusters_1cp: int
    clusters_2cp: int
    clusters_3plus_cp: int
    multi_cp_cluster_bytes: int
    multi_cp_cluster_byte_share: float
    quirk_nonalpha_share: float


class Utf8QuirkOcrMetrics(NamedTuple):
    byte_edits: int
    byte_total: int
    ber: float
    codepoint_edits: int
    codepoint_total: int
    cer: float
    nfkc_edits: int
    nfkc_total: int
    nfkc_cer: float
    grapheme_edits: int
    grapheme_total: int
    gcer: float
    word_edits: int
    word_total: int
    wer: float
    ascii_1b_recall: float
    utf8_2b_total: int
    utf8_2b_recall: float
    utf8_3b_total: int
    utf8_3b_recall: float
    cluster_2cp_total: int
    cluster_2cp_exact_recall: float
    cluster_2cp_base_recall: float
    cluster_3plus_cp_total: int
    cluster_3plus_cp_exact_recall: float
    cluster_3plus_cp_base_recall: float
    quirk_symbol_digit_total: int
    quirk_symbol_digit_recall: float
    exact_chars: bool
    ocr_ms: float


class StageOcrBox(NamedTuple):
    x0_px: float
    y0_px: float
    x1_px: float
    y1_px: float
    confidence: float
    text: str


class StageGroundingAudit(NamedTuple):
    total_epochs: int
    image_epochs: int
    text_present_epochs: int
    text_absent_epochs: int
    unbacked_text_epochs: int
    hallucinated_on_blank_epochs: int
    missed_visible_text_epochs: int
    mean_visual_text_agreement: float


_AVM_STATE_PREFIX_RE = re.compile(
    r"^(?:[A-Z]{2,5}(?:Angry|Happy|Sad|Idle|Talk|Aggr|Creepy|Laugh|Wut|Smile|Mad|Open|Close)+|[A-Z]{2,4}(?:Talk|Idle))\s+"
)
_OFFSTAGE_AUTHORING_STRINGS: frozenset[str] = frozenset({
    "resizing = bad aesthetics!",
    "solve puzzle simple",
    "pap:nak ::",
})


def segment_unicode_graphemes(text: str) -> list[str]:
    """Group base codepoints with trailing combining marks / ZWJ / variation selectors."""
    clusters: list[str] = []
    for ch in text:
        o = ord(ch)
        is_ext = (
            unicodedata.combining(ch) > 0
            or unicodedata.category(ch) in ("Mn", "Mc", "Me")
            or o in (0x200D, 0xFE0E, 0xFE0F)
        )
        if is_ext and clusters and clusters[-1] not in ("\n", "\r", " ", "\t"):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def profile_utf8_stream(text: str) -> Utf8ByteProfile:
    """Measure exact 1/2/3/4-byte UTF-8 shares and 1/2/3+-codepoint grapheme cluster shares."""
    raw_b = text.encode("utf-8")
    n_b = len(raw_b)
    b1 = b2 = b3 = b4 = 0
    non_alpha = 0
    non_space = 0
    for ch in text:
        o = ord(ch)
        if o < 0x80:
            b1 += 1
        elif o < 0x800:
            b2 += 2
        elif o < 0x10000:
            b3 += 3
        else:
            b4 += 4
        if not ch.isspace():
            non_space += 1
            if not ch.isalpha():
                non_alpha += 1
    clusters = segment_unicode_graphemes(text)
    c1 = sum(1 for c in clusters if len(c) == 1)
    c2 = sum(1 for c in clusters if len(c) == 2)
    c3p = sum(1 for c in clusters if len(c) >= 3)
    mcp_b = sum(len(c.encode("utf-8")) for c in clusters if len(c) >= 2)
    denom = float(max(1, n_b))
    return Utf8ByteProfile(
        utf8_bytes=n_b,
        codepoints=len(text),
        grapheme_clusters=len(clusters),
        ascii_1byte_bytes=b1,
        utf8_2byte_bytes=b2,
        utf8_3byte_bytes=b3,
        utf8_4byte_bytes=b4,
        utf8_2byte_share=round(b2 / denom, 8),
        utf8_3byte_share=round(b3 / denom, 8),
        multibyte_utf8_share=round((b2 + b3 + b4) / denom, 8),
        clusters_1cp=c1,
        clusters_2cp=c2,
        clusters_3plus_cp=c3p,
        multi_cp_cluster_bytes=mcp_b,
        multi_cp_cluster_byte_share=round(mcp_b / denom, 8),
        quirk_nonalpha_share=round(non_alpha / float(max(1, non_space)), 8),
    )


def _parse_css_color(style_attr: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    m = _COLOR_RE.search(style_attr)
    if m:
        hx = m.group(1)
        if len(hx) == 3:
            hx = "".join(ch * 2 for ch in hx)
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
    low = style_attr.lower().replace(" ", "")
    for name, rgb in _NAMED_COLORS.items():
        if f"color:{name}" in low:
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
    label = raw_tag if "p4ssword h1nt" in low else ("tricksterlog" if "trkstrlog" in low else ("serious business" if "sriousbiz" in low else low))
    return "log", label, body


def _wrap_styled_paragraphs(
    tokens: list[StyledToken],
    font_ref: int,
    max_width: int,
) -> list[list[tuple[str, tuple[int, int, int]]]]:
    paragraphs: list[list[tuple[str, tuple[int, int, int]]]] = [[]]
    for tok in tokens:
        if tok.is_newline:
            paragraphs.append([])
        elif tok.text:
            paragraphs[-1].append((tok.text, tok.rgb))
    visual_lines: list[list[tuple[str, tuple[int, int, int]]]] = []
    space_w = _ct_text_width(font_ref, " ")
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
            ww = _ct_text_width(font_ref, w_txt)
            need = (space_w if pending_space else 0.0) + ww
            if cur_line and cur_w + need > max_width:
                visual_lines.append(cur_line)
                cur_line, cur_w, pending_space = [], 0.0, None
            if ww > max_width and not cur_line:
                chunk = ""
                for cl in segment_unicode_graphemes(w_txt):
                    if chunk and _ct_text_width(font_ref, chunk + cl) > max_width:
                        visual_lines.append([(chunk, w_rgb)])
                        chunk = cl
                    else:
                        chunk += cl
                if chunk:
                    cur_line, cur_w = [(chunk, w_rgb)], _ct_text_width(font_ref, chunk)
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


def _wrap_plain_line(text: str, font_ref: int, max_width: int) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []
    out: list[str] = []
    cur = ""
    for word in clean.split(" "):
        cand = f"{cur} {word}".strip() if cur else word
        if cur and _ct_text_width(font_ref, cand) > max_width:
            out.append(cur)
            cur = word
        else:
            cur = cand
        if _ct_text_width(font_ref, cur) > max_width:
            chunk = ""
            for cl in segment_unicode_graphemes(cur):
                if chunk and _ct_text_width(font_ref, chunk + cl) > max_width:
                    out.append(chunk)
                    chunk = cl
                else:
                    chunk += cl
            cur = chunk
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
    fp = pack_root / rel.replace("/Sfiles/", "/")
    if not fp.is_file() or fp.suffix.lower() not in (".gif", ".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        return None
    with Image.open(fp) as im:
        im.seek(0)
        rgba = im.convert("RGBA")
        rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, (238, 238, 238, 255)), rgba).convert("RGB")
        if rgb.width > max_w:
            rgb = rgb.resize((max_w, max(1, round(rgb.height * (max_w / float(rgb.width))))), Image.Resampling.BILINEAR)
        return rgb


def render_homestuck_page(
    page_id: str,
    mspa_story: dict[str, dict],
    *,
    pack_root: Path | None = None,
    cfg: PageRenderConfig = PageRenderConfig(),
) -> RenderedHomestuckPage:
    """Typeset a complete Homestuck mspa.json page record via CoreText Unicode cascade shaping."""
    rec = mspa_story[page_id]
    theme = THEMES.get(str(rec.get("theme") or "mspa"), THEMES["mspa"])
    f_title, asc_title = _get_ct_font(cfg.header_font_path, float(cfg.title_px))
    f_body, asc_body = _get_ct_font(cfg.body_font_path, float(cfg.body_px))
    f_btn, asc_btn = _get_ct_font(cfg.body_font_path, float(cfg.button_px))
    f_cmd, asc_cmd = _get_ct_font(cfg.body_font_path, 26.0)

    fw, cw = theme.frame_width, theme.content_width
    frame_x0 = (fw - cw) // 2
    box_x0, box_w = frame_x0 + 24, cw - 48
    pad_x = 40
    text_max_w = box_w - 2 * pad_x

    title_raw = str(rec.get("title") or "").strip()
    title_lines = _wrap_plain_line(title_raw, f_title, text_max_w)
    panel_img = _load_panel_image(list(rec.get("media") or ()), pack_root, min(650, cw - 48)) if cfg.include_panel else None

    content_raw = str(rec.get("content") or "")
    text_type, log_name, body_html = _classify_page_content(content_raw)
    box_bg = (255, 255, 255) if text_type == "authorlog" else (theme.log_bg_rgb if text_type == "log" else theme.content_rgb)
    base_fg = (0, 0, 0) if text_type == "authorlog" else (theme.font_log_rgb if text_type == "log" else theme.font_default_rgb)
    btn_label = "" if not (text_type == "log" and log_name) else (log_name if "p4ssword h1nt" in log_name.lower() else f"{'Hide' if cfg.log_open else 'Show'} {log_name}")

    body_visual_lines: list[list[tuple[str, tuple[int, int, int]]]] = []
    if text_type != "empty" and (text_type != "log" or cfg.log_open):
        parser = _HomestuckHTMLParser(base_fg, theme.link_rgb)
        parser.feed(body_html)
        parser.close()
        body_visual_lines = _wrap_styled_paragraphs(parser.tokens, f_body, text_max_w)

    cmd_lines: list[str] = []
    for nxt_id in (rec.get("next") or ()):
        nxt_title = str((mspa_story.get(str(nxt_id)) or {}).get("title") or str(nxt_id)).strip()
        if nxt_title:
            cmd_lines.extend(_wrap_plain_line(f"> {nxt_title}", f_cmd, text_max_w))

    title_lh, body_lh, cmd_lh = cfg.title_px + 12, cfg.body_px + cfg.line_gap_px, cfg.cmd_px + 14
    y = title_y0 = 24
    y += len(title_lines) * title_lh
    title_y1 = y + (4 if title_lines else 0)
    panel_y0 = title_y1 + (16 if title_lines else 0)
    y = panel_y0
    if panel_img is not None:
        y += panel_img.height + 24
    body_y0 = log_box_y0 = y
    if text_type in ("log", "authorlog"):
        y += 22 + ((cfg.button_px + 22) if btn_label else 0) + (len(body_visual_lines) * body_lh + 18 if body_visual_lines else 12)
        log_box_y1 = y
        y += 22
    elif body_visual_lines:
        y += 14 + len(body_visual_lines) * body_lh + 20
        log_box_y1 = y
    else:
        log_box_y1 = y
    cmd_y0 = y
    if cmd_lines:
        y += len(cmd_lines) * cmd_lh + 32
    else:
        y += 16
    body_y1 = y
    total_h = ((y + 31) // 32) * 32

    canvas = Image.new("RGB", (fw, total_h), theme.body_rgb)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([16, 8, fw - 17, total_h - 9], fill=theme.frame_rgb)
    draw.rectangle([frame_x0, 14, frame_x0 + cw - 1, total_h - 15], fill=theme.content_rgb)

    text_runs: list[tuple[int, float, float, str, tuple[int, int, int]]] = []
    expected: list[str] = []
    cy = title_y0
    for tl in title_lines:
        tw = _ct_text_width(f_title, tl)
        text_runs.append((f_title, frame_x0 + (cw - tw) * 0.5, cy + asc_title, tl, theme.font_header_rgb))
        expected.append(tl)
        cy += title_lh

    if panel_img is not None:
        canvas.paste(panel_img, (frame_x0 + (cw - panel_img.width) // 2, panel_y0))

    if text_type in ("log", "authorlog"):
        bw_px = 3 if text_type == "authorlog" else 1
        b_col = theme.border_rgb if text_type == "authorlog" else theme.log_border_rgb
        draw.rectangle([box_x0, log_box_y0, box_x0 + box_w - 1, log_box_y1 - 1], fill=box_bg, outline=b_col, width=bw_px)
        by = log_box_y0 + 22
        if btn_label:
            bw_btn = _ct_text_width(f_btn, btn_label)
            text_runs.append((f_btn, box_x0 + (box_w - bw_btn) * 0.5, by + asc_btn, btn_label, base_fg))
            expected.append(btn_label)
            by += cfg.button_px + 22
        bg_lum = _luminance(box_bg)
        for segs in body_visual_lines:
            low_c = any(abs(_luminance(rgb) - bg_lum) < 48.0 for s, rgb in segs if s.strip())
            if cfg.reveal_hidden_spans and low_c:
                draw.rectangle([box_x0 + 6, by - 4, box_x0 + box_w - 7, by + cfg.body_px + 5], fill=theme.highlight_bg_rgb)
            cx = float(box_x0 + pad_x)
            for s, rgb in segs:
                fg = (255, 255, 255) if (cfg.reveal_hidden_spans and low_c and abs(_luminance(rgb) - _luminance(theme.highlight_bg_rgb)) < 48.0) else rgb
                text_runs.append((f_body, cx, by + asc_body, s, fg))
                cx += _ct_text_width(f_body, s)
            expected.append("".join(s for s, _ in segs))
            by += body_lh
    elif body_visual_lines:
        by, bg_lum = log_box_y0 + 14, _luminance(theme.content_rgb)
        for segs in body_visual_lines:
            lw = sum(_ct_text_width(f_body, s) for s, _ in segs)
            low_c = any(abs(_luminance(rgb) - bg_lum) < 48.0 for s, rgb in segs if s.strip())
            if cfg.reveal_hidden_spans and low_c:
                draw.rectangle([box_x0 + 6, by - 4, box_x0 + box_w - 7, by + cfg.body_px + 5], fill=theme.highlight_bg_rgb)
            cx = float(box_x0 + (box_w - lw) * 0.5)
            for s, rgb in segs:
                text_runs.append((f_body, cx, by + asc_body, s, rgb))
                cx += _ct_text_width(f_body, s)
            expected.append("".join(s for s, _ in segs))
            by += body_lh

    cy = cmd_y0
    for cl in cmd_lines:
        text_runs.append((f_cmd, float(box_x0 + pad_x), cy + asc_cmd, cl, theme.link_rgb))
        expected.append(cl)
        cy += cmd_lh

    rgb_t = _ct_composite_text_runs(canvas, text_runs)
    raw_markup = (f"{title_raw}\n{content_raw}\n" + "\n".join(cmd_lines)).encode("utf-8")
    return RenderedHomestuckPage(
        page_id=page_id,
        theme_name=theme.name,
        text_type=text_type,
        rgb_u8=rgb_t,
        title_y_span=(max(0, title_y0 - 8), min(total_h, title_y1)),
        body_y_span=(max(0, body_y0 - 4), min(total_h, body_y1)),
        inner_x_span=(box_x0 + 8, box_x0 + box_w - 8),
        expected_lines=tuple(expected),
        canonical_text="\n".join(expected),
        raw_markup=raw_markup,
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
    req_f = (0,) if order == "markup_first" else ()
    f_roots = [
        FieldRoot(
            FOURCC_PGIM, rendered.rgb_u8[:, y0:min(h, y0 + band_h), :, :].contiguous(),
            struct.pack("<HH", y0, min(h, y0 + band_h)), 2, (1, 1), 1,
            cfg.quant_shift, cfg.deadzone, cfg.ycocg, False, 0, False, req_f,
        )
        for y0 in range(0, h, band_h)
    ]
    if order == "visual_only":
        roots: tuple[ByteRoot | FieldRoot, ...] = tuple(f_roots)
    else:
        rew = encode_homestuck_markup(rendered.raw_markup, cfg.markup_mode)
        b_meta = FOURCC_PGTX + cfg.markup_mode.encode("ascii")[:8].ljust(8, b" ")
        if order == "visual_first":
            roots = (*f_roots, ByteRoot(b"TEXT", b_meta, rew, requires=tuple(range(len(f_roots)))))
        else:
            roots = (ByteRoot(b"TEXT", b_meta, rew), *f_roots)
    return DeclaredClosure(FOURCC_PAGE, meta, roots, release_fraction=release_fraction), rendered


def beam_page_spatial_band(
    wire: bytes,
    *,
    drop_finest_levels: int = 2,
    max_band: int = 1,
) -> tuple[bytes, int]:
    """Uniformly prune fine spatial Haar levels and LSB bands via ccctok.beam while preserving ByteRoots."""
    if drop_finest_levels <= 0 and max_band >= 2:
        f0 = detokenize(wire)
        cut0 = next((e.wire_lo for i, e in enumerate(f0.enclosures) if i > 0 and e.parent == 0 and (e.val_spec & 0x1F) == 4), len(wire))
        return wire, cut0
    forest = detokenize(wire)
    encs = forest.enclosures
    if not encs:
        return wire, 0
    rm = forest.wire[encs[0].meta_lo:encs[0].meta_hi]
    ds_by_root: list[int] = []
    if len(rm) >= 16 and rm[:4] == b"CCLS":
        _, _, _, n_fr, dmlen = struct.unpack_from("<4s4sHHI", rm, 0)
        for k in range(n_fr):
            off = 16 + dmlen + k * 24
            if off + 24 <= len(rm):
                _, _, _, _, _, _, cw, _, ch, _ = struct.unpack_from("<4sBBHHHIIHH", rm, off)
                m_dim = max(cw, ch)
                ds_by_root.append((m_dim - 1).bit_length() if m_dim > 1 else 0)
    keep = [True] * len(encs)
    for i, e in enumerate(encs):
        if i == 0 or e.parent != 0:
            continue
        em = forest.wire[e.meta_lo:e.meta_hi]
        if e.val_spec == SPEC_S8 and len(em) == 8:
            r_ord, b_cb_lid, _, _ = struct.unpack_from("<HHHH", em, 0)
            band, lid = b_cb_lid & 3, (b_cb_lid >> 8) & 0xFF
            ds = ds_by_root[r_ord] if r_ord < len(ds_by_root) else 11
            max_lid = max(0, (ds - int(drop_finest_levels)) * 2)
            if lid > max_lid or band > int(max_band):
                keep[i] = False
    beamed = beam(forest, keep)
    fb = detokenize(beamed)
    post_cut = next((e.wire_lo for i, e in enumerate(fb.enclosures) if i > 0 and e.parent == 0 and (e.val_spec & 0x1F) == 4), 0)
    return beamed, post_cut


def encode_homestuck_page_wire(
    page_id: str,
    mspa_story: dict[str, dict],
    *,
    pack_root: Path | None = None,
    cfg: PageRenderConfig = DEEP_MILD_OCR_PAGE_CONFIG,
    order: str = "visual_first",
) -> tuple[bytes, int, RenderedHomestuckPage]:
    """Render and encode a Homestuck page closure, applying configured spatial/band beam truncation."""
    cl, rendered = homestuck_page_closure(page_id, mspa_story, pack_root=pack_root, cfg=cfg, order=order)
    wire, cut = encode_closure(cl)
    if cfg.drop_finest_levels > 0 or cfg.max_band < 2:
        wire, b_cut = beam_page_spatial_band(wire, drop_finest_levels=cfg.drop_finest_levels, max_band=cfg.max_band)
        if b_cut > 0:
            cut = b_cut
    return wire, cut, rendered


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
            "title_y_span": (ty0, ty1), "body_y_span": (by0, by1),
            "inner_x_span": (ix0, w - ix0), "order_code": ord_code,
        })
    bands = [fr.frames for fr in dc.field_roots if fr.frames.numel() > 0]
    rgb = torch.cat(bands, dim=1) if len(bands) > 1 else (bands[0] if bands else torch.empty((0, 0, 0, 3), dtype=torch.uint8))
    markup = b""
    if dc.byte_roots:
        br = dc.byte_roots[0]
        m_slice = br.meta[4:12] if br.meta[:4] == FOURCC_PGTX else br.meta[:8]
        mode = m_slice.decode("ascii", errors="replace").strip() or "label"
        markup = decode_homestuck_markup(br.payload, mode) if mode != "literal" else br.payload
    return rgb, markup, info


def _project_region_to_ink_u8(region_rgb_u8: torch.Tensor) -> torch.Tensor:
    """Gutter-referenced linear contrast projection: invariant to theme, span color, and line ink density."""
    if region_rgb_u8.numel() == 0:
        return torch.empty((0, 0), dtype=torch.uint8)
    t = region_rgb_u8.to(torch.int32)
    gw = min(20, max(1, t.shape[1] // 8))
    gutter = torch.cat((t[:, :gw, :], t[:, -gw:, :]), dim=1)
    row_bg = gutter.median(dim=1, keepdim=True).values
    diff = (t - row_bg).abs().amax(dim=-1)
    rmax = diff.amax(dim=1, keepdim=True).clamp_min(32)
    return (255 - ((diff * 255) // rmax).clamp(0, 255)).to(torch.uint8)


def _split_ink_tiles(bw_u8: torch.Tensor, max_tile_h: int = 920) -> list[torch.Tensor]:
    """Split tall grayscale ink sheets at blank inter-line rows with 20px white margins."""
    h, w = int(bw_u8.shape[0]), int(bw_u8.shape[1])
    pad = torch.full((20, w), 255, dtype=torch.uint8)
    if h <= max_tile_h:
        return [torch.cat((pad, bw_u8, pad), dim=0)]
    blank = (255 - bw_u8.to(torch.int32)).amax(dim=1) < 20
    tiles: list[torch.Tensor] = []
    y0 = 0
    while y0 < h:
        if h - y0 <= max_tile_h:
            tiles.append(torch.cat((pad, bw_u8[y0:h], pad), dim=0))
            break
        target = y0 + max_tile_h
        cut = target
        for cand in range(target, max(y0 + 128, target - 240), -1):
            if bool(blank[cand].item()):
                cut = cand
                break
        tiles.append(torch.cat((pad, bw_u8[y0:cut], pad), dim=0))
        y0 = cut
    return tiles


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _CGSize(ctypes.Structure):
    _fields_ = [("w", ctypes.c_double), ("h", ctypes.c_double)]


class _CGRect(ctypes.Structure):
    _fields_ = [("origin", _CGPoint), ("size", _CGSize)]


_VISION_BINDINGS: tuple | None = None
_CT_FONT_CACHE: dict[tuple[str, float], tuple[int, float]] = {}
_SUPPORTED_VISION_LANGS: frozenset[str] | None = None


def _get_vision_bindings() -> tuple:
    global _VISION_BINDINGS
    if _VISION_BINDINGS is not None:
        return _VISION_BINDINGS
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ct = ctypes.CDLL("/System/Library/Frameworks/CoreText.framework/CoreText")
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    ctypes.CDLL("/System/Library/Frameworks/Vision.framework/Vision")
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    cg.CGColorSpaceCreateDeviceRGB.restype = ctypes.c_void_p
    cg.CGBitmapContextCreate.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint32,
    ]
    cg.CGBitmapContextCreate.restype = ctypes.c_void_p
    cg.CGContextSetTextPosition.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    cg.CGColorCreateGenericRGB.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    cg.CGColorCreateGenericRGB.restype = ctypes.c_void_p
    cg.CGContextRelease.argtypes = [ctypes.c_void_p]
    cg.CGDataProviderCreateWithData.restype = ctypes.c_void_p
    cg.CGDataProviderCreateWithData.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    cg.CGImageCreate.restype = ctypes.c_void_p
    cg.CGImageCreate.argtypes = [ctypes.c_size_t] * 5 + [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool, ctypes.c_int]
    cg.CGImageRelease.argtypes = [ctypes.c_void_p]
    cg.CGDataProviderRelease.argtypes = [ctypes.c_void_p]
    cg.CGColorSpaceRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    ct.CTFontManagerCreateFontDescriptorsFromURL.argtypes = [ctypes.c_void_p]
    ct.CTFontManagerCreateFontDescriptorsFromURL.restype = ctypes.c_void_p
    ct.CTFontCreateWithFontDescriptor.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p]
    ct.CTFontCreateWithFontDescriptor.restype = ctypes.c_void_p
    ct.CTFontCreateWithName.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p]
    ct.CTFontCreateWithName.restype = ctypes.c_void_p
    ct.CTFontGetAscent.argtypes = [ctypes.c_void_p]
    ct.CTFontGetAscent.restype = ctypes.c_double
    ct.CTLineCreateWithAttributedString.argtypes = [ctypes.c_void_p]
    ct.CTLineCreateWithAttributedString.restype = ctypes.c_void_p
    ct.CTLineGetTypographicBounds.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    ct.CTLineGetTypographicBounds.restype = ctypes.c_double
    ct.CTLineDraw.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    ct.CTLineDraw.restype = None
    k_font = ctypes.c_void_p.in_dll(ct, "kCTFontAttributeName").value
    k_fg = ctypes.c_void_p.in_dll(ct, "kCTForegroundColorAttributeName").value
    _VISION_BINDINGS = (objc, cg, cf, ct, k_font, k_fg)
    return _VISION_BINDINGS


def _objc_msg(objc, restype, obj, sel_b: bytes, argtypes: tuple = (), *args):
    fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(("objc_msgSend", objc))
    return fn(obj, objc.sel_registerName(sel_b), *args)


def _ns_string(objc, text: str) -> int:
    return _objc_msg(
        objc, ctypes.c_void_p, objc.objc_getClass(b"NSString"),
        b"stringWithUTF8String:", (ctypes.c_char_p,), text.encode("utf-8"),
    )


def _get_ct_font(font_path: str, size_px: float) -> tuple[int, float]:
    key = (font_path, float(size_px))
    if key in _CT_FONT_CACHE:
        return _CT_FONT_CACHE[key]
    objc, _, _, ct, _, _ = _get_vision_bindings()
    font_ref = 0
    if font_path and Path(font_path).is_file():
        url = _objc_msg(objc, ctypes.c_void_p, objc.objc_getClass(b"NSURL"), b"fileURLWithPath:", (ctypes.c_void_p,), _ns_string(objc, font_path))
        arr = ct.CTFontManagerCreateFontDescriptorsFromURL(url) if url else 0
        if arr and _objc_msg(objc, ctypes.c_ulong, arr, b"count") > 0:
            desc = _objc_msg(objc, ctypes.c_void_p, arr, b"objectAtIndex:", (ctypes.c_ulong,), 0)
            font_ref = ct.CTFontCreateWithFontDescriptor(desc, float(size_px), None)
    if not font_ref:
        font_ref = ct.CTFontCreateWithName(_ns_string(objc, "Verdana-Bold"), float(size_px), None)
    asc = float(ct.CTFontGetAscent(font_ref))
    _CT_FONT_CACHE[key] = (font_ref, asc)
    return font_ref, asc


def _ct_text_width(font_ref: int, text: str) -> float:
    if not text:
        return 0.0
    objc, _, cf, ct, k_font, _ = _get_vision_bindings()
    pool = _objc_msg(objc, ctypes.c_void_p, _objc_msg(objc, ctypes.c_void_p, objc.objc_getClass(b"NSAutoreleasePool"), b"alloc"), b"init")
    try:
        attrs = _objc_msg(objc, ctypes.c_void_p, objc.objc_getClass(b"NSMutableDictionary"), b"dictionary")
        _objc_msg(objc, None, attrs, b"setObject:forKey:", (ctypes.c_void_p, ctypes.c_void_p), font_ref, k_font)
        astr = _objc_msg(
            objc, ctypes.c_void_p, _objc_msg(objc, ctypes.c_void_p, objc.objc_getClass(b"NSAttributedString"), b"alloc"),
            b"initWithString:attributes:", (ctypes.c_void_p, ctypes.c_void_p), _ns_string(objc, text), attrs,
        )
        ct_line = ct.CTLineCreateWithAttributedString(astr)
        w = float(ct.CTLineGetTypographicBounds(ct_line, None, None, None))
        cf.CFRelease(ct_line)
        _objc_msg(objc, None, astr, b"release")
        return w
    finally:
        _objc_msg(objc, None, pool, b"drain")


def _ct_composite_text_runs(
    canvas_rgb: Image.Image,
    runs: list[tuple[int, float, float, str, tuple[int, int, int]]],
) -> torch.Tensor:
    """Draw styled CoreText lines (full Unicode fallback + combining stacks) onto a PIL RGB canvas."""
    w, h = canvas_rgb.size
    rgba_im = canvas_rgb.convert("RGBA")
    raw_ba = bytearray(rgba_im.tobytes())
    if not runs:
        t0 = torch.frombuffer(raw_ba, dtype=torch.uint8).view(1, h, w, 4)
        return t0[:, :, :, :3].contiguous()
    objc, cg, cf, ct, k_font, k_fg = _get_vision_bindings()
    buf_t = ctypes.c_ubyte * len(raw_ba)
    c_buf = buf_t.from_buffer(raw_ba)
    pool = _objc_msg(objc, ctypes.c_void_p, _objc_msg(objc, ctypes.c_void_p, objc.objc_getClass(b"NSAutoreleasePool"), b"alloc"), b"init")
    cs = cg.CGColorSpaceCreateDeviceRGB()
    ctx = cg.CGBitmapContextCreate(c_buf, w, h, 8, w * 4, cs, 1 | (4 << 12))
    color_cache: dict[tuple[int, int, int], int] = {}
    try:
        for font_ref, x_px, baseline_top_y, text, rgb in runs:
            if not text:
                continue
            cg_col = color_cache.get(rgb)
            if cg_col is None:
                cg_col = cg.CGColorCreateGenericRGB(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)
                color_cache[rgb] = cg_col
            attrs = _objc_msg(objc, ctypes.c_void_p, objc.objc_getClass(b"NSMutableDictionary"), b"dictionary")
            _objc_msg(objc, None, attrs, b"setObject:forKey:", (ctypes.c_void_p, ctypes.c_void_p), font_ref, k_font)
            _objc_msg(objc, None, attrs, b"setObject:forKey:", (ctypes.c_void_p, ctypes.c_void_p), cg_col, k_fg)
            astr = _objc_msg(
                objc, ctypes.c_void_p, _objc_msg(objc, ctypes.c_void_p, objc.objc_getClass(b"NSAttributedString"), b"alloc"),
                b"initWithString:attributes:", (ctypes.c_void_p, ctypes.c_void_p), _ns_string(objc, text), attrs,
            )
            ct_line = ct.CTLineCreateWithAttributedString(astr)
            cg.CGContextSetTextPosition(ctx, float(x_px), float(h) - float(baseline_top_y))
            ct.CTLineDraw(ct_line, ctx)
            cf.CFRelease(ct_line)
            _objc_msg(objc, None, astr, b"release")
    finally:
        for cg_col in color_cache.values():
            cf.CFRelease(cg_col)
        cg.CGContextRelease(ctx)
        cg.CGColorSpaceRelease(cs)
        _objc_msg(objc, None, pool, b"drain")
    rgba_t = torch.frombuffer(raw_ba, dtype=torch.uint8).view(1, h, w, 4)
    return rgba_t[:, :, :, :3].clone()


def _is_cjk_or_fullwidth(ch: str) -> bool:
    o = ord(ch)
    return (0x2E80 <= o <= 0x9FFF) or (0xF900 <= o <= 0xFAFF) or (0xFF01 <= o <= 0xFF60)


def _join_vision_row_segments(segs: list[tuple[float, str]]) -> str:
    ordered = [s.strip() for _, s in sorted(segs, key=lambda p: p[0]) if s.strip()]
    if not ordered:
        return ""
    acc = ordered[0]
    for nxt in ordered[1:]:
        if acc and nxt and _is_cjk_or_fullwidth(acc[-1]) and _is_cjk_or_fullwidth(nxt[0]):
            acc += nxt
        else:
            acc += " " + nxt
    return " ".join(acc.split())


def _supported_vision_languages(objc) -> frozenset[str]:
    global _SUPPORTED_VISION_LANGS
    if _SUPPORTED_VISION_LANGS is not None:
        return _SUPPORTED_VISION_LANGS
    req = _objc_msg(objc, ctypes.c_void_p, _objc_msg(objc, ctypes.c_void_p, objc.objc_getClass(b"VNRecognizeTextRequest"), b"alloc"), b"init")
    err = ctypes.c_void_p(0)
    arr = _objc_msg(objc, ctypes.c_void_p, req, b"supportedRecognitionLanguagesAndReturnError:", (ctypes.POINTER(ctypes.c_void_p),), ctypes.byref(err))
    cnt = _objc_msg(objc, ctypes.c_ulong, arr, b"count") if arr else 0
    langs: set[str] = set()
    for i in range(cnt):
        u8 = _objc_msg(objc, ctypes.c_char_p, _objc_msg(objc, ctypes.c_void_p, arr, b"objectAtIndex:", (ctypes.c_ulong,), i), b"UTF8String")
        if u8:
            langs.add(ctypes.string_at(u8).decode("utf-8", errors="replace"))
    _objc_msg(objc, None, req, b"release")
    _SUPPORTED_VISION_LANGS = frozenset(langs) if langs else frozenset({"en-US"})
    return _SUPPORTED_VISION_LANGS


def _vision_ocr_boxes_u8(
    bw_u8: torch.Tensor,
    *,
    languages: tuple[str, ...] = DEFAULT_VISION_LANGUAGES,
    auto_detect_language: bool = True,
) -> list[StageOcrBox]:
    h, w = int(bw_u8.shape[0]), int(bw_u8.shape[1])
    if h == 0 or w == 0:
        return []
    objc, cg, _, _, _, _ = _get_vision_bindings()
    msg = lambda restype, obj, sel_b, argtypes=(), *args: _objc_msg(objc, restype, obj, sel_b, argtypes, *args)

    rgba = torch.stack((bw_u8, bw_u8, bw_u8, torch.full_like(bw_u8, 255)), dim=-1).contiguous()
    raw = ctypes.create_string_buffer(bytes(rgba.view(-1).tolist()))
    pool = msg(ctypes.c_void_p, msg(ctypes.c_void_p, objc.objc_getClass(b"NSAutoreleasePool"), b"alloc"), b"init")
    cs = cg.CGColorSpaceCreateDeviceRGB()
    prov = cg.CGDataProviderCreateWithData(None, raw, w * h * 4, None)
    cg_img = cg.CGImageCreate(w, h, 8, 32, w * 4, cs, 1 | (4 << 12), prov, None, False, 0)
    boxes_out: list[StageOcrBox] = []
    try:
        supported = _supported_vision_languages(objc)
        chosen = [lg for lg in languages if lg in supported] or ["en-US"]
        req = msg(ctypes.c_void_p, msg(ctypes.c_void_p, objc.objc_getClass(b"VNRecognizeTextRequest"), b"alloc"), b"init")
        msg(None, req, b"autorelease")
        msg(None, req, b"setRecognitionLevel:", (ctypes.c_long,), 0)
        msg(None, req, b"setUsesLanguageCorrection:", (ctypes.c_bool,), False)
        msg(None, req, b"setAutomaticallyDetectsLanguage:", (ctypes.c_bool,), bool(auto_detect_language))
        lang_arr = msg(ctypes.c_void_p, objc.objc_getClass(b"NSMutableArray"), b"array")
        for lg in chosen:
            msg(None, lang_arr, b"addObject:", (ctypes.c_void_p,), _ns_string(objc, lg))
        msg(None, req, b"setRecognitionLanguages:", (ctypes.c_void_p,), lang_arr)
        msg(None, req, b"setMinimumTextHeight:", (ctypes.c_float,), 0.002)
        ns_dict = msg(ctypes.c_void_p, objc.objc_getClass(b"NSDictionary"), b"dictionary")
        hdl = msg(ctypes.c_void_p, msg(ctypes.c_void_p, objc.objc_getClass(b"VNImageRequestHandler"), b"alloc"), b"initWithCGImage:options:", (ctypes.c_void_p, ctypes.c_void_p), cg_img, ns_dict)
        msg(None, hdl, b"autorelease")
        arr = msg(ctypes.c_void_p, objc.objc_getClass(b"NSArray"), b"arrayWithObject:", (ctypes.c_void_p,), req)
        err = ctypes.c_void_p(0)
        ok = msg(ctypes.c_bool, hdl, b"performRequests:error:", (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), arr, ctypes.byref(err))
        if ok:
            res = msg(ctypes.c_void_p, req, b"results")
            cnt = msg(ctypes.c_ulong, res, b"count") if res else 0
            for idx in range(cnt):
                obs = msg(ctypes.c_void_p, res, b"objectAtIndex:", (ctypes.c_ulong,), idx)
                bb = msg(_CGRect, obs, b"boundingBox")
                cands = msg(ctypes.c_void_p, obs, b"topCandidates:", (ctypes.c_ulong,), 1)
                if cands and msg(ctypes.c_ulong, cands, b"count") > 0:
                    cand = msg(ctypes.c_void_p, cands, b"objectAtIndex:", (ctypes.c_ulong,), 0)
                    conf = float(msg(ctypes.c_float, cand, b"confidence"))
                    utf8 = msg(ctypes.c_char_p, msg(ctypes.c_void_p, cand, b"string"), b"UTF8String")
                    if utf8:
                        s = ctypes.string_at(utf8).decode("utf-8", errors="replace").strip()
                        if s:
                            x0 = bb.origin.x * float(w)
                            x1 = (bb.origin.x + bb.size.w) * float(w)
                            y0 = (1.0 - (bb.origin.y + bb.size.h)) * float(h)
                            y1 = (1.0 - bb.origin.y) * float(h)
                            boxes_out.append(StageOcrBox(x0, y0, x1, y1, conf, s))
    finally:
        cg.CGImageRelease(cg_img)
        cg.CGDataProviderRelease(prov)
        cg.CGColorSpaceRelease(cs)
        msg(None, pool, b"drain")
    return boxes_out


def _group_boxes_into_lines(boxes: list[StageOcrBox]) -> list[str]:
    if not boxes:
        return []
    items = sorted(
        ((0.5 * (b.y0_px + b.y1_px), max(10.0, b.y1_px - b.y0_px), b.x0_px, b.text) for b in boxes),
        key=lambda t: t[0],
    )
    rows: list[list] = []
    for y_px, h_px, x_px, s in items:
        if rows and abs(y_px - rows[-1][0]) < 0.52 * min(h_px, rows[-1][1]):
            rows[-1][2].append((x_px, s))
        else:
            rows.append([y_px, h_px, [(x_px, s)]])
    out: list[str] = []
    for _, _, segs in rows:
        clean = _join_vision_row_segments(segs)
        if clean:
            out.append(clean)
    return out


def _vision_ocr_tile_u8(
    bw_u8: torch.Tensor,
    *,
    languages: tuple[str, ...] = DEFAULT_VISION_LANGUAGES,
    auto_detect_language: bool = True,
) -> list[str]:
    return _group_boxes_into_lines(
        _vision_ocr_boxes_u8(bw_u8, languages=languages, auto_detect_language=auto_detect_language)
    )


def _build_ocr_ink_sheet(
    rgb_u8: torch.Tensor,
    y_spans: tuple[tuple[int, int], ...] | None,
    x_span: tuple[int, int] | None,
) -> torch.Tensor:
    if rgb_u8.numel() == 0:
        return torch.empty((0, 0), dtype=torch.uint8)
    img_t = rgb_u8[0] if rgb_u8.ndim == 4 else rgb_u8
    if img_t.numel() == 0:
        return torch.empty((0, 0), dtype=torch.uint8)
    h, w = int(img_t.shape[0]), int(img_t.shape[1])
    x0, x1 = (max(0, x_span[0]), min(w, x_span[1])) if x_span is not None else (0, w)
    spans = y_spans if y_spans is not None else ((0, h),)
    strips: list[torch.Tensor] = []
    spacer = torch.full((24, max(1, x1 - x0)), 255, dtype=torch.uint8)
    for y0, y1 in spans:
        ya, yb = max(0, int(y0)), min(h, int(y1))
        if yb > ya and x1 > x0:
            strips.append(spacer)
            strips.append(_project_region_to_ink_u8(img_t[ya:yb, x0:x1, :3]))
    if not strips:
        return torch.empty((0, 0), dtype=torch.uint8)
    strips.append(spacer)
    return torch.cat(strips, dim=0)


def vision_ocr_rgb_tensor(
    rgb_u8: torch.Tensor,
    *,
    y_spans: tuple[tuple[int, int], ...] | None = None,
    x_span: tuple[int, int] | None = None,
    raw_luma: bool = False,
    languages: tuple[str, ...] = DEFAULT_VISION_LANGUAGES,
    auto_detect_language: bool = True,
) -> tuple[str, tuple[str, ...], float]:
    """In-process Apple Vision (VNRecognizeTextRequest on ANE/GPU) over gutter-normalized or raw-luma tiles."""
    t0 = time.perf_counter()
    if raw_luma:
        img_t = rgb_u8[0] if rgb_u8.ndim == 4 else rgb_u8
        if img_t.numel() == 0:
            return "", (), 0.0
        c3 = img_t[:, :, :3].to(torch.int32)
        bw = ((77 * c3[:, :, 0] + 150 * c3[:, :, 1] + 29 * c3[:, :, 2]) >> 8).clamp(0, 255).to(torch.uint8)
        bw = bw.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1).contiguous()
    else:
        bw = _build_ocr_ink_sheet(rgb_u8, y_spans, x_span)
    if bw.numel() == 0:
        return "", (), 0.0
    all_lines: list[str] = []
    for tile in (_split_ink_tiles(bw, max_tile_h=960) if not raw_luma else (bw,)):
        all_lines.extend(_vision_ocr_tile_u8(tile, languages=languages, auto_detect_language=auto_detect_language))
    tup = tuple(all_lines)
    return "\n".join(tup), tup, (time.perf_counter() - t0) * 1000.0


def tesseract_ocr_rgb_tensor(
    rgb_u8: torch.Tensor,
    *,
    y_spans: tuple[tuple[int, int], ...] | None = None,
    x_span: tuple[int, int] | None = None,
    tesseract_bin: str = "/opt/homebrew/bin/tesseract",
) -> tuple[str, tuple[str, ...], float]:
    """Tesseract 5.5 LSTM OCR fallback over the same gutter-normalized ink projection."""
    t0 = time.perf_counter()
    bw = _build_ocr_ink_sheet(rgb_u8, y_spans, x_span)
    if bw.numel() == 0:
        return "", (), 0.0
    pil_l = Image.frombytes("L", (int(bw.shape[1]), int(bw.shape[0])), bytes(bw.contiguous().view(-1).tolist()))
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        pil_l.save(tf.name)
        proc = subprocess.run(
            [tesseract_bin, tf.name, "stdout", "--oem", "1", "--psm", "6", "-l", "eng"],
            capture_output=True, text=True, check=False, timeout=15,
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
            v_del, v_ins, v_sub = prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost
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
    exp_words, rec_words = exp_flat.split(), rec_flat.split()
    w_ed = _levenshtein_seq(exp_words, rec_words)
    return OcrMetrics(
        char_edits=c_ed,
        char_total=len(exp_flat),
        cer=c_ed / float(max(1, len(exp_flat))),
        word_edits=w_ed,
        word_total=len(exp_words),
        wer=w_ed / float(max(1, len(exp_words))),
        exact_chars=(c_ed == 0),
        exact_lines=(exp_norm_lines == rec_norm_lines),
        recognized_text="\n".join(rec_norm_lines),
        expected_text="\n".join(exp_norm_lines),
        ocr_ms=round(ocr_ms, 2),
    )


def _strip_combining_base(cluster: str) -> str:
    nfd = unicodedata.normalize("NFD", cluster)
    base = "".join(ch for ch in nfd if unicodedata.combining(ch) == 0 and unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    return base or cluster[:1]


def _align_pairs(a: list[str], b: list[str]) -> list[tuple[str, str | None]]:
    """Optimal Levenshtein alignment returning (expected_token, matched_recognized_token_or_None) per a[i]."""
    n, m = len(a), len(b)
    if n == 0:
        return []
    if m == 0:
        return [(tok, None) for tok in a]
    # Compact op table: 0=match/sub, 1=del(a), 2=ins(b)
    ops = [bytearray(m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        ops[0][j] = 2
    prev = list(range(m + 1))
    cur = [0] * (m + 1)
    for i in range(1, n + 1):
        cur[0] = i
        ops[i][0] = 1
        ai = a[i - 1]
        ai_base = _strip_combining_base(ai)
        row_op = ops[i]
        for j in range(1, m + 1):
            bj = b[j - 1]
            # Prefer aligning clusters that share the same base letter on substitution ties
            sub_cost = 0 if ai == bj else (1 if ai_base == _strip_combining_base(bj) else 1)
            v_sub = prev[j - 1] + (0 if ai == bj else 1)
            v_del = prev[j] + 1
            v_ins = cur[j - 1] + 1
            best = v_sub
            op = 0
            if v_del < best or (v_del == best and ai != bj and ai_base != _strip_combining_base(bj)):
                best, op = v_del, 1
            if v_ins < best:
                best, op = v_ins, 2
            cur[j] = best
            row_op[j] = op
        prev, cur = cur, prev
    aligned: list[tuple[str, str | None]] = [("", None)] * n
    i, j = n, m
    while i > 0 or j > 0:
        op = ops[i][j] if i >= 0 and j >= 0 else (1 if i > 0 else 2)
        if i > 0 and j > 0 and op == 0:
            aligned[i - 1] = (a[i - 1], b[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 1):
            aligned[i - 1] = (a[i - 1], None)
            i -= 1
        else:
            j -= 1
    return aligned


def utf8_quirk_ocr_metrics(
    expected_lines: tuple[str, ...],
    recognized_lines: tuple[str, ...],
    ocr_ms: float = 0.0,
) -> Utf8QuirkOcrMetrics:
    """End-to-end UTF-8 byte, codepoint, NFKC, grapheme-cluster, and stratified 2B/3B/2CP/3CP quirk OCR metrics."""
    exp_norm = " ".join(" ".join(ln.split()) for ln in expected_lines if ln.strip())
    rec_norm = " ".join(" ".join(ln.split()) for ln in recognized_lines if ln.strip())

    exp_bytes = list(exp_norm.encode("utf-8"))
    rec_bytes = list(rec_norm.encode("utf-8"))
    b_ed = _levenshtein_seq(exp_bytes, rec_bytes)

    cp_ed = _levenshtein_seq(exp_norm, rec_norm)
    exp_nfkc = " ".join(unicodedata.normalize("NFKC", exp_norm).split())
    rec_nfkc = " ".join(unicodedata.normalize("NFKC", rec_norm).split())
    nfkc_ed = _levenshtein_seq(exp_nfkc, rec_nfkc)

    exp_cl = segment_unicode_graphemes(exp_norm)
    rec_cl = segment_unicode_graphemes(rec_norm)
    g_ed = _levenshtein_seq(exp_cl, rec_cl)

    exp_w, rec_w = exp_norm.split(), rec_norm.split()
    w_ed = _levenshtein_seq(exp_w, rec_w)

    # Codepoint-level stratified recall for 1-byte ASCII, 2-byte UTF-8, 3-byte UTF-8, and non-alpha quirk chars
    cp_pairs = _align_pairs(list(exp_norm), list(rec_norm))
    a1_tot = a1_hit = b2_tot = b2_hit = b3_tot = b3_hit = qk_tot = qk_hit = 0
    for ech, rch in cp_pairs:
        o = ord(ech)
        matched = (rch == ech) or (
            rch is not None and unicodedata.normalize("NFKC", rch) == unicodedata.normalize("NFKC", ech)
        )
        if o < 0x80:
            if not ech.isspace():
                a1_tot += 1
                a1_hit += int(matched)
        elif o < 0x800:
            b2_tot += 1
            b2_hit += int(rch == ech)
        else:
            b3_tot += 1
            b3_hit += int(matched)
        if not ech.isspace() and not ech.isalpha():
            qk_tot += 1
            qk_hit += int(matched)

    # Grapheme-cluster stratified recall for 2-codepoint and 3+-codepoint clusters
    cl_pairs = _align_pairs(exp_cl, rec_cl)
    c2_tot = c2_exact = c2_base = c3_tot = c3_exact = c3_base = 0
    for ecl, rcl in cl_pairs:
        if len(ecl) == 2:
            c2_tot += 1
            if rcl is not None:
                if rcl == ecl or unicodedata.normalize("NFC", rcl) == unicodedata.normalize("NFC", ecl):
                    c2_exact += 1
                if _strip_combining_base(rcl).lower() == _strip_combining_base(ecl).lower():
                    c2_base += 1
        elif len(ecl) >= 3:
            c3_tot += 1
            if rcl is not None:
                if rcl == ecl or unicodedata.normalize("NFC", rcl) == unicodedata.normalize("NFC", ecl):
                    c3_exact += 1
                if _strip_combining_base(rcl).lower() == _strip_combining_base(ecl).lower():
                    c3_base += 1

    return Utf8QuirkOcrMetrics(
        byte_edits=b_ed,
        byte_total=len(exp_bytes),
        ber=round(b_ed / float(max(1, len(exp_bytes))), 6),
        codepoint_edits=cp_ed,
        codepoint_total=len(exp_norm),
        cer=round(cp_ed / float(max(1, len(exp_norm))), 6),
        nfkc_edits=nfkc_ed,
        nfkc_total=len(exp_nfkc),
        nfkc_cer=round(nfkc_ed / float(max(1, len(exp_nfkc))), 6),
        grapheme_edits=g_ed,
        grapheme_total=len(exp_cl),
        gcer=round(g_ed / float(max(1, len(exp_cl))), 6),
        word_edits=w_ed,
        word_total=len(exp_w),
        wer=round(w_ed / float(max(1, len(exp_w))), 6),
        ascii_1b_recall=round(a1_hit / float(max(1, a1_tot)), 6) if a1_tot else 1.0,
        utf8_2b_total=b2_tot,
        utf8_2b_recall=round(b2_hit / float(max(1, b2_tot)), 6) if b2_tot else 1.0,
        utf8_3b_total=b3_tot,
        utf8_3b_recall=round(b3_hit / float(max(1, b3_tot)), 6) if b3_tot else 1.0,
        cluster_2cp_total=c2_tot,
        cluster_2cp_exact_recall=round(c2_exact / float(max(1, c2_tot)), 6) if c2_tot else 1.0,
        cluster_2cp_base_recall=round(c2_base / float(max(1, c2_tot)), 6) if c2_tot else 1.0,
        cluster_3plus_cp_total=c3_tot,
        cluster_3plus_cp_exact_recall=round(c3_exact / float(max(1, c3_tot)), 6) if c3_tot else 1.0,
        cluster_3plus_cp_base_recall=round(c3_base / float(max(1, c3_tot)), 6) if c3_tot else 1.0,
        quirk_symbol_digit_total=qk_tot,
        quirk_symbol_digit_recall=round(qk_hit / float(max(1, qk_tot)), 6) if qk_tot else 1.0,
        exact_chars=(cp_ed == 0),
        ocr_ms=round(ocr_ms, 2),
    )


def _prepare_swf_catalog(candidate_strings: tuple[str, ...] | list[str]) -> list[str]:
    seen: set[str] = set()
    catalog: list[str] = []
    for raw in candidate_strings:
        if not raw:
            continue
        cleaned = _AVM_STATE_PREFIX_RE.sub("", raw.strip()).strip()
        if not cleaned or cleaned.lower() in _OFFSTAGE_AUTHORING_STRINGS:
            continue
        flat = " ".join(cleaned.split())
        if flat and flat not in seen:
            seen.add(flat)
            catalog.append(flat)
        for sub in cleaned.splitlines():
            s_flat = " ".join(_AVM_STATE_PREFIX_RE.sub("", sub.strip()).split())
            if len(s_flat) >= 3 and s_flat.lower() not in _OFFSTAGE_AUTHORING_STRINGS and s_flat not in seen:
                seen.add(s_flat)
                catalog.append(s_flat)
    return catalog


def _best_catalog_snap(observed: str, catalog: list[str], min_sim: float = 0.62) -> tuple[str, float]:
    obs = " ".join(observed.split()).strip()
    if not obs or not catalog:
        return obs, 0.0
    obs_low = obs.lower()
    n_obs = len(obs_low)
    best_cand = obs
    best_sim = 0.0
    for cand in catalog:
        n_c = len(cand)
        if n_c < max(2, int(n_obs * 0.62)) or n_c > int(n_obs * 1.48) + 3:
            continue
        c_low = cand.lower()
        if c_low == obs_low:
            return cand, 1.0
        dist = _levenshtein_seq(obs_low, c_low)
        sim = 1.0 - (dist / float(max(n_obs, n_c)))
        if sim > best_sim:
            best_sim = sim
            if sim >= min_sim:
                best_cand = cand
    return (best_cand, best_sim) if best_sim >= min_sim else (obs, best_sim)


def _clean_hud_counter(text: str) -> str:
    """Strip single leading icon glyph attached to comma-grouped numeric HUD counters (e.g. '#9,413,612' -> '9,413,612')."""
    m = re.match(r"^[^0-9A-Za-z]?([A-Za-z#]?\s*)(\d{1,3}(?:,\d{3})+)$", text.strip())
    if m:
        return m.group(2)
    return text.strip()


def ground_stage_text_to_image(
    stage_rgb_u8: torch.Tensor | None,
    candidate_strings: tuple[str, ...] | list[str] = (),
) -> tuple[str, tuple[str, ...]]:
    """Ground surfaced stage text strictly to text literally visible in `stage_rgb_u8`.

    Returns `(grounded_text, raw_filtered_ocr_lines)`:
      - Always `("", ())` when `stage_rgb_u8` is absent or visually contains no real text.
      - Rejects corner speaker/mute icon arcs (`x <= 56` in top/bottom 44px) and low-confidence
        single-token pixel-art texture hits unmatched to `candidate_strings`.
      - Snaps visually verified OCR lines/blocks to exact `candidate_strings` entries when
        normalized edit similarity >= 0.62 (preserving exact typing quirks), and otherwise
        emits the literal OCR text present in the image buffer.
    """
    if stage_rgb_u8 is None or stage_rgb_u8.numel() == 0:
        return "", ()
    img_t = stage_rgb_u8[0] if stage_rgb_u8.ndim == 4 else stage_rgb_u8
    if img_t.numel() == 0:
        return "", ()
    orig_h, orig_w = int(img_t.shape[0]), int(img_t.shape[1])
    c3 = img_t[:, :, :3].to(torch.int32)
    bw = ((77 * c3[:, :, 0] + 150 * c3[:, :, 1] + 29 * c3[:, :, 2]) >> 8).clamp(0, 255).to(torch.uint8)
    bw2 = bw.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1).contiguous()

    catalog = _prepare_swf_catalog(candidate_strings)
    # Require actual Hiragana/Katakana/CJK ideographs (exclude U+3000..U+303F punctuation like '・')
    has_cjk = any(0x3040 <= ord(ch) <= 0x9FFF for s in catalog for ch in s)
    langs = ("en-US", "ja-JP") if has_cjk else ("en-US",)
    raw_boxes = _vision_ocr_boxes_u8(bw2, languages=langs, auto_detect_language=has_cjk)
    if not raw_boxes:
        return "", ()

    kept_boxes: list[StageOcrBox] = []
    for b in raw_boxes:
        # Map 2x upscaled coordinates back to original stage pixels
        x0, y0, x1, y1 = b.x0_px * 0.5, b.y0_px * 0.5, b.x1_px * 0.5, b.y1_px * 0.5
        txt = _clean_hud_counter(b.text)
        if not txt:
            continue
        # 1. Top-left / bottom-left speaker-volume icon arcs ('40', '48', 'H')
        in_corner_icon = (x1 <= 60.0) and (y1 <= 46.0 or y0 >= float(orig_h - 46))
        if in_corner_icon and len(txt) <= 3:
            continue
        alnum = "".join(ch for ch in txt if ch.isalnum())
        if not alnum:
            continue
        is_structured_num = bool(re.match(r"^\d+(?:,\d{3})+%?$", txt))
        _, cat_sim = _best_catalog_snap(txt, catalog, min_sim=0.58)
        # 2. Low-confidence pixel-art texture noise with no catalog match (single- or multi-token)
        if not is_structured_num and cat_sim < 0.58:
            if b.confidence < 0.48:
                continue
            if " " not in txt and (len(alnum) <= 2 or (len(alnum) <= 4 and b.confidence < 0.65)):
                continue
        kept_boxes.append(b._replace(text=txt))

    raw_lines = tuple(_group_boxes_into_lines(kept_boxes))
    if not raw_lines:
        return "", ()

    joined_obs = " ".join(raw_lines)
    snapped_block, block_sim = _best_catalog_snap(joined_obs, catalog, min_sim=0.62)
    if block_sim >= 0.62:
        return snapped_block, raw_lines

    grounded_lines: list[str] = []
    for ln in raw_lines:
        snapped_ln, _ = _best_catalog_snap(ln, catalog, min_sim=0.64)
        grounded_lines.append(snapped_ln)
    return "\n".join(grounded_lines), raw_lines


def audit_stage_text_grounding(
    epochs: tuple | list,
    candidate_strings: tuple[str, ...] | list[str] = (),
) -> StageGroundingAudit:
    """Measure bi-directional grounding between each epoch's literal `stage_rgb_u8` and `surfaced_text`."""
    n_tot = len(epochs)
    n_img = n_present = n_absent = n_unbacked = n_halluc = n_missed = 0
    agreements: list[float] = []

    for ep in epochs:
        s_txt = " ".join(str(getattr(ep, "surfaced_text", "") or "").split()).strip()
        rgb = getattr(ep, "stage_rgb_u8", None)
        if rgb is None or rgb.numel() == 0:
            if s_txt:
                n_unbacked += 1
            continue
        n_img += 1
        _, raw_lines = ground_stage_text_to_image(rgb, candidate_strings)
        vis_txt = " ".join(" ".join(ln.split()) for ln in raw_lines).strip()
        vis_alnum = sum(1 for ch in vis_txt if ch.isalnum())
        if vis_alnum == 0:
            n_absent += 1
            if s_txt:
                n_halluc += 1
        else:
            n_present += 1
            if not s_txt:
                if vis_alnum >= 4:
                    n_missed += 1
            else:
                d = _levenshtein_seq(s_txt.lower(), vis_txt.lower())
                sim = 1.0 - (d / float(max(len(s_txt), len(vis_txt), 1)))
                agreements.append(max(0.0, sim))

    mean_ag = round(sum(agreements) / len(agreements), 6) if agreements else 1.0
    return StageGroundingAudit(
        total_epochs=n_tot,
        image_epochs=n_img,
        text_present_epochs=n_present,
        text_absent_epochs=n_absent,
        unbacked_text_epochs=n_unbacked,
        hallucinated_on_blank_epochs=n_halluc,
        missed_visible_text_epochs=n_missed,
        mean_visual_text_agreement=mean_ag,
    )
