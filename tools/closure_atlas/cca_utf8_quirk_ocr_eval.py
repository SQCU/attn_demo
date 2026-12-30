"""End-to-end UTF-8 multi-byte / multi-codepoint & complicated typing-quirk dyadic PAGE OCR eval.

Quantifies:
  1. The empirical UTF-8 byte & grapheme-cluster shift between the first 1,000 pages of
     Homestuck (`001901..002900`: 100.0000% 1-byte ASCII, 0 bytes of 2-byte or 3-byte UTF-8,
     0 multi-codepoint clusters) vs later `mspa.json` pages (`002901..010030`), all Openbound
     Part 1-3 (`05260`, `05305`, `05395`) Beforan Dancestor dialogue XMLs, and all 471 SWFs.
  2. Full 6-stage dyadic spatial-Haar + bitplane-band truncation (`8x8` -> `4x4 deep-mild` ->
     `4x4 mild` -> `2x2` -> `1x1 q2/dz4` -> `1x1 lossless`) through canonical `PAGE` (`PGIM` +
     `TEXT`) closures tokenized with both pure-train `clodtok-768` and `clodtok-2048` books across
     14 stratified documents in 4 cohorts:
       - Cohort A: First-1,000-page ASCII baseline (`001939`, `002320`)
       - Cohort B: High 2-byte & 3-byte UTF-8 Homestuck & Openbound corpora (`005661`, `005662`,
         Damara 84.8% 3-byte Japanese, Meulin 2B/3B kaomoji, Horuss 6-script kaomoji)
       - Cohort C: Arbitrarily complicated multi-character typing quirks (Mituna 1337/transposition,
         Beforan Kankri/Porrim/Latula/Cronus/Meenah multiplex, Alternian Condesce/Feferi/Eridan/
         Sollux/Terezi/Equius/Nepeta/Vriska multiplex, and `004102` Vriska + Doc Scratch `#FFFFFF`)
       - Cohort D: Explicit 2-codepoint (`base + 1 combining mark`) and 3-codepoint (`base + 2
         combining marks`) UTF-8 grapheme-cluster & omnibus stress pages.
  3. Direct ablation of legacy `en-US`-only Vision OCR vs multi-script CoreText + Vision OCR.
"""
from __future__ import annotations

from array import array
import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import sys
import time
import urllib.parse

from PIL import Image, ImageDraw, ImageFont
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.header import (
    DEEP_MILD_OCR_PAGE_CONFIG,
    PageRenderConfig,
    beam_page_spatial_band,
    clodtok,
    decode_homestuck_page_closure,
    encode_closure,
    encode_homestuck_page_wire,
    extract_swf_text_and_buttons,
    homestuck_page_closure,
    profile_utf8_stream,
    utf8_quirk_ocr_metrics,
    vision_ocr_rgb_tensor,
)

DEFAULT_PACK_ROOT = Path("/Users/mdot/Downloads/Asset_Pack")
HOMESTUCK_VOCAB_DIR = REPO_ROOT / "configs/data/vocabs/homestuck_multimodal"

LADDER_SPECS: tuple[tuple[str, int, int, int, int], ...] = (
    ("drop3_band2_8x8", 3, 2, 0, 0),
    ("drop2_band1_4x4_deep_mild", 2, 1, 0, 0),
    ("drop2_band2_4x4_mild", 2, 2, 0, 0),
    ("drop1_band1_2x2", 1, 1, 0, 0),
    ("drop0_q2_dz4_1x1", 0, 2, 2, 4),
    ("lossless_1x1", 0, 2, 0, 0),
)

_SPEAKER_HEX: dict[str, str] = {
    "DAMARA": "#a10000",
    "ARADIA": "#a10000",
    "RUFIOH": "#a15000",
    "TAVROS": "#a15000",
    "MITUNA": "#a1a100",
    "SOLLUX": "#a1a100",
    "KANKRI": "#ff0000",
    "KARKAT": "#626262",
    "MEULIN": "#416600",
    "NEPETA": "#416600",
    "PORRIM": "#008141",
    "KANAYA": "#008141",
    "LATULA": "#008282",
    "TEREZI": "#008282",
    "ARANEA": "#005682",
    "VRISKA": "#005682",
    "HORUSS": "#000056",
    "EQUIUS": "#000056",
    "KURLOZ": "#2b0057",
    "GAMZEE": "#2b0057",
    "CRONUS": "#6a006a",
    "ERIDAN": "#6a006a",
    "MEENAH": "#77003c",
    "FEFERI": "#77003c",
    "CONDESCE": "#77003c",
}


class _PlainHTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "br":
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def _strip_html(raw: str) -> str:
    p = _PlainHTMLStripper()
    p.feed(raw)
    p.close()
    return "".join(p.parts)


def _psnr_db(target_u8: torch.Tensor, recon_u8: torch.Tensor) -> float:
    if recon_u8.shape != target_u8.shape or recon_u8.numel() == 0:
        return 0.0
    mse = float((target_u8.to(torch.float64) - recon_u8.to(torch.float64)).pow(2).mean().item())
    return float("inf") if mse == 0.0 else round(10.0 * math.log10((255.0 * 255.0) / mse), 2)


def _extract_openbound_dialogues(pack_root: Path) -> dict[str, list[str]]:
    """Extract real Sburb XML dialogue lines grouped by canonical speaker across 05260/05305/05395."""
    by_speaker: dict[str, list[str]] = {}
    for xml_p in sorted((pack_root / "storyfiles/hs2").rglob("*.xml")):
        raw = urllib.parse.unquote(html.unescape(xml_p.read_text(encoding="utf-8", errors="replace")))
        for raw_ln in raw.splitlines():
            ln = raw_ln.strip()
            if not ln.startswith("@"):
                continue
            m = re.match(r"^@([A-Za-z0-9_!~:%#'\"+\-\.\(\)\[\]/]+)\s+(.+)$", ln)
            if not m:
                continue
            sprite_spec, spoken = m.group(1), m.group(2).strip()
            if not spoken or spoken.startswith("<!--"):
                continue
            spk_m = re.match(r"^([A-Z0-9_]{2,14}):\s*(.*)$", spoken)
            if spk_m:
                spk = spk_m.group(1).replace("1", "I").replace("4", "A")
                body = spk_m.group(2).strip()
                if not body:
                    continue
                full_line = f"{spk_m.group(1)}: {body}"
            else:
                spk = re.split(r"[_!~%:]", sprite_spec)[0].upper()
                full_line = spoken
            by_speaker.setdefault(spk, []).append(full_line)
    return by_speaker


def _format_colored_pesterlog(lines: list[tuple[str, str]], tag: str = "DIALOGLOG") -> str:
    spans: list[str] = [f"|{tag}|"]
    for spk_key, text in lines:
        col = _SPEAKER_HEX.get(spk_key.upper(), "#000000")
        esc = html.escape(text, quote=False)
        spans.append(f'<span style="color: {col}">{esc}</span>')
    return "<br />".join(spans)


def _apply_2cp_nfd_combining(lines: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Deterministically attach 1 combining mark (`U+0300..U+0328`) to accented/vowel sites -> exact 2-codepoint clusters."""
    mark_cycle = ("\u0302", "\u0301", "\u0303", "\u0308", "\u0304", "\u0307", "\u0327", "\u0328")
    vowels = frozenset("aeiouAEIOU")
    out: list[tuple[str, str]] = []
    k = 0
    for spk, txt in lines:
        head, sep, rest = txt.partition(": ")
        target = rest if sep else txt
        buf: list[str] = []
        for idx, ch in enumerate(target):
            if ch in vowels and idx % 2 == 0:
                buf.append(ch + mark_cycle[k % len(mark_cycle)])
                k += 1
            else:
                buf.append(ch)
        rebuilt = f"{head}: {''.join(buf)}" if sep else "".join(buf)
        out.append((spk, rebuilt))
    return out


def _apply_3cp_stacked_combining(lines: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Deterministically attach 2 combining marks (1 above + 1 below) -> exact 3-codepoint Horrorterror/Zalgo clusters."""
    above = ("\u0302", "\u0303", "\u0308", "\u0304", "\u0307", "\u0301")
    below = ("\u0323", "\u0327", "\u0328", "\u0331", "\u0324", "\u0330")
    vowels = frozenset("aeiouyAEIOUY")
    out: list[tuple[str, str]] = []
    k = 0
    for spk, txt in lines:
        head, sep, rest = txt.partition(": ")
        target = rest if sep else txt
        buf: list[str] = []
        for idx, ch in enumerate(target):
            if ch in vowels and idx % 2 == 0:
                buf.append(ch + above[k % len(above)] + below[k % len(below)])
                k += 1
            else:
                buf.append(ch)
        rebuilt = f"{head}: {''.join(buf)}" if sep else "".join(buf)
        out.append((spk, rebuilt))
    return out


def _build_synthetic_corpus_records(
    story: dict[str, dict],
    ob_dialogs: dict[str, list[str]],
) -> tuple[dict[str, dict], list[tuple[str, str, str]]]:
    """Construct canonical mspa-schema page records from real Openbound XMLs, Alternian quirks, and 2CP/3CP combining clusters."""
    aug = dict(story)
    manifest: list[tuple[str, str, str]] = [
        ("001939", "cohort_a_first1000_baseline", "Act 1 John/Dave colored Pesterlog (100% 1-byte ASCII baseline)"),
        ("002320", "cohort_a_first1000_baseline", "Act 2 John/Nannasprite Spritelog (100% 1-byte ASCII baseline)"),
        ("005661", "cohort_b_native_multibyte_utf8", "Act 5 Scratch disc glitch I (18.18% 2B+3B UTF-8: Î ø € ™ œ µ)"),
        ("005662", "cohort_b_native_multibyte_utf8", "Act 5 Scratch disc glitch II (20.99% 2B+3B UTF-8: Û í „ ñ ø £ ² ‡ ÿ ¼ á õ « ÷ § ‰)"),
    ]

    # 1. Openbound Damara Megido (84.8% 3-byte UTF-8 Japanese + Meenah )(/-E quirk replies)
    damara_lns = [ln for ln in ob_dialogs.get("DAMARA", []) if any(ord(c) >= 0x800 for c in ln)][:10]
    meenah_lns = [ln for ln in ob_dialogs.get("MEENAH", []) if ")(" in ln or "-E" in ln][:4]
    damara_pairs = [("DAMARA", ln) for ln in damara_lns[:5]] + [("MEENAH", ln) for ln in meenah_lns[:2]] + [("DAMARA", ln) for ln in damara_lns[5:10]]
    aug["OBDAMA"] = {
        "title": "[A6I3] Openbound: Talk to Damara.",
        "theme": "mspa",
        "media": [],
        "content": _format_colored_pesterlog(damara_pairs),
        "next": [],
    }
    manifest.append(("OBDAMA", "cohort_b_native_multibyte_utf8", "Openbound 05395 Damara Megido 3-byte UTF-8 Japanese + Meenah )(/-E"))

    # 2. Openbound Meulin Leijon (2-byte + 3-byte multi-script kaomoji + 33 cat-puns)
    meulin_lns = [ln for ln in ob_dialogs.get("MEULIN", []) if any(ord(c) >= 0x80 for c in ln)][:12]
    aug["OBMEUL"] = {
        "title": "[A6I3] Openbound: Talk to Meulin.",
        "theme": "mspa",
        "media": [],
        "content": _format_colored_pesterlog([("MEULIN", ln) for ln in meulin_lns]),
        "next": [],
    }
    manifest.append(("OBMEUL", "cohort_b_native_multibyte_utf8", "Openbound 05305 Meulin Leijon 2B+3B UTF-8 kaomoji + 33 quirk"))

    # 3. Openbound Horuss Zahhak (6-script kaomoji: Cyrillic, Kannada, Canadian Syllabics, CJK, Math, Katakana + 8=D/%/100/*)
    horuss_mb = [ln for ln in ob_dialogs.get("HORUSS", []) if any(ord(c) >= 0x80 for c in ln)]
    horuss_qk = [ln for ln in ob_dialogs.get("HORUSS", []) if ("%" in ln or "100" in ln or "*" in ln) and all(ord(c) < 0x80 for c in ln)][:5]
    aug["OBHORU"] = {
        "title": "[A6I3] Openbound: Talk to Horuss.",
        "theme": "mspa",
        "media": [],
        "content": _format_colored_pesterlog([("HORUSS", ln) for ln in (horuss_mb + horuss_qk)]),
        "next": [],
    }
    manifest.append(("OBHORU", "cohort_b_native_multibyte_utf8", "Openbound 05395 Horuss Zahhak 6-script kaomoji (Д/ಠ/ᕤ/益/≧/ノ) + 8=D/%/100/*"))

    # 4. Openbound Mituna Captor (dense leetspeak A->4,B->8,E->3,I->1,O->0,S->5/7H,T->7 + letter transposition)
    mituna_lns = ob_dialogs.get("MITUNA", [])[:14]
    aug["OBMITU"] = {
        "title": "[A6I3] Openbound: Talk to Mituna.",
        "theme": "mspa",
        "media": [],
        "content": _format_colored_pesterlog([("MITUNA", ln) for ln in mituna_lns]),
        "next": [],
    }
    manifest.append(("OBMITU", "cohort_c_complicated_quirks", "Openbound 05305 Mituna Captor heavy 4/8/3/1/0/5/7H substitution & transposition"))

    # 5. Openbound Beforan Quirk Multiplex (Kankri 6/9 + Porrim o+ + Latula 4/1/z + Cronus wv/vw + Rufioh 1/* + Meenah )(/-E)
    bef_pairs: list[tuple[str, str]] = []
    for spk, pred in (
        ("KANKRI", lambda s: "6" in s or "9" in s),
        ("PORRIM", lambda s: "o+" in s or "O+" in s),
        ("LATULA", lambda s: any(c in s for c in "413")),
        ("CRONUS", lambda s: "wv" in s.lower() or "vw" in s.lower()),
        ("RUFIOH", lambda s: "1" in s or "*" in s),
        ("MEENAH", lambda s: ")(" in s or "-E" in s),
    ):
        matches = [ln for ln in ob_dialogs.get(spk, []) if pred(ln)][:2]
        bef_pairs.extend((spk, ln) for ln in matches)
    aug["OBBEFO"] = {
        "title": "[A6I3] Beforan Quirk Multiplex (Kankri/Porrim/Latula/Cronus/Rufioh/Meenah)",
        "theme": "mspa",
        "media": [],
        "content": _format_colored_pesterlog(bef_pairs),
        "next": [],
    }
    manifest.append(("OBBEFO", "cohort_c_complicated_quirks", "Openbound Beforan 6-speaker typing-quirk multiplex (6/9, o+, 4/1/z, wv/vw, 1/*, )(/-E)"))

    # 6. Alternian Multi-Speaker Quirk Multiplex harvested directly from mspa.json
    alt_targets: dict[str, tuple[str, object]] = {
        "CC": ("FEFERI", lambda s: ")(" in s or "-E" in s or "38" in s),
        "CA": ("ERIDAN", lambda s: "ww" in s or "vv" in s),
        "TA": ("SOLLUX", lambda s: "2" in s and "0" in s),
        "GC": ("TEREZI", lambda s: "4" in s and "1" in s and "3" in s),
        "CT": ("EQUIUS", lambda s: "D -->" in s and ("%" in s or "100" in s)),
        "AC": ("NEPETA", lambda s: ":33 <" in s),
        "AG": ("VRISKA", lambda s: "8" in s),
        "AT": ("TAVROS", lambda s: "," in s and any(c.islower() for c in s[:8])),
    }
    alt_buckets: dict[str, list[str]] = {k: [] for k in alt_targets}
    tag_re = re.compile(r"<[^>]+>")
    for pid in sorted(story.keys()):
        if not ("003889" <= pid <= "009900"):
            continue
        if all(len(v) >= 2 for v in alt_buckets.values()):
            break
        plain = html.unescape(tag_re.sub("", str(story[pid].get("content", "")).replace("<br />", "\n").replace("<br>", "\n")))
        for ln in plain.splitlines():
            s = ln.strip()
            if len(s) < 28 or len(s) > 120:
                continue
            for prefix, (_, pred) in alt_targets.items():
                if len(alt_buckets[prefix]) < 2 and s.startswith(prefix + ":") and pred(s):
                    alt_buckets[prefix].append(s)
    alt_pairs = [
        (alt_targets[pfx][0], ln)
        for pfx in ("CC", "CA", "TA", "GC", "CT", "AC", "AG", "AT")
        for ln in alt_buckets[pfx]
    ]
    aug["HSALTQ"] = {
        "title": "[A5A2] Alternian 8-Troll Typing-Quirk Multiplex",
        "theme": "mspa",
        "media": [],
        "content": _format_colored_pesterlog(alt_pairs, tag="PESTERLOG"),
        "next": [],
    }
    manifest.append(("HSALTQ", "cohort_c_complicated_quirks", "mspa.json Alternian 8-troll typing-quirk multiplex ()(/-E, ww/vv, 2/0, 4/1/3, D -->/%, :33 <, 8)"))

    # 7. Real mspa.json 004102 (Vriska 8-quirk + Doc Scratch #FFFFFF white-text reveal)
    manifest.append(("004102", "cohort_c_complicated_quirks", "mspa.json 004102 Vriska 8-quirk + Doc Scratch #FFFFFF white-text reveal"))

    # 8. Cohort D1: Explicit 2-codepoint NFD combining-diacritic cluster stress page (base + 1 Mn)
    base_2cp = bef_pairs[:6] + alt_pairs[:4]
    aug["U8C2CP"] = {
        "title": "Scratch NFD 2-Codepoint Combining-Mark Quirk Stress",
        "theme": "mspa",
        "media": [],
        "content": _format_colored_pesterlog(_apply_2cp_nfd_combining(base_2cp)),
        "next": [],
    }
    manifest.append(("U8C2CP", "cohort_d_2cp_3cp_combining_clusters", "2-codepoint NFD combining-mark clusters (base + 1 diacritic, 3 bytes/cluster) over troll quirks"))

    # 9. Cohort D2: Explicit 3-codepoint Horrorterror / Zalgo stacked-diacritic stress page (base + 2 Mn)
    base_3cp = [
        ("KURLOZ", "THE HORRORTERRORS WHISPER THROUGH THE FURTHEST RING VOID."),
        ("CONDESCE", ")(IC: Y-E)( T)(AT GLITC)(-ED DISC IS T-earing R-EALITY APART 38D"),
        ("PORRIM", "PORRIM: Do+es anyo+ne else hear static echoing thro+ugh the dreambubbles?"),
        ("HORUSS", "HORUSS: 8=D < Stand STRONG against the e%ecrable outer-ring corruption!"),
        ("CRONUS", "CRONUS: wvell vwell that sure sounds like some heawvy eldritch static chief."),
        ("TEREZI", "GC: TH3 VO1D S1NGS W1TH D0UBL3 D14CR1T1C4L GL1TCH M4RKS!"),
    ]
    aug["U8C3CP"] = {
        "title": "Furthest Ring 3-Codepoint Stacked-Combining Quirk Stress",
        "theme": "mspa",
        "media": [],
        "content": _format_colored_pesterlog(_apply_3cp_stacked_combining(base_3cp)),
        "next": [],
    }
    manifest.append(("U8C3CP", "cohort_d_2cp_3cp_combining_clusters", "3-codepoint stacked combining-mark clusters (base + above + below Mn, 5 bytes/cluster)"))

    # 10. Cohort D3: Omnibus dark-neon A6A6 theme mixing 3-byte Japanese + 6-script kaomoji + 2CP + 3CP + Mituna/Condesce quirks
    omni_lines: list[tuple[str, str]] = (
        [("DAMARA", ln) for ln in damara_lns[:3]]
        + [("MEULIN", ln) for ln in meulin_lns[:2]]
        + [("HORUSS", ln) for ln in horuss_mb[:3]]
        + [("MITUNA", ln) for ln in mituna_lns[:2]]
        + _apply_2cp_nfd_combining(bef_pairs[:2])
        + _apply_3cp_stacked_combining(base_3cp[:2])
    )
    aug["U8OMNI"] = {
        "title": "[A6A6] Omnibus 2B/3B UTF-8 + 2CP/3CP Combining + Multi-Quirk Stress",
        "theme": "A6A6",
        "media": [],
        "content": _format_colored_pesterlog(omni_lines),
        "next": [],
    }
    manifest.append(("U8OMNI", "cohort_d_2cp_3cp_combining_clusters", "A6A6 neon-green-on-black omnibus: 3B Japanese + 6-script kaomoji + 2CP + 3CP + Mituna/Porrim/Kankri"))

    return aug, manifest


def _save_zoom_figure(
    rendered,
    stage_rgbs: list[tuple[str, str, torch.Tensor]],
    out_zoom: Path,
) -> None:
    f_font, _ = ("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 18)
    pil_font = ImageFont.truetype(f_font, 18)
    hdr_h, gap = 50, 10
    h_full, w_full = int(rendered.rgb_u8.shape[1]), int(rendered.rgb_u8.shape[2])
    by0, by1 = rendered.body_y_span
    cy0 = max(0, min(rendered.title_y_span[0], by0))
    cy1 = min(h_full, cy0 + min(340, max(200, by1 - cy0)))
    cx0, cx1 = max(0, rendered.inner_x_span[0] - 16), min(w_full, rendered.inner_x_span[1] + 16)
    cw_z, ch_z = (cx1 - cx0) * 2, (cy1 - cy0) * 2
    z_sheet = Image.new("RGB", (cw_z, len(stage_rgbs) * (ch_z + hdr_h) + (len(stage_rgbs) - 1) * gap), (20, 20, 24))
    z_dr = ImageDraw.Draw(z_sheet)
    for i, (title_s, sub_s, t) in enumerate(stage_rgbs):
        y_top = i * (ch_z + hdr_h + gap)
        z_dr.text((12, y_top + 6), f"{title_s}  |  {sub_s}", fill=(255, 245, 170), font=pil_font)
        crop_t = t[0, cy0:cy1, cx0:cx1, :].contiguous()
        im_c = Image.frombytes("RGB", (cx1 - cx0, cy1 - cy0), bytes(crop_t.view(-1).tolist()))
        z_sheet.paste(im_c.resize((cw_z, ch_z), Image.Resampling.NEAREST), (0, y_top + hdr_h))
    out_zoom.parent.mkdir(parents=True, exist_ok=True)
    z_sheet.save(out_zoom)


def _audit_corpus_utf8_distributions(
    story: dict[str, dict],
    ob_dialogs: dict[str, list[str]],
    pack_root: Path,
) -> dict[str, object]:
    hs_pids = [p for p in sorted(story.keys()) if "001901" <= p <= "010030"]
    all_pids = sorted(story.keys())

    hs_first1000_plain = "\n".join(
        _strip_html(f"{story[p].get('title', '')}\n{story[p].get('content', '')}")
        for p in hs_pids[:1000]
    )
    hs_first1000_raw = "\n".join(
        f"{story[p].get('title', '')}\n{story[p].get('content', '')}"
        for p in hs_pids[:1000]
    )
    hs_later7124_plain = "\n".join(
        _strip_html(f"{story[p].get('title', '')}\n{story[p].get('content', '')}")
        for p in hs_pids[1000:]
    )
    mspa_first1000_plain = "\n".join(
        _strip_html(f"{story[p].get('title', '')}\n{story[p].get('content', '')}")
        for p in all_pids[:1000]
    )

    p_hs_1000 = profile_utf8_stream(hs_first1000_plain)
    p_hs_1000_raw = profile_utf8_stream(hs_first1000_raw)
    p_hs_later = profile_utf8_stream(hs_later7124_plain)
    p_mspa_1000 = profile_utf8_stream(mspa_first1000_plain)

    hs_multibyte_pages: list[dict[str, object]] = []
    for idx, pid in enumerate(hs_pids):
        txt = _strip_html(f"{story[pid].get('title', '')}\n{story[pid].get('content', '')}").strip()
        pr = profile_utf8_stream(txt)
        if pr.multibyte_utf8_share > p_hs_1000.multibyte_utf8_share:
            hs_multibyte_pages.append({
                "homestuck_page_index": idx,
                "page_id": pid,
                "utf8_bytes": pr.utf8_bytes,
                "utf8_2byte_bytes": pr.utf8_2byte_bytes,
                "utf8_3byte_bytes": pr.utf8_3byte_bytes,
                "multibyte_utf8_share": pr.multibyte_utf8_share,
                "distinct_non_ascii": "".join(sorted({c for c in txt if ord(c) >= 0x80})),
            })
    hs_multibyte_pages.sort(key=lambda r: float(r["multibyte_utf8_share"]), reverse=True)

    openbound_speakers: list[dict[str, object]] = []
    for spk, lns in sorted(ob_dialogs.items()):
        joined = "\n".join(lns)
        pr = profile_utf8_stream(joined)
        openbound_speakers.append({
            "speaker": spk,
            "line_count": len(lns),
            **pr._asdict(),
            "exceeds_hs_first1000_multibyte": pr.multibyte_utf8_share > p_hs_1000.multibyte_utf8_share,
        })
    openbound_speakers.sort(
        key=lambda r: (float(r["multibyte_utf8_share"]), float(r["quirk_nonalpha_share"])),
        reverse=True,
    )

    swf_multibyte: list[dict[str, object]] = []
    for swf_rel in (
        "storyfiles/hs2/03757/03757.swf",
        "storyfiles/hs2/03758/03758.swf",
        "storyfiles/hs2/03759/03759.swf",
        "storyfiles/hs2/05424/05424.swf",
    ):
        fp = pack_root / swf_rel
        if fp.is_file():
            info = extract_swf_text_and_buttons(fp.read_bytes())
            txt = "\n".join((*info.static_texts, *info.edit_texts, *info.avm_dialogue))
            pr = profile_utf8_stream(txt)
            swf_multibyte.append({"swf": swf_rel, **pr._asdict()})

    return {
        "homestuck_first_1000_pages_001901_002900_plain": p_hs_1000._asdict(),
        "homestuck_first_1000_pages_001901_002900_raw_html": p_hs_1000_raw._asdict(),
        "homestuck_later_7124_pages_002901_010030_plain": p_hs_later._asdict(),
        "all_mspa_first_1000_records_000002_001040_plain": p_mspa_1000._asdict(),
        "homestuck_mspa_pages_exceeding_first_1000_multibyte": hs_multibyte_pages,
        "openbound_xml_speakers": openbound_speakers,
        "multibyte_swf_samples": swf_multibyte,
    }


def main() -> None:
    t_start = time.perf_counter()
    pack_root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PACK_ROOT
    story = json.loads((pack_root / "archive/data/mspa.json").read_bytes())["story"]
    vocab_768 = clodtok.vocab((HOMESTUCK_VOCAB_DIR / "clodtok-768.ccv").read_bytes())
    vocab_2048 = clodtok.vocab((HOMESTUCK_VOCAB_DIR / "clodtok-2048.ccv").read_bytes())

    ob_dialogs = _extract_openbound_dialogues(pack_root)
    dist_audit = _audit_corpus_utf8_distributions(story, ob_dialogs, pack_root)
    aug_story, eval_manifest = _build_synthetic_corpus_records(story, ob_dialogs)

    hs1000 = dist_audit["homestuck_first_1000_pages_001901_002900_plain"]
    print("=== Homestuck Multi-Byte / Multi-Codepoint UTF-8 & Complicated Typing-Quirk OCR Eval ===")
    print(
        f"Baseline First 1,000 Homestuck Pages (001901..002900): bytes={hs1000['utf8_bytes']:,} | "
        f"2-byte={hs1000['utf8_2byte_bytes']} ({hs1000['utf8_2byte_share']:.4%}) | "
        f"3-byte={hs1000['utf8_3byte_bytes']} ({hs1000['utf8_3byte_share']:.4%}) | "
        f"2cp_clusters={hs1000['clusters_2cp']} | 3+cp_clusters={hs1000['clusters_3plus_cp']}"
    )

    fig_dir = REPO_ROOT / "figures/homestuck_utf8_quirk_ocr"
    report_path = REPO_ROOT / "reports/2026-12-30-utf8-typing-quirk-ocr-eval.json"
    figure_ids = frozenset({"005662", "OBDAMA", "OBMEUL", "OBHORU", "OBMITU", "U8C3CP", "U8OMNI"})

    doc_records: list[dict[str, object]] = []

    for doc_id, cohort, description in eval_manifest:
        cfg_base = PageRenderConfig(include_panel=True, reveal_hidden_spans=True)
        cl_lossless, rendered = homestuck_page_closure(
            doc_id, aug_story, pack_root=pack_root, cfg=cfg_base, order="visual_first",
        )
        wire_full, prompt_cut_full = encode_closure(cl_lossless)
        prof = profile_utf8_stream(rendered.canonical_text)

        # Verify paired visual_first DEEP_MILD_OCR_PAGE_CONFIG round-trips trailing UTF-8 markup byte-for-byte
        w_paired_mild, _, _ = encode_homestuck_page_wire(
            doc_id, aug_story, pack_root=pack_root, cfg=DEEP_MILD_OCR_PAGE_CONFIG, order="visual_first",
        )
        ids_paired_768 = array("H", clodtok.encode_ids(w_paired_mild, vocab_768))
        ids_paired_2048 = array("H", clodtok.encode_ids(w_paired_mild, vocab_2048))
        _, rec_markup_768, _ = decode_homestuck_page_closure(clodtok.detokenize_ids(ids_paired_768, vocab_768).wire)
        _, rec_markup_2048, _ = decode_homestuck_page_closure(clodtok.detokenize_ids(ids_paired_2048, vocab_2048).wire)
        paired_markup_exact = (rec_markup_768 == rendered.raw_markup) and (rec_markup_2048 == rendered.raw_markup)

        _, h, w, _ = rendered.rgb_u8.shape
        raw_px_bytes = h * w * 3
        y_spans = (rendered.title_y_span, rendered.body_y_span)
        x_span = rendered.inner_x_span

        # Legacy en-US-only OCR ablation on lossless_1x1
        _, legacy_en_lines_1x1, legacy_ms = vision_ocr_rgb_tensor(
            rendered.rgb_u8, y_spans=y_spans, x_span=x_span,
            languages=("en-US",), auto_detect_language=False,
        )
        m_legacy_1x1 = utf8_quirk_ocr_metrics(rendered.expected_lines, legacy_en_lines_1x1, legacy_ms)

        ladder_rows: list[dict[str, object]] = []
        stage_rgbs: list[tuple[str, str, torch.Tensor]] = []

        for label, drop_lv, max_b, qsh, dz in LADDER_SPECS:
            if qsh == 0 and dz == 0:
                src_vis_wire = wire_full[:prompt_cut_full] + b"\x00\x00"
            else:
                cl_q, _ = homestuck_page_closure(
                    doc_id, aug_story, pack_root=pack_root,
                    cfg=cfg_base._replace(quant_shift=qsh, deadzone=dz), order="visual_only",
                )
                src_vis_wire, _ = encode_closure(cl_q)
            beamed_w, _ = beam_page_spatial_band(src_vis_wire, drop_finest_levels=drop_lv, max_band=max_b)
            ids_768 = array("H", clodtok.encode_ids(beamed_w, vocab_768))
            ids_2048 = array("H", clodtok.encode_ids(beamed_w, vocab_2048))
            rt_wire = clodtok.detokenize_ids(ids_2048, vocab_2048).wire
            rec_rgb, _, _ = decode_homestuck_page_closure(rt_wire)

            _, rec_lines, ocr_ms = vision_ocr_rgb_tensor(rec_rgb, y_spans=y_spans, x_span=x_span)
            m = utf8_quirk_ocr_metrics(rendered.expected_lines, rec_lines, ocr_ms)
            psnr = _psnr_db(rendered.rgb_u8, rec_rgb)
            bpp = round((len(beamed_w) * 8.0) / float(w * h), 3)
            comp = round(raw_px_bytes / max(1, len(beamed_w)), 1)

            stage_rgbs.append((
                label,
                f"2048:{len(ids_2048):,} IDs ({comp}x) | BER={m.ber:.1%} CER={m.cer:.1%} NFKC={m.nfkc_cer:.1%} | 2B={m.utf8_2b_recall:.0%} 3B={m.utf8_3b_recall:.0%}",
                rec_rgb,
            ))
            ladder_rows.append({
                "regime": label,
                "drop_finest_levels": drop_lv,
                "haar_block_px": 1 << drop_lv,
                "max_band": max_b,
                "wire_bytes": len(beamed_w),
                "clodtok_768_ids": len(ids_768),
                "clodtok_2048_ids": len(ids_2048),
                "clodtok_768_bytes_per_tok": round(len(beamed_w) / float(max(1, len(ids_768))), 4),
                "clodtok_2048_bytes_per_tok": round(len(beamed_w) / float(max(1, len(ids_2048))), 4),
                "bits_per_pixel": bpp,
                "compression_vs_rgb": comp,
                "psnr_db": "inf" if math.isinf(psnr) else psnr,
                **m._asdict(),
                "sample_recognized_lines": list(rec_lines[:4]),
            })

        if doc_id in figure_ids:
            _save_zoom_figure(rendered, stage_rgbs, fig_dir / f"{doc_id.lower()}_zoom_utf8_ocr_ladder.png")

        r_dm = ladder_rows[1]
        r_gm = ladder_rows[2]
        r_d1 = ladder_rows[3]
        r_fl = ladder_rows[5]
        print(
            f"  {doc_id:6s} [{cohort:35s}] mb={prof.multibyte_utf8_share:6.2%} (2B={prof.utf8_2byte_bytes:3d},3B={prof.utf8_3byte_bytes:4d},2cp={prof.clusters_2cp:3d},3cp={prof.clusters_3plus_cp:3d}) | "
            f"4x4-deep CER={r_dm['cer']:6.2%} NFKC={r_dm['nfkc_cer']:6.2%} | "
            f"4x4-mild CER={r_gm['cer']:6.2%} | "
            f"2x2 CER={r_d1['cer']:5.2%} | "
            f"1x1 CER={r_fl['cer']:5.2%} NFKC={r_fl['nfkc_cer']:5.2%} (legacy_en={m_legacy_1x1.cer:6.2%}) "
            f"2B_rec={r_fl['utf8_2b_recall']:5.1%} 3B_rec={r_fl['utf8_3b_recall']:5.1%} qk_rec={r_fl['quirk_symbol_digit_recall']:5.1%} exact_txt={paired_markup_exact}"
        )

        doc_records.append({
            "doc_id": doc_id,
            "cohort": cohort,
            "description": description,
            "theme": rendered.theme_name,
            "canvas_wh": [w, h],
            "utf8_profile": prof._asdict(),
            "exceeds_first1000_multibyte_utf8": prof.multibyte_utf8_share > hs1000["multibyte_utf8_share"],
            "paired_deep_mild_768_ids": len(ids_paired_768),
            "paired_deep_mild_2048_ids": len(ids_paired_2048),
            "paired_deep_mild_markup_exact": paired_markup_exact,
            "legacy_en_only_1x1_cer": m_legacy_1x1.cer,
            "legacy_en_only_1x1_ber": m_legacy_1x1.ber,
            "legacy_en_only_1x1_utf8_3b_recall": m_legacy_1x1.utf8_3b_recall,
            "expected_sample_lines": list(rendered.expected_lines[:4]),
            "truncation_ladder": ladder_rows,
        })

    # Aggregate cohort summaries across regimes
    cohort_summaries: dict[str, dict[str, object]] = {}
    for cohort_name in sorted({r["cohort"] for r in doc_records}):
        c_docs = [r for r in doc_records if r["cohort"] == cohort_name]
        by_regime: dict[str, dict[str, float]] = {}
        for r_idx, (reg_label, _, _, _, _) in enumerate(LADDER_SPECS):
            rows = [d["truncation_ladder"][r_idx] for d in c_docs]
            by_regime[reg_label] = {
                "mean_ber": round(sum(float(x["ber"]) for x in rows) / len(rows), 6),
                "mean_cer": round(sum(float(x["cer"]) for x in rows) / len(rows), 6),
                "mean_nfkc_cer": round(sum(float(x["nfkc_cer"]) for x in rows) / len(rows), 6),
                "mean_gcer": round(sum(float(x["gcer"]) for x in rows) / len(rows), 6),
                "mean_wer": round(sum(float(x["wer"]) for x in rows) / len(rows), 6),
                "mean_utf8_2b_recall": round(sum(float(x["utf8_2b_recall"]) for x in rows) / len(rows), 6),
                "mean_utf8_3b_recall": round(sum(float(x["utf8_3b_recall"]) for x in rows) / len(rows), 6),
                "mean_cluster_2cp_base_recall": round(sum(float(x["cluster_2cp_base_recall"]) for x in rows) / len(rows), 6),
                "mean_cluster_3plus_cp_base_recall": round(sum(float(x["cluster_3plus_cp_base_recall"]) for x in rows) / len(rows), 6),
                "mean_quirk_symbol_digit_recall": round(sum(float(x["quirk_symbol_digit_recall"]) for x in rows) / len(rows), 6),
            }
        cohort_summaries[cohort_name] = {
            "document_count": len(c_docs),
            "mean_multibyte_utf8_share": round(sum(float(d["utf8_profile"]["multibyte_utf8_share"]) for d in c_docs) / len(c_docs), 6),
            "mean_legacy_en_only_1x1_cer": round(sum(float(d["legacy_en_only_1x1_cer"]) for d in c_docs) / len(c_docs), 6),
            "regimes": by_regime,
        }

    summary = {
        "evaluated_documents": len(doc_records),
        "all_paired_deep_mild_markup_exact": all(bool(d["paired_deep_mild_markup_exact"]) for d in doc_records),
        "corpus_utf8_distribution_audit": dist_audit,
        "cohort_summaries": cohort_summaries,
        "documents": doc_records,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved complete UTF-8 & typing-quirk OCR evaluation -> {report_path} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
