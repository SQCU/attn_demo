"""End-to-end Homestuck canonical typeset page autoencoding & deep Bricken-beam mild-OCR eval.

Maps the complete dyadic spatial-level + bitplane-band truncation ladder across 9 diverse
mspa.json pages (with embedded Asset_Pack panels, multi-color logs, Doc Scratch #FFFFFF reveal,
Scratch dark-green and A6A6 themes):
  - drop3_band2 (8x8 Haar blocks, ~80x-150x): layout/color-stripe collapse cliff (CER ~ 70%-85%)
  - drop2_band1 (4x4 Haar blocks, no LSB band 2, ~65x-105x, ~0.23-0.36 bpp): DEEP MILD OCR TASK (CER ~ 4%-11%)
  - drop2_band2 (4x4 Haar blocks, ~26x-57x, ~0.42-0.94 bpp): GENTLE MILD OCR TASK (CER ~ 1.4%-5.5%)
  - drop1_band1 (2x2 Haar blocks, no LSB band 2, ~24x-40x, ~0.60-0.99 bpp): near-exact transition (CER ~ 0%-1.2%)
  - drop0_q2_dz4 & lossless (1x1 exact OCR anchor, CER = 0.0000)
"""
from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw, ImageFont
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.header import (
    DEEP_MILD_OCR_PAGE_CONFIG,
    DEFAULT_VOCAB_DIR,
    PageRenderConfig,
    beam_page_spatial_band,
    clodtok,
    decode_homestuck_page_closure,
    encode_closure,
    encode_homestuck_page_wire,
    homestuck_page_closure,
    ocr_edit_metrics,
    vision_ocr_rgb_tensor,
)

DEFAULT_PACK_ROOT = Path("/Users/mdot/Downloads/Asset_Pack")
SAMPLE_PAGES: tuple[str, ...] = (
    "001901",  # Opening mspa narration + 00001.gif bedroom panel
    "001939",  # Colored #0715cd / #e00707 PESTERLOG + 00039.gif panel
    "002320",  # Colored #0715cd / #00d5f2 SPRITELOG + 00420.gif panel
    "003889",  # Act 5 narration + 01989.gif panel
    "004102",  # Vriska 8-quirk + Doc Scratch #FFFFFF white-text reveal PESTERLOG
    "005664",  # Scratch dark-green #0e4603 theme + [o] Please come in.
    "006196",  # Multi-speaker DIALOGLOG + [A6I1] ==>
    "007378",  # AUTHORLOG solid border white box + [A6I4] ==>
    "008144",  # A6A6 Homosuck #2ed73a-on-#073c00 theme
)

LADDER_SPECS: tuple[tuple[str, int, int, int, int], ...] = (
    ("drop3_band2_8x8", 3, 2, 0, 0),
    ("drop2_band1_4x4_deep_mild", 2, 1, 0, 0),
    ("drop2_band2_4x4_mild", 2, 2, 0, 0),
    ("drop1_band1_2x2", 1, 1, 0, 0),
    ("drop0_q2_dz4_1x1", 0, 2, 2, 4),
    ("lossless_1x1", 0, 2, 0, 0),
)


def _psnr_db(target_u8: torch.Tensor, recon_u8: torch.Tensor) -> float:
    if recon_u8.shape != target_u8.shape or recon_u8.numel() == 0:
        return 0.0
    mse = float((target_u8.to(torch.float64) - recon_u8.to(torch.float64)).pow(2).mean().item())
    return float("inf") if mse == 0.0 else round(10.0 * math.log10((255.0 * 255.0) / mse), 2)


def _save_zoom_ladder_figure(
    rendered,
    stage_rgbs: list[tuple[str, str, torch.Tensor]],
    out_full: Path,
    out_zoom: Path,
) -> None:
    """Save both full-page strip and a 2x nearest-neighbor zoomed text+panel crop showing actual 4x4/8x8 Haar blocks."""
    f_lbl = ImageFont.truetype("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 18)
    hdr_h = 54

    # 1. Full-page strip
    h_full = int(rendered.rgb_u8.shape[1])
    w_full = int(rendered.rgb_u8.shape[2])
    gap = 12
    sheet = Image.new("RGB", (len(stage_rgbs) * w_full + (len(stage_rgbs) - 1) * gap, h_full + hdr_h), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    for i, (title_s, sub_s, t) in enumerate(stage_rgbs):
        x0 = i * (w_full + gap)
        dr.text((x0 + 10, 6), title_s, fill=(255, 255, 255), font=f_lbl)
        dr.text((x0 + 10, 28), sub_s, fill=(180, 235, 180), font=f_lbl)
        im = Image.frombytes("RGB", (w_full, h_full), bytes(t[0].contiguous().view(-1).tolist()))
        sheet.paste(im, (x0, hdr_h))
    out_full.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_full)

    # 2. 2x nearest-neighbor zoomed crop around panel bottom + first ~8 lines of text box
    by0, by1 = rendered.body_y_span
    cy0 = max(0, by0 - 96)
    cy1 = min(h_full, by0 + min(340, max(220, by1 - by0)))
    cx0, cx1 = max(0, rendered.inner_x_span[0] - 16), min(w_full, rendered.inner_x_span[1] + 16)
    cw_z, ch_z = (cx1 - cx0) * 2, (cy1 - cy0) * 2
    z_sheet = Image.new("RGB", (cw_z, len(stage_rgbs) * (ch_z + hdr_h) + (len(stage_rgbs) - 1) * gap), (24, 24, 24))
    z_dr = ImageDraw.Draw(z_sheet)
    for i, (title_s, sub_s, t) in enumerate(stage_rgbs):
        y_top = i * (ch_z + hdr_h + gap)
        z_dr.text((12, y_top + 6), f"{title_s}  |  {sub_s}", fill=(255, 245, 170), font=f_lbl)
        crop_t = t[0, cy0:cy1, cx0:cx1, :].contiguous()
        im_c = Image.frombytes("RGB", (cx1 - cx0, cy1 - cy0), bytes(crop_t.view(-1).tolist()))
        im_z = im_c.resize((cw_z, ch_z), Image.Resampling.NEAREST)
        z_sheet.paste(im_z, (0, y_top + hdr_h))
    z_sheet.save(out_zoom)


def main() -> None:
    t_start = time.perf_counter()
    pack_root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PACK_ROOT
    story = json.loads((pack_root / "archive/data/mspa.json").read_bytes())["story"]
    vocab = clodtok.vocab((DEFAULT_VOCAB_DIR / "clodtok-768.ccv").read_bytes())

    fig_dir = REPO_ROOT / "figures/homestuck_page_ocr"
    report_path = REPO_ROOT / "reports/2026-12-29-homestuck-page-ocr-eval.json"

    print("=== Homestuck Canonical Page Dyadic Bricken-Beam Truncation Ladder & Mild-OCR Eval ===")
    page_records: list[dict[str, object]] = []

    for pid in SAMPLE_PAGES:
        cfg_base = PageRenderConfig(include_panel=True, reveal_hidden_spans=True)
        cl_lossless, rendered = homestuck_page_closure(pid, story, pack_root=pack_root, cfg=cfg_base, order="visual_first")
        wire_full, prompt_cut_full = encode_closure(cl_lossless)

        # Also verify direct paired visual_first DEEP_MILD_OCR_PAGE_CONFIG (drop2_band1 + trailing exact markup ByteRoot)
        w_paired_mild, cut_paired_mild, _ = encode_homestuck_page_wire(
            pid, story, pack_root=pack_root, cfg=DEEP_MILD_OCR_PAGE_CONFIG, order="visual_first",
        )
        ids_paired_mild = array("H", clodtok.encode_ids(w_paired_mild, vocab))
        _, rec_paired_markup, _ = decode_homestuck_page_closure(clodtok.detokenize_ids(ids_paired_mild, vocab).wire)
        paired_markup_exact = (rec_paired_markup == rendered.raw_markup)

        _, h, w, _ = rendered.rgb_u8.shape
        raw_px_bytes = h * w * 3
        y_spans = (rendered.title_y_span, rendered.body_y_span)
        x_span = rendered.inner_x_span

        ladder_rows: list[dict[str, object]] = []
        stage_rgbs: list[tuple[str, str, torch.Tensor]] = []

        for label, drop_lv, max_b, qsh, dz in LADDER_SPECS:
            if qsh == 0 and dz == 0:
                src_vis_wire = wire_full[:prompt_cut_full] + b"\x00\x00"
            else:
                cl_q, _ = homestuck_page_closure(
                    pid, story, pack_root=pack_root,
                    cfg=cfg_base._replace(quant_shift=qsh, deadzone=dz), order="visual_only",
                )
                src_vis_wire, _ = encode_closure(cl_q)
            beamed_w, _ = beam_page_spatial_band(src_vis_wire, drop_finest_levels=drop_lv, max_band=max_b)
            ids_arr = array("H", clodtok.encode_ids(beamed_w, vocab))
            rt_wire = clodtok.detokenize_ids(ids_arr, vocab).wire
            rec_rgb, _, _ = decode_homestuck_page_closure(rt_wire)
            _, rec_lines, ocr_ms = vision_ocr_rgb_tensor(rec_rgb, y_spans=y_spans, x_span=x_span)
            m = ocr_edit_metrics(rendered.expected_lines, rec_lines, ocr_ms)
            psnr = _psnr_db(rendered.rgb_u8, rec_rgb)
            bpp = round((len(beamed_w) * 8.0) / float(w * h), 3)
            comp = round(raw_px_bytes / max(1, len(beamed_w)), 1)

            stage_rgbs.append((
                label,
                f"{len(ids_arr):,} IDs | {bpp:.2f} bpp ({comp}x) | PSNR={'inf' if math.isinf(psnr) else f'{psnr:.1f}dB'} | CER={m.cer:.2%} WER={m.wer:.1%}",
                rec_rgb,
            ))
            ladder_rows.append({
                "regime": label,
                "drop_finest_levels": drop_lv,
                "haar_block_px": 1 << drop_lv,
                "max_band": max_b,
                "quant_shift": qsh,
                "deadzone": dz,
                "wire_bytes": len(beamed_w),
                "clodtok_ids": len(ids_arr),
                "bits_per_pixel": bpp,
                "compression_vs_rgb": comp,
                "psnr_db": "inf" if math.isinf(psnr) else psnr,
                "cer": round(m.cer, 6),
                "wer": round(m.wer, 6),
                "char_edits": m.char_edits,
                "char_total": m.char_total,
                "exact_chars": m.exact_chars,
                "sample_recognized_lines": list(rec_lines[:5]),
            })

        if pid in ("001901", "001939", "004102", "005664", "008144"):
            _save_zoom_ladder_figure(
                rendered,
                stage_rgbs,
                fig_dir / f"page_{pid}_progressive_ocr.png",
                fig_dir / f"page_{pid}_zoom_ocr_ladder.png",
            )

        r_d3 = ladder_rows[0]
        r_dm = ladder_rows[1]
        r_gm = ladder_rows[2]
        r_d1 = ladder_rows[3]
        r_fl = ladder_rows[5]
        print(
            f"  page {pid} ({rendered.theme_name:7s}/{rendered.text_type:9s}) {w}x{h:4d} chars={len(rendered.canonical_text):4d} | "
            f"8x8 CER={r_d3['cer']:6.2%} | "
            f"4x4-deep-mild ({r_dm['clodtok_ids']:6d} IDs, {r_dm['bits_per_pixel']:.2f}bpp, {r_dm['compression_vs_rgb']:5.1f}x) CER={r_dm['cer']:6.2%} WER={r_dm['wer']:5.1%} | "
            f"4x4-mild ({r_gm['compression_vs_rgb']:4.1f}x) CER={r_gm['cer']:5.2%} | "
            f"2x2 ({r_d1['compression_vs_rgb']:4.1f}x) CER={r_d1['cer']:5.2%} | "
            f"1x1 CER={r_fl['cer']:5.2%} paired_markup_exact={paired_markup_exact}"
        )

        page_records.append({
            "page_id": pid,
            "theme": rendered.theme_name,
            "text_type": rendered.text_type,
            "canvas_wh": [w, h],
            "raw_rgb_bytes": raw_px_bytes,
            "expected_line_count": len(rendered.expected_lines),
            "expected_char_count": len(rendered.canonical_text),
            "paired_deep_mild_total_ids": len(ids_paired_mild),
            "paired_deep_mild_markup_exact": paired_markup_exact,
            "expected_sample_lines": list(rendered.expected_lines[:5]),
            "truncation_ladder": ladder_rows,
        })

    dm_cers = [r["truncation_ladder"][1]["cer"] for r in page_records]
    gm_cers = [r["truncation_ladder"][2]["cer"] for r in page_records]
    summary = {
        "pages_evaluated": len(page_records),
        "recommended_deep_mild_regime": "drop2_band1_4x4_deep_mild (drop_finest_levels=2, max_band=1)",
        "deep_mild_cer_range": [round(min(dm_cers), 4), round(max(dm_cers), 4)],
        "deep_mild_mean_cer": round(sum(dm_cers) / len(dm_cers), 4),
        "gentle_mild_cer_range": [round(min(gm_cers), 4), round(max(gm_cers), 4)],
        "gentle_mild_mean_cer": round(sum(gm_cers) / len(gm_cers), 4),
        "all_paired_deep_mild_markup_exact": all(r["paired_deep_mild_markup_exact"] for r in page_records),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "pages": page_records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Summary: deep_mild(4x4,band<=1) CER={summary['deep_mild_cer_range']} (mean {summary['deep_mild_mean_cer']:.2%}) | "
        f"gentle_mild(4x4,band<=2) CER={summary['gentle_mild_cer_range']} (mean {summary['gentle_mild_mean_cer']:.2%}) | "
        f"paired_markup_exact={summary['all_paired_deep_mild_markup_exact']} | "
        f"elapsed={summary['elapsed_s']}s -> {report_path}"
    )


if __name__ == "__main__":
    main()
