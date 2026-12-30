"""End-to-end Homestuck canonical typeset page autoencoding & truncated-representation OCR eval.

Evaluates 8 diverse mspa.json pages across themes (mspa, scratch, A6A6), text boxes
(prattle, PESTERLOG, SPRITELOG, DIALOGLOG, AUTHORLOG, Doc Scratch #FFFFFF reveal, Vriska 8-quirk),
embedded Asset_Pack GIF panels, progressive clodtok-768 token-prefix cuts (10%..100%),
and lossy wavelet quant_shift/deadzone truncations via Tesseract 5.5 LSTM OCR.
"""
from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import sys
import time

from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.header import (
    DEFAULT_VOCAB_DIR,
    PageRenderConfig,
    clodtok,
    decode_homestuck_page_closure,
    encode_closure,
    homestuck_page_closure,
    ocr_edit_metrics,
    tesseract_ocr_rgb_tensor,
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
PREFIX_FRACTIONS: tuple[float, ...] = (0.12, 0.25, 0.40, 0.55, 0.70, 1.00)


def _psnr_db(target_u8: torch.Tensor, recon_u8: torch.Tensor) -> float:
    if recon_u8.shape != target_u8.shape or recon_u8.numel() == 0:
        return 0.0
    mse = float((target_u8.to(torch.float64) - recon_u8.to(torch.float64)).pow(2).mean().item())
    return float("inf") if mse == 0.0 else round(10.0 * math.log10((255.0 * 255.0) / mse), 2)


def _save_strip(target_u8: torch.Tensor, cuts: list[tuple[str, torch.Tensor]], out_path: Path) -> None:
    imgs = [("target", target_u8[0]), *[(lbl, t[0]) for lbl, t in cuts if t.numel() > 0]]
    h = max(int(t.shape[0]) for _, t in imgs)
    w_each = int(imgs[0][1].shape[1])
    gap = 12
    sheet = Image.new("RGB", (len(imgs) * w_each + (len(imgs) - 1) * gap, h), (32, 32, 32))
    for i, (_, t) in enumerate(imgs):
        im = Image.frombytes("RGB", (int(t.shape[1]), int(t.shape[0])), bytes(t.contiguous().view(-1).tolist()))
        sheet.paste(im, (i * (w_each + gap), 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    t_start = time.perf_counter()
    pack_root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PACK_ROOT
    mspa_path = pack_root / "archive/data/mspa.json"
    story = json.loads(mspa_path.read_bytes())["story"]
    vocab = clodtok.vocab((DEFAULT_VOCAB_DIR / "clodtok-768.ccv").read_bytes())

    fig_dir = REPO_ROOT / "figures/homestuck_page_ocr"
    report_path = REPO_ROOT / "reports/2026-12-29-homestuck-page-ocr-eval.json"

    print("=== Homestuck Canonical Typeset Page Autoencoding & Truncated-Wire OCR Evaluation ===")
    page_records: list[dict[str, object]] = []

    for pid in SAMPLE_PAGES:
        cfg_lossless = PageRenderConfig(include_panel=True, reveal_hidden_spans=True, quant_shift=0, deadzone=0)
        cl_vis, rendered = homestuck_page_closure(pid, story, pack_root=pack_root, cfg=cfg_lossless, order="visual_first")
        wire, prompt_cut = encode_closure(cl_vis)
        ids_b = clodtok.encode_ids(wire, vocab)
        ids_arr = array("H", ids_b)
        n_vis_tok = len(clodtok.encode_ids(wire[:prompt_cut], vocab)) // 2

        _, h, w, _ = rendered.rgb_u8.shape
        raw_px_bytes = h * w * 3
        y_spans = (rendered.title_y_span, rendered.body_y_span)
        x_span = rendered.inner_x_span

        # 1. Progressive clodtok-768 token-prefix truncation curve across the visual FieldRoot
        prefix_rows: list[dict[str, object]] = []
        strip_cuts: list[tuple[str, torch.Tensor]] = []
        earliest_exact_frac = 1.0
        earliest_exact_toks = n_vis_tok
        for frac in PREFIX_FRACTIONS:
            k_tok = max(8, round(n_vis_tok * frac)) if frac < 1.0 else len(ids_arr)
            sub_wire = clodtok.detokenize_ids(ids_arr[:k_tok], vocab).wire
            rec_rgb, rec_markup, _ = decode_homestuck_page_closure(sub_wire)
            _, rec_lines, ocr_ms = tesseract_ocr_rgb_tensor(rec_rgb, y_spans=y_spans, x_span=x_span)
            m = ocr_edit_metrics(rendered.expected_lines, rec_lines, ocr_ms)
            psnr = _psnr_db(rendered.rgb_u8, rec_rgb)
            if m.exact_chars and frac < earliest_exact_frac:
                earliest_exact_frac = frac
                earliest_exact_toks = min(k_tok, n_vis_tok)
            if frac in (0.12, 0.40, 1.00):
                strip_cuts.append((f"{int(frac*100)}%", rec_rgb))
            prefix_rows.append({
                "prefix_fraction": frac,
                "tokens_kept": min(k_tok, n_vis_tok),
                "wire_bytes_kept": min(len(sub_wire), prompt_cut),
                "psnr_db": "inf" if math.isinf(psnr) else psnr,
                "cer": round(m.cer, 6),
                "wer": round(m.wer, 6),
                "char_edits": m.char_edits,
                "exact_chars": m.exact_chars,
                "exact_lines": m.exact_lines,
                "markup_recovered_exact": (frac == 1.0 and rec_markup == rendered.raw_markup),
            })

        # 2. Lossy Haar coefficient-truncation modes (quant_shift + deadzone)
        trunc_modes: list[dict[str, object]] = []
        for qsh, dz in ((1, 2), (2, 4), (3, 6)):
            cfg_q = cfg_lossless._replace(quant_shift=qsh, deadzone=dz)
            cl_q, _ = homestuck_page_closure(pid, story, pack_root=pack_root, cfg=cfg_q, order="visual_only")
            w_q, _ = encode_closure(cl_q)
            ids_q = array("H", clodtok.encode_ids(w_q, vocab))
            rgb_q, _, _ = decode_homestuck_page_closure(clodtok.detokenize_ids(ids_q, vocab).wire)
            _, lines_q, ms_q = tesseract_ocr_rgb_tensor(rgb_q, y_spans=y_spans, x_span=x_span)
            mq = ocr_edit_metrics(rendered.expected_lines, lines_q, ms_q)
            if (qsh, dz) == (2, 4):
                strip_cuts.append(("q2_dz4", rgb_q))
            trunc_modes.append({
                "quant_shift": qsh,
                "deadzone": dz,
                "wire_bytes": len(w_q),
                "clodtok_ids": len(ids_q),
                "compression_vs_rgb": round(raw_px_bytes / max(1, len(w_q)), 2),
                "bits_per_pixel": round((len(w_q) * 8.0) / float(w * h), 3),
                "psnr_db": _psnr_db(rendered.rgb_u8, rgb_q),
                "cer": round(mq.cer, 6),
                "wer": round(mq.wer, 6),
                "char_edits": mq.char_edits,
                "exact_chars": mq.exact_chars,
                "exact_lines": mq.exact_lines,
            })

        # 3. Unscoped full-canvas OCR on pure typeset sheet (include_panel=False, zero bbox hints, qsh=2, dz=4)
        cfg_sheet = PageRenderConfig(include_panel=False, reveal_hidden_spans=True, quant_shift=2, deadzone=4)
        cl_sh, rend_sh = homestuck_page_closure(pid, story, pack_root=pack_root, cfg=cfg_sheet, order="visual_only")
        w_sh, _ = encode_closure(cl_sh)
        ids_sh = array("H", clodtok.encode_ids(w_sh, vocab))
        rgb_sh, _, _ = decode_homestuck_page_closure(clodtok.detokenize_ids(ids_sh, vocab).wire)
        _, lines_sh, ms_sh = tesseract_ocr_rgb_tensor(rgb_sh, y_spans=None, x_span=rend_sh.inner_x_span)
        m_sh = ocr_edit_metrics(rend_sh.expected_lines, lines_sh, ms_sh)

        if pid in ("001901", "001939", "004102", "005664", "008144"):
            _save_strip(rendered.rgb_u8, strip_cuts, fig_dir / f"page_{pid}_progressive_ocr.png")

        q24 = trunc_modes[1]
        full_row = prefix_rows[-1]
        p55_row = prefix_rows[3]
        print(
            f"  page {pid} ({rendered.theme_name:7s}/{rendered.text_type:9s}) {w}x{h:4d} "
            f"| chars={len(rendered.canonical_text):4d} "
            f"| 55%-tok CER={p55_row['cer']:.4f} exact={str(p55_row['exact_chars']):5s} "
            f"| 100% CER={full_row['cer']:.4f} exact={str(full_row['exact_chars']):5s} "
            f"| q2_dz4 ({q24['clodtok_ids']:5d} IDs, {q24['bits_per_pixel']:.2f} bpp, {q24['compression_vs_rgb']:5.1f}x) "
            f"CER={q24['cer']:.4f} exact={str(q24['exact_chars']):5s} "
            f"| sheet-unscoped CER={m_sh.cer:.4f} exact={m_sh.exact_chars}"
        )
        if not q24["exact_chars"] or not full_row["exact_chars"]:
            print(f"    [DIFF {pid}] exp={rendered.expected_lines!r}\n               got={lines_q if not q24['exact_chars'] else rec_lines!r}")

        page_records.append({
            "page_id": pid,
            "theme": rendered.theme_name,
            "text_type": rendered.text_type,
            "canvas_wh": [w, h],
            "raw_rgb_bytes": raw_px_bytes,
            "visual_wire_bytes": prompt_cut,
            "visual_clodtok_ids": n_vis_tok,
            "total_paired_clodtok_ids": len(ids_arr),
            "expected_line_count": len(rendered.expected_lines),
            "expected_char_count": len(rendered.canonical_text),
            "earliest_exact_prefix_fraction": earliest_exact_frac,
            "earliest_exact_prefix_tokens": earliest_exact_toks,
            "prefix_curve": prefix_rows,
            "quantized_truncations": trunc_modes,
            "unscoped_sheet_q2_dz4": {
                "wire_bytes": len(w_sh),
                "clodtok_ids": len(ids_sh),
                "cer": round(m_sh.cer, 6),
                "wer": round(m_sh.wer, 6),
                "exact_chars": m_sh.exact_chars,
                "exact_lines": m_sh.exact_lines,
            },
        })

    all_full_exact = all(r["prefix_curve"][-1]["exact_chars"] for r in page_records)
    all_q24_exact = all(r["quantized_truncations"][1]["exact_chars"] for r in page_records)
    all_sheet_exact = all(r["unscoped_sheet_q2_dz4"]["exact_chars"] for r in page_records)
    summary = {
        "pages_evaluated": len(page_records),
        "all_100pct_prefix_exact_ocr": all_full_exact,
        "all_q2_dz4_truncated_exact_ocr": all_q24_exact,
        "all_unscoped_sheet_q2_dz4_exact_ocr": all_sheet_exact,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "pages": page_records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Summary: pages={len(page_records)} full_exact={all_full_exact} "
        f"q2_dz4_exact={all_q24_exact} sheet_exact={all_sheet_exact} "
        f"elapsed={summary['elapsed_s']}s -> {report_path}"
    )


if __name__ == "__main__":
    main()
