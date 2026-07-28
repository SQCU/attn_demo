"""`python -m viz` -- draw the same encoding into the terminal and into an HTML file."""

import argparse
import os
import sys

import numpy as np

from . import chrome, loader, mosaic, terminal, treemap, views
from .html import build_payload, write_html
from .lines import draw_trajectory
from .palette import INK_SECONDARY, hex_to_rgb255

DEFAULT_METRICS = ("grad_l2", "update_l2", "drift_rel", "eff_step",
                   "stable_rank_update")
DEFAULT_HISTS = (("decoder_borrowed", "update_abs"),
                 ("decoder_other", "update_abs"))
# The row histogram is the treemap's payload; drift_rel is the fallback for a run
# recorded before the row family existed.
DEFAULT_TREEMAPS = ("rows:drift",)


def _renderer(prefer_gl=True):
    from . import render_cpu, render_gl
    if prefer_gl and render_gl.available():
        return render_gl, "gl"
    return render_cpu, "cpu"


def _ink(dark):
    return hex_to_rgb255(INK_SECONDARY["dark" if dark else "light"])


def _label(text, dark):
    r, g, b = _ink(dark)
    return f"\x1b[38;2;{r};{g};{b}m{text}\x1b[0m"


def _load_pair(args, strict=True):
    """`strict` is whether the two arms must carry the SAME tensor set.  The
    difference views need that; the treemap deliberately does not, because the arm
    without an MTP head legitimately has fewer tensors."""
    if args.demo or not (args.run_with and args.run_without):
        a, b = loader.synthetic_pair(n_steps=args.steps)
    else:
        a = loader.load_run(args.run_with, name=args.name_with)
        b = loader.load_run(args.run_without, name=args.name_without)
    return loader.align_runs(a, b, require_same_tensors=strict)


def cmd_show(args, out=None):
    out = out or sys.stdout
    a, b = _load_pair(args)
    proto = args.protocol if args.protocol != "auto" else terminal.detect_protocol(out)
    dark = 0 if args.theme == "light" else 1
    rend, backend = _renderer(prefer_gl=not args.force_cpu)
    cells = terminal.terminal_cells()
    w, h = terminal.pixel_budget(proto, cells=cells, max_rows=args.max_rows)

    out.write(_label(f"[viz] protocol={proto} backend={backend} "
                     f"render={w}x{h}px cells={cells[0]}x{cells[1]}\n", dark))

    for metric in args.metrics:
        (fa, fb, fd), seq, div = views.triptych(a, b, metric, dark=dark,
                                                contour=int(args.contour))
        panels = [("with-MTP", fa, seq), ("without-MTP", fb, seq),
                  ("difference  with - without", fd, div)]
        for name, f, norm in panels:
            out.write(_label(f"\n{metric} · {name}   "
                             f"[{f.shape[0]} tensors x {f.shape[1]} steps]\n", dark))
            img = rend.render(f, norm, w, max(8, h // 3))
            img = chrome.compose(img, f, dark=dark, focus=loader.FOCUS_GROUPS)
            terminal.render_to_terminal(img, stream=out, protocol=proto)
            out.write(_label(chrome.tick_labels(f, w) + "\n", dark))
            out.write(terminal.ansi_ramp_legend(norm, dark=dark) + "\n")
        # the conclusion as a number, so it survives the terminal that cannot draw
        spans = views.group_row_spans(fd)
        out.write(_label("  median |with - without| by group: " + "  ".join(
            f"{g}={np.nanmedian(np.abs(fd.values[i0:i1 + 1])):.3e}"
            for g, i0, i1 in spans) + "\n", dark))

    if args.trajectory:
        t = views.sketch_trajectory(a, b, args.trajectory_group, "update")
        out.write(_label(f"\nsketch trajectory · {args.trajectory_group} · update "
                         f"(final separation {t['separation']:.4g})\n", dark))
        img = draw_trajectory(t, w, max(16, h // 2), dark=dark)
        terminal.render_to_terminal(img, stream=out, protocol=proto)
    return 0


def cmd_html(args):
    a, b = _load_pair(args, strict=not args.treemap_only)
    dark = 0 if args.theme == "light" else 1
    tris, hists, trajs = [], [], []
    if a.hist is not None and b.hist is not None:
        for g, stat in DEFAULT_HISTS:
            hists.append((g, stat) + views.hist_triptych(a, b, g, stat, dark=dark,
                                                         contour=int(args.contour)))
    if a.sketch is not None and b.sketch is not None:
        trajs = [views.sketch_trajectory(a, b, g, "update")
                 for g in loader.FOCUS_GROUPS]
    if not args.treemap_only:
        tris = [(m,) + views.triptych(a, b, m, dark=dark, contour=int(args.contour))
                for m in args.metrics]
    tms = [_treemap(a, b, spec, dark, args) for spec in args.treemaps]
    payload = build_payload(tris, hists, trajs, a.group_order, loader.FOCUS_GROUPS,
                            treemaps=tms,
                            meta={"with": a.name, "without": b.name,
                                  "n_steps": int(a.n_steps),
                                  "n_tensors": len(a.tensor_names)})
    path = write_html(args.out, payload)
    print(f"wrote {path} ({os.path.getsize(path)} bytes, no external references)")
    return 0


def _treemap(a, b, spec, dark, args, min_px=None, size=None):
    """The area-proportional view of BOTH arms, one shared layout, one shared norm.

    The MTP arm goes first because it is the treatment; neither panel is a
    difference, on purpose (see viz/views.py).
    """
    w, h = size or (720, 450)
    frac = treemap.min_area_frac_for(w, h, min_px if min_px is not None
                                     else args.treemap_min_px)
    return views.treemap_view([a, b], spec, dark=dark, min_area_frac=frac)


def _treemap_specs(s):
    names = [x.strip() for x in s.split(",") if x.strip()]
    for n in names:
        if n.startswith(views.TREEMAP_ROW_PREFIX):
            stat = n[len(views.TREEMAP_ROW_PREFIX):]
            assert stat in loader.ROW_STATS, \
                f"unknown row stat {stat!r}; have {list(loader.ROW_STATS)}"
        else:
            assert n in loader.METRICS, \
                f"unknown treemap metric {n!r}; have {list(loader.METRICS)} or " \
                f"{views.TREEMAP_ROW_PREFIX}<stat>"
    return names


def _tile_panels(imgs, gap=2, dark=1):
    """Lay rendered panels out left to right on one surface strip."""
    h = max(i.shape[0] for i in imgs)
    surf = hex_to_rgb255("#1a1a19" if dark else "#fcfcfb")
    w = sum(i.shape[1] for i in imgs) + gap * (len(imgs) - 1)
    out = np.zeros((h, w, 3), np.uint8)
    out[:, :] = surf
    x = 0
    for i in imgs:
        out[:i.shape[0], x:x + i.shape[1]] = i
        x += i.shape[1] + gap
    return out


def cmd_treemap(args, out=None):
    """The area-proportional view, in the terminal.

    Both arms side by side at the terminal's real pixel budget, and -- because a
    terminal cannot scrub -- a SMALL MULTIPLE over checkpoints instead: the same
    layout at k points along training, so the reader compares the same cell to
    itself over time and to the other arm at the same time.
    """
    out = out or sys.stdout
    a, b = _load_pair(args, strict=False)
    proto = args.protocol if args.protocol != "auto" else terminal.detect_protocol(out)
    dark = 0 if args.theme == "light" else 1
    rend, backend = _renderer(prefer_gl=not args.force_cpu)
    cells = terminal.terminal_cells()
    w, h = terminal.pixel_budget(proto, cells=cells, max_rows=args.max_rows)
    n_multi = max(1, int(args.checkpoints))
    # two arms are stacked, so each panel gets half the vertical budget; the small
    # multiple divides the horizontal one.
    pw = max(24, (w - 2 * (n_multi - 1)) // n_multi)
    ph = max(16, h // 2 - 2)

    out.write(_label(f"[viz] treemap protocol={proto} backend={backend} "
                     f"panel={pw}x{ph}px cells={cells[0]}x{cells[1]}\n", dark))
    for spec in args.treemaps:
        v = _treemap(a, b, spec, dark, args, min_px=args.treemap_min_px,
                     size=(pw, ph))
        n_cols = v.panels[0][1].shape[1]
        out.write(_label(
            f"\n{spec} · area = parameter count · {len(v.cells)} cells "
            f"({v.n_pooled} pooled below {100 * v.min_area_frac:.3f}% of "
            f"{v.total_numel:,} parameters)\n", dark))
        for name, f in v.panels:
            imgs = []
            marks = []
            for k in range(n_multi):
                if n_multi == 1:
                    x0, x1 = 0.0, 1.0
                    marks.append(int(f.col_values[-1]))
                else:
                    c = int(round(k / (n_multi - 1) * (n_cols - 1)))
                    x0, x1 = c / n_cols, (c + 1) / n_cols
                    marks.append(int(f.col_values[c]))
                tiles = mosaic.tiles_for(v, pw, ph, xview=(x0, x1))
                img = mosaic.render_tiles(rend, f, v.norm, tiles, pw, ph)
                imgs.append(mosaic.compose(img, v, dark=dark,
                                           focus=loader.FOCUS_GROUPS))
            out.write(_label(f"  {name}   steps " +
                             " | ".join(str(m) for m in marks) + "\n", dark))
            terminal.render_to_terminal(_tile_panels(imgs, dark=dark), stream=out,
                                        protocol=proto)
        out.write(terminal.ansi_ramp_legend(v.norm, dark=dark) + "\n")
        # the picture's conclusion as text, so it survives a terminal that cannot draw
        tables = [views.treemap_cell_table(v, i) for i in range(len(v.panels))]
        label = tables[0][0]["value_label"]
        rows = sorted(range(len(v.cells)),
                      key=lambda i: -v.cells[i].numel)[:args.top]
        out.write(_label(f"  {'cell':44s} {'% model':>8s} " +
                         " ".join(f"{n:>13s}" for n, _ in v.panels) +
                         f"   ({label})\n", dark))
        for i in rows:
            c = v.cells[i]
            vals = " ".join(
                f"{t[i]['value']:13.4g}" if np.isfinite(t[i]["value"])
                else f"{'--':>13s}" for t in tables)
            out.write(_label(f"  {c.key[-44:]:44s} "
                             f"{100 * c.numel / v.total_numel:8.3f} {vals}\n", dark))
    return 0


def _metrics(s):
    names = [x.strip() for x in s.split(",") if x.strip()]
    bad = [n for n in names if n not in loader.METRICS]
    assert not bad, f"unknown metric(s) {bad}; have {list(loader.METRICS)}"
    return names


def _treemap_png(args, a, b, dark, rend, backend):
    """LOW-RES EVIDENCE FOR THE TREEMAP, which is the harder case.

    Left column: the layout at a browser size.  Right column: the SAME layout at a
    real terminal's pixel budget, nearest-magnified so the reader sees exactly which
    pixels the terminal gets -- not a smooth resample that would flatter it.  The
    two differ in one more way than the depth x step evidence does, and the
    difference is the point: the terminal pools more tensors, because a cell of a
    fifth of a pixel is a rounding artifact rather than a summary.
    """
    from PIL import Image
    hi_w, hi_h = args.hi
    lo_w, lo_h = args.lo
    spec = args.treemaps[0]
    v_hi = _treemap(a, b, spec, dark, args, size=(hi_w, hi_h))
    v_lo = _treemap(a, b, spec, dark, args, min_px=args.lo_min_px,
                    size=(lo_w, lo_h))
    pad = 8
    surf = hex_to_rgb255("#1a1a19" if dark else "#fcfcfb")
    mag = max(1, hi_h // lo_h)
    W = hi_w + lo_w * mag + 3 * pad
    H = len(v_hi.panels) * (hi_h + pad) + pad
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:, :] = surf
    for i, (name, f) in enumerate(v_hi.panels):
        y = pad + i * (hi_h + pad)
        img = mosaic.render_tiles(rend, f, v_hi.norm,
                                  mosaic.tiles_for(v_hi, hi_w, hi_h), hi_w, hi_h)
        canvas[y:y + hi_h, pad:pad + hi_w] = mosaic.compose(
            img, v_hi, dark=dark, focus=loader.FOCUS_GROUPS)
        flo = v_lo.panels[i][1]
        lo = mosaic.render_tiles(rend, flo, v_lo.norm,
                                 mosaic.tiles_for(v_lo, lo_w, lo_h), lo_w, lo_h)
        lo = mosaic.compose(lo, v_lo, dark=dark, focus=loader.FOCUS_GROUPS)
        big = np.repeat(np.repeat(lo, mag, axis=0), mag, axis=1)
        bh, bw = min(big.shape[0], hi_h), min(big.shape[1], W - 2 * pad - hi_w)
        canvas[y:y + bh, 2 * pad + hi_w:2 * pad + hi_w + bw] = big[:bh, :bw]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    Image.fromarray(canvas, "RGB").save(args.out, format="PNG", optimize=False)
    print(f"wrote {args.out}  spec={spec} left={hi_w}x{hi_h} ({len(v_hi.cells)} "
          f"cells, {v_hi.n_pooled} pooled) right={lo_w}x{lo_h} "
          f"({len(v_lo.cells)} cells, {v_lo.n_pooled} pooled, {mag}x nearest) "
          f"backend={backend}")
    return 0


def cmd_png(args):
    """TASK 2 evidence: the same field at full res and at terminal res.

    Terminal res is the REAL budget -- one pixel per cell column, two per cell
    row -- and the low-res panel is produced by the same shader with the same
    uniforms, area-averaging inside the fragment.  If the conclusion is not
    legible in the right-hand column the encoding is wrong, not the terminal.
    """
    from PIL import Image
    a, b = _load_pair(args, strict=not args.treemap_evidence)
    dark = 0 if args.theme == "light" else 1
    rend, backend = _renderer(prefer_gl=not args.force_cpu)
    if args.treemap_evidence:
        return _treemap_png(args, a, b, dark, rend, backend)
    metric = args.metrics[0]
    (fa, fb, fd), seq, div = views.triptych(a, b, metric, dark=dark,
                                            contour=int(args.contour))
    panels = [("with-MTP", fa, seq), ("without-MTP", fb, seq),
              ("difference", fd, div)]
    hi_w, hi_h = args.hi
    lo_w, lo_h = args.lo
    pad = 8
    surf = hex_to_rgb255(("#1a1a19" if dark else "#fcfcfb"))
    W = hi_w + lo_w + 3 * pad
    H = len(panels) * (hi_h + pad) + pad
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:, :] = surf
    for i, (name, f, norm) in enumerate(panels):
        y = pad + i * (hi_h + pad)
        hi = chrome.compose(rend.render(f, norm, hi_w, hi_h), f, dark=dark,
                            focus=loader.FOCUS_GROUPS)
        canvas[y:y + hi_h, pad:pad + hi_w] = hi
        lo = chrome.compose(rend.render(f, norm, lo_w, lo_h), f, dark=dark,
                            focus=loader.FOCUS_GROUPS, ticks=False)
        big = np.repeat(np.repeat(lo, max(1, hi_h // lo_h), axis=0),
                        max(1, hi_w // lo_w // 2), axis=1)
        bh, bw = min(big.shape[0], hi_h), min(big.shape[1], lo_w)
        canvas[y:y + bh, 2 * pad + hi_w:2 * pad + hi_w + bw] = big[:bh, :bw]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    Image.fromarray(canvas, "RGB").save(args.out, format="PNG", optimize=False)
    print(f"wrote {args.out}  left={hi_w}x{hi_h} right={lo_w}x{lo_h} "
          f"(nearest-magnified {max(1, hi_h // lo_h)}x) backend={backend}")
    return 0


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run-with", help="<run>.jsonl for the with-MTP arm")
    common.add_argument("--run-without", help="<run>.jsonl for the without-MTP arm")
    common.add_argument("--name-with", default="with-MTP")
    common.add_argument("--name-without", default="without-MTP")
    common.add_argument("--demo", action="store_true",
                        help="use the synthetic generator instead of files")
    common.add_argument("--steps", type=int, default=240)
    common.add_argument("--metrics", type=_metrics, default=list(DEFAULT_METRICS),
                        help="comma-separated: " + ",".join(loader.METRICS))
    common.add_argument("--theme", choices=("dark", "light"), default="dark")
    common.add_argument("--contour", action="store_true")
    common.add_argument("--treemaps", type=_treemap_specs,
                        default=list(DEFAULT_TREEMAPS),
                        help="comma-separated area-proportional views: a metric "
                             "name, or rows:<stat> for the row-norm distribution")
    common.add_argument("--treemap-min-px", type=int, default=400,
                        help="a cell smaller than this many pixels is pooled into "
                             "its group's 'n small tensors' cell")
    common.add_argument("--treemap-only", action="store_true",
                        help="skip the depth x step triptychs")

    p = argparse.ArgumentParser("viz", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("show", parents=[common],
                       help="draw inline in this terminal")
    s.add_argument("--protocol", choices=("auto", "kitty", "halfblock"),
                   default="auto")
    s.add_argument("--max-rows", type=int, default=None)
    s.add_argument("--force-cpu", action="store_true",
                   help="use the numpy reference instead of headless GL")
    s.add_argument("--trajectory", action="store_true")
    s.add_argument("--trajectory-group", default="decoder_borrowed")
    s.set_defaults(func=cmd_show)

    t = sub.add_parser("treemap", parents=[common],
                       help="area-proportional view, inline in this terminal")
    t.add_argument("--protocol", choices=("auto", "kitty", "halfblock"),
                   default="auto")
    t.add_argument("--max-rows", type=int, default=None)
    t.add_argument("--force-cpu", action="store_true")
    t.add_argument("--checkpoints", type=int, default=1,
                   help="small multiple: draw the same layout at k points in training")
    t.add_argument("--top", type=int, default=12,
                   help="how many cells to print in the text table")
    # A TERMINAL CELL IS NOT A BROWSER PIXEL.  16 px of area is a legible cell in a
    # 118x76 budget and 400 is not -- at 400 the whole model pools into one cell per
    # group, which is a true summary of nothing.
    t.set_defaults(func=cmd_treemap, treemap_min_px=16)

    h = sub.add_parser("html", parents=[common],
                       help="write the self-contained interactive file")
    h.add_argument("--out", default="figures/mtp_viz.html")
    h.set_defaults(func=cmd_html)

    g = sub.add_parser("png", parents=[common],
                       help="full-res vs terminal-res legibility evidence")
    g.add_argument("--out", default="figures/viz_legibility.png")
    g.add_argument("--hi", type=int, nargs=2, default=(720, 200))
    g.add_argument("--lo", type=int, nargs=2, default=(118, 50))
    g.add_argument("--force-cpu", action="store_true")
    g.add_argument("--treemap-evidence", action="store_true",
                   help="the treemap's low-res evidence instead of the depth x "
                        "step field's")
    g.add_argument("--lo-min-px", type=int, default=16,
                   help="pooling floor for the terminal-budget panel")
    g.set_defaults(func=cmd_png)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
