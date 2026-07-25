"""`python -m viz` -- draw the same encoding into the terminal and into an HTML file."""

import argparse
import os
import sys

import numpy as np

from . import chrome, loader, terminal, views
from .html import build_payload, write_html
from .lines import draw_trajectory
from .palette import INK_SECONDARY, hex_to_rgb255

DEFAULT_METRICS = ("grad_l2", "update_l2", "drift_rel", "eff_step",
                   "stable_rank_update")
DEFAULT_HISTS = (("decoder_borrowed", "update_abs"),
                 ("decoder_other", "update_abs"))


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


def _load_pair(args):
    if args.demo or not (args.run_with and args.run_without):
        a, b = loader.synthetic_pair(n_steps=args.steps)
    else:
        a = loader.load_run(args.run_with, name="with-MTP")
        b = loader.load_run(args.run_without, name="without-MTP")
    return loader.align_runs(a, b)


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
    a, b = _load_pair(args)
    dark = 0 if args.theme == "light" else 1
    tris = [(m,) + views.triptych(a, b, m, dark=dark, contour=int(args.contour))
            for m in args.metrics]
    hists = []
    for g, stat in DEFAULT_HISTS:
        hists.append((g, stat) + views.hist_triptych(a, b, g, stat, dark=dark,
                                                     contour=int(args.contour)))
    trajs = [views.sketch_trajectory(a, b, g, "update")
             for g in loader.FOCUS_GROUPS]
    payload = build_payload(tris, hists, trajs, a.group_order, loader.FOCUS_GROUPS,
                            meta={"with": a.name, "without": b.name,
                                  "n_steps": int(a.n_steps),
                                  "n_tensors": len(a.tensor_names)})
    path = write_html(args.out, payload)
    print(f"wrote {path} ({os.path.getsize(path)} bytes, no external references)")
    return 0


def _metrics(s):
    names = [x.strip() for x in s.split(",") if x.strip()]
    bad = [n for n in names if n not in loader.METRICS]
    assert not bad, f"unknown metric(s) {bad}; have {list(loader.METRICS)}"
    return names


def cmd_png(args):
    """TASK 2 evidence: the same field at full res and at terminal res.

    Terminal res is the REAL budget -- one pixel per cell column, two per cell
    row -- and the low-res panel is produced by the same shader with the same
    uniforms, area-averaging inside the fragment.  If the conclusion is not
    legible in the right-hand column the encoding is wrong, not the terminal.
    """
    from PIL import Image
    a, b = _load_pair(args)
    dark = 0 if args.theme == "light" else 1
    rend, backend = _renderer(prefer_gl=not args.force_cpu)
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
    common.add_argument("--demo", action="store_true",
                        help="use the synthetic generator instead of files")
    common.add_argument("--steps", type=int, default=240)
    common.add_argument("--metrics", type=_metrics, default=list(DEFAULT_METRICS),
                        help="comma-separated: " + ",".join(loader.METRICS))
    common.add_argument("--theme", choices=("dark", "light"), default="dark")
    common.add_argument("--contour", action="store_true")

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
    g.set_defaults(func=cmd_png)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
