#!/usr/bin/env python
# render_pedal.py -- ONE quality bracket, ONE pedal, ONE output. Run it again for another.
#
# The bracket and the pedal are arguments, so three brackets is three invocations and not a
# branch in here. An earlier cut of this file rendered all three side by side in a triptych,
# which meant the panel count was baked into the frame layout, the encoder geometry and the
# loop -- three outputs would have been a rewrite rather than a flag. If a config cannot be
# run N times for N outputs the module is wrong, so it is one config now.
#
# ONE CLOCK, TWO COORDINATES. The turntable runs the whole way through and the pedal comes
# in at `--engage`; they are not two acts. An earlier cut froze the camera when the pedal
# started so a viewer could "separate the causes", which is an ablation's reasoning and
# encodes the wrong idea -- that a camera transform and a coefficient transform are
# different kinds of thing that must take turns. See pedalpumper.schedule().
#
# The strip under the frame is the instrument panel: the lit region is the pass band over
# normalised frequency, the bar beneath it is log(live coefficients). Rectangles, not text,
# because a font is a dependency and these are two numbers.
#
# NO PNG IS WRITTEN. Frames stream to the encoder.

import argparse
import math
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.terminal_host import terminal_host_array  # noqa: E402
import dragonsdf                                                        # noqa: E402
import dragonspiral                                                     # noqa: E402
import fieldrender as FR                                                # noqa: E402
import highdim                                                          # noqa: E402
import pedalpumper as PP                                                # noqa: E402
import surface_chroma                                                   # noqa: E402

BAR_H = 20
BAR_BG = torch.tensor([18, 20, 26], dtype=torch.uint8)


def instrument(width, lo, hi, live, live_ref, c_in, c_out):
    """[BAR_H, width, 3]: the pass band over frequency, and log(live coefficients)."""
    strip = BAR_BG.expand(BAR_H, width, 3).clone()
    f = (torch.arange(width, dtype=torch.float32) + 0.5) / width
    inband = (torch.ones(width, dtype=torch.bool) if (lo, hi) == PP.HOLD_BAND
              else (f >= lo) & (f <= hi))
    strip[2:BAR_H // 2 - 1, inband] = (c_out * 255.0).to(torch.uint8)
    frac = min(1.0, math.log10(max(live, 1.0)) / max(math.log10(max(live_ref, 10.0)), 1e-6))
    strip[BAR_H // 2 + 1:BAR_H - 2, :max(int(frac * width), 1)] = \
        (c_in * 255.0).to(torch.uint8)
    return strip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, required=True, help="the JPEG-analogous bracket")
    ap.add_argument("--pedal", default="overdrive", choices=list(PP.PEDALS))
    ap.add_argument("--drive", type=float, default=0.9)
    ap.add_argument("--echo_delay", type=int, default=0, help="0 disables the Morton echo")
    ap.add_argument("--echo_mix", type=float, default=0.5)
    ap.add_argument("--side", type=int, default=96)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--tile", type=int, default=20)
    ap.add_argument("--steps", type=int, default=44)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--width", type=float, default=0.30)
    ap.add_argument("--turns", type=float, default=1.0)
    ap.add_argument("--engage", type=float, default=0.5)
    ap.add_argument("--choreograph", action="store_true",
                    help="sweep the band along the MEASURED response instead of linearly")
    ap.add_argument("--fov", type=float, default=40.0)
    ap.add_argument("--dist", type=float, default=3.4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.size % a.tile:
        raise SystemExit(f"--size {a.size} must be a whole number of --tile {a.tile}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    sheet = dragonsdf.DragonSheet()
    verts, _ = dragonspiral.icosahedron()
    full = highdim.encode_sparse(dragonsdf.block_sampler(sheet, a.side), (a.side,) * 3,
                          (a.block,) * 3, energy_drop=0.004, chunk=64)
    field = PP.bucket(full, a.quality)
    live_ref = PP.live_coefficients(field)
    print(f"q{a.quality}: {live_ref:,} coefficients in "
          f"{field.summary()['blocks_stored']:,} blocks; pedal={a.pedal} drive={a.drive}"
          + (f" echo d={a.echo_delay} mix={a.echo_mix}" if a.echo_delay else ""))

    plan = None
    if a.choreograph:
        cs, rs = PP.response_curve(field, a.pedal, a.drive, width=a.width, samples=48)
        plan, dom = PP.choreograph(cs, rs)
        print(f"  choreographed: live domain [{dom[0]:.2f}, {dom[1]:.2f}] of [0, 1]; "
              f"the sweep never travels outside it")

    c_in, c_out = surface_chroma.tint_pair(0)
    h, w = a.size + BAR_H, a.size
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "libx264", "-pix_fmt",
         "yuv420p", "-crf", "17", a.out], stdin=subprocess.PIPE)

    led = FR.Ledger()
    for i in range(a.frames):
        # ONE CLOCK: the angle and the band are two coordinates of the same schedule, not
        # two acts. The turntable does not stop when the pedal comes in.
        u = i / max(a.frames - 1, 1)
        angle, (lo, hi) = PP.schedule(u, turns=a.turns, width=a.width,
                                      engage=a.engage, plan=plan)
        f = PP.stomp(field, a.pedal, a.drive, lo, hi)
        if a.echo_delay:
            f = PP.echo(f, a.echo_delay, a.echo_mix * (0.0 if u < a.engage else 1.0))
        frame = torch.zeros(h, w, 3, dtype=torch.uint8)
        frame[:a.size] = FR.render_frame(f, sheet, verts, a.size, a.fov, a.dist, angle,
                                         a.steps, a.tile, c_in, c_out, led)
        frame[a.size:] = instrument(w, lo, hi, PP.live_coefficients(f), live_ref,
                                    c_in, c_out)
        proc.stdin.write(terminal_host_array(frame).tobytes())
        if i % 15 == 0:
            band = "hold" if (lo, hi) == PP.HOLD_BAND else f"[{lo:+.2f},{hi:+.2f}]"
            print(f"  frame {i:3d}/{a.frames}  band {band:>14}  "
                  f"coefficients {PP.live_coefficients(f):,}")
    proc.stdin.close()
    proc.wait()
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
