# render_sample_pages.py -- write pages OUT OF A BUILT CORPUS SHARD to figures/ so they can
# be LOOKED AT.
#
# EVERY PIXEL HERE IS THE CORPUS.  This tool renders nothing.  It opens a pairs.npz written
# by data/prepare_tinystories_jxl.py, pulls the JPEG XL BITSTREAM for a row, and hands it to
# djxl.  The PNG is that decode.  So the page it shows went TinyStories text -> pdflatex or
# lualatex -> pdftoppm -> image_arms.render_page -> cjxl -q 90, with no step of it
# reconstructed, re-rendered or approximated here.
#
# WHAT THIS FILE USED TO BE, DELETED RATHER THAN KEPT BEHIND A FLAG.  Its previous cut set
# the text with FreeType through PIL (Times New Roman / Arial / Courier New standing in for
# cmr / cmss / cmtt) because the machine it ran on had no LaTeX.  It composited that through
# the genuine arms and the genuine codec, so the pages LOOKED like corpus pages and were
# not: two thirds of the typeface strata were the wrong foundry and the fourth was the only
# real one.  A stand-in that produces a plausible artifact is the failure mode this repo
# keeps getting caught by, so there is no stand-in path here any more and no flag that
# restores one.  If the npz does not exist, build it -- the toolchain is documented at the
# top of data/prepare_tinystories_jxl.py and installs without root.
#
# usage:
#   uv run python data/prepare_tinystories_jxl.py --num_stories 400 --workers 8 \
#       --out data/tinystories_jxl_shard400/pairs.npz
#   uv run python tools/render_sample_pages.py --npz data/tinystories_jxl_shard400/pairs.npz

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data"))
import image_arms as A                                                    # noqa: E402
import prepare_tinystories_jxl as P                                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/tinystories_jxl_shard400/pairs.npz",
                    help="a shard written by data/prepare_tinystories_jxl.py")
    ap.add_argument("--per_arm", type=int, default=3,
                    help="pages per arm. the arms are a PARTITION of the corpus, so this "
                         "takes the first --per_arm rows that landed on each one; it does "
                         "not force an arm onto a row drawn for another.")
    ap.add_argument("--out", default="figures/pages_real")
    ap.add_argument("--per_family", type=int, default=1,
                    help="additionally, this many pages per TYPEFACE, so all four faces "
                         "(including the synthesized tall one) can be seen. 0 to skip.")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = np.load(args.npz, allow_pickle=False)
    arms, fams = list(d["arm_names"]), list(d["font_family_names"])
    blobs = P._unpack_blobs(d["jxl_data"], d["jxl_offsets"])
    enc_off = d["enc_offsets"]
    n = len(blobs)
    print(f"{args.npz}: {n} pages, codec {d['codec_version']}, "
          f"q{int(d['jxl_quality'])} effort {int(d['jxl_effort'])}, "
          f"page {tuple(d['page_shape'])}")

    picks = []
    for ai, aname in enumerate(arms):
        idx = np.nonzero(d["arm"] == ai)[0][:args.per_arm]
        picks += [(int(i), "arm") for i in idx]
    for fi, fname in enumerate(fams):
        idx = np.nonzero(d["font_family"] == fi)[0]
        idx = [i for i in idx if int(i) not in {p for p, _ in picks}][:args.per_family]
        picks += [(int(i), "face") for i in idx]

    lines = []
    for i, why in picks:
        # THE DECODE, from the bitstream. not d["img"] -- that is the same bytes, but going
        # through djxl here is what makes this file unable to show anything the codec did
        # not produce.
        dec = A.jxl_decode(blobs[i])
        fam = fams[int(d["font_family"][i])]
        ser = list(d["font_series_names"])[int(d["font_series"][i])]
        shp = list(d["font_shape_names"])[int(d["font_shape"][i])]
        arm = arms[int(d["arm"][i])]
        chars = int(enc_off[i + 1] - enc_off[i])
        clip = ["no", "bottom", "top", "both"][int(d["clipped"][i])]
        name = (f"row{i:04d}_{why}_{arm}_{fam}-{ser}{shp}"
                f"_{float(d['font_size'][i]):.0f}pt_{chars}chars.png")
        p = os.path.join(args.out, name)
        Image.fromarray(dec).save(p)
        rec = {
            "png": p, "row": i, "arm": arm,
            "family": fam, "series": ser, "shape": shp,
            "font_size_pt": float(d["font_size"][i]),
            "baselineskip_pt": float(d["baselineskip"][i]),
            "aspect_scale": float(d["aspect_scale"][i]),
            "column_w_pt": float(d["column_w"][i]),
            "y_offset_pt": float(d["y_offset"][i]),
            "story_chars": chars,
            "engine": P.FAMILY_ENGINE[fam],
            "block_top_pt": float(d["block_top"][i]),
            "block_bottom_pt": float(d["block_bottom"][i]),
            "clipped": clip,
            "jxl_bytes": int(d["jxl_bytes"][i]),
            "q90_rmse8": float(d["q90_rmse"][i]),
            "q90_psnr_db": float(d["q90_psnr"][i]),
        }
        lines.append(rec)
        print(f"{p}\n    arm={arm} {fam}/{ser}/{shp} {rec['font_size_pt']:.0f}pt "
              f"engine={rec['engine']} lead={rec['baselineskip_pt']:.1f}pt "
              f"aspect={rec['aspect_scale']:.2f} col={rec['column_w_pt']:.0f}pt "
              f"y={rec['y_offset_pt']:.0f}pt chars={chars} "
              f"block=[{rec['block_top_pt']:.0f},{rec['block_bottom_pt']:.0f}]pt "
              f"clipped={clip} jxl={rec['jxl_bytes']}B psnr={rec['q90_psnr_db']:.1f}dB")

    man = os.path.join(args.out, "manifest.json")
    with open(man, "w") as fh:
        json.dump({"npz": os.path.abspath(args.npz),
                   "codec_version": str(d["codec_version"]),
                   "typesetter": P.toolchain_version().replace("\n            ", " | "),
                   "note": "every png is a djxl decode of the shard's own bitstream; "
                           "nothing here re-renders a page",
                   "pages": lines}, fh, indent=1)
    print(f"\n{len(lines)} pages -> {args.out}  (manifest {man})")


if __name__ == "__main__":
    main()
