#!/usr/bin/env python
# build_fields.py -- the corpus as COEFFICIENTS, built as a saturating pipeline.
#
# WHAT THIS REPLACES AND WHY. prepare_tinystories_jxl.py measured out at 362.7 ms/page:
# cjxl 130.3 (35.9%), numpy compositing 120.5 (33.2%), LaTeX+pdftoppm 92.2 (25.4%), djxl
# 19.7 (5.4%). Thirty workers reached 20 pages/s against an ideal 83 -- 24% parallel
# efficiency -- with four RTX 5090s at 0% the entire time. Two things were wrong and only
# one of them was scheduling.
#
# THE STORED ARTIFACT IS NOT PIXELS. "The q90 decode is the image" was an inherited claim,
# not a specification, and it cost 41.3% of the pipeline to maintain. A support of
# coefficients is the image. So cjxl and djxl are not optimised, they are simply not part
# of this program -- and what replaces them reports its own lossiness exactly
# (`gpu_arms.to_coefficients` sorts magnitudes and cuts at a squared-sum budget) where q90
# reported a quality number nobody can invert.
#
# THE REST IS PIPELINING, NOT TRIMMING. Every stage that was here is still here and several
# now run at higher settings, because the fix for a starved pipeline is more fat on the
# fryer, not less work:
#
#   stage 1  CPU x N workers   LaTeX -> pdftoppm -> coverage, AND arm 0's dragon layer,
#                              which is a page-resolution SDF independent of the text and
#                              therefore free to overlap the typesetting it used to follow
#                              |  queue, depth `--prefetch` batches
#   stage 2  GPU               compose (48x the numpy path, measured) -> separable DCT ->
#                              exact sparsify -> coefficient support
#                              |
#   stage 3  CPU               pack, checkpoint
#
# pdflatex is single-threaded and not ours to rewrite today, so it sets the ceiling: at
# ~92 ms/page across N threads the pipeline runs at N/0.092 pages/s and the GPU stage, at
# ~2.5 ms/page, absorbs ~37 CPU workers per card. That is the whole design -- keep stage 1
# saturated and stage 2 never waits.

import argparse
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import image_arms as A                                                   # noqa: E402
import page                                                              # noqa: E402
import prepare_tinystories_jxl as P                                      # noqa: E402
import gpu_dragon as GD                                                  # noqa: E402

FIELD_MEASURED = {"d_occupancy": np.float32, "d_min_contrast": np.float32,
                  "x_height_px": np.float32, "c_period_px": np.float32,
                  "w_amp_px": np.float32, "coef_kept": np.int32,
                  "coef_discarded": np.float32, "coef_bytes": np.int32}


def coverage_batch(job):
    """STAGE 1, in a worker: items -> (coverage uint8, x-heights). LaTeX AND NOTHING ELSE.

    An earlier cut of this function also built arm 0's dragon layer here, on the argument
    that a polygon fill and an exact distance transform are branchy work a 5090 would run
    badly. That was an assumption, and measuring it killed it: the layer is 112 ms/page of
    which 100% is data-parallel over pixels, and batched on the card it is 3.2 ms. Leaving
    it here made the worker 112 ms/page instead of 71 and dropped the CPU ceiling from 450
    pages/s to 286 for no reason at all.

    So the worker now does the ONE thing that is genuinely serial and genuinely not ours:
    pdflatex. Everything downstream of the coverage raster is the GPU's.

    Bisecting retry is kept verbatim from render_batch: one unrenderable story in 400
    batches must not destroy the run."""
    batch_idx, items, font_dir, arm_rows = job
    n = len(items)
    covs = [None] * n                     # ragged: one [pg.h, pg.render_w] uint8 per page
    dmask = {}                            # (page, rendition) -> (curve, enclosed) bool
    xh = np.zeros(n, np.float32)
    extent = np.zeros((n, 2), np.float32)
    lay = {k: np.zeros(n, np.float32) for k in P.LAYOUT_MEASURED}
    meas = {k: np.zeros(n, v) for k, v in FIELD_MEASURED.items()}
    ok = np.zeros(n, dtype=bool)

    # PARTITIONED BY ENGINE ONLY. The page size is a PER-PAGE primitive in both engines
    # (\pdfpagewidth / \pagewidth), so one multipage run holds every drawn shape and the
    # 100-page batch survives. Partitioning by (engine, page) instead cost 14x.
    groups = {}
    for i, (_, row, _) in enumerate(items):
        groups.setdefault(P.FAMILY_ENGINE[P.FAMILIES[row["font_family"]]], []).append(i)

    def attempt(engine, idx):
        if not idx:
            return
        try:
            with tempfile.TemporaryDirectory(prefix=f"tsfld_{batch_idx}_") as td:
                got = P._render_pages([items[i] for i in idx], td,
                                      f"batch {batch_idx} {engine}"
                                      f"[{idx[0]}..{idx[-1]}]", engine, font_dir)
            for i, (cov, hd, st) in zip(idx, got):
                arm_row = items[i][2]
                fam = P.FAMILIES[items[i][1]["font_family"]]
                x = A.x_height_px(st["size_final"], fam)
                row = dict(arm_row, **A.resolve_scales(arm_row, x))
                c = np.asarray(cov, np.float32)
                covs[i] = np.clip(c * 255.0 if c.max() <= 1.0 else c, 0, 255).astype(np.uint8)
                xh[i] = x
                extent[i] = hd
                for k in lay:
                    lay[k][i] = st[k]
                for k in ("x_height_px", "c_period_px", "w_amp_px"):
                    meas[k][i] = row[k]
                # ARM 0's GEOMETRY, HERE. The curve and its enclosed cells are a function of
                # the arm draw and the page shape only -- never of the text -- so they cost
                # nothing to compute while pdflatex is running, and computing them in the GPU
                # consumer meant a device-to-host round trip inside the saturated stage.
                for rend, rows_r in enumerate(arm_rows):
                    arow = rows_r[i]
                    if int(arow["arm"]) != 0:
                        continue
                    r0 = dict(arow, **A.resolve_scales(arow, x))
                    dmask[(i, rend)] = GD.dragon_masks(r0, page.Page.from_row(items[i][1]))
                ok[i] = True
            return
        except Exception as exc:
            if len(idx) == 1:
                print(f"  [batch {batch_idx}] dropping story {idx[0]}: {exc}", flush=True)
                return
            mid = len(idx) // 2
            attempt(engine, idx[:mid])
            attempt(engine, idx[mid:])

    for engine, idx in groups.items():
        attempt(engine, idx)
    lifts = np.array([lay["lay_y0"][i]
                      + P.FAMILY_ASCENT_EM[P.FAMILIES[r["font_family"]]]
                      * lay["size_final"][i]
                      for i, (_, r, _) in enumerate(items)], np.float32)
    md = P.measure_block(extent, lifts,
                         np.array([r["page_h"] for _, r, _ in items], np.float32))
    md = {k: v.astype(P.MEASURED_DTYPES[k]) for k, v in md.items()}
    md.update({k: v.astype(P.MEASURED_DTYPES[k]) for k, v in lay.items()})
    return batch_idx, covs, dmask, xh, meas, md, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_stories", type=int, default=200_000)
    ap.add_argument("--skip_stories", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--prefetch", type=int, default=4,
                    help="stage-1 batches allowed to run ahead of the GPU. this is the "
                         "queue depth that keeps the pipeline from lockstepping.")
    ap.add_argument("--gpu_batch", type=int, default=64)
    ap.add_argument("--flush_elems", type=int, default=120_000_000,
                    help="coefficients allowed to accumulate on the card before the ragged "
                         "threshold pass runs. This is what amortises the device-to-host "
                         "transfer across pages of DIFFERENT shapes.")
    ap.add_argument("--renditions", type=int, default=1,
                    help="independent ARM draws per typeset page. The text->image mapping "
                         "is parametric and the arms are drawn from the seed alone, so a "
                         "rendition costs one GPU composite and NO CPU: the coverage raster "
                         "is already paid for. Stage 1 blocks only 25%% of wall, so this is "
                         "how the idle CPU headroom turns into corpus.")
    ap.add_argument("--energy_drop", type=float, default=0.002)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="data/tinystories_fields/fields.npz")
    ap.add_argument("--checkpoint_dir", default=None)
    ap.add_argument("--seed", type=int, default=20260725)
    ap.add_argument("--corpus_split", default="train")
    ap.add_argument("--corpus_dir", default=P.CORPUS_DIR)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()

    ckpt = args.checkpoint_dir or (args.out + ".parts")
    os.makedirs(ckpt, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print("typesetter: " + P.toolchain_version())
    print(f"stored form: CDF 9/7 wavelet coefficient support at the page's own shape, "
          f"energy_drop={args.energy_drop} -- no JXL, no pixels, no divisibility")

    font_dir = os.path.join(ckpt, "font")
    os.makedirs(font_dir, exist_ok=True)
    P.build_tall_font(os.path.join(font_dir, "tallface.ttf"))

    path = P.fetch_corpus(args.corpus_split, args.corpus_dir)
    stories = list(P.iter_stories(path, args.num_stories, args.skip_stories))
    lens = np.array([len(s) for s in stories])
    n = len(stories)
    print(f"corpus: {path}\n{n} stories [{args.skip_stories}..{args.skip_stories + n}), "
          f"{lens.min()}..{lens.max()} chars")

    params = P.sample_layout(n, args.seed)
    params["story_chars"] = lens.astype(np.int32)
    # ONE ARM DRAW PER RENDITION. Disjoint seeds, so rendition r of story i is an
    # independent draw over backgrounds, subpixel geometry and wash -- same glyphs, same
    # layout, different image. A codec that memorises the arm cannot also reconstruct the
    # text, which is the point of having the arms at all.
    arm_sets = [A.sample_arms(n, args.seed + r * 7919) for r in range(args.renditions)]
    arms = arm_sets[0]
    lrows = [{k: v[i].item() for k, v in params.items()} for i in range(n)]
    arows = [{k: v[i].item() for k, v in arms.items()} for i in range(n)]
    print("arms drawn:   " + ", ".join(
        f"{a}={c}" for a, c in zip(A.ARMS, np.bincount(arms["arm"], minlength=len(A.ARMS)))))

    n_batches = (n + P.BATCH_PAGES - 1) // P.BATCH_PAGES
    todo = []
    for bi in range(n_batches):
        lo = bi * P.BATCH_PAGES
        if not args.restart and os.path.exists(os.path.join(ckpt, f"part_{bi:05d}.npz")):
            continue
        todo.append((bi, list(zip(stories[lo:lo + P.BATCH_PAGES],
                                  lrows[lo:lo + P.BATCH_PAGES],
                                  arows[lo:lo + P.BATCH_PAGES])), font_dir,
                     [[{k: np.asarray(v)[j].item() for k, v in a.items()}
                       for j in range(lo, min(lo + P.BATCH_PAGES, n))]
                      for a in arm_sets]))
    print(f"{n_batches - len(todo)}/{n_batches} batches already on disk, "
          f"{len(todo)} to build")
    if not todo:
        return 0

    # THE POOL IS CREATED BEFORE CUDA IS TOUCHED. fork() after a CUDA context exists gives
    # children a context they cannot use; they never call into it here, but the ordering is
    # free and the failure it prevents is not.
    from multiprocessing import Pool
    pool = Pool(args.workers)
    with tempfile.TemporaryDirectory(prefix="tsfld_warm_") as td:
        warm = [it for it in todo[0][1]
                if P.FAMILY_ENGINE[P.FAMILIES[it[1]["font_family"]]] == "lualatex"][:1]
        if warm:
            P._render_pages(warm, td, "warmup", "lualatex", font_dir)

    import torch                                                          # noqa: E402
    import gpu_arms as G                                                  # noqa: E402
    import arbfield as AF                                                 # noqa: E402
    dev = torch.device(args.device)
    print(f"stage 1: {args.workers} CPU workers, prefetch {args.prefetch} batches")
    print(f"stage 2: {dev} "
          f"({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}), "
          f"gpu_batch {args.gpu_batch}\n")
    print(f"{'pages':>8} {'pages/s':>9} {'stage1 wait':>12} {'stage2':>9} "
          f"{'KB/page':>9} {'kept':>7} {'discarded':>10}")

    t0 = time.time()
    done_pages, wait_s, gpu_s, kb_tot, keep_tot, disc_tot = 0, 0.0, 0.0, 0.0, 0, 0.0

    # BOUNDED DISPATCH. imap_unordered pulls from `todo` as fast as the workers will go and
    # buffers every result the consumer has not reached yet. At renditions > 1 the GPU is
    # the slower stage, so 16 workers each returning a 92 MB coverage batch outran it and
    # the queue grew without limit -- 30.7 GB peak and the kernel OOM killer took the unit.
    # Only `workers + prefetch` jobs are outstanding now, which caps the buffer at about
    # 2 GB and turns the queue into the backpressure it was supposed to be.
    todo_it = iter(todo)
    pending, drained = [], False
    limit = args.workers + args.prefetch
    while True:
        while len(pending) < limit and not drained:
            try:
                pending.append(pool.apply_async(coverage_batch, (next(todo_it),)))
            except StopIteration:
                drained = True
        if not pending:
            break
        tw = time.time()
        bi, covs, dmask, xh, meas, md, ok = pending.pop(0).get()
        wait_s += time.time() - tw

        tg = time.time()
        lo = bi * P.BATCH_PAGES
        live = np.flatnonzero(ok)
        idx_all, val_all, off = [], [], [0]
        story, rend_of, kept, disc, pshape = [], [], [], [], []
        # BUCKETED BY SHAPE FOR THE TRANSFORM, CONCATENATED RAGGED FOR THE THRESHOLD.
        # The wavelet needs a shape; the threshold does not. Pages are grouped by geometry
        # only for compose and the transform, then their coefficient sequences are
        # concatenated -- no padding, no common length -- so one nonzero and one
        # device-to-host transfer serve the whole batch instead of one per page.
        by_shape = {}
        for i in live:
            by_shape.setdefault(covs[i].shape, []).append(int(i))
        seqs, aps, meta = [], [], []

        def flush():
            if not seqs:
                return
            for (ix, vl, dc), (i, rend, shp, lv) in zip(
                    AF.encode_ragged(seqs, aps, args.energy_drop), meta):
                idx_all.append(ix)
                val_all.append(vl)
                off.append(off[-1] + len(ix))
                story.append(lo + i)
                rend_of.append(rend)
                kept.append(len(ix))
                disc.append(dc)
                pshape.append(shp + (lv,))
                meas["coef_kept"][i] = len(ix)
                meas["coef_discarded"][i] = dc
                meas["coef_bytes"][i] = len(ix) * 6
            seqs.clear()
            aps.clear()
            meta.clear()

        budget = 0
        for shp, members in by_shape.items():
            for s0 in range(0, len(members), args.gpu_batch):
                sel = np.array(members[s0:s0 + args.gpu_batch], dtype=np.int64)
                pg = page.Page(shp[1] // A.SUBPX, shp[0])
                # UPLOAD THE UINT8 ONCE PER SLICE, NOT ONCE PER RENDITION. Converting to
                # float32 and dividing by 255 on the host cost 1.9 ms/page of single-threaded
                # numpy in the consumer -- more than the entire composite -- and shipped four
                # times the bytes over PCIe. The card does it inside the first kernel that
                # reads the buffer, and the coverage is the same across renditions.
                cov = torch.from_numpy(np.stack([covs[i] for i in sel])).to(
                    dev, non_blocking=True).to(torch.float16).div_(255.0)
                for rend in range(args.renditions):
                    arms_r = arm_sets[rend]
                    rows = G.rows_to_torch(arms_r, lo + sel, xh[sel])
                    a0 = [j for j in range(len(sel))
                          if int(arms_r["arm"][lo + sel[j]]) == 0]
                    dl = torch.zeros(len(sel), pg.h, pg.w, 3, device=dev)
                    if a0:
                        drows = [dict({k: np.asarray(v)[lo + int(sel[j])].item()
                                       for k, v in arms_r.items()},
                                      **A.resolve_scales(
                                          {k: np.asarray(v)[lo + int(sel[j])]
                                           for k, v in arms_r.items()}, float(xh[sel[j]])))
                                 for j in a0]
                        bgs = [np.array([r["bg_r"], r["bg_g"], r["bg_b"]], np.float32)
                               for r in drows]
                        layer, occ, con = GD.dragon_layer(
                            drows, bgs, pg, dev,
                            masks=[dmask[(int(sel[j]), rend)] for j in a0])
                        if bool((con < A.DRAGON_CONTRAST_FLOOR - 1e-4).any()):
                            raise AssertionError(
                                "dragon anchor contrast below the floor; the arm must be "
                                "plainly visible in every draw")
                        dl[a0] = layer
                        for jj, j in enumerate(a0):
                            meas["d_occupancy"][int(sel[j])] = float(occ[jj])
                            meas["d_min_contrast"][int(sel[j])] = float(con[jj])
                    rgb = G.compose(cov, rows, dl, dev)
                    seq, ap, lv = AF.flatten(rgb.permute(0, 3, 1, 2).float())
                    for j in range(len(sel)):
                        seqs.append(seq[j])
                        aps.append(ap)
                        meta.append((int(sel[j]), rend, (3, pg.h, pg.w), lv))
                        budget += int(seq.shape[1])
                    if budget > args.flush_elems:
                        flush()
                        budget = 0
        flush()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        gpu_s += time.time() - tg

        np.savez(os.path.join(ckpt, f"part_{bi:05d}.npz"),
                 coef_idx=(np.concatenate(idx_all) if idx_all
                           else np.zeros(0, np.int32)),
                 coef_val=(np.concatenate(val_all) if val_all
                           else np.zeros(0, np.float16)),
                 coef_off=np.array(off, np.int64), live=live.astype(np.int32), ok=ok,
                 story=np.array(story, np.int64), rendition=np.array(rend_of, np.int32),
                 # (C, H, W, levels) per emitted page: a shard is self-describing, because
                 # the flat coefficient index only means something against its own shape.
                 pshape=np.array(pshape, np.int32).reshape(-1, 4),
                 **{"m_" + k: v for k, v in meas.items()},
                 **{"t_" + k: v for k, v in md.items()})

        done_pages += len(live) * args.renditions
        keep_tot += int(sum(kept))
        disc_tot += float(sum(disc))
        kb_tot += float(sum(kept)) * 6 / 1024.0
        el = time.time() - t0
        print(f"{done_pages:>8} {done_pages / el:>9.1f} {wait_s:>11.0f}s {gpu_s:>8.0f}s "
              f"{kb_tot / max(done_pages, 1):>9.1f} "
              f"{keep_tot / max(done_pages, 1):>7.0f} "
              f"{disc_tot / max(done_pages, 1):>9.4f}", flush=True)
    pool.close()
    pool.join()

    el = time.time() - t0
    print(f"\n{done_pages} pages in {el:.0f}s = {done_pages / el:.1f} pages/s")
    print(f"  stage 1 (CPU, {args.workers} threads) blocked stage 2 for {wait_s:.0f}s "
          f"({100 * wait_s / el:.0f}% of wall)")
    print(f"  stage 2 (GPU) ran {gpu_s:.0f}s ({100 * gpu_s / el:.0f}% of wall) "
          f"-> headroom for {wait_s / max(gpu_s, 1e-9):.0f}x more CPU")
    print(f"  stored {kb_tot / 1024:.1f} MB = {kb_tot / max(done_pages, 1):.1f} KB/page "
          f"of COEFFICIENTS; mean discarded energy "
          f"{disc_tot / max(done_pages, 1):.5f} (target {args.energy_drop})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
