---
name: post-run-review
description: Mandatory gate before reporting any training or evaluation run - figures, distributions, and rate-quality curves or the run did not happen
---

# Post-run review gate

User directive, 2026-08-21, verbatim:

> if there's no figures from the run, the run did not happen.
> if there is no mean and variance on a reported measure, no statistics
> took place. yes, this includes MSE. yes, if you mean reduce the mean
> reduced error of image statistics and don't know the variance of the
> pre reduction mse, the run didn't happen.
> if there is no measurement of autoencoding by rate, even text in text
> out ocr recovery, the run did not happen. yes, that means you need to
> know the variance of the rate measure and figures demonstrating what
> this variation looks like or the run triply did not happen.

## Operational checklist (all three before any run report)

1. FIGURES: pull the run's evidence renders (view PNGs, route
   comparison panels) to the in-repo evidence mirror
   (figures/evidence_mirror/<run>/ — NEVER /tmp; figures and output
   statistics carry semantic meaning in the unforeseeable future and
   agents never fully understand why an experiment is being scoped),
   compose the relevant comparison panels, and LOOK at them before
   writing any claim.  Report page sources live in reports/, render
   scripts in tools/.  A number without its render is unverified.  Include figure
   paths in the report and receipt doc.
2. DISTRIBUTIONS: every reported measure carries mean AND variance (or
   std) over its pre-reduction population - across draws, views,
   documents, and scales.  MSE included: report the variance of
   per-view MSE before any mean reduction.  The route-matrix JSONs
   already carry mean/std per measure; per-draw eval.json files supply
   the population - use them, never a bare scalar.
3. RATE CURVES: autoencoding quality is a function of rate.  Report
   quality-versus-rate (retained rows / scalar coefficients / route
   tokens), with the VARIANCE of the rate measure itself and figures
   showing that variation (rate histogram or per-document scatter).
   For text, OCR recovery versus rate is the ungameable form - verify
   tesseract is present on the eval host, or OCR silently vanishes.

4. VIDEOS: a run that renders video has produced evidence, not a
   byte count.  For every video artifact: extract a pose/schedule-
   spanning contact sheet of frames (ffmpeg, >=6 frames covering the
   content's schedule), VIEW the stills before writing any claim
   about the video, mirror the contact sheets to the in-repo evidence
   mirror, and record byte size AND encoder identity (ffmpeg build
   drift is a measured cross-host effect).  The video files stay on
   the eval host with paths recorded.  A video nobody framed and
   viewed did not render.

Violating any item means the report may not claim the run occurred.
