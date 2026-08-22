# V3: the original object back — checkerboard with harmonic roots

Content restored per directive: the sheared/rotated CHECKERBOARD (2-D
parity, square wave both axes) at an incommensurate fundamental —
period 21.2 px (5.3 cells of 4 px), 512 px, 6 levels, the same
rotation/shear schedules.  A square wave is fundamental + odd
harmonics and the incommensurate period removes the omega = pi
degeneracy of the 64 px board.  Predictor: HARMONIC cascade — the
even-tap interpolating family member annihilating {DC, omega,
3 omega, 5 omega} (seven taps, batched per-cell 7x7 solve; composed
annihilator derived in the module docstring); per-level transported
rates omega_k = 2 pi 2^k / 21.2 on the y pass and both x passes
(the checkerboard oscillates on both axes).  Interior at gauged
levels = row and column index >= 3 (seven-tap settle under edge
replication).  Band = levels {1,2,3} (grids 256/128/64).

## Registered predictions (frozen before any v3 run)

- P-V3a: oracle harmonic cascade interior band energy <= identity/8 on
  the checkerboard, mean over 192 frames; interior and boundary
  reported separately (tax = (full - interior)/full).
- P-V3b: the single-fundamental gauge (DC + omega only, no harmonic
  roots) lands STRICTLY BETWEEN identity and the harmonic cascade on
  interior band energy — the harmonics earn their roots on this
  content; both gap ratios reported.
- P-V3c: matched-budget truncation at half the identity frame-0 knee
  (knee = smallest dyadic budget with identity pixel MSE <= 2e-3):
  gauged beats identity on mean MSE and mean W1 with beats-fraction
  >= 0.9; visually (viewed kymographs): identity shows banding /
  blocking in the dense fans, gauged degradation is
  frequency-tracking.

Videos: gt_c, ztc_identity_c, ztc_single_c, ztc_harmonic_c; sanctioned
export boundary throughout; evidence mirrored to
figures/evidence_mirror/chirplet_lifting_v3/; kymographs viewed before
verdicts.

## Construction amendments (dated, smoke-forced, pre-full-run)

1. Aliasing guard: decimation merges harmonic nodes (e.g. level 2:
   6 omega vs -10 omega separated by 0.12 rad); near-coincident nodes
   make the interpolating solve singular (first smoke: 7e17 band
   energy).  Roots whose node comes within 0.35 rad of an accepted
   node are dropped per level — the merged component IS one tone.
2. Weight-norm guard: the predict is a noise amplifier of gain
   ~max|w| on content outside its annihilated span, compounding
   through the carried chain (second smoke: 4e7 band energy with
   individually-bounded weights).  Root sets are trimmed to the
   largest prefix with solved max|w| <= 2.5; levels with no
   qualifying set stay identity.
Predictions unchanged as registered.

## Results (192 frames, 512 px, ws-2; kymographs viewed)

| pred | verdict | measured |
|---|---|---|
| P-V3a (harmonic >=8x interior collapse) | REFUTED | identity/harmonic interior = 0.139 — the harmonic arm is 7.2x WORSE than identity; boundary tax 0.238 |
| P-V3b (single strictly between) | REFUTED as ordered | measured ordering: single (36,113) < identity (43,585) < harmonic (312,972).  The single-fundamental gauge is the BEST band arm (identity/single 1.21x); adding harmonic roots inverts the ordering |
| P-V3c (gauged beats identity at the knee budget) | REFUTED | MSE identity/harmonic 0.19 (harmonic 5.2x worse), beats-fraction 0.00; W1 0.0319 vs 0.0896; viewed kymographs: identity crisp, single near-identity and slightly soft, harmonic riddled with amplified speckle |

## Mechanism, stated plainly

A pixel-domain square wave's Haar details are sparse EDGE COMBS, not
tones: per line the detail spectrum is a near-flat comb over all odd
harmonics.  A tone-root predictor removes its rooted comb lines but
amplifies everything outside its span by ~max|w|; with the gain capped
at 2.5 the removable fraction (a few lines of many) never repays the
broadband amplification of edge residue, so harmonic roots LOSE on
this content at these scales, and only the fundamental root (weights
~1) nets a modest band gain (1.21x) that still does not survive to
matched-budget reconstruction quality.  The family's wins live where
band energy is genuinely tonal (the v2 gratings: 8x interior, MSE
5.3x) or where the pose/temporal gauge does the work (P-G2, P-T2);
square-wave content at fine scales is edge-sparse and identity-Haar
near-optimal — consistent with v1's finding at the aligned board, now
measured at an incommensurate fundamental with the degeneracies
removed.

## Inventory

Videos (sanctioned export, monochrome-declared; mirrored under
figures/evidence_mirror/chirplet_lifting_v3/videos/): gt_c 11,200,659
B; ztc_identity_c 16,511,945 B; ztc_single_c 14,902,488 B;
ztc_harmonic_c 23,008,764 B.  Kymographs at native 512 (viewed) under
.../kymographs/; receipt checker_receipt.json mirrored.  Knee budget
16,384 of 87,360 detail cells.
