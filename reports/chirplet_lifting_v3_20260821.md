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

## Results

(scored below after the run; registrations above are frozen)
