# 2-D chirplet gauged lifting: registered predictions and results

Construction: 2-D chirplet gauged lifting = (exact pose gauge:
Paeth three-shear + signed-permutation quarter turn, hoisted to
src/data/gauged_lifting_2d.py) composed with (1-D chirp-gauged lifting
along each canonicalized axis, per-cell gauge-rate operands, from the
src/data/chirp_gauged_lifting.py recurrence family). Gauge program =
per-frame (theta, shear) + per-level per-cell rate tensors, typed as
header metadata, never payload. Predictor families: identity (Haar),
tone (2-tap sinusoid recurrence, the audio pilot's), cascade (3-tap,
annihilator polynomial (S-1)(S^2-2cos(omega)S+1): one root for DC, a
conjugate pair for the tone — the pilot's "cascaded predict steps,
one root per tracked component").

Oracle gauge for the spinner, closed form from the schedule: canonical
board period 64 px; at analyze level k the decimated pattern has
period 64/2^k samples, a pure tone + DC exactly when the period is 4
(k=4, omega=pi/2) or 2 (k=5, omega=pi) samples. Oracle = cascade gauge
at k in {4,5} with omega_k = 2*pi*2^k/64, identity elsewhere (per-cell
constant tensors exercising the per-cell operand API). Controls:
wrong-rate (0.7x omega at the same levels), and the 2-tap tone gauge
without its DC root at the same levels.

## Registered predictions (committed before any run)

- P-C1: the identity gauge program reproduces the existing Haar
  analysis and synthesis EXACTLY — max-abs coefficient difference 0.0
  (identical arithmetic path) on all 192 frames.
- P-C2: round-trip max-abs error at the 1e-12 class (float64) for the
  oracle-cascade, wrong-rate, and 2-tap tone programs across all 192
  frames — invertibility independent of gauge, the family's defining
  property, 2-D instance.
- P-C3, oscillatory bands k in {4,5} on the canonical board, mean over
  the schedule: (a) oracle-cascade band detail energy <= identity/10;
  (b) wrong-rate band energy >= 5x oracle (mismatch cost);
  (c) 2-tap tone (no DC root) band energy >= 2x IDENTITY — the DC
  leak dwarfs the tone gain, so the cascade structure is load-bearing
  (the pilot's honest-negative law, 2-D instance).
- P-C4: at matched row budget (budget = oracle mid-anchor retained,
  per frame), rendered as video over the full 192-frame schedule (gt,
  ztc_identity, ztc_gauged, ztc_wronggauge): oracle beats identity on
  pixel MSE on >= 90% of frames with mean MSE ratio identity/oracle
  >= 2x, lower hist-W1; degradation morphology from viewed kymographs:
  identity shatters axis-aligned, gauged degrades along the content's
  pose.
- P-C5: chirp-gauged coefficient documents flow through the real-AE
  chain with the IDENTICAL module inventory (project_scale_values ->
  backbone -> latent_projection -> latent_embedding ->
  metadata_embedding -> forward_packed_content -> patch-output bank)
  and zero mechanism changes; video rendered.

## Results

(to be scored below this line after the run; predictions above are
frozen as registered)

## Results (scored against the frozen registrations; 192 frames, ws-2)

| pred | verdict | measured |
|---|---|---|
| P-C1 | CONFIRMED | analysis max-abs 0.0; synthesis max-abs 0.0 |
| P-C2 | CONFIRMED | round-trip max-abs: oracle 3.33e-15, wrong 6.91e-12, tone 1.60e-13 |
| P-C3a | REFUTED | identity/oracle band ratio 0.686 (oracle 1.46x WORSE; registered >=10x better) |
| P-C3b | REFUTED | wrong/oracle 0.909 (registered >=5x) |
| P-C3c | CONFIRMED | tone(no DC root)/identity 1202x (registered >=2x) |
| P-C4 numeric | letter-confirmed, substance-degenerate | ratio 1.49e22, beats-fraction 1.00 — but oracle mid-anchor budget (mean 4808/21840 cells) drops nothing (gauged MSE 1.0e-30) and identity is also near-exact (1.5e-8); no rate pressure exists at this operating point |
| P-C4 visual | REFUTED | kymographs viewed: ztc_identity and ztc_gauged indistinguishable from gt; no axis-aligned shatter anywhere |
| P-C5 | CONFIRMED | identical module inventory (project_scale_values -> backbone -> latent_projection -> latent_embedding -> metadata_embedding -> forward_packed_content -> patch-output bank), zero mechanism changes; 192-frame video rendered |

## Mechanism corrections the refutations force

1. Boundary-information tax. The interior cascade annihilation is
   exact (verified cell-level), but at the checker's oscillatory
   levels the grids are tiny (16, 8): the FORCED zero-prior boundary
   leaks one full-amplitude phase/DC detail per line — 1 of 4 odd
   cells at grid 8 — and the x_high pass then carries the y-pass leak
   row nearly intact into the hl plane.  At omega = pi the leak is
   information-necessary (the circular-boundary alternative is exactly
   singular there: the odd-line DC mode is invisible to the predictor),
   so the family cannot cheat it; the tax consumes the entire
   registered win at these grid sizes.
2. Phase alignment at period 4.  The level-4 pattern's pairs are
   constant (odd == even), so the identity predictor is ALREADY exact
   there: measured level-4 band energies identical (3.969 vs 3.969).
   The tone content of an ALIGNED checkerboard only becomes intra-pair
   at the final level; there is no headroom for any gauge above
   identity except at that one level, where (1) applies.
3. The DC root is load-bearing at three orders of magnitude: the
   pilot-faithful two-tap tone gauge leaks 2*mu per cell and lands
   1202x WORSE than identity — the cascaded-annihilator law of the
   audio pilot, now measured in 2-D.
4. The mid-anchor operating point exerts no rate pressure on this
   content (all arms near-exact); a matched-budget comparison must pin
   budgets far below the document's natural support to discriminate
   bases.

## Inventory

Videos (ws-2 ffmpeg, this host's encoder; mirrored under
figures/evidence_mirror/chirplet_lifting/videos/): gt.mp4 963,005 B;
ztc_identity.mp4 964,365 B; ztc_gauged.mp4 963,647 B;
ztc_wronggauge.mp4 963,886 B; autoencode_realae_chirpgauged.mp4
6,060,073 B.  Kymographs (viewed) under .../kymographs/; receipts
receipt.json / realae_receipt.json mirrored beside them.  Kymograph
observations: gt/identity/gauged/wrong all show the same smooth
pose-tracking chirp trajectories (no degradation at this operating
point); the real-AE chirp-gauged output is the init-contractive
speckle class with pose-following swirl structure, temporally
coherent.
