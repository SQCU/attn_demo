# 2-D chirplet gauged lifting: registered predictions and results

## Integration correction and current implementation state (2026-08-22)

### [ / ] 2026-08-22 coefficient ABI supersession

Component-major/model scalar-order and fixed-C projections are deleted in the
committed sparse ABI.  Its sole cell-major law has archive-only
`cell_major_component_minor` refusal/rebuild identity; exact RVQ geometry
provides per-document C to shared B/3B lane projection, learned recurrent
channel embedding/unembedding, and one attention token per brick. Capacity is
only high-water storage. Commits `30860d00`, `571544de`, and `e6849430` contain
this implementation and its mixed-C workspace/API corrections.  This named
`[ / ]` ablation has not constructed or executed on an accelerator and does
not turn chirplet mechanics into learned-token integration.

The registered and scored material below is evidence for chirplet coefficient
mechanics and named ablations, including its refutations and degenerate
operating points.  It is not evidence of modeltrue chirp-token integration.
No result here establishes that a source-owned chirp/gauge program is emitted
as learned metadata tokens, supplied to modeltrue estimator conditioning, or
recovered from those tokens for synthesis.  The historical committed path had
a zero modeltrue gauge row when no caller supplied `gauge_pose` to
`prepare_ground_truth_batch`.  Preserve the P-C3/P-C4/P-C6 adverse verdicts
as limits on the mechanism rather than promoting the inventory demonstrations
to integration evidence.

Commit `5e223531` implements learned ragged RVQ header framing and ordered
estimator-prefix consumption.  Commits `5758964f`, `6361ece3`, and `7ed2a94f`
add ragged metadata-prefix dropout, source-declared metadata capacity, and
ceiling-partial spinner Morton correction respectively;
spinner declares one public pose row, current other sources declare zero, and
spinner candidates are emitted as a flat relation rather than a same-shape
document raster batch.  No campaign has executed those changes.  They do not
select or synthesize a chirp/gauged-lifting source, recover token programs for
synthesis, or establish an end-to-end gauge basis.  Chirp consequently
remains mechanics-only, including the adverse and degenerate results below.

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
| P-C5 | CONFIRMED for coefficient-mechanics/inventory flow only | identical module inventory (project_scale_values -> backbone -> latent_projection -> latent_embedding -> metadata_embedding -> forward_packed_content -> patch-output bank), zero mechanism changes; 192-frame video rendered; not modeltrue learned-token integration |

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

## V2 registration: content the family is FOR (frozen before any v2 run)

Content A: sinusoidal grating (not square-wave), wavelength 21.2 px
(5.3 cells of 4 px; incommensurate with the 512 frame), amplitude 0.4
about 0.5, orientation locked to the board axes under the same
rotation/shear schedules, size 512, 6 levels.  Per-sample rates
omega_k = 2*pi*2^k/21.2: 0.593 (k=1), 1.186 (k=2), 2.371 (k=3) — the
oscillatory band sits at grids 256/128/64 where the boundary tax
scales ~1/N and omega is far from pi.  Content B: two superposed
gratings along the SAME axis, wavelengths 21.2 and 34.9 px (rates
0.360/0.720/1.440 at k=1..3) — the cascade's reason to exist.
Oracle: x-pass cascade (DC + tone) at every level with the transported
doubling law, y-pass identity (post-canonicalization the y direction
is DC + rounding jitter).  cascade2 adds the second conjugate root
pair: annihilator (S-1)(S^2-2cos(w1)S+1)(S^2-2cos(w2)S+1), causal
5-tap predict, unit-circle roots, two-cell settle.  Interior = detail
cells with row and column index >= 2 at gauged levels (recurrence
settle + zero-prior boundary excluded); wrap-seam noise affects every
arm equally and is not excluded.

- P-C3a': oracle interior oscillatory-band (k in {1,2,3}) detail
  energy <= identity/10 on content A, mean over 192 frames; interior
  and full-band reported separately with the boundary tax quantified
  as (full - interior)/full.
- P-C3b': wrong-rate (0.7x) interior band energy >= 5x oracle
  (mismatch cost).  The literal "worse than identity" clause is
  registered with its annihilation-factor derivation |2cos w - 2cos
  w~| per level (0.21 / 0.76 / 1.69 at k=1/2/3): predicted band-mixed,
  full-band wrong/identity expected in [0.3, 1.3] — scored as
  derived, not as hoped.
- P-C4': budget = half the identity knee (knee = smallest dyadic
  budget with frame-0 identity pixel MSE <= 2e-3).  At that budget,
  rendered over the full schedule: gauged pixel MSE <= identity/2 on
  mean with beats-fraction >= 0.9; visual criterion from viewed
  kymographs: identity degrades axis-aligned (blocky ringing), gauged
  degrades pose/frequency-tracking or not at all.
- P-C6: on content B at matched budget and on interior band energy,
  cascade2 (both roots) >= 5x better than the single-tone cascade
  (DC + w1 only) — the superposition law, 2-D instance.

Videos registered: gt_a, ztc_identity_a, ztc_gauged_a,
ztc_wronggauge_a, gt_b, ztc_cascade1_b, ztc_cascade2_b; mirror
figures/evidence_mirror/chirplet_lifting_v2/; kymographs viewed before
verdicts.

## V2 construction amendment (dated, pre-full-run; smoke-forced)

The 8-frame smoke exposed a design defect in the odd-feedback
predictors: eliminating evens, the odd-marginal inverse recurrence has
root |1 + 2 cos omega| — unit-magnitude ONLY at omega in {pi/2, pi}
(exactly the v1 spinner rates, which is why v1 P-C2 passed), and
exponentially unstable under truncation at the grating rates (measured
reconstruction MSE 1e230-class).  Construction corrected to even-tap
INTERPOLATING predicts (Deslauriers-Dubuc lineage): tone_e
((e_i + e_{i+1})/(2 cos w); leaks DC — retains the honest-negative
role), cascade_e (3 even taps, DC + tone), cascade2_e (5 even taps,
DC + two tones, batched per-cell 5x5 solve); inverse is the closed
form odd = raw + predict(evens), unconditionally stable; edge-
replicated boundary taps keep DC exact at borders.  The v1 sequential
families remain in the module for the scored v1 record.  All v2
PREDICTIONS stand unchanged as registered.  Smoke interior numbers
(8 frames) before the fix already confirm the analysis side:
identity/oracle interior 14.4x, wrong/oracle 18.0x, boundary tax 0.79.

## V2 results (192 frames, size 512, ws-2; kymographs viewed; scored
## against the frozen v2 registrations)

| pred | verdict | measured |
|---|---|---|
| P-C3a' | REFUTED (near miss) | identity/oracle interior 8.01x (registered >=10x); boundary tax quantified: 0.350 of the full band; the 8-frame smoke sat at 13.2x — the shortfall is pose-dependent canonicalization jitter entering the interior |
| P-C3b' mismatch cost | CONFIRMED | wrong/oracle interior 51.2x (registered >=5x) |
| P-C3b' literal clause | CONFIRMED (against my derived expectation) | wrong/identity interior 6.39x WORSE — outside the registered [0.3, 1.3] expectation band; the even-tap cascade's mismatch response exceeds the sequential-family derivation |
| P-C4' numeric | CONFIRMED | MSE identity/gauged 5.31x (>=2), beats-fraction 1.00 (>=0.9); W1 8.30e-3 vs 1.33e-3 |
| P-C4' visual | CONFIRMED (subtle) | viewed: identity shows banding/ringing texture inside the dense chirp fans and hard seam discontinuities; gauged renders the same fans smooth with degradation following the frequency trajectories; no gross shatter at this budget (16384 = half the frame-0 knee) |
| P-C6 band | CONFIRMED | cascade1/cascade2 interior 6.29x (>=5x) — the second root earns its keep on superposed content |
| P-C6 matched-budget MSE | REFUTED | 1.11x (registered >=5x): budget 8192 is above the discriminating rate for content B — both arms reconstruct well; the band-energy clause, not the budget clause, carries the superposition law |

P-C5 render correction under the sanctioned export boundary: the
original chirp-gauged real-AE render read back channel 0 only — a
monochrome model-output render, now a bug by definition.  Re-rendered
through the VideoSink API with all three channels read back:
autoencode_realae_chirpgauged.mp4 is 7,800,074 B (was 6,060,073
single-channel), and its kymograph (viewed) shows the strong RGB
speckle artifacting of the init-contractive model with pose-following
swirl structure — matching the corrected still-image realae character.
P-C5's flow/inventory verdict stands; the render is now honest.

V2 inventory (ws-2 encoder, mirrored under
figures/evidence_mirror/chirplet_lifting_v2/): gt_a 1,226,998 B; gt_b
1,013,827 B; ztc_identity_a 8,144,097 B; ztc_gauged_a 3,369,416 B;
ztc_wronggauge_a 3,397,487 B; ztc_cascade1_b 2,870,382 B;
ztc_cascade2_b 2,746,043 B; kymographs at native 512 (the shared
kymograph tool defaults to 256 and was not modified; a 512-aware
variant ran inline).  Receipt: grating_receipt.json (mirrored).

## Amendment (2026-08-21, dated): tool-local autoembed superseded and deleted

tools/render_chirplet_autoembed.py assembled documents tool-locally
(local brickify, gray-replicated planes) and its renders
(autoembed_realproj_chirpgauged.*) are deleted from tree and queued for
history scour. The autoembedding implementation is the module-true
mode: tools/render_modeltrue_spinner.py --route-mode autoembed on the
spinner_boards sparse source (real serialization; projection banks
only) — results in reports/modeltrue_spinner_20260821.md, which also
records that the module banks at init behave measurably differently
from the deleted stand-in (faint structure survival vs crisp).
