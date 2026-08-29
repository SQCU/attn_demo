# Butterfly-pyramid chirplet rows — implementation evidence (2026-08-28)

The finite-product chirplet path now emits its coefficient relation as the
per-root unitary butterfly pyramid (per-frequency-bin Haar across
Morton-sibling blocks — the FFT recursion's own enclosure), aligned
digit-for-digit with the declared dyadic schedule. Folding never crosses a
causal root boundary. One implementation in
`src/data/finite_product_chirplet.py`; motion and pulse-echo inherit it
through `prepare_complete_finite_product_chirplet_documents`.

Primitive checks (ragged extents [5,3], [3,2,3], [7], [4,8,2,2], ...):
round trip <= 1.8e-15, energy delta <= 7e-13, every stage populated.

Configured sources (was: all rows at the finest stage):
- pulse-echo rows 6656, stage histogram [384, 4736, 1536],
  exact dual rel RMSE 2.03e-07
- motion rows 24576, stage histogram [1024, 6144, 17408],
  exact dual rel RMSE 1.77e-07

Transitive embedding (pulse-echo, stage-prefix synthesis):
  <1 stage:  384 rows -> field rel RMSE 0.9549
  <2 stages: 5120 rows -> 0.0746
  <3 stages: 6656 rows -> 0.0000  (monotone, coefficient-bearing frontier)

Epsilon response on the staged graph (fine empties first, coarse survives):
  eps 4  -> [384, 256, 0]
  eps 16 -> [384, 0, 0]

Consequences: chirplet stage-0 rows now exist, so the coarsest projection
family is no longer a Haar-only parameter path (ledger item 22 outcome
actually changed for the finite-product sources). The audio multi-window
frame remains flat and item 22 stays OPEN for audio until its per-family
lattices emit the same pyramid. Per acceptance gate clause 7 this is a
declared analysis change: epsilon policy coordinates recalibrate and
pre/post-change results are non-comparable; the joint run must be re-run
under the new contract.

## Arbitrary-rank/temporal matrix (2026-08-28, second pass)

Audit found and fixed one generic-correctness defect: pyramid stage digit
widths derived from each root's EFFECTIVE extents instead of the DECLARED
buffered root extents, mis-staging ragged temporal tail roots whose
effective bit-length is below nominal (e.g. buffered 4, tail 2). Configured
sources were unaffected (tails of extent 1); the defect was latent and is
now closed with the width source corrected in `_pyramid_stage_extents` and
declared extents threaded through analysis and synthesis.

Full matrix through `prepare_complete_finite_product_chirplet_documents`
plus decoded-geometry synthesis (dual exactness, parent-before-child,
per-document address/stage uniqueness, every stage coefficient-bearing —
all hold in every case):

  R1 T0          rows    36 stages [4, 4, 4, 8, 16]    dual 1.2e-07
  R1 T1 tail2    rows    22 stages [8, 4, 10]          dual 1.3e-07
  R2 T1 tail2    rows   144 stages [24, 48, 72]        dual 1.6e-07
  R3 T2          rows   300 stages [16, 56, 108, 120]  dual 1.2e-07
  R4 T2 tail2    rows  1536 stages [32, 352, 1152]     dual 1.6e-07
  R5 T3          rows   256 stages [8, 248]            dual 2.1e-07
  R6 T6 all-t    rows   256 stages [4, 252]            dual 2.3e-07
  R6 T0 all-s    rows   256 stages [1, 63, 192]        dual 1.7e-07

Two-stage histograms at R5/R6 are correct, not degenerate: extent-2 axes
hold one digit each, and the synchronized schedule folds them in one
2^k-ary stage. Configured pulse-echo and motion results are bit-compatible
with the first pass ([384, 4736, 1536] / [1024, 6144, 17408], dual 2.0e-07
/ 1.8e-07).

## Per-axis basis law (2026-08-28, third pass)

By user directive, the finite-product functional now applies the declared
role law inside one functional: temporal axes = chirp-modulated orthonormal
Fourier (across-block spectral folds are the FFT recursion, so parents are
longer-support chirp-Fourier atoms — change stays chirp-encoded at every
scale); spatial axes = full-depth bounded orthonormal Haar wavelets within
blocks and plain wavelet folds across blocks. The former "time and support
roles do not branch this numerical functional" doctrine sentence is
superseded and rewritten at its source (module docstring): it was
agent-written generalization of the anti-modality-branching rule, not user
telos. Role derives only from the declared temporal-axis count.

Matrix re-verified under the mixed law with nonzero temporal chirp rates
(R=1..6, T=0..R, ragged tails, multi-document): dual exactness 1.2e-07 ..
2.3e-07, causal order and stage occupancy unchanged. Configured sources:
pulse-echo stages [384, 4736, 1536] dual 2.6e-07; motion stages
[1024, 6144, 17408] dual 3.4e-07. This is a declared-analysis change under
acceptance gate clause 7 (coordinates recalibrate; the flat-contract
artifact deletion already reset the evidence record). Audio already
satisfies the law on its temporal axis (chirp-Fourier); its frequency axis
is declared non-temporal and its staged wavelet pyramid across frequency
remains the open half of ledger item 22.

## Audio pyramid — ledger item 22 CLOSED (2026-08-28, fourth pass)

The audio multi-window frame now emits through the SAME shared offset-aware
butterfly pyramid as every other source (one parameterized butterfly in
`src/data/wavelets.py`; one fold pair in the finite-product functional;
audio analysis and synthesis call them with per-family engaged widths and
window-placement offsets, exact via prefix(o0 + i*2^b) = prefix(i + (o0>>b))).
There is one encoding schema; sources differ only in declared operands.

- Stage histogram (0.5 s mono, joint config): [19, 53, 168, 616, 1608,
  5440, 7904, 15808, 31616, 15104, 30208, 12288, 24576] — coefficient rows
  at all 13 stages; window families bottom out at their own engaged depths
  as the per-axis law prescribes.
- Roundtrip identical to the flat frame: amplitude MSE 7.802e-16,
  coefficient MSE 1.144e-15.
- Row count 145,408 = exactly windows x bins per family (declared frame,
  critically matched emission).
- Epsilon rejection on the staged tree keeps the coarse frontier while
  thinning fine stages: eps 0.5 -> 10,575 rows; 2.0 -> 6,858; 8.0 -> 2,300
  with stage-0 rows retained throughout.
