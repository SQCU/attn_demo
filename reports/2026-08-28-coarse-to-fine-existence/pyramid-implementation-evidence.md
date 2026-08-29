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
