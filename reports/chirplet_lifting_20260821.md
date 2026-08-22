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
