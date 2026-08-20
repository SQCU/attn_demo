# Spinner ZTC probe receipt, 2026-08-20

Quiescent probe: a checkerboard rotated linearly and sheared on a
three-cycle sinusoid, Haar-analyzed per frame, exact-critical-field
zero-tree coded at the nine anchors, finite-differenced, pushed through an
untrained energy-preserving embed/unembed sandwich, and streamed from
coefficients into x264 with no frame stack.  Producing script:
`tools/render_spinner_ztc_probe.py`; evidence and four videos under
`figures/training_evidence/spinner_ztc_probe/`.  256x256, 6 levels, 192
frames, 21,840 tree cells per frame, seed 0.

## Measurements

| quantity | value |
| --- | ---: |
| keep fraction, every anchor 1e-4 through 1e-1 | 0.1779 (identical) |
| keep fraction at 0.3 / 1.0 | 0.1561 / 0.0866 |
| retained rows, aligned unsheared (0/180 deg) | 428-507 |
| retained rows, aligned full shear (90/270 deg) | ~2,740 |
| retained rows, mixed pose maxima | ~4,200-4,400 |
| mean delta-document retained / frame retained | 1.48 |
| delta vs frame at the sparsest pose | 3,436 vs 428 (8.0x) |
| support tube over one rotation at the mid anchor | 21,840 = 100% of cells |
| untrained-sandwich support IoU vs GT, anchors 1e-4..1e-1 | 0.506 (flat) |
| x264 bytes: gt / gt_ztc / nonsense | 963,635 / 963,635 / 1,200,446 |

## Readings

- The two-parameter program is visible in the support statistics: the
  retained-row series is a deterministic readout of both schedules, with
  tenfold oscillation between aligned-unsheared and mixed poses.  The
  dyadic-exact rotation subgroup (0/90/180/270 degrees) is exactly the
  argmin set of the oscillation.
- Flat-color graphics have a bimodal critical field: the keep fraction is
  identical across three decades of epsilon, so the margin mass of Lemma 5
  vanishes there and mid-anchor truncation deletes nothing the codec can
  see; `gt_ztc.mp4` is byte-identical to `gt.mp4`.
- Shear alone triples support at rotation-aligned poses: the sheared board
  is a spatial chirp, and the wavelet basis pays per crossing while a
  row-wise chirp gauge (the audio pilot's two-tap recurrence with omega
  varying per row) would pay per schedule parameter.
- Finite differences are anti-sparse under continuous motion: the delta
  document costs 1.48x the frame on average and 8x at the sparsest pose,
  and the support tube saturates the entire domain over one rotation.
  Untwisted temporal coding of this spinner is strictly worse than intra
  coding; transport gauges or re-anchoring are the only outs.
- The untrained sandwich preserves half the support geometry (IoU 0.506,
  flat across anchors) while destroying values (x264 charges 25% more
  bits for the nonsense).  The critical field is a norm-like statistic
  and random projections preserve norms, so the epsilon-head target is
  partially available at weight initialization; training owes only the
  brick-boundary and subband-mixing fine structure.
