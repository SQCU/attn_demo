# r6 autoembedding: recovered images and measure-space errors

Checkpoint: `final.pt` (28 joint steps, 604 s). Probe:
`probe_recovered_images.py` on ws-2 GPU0 at revision b7f38012; 4 sampled
documents per source through the exact trainer autoembed path.
Renders: `haar_recovered_images.png`; numbers: `recovery_report.json`.

## Scale-free coefficient-space error (sum err^2 / sum target^2)

| source | rel coeff err | norm MSE after c_in | per-stage rel err |
|---|---|---|---|
| haar_dragon | 0.318 | 5.00 | 0.318 (smooth-dominated), 0.678 |
| audio_chirplet | 0.442 | 10.39 | flat 0.44 across all 13 stages |
| motion_chirplet | 0.375 | 1.96 | 0.374 / 0.392 / 0.364 |
| pulse_echo | 0.706 | 0.655 | 0.706 (only stage selected) |

Raster space (haar): policy truncation alone costs 1.4% of raster
energy; the autoembedded raster sits at 32.7%.

## Reading

- The images recover **structure**: spiral and figure geometry are
  clearly present and aligned in every autoembedded document. What is
  wrong is a global tonal/amplitude collapse (desaturation, darkening)
  plus a periodic block texture from detail-row bias.
- No measure is *pathologically* extreme, and none is good: per-stage
  relative error is remarkably FLAT (audio ~0.44 across all 13 stages;
  motion ~0.37 everywhere) — a uniform amplitude error, exactly what a
  28-step affine pair looks like, not a coarse/fine pathology.
- The one genuinely extreme number is **normalized** (post-`c_in`) MSE
  for haar (5.0) and audio (10.4): the online sigma is the global
  population RMS, so the few huge smooth/coarse rows sit tens of sigma
  outside the trained dynamic range and dominate normalized error while
  contributing most of the energy — visible directly as the tonal
  collapse in the renders. In the scale-free ratio those same sources
  are 0.32/0.44.
- KL divergence is not defined for this path: the autoembedding pair is
  a deterministic affine round trip; nothing emits a distribution.
  Squared error in the emitted coefficient basis is primary per
  `docs/representation-ontology-and-metric-authority.md`.
- Policy truncation is *not* the problem (1.4% raster loss); the
  embedding pair is, at 10 minutes of training on 3.9 docs/s.
