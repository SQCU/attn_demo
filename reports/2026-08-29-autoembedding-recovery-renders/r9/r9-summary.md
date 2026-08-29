# r9 (per-orbit conditioning) renders and the video sources

Checkpoint: r9 final.pt — 30 steps / 602 s under
`online_population_root_mean_square_by_refinement_stage_v1`.

## What the video sources are

- **motion_chirplet** (R=3, T=1): parametric-scene video — procedurally
  sampled chromatic scene animations, field `[time, vertical,
  horizontal] x 3`, blocks [4,8,8], declared temporal chirp 0.125
  cycles/block. `motion_chirplet_renders.png` row 1 shows the animated
  blob; row 2 (exact dual of COMPLETE rows) reproduces it with relative
  defect 1.3e-13.
- **pulse_echo** (R=4, T=2): the wiggling-amongus phased array — real
  receiver field `[pulse (slow time), tau (fast time), elevation,
  azimuth] x 1`, blocks [4,8,2,2], fast-time chirp 1.0 cycle/block (the
  pulse itself). These are echo traces, not camera frames; the renders
  show max-|.|-over-beam [pulse x tau] images and one azimuth scan.
  Exact-dual defect 6.2e-14.

## Why earlier "they look like nothing"

1. They had never been rendered — the first recovery probe drew haar
   only.
2. Rendered now, the ORIGINAL and COMPLETE-DUAL rows are pixel-identical
   (1e-13/1e-14): the coefficient cores are exact. What *does* look like
   almost nothing is the POLICY-TRUNCATED synthesis for motion (near
   black) and the coarse-only periodic residue for pulse-echo: the
   shared `critical_epsilon` is an absolute coefficient-energy
   coordinate, and these sources' populations are orders of magnitude
   smaller in raw scale (stage-0 sigma 0.32 / 0.011 vs haar smooth
   4.19), so one epsilon draw guts them while barely touching haar
   (haar truncation cost: 1.4% raster energy). The declared
   `support_rms_law` exists precisely to put epsilon in
   document-relative units; the policy realization is the standing
   uncalibrated-shakedown caveat, now visible as pictures.

## Normalization fix verified (r6 single sigma -> r9 per-orbit)

| source | norm MSE after c_in r6 | r9 | scale-free rel err r6 | r9 |
|---|---|---|---|---|
| haar | 5.00 | **0.370** | 0.318 | 0.288 |
| motion | 1.96 | **0.343** | 0.375 | 0.336 |
| pulse_echo | 0.655 | 0.612 | 0.706 | 0.612 |
| audio | 10.39 | 9.58 | 0.442 | 0.407 |

haar/motion normalized error now coincides with the scale-free ratio —
the quotient is correctly specified for them. Audio remains >1: its
temporal axes are chirp-Fourier, and FREQUENCY coordinates are not
related by any declared translation symmetry — the orbit decomposition
for spectral axes is finer than stage (stage x frequency-class), the
same deduction applied one axis further. Task-space MSE fell for every
source (audio 0.0119->0.0065, motion 0.0238->0.0086).

Raster (haar): truncation 1.4%; autoembedded 29.8% (r6: 32.7%) — the checkerboard
detail-bias artifact persists at 30 steps; the normalization fix changes
the objective's stage weighting, not what 10 minutes of training buys.
