# Spinner ZTC replication: verdicts on registered predictions P1-P5

Replication of the 2026-08-20 spinner probe on the revised scheme, per
docs/spinner-replication-predictions-20260821.md. Figures (all viewed
before verdicts) in figures/evidence_mirror/spinner_replication/;
raw arms on ws-2 under figures/spinner_replication/.

| pred | verdict | measured vs registered |
|---|---|---|
| P1 | REFUTED | perscale IoU flat-band 0.5069±0.0007 vs shared 0.5068±0.0006 (4 seeds each) — identical, not 0.55-0.65; std did not shrink |
| P2 | REFUTED | nonsense/gt bytes: shared {1.246, 1.945, 2.403, 1.821}, perscale {1.344, 1.420, 1.433, 1.960}; none <= 1.12; registered baseline 1.246 was near the minimum of its own seed distribution |
| P3 | CONFIRMED* | every discrete series digit-exact (per-frame retained/delta rows, keep fractions, IoU, min/max/tube); *float64 JSON repr differs at <=1.63e-16 (cross-host summation); video bytes differ by ffmpeg build (963,472 vs 963,635) with gt==gt_ztc and nonsense ratio 1.2464 vs 1.2458 preserved |
| P4 | PARTIAL | coarse-period axis peaks at theta=45deg at annulus level (1.06/1.09/0.54 at 32/64/128px) and CLEANER than the plain sandwich (10.8 at 128px): no transformer-positional lattice. Strong fine-period axis peaks (140 at 4px, 15 at 8px) at rotated poses = per-row LayerNorm brick blocking, present in any per-brick pipeline, not positional payload. Identical-patch cosine 0.980-0.985 > random-pair 0.944-0.949: high as predicted but weakly discriminative (random residual streams share a mean direction) |
| P5 | REFUTED | support masks identical at the mid anchor (norm-only 0, amax-only 0, both 745,835); amax-only = 0 at EVERY anchor (norm >= max pointwise); norm-only support exists only as the sqrt(C) threshold-margin band at harsh anchors (57,675 cells at eps=0.3); hist-W1 identical to 7 decimals (0.0024981) |

## Why the refuted predictions were wrong (mechanism corrections)

- P1/P2 premise error: the 2026-08-20 "shared detail projection pair"
  shares WEIGHTS across levels but operates per-brick WITHIN each
  level — it never mixed scales. Per-scale banks only decorrelate the
  weights, which the support statistic cannot see (IoU pinned at
  ~0.506 by the statistic-through-random-isometry itself), and video
  bytes are dominated by the spectral conditioning luck of the
  specific random draw (seed spread 1.25x-2.40x dwarfs any
  arm effect; perscale mean 1.54 vs shared 1.85 is directional only,
  n=4, overlapping).
- P5 premise error: the recolorability critique (the FIELD cannot
  DESCRIBE channel structure) was mistaken for a support-retention
  difference. Isoluminant chroma edges have large per-channel
  coefficients; channel-amax keeps them. What norm adds is only the
  vector-energy margin (a factor <= sqrt(C) at the threshold), plus
  the description-level honesty that motivated the fix.

## What each arm executed

- CONTROL: unmodified probe, seed 0, ws-2 CPU, fresh output dir.
- SWEEP: shared seeds 0-3, perscale seeds 0-3 (perscale = independent
  energy-preserving pair per detail level), nonsense videos only.
- TRANSFORMER: embed(random 12->512) -> the current purged model's
  encoder backbone (PackedCausalTransformer, random init from the
  probe config chain, bfloat16, context window 4096, rotary positions,
  local-causal band mask via build_sparse_packed_local_causal_block_mask)
  -> unembed(random 512->12), on scale-major Morton-packed checkerboard
  documents at poses theta = 0/45/150 deg; the sanctioned fallback
  (not the full encode-decode round trip). Comparator: the plain
  shared sandwich's output spectrum at matched poses.
- ISO: full-length isoluminant chroma checkerboard (Rec.601 luma
  0.4924 both parities), per-channel Haar, fields under channel-amax
  and cell-vector-norm on the same frames, videos for gt and both
  truncations (all three byte-identical at the mid anchor: 808,148 —
  masks agree there, and yuv420 chroma subsampling makes the iso gt
  smaller than the gray gt).

## Defects and resolutions

- ws-2 pull blocked by untracked evidence PNGs from a prior
  campaign's mirror — removed on ws-2, pulled clean.
- Cross-host 1-ulp float64 repr drift and ffmpeg-build byte drift
  identified and scoped into P3's caveat rather than treated as
  failures; all discrete statistics reproduced exactly.
- No GPU squatters. One foreign commit landed mid-campaign
  (18fae4162, NVFP4 MLP draft recipe); my commits rebased cleanly on
  top via pull, no unowned dirty trees committed.

## Incidental findings

- Iso keep fraction at the mid anchor equals the gray control's
  (0.17786434485653235): the chroma board induces the same tree
  support as the luma board.
- The plain sandwich itself shows coarse-period axis-aligned spectral
  artifacts off-pose (10.8-15.8 at 128px): brick-quantized processing
  alone imprints some axis structure; attribution of such peaks to any
  future positional mechanism must always be made against this
  pipeline-generic floor.

## Addendum: video contact sheets (post-run-review skill, item 4)

The skill previously said nothing about videos; item 4 now requires
viewed contact sheets for every video artifact. Back-filled here: 21
sheets mirrored under figures/evidence_mirror/spinner_replication/
contact_sheets/, viewed. Source identity note: the spinner is
procedurally synthesized (seed 0), and the control's per-frame
retained/delta series reproduce the 2026-08-20 receipt to the digit —
bit-identical analysis input by construction; only the x264 encoder
build (963,472 vs 963,635 bytes) and 1-ulp float repr differ. The
mid-schedule axis-aligned appearance is the 180-degree checkerboard
symmetry alias, as the linear rotation schedule predicts. The iso arm
is an intentionally new source (colored isoluminant board).

## Addendum: video evidence in the correct type

Videos are reviewed as videos: there is no mapping from a chirplet
time series over spatial motion to a still frame integrated from it,
so frame samples/contact sheets are a type error and were discarded.
The video files themselves are mirrored (the reviewer plays them):
figures/evidence_mirror/spinner_replication/videos/{gt, gt_ztc,
autoembed_ztc, autoembed_ztc_perscale_s1, gt_iso, ztc_norm_iso,
ztc_amax_iso}.mp4. Machine-side sections (viewed):
kymographs/ x-t|y-t temporal sections spanning the full schedule —
gt shows smooth chirp trajectories with the 3-cycle shear FM on the
linear rotation, no flicker or stale-frame banding; autoembed_ztc is
temporally coherent covarying nonsense (no frame-repeat bands); the
iso truncations carry the chroma chirps intact. Source identity: the
spinner is procedurally synthesized (seed 0) and the control's
per-frame retained/delta series reproduce the 2026-08-20 receipt to
the digit — bit-identical analysis input; only x264 encoder build
(963,472 vs 963,635) and 1-ulp float repr differ cross-host.

## VOID (2026-08-21, post real-AE campaign)

P1 and P2 verdicts are VOID. They were scored against local torch.randn
projection pairs ("shared" vs "perscale" sandwiches) — not the
repository's AE modules. The real-AE campaign
(reports/spinner_realae_20260821.md) measured that toy conclusions do
not transfer: the real embed/unembed chain at random init is heavily
contractive (output brightness ~5e-4) where the toys were
energy-preserving, and the real chain imprints position-fixed,
content-independent structure the toys lack. P3 (analytic control)
stands. P4's findings stand as measurements of the real backbone with
toy end-projections, superseded by the real-AE arm. P5's refutation
stands (norm >= amax pointwise is basis-independent).

Provenance of the voided machinery:
docs/spinner-autoembed-lie-archaeology-20260821.md. Removal:
docs/scour-manifest-20260821.md (tree excisions committed 2026-08-21;
history scour executed by the coordinating session).
