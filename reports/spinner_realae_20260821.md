# Real-AE spinner arms: modules, color, and the black-render answer

## Modules exercised (real-AE mode, run_realae)

encoder.project_scale_values -> the configured input projection bank
(IndependentInputProjectionBank at patch dims 48/144);
encoder.backbone (PackedCausalTransformer, rotary, local-causal band);
encoder.latent_projection (ConfiguredProjection);
decoder.latent_embedding (ConfiguredLatentEmbedding);
decoder.metadata_embedding (PackedLiteralPrefixEmbedding, EMPTY literal
prefix — accepted zero literals without fallback);
decoder.backbone via ContinuousSITDecoder.forward_packed_content;
decoder patch-output bank via project_content_rows.
Bypassed: counted kernels, route/field machinery, metadata token
content. No hand-rolled matrices anywhere in this mode. Real 16-cell
brick geometry, planar channel layout, Morton cells and bricks, full
192-frame schedule.

## Video inventory (ws-2 ffmpeg build; gt control encodes 963,472 on
## this host vs 963,635 on the 08-20 host)

approx pair: autoembed_approxproj 1,200,867 B / autoembed_approxpass
2,541,218 B (+ztc variants). iso sandwich: autoembed_isoae 1,815,292 B,
autoembed_ztc_norm_isoae 1,815,264 B. real AE: autoencode_realae
5,482,971 B, autoencode_realae_iso 5,091,470 B; each ztc variant is
byte-identical to its raw video because the output-relative rms makes
epsilon*rms tiny and the masks keep everything — semantically
consistent relative thresholding, recorded as-is.

## The black-render answer (item 3), as data

Projected approximation band: brightness mean -0.531, 77.2% of pixels
clip below 0 — the random 4-wide approx sandwich destroys the DC
pedestal and the clamp crushes the frame to black. Passthrough
approximation: mean 0.4999986 (the board's true mean), symmetric
~18.6/18.8% clipping, video bytes double (2.54 MB — surviving texture
compresses worse than crushed black). Kymographs (viewed):
approxproj is black-dominated with sparse bright streaks — the
historical black-autoembed look exactly; approxpass is full-range
covarying texture, temporally coherent, schedule-following envelopes.

## Color through the arms (item 2), viewed

autoembed_isoae kymograph: chroma FLOWS (blue/green covarying texture,
shear-schedule bands visible ~3 groups per section) but hue is not
preserved — the 36-wide channel-mixing sandwich rotates color space;
pink/teal in, arbitrary-hue nonsense out; brightness 0.102, hist-W1
0.351. autoencode_realae_iso: same time-constant stripe field as the
gray board, green-tinted — the real-AE init pattern is
board-independent.

## Where the real AE differs from the toys (the point)

1. The real chain at init is heavily CONTRACTIVE: output brightness
   mean 4.5e-4 (gray) / 5.8e-4 (iso) — near-black with sparse speckle
   — versus the toys' energy-preserving covarying nonsense. Toy-based
   conclusions (P1/P2-class support-IoU and byte behavior) do NOT
   transfer to the real module chain.
2. The real AE at init imprints POSITION-FIXED, content-independent
   structure: time-constant horizontal stripes across the full
   schedule and a persistent vertical seam at a fixed Morton position,
   identical for gray and iso boards (viewed in both kymographs). This
   is the honest untrained baseline for any future "input-invariant
   spatial feature" measurement on trained models.
3. Gray input yields colored speckle output (independent per-channel
   output columns leak chroma at init) — channel coupling is learned,
   not structural, in the real unembedding.

## Defects / resolutions

8-frame smoke staged before full runs (clean). Empty-literal metadata
prefix worked directly. No GPU squatters; no foreign commits during
the campaign window.
