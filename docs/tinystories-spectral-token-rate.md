# TinyStories spectral token-rate phase

The dragon-SDF phase has reached its graduation condition: recent changes
move individual geometric statistics without producing an unambiguous new
semantic capability.  The successor distribution is the historical
TinyStories page renderer: whole stories, independently drawn page resolution
and aspect ratio, font family and shape, point size, leading, horizontal
condensation, contrast, colour, and shaped negative space.

Training still consumes only coefficient documents. The runtime source chooses
the local TinyStories mirror or the local rewrite family with equal probability,
samples uniformly within that family, and deterministically draws page geometry,
font, point size, leading, contrast, and colour from the sample identity.
`src.data.sources.analytic_sparse_multilod` runs that scene program on demand and
immediately applies the model-owned Haar hierarchy and Morton ordering. It does
not replay a pre-rendered image or coefficient archive. Dense images returned by
the data boundary still appear only through `src.data.export` for terminal
evidence and OCR deployment.

The transform is not a dataset choice. `model.coefficient_serialization` owns
Haar versus any future basis, hierarchy depth, brick width, and ordering. The
standardized spectral-autoencoding data module passes that contract into the
source boundary and rejects an archive declaring a different representation.
The former CDF 9/7 archive was an artifact of one corpus build and is not a
valid input to the Haar SIT model.

## Rate question

The primary rate is the first causally decodable prefix that an OCR policy can
read.  For each held-out page and prefix:

```
image_token_margin = image_prefix_tokens - reference_text_BPE_tokens
```

Negative margin is valid and preferred: a spatial code can be shorter than a
string tokenizer when layout, repeated glyph geometry, colour, and text share
features.  OCR recovery is measured against OCR on the reference render as
well as against the known source string, so page clipping and the OCR policy's
own ceiling are explicit.

The curve reports character error rate, word error rate, recovered reference
BPE fraction, and exact/normalized text recovery at every configured prefix.
The coarsest complete scale is not assigned a fixed 64-token entitlement.  Its
token count is whatever the coefficient geometry requires under the selected
chunk size, typically one or two tokens in the first configuration.

## Ragged Morton chunks

The earlier spectral patchifier fixed a token count per scale and derived a
different patch width from each image.  That only works when every document
has carefully matched coefficient area and divisibility.  It also makes 64
coarse tokens a construction choice rather than a measured rate.

The text phase instead fixes the number of coefficient cells represented by
one model vector and lets the token count be ragged:

1. Each wavelet scale is serialized in Morton order.
2. A configured, scale-local number of spatial cells is packed into each
   fixed-width vector; the three detail orientations occupy parallel slices.
3. Only the final vector of an orientation has unused coordinates.  A
   data-owned validity map excludes those coordinates from losses but is not
   passed to the encoder as a feature.
4. Document and per-scale offsets describe the live rows.  The DNN sees a
   fixed global execution capacity whose unused suffix belongs to no document;
   attention-mask geometry, not a padded document tensor, defines legality.
5. Decoder rows invert the same chunks into the same coefficient positions.

The initial six-scale allocation has maximum capacities
`[4, 4, 8, 16, 64, 256]` but actual lengths are derived independently for each
page.  Chunk cells `[512, 512, 1024, 2048, 2048, 1024]` target roughly one or
two approximation tokens and approximately 150 total tokens near the
historical nominal 320x960 page.  These are the first ablation point, not an
admitted optimum.  The experiment will vary chunk sizes and optimizer settings
against first-OCR-legible-prefix wallclock, with source, model, and OCR curves
recorded separately.

`tools/eval_sit_text_token_rate.py` executes the causal model once for each
page, decodes every successive live Morton-prefix row, and runs terminal OCR
over each reconstruction. It reports the earliest image prefix reaching 50%,
75%, 90%, and 95% BPE-sequence recovery against OCR of the reference page.
Each crossing is compared with BPE counts for both the known story and the
reference OCR. Evidence PNGs place the reference and selected prefix renders
beside recognized text, making empty or non-contextual output visible.

Routine ablations sample OCR every four image rows plus every complete-scale
boundary, then report the earliest measured crossing. Final candidates set the
stride to one for an exact crossing. A per-page OCR timeout keeps pathological
random-init texture from spending unbounded CPU time in connected-component
analysis; timed-out outputs receive no recovered text.

Reference pages whose OCR contains fewer than sixteen BPE tokens are excluded
from reference-OCR threshold counts; empty-reference/empty-output is never a
match. A separate curve always compares recognized output directly with the
known source-string BPE sequence, while the reference render's own recovery
against that string records the OCR policy ceiling.

The first eight-page panel exposed a stricter requirement: output length alone
does not establish that reference OCR is valid. Its reference-to-source BPE
recoveries were `[0, 0.022, 0, 0.072, 0.058, 0.606, 0.020, 0.010]`. Thus only
one page was even 50%-recoverable from its ground-truth string, despite five
passing the old 16-token length gate. All earlier OCR threshold summaries are
provisional diagnostics, not codec acceptance evidence.

Version 2 requires both the minimum reference OCR length and at least 50%
source-BPE recovery. Source thresholds are evaluated only for those legible
references, and each prefix also reports recovery as a fraction of the
reference policy's own source-recovery ceiling. The reference-selection tool
scans coefficient-native pages, OCRs only terminal exports, and writes a fixed
manifest plus a viewer. Codec checkpoints can then be compared on exactly the
same manifest with `--reference-manifest`; an indecipherable render cannot be
counted as a codec OCR failure or as a miraculous successful reconstruction.

Position count is no longer the compression axis. One current continuous
position contains 1,024 scalars: 2,048 bytes at its BF16 transport precision,
before any framing. A prefix of one such row is therefore not meaningfully a
"one-token codec" result. The bitrate evaluator creates literal JPEG payloads
at qualities `[2, 5, 10, 20, 40, 60, 80, 90]`, decodes and OCRs each payload,
then gives the learned model only the largest whole latent prefix whose
configured fixed-width body fits within the same byte count. Evidence figures
place each progressively degraded JPEG beside its matched learned prefix.

The report's primary compression curve is OCR recovery versus payload bytes
and bits per source coefficient, with learned-minus-JPEG recovery at matched
budgets. Continuous latent bytes are explicitly a favorable lower bound until
a real quantizer, frame serialization, and entropy coder replace them. Morton
position counts remain useful for inspecting representation geometry but are
not used to claim compression or a token margin.

The image-side unit in this phase is one continuous latent position. It is
valid to ask whether its position count is smaller than the text BPE count,
but that negative margin is not yet a compressed-byte claim: a continuous
latent position contains `latent_dim` scalar values until a later discrete
coding and entropy-coding experiment specifies its payload.

## Initial concentration ablation

`sit_continuous_tinystories_morton_chunks_176_10min.json` doubles the spatial
cells represented by every latent row and halves all execution capacities.
The coefficient arithmetic in the input and output projections remains
approximately constant because half as many vectors are twice as wide. The
attention sequence, hidden-state traffic, and countable image positions are
halved. This directly asks whether the model can acquire the same OCR and
fine-detail curve using fewer, denser tokens; it also increases the coarsest
chunk from 512 to 1,024 cells so the sampled pages require one approximation
row rather than one or two.

The first 176-row run inherited a 1,050-update OneCycle horizon from the much
faster dragon experiment, but completed only about 200 updates in ten minutes.
`sit_continuous_tinystories_morton_chunks_176_cycle210_10min.json` isolates a
wallclock-matched 210-update schedule. The companion
`sit_continuous_tinystories_morton_chunks_176_wide1024_cycle110_10min.json`
doubles hidden and latent rank, doubles attention heads, and doubles backbone
widths while retaining the same concentrated token geometry. Its 110-update
horizon reflects the expected lower step throughput. Together these runs
separate schedule under-annealing from insufficient learned rank per token.
The wide bring-up measured the same roughly 200 updates per ten minutes as the
narrow model, so the 110-update forecast was stopped and preserved without
continuation. The local schedule implementation clamps at its terminal rate;
it would not throw after update 110, but it would spend roughly half the run at
that prematurely forecast terminal LR. The empirically matched
`sit_continuous_tinystories_morton_chunks_176_wide1024_cycle210_10min.json` is
the corrected full-budget wide run.

The 512- and 1,024-dimensional linear ablations set both backbone layer counts
to zero while retaining the typed output normalization, patch projections,
latent projections, Morton ordering, concentrated chunks, optimizer, and
loss. They test whether the transformer spine obstructs the direct
input-conditioned low-rank autoencoding path; they are named ablations and do
not revise the admitted architecture.

The next rate sweep holds the approximation and all intermediate scales at the
176-row geometry, retains the 1,024-dimensional transformer, and changes only
the finest-band chunk. `304_fine1024` doubles finest positions; `560_fine512`
quadruples them. Thus one approximation row remains invariant while the
fine-detail rank per token changes from 18,432 to 9,216 to 4,608 coefficient
values. OCR determines whether the first legible code lies near the expected
median totals of roughly 48, 88, or 168 image positions.

Both ten-minute fine-rate runs retained one approximation position. On the
eight fixed OCR pages, their actual mean totals were 80.4 and 150.9 positions.
Neither recovered 50% of reference OCR on any eligible page. The
selection-biased mean of each page's best measured reference-OCR recovery rose
only from 0.0924 to 0.1105 when the position count nearly doubled; direct
source-string recovery rose from 0.0467 to 0.0527. Full-rate SDF transport
improved from 0.4621 to 0.4517 and colour-histogram W1 from 0.1797 to 0.1776,
while spatial correlation remained negative and the unconditional-collapse
fraction remained 0.5. The 560-row point therefore does not justify its rate.

The next matched pair keeps the 304-position geometry. `lr34e4` doubles only
AdamW's peak learning rate. `dyadic_detail` keeps the optimizer unchanged and
weights successive scale losses `[0.25, 0.5, 1, 2, 4, 8]`. The latter is a
named loss ablation: after mean normalization it moves shared-backbone
gradient allocation toward fine scales without changing the one-position
coarse representation, per-scale projections, model capacity, or token count.
The two runs distinguish globally understrength steps from competition between
coarse and fine scale gradients.

Neither first follow-up produced a 50% OCR crossing. The baseline, doubled-LR,
and dyadic runs respectively achieved mean per-page best reference-OCR
recoveries 0.0924, 0.0736, and 0.0895; their direct source-string values were
0.0467, 0.0483, and 0.0487. Finest-band relative distortion also converged to
essentially the same floor: 1.018, 1.029, and 1.019. Dyadic allocation changes
the transient gradient schedule but does not improve the terminal token-rate
frontier.

Doubling the learning rate did materially improve non-OCR field geometry at
the unchanged 304-position capacity. Full-rate colour-histogram W1 fell from
0.1797 to 0.1061, SDF transport from 0.4621 to 0.3535, and spatial correlation
moved from -0.0154 to +0.0098. The figures show smoother, better-coloured bulk
layout but no glyph reconstruction, explaining the worse OCR curve.

The next pair therefore inherits that geometrically stronger learning rate.
`lr68e4` doubles it once more to bracket the stable optimizer range.
`lr34e4_nobias` instead removes biases from patch projections and both
transformer backbones. This is a named architecture ablation: it tests whether
input-independent affine output is the short path responsible for smooth page
means, without changing Morton ordering, latent rank, token geometry, or the
loss.

The second bracket again produced no 50% OCR crossing. A 4x-baseline learning
rate was not better than 2x: its histogram W1/SDF transport were
0.1073/0.3522 versus 0.1061/0.3535, while mean best reference OCR declined to
0.0672. The bracket is closed at `lr34e4` for subsequent runs.

Removing projection biases is a useful conditioning intervention even though
it is not yet a legibility result. At full rate it produced histogram W1
0.1055, histogram conditioning +0.0091, and conditional colour-support gate
margin +0.0120. The biased 2x-LR run measured -0.0058 and -0.0261 on the latter
two metrics. No-bias also improved terminal direct-source OCR recovery from
0.0182 to 0.0328, but mean best reference OCR remained only 0.0797 and spatial
correlation remained approximately zero.

The next factorial pair asks whether this conditioning survives genuine token
concentration. `176_wide1024_lr34e4_nobias` reduces the expected page total
from about 80 positions to about 48 while preserving one coarse position.
`304_lr34e4_nobias_dyadic_detail` retains 304-capacity geometry and combines
the conditional no-bias model with fine-directed scale weighting. The former
tests rate; the latter tests whether detail weighting was previously defeated
by the affine mean shortcut.

The original eight-page OCR panel was not a valid compression acceptance set.
Only one reference render recovered at least half of its own source BPE
sequence under OCR. The replacement selector scanned 1,024 coefficient-native
TinyStories documents and retained 16 whose terminal reference renders recover
0.890--1.000 of their source BPE sequences. Codec OCR claims are made only on
that manifest, so an unreadable source render cannot be mistaken for a codec
failure.

Raw continuous-position count is also not a compression rate. In the current
model one position contains 1,024 transported scalars. Even under the favorable
assumption of a header-free fixed-width BF16 body, one position is 2,048 bytes.
The primary rate evaluation therefore produces literal JPEG payloads at
qualities 2, 5, 10, 20, 40, 60, 80, and 90, then evaluates the largest whole
learned prefix fitting within each exact JPEG byte count. Evidence panels pair
the progressively degraded JPEG image with its byte-matched learned output.
The report prints learned-minus-JPEG source-BPE recovery directly; latent
position counts remain a secondary geometry diagnostic and are never described
as an image-token compression result.

On the 16-page legible-reference manifest, the concentrated 176-capacity
no-bias model produces the following byte-matched result after ten minutes:

| JPEG quality | mean JPEG bytes | mean learned positions fitting those bytes | JPEG source recovery | learned source recovery | learned minus JPEG |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4,473 | 1.81 | 0.069 | 0.011 | -0.059 |
| 5 | 6,944 | 2.94 | 0.221 | 0.012 | -0.208 |
| 10 | 12,142 | 5.50 | 0.422 | 0.030 | -0.392 |
| 20 | 20,801 | 9.81 | 0.632 | 0.026 | -0.606 |
| 40 | 34,376 | 16.25 | 0.778 | 0.026 | -0.752 |
| 60 | 46,432 | 22.25 | 0.805 | 0.025 | -0.780 |
| 80 | 70,934 | 33.38 | 0.847 | 0.025 | -0.822 |
| 90 | 106,254 | 45.50 | 0.878 | 0.026 | -0.852 |

The 304-capacity no-bias plus dyadic-detail model is statistically the same on
this curve: learned source recovery is 0.009--0.028 and it has a negative
margin at every JPEG quality. Neither continuous model is presently a
competitive image codec. A visually meaningful first continuous position
would still not constitute compression evidence; promotion requires a positive
quality margin over the image-codec baseline at matched payload bytes.

## Rate-preserving Morton factorization bracket

The next pair changes where the same continuous scalar budget is spent. The
176-row model assigns 1,024 values to each position and asks one finest-scale
state to reconstruct 18,432 coefficients. The `factorized512` candidate halves
every patch width, doubles every scale's row capacity, and halves the latent
dimension. The `factorized256` candidate quarters patch widths, quadruples row
capacity, and quarters the latent dimension. In both cases the maximum
full-stream latent scalar count remains `176 * 1024 = 352 * 512 = 704 * 256`.

This is a payload-neutral patchification ablation, not an assertion that more
position IDs are cheaper. It trades one high-dimensional local write for two
or four causally ordered Morton-local writes at the same favorable fixed-width
payload. JPEG-matched byte evaluation remains authoritative. The bracket asks
whether smaller output responsibilities improve projection utilization,
fine-band gradient conditioning, and the wallclock rate at which spatially
placed glyph detail appears.

The initial factorization launches exposed a fixed throughput floor of roughly
5.3 images/second across 126M--774M parameters and 1x--4x sequence
factorization. Training was stopped rather than accepting that floor. The
selected marginal-prefix objective had been reconstructing and repacking six
predicted coefficient documents and six target documents on every microbatch,
then the DNN forward reconstructed a thirteenth document that the trainer did
not consume.

Morton chunking and coefficient-brick packing are permutations, while the
prefix objective uses coordinatewise Charbonnier distance and document scalar
moments. The sufficient statistics can therefore be accumulated directly over
valid patch coordinates. Earlier-scale statistics are detached at every later
prefix, exactly retaining the marginal-scale derivative. This removes all
twelve training-time document materializations. Coefficient reconstruction is
also removed from the DNN output contract and performed explicitly only by
deployment/evaluation code that requests a coefficient document.
