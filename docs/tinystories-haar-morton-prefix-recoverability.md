# Exact text recoverability in the Haar/Morton training serialization

This study isolates data preparation from network behavior. It runs no DNN.
The authoritative spectral-autoencoding data module prepares the same dense
Haar coefficient documents, Morton chunks, chunk widths, and scale frames used
by the mixed dragon/text training configuration. Exact coefficient rows are
then removed under two policies and the retained coefficients are inverted at
the terminal export boundary.

The current value-blind policy emits a scale-major, Morton-minor prefix. The
comparison policy is an oracle foveated upper bound: it retains the
approximation frame, selects remaining rows by their exact coefficient energy,
and emits those selected rows in canonical scale/Morton order. This oracle is
not proposed as an encoder. It determines whether explicit learned support
events can improve coverage before another network is trained.

OCR is compared with OCR of the exact coefficient reconstruction, not only
with the source string. The configured pages are the subset of the 25 staged
training pages whose exact reconstruction already reaches at least 50% source
BPE recovery. This prevents an illegible source render from setting an
impossible codec target.

The same coefficient document is also scored against the old offline dragon
epsilon-conditioned Morton successor fit. This is strictly a diagnostic
comparison between two observed support geometries. Its conditional
perplexity has the existing narrow meaning: geometric mean inverse probability
of ordered four-bit successor-presence codes under
`P(mask_t | mask_(t-1), depth, epsilon)`. It is not a perceptual image score,
a codec prior, a transferable support policy, an initialization, or an input
to training.

## Sparse causal serialization implied by the measurement

The corresponding non-oracle stream is a deterministic quadtree frontier:

1. A frame header declares field geometry, transform depth, rate, and epsilon
   policy.
2. The authoritative online ZTP estimator reads the encoder's last hidden
   state at the current causal frontier position and predicts the next ordered
   four-bit successor-mask PDF, conditioned on epsilon or rate.
3. The estimator is optimized online against successor masks derived from the
   current coefficient document. Arithmetic or entropy coding uses its
   `P(mask_t | encoder_last_hidden_prefix, depth, epsilon)` distribution. The
   mask, not a dense support tensor, is transmitted.
4. Zero successors create no child node, embedding row, scatter index, or
   decoder query. Live successors are appended to the frontier in Morton
   order.
5. A reached leaf carries the corresponding coefficient-block payload. The
   decoder consumes the identical frontier events and therefore recovers the
   coefficient address without transmitting a dense absolute index.
6. Stopping after any completed event yields a causal VBR prefix. Raising
   epsilon prunes low-value subtrees. Both operations preserve coarse-to-fine
   frame order while allowing a fine, spatially localized branch to appear
   without paying for every preceding empty Morton leaf.

No descendant support matrix is materialized. Training can apply an STE or a
scheduled soft successor-mask distribution at the learned branch decision,
but deployment carries only branch events and live coefficient payloads. The
online ZTP likelihood supplies a rate term in actual conditional bits. It is
learned with the codec policy on the current training stream; no offline
dragon PDF participates.

An optional brave-path student may eventually make the support decision early
enough to save embedding and backbone work. This student consists only of a
shallow causal attention head and linear projection over the encoder input
embeddings. Its target is the stop-gradient successor distribution emitted by
the authoritative last-hidden-state ZTP estimator. A KL/logit-distillation or
equivalent meta loss teaches the student to approximate what the full encoder
has already inferred. The stop-gradient applies only across this teacher to
student edge; the authoritative head remains directly supervised by observed
coefficient support.

Initially the student is diagnostic and cannot remove input rows. It may drive
pre-backbone `skip-token` / `not-embed` routing only after a named comparison
demonstrates nonregression in reconstruction, OCR/chroma/spatial metrics,
online ZTP likelihood, and wallclock acquisition. This ordering prevents a
premature support guess from redefining the encoder's evidence before the
authoritative post-backbone estimator works.

Empirical results and figure paths are recorded after execution in the
gitignored `figures/data_evidence/tinystories_haar_morton_prefix_recoverability`
directory.

## 2026-08-03 result

The staged corpus does not contain 25 equally valid text targets. Only 9 of
the 25 pages reach 50% source-to-reference BPE recovery when OCR reads the
exact coefficient reconstruction. The measured codec subset is therefore
those nine pages, or 36% of the staged training corpus. Training may still use
the remaining pages as image fields, but they cannot support a claim about
recovering text semantics.

Every measured 960-by-320 page produces actual scale-row counts
`[2, 2, 3, 5, 19, 150]`, hence completed-depth boundaries
`[2, 4, 7, 12, 31, 181]`. Their effective spatial resolutions are:

| completed Haar depth | effective resolution | cumulative rows |
|---:|---:|---:|
| 0 | 30 by 10 | 2 |
| 1 | 60 by 20 | 4 |
| 2 | 120 by 40 | 7 |
| 3 | 240 by 80 | 12 |
| 4 | 480 by 160 | 31 |
| 5 | 960 by 320 | 181 |

At 10% OCR recovery, the median first completed depth is 4. At 50%, 75%,
and 90% recovery, the median first completed depth is 5. Five of nine pages
need the native 960-by-320 detail frame merely to cross 50% OCR recovery. The
remaining four cross at depth 4. Thus glyph-like texture is sometimes visible
at 480-by-160, but native finest-depth coefficients are necessary for reliable
semantics on this distribution.

The first recoverable row is not a completed-depth statistic. Across the nine
legible pages, exact dense Morton prefixes and the oracle support selection
reach these thresholds:

| OCR BPE recovery | dense median rows | foveated median rows | dense range | foveated range |
|---:|---:|---:|---:|---:|
| 10% | 15 | 11 | 8–34 | 7–19 |
| 25% | 23 | 15 | 15–42 | 11–32 |
| 50% | 52 | 29 | 18–91 | 15–75 |
| 75% | 84 | 42 | 21–160 | 17–101 |
| 90% | 88 | 92 | 24–168 | 21–163 |

At the semantically useful 50% crossing, spatial selection removes 23 of 52
median rows, a 44.2% reduction. At 75%, it halves the median row count. The
oracle is not uniformly better: at 90% it needs four more median rows. Simple
energy prioritization finds gross glyph coverage early but can postpone
lower-energy coefficient detail needed for near-complete transcription. A
learned support policy is therefore useful; energy sorting is not the proposed
final codec.

The exact configured cumulative VBR requests give the following mean recovery:

| requested rows | effective live rows | dense recovery | foveated recovery |
|---:|---:|---:|---:|
| 8 | 8 | 0.043 | 0.063 |
| 16 | 16 | 0.193 | 0.297 |
| 32 | 32 | 0.470 | 0.575 |
| 64 | 64 | 0.647 | 0.765 |
| 192 | 181 | 1.000 | 1.000 |
| 704 | 181 | 1.000 | 1.000 |

The final two requests are not different text rates: both exceed the ragged
document length and clamp to its same 181 live rows. The figures retain both
requested and effective counts so execution capacity is not mistaken for
transmitted content.

The naive prefix is not incapable of representing these pages: all nine exact
documents recover at 181 rows, and all cross 50% before 92 rows. Its defect is
rate allocation. It spends the beginning of the finest frame on one contiguous
Morton coverage even when text-bearing fine coefficients live elsewhere. The
oracle's 52-to-29 median improvement establishes room for a sparse frontier
stream without attributing network-learning errors to the coefficient basis.

At epsilon values 0.03, 0.1, and 0.3 times document RMS, the text successor
stream has mean conditional perplexities 4.67, 5.60, and 5.00 under the old
offline dragon fit. These are respectively 1.95, 2.78, and 2.94 times its
dragon held-out means. The corresponding text live-leaf fractions are 0.499,
0.405, and 0.219. This says only that the two offline support geometries differ
in the moderately sparse regime. It does not recommend dataset-to-dataset
transfer. The codec learns its authoritative next-support PDF online from
last encoder hidden states and current coefficient targets.

## Prefix-evaluation regression found by this study

Before commit `f66fbbb`, `export_morton_chunk_prefix_arrays` always invoked
the generic wavelet inverse even when the model-owned serialization declared
Haar. Its nominal full 181-row prefix was not the reference reconstruction and
none of the first diagnostic pages crossed 50% OCR. The exporter now dispatches
on the declared basis; the full prefix has exactly zero maximum and mean
absolute error against the authoritative Haar reconstruction. The preserved
before/after evidence directories are:

* `figures/data_evidence/tinystories_haar_morton_prefix_recoverability_wrong_inverse`
* `figures/data_evidence/tinystories_haar_morton_prefix_recoverability`

Primary final evidence:

* `aggregate_ocr_recovery.png` compares mean exact-serialization recovery by
  live row count.
* `view_*_prefixes.png` shows completed depths and requested VBR capacities,
  with 192/704 explicitly labeled as effective 181.
* `view_*_foveation.png` overlays selected finest-scale Morton coverage on the
  exact reference.
* `report.json` contains per-page OCR, depth, row, requested/effective-rate,
  and explicitly offline support-geometry diagnostic records.
