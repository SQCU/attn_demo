# Chirplet rate and production-autoembedding authority history

Status: binding recovered history and correction ledger, 2026-08-28.

This note records why the complete chirplet coefficient document, codec-rate
conditioning, epsilon-ZTC, population preconditioning, production
autoembedding, task metrics, and source-form artifacts are one ordered data
flow. It separates user-authored transcript authority, explicitly labeled
assistant-derived reductions, recovered source behavior, retained
measurements, and the present implementation closure. Later code or prose does
not acquire authority by contradicting the user-authored history.

## Chronology

### 2026-08-06: resolution bands have different statistics

The first normalization requirement was explicitly within one representation:

> "the current sit module and paper note that different scales/resolutions end
> up having magnitude mismatches and other variance problems that come from
> fine coeffiients and coarse coefficients having literally different
> statistical properties."

The same turn required the variable-depth data preparation to preserve this
fact. It is recorded at `2026-08-06T06:05:11.618Z`, JSONL line 3895, in:

`/Users/mdot/.codex/sessions/2026/08/05/rollout-2026-08-05T17-17-07-019fd46e-5057-7942-aab3-c94575fab836.jsonl`.

### 2026-08-20 through 2026-08-21: EDM preconditioning is not document RMS

The cross-source extension was explicit:

> "look at using EDM paper style normalization of data (even though we aren't
> injecting noise lol) so that we can have something more consistent in scale
> and so on between audio, motion, image wavelet"

The immediately following assistant response derived `c_in = 1 / sigma`,
`c_out = sigma`, normalized-coordinate loss, population sigma by coefficient
class and resolution band, and a separate document-local epsilon/ZTC support
statistic. Those exact operands were assistant-authored, not user-verbatim.
The user then requested the next training run "while using the edm style input
normalization," authorizing the EDM-style direction. On 2026-08-28 the user
separately rejected complete-document network normalization and explicitly
required different RMS normalization factors for different coefficient
resolution bands within the same media. The fixed population relation now in
source is the implementation reduction supported by those user constraints,
the recovered former source, and the retained population measurements.

The user turn is UUID `6a436f97-971d-45d5-86d0-db5089048896`, JSONL line
868. The assistant-derived reduction is line 871. The later user run direction
is UUID `54452926-5774-400b-afbf-4aa6d59ec764`, line 897. These turns occur at
`2026-08-20T23:47:19.196Z` through `2026-08-21T00:37:47.815Z` in:

`/Users/mdot/.claude-personal/projects/-Users-mdot-attn-demo/dac5ee8f-5640-44cf-8383-ec5f8ff00479.jsonl`.

The complete numerical and implementation history is retained separately in
`docs/coefficient-normalization-authority-history.md`.

### 2026-08-20 through 2026-08-24: autoembedding means the production modules

The initial chirplet request was already an end-to-end embedding receipt:

> "embed it, then unembed it without doing *any* processing at all, but we do
> ZTC it as if we were going to prepare a ZTC eps predictor head loss"

and required source-form comparison:

> "we also render our spinners to a video codec (straight from coefficient to
> codec in fact, no dense materialization of a raster along the way) so we can
> compare the gt to the autoembed"

After substitute projection code appeared, the user restated the production
boundary on 2026-08-24:

> "valdiate whatever 'machinery' is used by actually testing autoembedding"

and then identified the three concrete violations: a substitute embedder and
unembedder, inferred routing, and an evaluator reimplemented outside the
project's invariant metric design. The correction was required before any
further training or evaluation.

The relevant Claude user turns have UUIDs
`b119da6b-f877-47b2-ab60-a87eb545b982`,
`c306a5bf-6e27-4de7-8e67-a4c25011f0c6`,
`7f63e7d6-63a5-4f44-8a57-5b9d6abd5648`,
`983daac4-a375-4219-83d6-63c164dc77c4`,
`b84565ba-44b6-4d95-9af6-3be9512f8183`, and
`a4467cdd-8ccd-4012-977d-2a3e8f001696`. The 2026-08-24 turns begin at
`2026-08-24T00:10:13.523Z`, JSONL line 20147, in:

`/Users/mdot/.codex/sessions/2026/08/22/rollout-2026-08-22T16-10-39-01a02bbd-919c-7b33-a3b8-ff0aaf76cb26.jsonl`.

### 2026-08-26 through 2026-08-27: the complete target precedes rate selection

The user rejected a fixed pre-model sparsifier and asked for a real-codec
reference population:

> "are we epsilon-relaxing even a gt sparsifier so that the autoencoder, from
> the embedding -> latent -> unembedding phase independently of hte
> autoencoder, is 'seeing' a mixture of literal data rates"

The subsequent context-fitting diagnosis was rejected directly:

> "context-fitting is not an objective."

The same turn distinguished the exact analysis/synthesis frame from its broken
presentation and pruning. A later turn authorized execution covers when a
complete document exceeds one model call: split the document into `k` ragged
covers, exhaust them, stitch their results, and keep the scientific target
unchanged. Context length is an execution operand, not a source-analysis or
target-definition operand.

For audio, the bootstrap law was then made concrete:

> "as long as this is by unsupervised learning that comes from looking at
> opus-rate-sorted examples along randomly swept rates, resultingin the exact
> same kind of eps ztc estimator as through previous training, fine."

These turns occur at `2026-08-26T23:59:42.431Z`,
`2026-08-27T00:14:27.860Z`, `2026-08-27T00:29:27.149Z`, and
`2026-08-27T03:12:26.980Z`, JSONL lines 39729, 39925, 39976, and 42341 in
the Codex transcript above. The earlier independent epsilon/tail sparsity
authority is at JSONL line 25807; the statement that 512 is only one inspected
rate among 128, 256, 1024, and larger rates is at line 42031.

Therefore Opus is a source-owned ordering donor for sampled lower-rate
conditioning. It neither defines the chirplet task target nor licenses
deleting coefficient rows to fit a context. The exact complete multi-window
frame is `C`; a sampled policy selects the ancestor-closed conditioning
relation `C_R`; the shared decoder is trained and evaluated against `C`.

### 2026-08-27 through 2026-08-28: one cross-source experiment and retained evidence

The arbitrary-rank claim was required to cover parametric, ragged sources in
one training run:

> "training on all 3 of audio chirplets, phased pulse 2d angular support
> chirplets, and motion 2d chirplets in the same training run using the
> correctly presented embedding and unembedding and encoding and decoding
> methods"

The accepted source set subsequently includes Haar as the fourth source.
Logical microbatches select a source uniformly and independently of
configuration order, then gradient accumulation composes their objectives.
An accumulation window may repeat or omit a source; it never constructs a
source sequence, per-source quota, or same-shaped tensor batch. This is the
user's explicit correction at `2026-08-28T08:39:18.456Z`, JSONL line 72569,
in the Codex transcript above.

The source content retained at Git object
`9b0eb0d1a850a260b89c723a5981432352b50332` implemented that direction as one
rendezvous-style uniform draw per global microbatch ordinal plus one configured
global accumulation count. The later source content at
`78d1474008c05ab1824f1a2179b27ecc7fc5f91e` replaced it with a sorted copy of
every declared member in every update and removed the global sampling count.
These hashes identify the two source states; their commit names do not supply
semantic authority. The user turn and literal source behavior do.

On 2026-08-28 the user made the validation relation explicit:

> "address this by demonstrating autoembedding ... and demonstrating that
> autoembedding must work the same way for all 4 modalities"

and immediately required literal interpretations of those recovered
coefficients:

> "literal renders of source signals in their source form or any projection?
> mp4s? audio files? video corresponding to views of the recovered pulsed
> phased chirplets?"

The shared autoembedding operation is therefore identical for every source:
population `c_in`, the actual production encoder coefficient embedding, the
actual production decoder coefficient unembedding, and matching `c_out`.
After that one shared coefficient operation, the already declared source-owned
inverse synthesis functions must publish selected bounded WAV, image, motion
video, and pulse-echo video evidence. Those artifacts are secondary
interpretations and do not replace coefficient-space metrics, but their
retention is mandatory evidence that coefficient recovery corresponds to a
source signal.

These turns occur at `2026-08-27T06:45:31.443Z`,
`2026-08-28T06:01:21.661Z`, and `2026-08-28T09:24:41.856Z`; the latter two
are JSONL lines 68973 and 74016 in the Codex transcript above. The immediately
preceding coefficient-to-signal restatement is at line 73966.

The evidence-retention authority is equally explicit. Claude user turns UUID
`ba5ef902-c73d-417e-a4a6-cb069b563c32` and attachment UUID
`7d840ea2-9a0e-4991-851f-1ffa03e77b0b` state that a run without figures,
population statistics, and rate-indexed autoencoding evidence did not happen.
Codex JSONL lines 66395, 66441, and 66477 require every remote run to close by
retaining that evidence on the Mac because a worker may disappear immediately
after process exit. Line 68040 records that a later run may never displace an
earlier run's artifacts.

### 2026-08-24 through 2026-08-28: invariant metrics are compact reductions

The user made metric application coequal with loss application on
2026-08-24:

> "metrics are as invariant in meaning and application as losses, and cannot
> be defined happenstance by coincidence"

The requested invariant examples were then enumerated on 2026-08-25:

> "channel histogram kl divergence spatial covariance of errors and at least
> rendering of false color multiplied diffs of input,reconstruction. done."

This requires exact task-space reductions and selected interpretive artifacts.
It does not require a second materialized copy of every coefficient address or
a retained per-row comparison table. The same transcript authorizes exhaustive
physical covers for a complete document that exceeds one model call, and the
repository boundary permits only compact retained relation columns and
explicitly selected display artifacts to cross the host seam.

These user turns occur at `2026-08-24T21:07:25.556Z` and
`2026-08-25T02:53:46.840Z` in the Codex transcript cited above. The exhaustive
cover direction is at `2026-08-27T00:29:27.149Z`.

## Binding reduction

For one sampled source document, the ordered computation is:

```text
source analysis
  -> complete coefficient document C
  -> declared generalized-Morton refinement relation over every row of C
  -> randomly swept rate coordinate
  -> ancestor-closed selected conditioning document C_R
  -> population c_in
  -> production coefficient embedding
  -> shared encoder/decoder or the explicit trunk-free autoembedding diagnostic
  -> production coefficient unembedding
  -> matching population c_out
  -> complete C versus reconstruction task metric relation
  -> bounded source-owned inverse synthesis and retained explanatory artifacts
```

Audio inserts one source-owned step between graph construction and rate
selection: the Opus comparison assigns a real-codec donor priority to the same
complete row identities. Haar, motion, and pulse echo use their declared
intrinsic graph significance directly; this history does not invent codec
donors for those sources.

The complete target and the selected conditioning relation are deliberately
different objects. The Opus comparison supplies a nonuniform coefficient
priority and a real-codec rate coordinate. Epsilon-ZTC learns the causal,
stream-usable ancestor-closed selection law from randomly swept examples. It
does not learn from a target already destroyed by a fixed context-fitting
prune.

## Regression ledger

The recovered history identifies these source-level errors:

1. **Document RMS was assigned network authority.** One complete-document
   statistic was reused for `c_in`, `c_out`, loss, and autoembedding even
   though it belongs only to epsilon/ZTC significance. This manufactured the
   reported roughly hundred-fold audio normalized error. The population
   statistical-class/resolution-band boundary has now replaced it.
2. **The complete audio analysis was physically duplicated for the Opus
   donor.** The semantic target was correctly complete, but preparation built a
   second complete coefficient document, header, refinement graph, layout,
   aligned value relation, and several full-row distortion vectors for the
   decoded Opus signal. Only one transient row priority and document-level
   donor reductions were consumed.
3. **The production-autoembedding evaluator cannot complete.** It dereferences
   the normalization schema through an unimported module name. This is a
   direct source error, not a model-quality result.
4. **The production output was discarded after the compact affine-pair
   relation was measured.** The evaluator retained a density and summary MSE,
   but did not retain the post-`c_out` coefficient rows. Therefore the same
   production output could not enter the complete-target task metric,
   source-owned inverse synthesis, or artifact publisher.
5. **Artifact identity was guessed from record shape.** Audio, motion, and
   pulse-echo receipts had no literal source/representative case. A shared
   evidence function consequently treated incidental field names as authority
   for which functional had run. The policy coordinates in those receipts were
   not bound back to the production-autoembedding contract.
6. **The evidence validator accepted nearly content-free metric relations.** A
   nonempty basis string and one nonempty table were enough; the declared
   source case, exact basis, table family, population retention, coordinates,
   and source identity were not checked. Thus a manifest could claim invariant
   task and synthesis metrics without retaining the required relation.
7. **Haar had no source-form production-autoembedding interpretation.** Its
   artifact path stopped at coefficient planes while the other sources invoked
   their declared dual synthesis. That made the joint evidence grid asymmetric
   and left no raster-amplitude interpretation of the recovered Haar rows. The
   first source-form correction then rebuilt synthesis geometry from the
   pre-tokenization target fields, which would have hidden a failed decoded
   metadata header in full-checkpoint evaluation.
8. **A single old audio normalized MSE was interpreted as model behavior.** It
   was measured under the regressed document-RMS boundary and without retained
   source-form output. It has no baseline status.
9. **Run identity and local receipt were absent from artifact closure.** A
   later run could replace an output tree and its manifest together, while a
   remote worker could disappear before its evidence reached the Mac. Digesting
   only the surviving tree could not distinguish either event.
10. **Uniform source draws were replaced by an every-source update quota.**
    The replacement sorted one copy of every declared member per optimizer
    update and described the result as order-independent sampling. It removed
    configuration-order authority only from execution position while retaining
    the forbidden source cover itself. The user explicitly required uniform
    source sampling, independent ragged microbatches, and gradient accumulation;
    repeated or absent cases in one accumulation window are ordinary outcomes.
11. **Evaluation rebuilt source identity from a global coordinate union.**
    `basis_coefficient_union` concatenated target and reconstruction
    `(document, root, address...)` tensors and globally uniqued them even though
    both relations already carry stable source-authored `complete_row_positions`.
    For the observed 20,754,432-row stereo audio document, the three coordinate
    concatenations alone required at least 3.711 GiB before the sort/unique
    workspace. The evaluator then constructed an approximately 1.16 GiB
    `coefficient_union` table whose population was explicitly suppressed at the
    host boundary. No user-authored metric requirement names that table.
12. **Support cardinalities were accumulated in float32.** Presence indicators
    and live scalar counts were converted before `index_add`. The retained
    audio report consequently stopped `reconstruction_coefficient_rows` and
    `matched_coefficient_rows` at exactly `2^24 = 16,777,216` while the exact
    complete population was 20,754,432. This corrupted support ratios and the
    matched-scalar MSE denominator; it was not a learned-model result.
13. **Histogram grouping expanded the complete scalar population.** Audio and
    finite-product time/component metrics materialized relation-sized live
    masks and `N*C` integer group vectors before reducing them. Histogram bins
    were accumulated exactly as integers but then converted to float32 before
    probability normalization.

The 20,754,432-row eight-second stereo audio target is not itself a regression.
It is the declared complete population of three half-overlap window families,
nine chirp rates, and every complex FFT bin. Rate policies may select a small
`C_R`, and execution may cover `C` in bounded pieces, but neither may silently
replace `C`. The correct optimization target is removal of duplicate physical
representations and earlier subtree rejection before model allocation, not a
change to the scientific coefficient target.

## Correction closure

The source corrections correspond one-for-one to the ledger:

1. `src/data/coefficient_population_preconditioning.py` owns the sparse
   population `(statistical class, resolution band) -> sigma` relation. The
   production embedding applies its `c_in`, the production unembedding emits
   normalized rows, and one matching `c_out` restores task-space coefficients.
   `support_rms` remains confined to epsilon/ZTC significance.
2. `src/data/audio_chirplet_rate_authority.py` compares streamed Opus-refit row
   chunks against the original complete row identity and retains only the donor
   priority/reductions needed by the rate relation. It no longer constructs a
   second serialized coefficient document or refinement graph.
3. `codec/sit_task_basis_autoembedding_evaluation.py` imports the normalization
   schema it names; the unimported-name failure is removed.
4. `src/data/production_autoembedding_relation.py` returns the one production
   post-`c_out` `PackedBasisRows` relation. The evaluator carries that exact
   object into every source's complete-target metric, declared inverse
   synthesis, and bounded artifact publisher.
5. `codec/task_basis_evidence_receipt.py` and the four source artifact
   publishers carry literal top-level and representative cases plus integer
   source identity. The receipt reduction binds that exact case pair, artifact
   functional, source identity, policy name, epsilon, and child-tail coordinate
   back to the production-autoembedding contract. JSON numeric reductions
   refuse Python's boolean-as-integer alias, member names are one unchanged
   path component, and every retained artifact path has exactly one
   checkpoint/member owner.
6. `codec/production_autoembedding_contract.py` declares the exact task and
   secondary relation identities for each configured source case.
   `codec/production_autoembedding_evidence.py` checks basis identity, table
   order, population retention, row counts, coordinate rank, metric order, and
   retained source identity instead of accepting a merely nonempty relation.
7. `src/data/haar_source_form.py`,
   `codec/haar_task_basis_evaluation.py`, and
   `codec/haar_task_basis_artifacts.py` add the source-owned orthonormal Haar
   inverse. `haar_synthesis_geometry` derives sampled-domain extents and runtime
   codomain width from the supplied decoded `metadata_img` relation and derives
   the finite decomposition depth from the complete task-coordinate layout
   supplied to the decoder, never from whichever reconstructed rows survived a
   rate policy. It never reopens target-side pre-tokenization fields. Haar
   source-form metrics compare only identical decoded/target domain extents,
   document offsets, and runtime codomain widths; a synthesized mismatch
   retains the exact secondary schema with undefined measurements rather than
   cropping, broadcasting, resizing, or substituting target geometry. The
   checkpoint boundary separately retains decoded-header disagreement instead
   of aborting before source interpretation, and malformed decoded axis
   cardinality lowers to invalid geometry rather than a fixed-shape reshape.
   Audio, Haar,
   motion, and pulse echo now emit named secondary relations and source-form
   evidence from the same recovered coefficient rows.
8. `codec/task_basis_formats.py`,
   `codec/production_autoembedding_contract.py`,
   `codec/production_autoembedding_evidence.py`, and
   `codec/production_autoembedding_artifacts.py` define the v5 format, exact
   source/evidence schema, and joint presentation. They admit only the new
   population-normalized task relation and named synthesis evidence. The old
   document-RMS audio number is not imported, compared, or named as a baseline.
   The joint initial/middle/final figure carries complete-`C`
   population-normalized task error and two named source-synthesis measures in
   every source/checkpoint panel, beside the affine-pair transport density.
9. The evaluator refuses an occupied output mapping. The new run has its own
   literal configuration-selected mapping. The production-autoembedding
   manifest inventories every recursively retained source artifact by path,
   byte count, and digest; `tools/remote_experiment.py` continuously retains the
   declared roots on the Mac and requires its separate local receipt before a
   remote run is complete. The evidence closure additionally requires the
   source-owned receipts to equal the complete local artifact tree.
10. `src/data/task_basis_cover_schedule.py` again performs one
    permutation-invariant uniform source draw per global microbatch ordinal.
    `tools/train_sit_task_basis.py` draws the configured global accumulation
    count independently, updates per-source visit ordinals only when selected,
    exhausts each ragged document's covers, and takes one optimizer step after
    their objective mean. Population fragments carry the one global count;
    there is no member-derived count, source cycle, execution permutation, or
    every-source-per-update condition.
11. `src/data/task_metric_relation.py` now aligns nested coefficient relations
    only by their stable source-authored complete-row identity. Equal complete
    layouts reuse existing coordinate and value tensors; a selected subset uses
    `searchsorted` against the complete ordinal relation and zero-fills only its
    missing value side. Row error is folded in physical-sized chunks. The
    non-retained `coefficient_union` table has been deleted from Haar, audio,
    finite-product, and production-evidence schemas; document, temporal,
    histogram, covariance, rate, and source-synthesis relations remain.
12. Row and scalar cardinalities remain int64 through grouped reduction.
    Compact counts convert once to float64 at quotient and retained-table
    construction, so the active exact range is `2^53`, not a repeated-addition
    ceiling at `2^24`.
13. Coefficient histogram reducers consume bounded row chunks, accumulate
    int64 bins, and perform only the compact probability/KL calculation in
    float64. They no longer allocate complete-population scalar group vectors.

The failed execution is retained rather than relabeled. Revision
`811eb2746e1771dcbcc6cc47a6254fd717c0cfba` produced the local receipt at
`figures/training_evidence/sit_joint_haar_audio_motion_pulse_chirplet_population_preconditioned_uniform_source_microbatches_20260828_10min/remote_execution/retention_receipt.json`.
Its `workload.log` records the 3.71 GiB allocation failure in the global union,
and its one telemetry row records the exact `2^24` count ceiling. Its model
checkpoint and unaffected loss values remain historical artifacts, but its
support-count telemetry is rejected evidence and is not imported into the next
series.
