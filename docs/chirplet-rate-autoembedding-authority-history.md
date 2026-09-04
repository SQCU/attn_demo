# Chirplet rate and production-autoembedding authority history

Status: binding recovered history and correction ledger, 2026-08-28.

Dated module, configuration, figure, and receipt paths below identify the
revision being discussed. They are not live import names, compatibility
surfaces, or instructions to restore a deleted implementation. Current
implementation ownership is determined by `src/data/header.py` and the current
execution contract named immediately below.

This note records the ordered backbone chirplet data flow and the separate
trunk-free autoembedding data flow. They share population preconditioning and
the production coefficient embedding/unembedding but not an objective,
backward pass, or optimizer step. It separates user-authored transcript authority, explicitly labeled
assistant-derived reductions, recovered source behavior, retained
measurements, and the present implementation closure. Later code or prose does
not acquire authority by contradicting the user-authored history.

## Current execution and publication contract

The operational contract in
`docs/training-batch-autoembedding-and-presentation-requirements.md`
supersedes older implementation-state descriptions below. Ordinary backbone
training uses `microbatch_size = 320` and `batch_size = 640`: every document's
source is drawn independently and uniformly, source presence exists only in
expectation, and no quota, coverage check, or rejection/resampling rule is
part of an update. The ordinary backbone objective and backward contain no
autoembedding term. Autoembedding is a separate trunk-free policy over the
production `c_in`, coefficient embedding, coefficient unembedding, and
matching `c_out`.

Published run quantities are limited to documents/second, loss,
`d_loss/d_second`, the MSE report, and the channel-histogram-KL generalization
report. Selected source-form artifacts are target, reconstruction, and
`4 * (target - reconstruction)` as image, audio, or video. Older density,
covariance, rate, policy-response, model-free, matched-wallclock, or
complete-metric page requirements remain below only when needed to explain a
dated implementation or retained run; they are not current run outputs.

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

That paragraph records the transcript's dated, pre-implementation vocabulary.
It authorizes bounded execution of one unchanged document; it does not
authorize the subsequently rejected source implementation in which every
physical slice became a separately prepared header-bearing document. The
present implementation names those physical slices exact continuation spans.

The later surgical direction was explicit about materialization:

> "the repo already *did* image encoding of super high resolution images too"
>
> "chunked blocks of many at a time) of coefficients to run them through a
> dnn."

That user turn is JSONL line 46059 in the same Codex transcript. Source content
introduced bounded C-lane gathers after this direction and an executed state
processed a 20,754,432-row audio document in 317 physical calls. That source
also repeated the logical header and document-owned work per call, so it is
evidence for bounded gather/materialize/fold mechanics only. No historical
source state combined those mechanics with the later header-once correction;
the required source is their direct composition under the literal sequence
law, not a checkout of either incomplete state.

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

The same 2026-08-27 turn fixed the only admitted two-family coefficient
projection distinction:

> "the only place where 'scale' reappears is that we have two embedding tables
> and unembedding tables in our encoder and decoder: one for the coarsest scale,
> which is a scatter gather along morton tree metadata rather than a tensorview
> dimensino, btw, and one for all other scales."

This is user message `msg_01a0409f-26ed-7041-b96b-0a5634100d34` at
`2026-08-27T00:29:27.149Z`, JSONL line 39976 in the Codex transcript cited
above. “Coarsest” is consequently the explicit graph relation
`refinement_stage == 0`; it is not a Haar address field, audio window family,
source kind, channel count, tensor dimension, or source-selected operation.
Every transitive basis uses that same scatter/gather law.

### 2026-08-27 through 2026-08-28: one cross-source experiment and retained evidence

The arbitrary-rank claim was required to cover parametric, ragged sources in
one training run:

> "training on all 3 of audio chirplets, phased pulse 2d angular support
> chirplets, and motion 2d chirplets in the same training run using the
> correctly presented embedding and unembedding and encoding and decoding
> methods"

The accepted source set subsequently includes Haar as the fourth source. Each
document selects a source uniformly and independently of configuration order.
The current physical microbatch contains 320 ragged documents and the optimizer
batch contains 640; either may repeat or omit a source because presence is only
in expectation. Neither contains a source sequence, per-source quota, coverage
filter, rejection rule, or same-shaped tensor stack. The independent-sampling
correction is recorded at `2026-08-28T08:39:18.456Z`, JSONL line 72569, in the
Codex transcript above; the later explicit 320/640 recovery is recorded in
`docs/training-batch-autoembedding-and-presentation-requirements.md`.

The source content retained at Git object
`9b0eb0d1a850a260b89c723a5981432352b50332` implemented an earlier version of
that direction as one rendezvous-style uniform draw per global microbatch
ordinal plus one configured global accumulation count. The later source content at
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

The earlier evidence-retention direction is equally explicit. Claude user turns UUID
`ba5ef902-c73d-417e-a4a6-cb069b563c32` and attachment UUID
`7d840ea2-9a0e-4991-851f-1ffa03e77b0b` state that a run without figures,
population statistics, and rate-indexed autoencoding evidence did not happen.
Codex JSONL lines 66395, 66441, and 66477 require every remote run to close by
retaining that evidence on the Mac because a worker may disappear immediately
after process exit. Line 68040 records that a later run may never displace an
earlier run's artifacts. The current output allowlist narrows what is mirrored
and rendered; it does not weaken local retention of the permitted outputs.

### 2026-08-24 through 2026-08-28: invariant metrics are compact reductions

The user made metric application coequal with loss application on
2026-08-24:

> "metrics are as invariant in meaning and application as losses, and cannot
> be defined happenstance by coincidence"

The requested invariant examples were then enumerated on 2026-08-25:

> "channel histogram kl divergence spatial covariance of errors and at least
> rendering of false color multiplied diffs of input,reconstruction. done."

At that point this required exact task-space reductions and selected
interpretive artifacts, not a second materialized copy of every coefficient
address or a retained per-row comparison table. The current publication
contract retains only MSE and channel-histogram-KL generalization plus the
selected `4 * (target - reconstruction)` artifacts. Spatial covariance remains
part of this chronology and is not a current printed or rendered run output.
The same transcript authorizes exhaustive bounded execution for a complete
document that exceeds one model call.

These user turns occur at `2026-08-24T21:07:25.556Z` and
`2026-08-25T02:53:46.840Z` in the Codex transcript cited above. The exhaustive
cover direction is at `2026-08-27T00:29:27.149Z`.

### 2026-08-23 through 2026-08-28: presentation is compact, representative, and time-native

The artifact contract is not an exhaustive Cartesian product of every metric,
policy, checkpoint, evidence path, and source. The user required enough
selected examples to interpret statistical movement while explicitly rejecting
an artifact dump:

> "we don't need to necesasrily dump 23,000 figures into the figures dir to
> report on d_perf/d_train but we do need to have at least a few representative
> samples showing what a change in a metric meant in tersm of autoencoding
> behavior, as ae outputs (videos) and possibly as video metrics"

That turn is at `2026-08-23T20:37:48.944Z`, JSONL line 15657, in the Codex
transcript cited above. The user later rejected both 312 informationally empty
files and more than 30 materialized metric pages at
`2026-08-26T21:24:50.873Z`, line 36744, and
`2026-08-26T23:52:48.613Z`, line 39708. These are exact count rejections, not
authority for a different arbitrary count. Their positive requirement is a
compact selection whose members explain the retained metric distributions and
their movement over training.

Temporal source forms retain their temporal type:

> "IF YOU WERE TRAINING A CHIRPLET BASIS THE OUTPUT WOULD BE A TIME SERIES AND
> THEREFORE BE RENDERED VIDEOS NOT DENSE MATERIALIZED LISTS COMPARISON VIEWS"

This is at `2026-08-23T07:46:01.862Z`, line 11285. The associated request for
spatial error and color KL as time series is at
`2026-08-23T20:24:31.736Z`, line 15493. The later cross-source restatement asks
literally for "mp4s? audio files? video corresponding to views of the recovered
pulsed phased chirplets?" at `2026-08-28T09:24:41.856Z`, line 74016. A static
flattened coefficient comparison is therefore not a substitute for motion or
pulse-echo source-time evidence.

Metric application remains invariant even when artifact publication is
selected. The user stated that metrics are "as invariant in meaning and
application as losses" at `2026-08-24T21:07:25.556Z`, line 21914. Under the
current allowlist, every evaluated policy receives the same MSE and
channel-histogram-KL generalization reductions; only selected policies receive
the permitted
source-form media bundle.

Finally, the production autoembedding relation is one shared cross-source
diagnostic, not four source-specific substitutes:

> "demonstrating autoembedding must work the same way for all 4 modalities
> without any specialized 'renderers'"

This is at `2026-08-28T06:01:21.661Z`, line 68973. “Without specialized
renderers” constrains the embedding/unembedding operation; it does not erase
the already declared source-owned inverse synthesis required to interpret the
same recovered coefficient rows as image, WAV, motion video, or pulse-echo
video.

## Binding reduction

The ordinary backbone optimizer batch contains 640 independently sampled
documents, executed as two physical microbatches of 320. For each document,
the ordered backbone computation is:

```text
source analysis
  -> complete coefficient document C
  -> declared generalized-Morton refinement relation over every row of C
  -> one mandatory scalar coefficient-row budget B
     plus one complete row-aligned PDF pi over C
  -> form one weighted-without-replacement row proposal order
  -> retain the longest proposal prefix whose full closure row cost fits B
  -> selected conditioning document C_R in unchanged causal order
  -> population c_in
  -> production coefficient embedding
  -> shared encoder and decoder trunks
  -> production coefficient unembedding
  -> matching population c_out
  -> complete C versus reconstruction MSE and channel-histogram-KL generalization
  -> selected source-owned target/reconstruction/4x-difference artifacts
```

The separate autoembedding policy uses no backbone trunk:

```text
independently sampled selected coefficient document
  -> population c_in
  -> production coefficient embedding
  -> production coefficient unembedding
  -> matching population c_out
  -> MSE and channel-histogram-KL generalization
  -> selected source-owned target/reconstruction/4x-difference artifacts
```

The two policies do not share an optimizer step, loss term, or backward pass.

Every source supplies the same two selection operands after complete analysis:
one mandatory scalar coefficient-row budget and one complete row-aligned PDF.
Uniform and epsilon-ZTC-derived PDFs are both valid. Audio may use the Opus
comparison to author a real-codec donor PDF over the same complete row
identities; this history does not invent codec donors for the other sources or
make any PDF family mandatory.

The complete target and the selected conditioning relation are deliberately
different objects. Epsilon-ZTC is a measurement instrument and may supply one
admissible PDF; it is not another selection implementation. The one shared
weighted-without-replacement proposal order and budget-consuming closure over
ancestors, followed by generalized-Morton gather and rejected-subtree omission,
form the selection reduction. The first proposal group whose new closure cost
would exceed the scalar budget ends the prefix; later proposals cannot fill the
remainder, and the mandatory/root closure remains the unavoidable floor. This
reduction executes before `c_in`, H
projection/embedding, selected-body sequence allocation, or encoder attention,
but after complete coefficient analysis. It therefore makes no source-container
byte-saving claim.

## Regression ledger

The recovered history identifies these source-level errors:

Items that name physical covers describe the rejected 2026-08-28 execution
state only. They are retained as causal history and do not name a current data
type, module, or supported model path.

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
    the forbidden source cover itself. The current correction is 640
    independent uniform document draws executed in two physical microbatches
    of 320; repeated or absent cases in either cover or the optimizer batch are
    ordinary outcomes.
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
14. **A centered deviation was used for an uncentered affine boundary.** The
    retained population reducer computed `sqrt(E[x^2] - E[x]^2)`, while model
    ingress divided raw coefficients without subtracting `E[x]`. This differs
    materially for the nonzero-mean coarsest Haar population: centered
    deviation `1.852264775...` versus root mean square `4.189556610...`. The
    user-authorized operand is per-resolution RMS, so the centered statistic
    cannot define `c_in` or `c_out`.
15. **Selected refinement-node ordinals changed namespaces without being
    translated back.** Rejection correctly constructed an induced graph and
    assigned its local node ordinals to selected rows. The shared packet then
    placed those rows beside the complete intrinsic graph and searched the
    local ordinals as though they were complete ordinals. Scattered audio rows
    consequently had an empty selected-autoembedding identity intersection;
    the first telemetry row misleadingly paired 19,161 intended selected rows
    with an exact `0.0` MSE. This was neither convergence nor an identity
    transport result.
16. **One empty selected document erased finite source evidence.** The
    per-document metric correctly used undefined MSE for zero selected scalars,
    but the retained distribution replaced the entire source mean and variance
    with undefined whenever any one member was undefined. It also reported
    intended selection cardinality beside an independently empty matched set.
17. **Cover outputs were retained and replayed instead of folded.** The trainer
    detached every physical cover but stored all reconstructed rows and their
    layouts until the complete document ended. For the observed audio document
    this retained approximately 2.16 GiB that the already existing exact
    receipt accumulator could have consumed immediately.
18. **Physical covers restarted the logical header.** The audio source header
    itself is compact: 35 rows. The cover boundary transmitted and RVQ-encoded
    it 317 times, reporting 11,095 metadata-image rows and 414,317 metadata RVQ
    tokens. Physical execution covers do not create 317 logical documents and
    do not license changing `[header][body]` into repeated
    `[header][body-fragment]` sequences. The same loop also reran the row-local
    production autoembedding on cover-local conditioning subsets even though
    that affine pair has no transformer-cover dependency.
19. **Workspace growth replaced an unrelated product of three workspaces.** A
    larger encoder, epsilon-estimator, or decoder carrier caused all three
    cached carriers to be reallocated while the old product was still live.
    The retained nonfatal 2 MiB allocator warning is exactly the size of one
    65,536-row by eight-expert FP32 route carrier and records this peak, not a
    terminal training failure.
20. **Absent comparison evidence aborted primary evaluation.** All four
    standalone series references were explicitly absent, yet matched-wallclock
    preflight treated the first unordered absent value it encountered as a
    type error. Initial/middle/final task evaluation therefore never began,
    although comparison evidence is an optional downstream relation over the
    common realized wallclock prefix.
21. **Audio time and covariance reducers still rebuilt coefficient-sized
    scratch.** Frame grouping created a full two-column time relation and a
    global unique/inverse relation; covariance created full coordinate and
    centered arrays. These exact reductions have compact integer bins and
    mergeable float64 moments and do not require population-sized grouping
    objects.
22. **Source modules were allowed to assign the architecture's projection
    family.** Haar selected the two families from its basis-round address,
    while audio, motion, and pulse echo forced every row through the refined
    family. This made the supposedly shared coarsest/refined scatter a
    source-specific choice and omitted every chirplet root from the coarsest
    matrix. It also conflated Haar's statistical resolution bands with the
    architecture's one graph-stage distinction.
23. **Training telemetry had no schema identity and mislabeled physical
    samples.** A JSONL record could silently change continuation and
    normalization meaning while retaining the same apparent shape. Each
    physical call's input-row count was also named a document high-water,
    making it impossible to distinguish one span observation from the maximum
    and total work of an encoder, epsilon-ZTC encoder, or decoder stream.
24. **A numeric causal envelope was called exact reachability.** The former
    continuation admitted every present position in
    `[first - L * (W - 1), limit)`. That is safe for output equality, but it
    includes rows separated by holes that have no attention path to an owned
    output. The false dependency count could reject a physical capacity that
    fits the actual computation.
25. **Training overwrote the mandatory task metric.** After applying the
    source-selected complete-document metric functional, the trainer replaced
    its population-normalized MSE column with a separately accumulated span
    reducer. Evaluation retained the source functional unchanged, so the same
    named metric had two implementations and could drift between training and
    evaluation.
26. **Decoder receipt ownership was constructed and then ignored.** The
    schedule emitted the exact newly owned body ordinals, but receipt folding
    scattered through decoder-returned identities instead. Dead complete-layout
    and source-identity operands made that alternate authority look checked
    even though the accumulator never consumed them.
27. **Changed projection semantics reused old evidence identities.** Evidence
    produced under source-selected projection families and evidence produced
    under graph-stage-derived families named the same autoembedding basis and
    series schemas. Those relations are not semantically interchangeable.
28. **Audio analysis materialized a full chirp-rate Cartesian product.** For
    every time window it emitted a complete FFT once for each of nine chirp
    rates. Each chirp demodulation is unitary and each resulting full FFT is
    independently invertible; synthesis reconstructed all nine and averaged
    them. The observed eight-second stereo relation was therefore
    `(3000*256 + 750*1024 + 188*4096)*9 = 20,754,432` rows. Stereo contributed
    four real value lanes, not another row factor. This was source-analysis
    duplication, not generalized-Morton, header, Opus, or channel lowering.

The 20,754,432-row relation was the literal population emitted by the rejected
full-Cartesian configuration: three half-overlap window families, nine complete
chirp-rate frames, and every complex FFT bin. Calling that relation complete
did not establish that its analysis density was scientifically necessary. The
correction below changes the declared source functional itself using the exact
unitary argument; it is not a rate policy or a context-fitting prune. For any
declared source functional, rate policies may select a small `C_R` and exact
continuation may execute its unchanged `C` in bounded physical spans, but
neither operation may silently redefine `C` merely to fit context.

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
   order, coordinate rank, MSE/KL report identity, and retained source identity
   instead of accepting a merely nonempty relation.
7. `src/data/haar_source_form.py` and
   `codec/haar_task_basis_evaluation.py` own the orthonormal Haar inverse.
   `haar_synthesis_geometry` derives sampled-domain extents and runtime
   codomain width from the supplied decoded `metadata_img` relation and derives
   the finite decomposition depth from the complete task-coordinate layout
   supplied to the decoder, never from whichever reconstructed rows survived a
   rate policy. Haar target interpretation is independently materialized from
   the complete source-authored document, while only reconstruction folds the
   selected decoder spans. Source-form metrics compare only identical
   decoded/target domain extents, document offsets, and runtime codomain
   widths; a mismatch is not cropped, broadcast, resized, or supplied target
   geometry. Audio, Haar, motion, and pulse echo emit the permitted MSE/KL
   reports and source-form target/reconstruction/difference artifacts through
   this same full-target relation.
8. `codec/task_basis_formats.py`,
   `codec/production_autoembedding_contract.py`,
   `codec/production_autoembedding_evidence.py`, and
   `codec/production_autoembedding_artifacts.py` define the standalone
   production-autoembedding schema. The old document-RMS audio number is not
   imported, compared, or named as a baseline. Publication is restricted to
   MSE, channel-histogram-KL generalization, and full source-form
   target/reconstruction/4x-difference artifacts for selected representative
   documents; the former affine-pair
   transport-density page is not a current output.
9. The evaluator refuses an occupied output mapping. The new run has its own
   literal configuration-selected mapping. The production-autoembedding
   manifest inventories every recursively retained source artifact by path,
   byte count, and digest; `tools/remote_experiment.py` continuously retains the
   declared roots on the Mac and requires its separate local receipt before a
   remote run is complete. The evidence closure additionally requires the
   source-owned receipts to equal the complete local artifact tree.
10. The population sampler performs one permutation-invariant uniform source
    draw per document ordinal. `microbatch_size = 320` bounds one physical
    ragged document cover and `batch_size = 640` supplies the objective mean for
    one optimizer step. There is no member-derived count, source cycle,
    execution permutation, quota, coverage check, rejection rule, or
    every-source-per-update condition.
11. `src/data/task_metric_relation.py` now aligns coefficient relations only by
    their stable source-authored complete-row identity. It unions compact scalar
    ordinals rather than rebuilding the wide coordinate product, so equal,
    nested, disjoint, and partially overlapping supports all produce the true
    `A ∪ B` relation and zero-fill only the absent value side. Row error is
    folded in physical-sized chunks. The per-coefficient `coefficient_union`
    table is not retained. Publication keeps only the resulting MSE and
    channel-histogram-KL generalization reports.
12. Row and scalar cardinalities remain int64 through grouped reduction.
    Compact counts convert once to float64 at quotient and retained-table
    construction, so the active exact range is `2^53`, not a repeated-addition
    ceiling at `2^24`.
13. Coefficient histogram reducers consume bounded row chunks, accumulate
    int64 bins, and perform only the compact probability/KL calculation in
    float64. They no longer allocate complete-population scalar group vectors.
14. `codec/coefficient_resolution_band_population.py` now retains uncentered
    `sqrt(E[x^2])` directly, and the four source fragments carry the resulting
    `population_root_mean_square` values under one new literal law. The former
    centered-deviation law and key have no parser or compatibility path.
15. `src/data/model_tensor_packets.py` transports selected rows through
    `realized_graph.index.original_node_positions` exactly once before pairing
    them with the complete intrinsic graph. Bounded continuation retains those
    complete ordinals literally; it does not rebuild identity from a physical
    span.
16. The standalone autoembedding reduction computes its MSE from the actual
    selected-row identity intersection. A zero match is undefined, never zero
    error. Internal cardinalities establish the denominator but are not
    published as another metric family.
17. `src/data/task_basis_document_execution.py` allocates the exact
    complete-document receipt and the trainer and checkpoint evaluator fold
    each newly owned decoder row immediately by stable complete-row identity.
    No tuple of coefficient-sized span outputs is retained or replayed.
18. Header-once execution is implemented through the shared exact-continuation
    reduction. A span owning absolute logical output range `[first, limit)`
    computes the exact present-row predecessor union once per local-causal
    layer. The numeric `L * (W - 1)` envelope is only a search bound; absent
    logical positions are not treated as dependencies or charged to physical
    capacity. The span preserves absolute RoPE/mask positions and emits and
    loss-owns only its scheduled rows. Overlap output is discarded while its
    gradient path into the newly owned output remains live. Metadata and graph
    RVQ are prepared once; overlap recomputation does not transmit, rate-count,
    or evaluate another header. The selected encoder stream, the epsilon-ZTC
    censored-encoder stream, and the complete decoder stream have independently
    constructed owned ranges and predecessor closures. The deleted cover
    implementation has no compatibility path. The standalone autoembedding
    policy separately folds the shared embedding/unembedding relation from
    bounded selected-row spans; it does not join this objective or backward.
19. The encoder, epsilon-ZTC encoder, and decoder now own independent capacity
    caches. Growing one carrier releases and replaces only that carrier.
20. Matched-wallclock references and pages are not part of current run
    publication. Their absence cannot block initial/middle/final checkpoint
    evaluation, and no four-member comparison relation is emitted.
21. Channel-histogram-KL reducers use bounded int64 accumulation and compact
    float64 probability reduction. Coordinate-error covariance is not a
    printed metric or rendered page under the current output contract.
22. `src/data/basis_rows.py` maps the literal complete-row
    `refinement_stages` column to exactly two projection family IDs: stage zero
    is coarsest and every positive stage is refined. The shared packet
    constructor applies that mapping for Haar, audio, motion, and pulse echo.
    Source-owned population boundaries now carry only statistical-class and
    resolution-band coordinates; they cannot select model matrices.
23. Training telemetry JSONL records and their materialized relation carry one
    explicit format and publish only documents/second, loss, and
    `d_loss/d_second` beside structural coordinates. Physical continuation
    observations do not become additional printed telemetry columns or pages.
24. `local_causal_reachable_rows` performs the same reverse layerwise union
    over present logical positions for both schedule capacity and actual
    recomputation. The deleted `present_local_causal_reachability` wrapper had
    only discarded an offsets operand before calling this operation. The
    numeric radius is only a bounded candidate search; holes are not
    dependencies. The schedule retains only O(span-count) disjoint ownership
    bounds; the exact bounded predecessor positions are materialized only for
    the active continuation call and are then released.
25. The span reducer remains only the differentiable loss partition. Ordinary
    training publishes its loss, documents/second, and `d_loss/d_second`.
    Checkpoint evaluation applies the complete-document metric functional once
    and publishes only the MSE and channel-histogram-KL generalization reports.
26. Every decoder span folds through its schedule-owned body ordinals. The
    unused complete-layout accumulator argument and source-identity receipt
    field are deleted, leaving one ownership relation rather than a second
    decoder-selected scatter.
27. The production-autoembedding basis relation advances to graph-stage
    projection v4, and the standalone initial/middle/final series advances to
    v7. Old source-selected-family evidence cannot enter the corrected series
    under an aliased schema.
28. The audio source assigns exactly one configured chirp rate to each window
    by its declared sample-identity/window-family/window-ordinal law, retains
    that rate as the explicit coefficient address, and performs one FFT for
    that window. Canonical synthesis applies the named inverse modulation and
    counts the window once. The same representative consequently has
    2,306,048 complete rows, a ninefold reduction with unchanged exact
    source-form reconstruction. Opus still ranks rows only after this complete
    source relation exists. Because chirp demodulation and the FFT are unitary,
    the aggregate per-window-family coefficient energy and population RMS are
    invariant to which configured chirp rate the window receives.
29. The task MSE constructs the literal support union from the compact
    source-authored `complete_row_positions` relation. Equal, nested, disjoint,
    and partially overlapping target/reconstruction supports therefore all use
    `A ∪ B`; the absent value side is zero-extended and reconstruction-only rows
    contribute value error. It never recreates or globally sorts the wide
    `(document, root, address...)` coordinate product.
30. Sparse-MoE router load is accumulated as exact int64 counts across every
    physical continuation call and the 640 independently sampled ragged
    documents in one optimizer batch, executed as two physical microbatches of
    320. The selected encoder and
    epsilon-ZTC encoder streams feed the same shared encoder-router population;
    decoder counts remain separate. The complete counts are installed in each
    layer before the sole optimizer step, whose fused epilogue applies the
    configured router-bias nudge exactly once. Activation
    recomputation can overwrite the dependency's scratch load buffer but cannot
    re-add to the outer accumulator, and evaluation mode does not accumulate.
31. Physical decoder spans no longer retain an AOT-compiled backward graph or
    a whole selected-latent encoder graph. Each decoder span requests only its
    selected encoder dependencies, treats those bounded latents as one detached
    differentiable leaf, backpropagates once through the decoder, and releases
    that graph. Each bounded encoder dependency is then recomputed and receives
    the corresponding leaf-cotangent slice immediately. This is the exact chain
    rule over the same summed objective; it does not retain all decoder spans,
    disable donated buffers, or introduce another loss. The canonical logical
    encoder sweep owns router accounting once; dependency replays do not add a
    second receipt. The document objective is still applied when a document has
    no decoder body span.
32. The header-once correction now applies before H-rank materialization, not
    only at transformer invocation. The first header-once source embedded every
    selected coefficient row before scheduling either stream, packed the same
    complete coefficient embedding into both the selected encoder sequence and
    censored epsilon-ZTC sequence, retained every owned continuation output,
    concatenated those outputs back into whole-document hidden tensors, and ran
    production autoembedding through another complete selected `N x H`
    product. The estimator separately normalized and QKV-projected its entire
    censored stream. The compliant composition keeps the current absolute-
    position, exact-present-row continuation schedule and places the earlier
    bounded gather/materialize/backward/fold mechanics underneath it. Literal
    and C-lane source relations remain document-owned; only the active causal
    dependency cone becomes H-rank. Epsilon-ZTC candidate/K/V subsets remap
    parent positions only inside their physical carrier. The separate
    autoembedding policy folds bounded `C -> H -> C` row spans without a header
    or trunk and without entering the backbone objective. No former cover
    packet, repeated header, repeated RVQ target, or cover-local rate/evaluator
    authority is restored.
33. Evaluation policy coverage and presentation selection are distinct literal
    relations. Every configured backbone policy receives the same MSE and
    channel-histogram-KL generalization reductions; standalone autoembedding
    receives those
    same report types through its own trunk-free run. Only explicitly selected
    policy coordinates publish full source-authored target/reconstruction/
    4x-difference artifacts for selected representative documents. The remote
    controller also admits a retention-only recovery
    operation bound to the original revision, invocation digest,
    configuration, command, machine identity, and producer manifest. It cannot
    launch or resume a workload; it exists so a corrected Mac-side receipt
    reduction can acknowledge already-produced immutable evidence without
    repeating accelerator work.
34. The standalone production-autoembedding policy reduces additive
    squared-error and live-scalar counts into the permitted MSE report. Its own
    bounded production spans backpropagate through only the production
    coefficient embedding/unembedding and release each H-rank carrier before
    folding compact sums. Ordinary backbone training performs none of this
    autoembedding backward or receipt work.
35. The standalone production-autoembedding contract no longer derives an
    evidence rate from a random training-policy step or derives source
    identities from training-population visit ordinals. Its imported config
    literally declares `epsilon = 1`, child-logit tail mass `0.1`, and the four
    representative source identities. Those are the coefficient rows passed
    through the one shared production embedding/unembedding pair at every
    checkpoint.
36. Presentation selects representative policy coordinates without expanding
    every evaluated coordinate into media. Motion and pulse echo publish
    time-native target/reconstruction/false-colour-difference videos, audio
    publishes target and reconstruction audio plus its time-indexed
    false-colour difference, and images remain images. Difference
    magnification is literally four. No flattened coefficient-row PNG or extra
    time-indexed metric family is published.
37. The training overview contains only documents/second, loss, and
    `d_loss/d_second`. MSE and channel-histogram-KL generalization belong to
    checkpoint evaluation reports, not additional training-telemetry panels.

The failed execution is retained rather than relabeled. Revision
`811eb2746e1771dcbcc6cc47a6254fd717c0cfba` produced the local receipt at
`figures/training_evidence/sit_joint_haar_audio_motion_pulse_chirplet_population_preconditioned_uniform_source_microbatches_20260828_10min/remote_execution/retention_receipt.json`.
Its `workload.log` records the 3.71 GiB allocation failure in the global union,
and its one telemetry row records the exact `2^24` count ceiling. Its model
checkpoint and unaffected loss values remain historical artifacts, but its
support-count telemetry is rejected evidence and is not imported into the next
series.

The next executed source state is retained separately rather than replacing
that evidence. Revision `013b75169a569e6106e29fdde57c519780a10ab3`
produced the local receipt at
`figures/training_evidence/sit_joint_haar_audio_motion_pulse_chirplet_population_preconditioned_uniform_source_microbatches_exact_nested_row_metrics_series02_20260828_10min/remote_execution/retention_receipt.json`.
Its three retained telemetry updates exercise all four sources and its first
audio document reports the corrected exact equality
`complete = reconstructed = matched = 20,754,432`, with zero missed or
invented rows. Training returned three checkpoints. Evaluation then stopped
before loading them because every optional standalone comparison reference
was absent and the preflight treated absence as a type error.

That second series is also rejected as model-quality evidence. It used the
centered-deviation normalization, its selected-row node namespace produced an
empty audio autoembedding intersection reported as `0.0`, one empty pulse
selection poisoned a finite aggregate to `null`, and the physical cover path
restarted the compact audio header 317 times. The retained checkpoints and
telemetry are diagnostic receipts for these source errors; none of their loss
values is a baseline for the corrected series.

Revision `b71c9a40295d4e77c84151e73af8603a12dcf673` produced the separately
retained series04 receipt at
`figures/training_evidence/sit_joint_haar_audio_motion_pulse_chirplet_header_once_autoembedding_series04_20260828_10min/remote_execution/retention_receipt.json`.
It reached the first bounded decoder-span backward but completed no optimizer
update and retained an empty telemetry relation. The terminal log records that
the compiled backward owned donated buffers while the trainer requested
`retain_graph=True`. This is execution-schedule evidence for correction 31,
not model-quality evidence.

Revision `636b6e53eb28b5bae8c39d247091406599244793` produced the separately
retained series05 telemetry and figure at
`figures/training_evidence/sit_joint_haar_audio_motion_pulse_chirplet_header_once_autoembedding_series05_20260828_10min/`.
It completed five optimizer updates and exercised every source, confirming the
decoder-cotangent correction, then failed during the sixth update when the
first sampled audio policy below one-quarter child-tail mass made all four
siblings simultaneously admissible. The failed update reached the complete
65,536-row physical carrier. Its log requested exactly
`3,099,590,656 = 3,026,944 * 512 * 2` bytes for one whole BF16 H-rank stream;
the terminal 128 MiB request is exactly one 65,536-row, top-k-two, H=512 routed
expert product. This is the materialization/lifetime regression corrected by
item 32, not evidence that the scientific coefficient document or sampled rate
must be reduced. The five telemetry rows are execution receipts only: the run
stopped before its middle/final checkpoints and checkpoint evaluation, so it
supplies no model-quality or joint-source acceptance result.

Revision `f146c0aae55b4a98208d0fc54530e07a344b7ae4` then produced series06 from
`configs/sit_joint_haar_audio_motion_pulse_chirplet_bounded_h_rank_series06_20260828_10min.json`
under invocation digest
`3c26622bf3ac40e4d63af11309896a31b0abbe04da7bc52375e860a0622afdae` on
`ws-1`, machine identity `952aa2e958234bd3a78272e7a5a03fcc`. The retained
facts are seven optimizer updates, 28 independently sampled ragged documents,
and `initial.pt`, `middle.pt`, and `final.pt`. The final telemetry record has
`training_seconds = 876.4341954449774`; its cumulative source counts are eight
Haar, five audio, nine motion, and six pulse-echo documents. This is direct
evidence that the bounded H-rank execution correction completed training and
exercised every source. It is not evidence of joint-source model-quality
acceptance because the required initial/middle/final evaluation did not
complete.

The evaluator was intentionally stopped after training, during the initial
checkpoint, rather than allowed to materialize a configuration-induced
artifact explosion. Static enumeration of that presentation relation found
108 source files per checkpoint: the four publishers emitted
`6 + 4 + 4 + 4 = 18` files per representative bundle, three presentation
coordinates were selected, and both the model output and production-
autoembedding output repeated those bundles. Across initial, middle, and final
that was 324 source files and 356 files after aggregate reports and receipts.
This was the same class of output the user had already rejected at lines 15657,
36744, and 39708 above. It was not permissible to spend the rest of evaluation
constructing that tree merely because the configuration described it.

The Mac-side retention receipt at
`figures/training_evidence/sit_joint_haar_audio_motion_pulse_chirplet_bounded_h_rank_series06_20260828_10min/remote_execution/retention_receipt.json`
therefore records `status = failed_evidence_retained`, producer return code
143, and 69 retained artifacts. The sibling `evaluation_series.json` records
`status = incomplete`. Return code 143 records the deliberate SIGTERM of the
evaluator; it does not relabel the completed seven-update training phase as a
training crash. Conversely, the three checkpoints and partial initial
evaluation may not be relabeled as a completed experiment. A new compact
evaluation mapping must reuse those immutable checkpoints and publish selected
representative evidence without repeating the optimizer run.

Series06 also exposes a missing statistical operand. Its sampled audio
documents reported selected-production-autoembedding normalized coefficient
MSEs of `193.496994`, `234.716263`, `125.759377`, `20.391874`, and `6.349295`
on updates 1, 3, 4, 6, and 7 while their matched selected-row populations were
respectively 1,300, 2,688, 11,292, 25,345, and 387,930. Those numbers are
retained measurements, but the telemetry omitted normalized target energy and
normalized reconstruction energy. Because both the sampled document/policy
and selected population changed, the MSE sequence alone cannot distinguish
improved transport from a changed signal-energy population, gain error, or
output collapse. It therefore supports no descent or autoembedding-quality
claim. That diagnosis explains why those historical telemetry rows are not a
baseline. It does not authorize restoring RMS, energy-ratio, or transport-
density panels: current standalone autoembedding reports loss,
`d_loss/d_second`, documents/second, MSE, channel-histogram-KL
generalization, and the permitted source-form outputs on fixed evaluation
identities.

## Recovered coefficient-projection and optimizer history

The transcript and source history settle two questions that the series06
diagnostic left open.  The coefficient maps are ordinary, independently
learned, H-rank linear projections.  Their inability to move in series06 was
an optimizer/data-type failure; it is not authority to replace them with a
tied transpose, pseudoinverse, identity map, or orthogonal coordinate system.

The user-authored projection boundary is explicit:

- on 2026-08-21 the user rejected the invented cellwise feature/sum-pooling
  path and restated embedding as multiplying coefficient features by an
  embedding matrix (Claude transcript JSONL line 5188, timestamp
  `2026-08-21T23:10:33.532Z`);
- on 2026-08-24 the user identified EDM normalization, serialization order,
  and Morton coding as the unusual mechanisms while describing coefficient
  projection itself as standard (Codex transcript JSONL line 20093, timestamp
  `2026-08-24T00:08:34.294Z`);
- the same review rejected the channel binder and required every coefficient
  row to meet the model at H rank (Codex line 20049, timestamp
  `2026-08-24T00:01:40.901Z`), and later required the shared production
  embedding, unembedding, and autoencoder rather than a probe-local substitute
  (Codex line 22455, timestamp `2026-08-24T22:00:42.745Z`);
- the only retained two-family distinction is the graph-derived coarsest row
  versus every other refinement row (Codex line 39976, timestamp
  `2026-08-27T00:29:27.149Z`); and
- the 2:4 constraint on the embedding and unembedding matrices had already
  been exercised and was explicitly called out when it disappeared from a
  later path (Claude line 5008, timestamp `2026-08-21T21:33:47.548Z`).

There is no user-authored coefficient-context authority for identity
initialization, tied-adjoint decoding, a pseudoinverse, or orthogonal
initialization.  The positive transcript evidence points in the opposite
direction.  Before training, the user expected the production
embed/unembed result to be covarying nonsense that need not resemble the
input (Claude line 552, timestamp `2026-08-20T21:48:01.921Z`), expected strong
random-init colour artifacts (Claude line 5822, timestamp
`2026-08-22T02:01:01.672Z`), and accepted the observed production projection
banks being strongly contractive at initialization (Claude line 6167,
timestamp `2026-08-22T22:11:39.998Z`).  Consequently an identity-initialized
pair would be a new architecture intervention, not a recovery of the endorsed
implementation.

The rapid-fit history instead establishes an execution requirement.  The user
required an RVQ repeated-data fit inside two minutes and treated failure to
overfit the k-tree measure in that interval as a causal/training
implementation error (Claude lines 2854 and 2862, timestamps
`2026-08-21T07:55:12.004Z` and `2026-08-21T07:56:11.135Z`).  The later literal
reimplementation direction says the same thing: RVQ should fit its training
data almost immediately, and failure indicates an incorrect or invented RVQ
path (Codex line 36767, timestamp `2026-08-26T21:29:07.975Z`).  An earlier
assistant report retained in the same transcript measured the ordinary
production coefficient pair improving held-out coefficient MSE from
`0.288901` to `0.001598` in 120 seconds (Codex line 21548).  That last report
is corroborating execution history, not user-authored initialization
authority.

The historical source supplies the missing numerical mechanism.  The
pre-task-basis production trainer at Git object
`1fc1fc11d100eb141cd5e61e2a8c1c1462ac3f86` constructed
`FP32MasterAdamW` over stable FP32 buffers owned by
`OverlappedGradientAccumulator`; an earlier implementation at Git object
`871e42c2` explicitly cloned FP32 master parameters, accumulated FP32
gradients, stepped the masters once per accumulation window, and published
the result to the BF16 model.  These object identifiers locate source content;
their commit messages are not semantic evidence.  The pinned
`de_fault_transformer` dependency retains that same contract and additionally
publishes configured scalar-2:4 projection epilogues.

The task-basis trainer departed from that established execution path when it
first appeared: it constructed ordinary `torch.optim.AdamW` directly over the
public BF16 parameters.  Series06 proves the consequence rather than merely
suggesting it:

- all 212 optimizer entries reached step seven and the projection moments were
  nonzero, so gradients were not absent;
- 206 of the 212 moment tensors were themselves BF16;
- every configured coefficient projection remained dense, with zero exact
  2:4 groups out of 65,536 per matrix, proving that the configured publication
  epilogue never ran; and
- from initial to final, only 269, 474, 266, and 485 elements changed in the
  four 512-by-512 coefficient projection matrices.  More than 99.8 percent of
  every matrix remained bit-identical despite nonzero moments.

At the observed weight magnitudes, median BF16 half-ULP was approximately
`6.1035e-5`.  The retained learning rates were only `1.70e-5` through
`2.1878e-5`, so the masterless updates repeatedly rounded back to their old
public values.  Those rates were also an accidental consequence of applying a
1,050-update schedule to a finite wallclock run that completed seven updates:
the run never left the first 0.67 percent of its nominal schedule.  A ten-minute
training contract therefore needs a wallclock-coordinate schedule; update
count is an observed result of ragged document cost, not its time coordinate.

The binding correction is narrow.  Preserve the independent standard H-rank
projection/unprojection algebra, the graph-derived two-family scatter, the
fixed population `c_in`/`c_out` relation, the current residual hard-selection
RVQs, and uniform ragged document accumulation.  Restore stable FP32 gradient
storage and FP32 masters, publish through the configured projection optimizer
epilogues, clip those FP32 gradients once at the logical update boundary, and
evaluate the one-cycle rate at elapsed-wallclock fraction.  Do not use a
larger learning rate to jump BF16 ULPs and do not introduce a new coefficient
transform under the name of historical recovery.

## 2026-09-02 coefficient-autoembedding execution RCA

> "why is the 'current implementation 6 orders of magnitude slower than the
> august 23 path? answer this by fixing this by identifying the relevant soruce
> code in the commit history and using it verbatim and refactored where
> refactoring is necessary."
>
> — User, 2026-09-02, current session

The rapid-fit implementation is located by Git objects `ed729f46`,
`c6cb50c4`, and `b7b20b50`. Its reusable numerical construction is a
rectangular coefficient-row embedding from the live scalar lanes to H,
followed by a rectangular unembedding from H to the live scalar lanes. One
physical batch contributes one backward call. Its obsolete source carrier,
fixed coefficient-width configuration, old renderer, and old evaluation
surface are not restored.

The task-basis rewrite at `765e3750` changed the production coefficient maps
to H-by-H affines and right-zero-extended every coefficient row to H. That is
the correct shared full-model boundary, but the later standalone-autoembedding
trainer also executed both H-by-H maps over every selected row even though no
transformer state consumed the hidden carrier. It then partitioned each
320-document physical microbatch into 65,536-row spans and called backward for
every span. The retained three-source run consequently made about forty
backward calls per 640-document optimizer update and completed only three
updates in 810.461 seconds.

For the explicitly selected Torch-BF16 coefficient backend, the pinned
`ConfiguredProjection` implementation is exactly one `F.linear` owned by its
public `weight` and `bias`. The standalone policy now composes the live input
columns and live output rows of those same four production parameters:

```text
A_C = W_out[:C, :] W_in[:, :C]
b_C = W_out[:C, :] b_in + b_out[:C]
y_C = A_C x_C + b_C
```

This is the August 23 rectangular execution algebra refactored onto the current
shared H-rank parameter ownership. It allocates neither an N-by-H coefficient
carrier nor a second projection bank, and one ragged physical microbatch again
contributes one backward call. Input-quantizing projection backends are not
affine maps and are therefore rejected by the standalone binding instead of
being approximated or routed through a fallback. Coefficient projection biases
start at zero, as in the recovered implementation, while both independently
learned weight matrices retain their configured random initialization.

The same correction wave removes repeated per-document explicit-Haar ancestor
closure, constructs its exact packed ancestor relation in one ragged tensor
reduction, removes redundant race sorts whose key is already uniquely
subsumed by complete row position, and keeps task-coordinate reporting outside
the differentiable normalized-loss graph. These are execution changes only;
the selected coefficient relation, ancestor closure, source-authored complete
row alignment, population `c_in`/`c_out`, and per-document objective remain
unchanged.

> "\" Step 1 completed in 109.2 seconds: 5.86 documents/s.\" this is still
> literally 1000x slower than it should be. so loko deeper into the code and
> figure out what else you did that's pathological in the most recent week of
> refactoring and debloating"
>
> — User, 2026-09-02, current session

The 109-second update falsified the claim that compact affine replay was the
whole regression. Revision `856cb2f3` reached a 94.6-GiB allocator high-water
and attempted one additional 5.57-GB allocation. The affine path contains only
selected N-by-C activations with C at most three; it cannot own that shape.

The source was the September 2 coefficient-preparation rewrite. TinyStories
ignored `BoundedTaskBasisLayoutPreparation`, expanded every glyph coverage
occurrence across channel, Haar event, row cell, and column cell, sorted a wide
complete address relation, built its transitive graph, and only then applied
the 4,096-row PDF/budget. The bounded raster path had a second inversion: its
uniform compact race produced up to budget-plus-one arrivals independently in
every dyadic block, so a representative 802-by-1912 image allocated 181,768
proposal slots to retain approximately 4,096 rows. The historical counted
sparse text producer at `b7b20b50` and `59fce01b` measured about 9,000 text
documents per second; its counted emission and bounded scratch discipline are
the recovered implementation evidence, while its obsolete carrier, packed
channel/orientation rows, modality dispatch, and preselection value read are
not restored.

TinyStories now declares the same implicit complete Haar tensor as every other
Haar source. Uniform selection occurs from that compact geometry before corpus
record acquisition, scene authoring, glyph alpha reads, or coefficient value
evaluation. Selected values are evaluated by linearity from half-open sparse
native-cell rectangles and the existing exact odd-tail Haar rectangle
functional. Counted accelerator emission reduces overlapping glyph coverage
into native cells with channels as value lanes, then a second parallel
count/emit pass retains only rectangle incidences that binary-match an
already-selected row. No text-owned coefficient catalog, graph, persistent
incidence relation, Python shard loop, or dense raster exists.

For a uniform PDF, equal-rate exponential race order is a permutation. The
compact selector therefore maps only each document's first `E + 1` counters
through a keyed arbitrary-domain swap-or-not permutation and un-ranks those
positions into compact blocks. Storage is proportional to the required prefix,
not dyadic-block-count times budget. Each swap-or-not round and their
composition are exact bijections; "uniform" retains the repository's finite
counter-random replay meaning rather than claiming an information-theoretic
uniform draw from all N-factorial permutations, which finite fixed-width bits
cannot supply for arbitrary N. Nonuniform PDFs continue through the weighted
block race until its stage-coalesced replacement is implemented.

Packet composition also attaches enriched layout columns to the already
packed selected row relation instead of independently packing the same eight
row columns a second time.

## 2026-09-02 named algorithmic-error inventory before intervention

> "there are multiple algorithmic errors. identify, name, and document all of
> them before intervening upon any of them."
>
> — User, 2026-09-02, current session

This section freezes the source-and-history audit at committed revision
`46337597`.  That revision has not been executed: its new packed Haar analyzer
is source-addressed but unverified.  No implementation intervention described
below is authorized to precede this inventory's commit.  If a later source
inspection discovers another algorithmic error while correcting one of these,
the new error is added to this ledger before its implementation is changed.

The word *error* here means that the implementation computes the intended
relation through an asymptotically larger relation, repeats immutable planning
as dynamic tensor work, serializes independent documents/generators, creates a
host synchronization to discover a size or fact already owned by the plan, or
duplicates an algebra under a source-specific name.  A merely small kernel,
an irreducible external-record loop, and source-authored terminal rendering are
not promoted into algorithmic defects without that evidence.

### Measurement frame and corrections

The retained r15 profile completed two updates with 190,889 ordinary kernel
launches, 7,736 stream synchronizations, and 15,619 asynchronous copies: about
95,445 launches and 3,868 synchronizations per update.  The retained r18
profile completed three updates with 29,998 launches, 2,558 synchronizations,
and 2,739 asynchronous copies: about 9,999 launches, 853 synchronizations, and
913 copies per update.  Stream synchronization consumed 13.116 seconds, or
86.1 percent of its CUDA API time.  The selected text-Haar native-cell kernel
alone consumed 7.187 seconds over seven calls, 81.6 percent of measured GPU
kernel time.  The intervening commits therefore removed about 89.5 percent of
launches and 78 percent of synchronizations, but did not remove the dominant
text algorithm or the remaining preparation barriers.

Two comparison errors are also named so they are not reused as explanations:

1. **MEASURE-01 — update-count denominator conflation.**  The August 23
   `ed729f46` diagnostic used physical microbatches of four documents.  Its
   reported 2,059 updates in 120 seconds is about 68.6 documents/second, not
   thousands of 640-document updates per second.  Its value is proof of the
   direct rectangular coefficient algebra and of staging preparation once.
   It is not a like-for-like document-throughput baseline.
2. **MEASURE-02 — diagnostic telemetry treated as production cadence.**  The
   r13--r18 profiles publish telemetry every update; the production default is
   every sixteen updates.  The profiles identify mechanisms and relative
   costs, not an exact production rate.  This qualification does not erase the
   real regression: the last retained 320/640-document reference at
   `9402b989` reports 1,695.521867 documents/second, while the latest executed
   r17 predecessor aggregated about 79.1 documents/second.

### Present shared preparation, selection, and ordering errors

1. **LAYOUT-01 — dynamic reconstruction of immutable compact-Haar geometry.**
   `compile_compact_haar_task_basis_layout` rebuilds document planes and
   63-bit block chunks for every source group in both covers.  It applies
   separate dynamic boolean compactions to seven plane columns and three block
   columns.  The ordinary three-Haar-source update therefore compiles the same
   schedule class six times, paying `O(DL + 63P)` work, allocations, and about
   ten shape-discovery barriers per compile.  Source-invariant orientation,
   level, and chunk patterns belong to retained configuration realization;
   only document-dependent extents belong to the microbatch.
2. **LAYOUT-02 — duplicate selected-layout products and dead authority.**
   `CompactHaarTaskBasisSelection` and integration-owned
   `_TaskBasisLayoutSelection` carry the identical pair of rows and complete
   positions, yet the integration layer unloads and repacks one into the
   other.  `PackedCompactHaarTaskBasisLayout.descriptor_width` is unread and
   `_compact_haar_complete_row_positions` has no callers.  These products make
   two apparent owners for one relation.
3. **PDF-01 — draw-time revalidation of construction-owned facts.**
   `_compact_coefficient_race_operands` recomputes owner IDs, contiguity,
   power-of-two, exact-limit, positivity, and finiteness predicates on every
   draw.  `torch.equal` and explicit device-to-host booleans turn immutable
   layout/PDF facts into synchronization points.  The uniform path separately
   revalidates equality, and its prefix allocator reads the terminal GPU
   offset back to the host.
4. **PDF-02 — bucketed and triply sorted nonuniform race realization.**
   `_ragged_equal_length_bucket_cumsum` enumerates distinct slot lengths on
   the host and performs a nonzero/cumsum/index-copy sequence for each length.
   `compact_coefficient_row_race_prefix` then performs three stable full-row
   sorts followed by dynamic compaction.  The algebraic PDF is valid, but the
   realization is `O(K log K + sum(bucket work))` and serial in the number of
   distinct lengths.
5. **PDF-03 — block-constant compact PDF mistaken for the complete PDF
   contract.**  `_selected_only_layout_preparation` admits only uniform and
   fine-to-coarse block PDFs.  Epsilon-ZTC and any arbitrary PDF over complete
   rows fall back to complete layout construction and value folding before
   selection.  The public PDF-plus-budget relation is therefore semantically
   single, while its bounded pre-read implementation is not producer-complete.
   A complete-row PDF must be addressable against an implicit layout without
   requiring the values it will decide whether to read.

   Here “pre-read” means before coefficient-value acquisition, not sublinear
   inspection of an arbitrary probability tensor. Exact weighted-without-
   replacement sampling from an opaque dense `N`-row PDF necessarily consumes
   its `N` masses. A structured producer may instead publish an indexed or
   factorized sampler whose induced mass relation covers the same complete row
   domain. These are two physical representations of the same PDF operand;
   they are not different selectors or permission to restrict arbitrary PDFs
   to the currently admitted block-constant families.
6. **BUDGET-01 — full hash-capacity budget compaction.**
   `select_activation_rank_node_budget` dynamically compacts several table
   columns and rereads the terminal race offset.  It processes table capacity
   rather than the occupied activation relation.  The scalar-budget longest-
   causal-prefix algebra is correct; its storage reduction is not count-owned.
7. **CLOSURE-01 — raw-contribution-sized ancestor table followed by empty-slot
   lowering.**  Compact closure host-synchronizes raw ancestor contribution
   counts and mandatory terminals, allocates and clears fresh power-of-two hash
   tables, then applies search, address, stage, and budget operations to every
   table slot before filtering empties.  Capacity is 2--4 times the raw
   contribution upper bound, and overlapping ancestors can make it far more
   than four times the unique closure.  The measured insertion kernel is
   inexpensive; downstream capacity-wide eager work is the defect.
8. **ORDER-01 — host-sized 63-bit causal-key packing.**
   `_compact_haar_causal_radix_key` launches four maxima, copies them to the
   host, packs a single int64 key, and invokes a full CUB sort.  It fails when
   otherwise valid lexicographic fields require more than 63 bits.  The
   generalized Morton rank itself is no longer the eager bottleneck; causal
   order must remain a tuple/radix relation without a host-derived word-size
   ceiling.
9. **PLAN-01 — selection and source planning repeated per cover.**
   `_compile_haar_task_basis_source_layout` does not use the retained layout
   template authority for compact layouts.  Every cover repeats layout,
   policy, and source-plan work.  Document realization can vary; immutable
   source schedules and policy validation cannot.
10. **PRECOND-01 — population programs interpreted and validated per group.**
    `_bind_scale_covariant_coefficient_preconditioning` scans rows once per
    configured class, evaluates its polynomial, and synchronously revalidates
    domain and factor predicates.  `_direct_configured_population_positions`
    scans all rows once per population entry and validates the match count;
    `_pack_coefficient_population_sigma` recreates tiny tensors.  These are
    finite configuration programs and should compile once to indexed algebra,
    while retaining the exact row foreign key and declared population law.
11. **PACKET-01 — group-fragmented packet construction.**
    `allocate_basis_autoembedding_packet` issues separate small operations per
    source group for IDs, population positions, and offsets. Packet storage is
    now bounded, but one packed relation is still assembled as `O(G)` launch
    families. The minimal `TaskBasisLayoutSelection` deliberately does not
    carry a projection-family column: the shared packet boundary is the one
    owner that projects refinement stage to affine family. That single packed
    `O(N)` projection is not a duplicate selection operation and must not be
    "optimized" by restoring the superseded enriched selection schema.
12. **CHUNK-01 — whole-selection rescans for each oversized acquisition
    chunk.**  The cold oversized path applies `nonzero` over every selected row
    and reindexes every layout column for every chunk.  Document offsets admit
    direct spans; the current form is `O(number_of_chunks * N)`.

### Present Haar and source-acquisition errors

13. **TEXT-01 — serial selected-Haar event evaluation.**
    `_accumulate_selected_text_native_cells_kernel` loops every reduced native
    cell and value lane over `1 + 3L` Haar events.
    `accumulate_selected_haar_rectangle_event_tl` then loops candidate basis
    cells and performs a lexicographic binary search through selected keys for
    every candidate, with nested device loops and atomics.  Its cost is
    `Theta(native cells * lanes * levels * candidates * log(selected rows))`.
    Exact-dyadic text cells still execute the general odd-tail interval
    recurrence.  At 1.027 seconds per call and 81.6 percent of r18 GPU time,
    this is the measured dominant live error.  Launch fusion in `c90d3e13`
    fused the enclosure but not the algorithm.
14. **TEXT-02 — selected identity is sorted and uniqued a second time.**
    `materialize_requested_text_haar_values` constructs five-column keys and
    applies `torch.unique(dim=0)` even though selected compact rows already
    have unique scalar identities and causal order.  Membership should consume
    that identity, not invent another wide comparison relation.
15. **TEXT-03 — per-group scene workspace allocation and redundant transport.**
    TinyStories allocates dozens of CUDA workspace tensors per source group,
    obtains two output sizes through device-to-host reads, transfers record,
    identity, scene, query, depth, and background relations in separate
    directions, and reads the authored integer terminal offset to allocate the
    scene.  The counted arena is bounded, but it is not run-owned or filled
    through one packed transport.
16. **ACTIVE-01 — rediscovery of documents guaranteed active by roots.**
    TinyStories, Dragon, and raster acquisition unique/sort selected document
    IDs and copy them to the CPU on the normal full-group path.  Mandatory
    stage-zero rows already prove every planned document active.  Discovery is
    needed only after an oversized chunk projection, not for ordinary groups.
17. **RASTER-01 — duplicate raster document projection and fresh staging.**
    Integration copies selected raster document IDs to the CPU, and the raster
    materializer independently copies the same IDs again.  Shapes/counts and
    later schedule geometry cross back to the device.  A fresh pinned raster
    staging allocation is also made for every group.  The former per-document
    pageable transfers are fixed; this duplicate normal-path projection is
    not.
18. **HAAR-ANALYSIS-01 — acquisition-owned schedule and pyramid lifetime.**
    The new `packed_haar_analysis_schedule` rebuilds an `O(DL)` CPU schedule,
    transfers its tensors, and allocates an approximately one-third-source-size
    pyramid for every Dragon/raster call or chunk.  Statistics would build the
    same pyramid again.  Schedule ownership belongs to the plan and the
    pyramid should be consumed by all selected/statistical projections in its
    lifetime.
19. **HAAR-ALGEBRA-01 — duplicated odd-tail child law inside the new analyzer.**
    `_packed_haar_low_low_kernel` and `_selected_packed_haar_values_kernel`
    independently encode child-presence weights and signs.  Even if their
    present formulas agree, this is two authorities for the same boundary law.
20. **HAAR-SUPPORT-01 — live singleton inverse-support incidence expansion.**
    `requested_haar_raster_support`, `_requested_haar_axis_weights`, and
    `requested_haar_point_weights` expand selected coefficients over raster
    support, perform unique/repeat operations, read a maximum depth to the
    host, and loop levels.  Their worst cost is `Theta(K * raster area)`.
    They survive solely under Haar synthesis and must disappear with the
    incidence consumer, not become an alternate analyzer.
21. **HAAR-SYNTH-01 — per-document, per-band scatter synthesis.**
    `haar_source_form.py` reads shape scalars on the host, loops documents and
    `1 + 3L` bands, applies `nonzero`, expands every coefficient's pixel
    support, and scatter-adds.  Its work is `Theta(sum selected support area *
    lanes)` with at least document-plus-band-many dynamic synchronization
    points.  One packed inverse pyramid is the shared inverse algebra.
22. **HAAR-STATS-01 — full transform recomputation for statistics.**
    `haar_population_band_statistics` independently rebuilds the complete
    approximation pyramid and then creates owner vectors, float64 copies, and
    per-level reductions.  It currently has no external caller; if restored,
    it must consume a retained transform rather than create a second analyzer.
23. **HAAR-COMPLETE-01 — singleton split-and-repack complete lowering.**
    `compile_haar_task_basis_layout` copies shapes, levels, and widths to the
    host, compiles one explicit singleton layout per document, and repacks the
    results.  Compact uniform/fine-to-coarse training avoids it, but
    epsilon-ZTC and complete-frontier consumers reenter `O(all complete rows)`
    lowering because of PDF-03.
24. **DRAGON-01 — acquisition-time plan reconstruction.**
    Dragon unique/sorts request documents, copies them to the host, rebuilds
    active tuples, shapes, levels, and the Haar schedule per chunk, and redraws
    and retransfers document parameters rather than retaining the planned
    parameters.
25. **DRAGON-02 — eager coordinate chain before the renderer.**
    `sample_dragon_packed_raster_positions` chunks points in Python and issues
    many ordinal-to-row/column/XY tensor operations before each Triton render.
    Ordinal/document-to-coordinate mapping belongs in the packed renderer.
26. **DRAGON-03 — GPU terminal offset used to size a known dense field.**
    `materialize_dragon_evaluation_sampled_fields` reads
    `raster_offsets[-1]` back to Python to allocate an ordinal range although
    the plan's Python shapes already determine the total.
27. **PDF-04 — nonuniform compact selection references a vanished local.**
    `compact_coefficient_row_race_prefix` passes an undefined
    `document_count` to both retained-document `bincount` calls.  The name is
    local to `_compact_coefficient_race_operands` and is not returned, so the
    fine-to-coarse compact path raises `NameError` after its three stable
    sorts instead of producing a selection.  The document cardinality is
    already immutable shape metadata on `blocks.document_offsets`; it must be
    read there without a tensor reduction or host synchronization.
28. **HAAR-SYNTH-02 — vector-masked load from a scalar inverse-layer
    origin.**  The first pushed execution of the packed inverse at revision
    `cde9750a` completed one training update and reached checkpoint synthesis,
    where Triton rejected `_unfold_packed_haar_layer_kernel`.  Its parent layer
    step is one scalar shared by the launch, so
    `layer_value_offsets + parent_step` is a scalar pointer; supplying the
    per-output-row `live_rows & refined` block mask is ill-typed.  The origin
    must be loaded once without a block mask and broadcast into the parent
    arena row calculation.  This is a confirmed compile error, not numerical
    or performance evidence for the inverse.

### Present finite-product chirplet errors

27. **CHIRP-PLAN-01 — complete coefficient lowering before a bounded budget.**
    `_analysis_blocks_and_roots`, `_axis_geometry`, and
    `compile_finite_product_task_basis_document_plan` enumerate every document,
    block, root, frequency, emitted pyramid node, address, and topology before
    the 4,096-row selection.  `compile_finite_product_chirplet_structure`
    additionally loops documents and roots, reads device scalars, and repeats
    coordinates over all frequencies.  Complexity and storage are
    `Theta(number of complete coefficient rows * rank)`.  Unlike bounded Haar,
    audio, motion, and pulse always enter this path.  This is the central
    four-source acceptance error.
28. **CHIRP-REQUEST-01 — host-serialized request lowering.**
    `compile_finite_product_task_basis_value_request` and
    `compile_finite_product_chirplet_requested_values` unique/sort, copy
    document/generator sets to the host, and build nested Python relations.
    Acquisition projection removed full-group value reads but not the dynamic
    document/generator planner.
29. **CHIRP-SUPPORT-01 — inverse-butterfly incidence expansion.**
    `_requested_emission_root_relation` and
    `compile_finite_product_pyramid_requested_values` enumerate emissions,
    remaining stages, axes, detail branches, and approximation coordinates,
    then unique/sort/scatter the resulting relation.  Worst relation size grows
    as `Theta(K * 2^(refined axes/depth))`.  This is the finite-product analogue
    of the deleted Haar support-incidence analyzer; it must become a packed
    approximation pyramid plus selected-row functional.
30. **CHIRP-BLOCK-01 — dense candidate-coordinate block restoration.**
    `finite_product_requested_source_block_relation` materializes
    `unique blocks * block volume * rank` coordinate candidates, filters and
    uniques them.  `restore_finite_product_requested_source_blocks` then loops
    documents, reads device counts, and allocates dense zero-padded blocks.
    Boundary masks belong in one packed block kernel; the candidate relation
    should not exist.
31. **CHIRP-ANALYSIS-01 — per-document/per-generator FFT and pyramid replay.**
    `analyze_selected_finite_product_chirplets` loops host-copied document and
    generator IDs, analyzes separately, searches roots, and applies a separate
    reduction.  Independent heterogeneous blocks/windows must share a packed
    transform and selected-pyramid evaluation.
32. **CHIRP-VALUE-01 — post-analysis scalar-sized regrouping.**
    `materialize_requested_finite_product_task_basis_values` reads maximum
    scalar capacity to Python and pads/copies grouped outputs after analysis,
    although requested-row layout already owns packed destinations.
33. **CHIRP-SYNTH-01 — per-document/per-root dense inverse reconstruction.**
    Finite-product synthesis loops documents and roots, applies `nonzero`,
    recompiles pyramids, creates dense root coefficient tensors, inverse-
    transforms them, and slices with GPU extents converted to Python.  It
    duplicates analysis planning and costs the complete padded source plus
    root-many dense grids during checkpoint evaluation.
34. **AUDIO-PLAN-01 — microbatch reconstruction of complete window authority.**
    `plan_audio_chirplet_source`,
    `compile_audio_chirplet_window_analysis_authority`, and
    `compile_audio_chirplet_window_pyramid_structure` nest document, family,
    generator, emission, window, and epoch loops, read GPU offsets, create many
    small tensors, and repeatedly compile identical pyramid templates.
35. **AUDIO-ANALYSIS-01 — generator-serialized window requests and spectra.**
    `compile_audio_chirplet_pcm_request` constructs an inverse-support relation
    per generator, and `materialize_audio_chirplet_requested_generator_rows`
    reconstructs/demodulates windows and launches FFTs separately per
    generator.  Requested windows/families admit one packed transform.
36. **AUDIO-SYNTH-01 — source-specialized duplicate finite-product inverse.**
    `audio_chirplet_synthesis.py` repeats document/window selection, pyramid
    compilation, dense coefficient slots, and generator inverse transforms.
    Audio overlap-add is a legitimate terminal source operation; pyramid and
    block inversion are not audio-specific and must use the shared inverse.
37. **DONOR-01 — repeated linear catalog and manifest joins.**
    `audio_opus_donor.py` scans the duration catalog once per document and the
    full manifest once per bitrate and document, for
    `Theta(D * catalog + bitrates * D * manifest)` CPU work.  The immutable
    donor artifact must own indexed joins once.
38. **MOTION-01 — per-document dispatch plus full-depth support expansion.**
    Motion acquisition copies active documents to the host and calls the
    source once per document.  `_motion_clean_field_positions` uniques
    bilinear supports, then repeats every support across the full volume depth,
    producing `Theta(requested support * depth)` intermediates rather than a
    packed document-aware renderer/reduction.
39. **PULSE-01 — full-volume rendering hidden behind sparse acquisition.**
    `_scan_pulse_coordinates` renders the full `D x H x W` scene for every
    unique pulse, constructs receiver-element-by-all-voxel distance and
    propagation matrices, then applies requested-coordinate waveform halos.
    Its cost is
    `Theta(pulses * voxel count * channels + elements * voxel count +
    requested coordinates * waveform length)`, directly contradicting sparse
    selected-coordinate acquisition.  Pulse acquisition also copies active
    documents to the host and dispatches per document.

### Unexecuted revision risks, not yet claimed as confirmed errors

Revision `46337597` replaces the former raster/Dragon analyzer with
`_packed_haar_low_low_kernel`, `_selected_packed_haar_values_kernel`, and a
packed approximation pyramid.  Static inspection finds its origins, band
mapping, roots, and odd-tail masks internally consistent, but there is no JIT,
behavioral, gradient, or performance evidence at this revision.  The audit
therefore records these risks without converting them into findings:

- vector fixed-step owner search, two-dimensional accumulator tiles, masked
  sentinel-arena loads, and variable document-count specialization may fail to
  compile or may compile pathologically;
- the empty logical arena allocates one uninitialized sentinel row and depends
  entirely on correct masks;
- accumulation is hard-coded to float32 and supplies no differentiable source
  transform, presently acceptable only because targets are source constants;
- fused multiply-add/reassociation can change final bits relative to the four
  sequential eager `index_add` passes;
- the schedule constructor will silently synchronize/copy if a future caller
  supplies CUDA shape/level operands, although current callers supply CPU
  operands.

These risks must be resolved by authorized end-to-end metric evidence after
the inventory commit, not by describing the revision as already validated.

### Removed algorithmic errors retained as causal history

The following errors were already removed before the current inventory.  They
remain named so they cannot be accidentally restored or confused with live
causes:

- **REMOVED-01:** complete dense Haar enumeration and value acquisition before
  a bounded uniform/fine-to-coarse budget (`326cc515`, `9b45510f`,
  `44a4c3e6`, `85956c9f`).
- **REMOVED-02:** replanning, PDF selection, budget closure, preconditioning,
  and allocation once per acquisition shard rather than once per source group
  (`0188999f`).
- **REMOVED-03:** explicit ancestor expansion plus sort/unique and repeated
  stable row ordering, replaced by bounded activation closure (`67db7fe1`).
- **REMOVED-04:** shape/stage loops around event-wise Morton scheduling,
  replaced by the shared heterogeneous dyadic rank (`39834f44`).
- **REMOVED-05:** full-group selection relowering before value acquisition;
  selected rows now remain one immutable product (`0b998dd7`).
- **REMOVED-06:** repeated compact maximum-depth and allocation-capacity host
  reads (`78cc830c`).
- **REMOVED-07:** acquisition of documents with no requested rows
  (`21867fb2`).
- **REMOVED-08:** dense text rasterization, unbounded text-incidence products,
  and Python-sharded text Haar evaluation (the counted native-cell path).
- **REMOVED-09:** Dragon-only Haar support-incidence analysis (`254c9f6b`).
- **REMOVED-10:** per-document pageable raster transfers (`c3a00676`).
- **REMOVED-11:** standalone `N x H` carriers, two H-by-H transforms per row,
  and roughly forty backwards per optimizer update (`856cb2f3`).
- **REMOVED-12:** duplicate coefficient packets, duplicate normalized-loss
  masks, and task metrics retained in the differentiable graph (`d27580f1`,
  `df2492dc`, `7469f5ae`).
- **REMOVED-13:** BF16 masterless parameter updates and per-parameter unfused
  optimizer publication (`d881602a` and its preceding FP32-master recovery).
- **REMOVED-14:** acquisition-time scans of every finite-product generator or
  document after selection (`7092a357`, `21867fb2`).  Complete preselection
  planning and per-request generator serialization remain live as
  CHIRP-PLAN-01 and CHIRP-REQUEST-01.

### Explicit non-errors and responsibility boundaries

External record enumeration in `pack_audio_clips` and
`read_tinystories_record_batch` describes distinct byte ranges and culminates
in one packed multi-range read; it is not coefficient-path specialization.
TinyStories record decoding and hashing remain source-owned CPU work whose
cost is proportional to documents and bytes; it is not presently isolated as
the dominant algorithm.  Recomputing population sigma lookup after backward
is intentional lifetime control, not duplicated differentiable work.
Document-local terminal presentations and metric reductions are secondary
evaluation latency; their coefficient synthesis dependencies are already
named above, while source-authored rendering itself is not a model branch.

The fixed-round keyed swap-or-not permutation is a bijection under the
repository's finite counter-random replay law.  It is not a literal uniform
draw over all `N!` permutations.  That distinction is recorded as a
distribution-law caveat, not declared a repository-contract defect without a
stronger authoritative sampling law.

This inventory determines intervention order by direct evidence and
asymptotic severity: TEXT-01 first; CHIRP-PLAN-01 before any four-source run;
then CHIRP-SUPPORT-01 and CHIRP-BLOCK-01; PULSE-01; shared packed Haar inverse
synthesis and deletion of HAAR-SUPPORT-01; and finally retained schedule,
workspace, and parameter ownership.  An intervention closes an identifier
only by replacing all callers with the single shared algebra and deleting its
old relation, not by adding a fallback or a second path.

### 2026-09-02 first removal-wave execution evidence

Revision `f7228c76` replaced the serial selected-text event/search reduction,
duplicate selected-layout carriers and PDF checks, complete-before-budget
finite-product row lowering, and raster-support-expanding Haar synthesis.
Revision `580c84bb` corrected the separately recorded HAAR-SYNTH-02 scalar
layer-origin load.  Revision `26a65320` was pushed to a clean detached ws-1
worktree and executed through the ordinary three-source production-
autoembedding trainer and its complete initial/middle/final evaluator.

The retained r23 artifact is under
`figures/training_evidence/sit_haar_text_dragon_animatrix_production_autoembedding_2min_h200_nkcut2_20260902_r23/`.
It publishes all eight requested identities for TinyStories, Dragon, and the
Animatrix raster catalog.  The text target render contains its authored text;
therefore the coefficient-native text analyzer and the new shared packed
inverse synthesize a recognizable source target rather than an empty or
chromatically unrelated field.  The inverse compiled and completed every
checkpoint presentation.

Cold native and shape-specialized compilation consumed the configured
two-minute training interval, so this artifact contains one 640-document
optimizer update and does not establish steady-state throughput.  That one
update nevertheless moved the same fixed evaluation population as follows:

| source | initial coefficient MSE | final coefficient MSE | initial spatial-correlation error after inverse synthesis | final spatial-correlation error after inverse synthesis |
|---|---:|---:|---:|---:|
| TinyStories | 0.8471197041 | 0.7827644649 | 1.1211851767 | 0.5935251519 |
| Dragon | 0.2565891086 | 0.2378145061 | 1.2013488301 | 0.8051020118 |
| Animatrix raster | 0.1341409580 | 0.1244007359 | 1.2112074070 | 0.5701278684 |

This evidence closes the compile failure HAAR-SYNTH-02 and establishes the
functional direction of the first removal wave.  It does not close the
runtime objective, TEXT-03, CHIRP-REQUEST-01, or the remaining selection and
source-acquisition errors.  The already-retained r15/r18 profiles and source
history are the evidence for the next runtime intervention; another diagnostic
run is not a prerequisite for locating the remaining preparation algorithms.

### 2026-09-02 post-wave live-error ledger

The first removal wave closes **LAYOUT-02**, **PDF-01**, **PDF-04**,
**HAAR-SUPPORT-01**, **HAAR-SYNTH-01**, **HAAR-SYNTH-02**, and the
frequency-product complete-row part of **CHIRP-PLAN-01**.  Their old
implementations and callers were deleted.  It partially reduces **TEXT-01**
and **TEXT-02** by deleting the serial event loop, binary search, and second
wide `unique`, but the audit below records the remaining identity and dyadic
algorithm instead of declaring those identifiers closed.  The finite-product
replacement still scans the complete emission-node key relation; that
separate post-race join is named below rather than hidden by a claim that
bounded planning is finished.

**PRECOND-01** is closed below. **PACKET-01** remains live only for
source-group-fragmented packing and rebasing; the shared packed projection of
refinement stage to affine family is already at its correct single boundary.
Every other identifier in the inventory remains live until a later revision
explicitly records its deletion.

The retained r18 profile localizes the pre-wave runtime rather than requiring
another experiment: `_accumulate_selected_text_native_cells_kernel` consumed
7.187052873 seconds, 81.6 percent of all measured GPU kernel time, across
seven calls.  CUDA stream synchronization consumed 13.116336903 seconds,
86.1 percent of CUDA API time, across 2,558 calls.  The model's affine and
optimizer kernels are individually below the profile's material fractions.
The first removal wave directly deleted that serial text algorithm; the
remaining work is therefore the named synchronization-heavy preparation and
finite-product relations, not an unexplained learned-model slowdown.

One additional error became visible only after the compact finite-product
layout was connected and is frozen here before intervention:

39. **CAPACITY-01 — device reduction of configuration-owned coefficient
    width.**  `_task_basis_source_value_scalar_capacity` computes
    `runtime_scalar_counts.max().to(device="cpu")` for a compact
    finite-product layout, synchronizing the stream to rediscover the value
    carrier width.  The source case and its realized configuration already
    own the width before any document is sampled.  Packet allocation must
    consume that scalar authority directly; it must not infer allocation
    geometry from a live device relation.

    Revision `93520afd` closes CAPACITY-01 by retaining the source-declared
    scalar capacity in the Haar and finite-product source-plan products and by
    deleting both packet and finite-product value-materialization reductions.
40. **WITHDRAWN-LAYOUT-03 — overlapping source-excerpt artifact.**  Two
    adjacent `sed` excerpts both included the boundary line containing
    `plane_widths.index_select(0, planes)`.  The source contains that operation
    once.  No implementation intervention was made.  This retained correction
    prevents the audit transcript itself from becoming false authority.
41. **TEXT-IDENTITY-01 — selected scalar identity discarded and reconstructed
    as five columns.**  `_planned_haar_task_basis_value_request` projects a
    selected layout down to addresses and document IDs while discarding
    `complete_row_storage_positions`.  Text acquisition consequently
    concatenates `[document, basis round, row, column, orientation]`, builds an
    open-address table over that wide key, and compares all five columns for
    every candidate.  The complete-row scalar is already the source ordinal;
    it must remain in the immutable selection product through acquisition.
42. **TEXT-DYADIC-01 — general odd-tail recurrence on exact-dyadic text
    geometry.**  TinyStories declares each query extent as root extent shifted
    by its level count.  Nevertheless every text candidate calls the general
    odd-tail rectangle functional, whose maximum-level recurrence is unrolled
    inside an event grid that already ranges over `1 + 3L` events.  This makes
    compilation and arithmetic quadratic in level count where the declared
    dyadic source admits the direct scale/sign functional.
43. **TEXT-HASH-ARENA-01 — fresh selected-row hash allocation per
    acquisition.**  The text materializer allocates and clears a new
    power-of-two key table at two-to-four times the selected relation for every
    group or chunk.  Until TEXT-IDENTITY-01 deletes the wide hash entirely,
    this remains allocation-owned by a draw rather than a retained,
    count-owned arena.
44. **ANALYSIS-PLAN-DUP-01 — layout and analyzer independently derive the
    same Haar schedule.**  Compact layout planning derives shapes, levels,
    planes, and stages.  Dragon and raster acquisition then rebuild an
    `O(DL)` packed Haar analysis schedule from the same shapes and levels.
    One source plan must own the schedule and project it with the selected
    document relation; acquisition must not compile a second geometry.
45. **AUDIO-COMPACT-01 — nominal compact audio layout has one explicit node
    per complete coefficient row.**  Audio planning materializes coordinate,
    document, generator, epoch, and address tensors for every emission node,
    then gives each compact emission empty within-node address extents.  Its
    implicit row factor is therefore one: bounded audio planning remains
    `Theta(all audio coefficient rows * rank)` before a 4,096-row budget.
46. **CHIRP-SELECT-01 — complete-node closure join after the compact race.**
    `select_compact_finite_product_task_basis_layout` concatenates every
    emission node, repeats its root/stage/width fields, constructs every node
    key, and joins that complete relation with selected ancestor keys.  It also
    synchronizes selected-stage and per-emission live counts to the host.  A
    bounded race must lower selected addresses and their ancestors directly;
    it cannot prove their membership by rebuilding the complete node set.
47. **CHIRP-BLOCK-02 — already unique disjoint source blocks deduplicated
    twice.**  Requested-value compilation emits sorted unique fixed-block
    ordinals per active document.  Source-block lowering uniques them again,
    expands every block into `block volume * rank` coordinate candidates,
    uniques those coordinates, and carries an inverse index that only restores
    the original block order.  Distinct fixed blocks are disjoint; the second
    uniqueness and inverse relation have no semantic work.
48. **JIT-CARDINALITY-01 — randomly varying group sizes embedded in compiled
    kernel types.**  Packed Haar analysis declares document count as a Triton
    `constexpr`; text BVH authoring does the same; selected-text lookup embeds
    its freshly sized hash mask as a `constexpr`.  Independent source sampling
    changes group cardinalities between covers, so ordinary training generates
    new native programs for data cardinalities instead of reusing one bounded
    kernel.  The r23 update's 164.8416 seconds are compile-contaminated, but the
    recurrent specialization is a source-level defect independent of that
    single timing observation.
49. **TEXT-BVH-01 — dead spatial index built during coefficient acquisition.**
    Training text authoring unconditionally allocates storage for and builds a
    full glyph BVH.  The coefficient-native cell-density and selected-Haar
    analyzers consume glyph records and counts but never read the BVH nodes;
    the scene is discarded after acquisition.  BVH construction belongs only
    to a terminal renderer that actually queries it, not to coefficient
    preparation.
50. **LOSS-ACTIVE-01 — roots re-proved by dynamic loss compaction.**  Mandatory
    roots guarantee one defined coefficient population for every planned
    document.  The standalone trainer nevertheless computes
    `scalar_counts.gt(0)`, dynamically compacts the normalized objective and
    detached loss, then repeats per-source boolean compactions for diagnostic
    telemetry.  The loss must reduce the already complete planned document
    relation directly; telemetry must use offsets/count reductions without
    manufacturing active subsets.
51. **TEXT-TRANSPORT-02 — CPU-owned text sizes round-trip through the device.**
    Text acquisition transfers selected record offsets from CPU to GPU;
    workspace allocation immediately copies their differences back to CPU,
    and scene allocation reads a GPU terminal integer offset to size storage.
    Record byte counts and authored integer capacity are already owned by the
    selected CPU record/schedule product and must flow directly into retained
    allocation geometry.
52. **HAAR-RECTANGLE-01 — unused public odd-tail rectangle analyzer.**  After
    the exact-dyadic text path stops importing `requested_haar_rectangle_weights`,
    its Python launcher and dedicated Triton kernel have no caller but remain
    exported through `src.data.header`.  The lower-level odd-tail interval
    functional is still live shared algebra; the unconsumed allocation and
    launch surface is not.  Delete the dead launcher, kernel, and exports
    without deleting the interval functional used by genuine odd-tail paths.
53. **CHIRP-ANCESTRY-02 — stage coordinates shifted as full-width
    coordinates.**  `FiniteProductPyramidEmission` coordinates are already
    coordinates in their emission-stage lattice.  Compact closure nevertheless
    constructs both node and ancestor keys with
    `coordinate >> (declared_axis_width - requested_stage)`, as if every
    coordinate still occupied the finest declared lattice.  For an owner at
    stage `s` and ancestor stage `a`, the required prefix reduction is
    `coordinate >> (min(s,width) - min(a,width))`.  The old reduction
    over-shifts coarse emissions, aliases distinct prefixes, and can select the
    wrong ancestor relation.  The factored-emission repair must use the
    stage-relative shift before resolving bounded coordinates in the declared
    emission axes.
54. **HAAR-ANCESTRY-02 — absent odd-tail orientation treated as a present
    parent plane.**  Compact Haar closure shifts every finer detail address to
    the same orientation at every earlier basis round, then resolves that
    tuple with an unchecked insertion-point search.  In an odd rectangular
    pyramid, a finer orientation can be nonempty while its same-orientation
    coarser plane is empty; a `2 x 4` source is the smallest direct example.
    The insertion point then names a different present plane, so closure can
    alias the requested row to an unrelated complete-row identity.  Present
    ancestry must stop at the first absent same-orientation plane (leaving the
    finer coefficient as a source root) or otherwise consume an explicitly
    authored present-parent relation.  It may never interpret a search
    insertion point as proof that a parent exists.
55. **WITHDRAWN-AUTOEMBED-DUP-01 — distinct trainer entry points misread as a
    shadowed definition.** The earlier symbol is
    `prepare_task_basis_autoencoding_microbatch`, has a live caller in the main
    trainer, and deliberately prepares complete decoder targets. The later
    symbol is `prepare_task_basis_autoembedding_microbatch`, used by the
    standalone bounded autoembedding trainer. They are not duplicate Python
    definitions. No implementation intervention was made; the mistaken
    deletion agenda is withdrawn.
56. **WITHDRAWN-CHIRP-MANDATORY-01 — unconditional stage-zero lowering was
    overlooked.** The earlier diagnosis claimed that
    `mandatory_row_counts` was the only mechanism preserving mandatory
    stage-zero rows. That reading stopped before
    `_compact_emission_closure_nodes`: for every stage-zero emission, that
    function already returns its entire Cartesian node domain independently of
    the sampled prefix. The later emission-lowering loop visits every emission
    and expands every within-node row. Therefore zero-mass and late-proposed
    stage-zero rows were already present. Adding a second mandatory-emission
    identity product would duplicate membership rather than repair it. The
    diagnosis and its proposed intervention are withdrawn.
57. **PDF-05 — dense complete-row race fully sorted for a bounded prefix.**
    `_dense_complete_coefficient_row_pdf_race_prefix` correctly must inspect
    every mass of an arbitrary opaque dense PDF, but it passes all complete
    rows through the full ragged merge ordering even though only
    `max(budget, mandatory_floor) + 1` arrivals per document cross the closure
    boundary. Exact inspection is `Theta(N)`; exact full ordering is not
    necessary. The dense implementation needs a document-segmented bounded
    selection/order statistic whose storage and ordering work are bounded by
    the requested prefix while retaining arbitrary complete-row PDF semantics.
58. **MOTION-KERNEL-01 — malformed duplicate kernel operand.** The first
    packed motion intervention declares `background_positions` twice in
    `_render_packed_parametric_positions_kernel`. This is an invalid Python
    function signature and prevents the new module from importing at all. It
    is a direct implementation error in the unexecuted intervention, not a
    historical runtime finding.
59. **MOTION-DEPTH-01 — full depth moved from materialized expansion into a
    scalar device loop.** `_render_packed_motion_depth_max_kernel` removes the
    host-side `requested support * depth` tensor, but each output/support lane
    then iterates depth serially with a one-element `while` induction variable.
    The reduction is independent across depth and must use a bounded parallel
    depth lane followed by a reduction. Moving the same dimension into scalar
    control flow removes allocation without removing the algorithmic
    serialization.
60. **AUDIO-SYNTH-02 — complete inverse replayed for every decoder span.**
    The first shared-inverse intervention maps each disjoint decoder span into
    a fresh complete coefficient-slot tensor and then executes every retained
    pyramid block plus every overlap-add group, including groups with no row in
    that span. Linearity permits the accumulator to retain one coefficient-slot
    arena, add each disjoint span into it, and execute the shared inverse and
    audio-terminal overlap-add exactly once at finalization. Replaying the
    complete synthesis plan per transport span couples compute to arbitrary
    publication chunking and can cost `Theta(span count * complete inverse)`.
61. **HAAR-ANCESTRY-03 — explicit Haar lowering retains the superseded
    rectangular parent fiction.** `compile_explicit_haar_task_basis_layout`
    still calls `_ancestor_closed_packed_haar_support`, which inserts every
    shifted same-orientation row at every earlier basis round without proving
    that the odd-tail plane exists. It then assigns stages as
    `basis_round - 1` and roots as `root_count * 3 + orientation`, independently
    of the present-parent relation now owned by compact Haar geometry. Thus
    CurrentFullFrontier and other explicit-layout consumers can reintroduce
    precisely the absent-parent alias/fictitious ancestry removed from bounded
    selection by **HAAR-ANCESTRY-02**. Explicit rows must project stages and
    source-root identities from the same present-plane/block authority, and
    the duplicate unconditional closure implementation must be deleted.
62. **HAAR-PREACQUIRE-01 — retained transform placed before selection.** The
    first attempted **HAAR-ANALYSIS-01** repair moved complete Dragon raster
    rendering and the full approximation pyramid into
    `plan_dragon_haar_source`. Source planning precedes PDF-plus-budget
    selection, so this eagerly reads/renders every coefficient source document
    and builds its transform even before the selected-row request exists. The
    correct lifetime begins after selection and before cover chunking: acquire
    the selected planned interval once, retain one transform for that realized
    source group, and project every cover from it. Plan retention must remain
    value-free; moving repeated acquisition earlier is not eliminating it.
63. **PULSE-SPARSE-02 — requested outputs crossed with every voxel.** The
    first packed **PULSE-01** intervention launches one voxel-tile grid for
    every requested `(pulse, fast-time, receiver)` output. Its waveform mask
    avoids the expensive scene evaluation for irrelevant bins, but propagation
    range and bin geometry still scan the complete volume independently for
    every requested fast-time row, and its partial arena has
    `Theta(requested rows * voxel tiles)` entries. This destroys sharing among
    rows on the same `(pulse, receiver)` trace and can be asymptotically worse
    than the removed implementation. The packed sparse authority must group
    requested rows by trace, evaluate each trace/voxel relation once, and
    reduce only into that trace's requested waveform-supported fast-time rows;
    it may not materialize either a full trace or an output-by-volume product.
64. **HAAR-COVER-DISPATCH-01 — retained-transform dispatch matches the wrong
    product layer.** `_fold_task_basis_source_complete_values` extracts and
    passes the enclosing `HaarTaskBasisSourcePlan`, but
    `_task_basis_source_complete_value_covers` matches its `planned` operand
    directly against `DragonHaarSourcePlan` or `RasterCatalogSchedule`. That
    branch is unreachable for every normal Haar source. Complete measurement
    therefore enters the generic fallback and reacquires and reanalyzes the
    same Haar document once per row cover, including every cover of an
    oversized document. The shared cover functional must structurally match
    the outer plan once, project its opaque source authority, and retain one
    post-selection transform for the entire document-aligned lifetime.
65. **VALUE-MATERIALIZE-CALL-01 — coefficient-population measurement calls a
    deleted value-materialization contract.**
    `measure_task_basis_source_coefficient_population` still passes five
    operands `(source_case, source, planned, positions, device)` to
    `materialize_planned_task_basis_source_values`. The live operation now
    requires a `TaskBasisLayoutSelection`, its aligned acquisition document
    interval, and the device. The population CLI therefore raises a missing-
    argument `TypeError` before acquiring coefficient values. The caller must
    consume the one shared complete-value cover relation rather than recreate
    a superseded positional interface.
66. **HAAR-OVERLAY-REACQUIRE-01 — sparse value overlays rebuild the complete
    Haar source pack for each transport span.** `materialize_task_basis_values`
    is called for successive decoder evaluation spans, but routes each
    source's sparse absent-row selection through the full `(0, document_count)`
    acquisition interval. Dragon and raster consequently acquire and analyze
    a fresh complete transform on every span; TinyStories reauthors every
    analytic text scene and analysis plan. A transport span is not a source
    lifetime. Haar source state must be acquired once after selection and
    shared by all overlay projections that consume the same prepared source
    group.
67. **TEXT-COVER-REAUTHOR-01 — TinyStories is excluded from the shared
    complete-cover lifetime.** The complete-value cover functional recognizes
    only Dragon and raster Haar authorities. TinyStories falls through to
    generic cover materialization, where every cover reauthors the same text
    scene and recompiles its coefficient-native Haar analysis. Text is not an
    exceptional model or tensor path; its source-owned analytic acquisition
    must implement the same retained post-selection projection lifetime as
    other Haar sources without rasterizing it.
68. **POPULATION-COVER-DUP-01 — coefficient-population measurement owns a
    competing row-cover loop.** Independently of the fatal stale call in
    **VALUE-MATERIALIZE-CALL-01**, the population module divides each document
    into row covers and calls value materialization itself. Once its call shape
    is repaired, that loop would still repeat source acquisition and analysis
    once per cover. Complete-row cover construction and its source lifetime
    have one owner; population measurement must fold the shared cover stream
    into per-document moments instead of retaining another cover
    implementation.
69. **HAAR-INTERPRETATION-REACQUIRE-01 — terminal interpretation performs a
    second source acquisition.** After coefficient metric accumulation,
    `interpret_task_basis_output` calls
    `_materialize_haar_source_form_target` independently of the acquisition
    that supplied selected or complete target coefficients. Dragon rerenders,
    raster repacks or transfers, and TinyStories materializes all analytic
    coefficients and inverse-synthesizes them again. The result is
    deterministic but the transport and preparation are duplicated, and the
    sampled field retained by `PackedHaarTransform` never reaches the
    source-form metric consumer. One post-selection evaluation acquisition
    must own both coefficient projections and the terminal source target.
70. **HAAR-BOUNDED-ACQUISITION-CAPACITY-01 — document count is used as a
    variable-size Haar allocation bound.** Normal bounded preparation receives
    both document and row capacities, but partitions value acquisition only by
    `value_acquisition_document_capacity`. One interval can therefore decode or
    render 320 arbitrarily large fields and allocate all of their approximation
    pyramids at once; document cardinality does not bound native rows, scalar
    storage, bytes, or transform work. Acquisition needs one document-aligned
    partition derived from retained source geometry and an explicit native
    scalar or row capacity, with one unavoidable oversized document admitted as
    its own interval. This is a physical lifetime only and must not shape-
    bucket, pad, or alter the heterogeneous ragged batch relation.
71. **HAAR-EVAL-UNBOUNDED-01 — the first cross-span reuse attempt retains one
    full-group transform.** The initial intervention for
    **HAAR-OVERLAY-REACQUIRE-01** reacquires every Haar document during metric
    accumulator allocation and retains the complete native fields and
    approximation pyramids across all decoder spans. It both duplicates
    realization acquisition and directly violates
    **HAAR-BOUNDED-ACQUISITION-CAPACITY-01**. Cross-span reuse must either
    consume the target acquired during realization or use a monotone bounded
    document lifetime; it may not turn an arbitrary heterogeneous source group
    into one resident transform. This attempted shape is rejected before
    commit.
72. **PREPARED-TARGET-REPACK-01 — packet composition unloads and narrows the
    prepared target product.** `pack_prepared_task_basis_autoencodings`
    reconstructs `PreparedTaskBasisTarget` from only
    `prepared.target.geometry` and `prepared.target.rows.values.shape[1]`.
    This discards the natural location for the already-acquired terminal
    source form and repeats a product projection merely to cross the evaluation
    boundary. The prepared target must be retained intact or extended once by
    its owner and passed intact through packet composition.
73. **TERMINAL-TARGET-REACQUIRE-01 — late interpretation reacquires source
    targets for every basis family.** Haar makes the duplication most visible,
    but audio resamples donor clips and motion or pulse evaluation rematerializes
    source fields after coefficient metric accumulation. Terminal source forms
    are outputs of the same source acquisition that supplied target
    coefficients; interpretation must consume that retained source-neutral
    product rather than invoke a second source operation. The Haar repair may
    land first, but it must not encode a Haar-only ownership contract that
    prevents the other source cases from deleting their duplicate acquisition.
74. **HAAR-OVERLAY-EVICTION-01 — document cache eviction assumes a complete
    frontier in selected-only evaluation.** The second attempted
    **HAAR-OVERLAY-REACQUIRE-01** repair lazily caches one transform per touched
    document and evicts it only when a decoder span contains that document's
    terminal complete-layout row. Production autoembedding iterates only the
    selected packet rows, so the terminal complete row need not be present and
    the cache can grow to the whole source group. A comment about complete-row
    continuation cannot establish an invariant contradicted by the selected-
    only caller. This attempted cache is rejected before commit; target
    acquisition belongs to realization and must be transported explicitly.
75. **HAAR-ACQUISITION-FOOTPRINT-01 — the common plan has no source-authored
    physical acquisition measure.** `HaarTaskBasisSourcePlan` retains sampled
    shape and only a group-wide maximum value-lane count. A central
    `prod(source_shape)` estimate describes dense Dragon or raster samples but
    is false for coefficient-native TinyStories, whose acquisition storage is
    record bytes, authored glyph rows, and sparse native-coverage work rather
    than query-grid pixels. It also loses raster documents' distinct lane
    counts. Each source must author one aligned int64 per-document acquisition
    storage count under its native law; one source-neutral partitioner then
    emits maximal contiguous intervals within an explicit storage capacity,
    admitting one oversized document as a singleton. Neither the 320-document
    batch relation nor the 65,536 coefficient-row attention capacity may be
    silently reinterpreted as that source-acquisition measure.
76. **HAAR-TARGET-AS-ANALYSIS-CACHE-01 — a terminal sampled field is mistaken
    for retained coefficient analysis.** Keeping `PackedSampledFields` avoids a
    second source read or render, but arbitrary Haar row projection above the
    native butterflies still requires the low/low approximation pyramid.
    Rebuilding that pyramid per decoder span repeats analysis, while direct
    support summation resurrects the deleted coefficient-by-raster-area path.
    TinyStories makes the distinction explicit: its terminal sampled field is
    downstream of inverse synthesis and cannot replace its analytic
    `TextHaarTransform` without an inverse-then-forward detour. Terminal target
    retention closes interpretation transport only; overlay coefficients must
    consume a separately retained or correctly bounded analysis lifetime.
77. **RASTER-PACKED-CHARGE-01 — live raster scalars are mistaken for packed
    interval allocation.** Raster acquisition allocates
    `(sum native rows) * (maximum interval lane count)` for both staging and
    device output. The sum of `rows_i * lanes_i` can therefore understate a
    mixed-lane interval. A safe additive document charge uses the plan-wide
    lane capacity, or the one partitioner must maintain row sum and running
    lane maximum explicitly. Haar transform footprint must also include the
    retained low/low pyramid value counts from the analysis schedule.
78. **TEXT-ARENA-CHARGE-01 — a source-native text work bound is mislabeled as
    exact allocation bytes.** The record schedule supplies raw byte spans and
    thus an upper bound on sanitized codepoints; glyph coverage can be bounded
    by that count times the artifact's maximum codepoint coverage. Exact
    phase/glyph coverage and native reduction workspace are known only after
    authoring, however, and their tensor dtypes and multiplicities differ.
    TinyStories may author a conservative declared capacity unit, but planning
    must not claim it is an exact byte footprint or sum heterogeneous counts as
    though they shared a storage unit.
79. **HAAR-FOOTPRINT-PROJECTION-01 — interval plan projection can retain the
    full group's acquisition footprint.** Dragon interval selection constructs
    a projected plan with `_replace`; any newly aligned per-document footprint
    must be sliced alongside documents, shapes, schedules, render execution,
    and parameters. Otherwise interval-local acquisition carries unrelated
    full-group charges and can no longer prove its bound. Raster reconstructs
    its interval schedule from sliced geometry; TinyStories currently slices
    its acquisition schedule without constructing a projected outer plan, so
    the integration boundary must consume the full plan footprint before that
    source operation.
80. **DRAGON-CHANNEL-AUTHORITY-01 — declared channel cardinality disagrees
    with the renderer.** Dragon configuration accepts an arbitrary channel
    count, and planning, sampled geometry, and acquisition-footprint code use
    that value. `sample_packed_lattices`, however, allocates exactly three
    lanes and its kernel iterates `range(3)`. A non-three declaration therefore
    makes storage, geometry, and acquisition charge inconsistent. The source
    must either declare and validate RGB as its fixed terminal codomain or the
    renderer must implement the declared arbitrary lane law before footprint
    accounting can use it.
81. **HAAR-FOOTPRINT-PYRAMID-01 — acquisition charge counts only native
    samples.** A retained `PackedHaarTransform` owns the native sampled field
    and every low/low approximation layer. Charging only `H * W * C` does not
    bound the live transform. For dense Haar sources, a safe aligned additive
    charge is the plan-wide scalar capacity times each document's sum of
    `layer_document_value_counts` across native layer zero and all retained
    approximation layers. This also safely accounts for mixed-lane raster
    interval padding.
82. **TEXT-FOOTPRINT-REDUCTION-01 — text planning recomputes an invariant
    artifact maximum.** The first TinyStories footprint draft calls the CPU
    `maximum_codepoint_coverage_counts.max()` and converts it to a Python
    integer for every plan. That maximum is artifact-invariant and must be
    retained once beside the CPU vector when the source artifact is lowered.
    Repeated plan-time reduction and scalar extraction are not part of a
    source-authored value-free capacity law.
83. **HAAR-TARGET-RESIDENCY-01 — retained interpretation targets span the
    entire evaluation lifetime as one dense group allocation.** The first
    terminal-target transport intervention correctly reuses each bounded
    acquisition interval, but copies or synthesizes every document into one
    group-wide `PackedSampledFields` before model execution and retains it until
    publication. This removes duplicate source work while lengthening the
    lifetime of the complete dense target and leaves peak storage proportional
    to the whole heterogeneous evaluation group. Terminal image metrics and
    artifacts ultimately need sampled interpretations, but their publication
    lifetime must not silently become the coefficient execution lifetime;
    future source-neutral metric streaming must consume bounded document
    intervals if evaluation groups cease to be explicitly bounded artifacts.
84. **ACQUISITION-CAPACITY-UNIT-01 — one scalar capacity is compared with
    incomparable source-native charges.** The first acquisition-footprint
    draft counts dense raster and Dragon float lanes, but counts TinyStories
    raw bytes plus a glyph-coverage proxy whose elements have different tensor
    widths and omit the authoring and reduction arenas. No live partitioner
    consumes any of those counts. Calling all three `document_storage_counts`
    would make one configured scalar mean different physical quantities by
    source and would preserve the old document-count partition beside a dead
    second policy. A shared physical bound must use one declared unit and cover
    every allocation in the bounded lifetime before the sole partitioner can
    replace document-count grouping. The unconsumed, dimensionally invalid
    footprint product and partitioner must not be retained as a speculative
    API.
85. **COMPLETE-VALUE-CAPACITY-01 — the complete fold rediscovers a
    source-declared scalar width.** `_fold_task_basis_source_complete_values`
    reduces `rows.valid_counts.max()` and copies the result to the host solely
    to size its retained-value carrier. The enclosing source authority already
    owns this scalar capacity through the same named projection used by packet
    and finite-product value allocation. Both epsilon-estimator full-frontier
    realization and ordinary complete/checkpoint realization enter this fold,
    so the reduction is a live preparation synchronization. The fold must
    consume the source-declared scalar capacity and delete the device maximum;
    it must not infer allocation geometry from coefficient rows.
86. **EPSILON-PDF-DRAW-VALIDATION-01 — epsilon PDF realization revalidates
    immutable field and measure facts.**
    `epsilon_ztc_complete_coefficient_row_pdf` executes `torch.equal`, finite
    and positivity reductions, endpoint `.item()` reads, per-document mass
    normalization checks, and document-order checks on every realization. It
    then copies the terminal edge-pair offset to the host to size a Python
    cover loop. Current-full-frontier and frozen-online epsilon producers both
    reach this functional. These relations are construction-owned facts of the
    aligned edge field and complete layout; PDF realization must perform one
    packed algebra over their retained geometry without synchronous draw-time
    revalidation or host-sized cover control.
87. **PDF-STAGE-MAX-01 — fine-to-coarse PDF redraws immutable maximum
    refinement stages.** `_fine_to_coarse_log_linear_coefficient_row_weights`
    allocates a document vector and scatter-reduces every row or block to
    recover each document's maximum present stage on every draw. The uniform
    random endpoint is genuine draw state, but maximum stage is already a
    layout fact. Compact Haar and finite-product selection both enter this
    operation. Declared schedule depth is not that fact: an overdeep or
    odd-tail Haar geometry may have no present row at its nominal final stage.
    The compact compilers already enumerate exact block/emission stages and
    the explicit lowerer already enumerates the rows; the one shared row-domain
    product must retain the maximum present stage computed there. The PDF
    functional must gather it, not recompute it from the coefficient relation
    or substitute configured depth.
88. **BUDGET-CARDINALITY-01 — activation-budget reduction host-reads an
    already-owned race cardinality.** `select_activation_rank_node_budget`
    copies the terminal `document_race_offsets` entry to the host before
    allocating activation costs. Both compact Haar and finite-product selectors
    call it on every draw, while the aligned race-prefix relation already owns
    the identical cardinality as its row tensor shape. The budget reduction
    must size from that retained host shape and delete the device scalar read;
    the earlier **BUDGET-01** closure covered the capacity-wide compaction but
    did not remove this reintroduced synchronization.
89. **EPSILON-MEASURE-COMPACTION-01 — budget-to-log-epsilon lowering
    host-sizes a dynamically compacted atom relation.**
    `coefficient_row_budget_distribution_log_epsilon_probability_measure`
    forms present measure atoms, copies their terminal device prefix offset to
    the host to allocate exact-sized outputs, and synchronously re-proves that
    every document remains nonempty. The call occurs once per measured source
    in epsilon-PDF realization. One upper atom plus the already-sized intrinsic
    curve levels per document is a structural capacity bound; a count-owned
    packed construction can retain liveness and offsets without a host-sized
    compaction. This is a physical realization error, not a change to the
    budget-to-log-epsilon pushforward algebra.
90. **EPSILON-DENSE-DISCONNECTED-01 — epsilon cannot reach the bounded
    dense-PDF selector.** The selector is not dead: the audio prior already
    passes its raw complete-row tensor to the bounded byte-radix route.
    `_selected_only_layout_preparation` nevertheless sends both current and
    frozen epsilon through complete-frontier construction. That route folds
    every complete value, lowers edge priorities to explicit rows, and enters
    the competing explicit selector's two global complete-row stable sorts.
    Selected-only autoembedding separately calls a complete-PDF realization
    function with no current/frozen epsilon case, so epsilon there is
    unsupported rather than merely unbounded. The estimator needs a compact
    present-edge input relation and one child-edge-to-canonical-row-segment
    pushforward; its resulting complete-row PDF must enter the same bounded
    race as every other dense PDF. The complete-frontier dependency, explicit
    full-sort selector, and unsupported autoembedding branch must be deleted.
91. **SOURCE-OWNED-PDF-DOMAIN-01 — a global producer tag denotes an
    audio-only partial function.** `_selected_only_layout_preparation` sends
    every `SourceOwnedCompleteCoefficientRowPDFProducer` through compact
    planning before source dispatch. Compact Haar has no matching realization;
    compact finite-product realization accepts only the audio Opus population;
    complete Haar, motion, and pulse realization reject it. Because one
    selection preparation is shared by every independently sampled source in
    both physical covers, selecting this producer for a joint run necessarily
    fails on non-audio groups. A producer in the shared PDF operand must be
    total over every configured source member, with source-authored prior
    realization selected only in the integration module; an audio-only partial
    function cannot masquerade as a universal policy.

> "`SourceOwnedCompleteCoefficientRowPDFProducer` anything written correctly
> doesn't have this many words in its name you know"
>
> — User, 2026-09-03, current session

92. **PDF-PRODUCT-NOMENCLATURE-01 — names narrate the pipeline instead of
    naming the two policy operands.** Five producer-tag products and their
    union repeat `CompleteCoefficientRowPDFProducer`, while the enclosing
    selection product repeats `complete_coefficient_pdf_producer` and
    `coefficient_row_budget`. The length is evidence of leaked staging and
    ownership distinctions, not precision: one tag is partial by source and
    another selects an estimator lifecycle rather than denoting a PDF. Replace
    these with short immutable PDF policy data and one selection product whose
    fields are literally `pdf` and `budget`. Replace every caller and delete
    the old types, exports, and field names; aliases or forwarding properties
    would preserve the ambiguity and are not a refactor.

    **Resolved nomenclature follow-up, 2026-09-03.** The bounded weighted-race
    result is now `RacePrefix` whether its PDF is blockwise or dense, and its
    sole constructor is `race_prefix`. The blockwise PDF value is `BlockPDF`.
    The false `PackedCompactCoefficient` prefixes and their private long-form
    implementations are absent rather than aliased. Checkpoint evaluation
    retains one `_SelectionCoordinate(selection, replay_seed)` intact through
    one `_SelectionFold`, and evidence serialization uses `selection_mapping`.
    The PDF/budget pair remains exactly `Selection(pdf, budget)`; replay state
    has not become a third selection operand. This is static source evidence;
    repository source and configuration were not executed.

93. **COMPACT-REPEATED-SEGMENT-01 — the shared compact race admits only one
    contiguous, single-stage interval per block.** Canonical finite-product
    order is document, root, pyramid emission, node, frequency. For roots with
    one shared pyramid template, a particular emission is therefore a repeated
    segment with complete-row origin
    `group_origin + root_index * rows_per_root + emission_offset`; successive
    copies are strided by `rows_per_root`. `PackedCompactCoefficientRowBlocks`
    cannot name that relation, so the finite-product compiler constructs one
    Python descriptor for every root and emission before applying its dyadic
    split. Reordering to emission-major would alter canonical identities, and
    sorting back would create a second identity map. The one compact PDF/race
    relation must admit algebraic repeated segments directly; only then can
    finite-product planning retain roots plus distinct template emissions
    instead of their Cartesian product.
94. **COMPACT-PREFIX-SECOND-IDENTITY-01 — the shared race result preserves a
    second, representation-specific row identity.**
    `PackedCompactCoefficientRacePrefix` carries `block_positions` and
    `block_local_positions` beside the canonical per-document
    `complete_row_positions`. Compact Haar and finite-product selection then
    consume the block pair instead of unranking the canonical position through
    their sole layout authority. The dense-PDF path must consequently rebuild
    a complete-row-to-block inverse with `searchsorted`, and an algebraically
    repeated segment would require an even wider inverse identity table. The
    shared race result must cross the source boundary with document, canonical
    complete-row position, and race rank only. Each selected source operation
    owns the one unranking from that position into its basis coordinates; the
    block pair and the dense inverse reconstruction must be deleted.
95. **REPEATED-PRODUCT-PERMUTATION-01 — the existing compact permutation is
    not a permutation of an arbitrary repeated population.**
    `_compact_dyadic_permutation` implements arithmetic modulo a power of two
    by masking with `count - 1`; its bijection law therefore relies on every
    compact interval count being a power of two. A repeated segment has product
    population `repeat_count * segment_width`, where only `segment_width` is
    dyadic and the source-authored repeat count is arbitrary. Feeding that
    product count to the masked function aliases positions and can omit rows.
    The repeated race must permute the finite product coordinates themselves:
    a reversible arbitrary-count translation/shear on the repeat coordinate
    composed with the existing dyadic bijection on the segment coordinate.
    It must not pretend the product cardinality is dyadic, expand the
    root-by-emission descriptor product, sort a second identity, or use serial
    collision repair/cycle walking.
96. **PRIOR-REFERENCE-SUBSTITUTION-01 — the Opus telescope replaces the source
    with its highest-rate reconstruction.** `audio_chirplet_donor_prior`
    binds `observations[-1]` as `terminal_observation`, analyzes it as the
    reference `C`, and treats the last ladder member as an exact
    reconstruction by reusing `reference_values`. The rate/distortion
    functional is defined against the original source coefficients and codec
    reconstructions of that source. The current code instead measures
    convergence toward high-rate Opus and forces the last distortion to zero.
    The original PCM selection already belongs to the planned source
    authority; it must supply the reference cover while every Opus member,
    including the highest rate, remains an ordinary reconstruction.
97. **PRIOR-ZERO-MASS-01 — the implemented Opus prior omits its declared
    uniform zero-gain law.** The telescope returns raw zero weights for a
    document when no ladder step reduces coefficient distortion, and
    `_document_normalized_row_pdf` deliberately preserves zero mass. Such a
    document receives only mandatory roots. The retained algebra requires
    replacing all weights for that document with one before normalization, so
    a zero-gain telescope induces the uniform PDF over its complete row domain.
    This totalization is part of prior realization, not a selector fallback.
98. **PRIOR-LADDER-RESIDENCY-01 — the function named as a stream retains every
    decoded Opus rate at once.** `audio_chirplet_donor_prior` constructs an
    `observations` tuple containing the entire decoded ladder before folding
    any row cover. Its lifetime is therefore proportional to all decoded
    rates, contrary to the bounded cover accumulator it calls. Bind the source
    reference once, decode and accumulate one immutable rate member at a time,
    and release it before the next member; no tuple of decoded donors belongs
    in the realized PDF path.
99. **PRIOR-CATALOG-COVERAGE-01 — the selectable prior coordinate has no
    implementation for three configured source families.** Audio has an
    immutable Opus ladder and the shared coefficientwise telescope. Haar
    image sources have neither a current JPEG/image-codec ladder nor immutable
    catalog alignment; motion has neither a multi-rate video ladder nor
    coefficient reanalysis; pulse has no declared sampled-field codec or
    quantization ladder. Historical JPEG evaluation and AVC decoder branches
    are evidence that can be mined, but restoring their deleted coefficient
    containers would create a second representation. Each configured source
    must name immutable donor data that decodes to the existing
    `PackedSampledFields` boundary and is reanalyzed through its existing basis
    before the source-neutral telescope. Until those catalogs exist,
    `PriorPDF` is not total and joint prior training/evaluation is not a
    supported claim.
100. **PRIOR-FINALIZATION-OWNERSHIP-01 — zero-gain totalization is inlined in
    the audio integration after the algebraic repair.** Revision `6367ee65`
    correctly restores original-source reference coefficients, one-rate donor
    residency, and uniform raw weights for a zero-gain document. The last
    operation is nevertheless the source-neutral terminal law of every
    rate/distortion telescope, while the implementation reduces document mass
    and applies it inside `audio_chirplet_donor_prior`. Move that operation to
    the shared fold and replace the sentence-length allocator/initializer/
    accumulator names with one short product and short fold operations. Replace
    the only caller and delete the old exports; do not add forwarding aliases
    or another audio-named PDF finalizer.
101. **TRAINING-TELEMETRY-CONFIG-01 — the shared ten-minute training fragment
    omits a mandatory trainer operand.** The first end-to-end execution of
    revision `ce1f38f1` with
    `configs/sit_motion_chirplet_autoencoding_10min_h200.json` reached
    `train_sit_task_basis_autoembedding.train` and failed before data planning
    with `KeyError: 'telemetry_every_steps'`. Motion, pulse, and the four-source
    joint configuration all import `configs/training/sit_task_basis_10min.json`,
    which owns duration and optimizer data but omits this unconditionally
    indexed field. Audio and Haar leaf configurations separately repeat the
    same value. The shared training fragment must own the value once and the
    duplicate leaf keys must be deleted; a Python `.get` fallback or three
    leaf-specific repairs would preserve the authority error.
102. **FINITE-BLOCK-LOCAL-DTYPE-01 — the rank-generic source-block kernel
    changes a loop-carried integer type.** The first unobstructed motion run at
    revision `3df0cf5d` reached selected coefficient acquisition, where Triton
    rejected `_lower_finite_product_source_blocks_kernel`.
    `remaining_local` is initialized from the int32 program-position
    arithmetic and divided by an int64 block extent inside the rank loop, so
    its reassignment becomes int64. This is a shared arbitrary-rank lowering
    compile error, not a motion case. Initialize the loop-carried local ordinal
    as int64 once before the loop; do not specialize a second kernel by rank or
    source.
103. **FINITE-CLOSURE-STRIDED-COLUMN-01 — closure lookup passes a strided
    matrix column to `searchsorted`.** The same run emitted PyTorch's explicit
    warning that `requested[:, axis_position]` is non-contiguous and is copied
    internally for every emission-axis lookup. The code first gathers a full
    requested coordinate matrix only to slice each strided column. Gather each
    requested axis directly from the source column into its contiguous
    one-dimensional relation, then reuse it for lookup and equality; do not
    retain both the full gathered matrix and hidden per-axis copies.

> "how were there two ways to run this surviving in the codebase at the same
> time instead of one existing and only one existing and only the correct one
> being used in our codebase?"
>
> — User, 2026-09-03, current session

### 2026-09-03 third-wave named algorithmic-error inventory

The second-wave carrier cleanup did not establish one selection algorithm.
It made three implementations return related products and then described that
surface agreement as consolidation.  The public header still exports the
competing entry points, source-policy dispatch still selects between them, and
source modules still reconstruct identities that the shared row domain already
owns.  The following defects are named before intervention.

104. **SELECTOR-AUTHORITY-DUPLICATION-01 — three algorithms implement one
     PDF-and-budget operation.** The explicit route normalizes every complete
     row, hashes every row, performs two full stable sorts, propagates ranks
     over the full topology, and applies the budget. Compact Haar separately
     constructs a bounded race and performs an inlined activation cut. Compact
     finite product constructs a bounded race, then sorts and joins complete
     identities to manufacture an explicit row-rank vector before calling the
     nominal shared reducer. These are not representations of three policies:
     all consume exactly one complete-row PDF and one scalar document budget.
     One bounded race must own dense and compact row domains, and one
     activation-budget reducer must consume its canonical prefix. Replace all
     callers and delete the explicit full-sort selector and all parallel public
     exports.
105. **HAAR-BUDGET-INLINE-01 — compact Haar owns a private copy of the shared
     activation cut.** Its `floor`/activation-cost/cumulative-prefix/retained
     block performs the same semantic operation as
     `select_activation_rank_node_budget`, but is expressed against Haar plane
     arrays inside the source selector. The shared reduction already accepts
     source-neutral node documents, ranks, costs, mandatory nodes, and budgets.
     Haar must lower those relations and call it once; its local budget
     implementation must be deleted.
106. **FINITE-PREFIX-RANK-REJOIN-01 — compact finite product destroys and
     reconstructs race identity before the budget cut.** The bounded race
     already owns canonical complete-row positions and their race ranks. The
     finite-product route sorts those positions, uses `searchsorted` to join
     the closed frontier back to the prefix, then repacks a full row-aligned
     rank vector solely to satisfy the explicit reducer's interface. The one
     lowering must carry activation ranks while unranking selected rows and
     ancestors; no identity sort, join, or serialized-rank repack belongs
     between race and budget.
107. **PDF-DISPATCH-FALLTHROUGH-01 — wildcard policy matches conceal missing
     implementations.** `_selected_only_layout_preparation` routes every
     unmatched case to complete preparation,
     `realize_analyzed_task_basis_sources` routes every future PDF case to the
     explicit path, and `compact_coefficient_row_pdf_race_prefix` has no
     unmatched arm and can implicitly return `None`. Current/frozen epsilon
     consequently reaches an unsupported or pathologically complete route,
     while `PriorPDF` remains audio-only. Structural matching must enumerate
     the admitted product cases at configuration realization and select one
     total source operation; wildcard fallback is not compatibility.
108. **AUDIO-RATE-ADDRESS-COLLAPSE-01 — one window's rate is stamped onto a
     multi-rate pyramid.** `compile_audio_chirplet_window_analysis_authority`
     reads `assigned_rate_indices` only at the first coefficient position of a
     root and stores that scalar on every transformed emission. The declared
     assignment `q = (phase + family + window) mod Q` changes within every full
     root, so coarse butterfly rows combine atoms from several rates while
     claiming the first rate. The same emission stores a transformed
     coefficient-slot ordinal in the address column synthesis interprets as
     the global window ordinal. This is incorrect row identity, not merely
     missed grouping. Audio analysis must preserve the literal per-window
     address through a truthful finite-product transform before any repeated
     template compression.
109. **AFFINE-PLACEMENT-AUTHORITY-01 — `GeneratorGroup` can repeat topology but
     cannot represent how repeated roots are placed.** The current product
     carries scalar origins and constant emission addresses. It cannot express
     per-repeat root, source-leaf, explicit-address, or modular-address
     changes, so audio is forced into singleton groups and then still loses its
     varying rate. One source-neutral template plus an affine run placement
     must own repeat count and integer base/stride/modulus data. One unrank
     functional must map `(template row, repeat ordinal)` to root, node,
     source leaf, coordinates, and address. No placement field is named for a
     modality.
110. **AUDIO-GENERATOR-TRANSPORT-01 — audio retains parallel authorities for
     one placement relation.** Six per-generator Python lists,
     `generator_row_offsets`, generator references, group origins, root
     positions, and an emission copy per generator all describe the same
     layout; every result is then repacked into a singleton group. Root
     identity is additionally rebuilt with `sorted(set(zip(...)))` and
     `bisect_left` even though epoch roots are source-authored and contiguous.
     The shared affine template/run product must replace these relations; it
     must not wrap or preserve them. The earlier second-wave statement that
     generator row offsets were absent was false for audio and is corrected by
     this item.
111. **FINITE-ROW-UNRANK-DUPLICATION-01 — three functions decode the same
     canonical row ordinal.** `unrank_generator_rows`/`_generator_group`,
     `_compact_finite_product_complete_rows`, and audio's
     `generator_row_offsets` search independently derive generator, emission,
     coordinate, and address identity. Full-frontier lowering and bounded
     lowering likewise duplicate address/coordinate/root packing. Canonical
     positions from either a complete or bounded row domain must enter one
     source-neutral unrank/lowering functional; every other decoder and
     repacker must be deleted.
112. **AUDIO-PYRAMID-ORCHESTRATION-01 — audio recompiles and transports the
     shared pyramid per generator.** `audio_chirplet_frame` retains complete
     coefficient-position and local-time tensors per epoch;
     `audio_chirplet_analysis` independently swizzles layouts, groups rows, and
     compiles requests; synthesis reconstructs every per-root pyramid and
     inverse-block descriptor. Interior epochs actually form long equal-
     topology runs. Audio should author only its selected sampled-field plan
     and affine placement data; shared finite-product analysis and synthesis
     own the one template and lowering.
113. **PRIOR-REQUEST-RECOMPILATION-01 — the Opus telescope repeats invariant
     coefficient requests.** Reference and reconstruction paths independently
     compile the same coefficient/PCM request, and reference analysis is
     repeated for every ladder rate. One planned reference cover and one
     retained request cross the rate fold; each donor contributes only its
     decoded sampled field and reconstruction values.
114. **AUDIO-DEAD-SUPPORT-01 — planned source positions are retained with no
     consumer.** `PackedFiniteProductWindowSupport.source_positions` is
     constructed and transported but never read. Delete the field and its
     construction rather than inventing a consumer.
115. **PRIOR-CARDINALITY-REDERIVATION-01 — Opus recomputes compact row count
     from group internals.** The compact layout's terminal document offset
     already owns that cardinality. The prior must consume it directly and
     delete the second sum over groups.

     **Resolved 2026-09-03 (static source intervention).** The prior consumes
     `compact_layout.row_index.row_count`; the parallel group sum is deleted.
     Repository source was not executed.
116. **EPSILON-EDGE-SEGMENT-AUTHORITY-01 — compact layouts omit the relation
     needed to lower a predicted edge field into row PDF mass.** The actual
     present CSR edge, node cost, mandatory/root law, and canonical row
     intervals are all construction facts, but neither compact Haar nor
     compact finite-product layout retains one source-neutral
     edge-to-canonical-row-segment product. Epsilon therefore expands a
     complete topology and row layout merely to scatter edge priority to nodes
     and gather it back to rows. Compile the ragged segment relation once with
     the compact layout, including multiple segments per node where necessary,
     and let the generic PDF functional expand only the final dense row weights.
117. **EPSILON-INFERENCE-TARGET-COUPLING-01 — estimator input is prepared from
     a realized value-bearing training packet.** `prepare_epsilon_ztc_relation`
     consumes `BasisEncoderTensorPacket` and realized-frontier parent presence,
     so the supposedly pre-selection inference path cannot exist without
     constructing the complete target it is meant to avoid. Split one
     target-free compact inference relation from training-only targets and
     omission telemetry. It must use the production metadata and row embedding
     modules, but not `CompleteTaskBasisDocuments`, intrinsic epsilon, selected
     values, or a substitute encoder.
118. **EPSILON-SPAN-EXECUTION-01 — one ragged edge field is evaluated as
     multiple semantic Python spans and model calls.** The scheduler/remap and
     shallow/deep span loop in `task_basis_operations` fragments the present
     edge relation even though every query has a known causal parent boundary.
     Build one packed event relation and perform one ragged encoder-backbone
     evaluation plus one `epsilon_ztc_deep` evaluation for all present edges.
     Kernel tiling is an implementation detail; recurrence or serial proposal
     spans are not part of the causal functional.
119. **EPSILON-MEASURE-TARGET-DEPENDENCY-01 — the budget measure consumes true
     intrinsic critical epsilon.** That forces the complete value fold before
     a PDF can be realized. The rate-domain pushforward for selection must
     instead consume compact node costs/documents, the predicted edge field,
     mandatory floor, and the configured budget distribution. Inverting the
     predicted threshold/cumulative-row curve is acyclic because the sampled
     budget is an independent operand; it does not depend on the later sampled
     prefix. True intrinsic epsilon remains a training target after selection,
     not an input to its own proposal PDF.
120. **AUTOEMBED-PDF-RUNTIME-OMISSION-01 — selected-only autoembedding cannot
     resolve the configured PDF runtime.** Its preparation entry accepts no
     resolved runtime, while ordinary training already resolves current and
     frozen epsilon policy state. The omission produces the unsupported
     epsilon branch and checkpoint rejection. Pass the resolved runtime into
     the same compact PDF realization used by ordinary training and delete the
     separate prohibition and complete-frontier preparation.

     **Resolved 2026-09-03 (static source intervention).** Selected-only
     autoembedding passes the resolved PDF runtime through the shared
     `_select_sources` operation. Current and frozen epsilon dispatch now reads
     the canonical `TaskBasisSource.plan`; the stale `.planned` member is
     absent. Repository source was not executed.

121. **INVERSE-TEMPLATE-SERIAL-DISPATCH-01 — equal disjoint inverse blocks are
     applied one at a time.** `apply_finite_product_pyramid_inverse_plan`
     iterates every block in Python and launches the full staged inverse for
     each. Each block's `leaf_positions` is disjoint by the plan contract, and
     blocks sharing one pyramid template have identical slot shapes. Pack the
     equal-template slot relation as a batch dimension, invoke the inverse
     stages once per distinct template, and scatter the batched disjoint leaf
     results. This changes neither the inverse algebra nor write ownership; it
     deletes per-block Python dispatch and repeated kernel launch structure.
122. **SOURCE-SELECTION-ORCHESTRATION-01 — three integration functions repeat
     one budget/PDF/race/layout operation.** `_select_planned_dense_pdf`,
     `_select_planned_task_basis_source_layout`, and
     `_select_task_basis_source_layout` each reconstruct overlapping explicit,
     compact-Haar, and compact-finite-product branches. Budget realization,
     race construction, and the same two compact selector calls consequently
     appear several times. One structural-match integration operation must
     consume the retained layout authority, realized PDF, and budgets for
     every policy; replace all callers and delete the other orchestrators.
123. **EPSILON-SYNTHETIC-RACE-01 — complete estimator input is manufactured by
     pretending canonical row order is a sampled race.**
     `_complete_compact_input_layout` constructs a full
     `PackedCompactCoefficientRacePrefix`, assigns local row ordinals as race
     ranks, and invokes the budget selectors solely to unrank all causal K/V
     rows. This is not PDF sampling. One canonical-row unrank operation must
     serve selected prefixes and complete epsilon input; the synthetic race
     and budget pass must be deleted.
124. **NON-EPSILON-EXPLICIT-PREPARATION-01 — ordinary autoencoding still
     defaults every policy to the complete explicit layout.** Training and
     checkpoint preparation request `CompleteTaskBasisLayoutPreparation`
     before seeing that uniform, log-linear, or donor PDF can use the bounded
     compact route. They therefore construct all row/topology data and dense
     PDF storage even when no epsilon field is requested. Population
     measurement is intrinsically complete; ordinary selection is not. Select
     compact planning for every selectable PDF and construct the all-edge
     domain only for current/frozen epsilon.
125. **LAYOUT-STAGING-BOOLEAN-01 — empty products and a Boolean preserve the
     deleted full-frontier vocabulary.** `CompleteTaskBasisLayoutPreparation`
     and `BoundedTaskBasisLayoutPreparation` contain no data, are collapsed by
     `_complete_frontier_layout_requested`, and cross source planners as
     `complete_frontier=True/False`. Replace this procedural staging fork with
     the one policy-selected layout authority and delete the empty products,
     helper, Boolean operands, exports, and stale “full frontier” prose.
126. **EDGE-GEOMETRY-REPACK-01 — epsilon input repeats document geometry and
     support-summary construction.** `_edge_input_geometry` reimplements the
     document energy/RMS/root-count summary from `document_lowering`, replaces
     every field of a geometry product, then immediately unloads that product
     into eleven `pack_basis_geometry` arguments. One source-neutral
     row-energy-to-geometry functional and one intact geometry concatenation
     own this construction; source integration must pass the product rather
     than unpacking and repacking it.
127. **DEAD-COMPLETE-SELECTION-01 — an exported selector has no caller.**
     `complete_coefficient_row_selection_layout` only retains every node and
     forwards to `select_nodes`; neither training nor evaluation calls it.
     Delete the definition and both exports rather than preserving a possible
     fallback.
128. **EPSILON-CALLBACK-INDIRECTION-01 — checkpoint and training retain a
     function-valued field-execution policy.** Checkpoint evaluation defines a
     wrapper that only calls `execute_epsilon_ztc_field`, while the shared
     forward accepts a `Callable` and training captures another closure. Field
     evaluation is a fixed shared phase, not configuration. Call it directly,
     return its immutable field product, and delete the callback parameter and
     forwarding wrappers.
129. **INFERENCE-PRODUCT-REPACK-01 — inference concatenation unloads and
     reconstructs every field.** `pack_epsilon_ztc_inference_relations` uses
     whole-product `_replace` calls for the outer relation and nested candidate
     relation. This is the sole legitimate concatenation site, but it should
     construct each packed product once from concatenated columns or invoke a
     generic packed-relation concatenator; treating the first input as a
     template and replacing every field obscures ownership.
130. **AUDIO-FREQUENCY-WIDTH-01 — common-lattice frequency coordinates use a
     smaller local schedule width.** A window of length `L < E` is placed at
     coordinates `0, E/L, ...` on the common `E` lattice while the pyramid uses
     only `bit_length(L-1)` stages. The missing leading shifts create no sibling
     pairs and leave `E/L` coarse frequency roots rather than one declared
     hierarchy. Use `bit_length(E-1)` for the explicit common-coordinate axis;
     empty sparse stages are valid. Coordinate construction must also emit
     exactly `L` coordinates for every admitted family rather than relying on
     `arange(0,E,E//L)` when `L` does not divide `E`.
131. **SPARSE-AXIS-ORDER-01 — the generic sparse fold is only correct for a
     sorted unique input axis.** `_sparse_axis_fold` uses
     `unique_consecutive(parent_values)` and index copies by the resulting
     parent positions. An unsorted axis can split one parent into several rows;
     repeated same-parity coordinates can overwrite and destroy invertibility.
     Compile a sorted unique coordinate permutation with its leaf permutation,
     apply it in forward and inverse placement, and reject no legal explicit
     axis order by silently changing the tensor relation.
132. **AUDIO-COMPLETE-POSITION-DUPLICATION-01 — audio PCM requests repeat the
     generic complete-position projection.** Both audio and finite-product
     request compilation branch on explicit versus compact layouts, cross the
     serialization permutation, recover documents, subtract document offsets,
     and unrank rows. The sole finite-product row-unrank operation must own this
     projection; audio adds only its overlapping PCM leaf read.
133. **AUDIO-TYPES-IN-SHARED-CORE-01 — audio-only windows remain public
     finite-product types.** `FiniteProductWindowPyramidGenerator`,
     `PackedFiniteProductWindowPyramidStructure`, and
     `PackedFiniteProductWindowSupport` are constructed only for audio and
     exported through the shared finite-product module/header. The shared
     sparse compiler must return template plus affine placements consumed by
     analysis and synthesis; literal audio window support stays at the audio
     source boundary, and these shared-core exports are deleted.
134. **FINITE-LEAF-NOMENCLATURE-01 — fine leaf coordinates are repeatedly
     called roots beside actual causal roots.** `root_extents`,
     `_requested_emission_root_relation`, `required_root_positions`,
     `relation_root_positions`, and inverse locals named `root_count` denote
     fine pyramid leaves, while `root_spans` separately denotes causal roots.
     Rename the former relation to leaf extents/positions/values everywhere
     and delete the old names so the two identities cannot be confused.
135. **EMISSION-COORDINATE-RECOMPUTATION-01 — node lowering unpacks the same
     mixed-radix ordinal once per mapped address axis.**
     `lower_compact_finite_product_emission_nodes` first unpacks coordinates,
     then repeats `mixed_radix_coordinates` inside its address loop. One unrank
     returns local axis positions and physical coordinates; both graph and
     address projection consume it. `node_address_step` and moduli are deleted
     if the completed affine placements contain no nonzero case.
136. **DEAD-PYRAMID-API-01 — public transform helpers have no external
     authority.** `apply_finite_product_pyramid_values` has no caller;
     `apply_finite_product_pyramid_inverse_values` is used only inside the
     packed inverse plan; `FiniteProductPyramidEmission` is internal. Delete
     the unused forward helper and exports, and make the inverse helper and
     emission product private rather than advertising alternative entry points.
137. **AUDIO-FORWARDING-WRAPPERS-01 — audio retains functions that only unpack
     and repack shared plans.** `compile_requested_audio_chirplet_task_basis_values`
     forwards plan fields, and
     `realize_audio_chirplet_complete_coefficient_pdf` only forwards to the
     donor fold despite its name claiming a complete-PDF implementation.
     Replace callers with the owning operations or let the owner accept the
     intact plan, then delete both wrappers and stale exports. Remaining audio
     PCM request/read names must denote affine runs rather than generators.
138. **AUDIO-EVALUATION-NONE-FALLBACK-01 — configured publication can silently
     publish nothing.** `publish_audio_chirplet_evaluation_artifacts` returns
     `None` when either target or reconstruction is absent. A configured
     evaluator requires the typed pair; make absence unrepresentable at its
     integration boundary and delete the nullable return branch.
139. **EPSILON-MEASURE-NOMENCLATURE-01 — the remaining measure names narrate
     their entire derivation.** `PackedDocumentLogEpsilonProbabilityMeasure`
     and `coefficient_row_budget_distribution_log_epsilon_probability_measure`
     preserve the same naming pathology as the deleted PDF producer hierarchy.
     The concepts are simply `LogEpsilonMeasure` and `log_epsilon_measure`;
     replace every caller/export and delete the long names without aliases.
140. **ROOT-SPAN-DENSE-EPOCH-01 — maximum epoch was mistaken for the present
     root relation.** The audio affine-run rewrite derived each document's root
     count as `max(root_epoch) + 1`, materialized `arange(count)`, and recovered
     a placement's root position as `document_offset + root_epoch`. That
     invents causal roots for every absent intermediate epoch whenever a hop
     skips epochs or a multi-family union has gaps. Empty epochs are not graph
     connectors: refinement parentage is internal to each present block and
     the absolute temporal availability key may skip values. Construct the
     sorted unique present `(document, root_epoch)` relation once, retain the
     actual epoch as source root ordinal and temporal key, and map every affine
     placement to that relation once. Do not restore the former Python
     `sorted(set(...))` plus `bisect` reconstruction.
141. **COMPLETE-PLAN-WRAPPER-01 — the finite-product complete compiler remains
     beside the compact authority without a caller.**
     `compile_finite_product_task_basis_document_plan` recomposes compact
     planning, complete-row materialization, lowering, and completion, while
     `compile_audio_complete_frame_document_layout` repeats the latter three
     operations. The decoder needs the capability, not two planners. Retain
     one `explicit_finite_product_layout` expansion from the compact authority,
     replace every consumer, and delete both complete wrappers, their exports,
     the one-use plan-authority carrier, and the public raw row materializer.
142. **SOURCE-REALIZATION-PIPELINE-01 — compact-first preparation and the old
     complete-first stage chain are coequal live pipelines.** The
     `AnalyzedTaskBasisSource` to `_MeasuredTaskBasisSource` to
     `RealizedTaskBasisSource` chain still serves standard training,
     checkpoint evaluation, and population measurement beside `_SourcePlan`
     and `_AutoembeddingGroup`. Preserve target statistics, terminal source
     interpretations, and population measurement on the one compact plan and
     acquisition flow, then delete the competing phase wrappers rather than
     renaming them.

     **Ticket 32 intervention plan.** `task_basis_source_operations` will own
     one `SourcePlan` construction for both ordinary and standalone
     autoembedding. Ordinary selection will lower each compact plan directly
     into one final `PreparedTaskBasisSource` containing the retained source
     authority, complete target relation, encoder packet, and terminal target;
     the public analyzed/measured/realized/prepared phase chain and its exports
     will be deleted. Population measurement will consume the same explicit
     expansion and complete-cover operation directly from the compact plan,
     without constructing a parallel phase product.

     **Resolved 2026-09-03 (static source intervention).** `TaskBasisSource` is
     now the one compact source/group binding shared by ordinary autoencoding,
     standalone autoembedding, checkpoint evaluation, and population
     measurement. Ordinary and evaluation preparation lower it directly into
     `TaskBasisSourceDocuments`; the analyzed, measured, realized, and
     singleton prepared-autoencoding products and their call/export surfaces
     are absent. Standalone autoembedding consumes the same `plan_covers`
     compact `TaskBasisSource` products and `_select_sources` results, then
     lowers their selected rows directly into `BasisAutoembeddingTensorPacket`;
     `_AutoembeddingGroup` and its second staging traversal are deleted.
     Population measurement invokes the same
     compact-plan explicit expansion, coefficient boundary, and complete-cover
     owners without constructing a parallel source phase. Repository source
     was not executed.
143. **CHECKPOINT-POLICY-WRAPPER-01 — checkpoint policy is encoded in pairs of
     forwarding entry points.** Separate task and autoembedding load functions
     forward one private loader with a policy tag; separate session openers do
     the same around one private opener, and the evaluation tool dispatches
     back into those wrappers. Expose one loader, binder, and session opener
     taking the explicit policy data, migrate callers, and delete the paired
     forwarding APIs.
144. **METRIC-ARRIVAL-TRANSPORT-01 — task metrics own a second publisher and
     backpressure queue over the generic typed arrival transport.** Retain the
     metric wire layout and receipt codec, but let the shared typed transport
     own publication and flow control. Delete the metric-specific publisher,
     queue, and duplicate checkpoint queues.
145. **METRIC-PHASE-PRODUCT-01 — one product ambiguously denotes mutable and
     finalized metric phases.** `ConditionedTaskBasisMetricProduct` carries
     either coefficient/synthesis accumulators or coefficient summaries and
     rendered products through union-typed fields. Define the accumulator and
     finalized summary as distinct immutable products and make every signature
     state which phase it consumes; a rename alone would retain the ambiguity.
146. **AUDIO-FFT-SHIFT-AUDIT-CORRECTION-01 — no FFT dual defect exists.** An
     intermediate audit incorrectly read `_audio_chirplet_window_spectra` as
     `fftshift(fft(window))`; the implementation actually emits the unshifted
     orthonormal FFT. `fftshift(arange(L))` is the source-position permutation
     that reads that storage in signed-frequency order, and
     `fftfreq(L)[fftshift(arange(L))]` supplies the matching literal address.
     Inverse placement scatters the signed-order leaves through the same
     positions back into unshifted storage, so the direct orthonormal IFFT is
     the exact dual. Do not add an `ifftshift` or change the source positions to
     identity order; either change would introduce the mismatch that the audit
     mistakenly attributed to the existing implementation.
147. **COMPACT-EXPLICIT-ROW-IDENTITY-01 — compact canonical identities were
     passed as explicit serialized storage positions.** Compact selection
     returns canonical complete-row positions in the source plan's immutable
     row namespace. `select_rows` indexes the already causally serialized
     explicit layout. Passing the former directly to the latter silently
     selects different rows whenever causal/Morton order differs from source
     materialization order. Invert the explicit layout's sole
     `serialized_input_row_positions` swizzle once, project the compact
     canonical identities into explicit storage positions, and only then
     select the decoder/metric topology. Preserve the canonical identities as
     policy evidence rather than relabeling either namespace.
148. **LAZY-DECODER-LAYOUT-AUTHORITY-01 — lazy value acquisition asks the
     compact source plan for an explicit decoder layout.** Current plan
     constructors retain only compact layouts, while the explicit expansion
     lives in the prepared source group. `materialize_task_basis_values`
     re-queries `_task_basis_source_layout_authority` through the unchanged
     compact plan when the decoder requests an absent conditioning row and
     reaches its unsupported branch. Pass the already prepared explicit group
     layout, or unrank the bounded canonical request directly, through the one
     acquisition authority; never expect planning data to mutate from compact
     to explicit as it crosses phases.
149. **SINGLETON-COMPLETE-COVER-01 — complete acquisition still makes document
     count a semantic execution loop.** Haar analysis forms a multi-document
     transform and then emits singleton row covers; finite-product sources
     call acquisition once per `(document, document + 1)` interval. Population
     measurement reconstructs that assumption with per-document bisection.
     Replace these with bounded heterogeneous covers whose row document IDs
     drive reductions. A physical cover boundary may incidentally coincide
     with a document boundary, but singleton execution is not part of the
     coefficient or batch contract.

     **Ticket 32 intervention plan.** The complete-cover owner will enumerate
     bounded consecutive row intervals over the packed relation, derive every
     covered document from `PackedBasisRowLayout.document_ids`, and issue one
     finite-product request for the whole heterogeneous interval. Population
     reduction will partition each returned cover by those retained document
     IDs rather than bisecting the cover start and assigning all rows to one
     document. The per-document finite-product acquisition loop is deleted.

     **Resolved 2026-09-03 (static source intervention).** Complete acquisition
     now advances bounded consecutive row intervals, preserves document
     boundaries when capacity permits, and submits each finite-product interval
     as one packed value request. Population measurement passes the selected
     rows' `document_ids` into its tensor reduction and no longer assigns a
     cover to one document or loops over singleton document acquisitions.
     Repository source was not executed.
150. **TERMINAL-TARGET-REACQUISITION-01 — three source targets are read again
     after decoding.** Checkpoint evaluation retains the Haar terminal source
     during complete acquisition, while audio, motion, and pulse-echo reacquire
     their targets inside `interpret_task_basis_output`. Source acquisition
     must retain the configured terminal target once in
     `PreparedTaskBasisTarget`; terminal synthesis and metrics consume that
     product without a source-specific second transport pass.

     **Ticket 32 intervention plan.** Evaluation-requested terminal forms are
     acquired in the same source preparation operation that folds complete
     coefficient covers. Audio's one retained `PackedSampledFields` supplies
     both its target and coefficient-row reads; motion and pulse retain their
     source-authored `PackedSampledFields` before decoder execution. Output
     interpretation consumes only `PreparedTaskBasisTarget` and may not reopen
     any source or plan.

     **Resolved 2026-09-03 (static source intervention).** Evaluation-only
     preparation acquires each terminal target once and retains it in
     `PreparedTaskBasisTarget`. Audio PCM is converted at acquisition to the
     shared rank-one `PackedSampledFields` carrier and supplies its complete-row
     analysis; motion and pulse retain the source-authored sampled fields.
     Their interpretation paths consume only the retained target and finalized
     synthesis and contain no source materialization call. The former
     audio-or-sampled-field terminal union is deleted from shared core.
     Repository source was not executed.
151. **EDGE-INPUT-ROW-ORDER-01 — canonical epsilon inputs were assigned node
     IDs from causal row order.** `_edge_input_layout` materializes canonical
     rows and values with `arange(N)` storage positions, then overwrites their
     `refinement_node_positions` using
     `domain.topology.index.coefficient_node_positions`. That node column is
     aligned to `coefficient_row_positions`, the topology's serialized causal
     order, not canonical source order. Whenever the permutation is nonidentity,
     addresses and K/V values belong to one row while graph nodes and candidate
     offsets name another. Unrank/materialize in
     `index.coefficient_row_positions` order, derive the matching documents and
     local canonical identities, and attach the coefficient-node column only
     in that same order.
152. **FINITE-COMPLETE-COVER-NAMESPACE-01 — explicit cover positions are read
     through a compact layout.** Complete-value covers select storage positions
     from the causally serialized explicit layout, but audio, motion, and
     pulse-echo materialization pass them to request compilation alongside the
     plan's compact canonical layout. Every nonidentity serialization therefore
     reads a different coefficient and associates the resulting value and
     energy with the wrong explicit row. Pass the explicit layout that owns
     those positions into finite request compilation, or cross its sole
     serialized-to-canonical swizzle once before compact unranking; never
     reinterpret one namespace as the other.
153. **HAAR-UNRANK-ROOT-NAMESPACE-01 — canonical root rows were mistaken for
     dense root ordinals.** `unrank_haar_rows` adds a document root offset to a
     canonical complete-row position, but stage-zero rows need not occupy a
     canonical prefix. The edge-domain compiler correctly defines the compact
     root relation by compressing present stage-zero storage positions and
     searching the canonical root row in that relation. Own that packed
     stage-zero relation once and use the same mapping in edge compilation,
     compact selection, and complete epsilon input; never use a raw complete
     row ordinal as a `PackedCausalRootSpans` position.
154. **CALLABLE-CONFIG-REGISTRY-01 — configuration schemas are implemented as
     dictionaries of field reducers.** `literal_numeric.FieldReduction`,
     `reduce_typed_mapping`, the eight task-basis `_*_FIELDS` registries, and
     `_RECIPE_FIELDS` store functions as configuration dispatch. Structurally
     bind each exact immutable configuration product and call its literal
     reducers directly; delete the callable maps and generic registry reducer.
155. **DTYPE-DICTIONARY-AUTHORITY-01 — dtype interpretation is a public mutable
     dictionary.** `DTYPES` is imported and indexed by experiment, frozen
     runtime, and checkpoint paths. Replace it with one structural
     `dtype_from_name` operation and delete the dictionary/export so callers
     cannot acquire a second configuration authority.
156. **TEXT-CONFIG-COMPATIBILITY-01 — text scene parsing silently accepts a
     dead nested schema.** `text_sparse_scene` unwraps `{"config": ...}` even
     though the only caller and configuration use the direct `policies`
     schema. Delete the compatibility branch rather than preserving an
     undocumented alternate configuration language.
157. **BUDGET-FORWARDING-WRAPPER-01 — report parsing unwraps one field through
     a public helper.** `budget_from_mapping` only extracts `budget` and calls
     `budget_from_value`. Let the report schema structurally bind its enclosing
     mapping and call the value reducer, then delete the wrapper/export.
158. **PRESENTATION-SCOPE-STRING-01 — one configuration projection is selected
     by free-form scope strings.** `task_basis_member_configuration` branches
     over `"evaluation"`, `"evaluation population"`, and `"presentation"`.
     Replace it with one exact named-member projection; each typed consumer
     validates its own schema, and the string dispatcher/export is deleted.
159. **DEAD-ARCHIVE-ORDER-MODULE-01 — an unused fixed-2D archive ordering
     implementation remains.** `src/data/coefficients.py` contains only three
     private `_format_v1_*` functions and has no importer. Delete the file; it
     is neither the public coefficient boundary nor a live artifact reader.
160. **DEAD-PUBLIC-SYMBOLS-01 — unused helpers and constants advertise phantom
     contracts.** Delete `haar_rectangle_interval_weight_tl`,
     `_packed_document_offsets`, `AXIS_VALUE_ROOT_EXTENT`, the unused audio
     address-column constants/count, and `TINYSTORIES_CORPUS_INDEX_FORMAT`
     with their exports. Retain independently specified publisher capabilities
     merely lacking an in-repository caller.
161. **DEAD-RETENTION-GATE-01 — an exported controller ceremony can gate work
     on unrelated Mac state.** `require_retention_invocation` checks controller
     environment and receipt files before accelerator execution but has no
     caller. Delete it and its export. Retain `RetentionContract`, which records
     output transport and does not condition workload execution.
162. **BLANKET-ATTEMPT-WRAPPER-01 — remote orchestration converts every failure
     into an optional string result.** `tools/direct_style.attempt` accepts an
     arbitrary callable and catches every `Exception`; all callers are in
     `remote_experiment`. Delete the generic function/module. Catch only the
     specifically retryable transport or publication failures at their owning
     operations; validation failures remain fatal.

     Resolved statically on 2026-09-03. `tools/direct_style.py` and its
     arbitrary-callable optional-string result are deleted. The controller
     retries only `IslandUnreachable`, `RemoteStateTransportError`,
     `ArtifactTransportError`, and `RetentionTransportError` at those exact
     operation sites. A failed state SSH command raises the concrete transport
     exception; malformed state output remains the fatal `UnknownJob` result.
     Local telemetry reads and figure publication are not transport and cross
     the controller boundary unchanged and fatal. Manifest, receipt,
     configuration, and retained-evidence validation failures do the same; the
     former catch-everything logging branch is absent.
163. **DUPLICATE-EXPERIMENT-LAUNCHER-01 — policy is encoded in two scripts and
     their filenames.** The standard and autoembedding experiment launchers
     duplicate CLI, training-series discovery, and evaluation, while
     `remote_experiment` treats their executable names as a policy registry.
     Use one runner whose pure-data configuration selects the training policy,
     migrate configurations/controller dispatch, and delete both old wrappers
     and filename cases without conflating the two training algorithms.

     Resolved statically on 2026-09-03. The two wrapper scripts and all six
     leaf `workload_tool` filename fields are deleted. The standard and
     autoembedding training fragments now author `training.policy` as
     `complete_autoencoder` and `production_autoembedding`, respectively. One
     `tools/run_sit_task_basis_training.py` structurally selects the existing
     distinct trainer, then invokes the shared retained-series evaluator with
     that same policy. The controller launches only this fixed runner and uses
     the configuration policy directly for telemetry format; `RemoteWorkload`
     and both executable-name dispatch tables are absent. The algorithms
     themselves remain separate, export `train`, and expose no coequal
     command-line entry points. The checkpoint-policy authority owns the one
     policy-to-telemetry-format projection consumed by both the controller and
     retained-series evaluator. This is static source evidence; no repository
     source or test was executed before commit.
164. **METRIC-COMPATIBILITY-DEFAULT-01 — domain equality hides a predicate
     behind a default.** `field_temporal_metric_relation` defaults
     `additional_compatibility=True`; audio supplies its real sample-rate law
     while other callers omit the operand. Make the keyword required and pass
     literal `True` where the source declares no additional equality law.
165. **SPARSE-AXIS-FALSY-FALLBACK-01 — omitted and empty axes both fabricate a
     dense domain.** The finite-product sparse-pyramid compiler uses
     `coordinate_axes or dense_axes`, conflating absence with an explicitly
     empty relation. Require a structural dense-versus-declared-axis operand,
     or require authored axes at every call, and delete the truthiness fallback.
166. **FINITE-EXPLICIT-ROOT-SERIAL-01 — the sole explicit expansion still
     loops over every causal root and emission.** Moving the old complete-row
     materializer into `_explicit_rows` made its name private but preserved a
     `document_groups × groups × repeat_count × emissions` Python traversal,
     with GPU allocation/appends per root/emission before one global lowering
     sort. The compact authority already represents repeated roots affinely and
     `unrank_finite_product_rows` lowers arbitrary canonical row identities.
     Form the complete canonical identity relation once, use that shared affine
     unrank to obtain address/root/stage/coordinate columns, and lower the
     packed result; delete the root-serial expansion rather than relocating it.
167. **EPSILON-UNBOUNDED-CARRIER-01 — a parallel logical edge field is executed
     as one unbounded physical tensor.** Standard training always evaluates
     epsilon-ZTC, while `task_basis_document_execution_workspace` sizes its
     workspace to at least the complete censored sequence length and
     `execute_epsilon_ztc_field` materializes all H-rank K/V rows, shallow QKV,
     and the eight-layer deep backbone in one physical span. A logical ragged
     batched field over every present edge does not authorize an
     `N×H`/`N×3H` carrier for the entire heterogeneous microbatch. Preserve one
     parallel causal field relation, but execute bounded row spans through the
     shared workspace and write their edge outputs into the final packed field
     product; physical capacity is not task semantics.
168. **EPSILON-DEGREE-PADDING-01 — edge attention transposition discovers a
     host maximum and pads every key block to it.** The epsilon estimator reads
     maximum candidate degree to the host, first globally stable-sorts every
     observed query/key block pair, then allocates a `key_blocks × max_degree`
     relation. Present CSR edges already carry exact ragged cardinality. Use
     their counts/offsets/owners directly in bounded attention lowering and
     delete the full pair sort, host maximum, and rectangular degree padding.

     **Ticket 26 intervention: capacity-bounded present-edge CSR covers.**
     Compile one device-side successor schedule from the present candidate CSR,
     document offsets, local causal-cone starts, and the configured physical row
     capacity. Each emitted cover owns a consecutive, nonempty candidate span
     inside one document, no more than one configured query block, plus exactly
     the causal K/V cone needed by those candidates. The covers are disjoint in
     candidate space and their union is the complete edge relation; they neither
     recur on a prior field value nor omit an edge. With one query block per
     physical cover, its exact query-to-key-block relation is lowered directly:
     live K/V blocks point to query block zero and the inverse relation has
     degree at most one. This deletes global pair sorting, host maximum-degree
     discovery, and rectangular degree padding while preserving the literal
     per-query parent and context mask.

     Concretely, vectorized `searchsorted` first assigns every candidate start
     its maximal legal successor. Fixed-count pointer doubling then computes
     reachability in that already-computed successor forest, so it only selects
     the partition cuts in parallel; it is not a recurrence in model states,
     estimator outputs, documents, or edge values. Folding those independent
     physical covers back at their original candidate positions is therefore
     exactly the same one-shot logical field evaluation.

     The bounded carrier and cotangent-replay construction is recovered from
     `620f3f7c` (`bound task-basis H-rank execution to causal spans`); the
     device-authored successor-forest partition is recovered from `052c973c`
     (`Parallelize epsilon field and sampled budget reductions`). Commit
     `3ef8702c` removed that bounded execution while unifying selection and edge
     inference; its parent is therefore the last intact reference for the
     schedule/replay algebra, not authority for the later unbounded carrier.

     The intervention sites are
     `src/dnn/modules/epsilon_ztc_estimator.py` (bounded one-query-block mask and
     candidate-span objectives), `src/dnn/modules/task_basis_operations.py`
     (successor schedule, span-local sequence remapping, bounded field
     execution, and capacity-owned workspaces), `tools/train_sit_task_basis.py`
     (span-local deep cotangent replay and shallow/deep objective accumulation),
     `codec/sit_task_basis_checkpoint_evaluation.py` (configured evaluation
     capacity), and `codec/task_basis_source_operations.py` (configured
     source-PDF capacity). The final packed shallow/deep products remain one
     logical field indexed by the original global candidate relation.

     The current implementation now follows that construction. The only
     retained full-field carriers are the two scalar field columns required by
     downstream PDF realization and decoder conditioning; H-rank states, raw
     inputs, QKV, attention block relations, and deep autograd graphs die with
     each yielded cover. Training records router loads on the first deep pass,
     replays the same bounded cone only for its state cotangent without a second
     receipt, and then releases it before the next cover. This closure has been
     reviewed by static source comparison and diff validation only; repository
     source and tests were not executed.
169. **TRAINING-TELEMETRY-CADENCE-DROPPED-01 — the configured publication
     cadence is ignored.** The ten-minute training configuration declares
     `telemetry_every_steps`, but the current trainer scalarizes loss, performs
     a CUDA synchronization, and emits telemetry after every optimizer update.
     The predecessor of `65f97f1c` read the cadence and conditioned
     publication. Restore that configuration-owned cadence and keep ordinary
     updates free of publication-only scalarization and synchronization.
170. **TRAINING-DOUBLE-SYNCHRONIZE-01 — consecutive updates retain two global
     barriers.** The trainer synchronizes after one update and again before the
     next timed update even though no asynchronous work intervenes that needs a
     second fence. Retain the synchronization that closes an explicitly timed
     or published interval and delete the redundant leading barrier; do not
     make a controller or liveness ceremony out of timing.
171. **CAPACITY-PARTITION-QUADRATIC-01 — physical span cutting repeatedly
     searches the entire remaining logical tail.** `local_causal_cones`
     recomputes all prefix-union sizes for every emitted span and converts the
     chosen device scalar to a host integer each iteration, producing worst
     case quadratic work plus one synchronization per cut. Compile the
     monotone capacity partition once with bounded device-side scans and retain
     its offsets; do not rediscover every suffix after each cut.
172. **LOCAL-CONE-RECOMPILE-01 — the same causal dependency cones are compiled
     at scheduling and again for every execution span.** Encoder continuation,
     decoder, and dependency paths repeatedly call
     `packed_causal_recompute_span` over the full available relation, while
     `local_causal_predecessor_starts` also host-reads a document maximum.
     Retain the compiled cone/start relation with the schedule and slice it for
     execution; document offsets already own the document count.
173. **COMPLETE-FOLD-RETAINED-RESCAN-01 — every complete cover scans the full
     retained selection.** The selected canonical positions are sorted, yet
     `_fold_task_basis_source_complete_values` builds a full Boolean membership
     mask for each cover. Use two `searchsorted` interval bounds and slice the
     retained relation once; work must scale with retained rows plus covers,
     not their Cartesian product.
174. **LOSS-DENOMINATOR-REFOLD-01 — an invariant complete-row scalar count is
     reduced for every decoder span.** Compute the value-loss denominator once
     per packed microbatch from the prepared layout and reuse it across spans;
     decoder physical partitioning does not redefine the task population.
175. **SELECTED-MEMBERSHIP-RESORT-01 — decoder spans repeatedly rebuild the
     same selected-row membership index.** Selection is sorted once during
     decoding preparation, but dependency execution and lazy value overlay
     rebuild/sort equivalent membership relations for every span. Retain one
     canonical complete-row-to-selected-row index in the prepared decoding
     product and slice/query it without repeated sorting.
176. **HAAR-EXPLICIT-COMPACT-RECOMPILE-01 — explicit decoder expansion rebuilds
     the compact Haar authority it already owns.** `_explicit_layout` calls
     `complete_haar_document_support`, scalarizing shapes/levels per document,
     then `compile_explicit_haar_task_basis_layout` invokes the uncached compact
     compiler again from host lists before global lowering. Expand the retained
     `PackedCompactHaarTaskBasisLayout` directly into the necessary explicit
     decoder topology; do not recompile its planes, blocks, stages, or support.
177. **COMPACT-EXPLICIT-RECLOSURE-01 — an already closed compact selection is
     closed again over the explicit graph.** After projecting compact canonical
     row identities through the explicit swizzle, `realize_task_basis_sources`
     calls `select_rows`, which builds a full-node mask and invokes ancestor
     closure again. The compact selector already proved closure. Induce the
     explicit selected topology directly from the projected retained nodes and
     delete the redundant full-graph closure pass.
178. **ENCODER-ROUTER-RECEIPT-FORWARD-01 — router accounting buys a discarded
     whole-encoder traversal.** `execute_packed_task_basis_forward` runs every
     selected encoder row under no-grad solely to populate expert-load counts;
     decoder dependency spans subsequently execute their required encoder rows
     and replay them with gradients. Activation recomputation is the bounded
     memory contract, but the additional whole pass is not model algebra.
     Count each owned logical row during the real/checkpointed traversal and
     delete the receipt-only encoder forward.
179. **ROUTER-REPLAY-SNAPSHOT-01 — every dependency replay clones and restores
     all layer load counters.** `recompute_packed_causal_transformer_without_load_receipt`
     performs per-layer tensor clones and copy-backs solely to suppress double
     accounting. Provide a count-disabled replay or explicit ownership mask so
     replayed activations cannot mutate the receipt, and delete the snapshot
     launches.
180. **CAUSAL-UNION-DYNAMIC-COMPACTION-01 — bounded execution first creates a
     dynamic compact relation and then a fresh padded carrier.** `union_rows`
     uses CUDA `nonzero` to discover a variable run count for every recompute
     span; `capacity_padded_span_operands` immediately allocates and zeros a new
     `[capacity,H]` tensor. Let the capacity-owned workspace retain bounded
     positions, states, and terminal masks directly. Fixed physical capacity
     is required; per-call dynamic compaction, host sizing, allocation, and
     padding are not.

     **Ticket 31 intervention: compiled monotone causal-cover CSR.** For one
     immutable packed logical layout, compile the one-layer predecessor map
     from the supplied document offsets (never a host-read maximum document
     ID), compose it to the configured layer depth once, and retain the exact
     cone start of every present row. For any sorted owned-row relation, the
     incremental union interval of request `i` begins at
     `max(cone_start[i], owned[i-1] + 1)`, except that the first row of a cover
     begins at its own cone start. Its length is nonnegative (repeated endpoint
     requests add no dependency rows) and the charged prefix is monotone. One
     vectorized `searchsorted` computes the maximal
     legal successor of every possible cover start; fixed-count pointer
     doubling over that precomputed successor forest selects all greedy cover
     boundaries in parallel. This is schedule compilation, not model
     recurrence or per-document execution.

     Lower the selected boundaries once to packed input/output CSR:
     `span_input_offsets` partitions all exact dependency positions,
     `span_output_offsets` partitions the disjoint/exhaustive requested output
     relation, and `output_input_positions` is its direct foreign key into each
     span input. Reachable starts are exactly the successor of the preceding
     reachable start (with the next nonempty request group beginning at the
     preceding group's limit), so concatenating the ordered starts with the
     final stop is the CSR offset law; it is not an inferred runtime property.
     If one request plus its additional charge cannot fit, compilation retains
     its exact `span_physical_row_counts` witness and the consuming boundary
     validates the whole cover relation before yielding its first span, then
     fails before any model execution. It is never admitted by widening or
     truncating the configured capacity.

     The forward pass, activation replay, receipt pass, decoder continuation,
     and epsilon estimator slice their prepared schedule relation; none
     recomputes cones or discovers union runs. Capacity-owned transformer
     workspaces retain the fixed block-rounded state, logical-position,
     document-ID, and terminal carriers. Each call overwrites their live prefix
     and terminal rather than allocating and padding a fresh carrier.

     Intervention sites are `src/data/local_causal_cones.py` (compiled layout,
     vectorized successor partition, and input CSR),
     `src/data/task_basis_document_execution.py` and `src/data/header.py`
     (delete the alternate task-specific schedule/export),
     `src/dnn/modules/capacity_execution.py` and
     `src/dnn/modules/packed_causal_transformer.py` (capacity-owned carriers,
     sole prepared-span executor, and deletion of dynamic recompilation),
     `src/dnn/modules/sparse_packed_attention.py` (fixed carrier document
     cardinality), the prepared encoder/decoder products, and
     `src/dnn/modules/task_basis_operations.py` (compile each immutable encoder,
     decoder, and censored epsilon layout once, then migrate every consumer).
     The implementation now has only that schedule compiler and
     `continue_packed_causal_transformer` executor. Receipt, epsilon deep
     execution/replay, decoder continuation, and decoder-to-encoder dependency
     replay pass intact prepared spans; the former tail partition, union-run,
     recompute-span, and per-call padded-carrier APIs and exports are deleted.
     This closure was checked by static source/diff inspection only; repository
     source and tests were not executed.
181. **FINITE-UNRANK-REPEATED-SCAN-01 — affine row unranking repeatedly scans
     the entire requested relation.** `unrank_finite_product_rows` runs a full
     Boolean comparison and dynamic `nonzero` for each document/run and again
     for each emission; `_row_columns` repeats those document/run/emission
     scans to form addresses. Complete explicit expansion therefore remains
     proportional to requested rows times descriptor count even after deleting
     the literal per-root loop. Compile compact run and emission interval ends
     once, locate every requested row with segmented search, and gather/scatter
     each output column in a bounded number of passes. One unrank result must
     feed addresses and explicit coordinates without rescanning K for every
     descriptor.

     Resolved statically on 2026-09-03. The sole compact layout compiler now
     retains one `_RowIndex`: global canonical run ends are monotone under the
     already-authored document prefix plus each run's `complete_row_origin`,
     and emission ends are monotone under one descriptor-space prefix plus
     each emission's `generator_row_origin`. `unrank_finite_product_rows`
     performs one `searchsorted` over each endpoint relation, gathers run and
     emission operands, and calls the shared row-batched
     `mixed_radix_coordinates` operation for axis positions before gathering
     explicit coordinates. `_row_columns` consumes
     that same unrank result and the packed coordinate/address axes in three
     bounded scatter passes (node ordinal, declared coordinate columns, and
     within-node columns); it contains no document, run, or emission loop and
     no dynamic `nonzero`. `_explicit_rows`, bounded selection, epsilon edge
     construction, audio PCM requests, and motion/pulse value requests all use
     this one compact row index. The packed emission matrices are well-formed
     because every emission of one compact finite-product functional has the
     same declared support rank and address width; absent within-node address
     lanes form an exact zero-width matrix, while padded absent lanes use a
     masked safe address column. This is source inspection evidence only; the
     repository source was not executed before commit.
182. **TARGET-SOURCE-DYNAMIC-ROUTING-01 — every decoder span rediscovers its
     contiguous source groups.** `materialize_task_basis_values` constructs a
     row-sized source-position tensor and applies CUDA `nonzero` once per
     configured source. Packed route offsets already declare contiguous source
     ownership. Slice each source interval directly and acquire only its absent
     subspan; do not dynamically compact a relation whose grouping is retained.
183. **RETAINED-SELECTION-REVALIDATION-01 — realization host-checks a join it
     just constructed.** `_realized_task_basis_source` search-sorts selected
     identities into the retained cache and then calls `torch.equal`, forcing a
     device Boolean synchronization to re-prove construction-owned alignment.
     Make the retained-position join the sole construction and consume its
     indices directly; malformed authority is rejected where it is authored,
     not revalidated on every draw.
184. **SERIALIZED-SWIZZLE-INVERSE-REBUILD-01 — immutable explicit layouts
     rebuild their inverse row permutation on every selection projection.**
     `serialized_row_positions` allocates and scatters an inverse over all
     complete rows each time a bounded compact selection enters the decoder
     layout. Retain the inverse beside the layout's existing forward swizzle at
     layout construction and gather it directly; one immutable permutation has
     one owner and two stored directions when both are repeatedly consumed.
185. **DEAD-CONDITIONING-OMISSION-FOLD-01 — epsilon preparation computes an
     unread O(N) telemetry product.** `prepare_epsilon_ztc_relation` always
     invokes `encoder_conditioning_omission_counts`, compacting rejected nodes
     and reducing complete and selected scalar counts, but
     `PreparedEpsilonZTCRelation.conditioning_omissions` has no consumer.
     Delete the field, fold, and export rather than preserving dead receipt
     telemetry in every training cover.
186. **EPSILON-FIELD-DEAD-RETENTION-01 — training retains full edge fields
     after their backward has consumed them.** `_train_epsilon_ztc` detaches
     and returns both shallow and deep O(E) fields; the packed cover rebuilds
     `EpsilonZTCFieldExecution`, while the remaining forward reads only the
     dependency physical-row count. Retain the scalar objective and execution
     receipt needed after epsilon backward, release the fields and target
     sequence before decoder spans, and keep full deep-field return only in the
     distinct PDF-inference operation that consumes it.
187. **GRADIENT-ACCUMULATOR-SPAN-SCAN-01 — every bounded backward triggers a
     whole-model parameter traversal.** Metadata, epsilon, decoder, and encoder
     dependency spans each call the external gradient accumulator; every
     nonfinal call scans all buckets, foreach-adds all live gradients to FP32
     storage, then loops over every parameter to clear `.grad`. Exact FP32
     accumulation is required, but its cost must scale with live gradient
     buckets rather than physical span count times the complete parameter
     population. Use bucket/gradient hooks or coalesce disjoint retirements
     while preserving FP32 accumulation; do not restore BF16 accumulation.
188. **ATTENTION-CONFIG-DOUBLE-BIND-01 — attention fields are enumerated and
     read twice.** Transformer and epsilon-estimator mapping patterns list the
     same nine keys, then `_attention` indexes those keys again from the entire
     outer mapping. Structurally bind the exact attention product once, let the
     two outer products capture and pass that projection, and delete the second
     enumeration without restoring a field registry.
189. **EXECUTION-RECIPE-ERROR-COLLAPSE-01 — malformed current recipes are
     reported as an obsolete schema.** A v3 recipe with a missing or extra
     field falls through to the generic schema-version `ValueError`, whereas
     the removed exact reducer distinguished field-shape failure. Add a current
     schema/malformed-product structural arm that reports a `TypeError`; keep
     retired or unknown schemas as version errors.
190. **DECODER-UNUSED-COUT-01 — training restores task-coordinate values that
     it never consumes.** `decode_task_basis_document_span` gathers population
     sigma and applies `c_out` to every decoder span, but training uses only the
     normalized output before `c_out`; checkpoint evaluation is the sole
     consumer of restored values. Return normalized rows/layout from the shared
     decoder span and let evaluation invoke the existing task-coordinate
     restoration functional. This preserves the declared loss boundary while
     deleting unused training work.
191. **EPSILON-DENOMINATOR-REFOLD-01 — shallow and deep objectives rebuild the
     same full-edge normalization.** Each objective creates an identity
     `arange(E)`, gathers already aligned targets, and recomputes candidate
     document/count denominators. Retain one aligned per-candidate denominator
     with the prepared target relation or compute both objectives in one fold;
     delete identity gathers and the duplicate O(E) reductions.
192. **DEAD-SPARSITY-DIAGNOSTIC-COLUMNS-01 — metadata encoding computes five
     unread full-edge metrics.** `encode_task_basis_metadata` reduces seven
     sparsity columns and retains them through decoder execution, while the only
     consumer reads the first two objective contributions. Delete columns
     two through six and their grouped correctness/precision/recall/density
     reductions; reporting diagnostics belong in an evaluator that consumes
     them, not every training cover.
193. **TRAINING-DECODED-GEOMETRY-DEAD-01 — training eagerly decodes geometry
     metadata used only by evaluation.** `decode_task_basis_metadata` runs the
     geometry RVQ decoder and rounds/stores integer geometry in
     `PreparedTaskBasisEncoding`, but only checkpoint evaluation consumes that
     product. Preserve metadata tokens and the RVQ fit objective for training;
     materialize decoded geometry only at the evaluation/presentation boundary.
194. **DECODER-LANE-CAPACITY-REDISCOVERY-01 — every decoder span host-discovers
     a scalar-lane capacity and dynamically compacts lanes.** The prepared
     source/layout already owns runtime scalar capacity, but decoder execution
     reduces `valid_counts.max()` and forms a Boolean-selected lane relation per
     span. Carry the declared packed scalar capacity once and apply the existing
     lane validity mask within that fixed product; do not make row spans
     rediscover value width.

     **Ticket 39 static resolution (items 174, 175, 178, 179, 186, 190, and
     194).** Packing's retained selected-row membership index now enters the
     prepared encoder/decoder relation intact, so decoder spans perform only
     `searchsorted` membership queries and never sort the selection again. The
     invariant complete-document scalar denominator is reduced once before the
     decoder-span loop. The discarded whole-encoder router-receipt traversal is
     deleted: the actual dependency forward owns its receipt and its backward
     replay calls the same continuation with receipt recording disabled. That
     explicit operand also deletes the former per-layer counter clone/restore
     replay function and export. Training epsilon execution retains one scalar
     objective and backbone-call count after each span releases its predicted
     fields; its edge-free document subproduct enters decoding after the outer
     epsilon relation and targets are released. Only PDF inference retains the
     complete deep edge field; its unused shallow inference pass and carrier
     are deleted.
     Decoder preparation retains the packed coefficient scalar capacity, each
     span masks that fixed lane rectangle without a maximum reduction or
     dynamic lane compaction, and emits only normalized coefficient values.
     The shared decoder-span execution binds those normalized values to the
     target for pre-`c_out` training loss; checkpoint evaluation alone invokes
     the existing task-coordinate restoration functional. The obsolete latent
     span product and its unread row-position/physical-count fields are
     deleted. Epsilon candidate scheduling uses one global request group while
     the span relation reconstructs its exact per-document CSR and attention
     mask. This closure was inspected statically; repository source and tests
     were not executed.
195. **TYPE-NAME-PIPELINE-ONTOLOGY-01 — finite-product products concatenate
     implementation stages instead of naming one mathematical role.** Closed
     statically on 2026-09-03 with no aliases. The implicit coefficient
     family is now `FiniteProductStructure`, `FiniteProductEmission`,
     `FiniteProductRowSelection`, `FiniteProductValuePlan`,
     `FiniteProductBlockRequest`, `FiniteProductSynthesis`, and
     `FiniteProductSynthesisState`. The integration products are
     `CompactFiniteProductLayout`, `FiniteProductPlan`,
     `FiniteProductSourcePlan`, and `FiniteProductValueRequest`; words such as
     `TaskBasisDocument`, `RequestedSourceBlockPlan`, `RecoveredFunctional`,
     and doubled `PackedCompact` no longer pretend these are additional
     authorities. The audio source uses the same finite-product names and its
     genuinely source-owned roles are `AudioWindowAnalysis`,
     `OpusDonorConfig`, `AudioRatePopulation`, and `AudioRateSelection`, with
     the donor configuration carried as `config`, not a second `authority`.
     `PopulationIdentityPrefix`, `_HaarTemplate`, and
     `AutoembeddingMicrobatch` similarly name their sole relation rather than
     retention/preparation stages. Every live Python caller/import/export was
     migrated directly and the old names are absent.

     The later row-index migration also left the public coordinate-only
     `unrank_compact_finite_product_emission_coordinates` with no caller.
     It and its export are deleted; the live address-bearing lowering and the
     document-level canonical row unrank remain the sole two distinct roles.

     The remaining long live names were inspected rather than shortened by a
     character quota. Refinement log-epsilon coordinates/curves, coefficient
     population laws and statistical coordinates, complete coefficient
     statistics, the document-layout template cache, artifact
     manifest/reference/catalog products, representative publication report,
     checkpoint session, value-materialization owner, reconstruction/metric
     accumulators, prepared evaluation microbatch, and decoder dependency span
     each name a distinct mathematical, artifact, cache, or execution role.
     Canonical `PackedSampledFields`, `PackedBasisRows`, and
     `TaskBasisSourceCase` remain unchanged as required. This is static source
     evidence; no repository source or test was executed before commit.
196. **METRIC-ARRIVAL-LAYOUT-NAME-01 — one metric-private type still narrates
     its enclosing pipeline.** `_PackedTaskMetricCoordinateRowsArrivalLayout`
     is only the three typed-buffer spans for a coordinate arrival; the shortest
     unambiguous role is `_CoordinateArrivalLayout`. Its module and callers are
     intentionally reserved to the separate metric/checkpoint ticket.

     Closed statically on 2026-09-03. The metric wire now defines and consumes
     `_CoordinateArrivalLayout` directly at all four sites; the old name and any
     alias are absent.

### 2026-09-02 second-wave closure record

The interventions below were made only after their algorithms were named in
the ledger above:

- Revision `b241be52` closes **COMPLETE-VALUE-CAPACITY-01**. The complete
  value fold consumes the source plan's declared scalar capacity and no longer
  reduces coefficient-row validity or synchronizes a device maximum to size
  its allocation.
- Revision `d31ecb04` closes **EPSILON-PDF-DRAW-VALIDATION-01**,
  **BUDGET-CARDINALITY-01**, **EPSILON-MEASURE-COMPACTION-01**, and
  **PDF-PRODUCT-NOMENCLATURE-01**. One generic immutable
  `Selection(pdf, budget)` crosses configuration, compact and explicit race,
  realized-source, evaluation, artifact, and trajectory boundaries. The five
  policy cases have short names, and the producer hierarchy, second realized
  selection carrier, parallel report fields, staging field names, old JSON
  keys, old case literals, aliases, and fallbacks are deleted. Budget
  allocation consumes its retained race shape. The budget pushforward retains
  device-side compact logical offsets inside a host-known maximum-capacity
  allocation, with absent atoms bijected to unread physical slack. Epsilon
  integration uses one stride-aware fp64 ragged fold per present edge; it does
  not materialize edge/atom pairs, host-size a cover loop, or revalidate
  construction-owned graph and measure facts on each draw. Evaluation,
  trajectory, and source-form wire identities advance to v26, v30, and v5.
  The exact pushed revision compiled locally; a clean disposable ws-2 worktree
  imported Torch 2.13.0, Triton 3.7.1, the shared header and configuration
  path, and round-tripped both uniform and log-linear `pdf`/`budget` policies.
  The worktree was removed after collection.
- **PDF-STAGE-MAX-01**, **EPSILON-DENSE-DISCONNECTED-01**,
  **SOURCE-OWNED-PDF-DOMAIN-01**, and
  **COMPACT-REPEATED-SEGMENT-01** remain open. `PriorPDF` is only the short
  policy name; this revision does not claim that the still-audio-only external
  prior is total over a joint source population. The subsequent audit also
  names **COMPACT-PREFIX-SECOND-IDENTITY-01** and
  **REPEATED-PRODUCT-PERMUTATION-01**, plus the prior audit's
  **PRIOR-REFERENCE-SUBSTITUTION-01**, **PRIOR-ZERO-MASS-01**,
  **PRIOR-LADDER-RESIDENCY-01**, and **PRIOR-CATALOG-COVERAGE-01**; none has
  yet been intervened upon.
- Revision `6367ee65` closes **PDF-STAGE-MAX-01** and
  **COMPACT-PREFIX-SECOND-IDENTITY-01**. Exact maximum-present-stage vectors
  are retained by the shared complete and compact row domains, computed once
  from rows or effective compiler declarations. The log-linear PDF gathers
  that vector and no longer scatter-reduces its input relation. The race prefix
  now contains only document offsets/identities, canonical document-local
  complete-row positions, and race ranks. Compact Haar and finite-product
  selectors unrank those canonical positions through their source-selected
  layout authorities; block/local prefix identities and the redundant
  block-to-plane/block-to-emission maps are deleted.
- Revision `6367ee65` also closes the functional behavior in
  **PRIOR-REFERENCE-SUBSTITUTION-01**, **PRIOR-ZERO-MASS-01**, and
  **PRIOR-LADDER-RESIDENCY-01**. Original selected PCM is the reference, every
  Opus rate remains a reconstruction, zero-total-gain documents receive raw
  uniform weights, and only one decoded rate is resident. The correction
  introduces no new selector or donor layout. The exact revision compiled
  locally, was pushed to `runtime/6367ee65`, and imported the shared header,
  Haar, finite-product, and audio-prior modules from a clean disposable ws-2
  worktree using Torch 2.13.0/CUDA 13.0; that worktree was removed after the
  receipt. **PRIOR-FINALIZATION-OWNERSHIP-01** remains open because the generic
  zero-gain terminal law still resides in audio integration.
- Revision `ce1f38f1` closes **REPEATED-PRODUCT-PERMUTATION-01** and the
  fixed-block finite-product component of **COMPACT-REPEATED-SEGMENT-01**.
  A compact segment now denotes the affine product
  `origin + repeat * stride + local`; the counter permutation is a reversible
  composition on arbitrary repeat and dyadic local coordinates rather than a
  mask over their generally non-dyadic product. Consecutive roots with equal
  effective pyramids retain one `GeneratorGroup` and one template emission
  set. Canonical rows remain root-major, and selection, closure, address
  lowering, and requested-value acquisition unrank them algebraically. Root
  spans, groups, and emissions have one compact-structure authority shared by
  audio, motion, and pulse; the selected source analysis remains opaque. The
  old per-root generator/emission copies, generator row-offset relation,
  duplicated compact/layout transport, and block identity maps are absent.
  Audio presently authors singleton groups because its overlapping
  window/rate generators need a further proof of identical affine templates;
  **COMPACT-REPEATED-SEGMENT-01** therefore remains open for any legal audio
  generator runs that can be shared.
- Revision `ce1f38f1` closes **PRIOR-FINALIZATION-OWNERSHIP-01**. The shared
  `RateDistortionFold` owns `open_rate_distortion_fold`, `set_reference_`,
  `accumulate_rate_`, and `rate_distortion_pdf`; the old sentence-length API
  and exports are deleted. Zero-gain totalization is now the common fold's
  terminal operation, while audio only streams reference and donor covers.
  The revision compiled locally and imported the joint source integration from
  a clean pushed ws-2 worktree. The first real training invocation then exposed
  **TRAINING-TELEMETRY-CONFIG-01** before coefficient planning; its disposable
  runtime worktree was removed after the failure was recorded.
- Revision `3d9b1a07` closes **CHIRP-BLOCK-02** by deleting the second
  uniqueness, inverse, and replay relation for already disjoint fixed blocks.
- Revision `f1c619ad` closes **LOSS-ACTIVE-01** by reducing the
  mandatory-root-complete document relation directly.
- Revision `db0760c5` closes **TEXT-BVH-01** by deleting the unconsumed BVH
  implementation and its acquisition-time construction.
- Revision `01379376` removes the packed-Haar document cardinality component
  of **JIT-CARDINALITY-01**. Revision `8361caed` removes the selected-text
  hash-mask component. The identifier remains open for any other
  data-cardinality specialization found in a live path.
- Revision `3ad6fa47` closes **TEXT-TRANSPORT-02** by allocating the authored
  scene and coverage workspace from CPU record geometry before transfer.
- Revision `8361caed` closes **TEXT-IDENTITY-01**, **TEXT-DYADIC-01**, and
  **TEXT-HASH-ARENA-01**. Text acquisition now carries the document-local
  complete-row ordinal, indexes one scalar relation, and evaluates the
  exact-dyadic interval functional directly. No five-column key or
  acquisition-local open-address table remains.
- Revision `a3ebd876` closes **HAAR-RECTANGLE-01** by deleting the now-dead
  Python launcher, Triton kernel, header import, and export. The shared
  odd-tail interval algebra used by general packed Haar analysis remains.
- Revision `bc0ac299` removes the Dragon evaluation component of
  **ACTIVE-01**: the planned Python document shapes now size the terminal
  raster relation without a device-offset readback. **ACTIVE-01** remains
  open for the source-selection compactions named in its original entry.
- Revision `29c1193c` closes **PRECOND-01**. Both population laws are compiled
  once into immutable indexed programs; row binding performs direct sparse
  lookup or one rectangular float64 Clenshaw evaluation. The per-entry
  complete-row scans and draw-time host synchronizations are deleted.
- Revision `87faf7e5` closes **PDF-02**. The compact weighted race now uses one
  segmented device prefix scan and one document-bounded lexicographic merge;
  host enumeration of equal segment lengths, three global stable sorts,
  regrouping, and retained-mask compaction are deleted.
- Revision `289cdcea` closes **LAYOUT-01**. Structurally distinct cold compact
  Haar declarations retain the original single vectorized compile, while
  recurring declarations reuse the run-owned immutable layout-template cache.
  The former bounded-branch cache bypass no longer exists.
- Revision `ccf8c1bf` closes **RASTER-01**. A raster schedule now owns its one
  transport relation and terminal sampled-field geometry; normal acquisition
  consumes it intact, while bounded chunks consume the caller-known interval.
  The duplicate active-document uniqueness/inverse relation, CPU projections,
  decoded-tuple reconstruction, and fresh pinned slab allocation are deleted.
- Revision `d36e0aee` closes **HAAR-ALGEBRA-01**. Packed low/low and requested
  analysis call one child-address, odd-tail liveness, normalization, and
  orientation-sign functional; their inlined copies are deleted.
- Revision `6eb9103a` closes **AUDIO-COMPACT-01**, **CHIRP-SELECT-01**, and
  **CHIRP-ANCESTRY-02**. Finite-product emissions retain per-axis coordinate
  domains rather than one row per Cartesian node; bounded closure resolves
  only selected nodes and actual ancestors, and stage coordinates use the
  required stage-relative prefix shift.
- Revision `964aaffb` closes **ANALYSIS-PLAN-DUP-01** and the repeated-schedule
  component of **HAAR-ANALYSIS-01**. Dragon and raster source plans retain the
  packed Haar analysis schedule authored with their immutable geometry;
  acquisition projects or consumes that schedule instead of recompiling it.
  The packed analyzer itself remains live pending the separately named
  lifetime work.
- Revision `ad11b489` closes **TEXT-03**. Source-owned text authoring, layout,
  glyph-count, candidate, reduction, and reducer-workspace arenas are retained;
  one CPU-authored per-codepoint coverage bound sizes current views without a
  terminal device read, while retained high-water capacity no longer expands
  launches.
- Revision `69590caa` closes **CHUNK-01**. One document-offset projection now
  supplies contiguous row spans; chunk acquisition slices the aligned product
  and copies directly into the packet destination, deleting whole-selection
  scans, reconstructed selections, and indexed scatter.
- Revision `da930e66` closes **ACTIVE-01**. TinyStories and Dragon consume the
  caller-owned planned document interval directly; full groups borrow their
  plans intact and bounded chunks slice that interval once. The redundant
  selected-document unique/sort/inverse relations and device-to-host identity
  transfers are deleted. Raster already consumes the same full-plan/interval
  contract; its plan-time catalog-member deduplication is not active-document
  rediscovery.
- Revision `b6403a1a` closes **PACKET-01**. Document-offset tails and population
  foreign keys are concatenated first and rebased by one packed owner
  relation; document IDs follow from that one packed offsets authority. The
  source-group tensor additions and iterative offsets pack are deleted, while
  the packet boundary retains its one shared packed stage-to-affine-family
  projection.
- Revision `c118d7d0` closes **DRAGON-02**. One packed renderer maps its program
  ordinal through compact document block offsets and computes local raster
  ordinal, row, column, aspect-normalized coordinates, and the parametric field
  in-kernel. Python point chunks, raster-area-sized coordinate/owner tensors,
  and the unused generic point-rendering fallback are deleted. The remaining
  planning-time retention work is the separately open **DRAGON-01**.
- Revision `f3a4e44f` closes **CHIRP-BLOCK-01**. One rank-generic packed
  operation lowers requested fixed blocks to a C-order source ordinal and
  terminal-boundary bit per block cell. The rank-wide candidate-coordinate
  relation and per-document zero/scatter/concatenate restoration are deleted;
  zero extension is applied once before the shared packed analysis. Pulse
  receiver coordinates now lower directly from the same C-order ordinal.
- Revision `a1e529eb` closes **BUDGET-01**, **CLOSURE-01**, **ORDER-01**, and
  **HAAR-ANCESTRY-02**. Compact Haar geometry owns row intervals of constant
  effective present-graph stage and the exact mandatory source-root relation.
  A bounded proposal expands only through its actual present ancestors; tuple
  ordering coalesces complete-row identity and leaves the causal relation in
  document/stage/source-root/Morton order before the scalar budget cut. The
  open-address table, capacity-wide postprocessing, host cardinality/maxima,
  word-sized causal key, and post-cut sort are deleted. Odd-tail detail rows
  whose shifted predecessor is absent begin a new source root instead of
  aliasing an insertion point in another plane.
- Revision `ac0addd4` closes **DRAGON-01**. The source plan retains its one
  parameter draw and compact lattice execution schedule. Full acquisition
  consumes both intact; chunk projection slices tensor/parameter views and
  rebases absolute block/value origins inside the renderer without redrawing,
  retransferring, or rebuilding shapes and schedules.
- Revision `5f240582` closes **MOTION-01**, **MOTION-KERNEL-01**, and
  **MOTION-DEPTH-01**, and removes the motion-scene component of
  **JIT-CARDINALITY-01**. One immutable packed scene product crosses planning
  into acquisition. A single document-aware kernel maps requested field
  ordinals to four spatial supports, evaluates configuration-bounded depth
  lanes in parallel, reduces depth, and applies bilinear weights. The CPU
  document dispatch, support uniqueness, support-by-depth expansion, malformed
  duplicate kernel operand, sampled-cardinality specialization, and scalar
  device depth loop are absent.
- Revision `1d6ce7a7` closes **AUDIO-SYNTH-01** and **AUDIO-SYNTH-02**. Audio
  synthesis and generic finite-product synthesis now invoke one shared packed
  pyramid-inverse plan. Decoder spans add to one retained coefficient-slot
  arena; finalization executes the inverse once, after which only the
  audio-terminal inverse FFT, fixed dual modulation/window, and overlap-add
  remain in the audio module. No per-span complete inverse replay or
  audio-local pyramid inverse survives.
- Revision `6d7b0a76` closes **PDF-05**, **HAAR-COMPLETE-01**, and
  **HAAR-ANCESTRY-03**. Arbitrary dense complete-row PDFs are joined to the
  implicit layout by complete-row ordinal; eight fixed packed byte-radix
  passes select each document's exact bounded threshold, and only the bounded
  winners enter ragged ordering. Complete Haar lowering is one batched
  projection through the same present compact plane/block authority used by
  bounded selection. Singleton split/repack lowering, unconditional sparse
  ancestor expansion, and the competing raw stage/root formula are deleted.
  **PDF-03** is closed for uniform, fine-to-coarse, arbitrary dense, and the
  source-owned Opus prior; frozen/online epsilon artifact publication remains
  separate unfinished producer work and is not misreported as closed.
- Revisions `a8fb9e93` and `6d7b0a76` close **DONOR-01**. The immutable donor
  population owns duration buckets, stable tile-identity joins, and its
  rate-by-catalog record matrix once; draw and rate selection are indexed
  projections. The last stale schedule caller is replaced with the retained
  donor-source product.
- **WITHDRAWN-CHIRP-MANDATORY-01** caused no retained implementation change.
  The briefly staged redundant mandatory-emission product was removed before
  commit after review reached the pre-existing unconditional stage-zero
  lowering.
- Revision `3bbfa95d` closes **PULSE-01** and **PULSE-SPARSE-02**. Requested
  pulse rows are grouped by `(document, pulse, receiver)` trace; unique sorted
  fast-time requests share one trace/voxel evaluation and receive only
  waveform-supported contributions. The full voxel volume, full trace, and
  requested-row-by-voxel partial arenas are absent, and complete evaluation
  calls the same packed acquisition functional.
- Revision `9f8eb950` closes **HAAR-ANALYSIS-01**,
  **HAAR-PREACQUIRE-01**, **HAAR-COVER-DISPATCH-01**,
  **VALUE-MATERIALIZE-CALL-01**, **TEXT-COVER-REAUTHOR-01**, and
  **POPULATION-COVER-DUP-01**. Dragon and raster retain one native sampled
  field plus approximation pyramid after selection for every document-aligned
  acquisition interval. TinyStories retains its coefficient-native authored
  scene and analytic Haar projection plan over the same lifetime without
  rasterization. Complete measurement and coefficient-population measurement
  consume one shared document-local cover stream; the unreachable inner-plan
  match, deleted positional call contract, competing population cover loop,
  and transform-per-cover rebuilds are gone.
- Revision `9f8eb950` also removes the complete-block-coordinate component of
  **CHIRP-PLAN-01**. A finite-product plan retains document block-grid extents,
  temporal root coordinates, tail-aware root extents, and causal root spans;
  selected root-local leaves map algebraically to document-local C-order block
  ordinals. This mapping is identical for temporal rank zero, multiple leading
  temporal axes, and tail roots. **CHIRP-PLAN-01** remains open for any
  prebudget per-root pyramid or emission products still retained by compact
  planning; this revision does not claim their removal.
- Revision `6ccb0f31` closes **HAAR-INTERPRETATION-REACQUIRE-01** and
  **PREPARED-TARGET-REPACK-01**. Checkpoint evaluation retains each Haar
  terminal target during its existing acquisition; Dragon and raster copy the
  native interval, while coefficient-native text folds the already-produced
  complete cover values into one inverse. The prepared target product crosses
  packet composition intact, and the competing late Haar target materializer
  is deleted. Training and population measurement do not retain terminal
  forms. **TERMINAL-TARGET-REACQUIRE-01** remains open for audio, motion, and
  pulse; **HAAR-TARGET-RESIDENCY-01** remains an explicit bound on larger
  future evaluation groups.
- Revision `6ccb0f31` also discards the first unconsumed acquisition-footprint
  draft after naming **ACQUISITION-CAPACITY-UNIT-01**. No dimensionally mixed
  source charge, dead partitioner, or second acquisition policy is retained.
  **HAAR-OVERLAY-REACQUIRE-01** and
  **HAAR-BOUNDED-ACQUISITION-CAPACITY-01** remain open: coefficient overlays
  still need a bounded analysis lifetime, and document-count acquisition has
  not yet been replaced by one physically meaningful capacity law.
- Revision `3ef8702c` closes **PDF-PRODUCT-NOMENCLATURE-01**,
  **SOURCE-SELECTION-ORCHESTRATION-01**, **EPSILON-SYNTHETIC-RACE-01**,
  **NON-EPSILON-EXPLICIT-PREPARATION-01**,
  **LAYOUT-STAGING-BOOLEAN-01**, **EDGE-GEOMETRY-REPACK-01**,
  **DEAD-COMPLETE-SELECTION-01**, **EPSILON-CALLBACK-INDIRECTION-01**,
  **INFERENCE-PRODUCT-REPACK-01**, **AUDIO-FREQUENCY-WIDTH-01**,
  **SPARSE-AXIS-ORDER-01**, **AUDIO-COMPLETE-POSITION-DUPLICATION-01**,
  **AUDIO-TYPES-IN-SHARED-CORE-01**, **FINITE-LEAF-NOMENCLATURE-01**,
  **EMISSION-COORDINATE-RECOMPUTATION-01**, **DEAD-PYRAMID-API-01**,
  **AUDIO-FORWARDING-WRAPPERS-01**, **AUDIO-EVALUATION-NONE-FALLBACK-01**,
  **EPSILON-MEASURE-NOMENCLATURE-01**, **ROOT-SPAN-DENSE-EPOCH-01**,
  **COMPACT-EXPLICIT-ROW-IDENTITY-01**, **LAZY-DECODER-LAYOUT-AUTHORITY-01**,
  **EDGE-INPUT-ROW-ORDER-01**, **FINITE-COMPLETE-COVER-NAMESPACE-01**, and
  **HAAR-UNRANK-ROOT-NAMESPACE-01**. The producer hierarchy and pipeline-long
  epsilon names are absent; `Selection(pdf, budget)`, `EdgeDomain`, and
  `LogEpsilonMeasure` name the remaining relations. Compact Haar and
  finite-product selection share one policy orchestrator, current/frozen
  epsilon executes one packed causal edge field, and explicit decoder layouts
  cross the sole canonical-to-serialized swizzle. Audio's sparse common-scale
  hierarchy, affine runs, present roots, request lowering, and inverse dual use
  the shared finite-product representation without audio-only core products.
  Whole-tree bytecode compilation succeeded locally. The committed revision
  was pushed to `origin/main` and `ws2hub/runtime/3ef8702c-static-import` before
  a clean detached ws-2 worktree compiled and imported `src.data.header`,
  `codec.task_basis_source_operations`, and
  `codec.sit_task_basis_checkpoint_evaluation` with its Torch/Triton runtime.
  The disposable worktree was removed after collection. Local runtime import
  was unavailable because that interpreter has no Torch installation; this is
  an environment fact, not source evidence.
- The 2026-09-03 prepared-layout intervention closes
  **HAAR-EXPLICIT-COMPACT-RECOMPILE-01**,
  **COMPACT-EXPLICIT-RECLOSURE-01**, and
  **SERIALIZED-SWIZZLE-INVERSE-REBUILD-01**. Each
  `PreparedSourceDocumentLayout` now owns both exact directions of its row
  permutation: `serialized_input_row_positions` maps serialized rows to the
  source input namespace, and `input_serialized_row_positions` maps that
  namespace back to serialized storage. `lower_declared_document_layout`
  constructs the inverse once beside the forward permutation, packed layouts
  concatenate and rebase both directions, and selection gathers the retained
  inverse directly. The allocating/scattering projection functional and its
  export are absent.

  Explicit Haar expansion now accepts the already retained
  `PackedCompactHaarTaskBasisLayout`. One packed unrank of its complete row
  interval supplies addresses, stages, roots, and canonical row identities;
  source shapes and level counts supply vectorized axis, schedule, and source
  geometry; stage-zero compact blocks supply the root relation. The deleted
  support product, dense per-document address enumerator, host shape/level
  loop, and second uncached compact compile no longer exist. Finally, the
  compact selector's already ancestor-closed canonical positions cross the
  stored inverse permutation, mark their explicit nodes, and induce the
  selected topology directly. The former `select_rows` reclosure operation is
  deleted rather than retained as a second selection path. This is static
  source evidence only; repository source was not executed in this
  intervention.
- The 2026-09-03 literal-configuration compaction closes
  **CALLABLE-CONFIG-REGISTRY-01**, **ATTENTION-CONFIG-DOUBLE-BIND-01**, and
  **EXECUTION-RECIPE-ERROR-COLLAPSE-01**. One `literal_fields` operation
  validates each grouped exact schema and returns constructor-keyed values;
  task-basis configuration products and the immutable `_ExecutionRecipe` are
  constructed directly with `**fields`. Attention operands are projected once
  from that retained product. The callable reducer type, generic callable
  reducer, per-product reducer registries, and field-by-field execution-recipe
  reconstruction are absent. Current-schema recipes with missing, extra, or
  malformed fields raise `TypeError`; explicitly retired and unknown schema
  identities retain `ValueError`. This is static source evidence only;
  repository source was not executed in this intervention.
- The 2026-09-03 checkpoint-evaluation consolidation closes
  **CHECKPOINT-POLICY-WRAPPER-01**, **METRIC-ARRIVAL-TRANSPORT-01**, and
  **METRIC-PHASE-PRODUCT-01**. Raw checkpoint bytes cross one explicit-policy
  binder/loader; the resulting `BoundTaskBasisCheckpoint.policy` is the sole
  policy operand of the one session opener and evaluator. The paired task and
  autoembedding loaders/openers plus training-series redispatch wrappers are
  absent. One shared `CudaTypedTensorArrivalQueue` now owns typed publication,
  backpressure, and host consumption. The metric module retains only its wire
  layout and receipt codec, and checkpoint evaluation uses one queue for task
  and secondary relations rather than two metric-specific publisher/queue
  stacks. Mutable folding is named `TaskBasisMetricAccumulator`; finalized
  coefficient statistics, source identities, and source reconstruction cross
  relation construction and presentation intact as `TaskBasisMetricResult`.
  The union-typed `ConditionedTaskBasisMetricProduct` and intermediate source
  evaluation/artifact forwarding products are absent. This is static source
  evidence only; repository source was not executed in this intervention.

No new runtime experiment was needed to choose these interventions. They
remove relations and synchronizations directly named by the retained r18
profile and source/history comparison; learned-model kernels remain outside
the measured bottleneck.

The historical throughput comparison is also bounded precisely.  The August
23 direct-affine run at `ed729f46` performed `2,059 * 4 / 120`, or about 68.6
documents/second.  The r18 pre-wave profile reached 50.19 documents/second, a
1.37-times difference rather than an orders-of-magnitude learned-affine
regression.  The 1,695.521867 documents/second record at `9402b989` used a
different fixed 128-by-128, 1--727-token dense/VQ workload.  Its transferable
evidence is one staged effective-batch preparation and no unconditional
per-update global synchronization, not a coefficient-normalized throughput
denominator.  These corrections do not excuse the preparation errors above;
they locate them without attributing their time to negligible affine,
backward, or optimizer kernels.

### 2026-09-03 shared-runtime static receipt

Revision `50199501` was committed and pushed to `origin/main` and to ws-2 as
`runtime/50199501-static-import` before execution. Whole-tree bytecode
compilation succeeded locally and in a clean detached ws-2 worktree. The ws-2
Torch/Triton environment imported the shared header, source integration,
checkpoint evaluator and policy authority, training runtime, both policy
trainers, unified runner, and remote controller. The complete-autoencoder and
production-autoembedding joint configurations loaded through the literal
configuration algebra and resolved respectively to their declared checkpoint
policies and telemetry schemas. The disposable worktree remained clean and
was removed after collection. This is import and configuration evidence only;
it is not a training, throughput, metric, or reconstruction-quality claim.

### 2026-09-03 finite-product runtime receipt before third-wave intervention

Revision `d1929c26` was committed locally and pushed before execution in a
clean disposable ws-1 worktree. The motion-only ten-minute production
autoembedding run completed normally on one RTX 5090 after exercising the
shared compact planning, bounded selection, selected acquisition, embedding,
SiT, unembedding, and coefficient loss path. At step 4 it reported coefficient
MSE `0.0291936`; at step 44 and 562.37 training seconds it reported
`0.0172689`, with 28,160 presented documents and 50.37 documents/second. The
initial, middle, final checkpoints and complete telemetry were copied during
and after execution to `runs/remote_experiments/d1929c26-motion/`; the remote
worktree was then removed.

This receipt demonstrates that **FINITE-BLOCK-LOCAL-DTYPE-01** and
**FINITE-CLOSURE-STRIDED-COLUMN-01** no longer prevent production execution.
It is not four-source acceptance, image reconstruction evidence, a closure of
the remaining 1.36-times historical throughput gap, or evidence that the
three competing selector implementations are semantically equivalent.

## Completed compact series06 production-autoembedding evidence

Revision `3c840a6a40a42fd7beb3c328a8159e5a6879706b` evaluated the immutable
series06 initial, middle, and final checkpoints on `ws-1` and retained the
complete compact result on the Mac under
`figures/training_evidence/sit_joint_haar_audio_motion_pulse_chirplet_bounded_h_rank_series06_20260828_10min/production_autoembedding/`.
The separate remote receipt records `status = evidence_complete`; the v8
manifest contains 50 presentation files rather than the rejected Cartesian
artifact expansion.

The fixed representative and policy relation is identical at all three
checkpoints.  Target normalized RMS remains stable while output normalized RMS
is near zero:

| source | target RMS | output RMS, initial to final | error/target energy, initial to final |
| --- | ---: | ---: | ---: |
| Haar | 0.634460 | 0.060665 to 0.060616 | 1.045245 to 1.044980 |
| audio chirplet | 3.701731 | 0.080329 to 0.079835 | 1.012616 to 1.011769 |
| motion chirplet | 1.276654 | 0.060186 to 0.059889 | 1.059528 to 1.058798 |
| pulse-echo chirplet | 1.287147 | 0.031554 to 0.031413 | 1.013968 to 1.013488 |

This relation resolves the earlier ambiguity: the shared production affine
pair collapsed toward zero for all four sources, and seven nominal optimizer
updates changed the error-to-target ratios by only approximately 0.02 to 0.08
percent.  The retained WAVs, image reconstructions, motion videos, pulse-echo
videos, and time-indexed metrics are interpretive evidence of that same
coefficient-space result.  Audio clipping count is zero at every checkpoint,
and motion/pulse display denominators are fixed by their targets, so neither
clamping nor reconstruction-owned contrast can explain the collapse.  This is
the evidence that led to the optimizer/precision diagnosis above; it is not a
claim that the shared coefficient representation is intrinsically hard to
learn.

## 2026-08-28 addendum: correction 22 falsified

Correction 22 above is falsified by measurement and its closure claim is
withdrawn. The corrected mapping (stage zero -> coarsest, positive ->
refined) is shared in form only: the same documentation wave placed every
chirplet coefficient row at one common finest index, so audio, motion, and
pulse echo still never emit a stage-zero row, and the coarsest projection
family still trains on Haar approximation rows alone — the exact outcome
defect 22 recorded. Stage histograms at the configured sources
(2026-08-28): haar [1536, 4608, 18432]; motion [0, 0, 12288]; pulse-echo
[0, 0, 4608]; audio [0 x 12, 290560]. The ratifying flatness clause is
deleted from the revision plan by user directive; the requirement is
coarse-to-fine, causally ordered, coefficient-bearing coarse stages for
every source, with an invertible re-parameterization wherever the raw
family lacks containment (existence demonstrated in
`reports/2026-08-28-coarse-to-fine-existence/`). Ledger item 22 is OPEN
until the chirplet sources emit such rows.

## 2026-08-28 addendum: item 22 outcome changed for finite-product sources

The finite-product chirplet relation is now emitted as the per-root unitary
butterfly pyramid (see
`reports/2026-08-28-coarse-to-fine-existence/pyramid-implementation-evidence.md`).
Pulse-echo and motion emit stage histograms [384, 4736, 1536] and
[1024, 6144, 17408] with the exact dual preserved, stage-prefix synthesis
is a genuine monotone coarse rendering, and epsilon rejection empties fine
stages before coarse. Ledger item 22 remains OPEN for the audio
multi-window frame only.

## 2026-08-28 addendum: flat-contract artifact deletion

By user directive, every model artifact and derived evidence produced under
the flat-stage ("all coefficient rows at one common finest index")
contract is deleted: all `runs/sit_*` checkpoint/telemetry/evaluation
trees (~19 GB, including every series01-07 joint run and the failed-run
tombstones), `figures/training_evidence`, and the
flat-relation coefficient-population and semantic-forest figure sets.
Retained: `runs/remote_experiments` (job-ledger provenance only, no model
claims) and the dataset-service transport evidence (contract-independent).
Those runs demonstrated no accepted autoencoding and their epsilon
coordinates, population sigmas, and rate curves are non-comparable with
the pyramid contract by acceptance gate clause 7, so nothing comparable is
lost. The `coefficient_preconditioning` sigma tables in the source configs
were measured over flat relations and are STALE: they must be re-measured
under the pyramid contract before any new run. The first run under the
pyramid contract starts the evidence record over.

## 2026-08-28 addendum: ledger item 22 CLOSED

Audio now emits through the shared offset-aware butterfly pyramid (see the
fourth-pass section of
`reports/2026-08-28-coarse-to-fine-existence/pyramid-implementation-evidence.md`):
all 13 stages coefficient-bearing, roundtrip exactness preserved at
7.8e-16, one encoding schema across haar, audio, motion, and pulse echo.
No source retains a private fold, stage law, or basis-assignment scheme.

## 2026-08-28 addendum: frozenness abolished; online population law

The `coefficient_preconditioning` sigma tables declared "STALE: they must
be re-measured under the pyramid contract" in the flat-contract deletion
addendum are not re-measured; the category they belong to is deleted. A
frozen sigma is a copy of a derivable quantity — the data-form of code
duplication — and every declared analysis is unitary, so the population
second moment is per-document exactly computable (Parseval) and the
declared lattice symmetries make one document an ensemble (orbit
bootstrap). All four source members now declare
`{"law": "online_population_root_mean_square_v1"}`: a run-lived mergeable
float64 accumulator observes every document's live scalars at bind time
and the bound sigma is the exact running population RMS, seeded exactly by
the first document. Lemmas, EDM/EDM2 comparison, and probe numerics:
`src/data/coefficient_population_online.py` docstring and
`reports/2026-08-28-online-population-estimator/`. The offline
`coefficient-population` measurement subcommand and
`tools/measure_coefficient_resolution_band_population.py` are deleted —
frozenness has no pipeline. Commits 68974510..4d41798f.

## 2026-08-28 addendum: audio Opus donor replica lost; rebuilt

The first pyramid-contract run attempt (invocation 2aade733d40f4328,
revision 4d41798f) failed opening
`ghost_in_the_shell_audio_opus_donor_v1` digest 02d79583…: no reachable
replica. The donor artifact blobs are on no reachable disk (ws-1, ws-2,
controller all searched full-disk; ws-3/ws-4 are dark, consistent with
the preemptible-node hazard already recorded in session memory), though
runs earlier the same day reached one replica. The donor was rebuilt with
the authorized flow of `docs/audio-opus-donor-dataset.md` (builder on
ws-2 against the served ws-1 PCM population, committed worktree
4d41798f, durable output `/home/user/dataset-replicas/…-20260828-rebuild`
on ws-2's own non-preemptible disk). If the rebuilt descriptor digest
differs from 02d79583 (different ffmpeg build), the donor dataset
fragment is updated to the printed digest — a content-addressed identity
update, not a frozen statistic.

## 2026-09-03 complete-ledger static audit before the next intervention

This section reports source inspection. It is not a user quotation and does
not add a requirement. Items 1–196 were checked against revision `e47b598a`
plus the unexecuted source-realization collapse. The genuinely live set is:

```text
7, 9, 13, 28, 29, 31, 32, 33, 34, 35,
66, 70, 75, 76, 83, 91, 99,
106, 109, 112, 115, 118, 120, 121, 142
```

Item 142 is resolved by the unexecuted intervention recorded at its original
ledger entry. Every other numbered item is either proved closed by the live
source, explicitly withdrawn, or superseded by a later item. In particular,
the sentence-sized PDF-producer hierarchy recorded by older evidence files is
absent: the shared selection boundary is only `Selection(pdf, budget)`.

Two further defects were observed during that audit and are named here before
source intervention:

197. **AUTOEMBED-UNCONDITIONAL-SYNC-01 — standalone autoembedding fences every
     optimizer update whether or not it publishes a timed observation.**
     `train_sit_task_basis_autoembedding` calls `torch.cuda.synchronize`
     immediately after every optimizer step, while loss conversion and
     telemetry publication occur only on the configured telemetry cadence.
     Retain a fence only where a host-observed timing or publication interval
     requires completed device work; ordinary asynchronous updates must not
     acquire a global device barrier.

     **Resolved 2026-09-03 (static source intervention).** Ordinary updates no
     longer synchronize. Telemetry-due updates fence before observing duration
     and scalar metrics; checkpoint serialization remains the natural
     completion boundary. Repository source was not executed.
198. **PRIOR-REFERENCE-COVER-RESIDENCY-01 — the audio donor prior retains the
     complete reference coefficient relation despite a bounded cover API.**
     `audio_chirplet_prior` appends every cover's request, source positions,
     inverse positions, widths, and full reference coefficient tensor to a
     Python list before visiting donor rates. The per-cover row bound therefore
     does not bound aggregate residency. Fold reference state into the rate
     comparison without retaining all covers; the donor ladder and reference
     relation must be streamed or tiled under one explicit bounded working-set
     law.

     **Resolved 2026-09-03 (static source intervention).** The aggregate cover
     carrier is deleted. One bounded reference cover is folded through donor
     rates in increasing order and released before the next disjoint cover;
     only one decoded donor pack and one reference cover are live. Repository
     source was not executed.

Static execution receipt — commit `bdcdf7bc` was pushed to
`ws2hub/runtime/bdcdf7bc-static` before execution. A clean detached ws-2
worktree compiled `src`, `codec`, and `tools` and imported the coefficient
header, audio donor-prior module, source integration module, and standalone
autoembedding trainer. The remote worktree was clean and was removed after the
receipt. This establishes importability only; it makes no numerical,
throughput, training, or acceptance claim.

199. **TEXT-ODD-TAIL-BACKGROUND-NORMALIZATION-01 — analytic text background
     uses a full-dyadic root shortcut beside the generalized Haar law.** The
     revised selected-row functional evaluates glyph rectangles with the
     shared odd-tail interval weights, but still initializes each root
     coefficient with `2**level * background`. That scale is valid only when
     both root axes span exactly `2**level` live leaves. Initialize the
     constant background through the same two axis interval functionals over
     the actual document extent; clipped and unary tails must not acquire a
     second normalization law.
200. **TEXT-PRIVATE-HAAR-FUNCTIONAL-01 — a source reaches into a private Haar
     primitive after deleting its duplicate.** The direct text join imports
     `_haar_axis_interval_weight_sum_tl` from `haar.py`. Give the one shared
     interval functional a public coefficient-algebra name and export it from
     the coefficient header; do not retain a text wrapper or a second copy.

201. **FINITE-SPARSE-LEAF-DOMAIN-01 — requested finite-product values unrank a
     physical rectangle instead of the declared sparse leaf axes.** The value
     index records `pyramid.leaf_extents`, while executable leaf cardinality
     and order come from the actual `source_leaf_axes`. Dense motion and pulse
     happen to make those relations equal; a sparse or permuted axis does not.
     Retain the declared leaf-axis coordinate product once and use it for
     generator offsets and source-block ordinals.
202. **FINITE-TEMPLATE-REPEATED-SCAN-01 — template batching scans every active
     generator and request once per global template.** Per-template `nonzero`
     passes make grouping cost `T * (G + K)` and construct empty batches for
     inactive templates. Build one template order and CSR over active
     generators, retain request ownership through that order, and dispatch only
     present template spans.
203. **FINITE-AUDIO-REQUEST-FORK-01 — audio retains a second implementation of
     shared finite-product request and pyramid execution.** PCM coordinate
     realization is source-owned, but audio separately uniques and sorts
     generators, host-unranks them, constructs per-generator requests, and
     loops pyramid analysis. Route audio's source-coordinate projection into
     the same packed generator/request/template functional as motion and pulse,
     then delete the duplicate grouping and transform loop.
204. **PYRAMID-TEMPLATE-GPU-EQUALITY-01 — immutable template identity is
     rediscovered by comparing device tensors in Python.** `same_pyramid`
     performs repeated `torch.equal` calls during finite value-index
     construction and audio affine grouping, forcing device-visible control
     flow for each candidate. Assign template identity at construction and
     transport its scalar foreign key; do not compare tensor payloads to infer
     identity later.
205. **AUDIO-PHASE-TEMPLATE-CARTESIAN-01 — an audio cache miss compiles every
     window family for every rate-assignment phase.** Only one phase is selected
     per document, yet the cache retains `window * rate` support and pyramid
     products, constructed on device through scalar/list readbacks. Retain one
     phase-independent window topology plus affine phase placement, author its
     immutable structural indices on CPU, and transfer the packed selected
     relation once.
206. **INVERSE-TEMPLATE-GPU-EQUALITY-01 — finite-product inverse dispatch also
     rediscovers template identity from device tensors.** `invert_pyramids`
     groups only consecutive blocks by repeated `same_pyramid` calls, adding
     Python-visible device equality to the serial-dispatch defect already named
     by item 121. Retain the construction-owned template foreign key through
     `PyramidInverse`, group all equal disjoint blocks by that key, and invoke
     each present template once without tensor comparison.
207. **AUDIO-PYRAMID-TEMPLATE-KEY-COLLISION-01 — the proposed audio template
     key mistakes sort permutations for coordinate identity.** A
     `source_leaf_axes` tensor records the ordering permutation applied to an
     axis, so distinct shifted or parity-sparse coordinate sets can share it.
     Template identity must include the actual finest coordinate axes together
     with the permutation/refinement widths that determine the butterfly; a
     permutation vector alone cannot authorize reuse.
208. **AUDIO-TOPOLOGY-TRANSFER-DUPLICATION-01 — analysis and synthesis disagree
     about where immutable audio topology crosses devices.** Analysis owns a
     private recursive NamedTuple transfer while synthesis constructs the same
     window topology directly on the accelerator, which both duplicates
     transport and forces template-key facts back through device tensors.
     Promote one source-neutral immutable tensor-product transfer through the
     coefficient header; compile structural topology on CPU and transfer the
     intact product once in both directions of the audio functional.
209. **HAAR-ACQUISITION-INTERVAL-ORDER-01 — bounded Haar reuse mistakes
     canonical storage identities for acquisition order.** Decoder rows are
     serialized causally, while `complete_row_storage_positions` is a
     canonical-input permutation and need not be monotone by document or
     acquisition interval. Applying `searchsorted` and contiguous slicing to
     those storage positions can omit or misassign target values. Group
     requests by their actual document interval, retain caller positions, and
     scatter each interval result back into the original request order; no
     monotonicity may be inferred from a different coordinate.

     **Withdrawn before intervention.** Although canonical storage identities
     are permuted within a document, document-prefix storage ranges remain
     disjoint and ordered. The searched boundaries are exactly those document
     prefixes, and decoder spans retain contiguous serialized order. The
     interval boundary predicates are therefore monotone; no source change was
     made for this withdrawn diagnosis.
210. **RASTER-DECODED-MEMBER-UNBOUNDED-RETENTION-01 — interval byte charges do
     not bound the run-owned decoded raster cache.** Raster acquisition retains
     every decoded catalog member ever visited, so resident host storage grows
     toward the full corpus even though source planning partitions the current
     request by encoded/native byte charge. Make decoded-member ownership match
     the active acquisition interval and release members outside it; immutable
     dataset blobs remain the durable cache and authority.
211. **RASTER-ACQUISITION-CHARGE-UNDERCOUNT-01 — the raster byte measure omits
     simultaneous native staging copies.** Acquisition can hold decoded member
     bytes, a packed pinned uint8 slab, a device uint8 transfer, and the float32
     sampled field/pyramid together, while the proposed charge counts only one
     native uint8 extent beside encoded and float storage. Count every
     simultaneously live source-authored allocation in the same byte unit, or
     shorten lifetimes so the omitted copies provably do not overlap.
212. **HAAR-INTERVAL-TRANSITION-DOUBLE-RESIDENCY-01 — bounded acquisition opens
     the next transform before releasing the previous interval.** Both complete
     cover traversal and lazy decoder acquisition retain the old transform
     while constructing its replacement, so transition peaks can approach two
     byte-capacity intervals. Clear the old owner before acquiring the next;
     accelerator allocator stream ordering, not a second live Python reference,
     owns completion safety.
213. **AUDIO-AXES-IN-GENERIC-RUN-01 — the generic affine-run carrier contains
     two fields used only by audio PCM projection.** Generic finite-product
     construction fills `source_leaf_axes` and `source_leaf_steps` with empty
     tuples, while audio request lowering alone traverses them. Move the exact
     affine source-axis relation into `AudioWindowAnalysis`, where PCM support
     is owned, and delete both fields from `AffineGeneratorRun` and every
     generic constructor; do not pad or repack source-special coordinates at
     the shared boundary.
214. **AUDIO-TEMPLATE-FK-IN-GENERIC-RUN-01 — one audio-only foreign key remains
     on the generic affine run after moving its source axes.** Generic finite
     construction writes sentinel `-1` to `source_template_position`, and no
     shared consumer reads it; audio already retains the real key in its
     source-owned run projection. Delete the generic field and both constructor
     arguments rather than preserving an unused modality slot.

     **Items 199–208 and 210–214 resolved statically on 2026-09-03.** For 199
     and 200, text background and glyph contributions call the one public
     `haar_axis_interval_weight_sum_tl` with actual axis extents, and the header
     exports that owner. For 201 and 202, finite source lowering recovers actual
     source-coordinate axes from each sparse pyramid, while one stable template
     order and active-template CSR build only present `PyramidBatch` products.
     For 203, audio compiles the same `FiniteProductValuePlan` as fixed-block
     sources and sends its PCM-projected leaf spectra through the same evaluator.
     For 204 and 206, `same_pyramid` is deleted; retained template foreign keys
     own both forward batches and global inverse grouping.

     For 205, one CPU `_AudioWindowTemplate` per declared shape retains every
     phase-independent family topology and affine run, and selected document
     phases only permute its rate assignment during packing. For 207, the shared
     CPU `audio_window_pyramid_keys` owner uses declared widths, the exact
     original-order time-coordinate axis, and the window-length/root-epoch pair
     that determines the frequency axis. For 208, analysis and synthesis both
     compile topology on CPU and move intact immutable products through the one
     header-exported `product_to` operation.

     For 210, decoded raster members are local to one interval materialization;
     durable source state retains identities/ranges and bounded staging, not a
     decoded corpus cache. For 211, each raster document charge includes both
     encoded copies, decoded/packed/device byte tensors, and the float32 native
     plus approximation-pyramid scalar relation. For 212, the sole acquisition
     workspace releases its old transform before acquiring a different source
     or interval. For 213 and 214, generic `AffineGeneratorRun` retains only
     source-neutral placement and its actual pyramid-template key; audio source
     axes, steps, and source-template identity live in `AudioWindowAnalysis`.
     No repository source or configuration was executed.

215. **CAUSAL-SCHEDULE-EXECUTION-RECOMPILE-01 — retained causal layout is
     lowered into an execution schedule repeatedly.** Epsilon iteration,
     decoder dependency discovery, and model forward each call
     `prepare_causal_schedule`; packed-span realization then copies every span
     bound from device to host for Python dispatch. Retain one prepared
     execution relation beside the causal layout and pass that immutable
     product to every consumer. Delete repeated schedule compilation and
     device-to-host span enumeration; do not add a cache or a second schedule
     representation.

     Resolved statically on 2026-09-03. `CausalSchedule` now retains the sole
     flat input/output execution relation and immutable host dispatch bounds.
     Epsilon training/inference and decoder execution consume schedules stored
     in their prepared products. Each decoder span constructs its one aligned
     encoder-dependency schedule at the boundary where it is consumed and
     releases it before the next span, avoiding both recompilation within that
     span and all-span residency. Capacity validation and one device-to-host
     bounds transfer occur once while each individual schedule is prepared.
     Python still dispatches those prepared spans. No cache or parallel
     schedule representation was added. This is source-inspection evidence
     only; repository source and configuration were not executed before commit.
216. **FINITE-VALUE-TEMPLATE-HOST-DISPATCH-01 — the shared finite value plan
     still exposes dynamic template spans to Python.** Active generators and
     requests are grouped once, but evaluation copies the active-template CSR
     bounds to a host list and loops over them. The template relation is
     construction-owned and finite: retain its dispatch bounds in the plan and
     execute present template spans without a request-time device readback.

     Still live after static review on 2026-09-03. Construction retains each
     run's template foreign key and a Python tuple of heterogeneous pyramid
     products, while the selected active generators, template order, and CSR
     bounds are request-time device tensors. A retained static bound cannot
     select a request-dependent Python topology without the same device
     readback. Looping over every construction template would restore empty
     dispatch and full-template scans rather than close the defect. The smallest
     algebraically honest resolution is one packed heterogeneous pyramid
     topology plus a segmented executor that consumes device template foreign
     keys and present-generator/request CSR directly; moving request planning to
     the host would merely relocate the synchronization. No speculative
     empty-template loop or second evaluator was introduced.
217. **FINITE-ACQUISITION-CAPACITY-IGNORED-01 — the shared byte capacity is
     realized only for Haar sources.** Motion, pulse, and audio finite-product
     paths force one interval covering the entire sampled source and lazy
     materialization repeats that whole-source acquisition. Partition every
     source by its declared acquisition-byte measure through one shared
     interval functional; source integration may supply the byte measure but
     may not bypass the configured bound.

     Resolved statically on 2026-09-03. `FiniteProductSourcePlan` now retains
     one source-authored byte count per document, computed by the shared
     sampled-field measure as row count times live scalar-lane count times
     scalar byte width. Audio, motion, and pulse construct that same product;
     the public `byte_partitions` operation applies the sole
     maximal contiguous byte-capacity partition to both Haar and finite-product
     plans. Every
     interval is within capacity unless one indivisible document itself is
     oversized, in which case the common law admits that document alone.
     Autoembedding acquisition, epsilon edge-input acquisition, complete-value
     covers, and lazy decoder/metric acquisition now consume this relation
     through one interval-to-final-storage operation. The Opus prior also folds
     one interval-local original PCM pack and one interval-local decoded rate at
     a time rather than materializing either complete source relation. The
     complete-cover path passes the declared acquisition interval—not the
     narrower row-cover document bounds—to the source operation, and lazy finite
     acquisition releases the sole retained Haar transform before processing
     its interval-local selections. No source-specific capacity branch or
     mutable finite cache was introduced. This is source-inspection evidence
     only; repository source and configuration were not executed before commit.
218. **HAAR-LAZY-TRANSITION-DOUBLE-RESIDENCY-02 — lazy acquisition keeps a
     caller reference to the old transform while constructing the next.** The
     helper clears its retained field, but the caller-local `transform` remains
     bound during right-hand-side acquisition. Give one execution owner the
     clear-and-acquire transition and release the prior transform before the
     next interval is constructed.
219. **HAAR-LAZY-CROSS-SOURCE-RESIDENCY-01 — acquisition residency is retained
     independently by every prepared Haar source.** The final interval of each
     source remains live, so aggregate storage can grow by one configured byte
     capacity per source. One execution workspace must own the active source,
     interval, and transform, evicting on either source or interval change and
     releasing at terminal consumption.
220. **TASK-BASIS-DOCUMENTS-OPAQUE-MUTABLE-STAGE-01 — an immutable document
     product carries source-specific mutable execution state.**
     `TaskBasisSourceDocuments.value_analysis: object` is a Haar cache and an
     empty tuple for finite sources. Remove the field and its modality-shaped
     sentinels. Acquisition state belongs to the execution workspace, not the
     coefficient document contract.
221. **RASTER-STAGING-POOL-UNBOUNDED-01 — completed pinned slabs accumulate
     outside the acquisition-byte measure.** The raster storage pool retains
     every undersized completed slab as request high-water marks grow. Retain
     at most one reusable high-water slab per actual allocation class plus
     genuinely in-flight slabs, and discard dominated completed allocations.

     **Resolved statically.** `task_basis_acquisition_workspace` now prepares
     the immutable source interval partitions once while one execution-owned
     workspace retains at most one active Haar `(source, interval, transform)`.
     Source or interval transitions clear that sole owner before acquisition,
     terminal training/evaluation consumption releases it explicitly, and
     `TaskBasisSourceDocuments` no longer carries mutable analysis state or a
     finite-source sentinel. Raster staging now retains one completed
     high-water slab per pinned/pageable allocation class; construction-owned
     row and scalar maxima make every later allocation dominate earlier slabs,
     while only incomplete event-owned transfers remain additionally live.

222. **TEXT-HAAR-MATERIALIZATION-FORWARDER-01 — text retains a public wrapper
     around its sole value functional.** `select_text_haar_transform_values`
     only unloads a `TextHaarTransform` into
     `materialize_requested_text_haar_values`, has one source-integration
     caller, and is exported through the coefficient header. Replace that
     caller with the materializer using the immutable product directly, then
     delete the wrapper and its exports; an alias would preserve the duplicate
     authority.

     **Resolved statically on 2026-09-03.** The sole source-integration caller
     now passes the intact `TextHaarTransform` product directly into
     `materialize_requested_text_haar_values` with `*transform`. The forwarding
     selector and its module/header exports are deleted, leaving one text Haar
     value materialization functional. No repository source or configuration
     was executed.
223. **COMPLETE-COVER-DOUBLE-RESIDENCY-01 — consecutive complete-value covers
     overlap in Python ownership.** The cover generator remains suspended with
     its yielded value tensor bound while the consumer also keeps that tensor
     as its loop target. On the next iteration both references survive while
     the generator acquires and constructs the following cover, so the
     configured row-cover bound can transiently admit two coefficient covers.
     Release the yielded cover in both frames before requesting its successor;
     the retained Haar interval transform remains independently owned for
     reuse within its acquisition interval.

     **Resolved statically on 2026-09-03.** The complete-value consumer now
     releases its cover-local value and position tensors after folding energy
     and retained rows, and the generator releases its own yielded value,
     position, row-layout, and selection references immediately upon resume
     before advancing. Therefore acquisition of cover `k + 1` begins only
     after cover `k` has no Python owner in either frame. This is
     source-inspection evidence only; repository source and configuration were
     not executed before commit.
224. **FINITE-ACQUISITION-CAPACITY-UNIT-02 — finite-product byte charges count
     only the terminal sampled field, not the live acquisition functional.**
     Audio, motion, and pulse populate `acquisition_byte_counts` with one
     float32 sampled-field tensor. Their selected-row materializers hold that
     tensor while allocating boundary-shaped blocks, complex spectra or audio
     window spectra, pyramid leaves/slots, and request-order values. Haar and
     raster charges already include their retained analysis relation, so the
     same configured byte capacity currently has incompatible physical meaning
     across sources. Replace the finite charge with a construction-owned bound
     over the actual simultaneously live acquisition relation; do not create a
     second partitioner or treat the row-cover bound as bytes.

     **Resolved statically on 2026-09-03.** The shared finite-product document
     module now derives one per-document live-byte bound from the sampled-field
     geometry and compact coefficient layout. It counts pinned and device
     sampled fields and separately enumerates the float32 boundary/phase and
     complex64 analysis operands, fold partitions and scratch, pyramid input,
     gather, retained partitions, fold scratch, concatenated slots, and
     request-order result; the charge is the larger of the analysis and pyramid
     live phases. Audio, motion, and pulse store this identical product on their
     `FiniteProductSourcePlan`, and the existing shared contiguous interval law
     remains the only partitioner. The conservative complete-document
     coefficient cardinality deliberately preserves the existing indivisible
     oversized-document rule instead of leaking row-cover policy into source
     planning. This is source-inspection evidence only; repository source and
     configuration were not executed before commit.
225. **OPUS-PRIOR-COVER-REDECODE-01 — every coefficient cover decodes the same
     interval-local donor ladder again.** `audio_chirplet_prior` nests donor
     rate decode inside the row-cover loop. A document interval with `Q` covers
     and `K` configured rates therefore performs `Q * K` immutable donor
     decodes although the decoded waveform depends only on interval and rate.
     The same nesting partitions on the byte count of the original PCM alone
     while original PCM, one decoded PCM pack, their pinned transfer buffers,
     and bounded coefficient work coexist. Reorder the fold so each
     interval/rate donor is decoded once while retaining only one bounded
     coefficient cover, and give the interval law an aggregate live-byte
     charge rather than a one-input charge.

     **Resolved statically on 2026-09-03.** The fold order is now document
     interval, then rate, then bounded coefficient cover. Each interval/rate
     donor reconstruction is decoded exactly once and released before the next
     rate; original PCM remains the immutable reference, while reference and
     reconstruction coefficient values live for only the current cover. Rate
     zero initializes each row's zero-reconstruction floor immediately before
     its first accumulation, preserving the same cumulative-minimum telescope.
     The sole shared contiguous interval law consumes the dimensionally explicit
     decode-versus-analysis peak recorded by item 229 below; no unexplained PCM
     or coefficient-image multiplier remains. An indivisible document may still
     exceed capacity under the shared singleton law. No repository source or
     configuration was executed.
226. **FINITE-EVALUATION-TARGET-DUPLICATE-ACQUISITION-01 — retained motion and
     pulse targets do not supply complete-cover coefficient acquisition.**
     Evaluation materializes and retains each complete sampled field before
     the coefficient-cover stream, but the motion/pulse cover branch ignores
     that exact field and evaluates the source functional again for every
     interval request. Audio already projects its covers from the retained PCM
     target. Give the shared finite block boundary one source-neutral projection
     from a retained `PackedSampledFields` target, so evaluation acquires the
     field once and training/population continue using request-local source
     evaluation. This is distinct from the already documented full-target
     residency bound.

     **Resolved statically on 2026-09-03.**
     `project_finite_product_target_rows` now compiles the shared request and
     block relation once, maps every requested block-local source ordinal into
     the retained `PackedSampledFields` document offsets, and applies the one
     finite-product analysis in caller row order. Motion and pulse complete
     evaluation covers consume this source-neutral projection; only the
     `None` terminal-target case used by training and population measurement
     retains request-local source evaluation. Audio continues using its
     overlapping-window projection from retained PCM. No repository source or
     configuration was executed.
227. **OWNER-MODULE-DEAD-EXPORT-01 — internal finite/audio names remain
     advertised by their owner modules outside the canonical header.**
     `FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN`, `FiniteProductSynthesis`,
     `recovered_finite_product_chirplet_functional`, `AudioWindowAnalysis`, and
     `audio_chirplet_rate_assignment_phases` have no repository consumer
     outside their defining file and are not part of `src.data.header`.
     Delete those `__all__` entries while retaining the internally used
     definitions; a private implementation is not a second public surface.

     **Resolved statically on 2026-09-03.** The five names remain private
     implementation details used only within their defining modules, and their
     owner-module `__all__` entries are deleted. None was added to the canonical
     coefficient header or retained behind an alias. No repository source or
     configuration was executed.

228. **FINITE-SOURCE-WORKING-SET-OMITTED-01 — the common finite byte measure
     starts after source evaluation.** Pulse acquisition constructs and
     simultaneously retains document, coordinate, trace, unique/restore,
     receiver, pulse, identity, seed, and noise relations before the common
     sampled-field boundary; their `int64` working set alone can exceed the
     downstream float/complex charge. Each source must author its exact
     per-document source-evaluation working-set bytes in the common unit, and
     the sole finite measure must compose the maximum of that phase with its
     shared analysis/pyramid phases. This is an operand of one capacity law,
     not a source-specific partitioner.

     **Resolved statically on 2026-09-03.**
     `finite_product_acquisition_byte_counts` now reduces only explicit int64
     per-document phase tensors, while `finite_product_byte_phases` authors the
     reusable shared value, pyramid, and fixed-block measures. Audio supplies
     only its compiler/read/FFT/pyramid phases. Motion and pulse compose their
     source-evaluation peaks with the retained fixed-block relation. Audio
     authors a bound
     over request compilation, immutable-corpus PCM packing/transfer, gathered
     windows, demodulation, FFT, and request projection. Motion authors its
     renderer and counter-noise relations. Pulse authors the coordinate,
     unique/restore, trace, renderer, and coordinate-noise relations, including
     conservative distinct-coordinate and sort workspaces. Padded terminal
     cells are charged from the complete finite row population rather than the
     smaller live source extent. The common phases additionally retain the
     value-plan/block-request int64 and Boolean relations, request-local source
     values, and boundary-expanded values that coexist during analysis. The
     shared acquisition partitioner remains the only partition law. No
     repository source or configuration was executed.
229. **OPUS-PRIOR-BYTE-MEASURE-SEMANTIC-COLLISION-01 — donor acquisition
     multiplies an already-composed finite charge as though it were raw PCM.**
     After the shared finite measure was introduced,
     `planned.acquisition_byte_counts` denotes a complete acquisition peak,
     but `_opus_prior_document_byte_counts` calls it `P`, multiplies it by
     seven, and adds thirty-two coefficient images. Those constants neither
     identify live tensor relations nor preserve the operand's meaning and can
     collapse the interval law to pathological singleton documents. Derive the
     prior peak from explicit reference/donor container, transfer, sampled
     field, coefficient-result, and shared analysis operands; delete narrative
     multipliers.

     **Resolved statically on 2026-09-03.** The Opus prior now takes the maximum
     of two dimensionally explicit phases. The decode phase contains retained
     reference pinned/device PCM plus donor container storage, subprocess input,
     decoded stdout, decoded backing buffer, and pinned/device transfer peaks.
     The coefficient phase contains retained reference pinned/device PCM, its
     retained float32 real/imag coefficient result, and the intact audio
     finite-acquisition peak already stored by `FiniteProductSourcePlan`. That
     composed operand includes the audio-authored request/PCM/window/FFT source
     phase and the shared analysis/pyramid phases exactly once. Each additional
     term is derived from the selected catalog container bytes, sampled-field
     geometry, compact document row counts, runtime scalar counts, and its actual
     dtype width. The `7x` and `32x` constants and their false interpretation of
     the composed plan charge are deleted; the shared contiguous interval law is
     unchanged. No repository source or configuration was executed.
230. **FINITE-REQUEST-COMPILER-RANK-WORKING-SET-OMITTED-01 — the finite byte
     measure retains request outputs but omits their rank-wide construction
     peak.** Row unranking and source-block compilation simultaneously allocate
     local/source leaf coordinates, block origins, template coordinates, and
     expanded block-grid extents while the value plan and requested block
     relations remain live. These `int64` tensors scale with total support rank
     and can exceed any rank-free row charge for an arbitrary-dimensional
     document. Include the compiler peak explicitly in the one common finite
     acquisition measure; do not impose a fixed-rank multiplier or create a
     document-specific compiler.

     **Resolved statically on 2026-09-03.** The sole finite acquisition measure
     now derives complete active-generator and source-block counts from each
     compact run's repeat count and actual pyramid leaf extents. Its compiler
     phase charges row-unrank coordinate extents, mixed-radix columns, axis
     positions, packed indices, coordinates, and coordinate widths at the
     retained emission rank; source-block lowering charges template leaf
     positions, local/source leaf
     coordinates, block origins, template coordinates, projected/expanded grid
     extents, and mixed-radix ordinals at the actual source rank. Item 231
     refines these cardinalities into their sequential lifetime peaks. No fixed
     rank, source case, or second compiler was introduced, and no repository
     source or configuration was executed.
231. **FINITE-COMPILER-PHASE-CONFLATION-01 — disjoint request-compilation and
     source-block-lowering workspaces are added as though simultaneously
     live.** Row unranking unwinds before source-block compilation begins, so
     summing both rank-wide scratch populations can pathologically shrink
     acquisition intervals without bounding a real peak. Conversely, the
     request phase must explicitly include value-plan generator leaf shapes and
     its sort/unique temporaries. Measure the two actual phases separately and
     take their maximum: request/unrank/value-plan compilation, then retained
     request plus source-block lowering. Do not use unrelated retained-vector
     overbounds as substitutes for a named allocation.

     **Resolved statically on 2026-09-03.** `finite_product_byte_phases`
     retains explicit byte tensors for row/value compilation, the completed
     value request, shared pyramid execution, fixed-block compilation, the
     completed fixed-block request, and fixed-block execution. The sole
     `finite_product_acquisition_byte_counts(*phases)` operation now only takes
     their pointwise maximum. Row unranking counts its twelve scalar and three
     actual-rank outputs once; value-plan storage is the exact shared bases
     behind its batch views, and serial template lowering uses the maximum
     present template rather than a sum. No repository source or configuration
     was executed.
232. **AUDIO-FINITE-PHASE-COMPOSITION-01 — the audio request is retained into
     shared pyramid execution but its bytes are placed only in a competing
     source peak.** `analyze_audio_rows` keeps the complete `AudioPCMRequest`
     and packed leaf tensor alive while `evaluate_finite_product_value_plan`
     allocates the shared pyramid/result relations. Split the source operand
     into its transient peak and retained boundary bytes, then add only the
     latter to downstream common phases; a maximum cannot represent values
     that actually coexist.

     **Resolved statically on 2026-09-03.** Audio supplies four complete phase
     operands to the same reduction: request compilation, dataset read,
     one-family FFT, and shared pyramid execution. Each downstream operand adds
     the complete retained PCM request and shared value request; FFT and
     pyramid operands also retain the packed source-position map, its
     request-order inverse, and the device PCM field. The shared pyramid work
     is therefore added to—not placed in competition with—the live audio maps.
233. **AUDIO-REQUEST-COMPILER-WORKSPACE-OMITTED-01 — audio request lowering
     charges its returned product but not its construction.** Per-family and
     per-batch generator/run/repeat selections, source window/frequency grids,
     concatenations, and unique/sort/inverse work are allocated while the
     generic value plan remains live. Dataset position-row acquisition also
     uniques requested positions before range packing. Measure these actual
     compiler/read phases separately and compose them with retained products;
     do not hide them under unrelated FFT storage.

     **Resolved statically on 2026-09-03.** The audio compiler phase now names
     generator/template projection, selected run/repeat axes, affine window and
     frequency grids, concatenation inputs, window unique/sort/inverse work,
     live masks, document expansion, and the final source-position
     concatenation. Row unrank is explicitly released once the shared value
     plan is built. The dataset-read phase separately includes position
     unique/sort work and range descriptors. Its packed positions and inverse
     remain charged through FFT and pyramid consumption.
234. **AUDIO-CONFIGURED-RATE-PER-DOCUMENT-OVERCOUNT-01 — one interval-global
     chirp-rate vector is charged once per document.** The analysis constructs
     a single configured-rate tensor for the active interval, but the byte law
     multiplies its size by document count. Retain or account for this fixed
     interval operand once; do not distort per-document additive charges with
     replicated global overhead.

     **Resolved statically on 2026-09-03.** The configured rate tensor is now
     authored once in immutable `AudioWindowAnalysis`, transferred with that
     product, and consumed directly by every interval. The request byte measure
     no longer replicates its storage across document charges, and the obsolete
     runtime configuration arguments were deleted from analysis callers.
235. **AUDIO-FIXED-BLOCK-PHANTOM-CHARGE-01 — the common byte function charges
     audio for a fixed-block source projection it never executes.** Audio uses
     `compile_audio_pcm_request` and `analyze_audio_rows`; only motion and pulse
     execute `compile_finite_product_source_blocks` and fixed-block analysis.
     A source-neutral capacity reduction may combine byte-valued phase
     operands, but it may not manufacture every possible source-to-leaf path
     for every source. Separate reusable phase measures from the one `max`
     reduction and supply only the phases the selected source actually runs.

     **Resolved statically on 2026-09-03.** Motion and pulse pass the common
     value compiler, actual fixed-block compiler, source evaluation plus its
     retained fixed-block request, and fixed-block execution. Audio passes the
     common value compiler followed only by its four PCM/window phases. The
     common phase product remains source-neutral, but the reduction never
     manufactures a source-block compiler or block-analysis phase for audio.
     No repository source or configuration was executed.
236. **FINITE-PYRAMID-LEAF-POSITION-OMITTED-01 — shared pyramid execution omits
     its template-local leaf-position relation.** For each present template,
     `evaluate_finite_product_value_plan` allocates an `int64` position grid of
     generator count times actual template leaf count while the retained value
     plan and complex leaf values remain live. Add that operand at the maximum
     actual serial-template cardinality to the reusable pyramid phase; do not
     substitute a coefficient-width or fixed-template bound.

     **Resolved statically on 2026-09-03.** The reusable pyramid phase now adds
     one `int64` template-local leaf-position relation at the exact maximum
     active document/template block cardinality already derived from run repeat
     counts and actual sparse pyramid leaf shapes. Audio and fixed-block paths
     both consume that same phase measure. No repository source or
     configuration was executed.
237. **REMOTE-RETENTION-ACKNOWLEDGEMENT-GATE-01 — the remote producer cannot
     terminate without a controller acknowledgement.** `remote_experiment` and
     `remote_session` expose retention contracts, `awaiting_retention`, and
     acknowledgement state that make workload completion conditional on the
     controller remaining alive and returning a ceremony token. This violates
     the quoted no-heartbeat/no-lease rule. The producer must retain one live
     workload log for continuous mirroring, then atomically publish its terminal
     manifest and exit marker and terminate; copying, digest verification, and
     local receipt publication remain independent controller work. Delete the
     retention contract, awaiting/ack state, and public surfaces rather than
     renaming them.

     **Resolved statically on 2026-09-03.** The detached producer now runs the
     workload into the one continuously mirrored `workload.log`, then atomically
     publishes `producer_exit`, the manifest that hashes that completed log, and
     the terminal `exit` marker. It terminates without consulting a controller
     file or process. The controller mirrors outputs while the workload runs;
     after observing `exited`, it independently performs one final pull,
     verifies the manifest and declared evidence, and publishes the local
     receipt. Recovery performs that same receipt operation for an already
     exited manifested job. `RetentionContract`, `AwaitingRetentionJob`, the
     acknowledgement transport, their files, environment operands, imports,
     exports, and the obsolete retention module are deleted. No repository
     source or configuration was executed.
238. **DECODER-DEPENDENCY-SCHEDULE-EAGER-RESIDENCY-01 — a schedule reuse edit
     retains every decoder span's full encoder-dependency schedule at once.**
     The prior execution compiled one dependency schedule for the current
     decoder span and released it after consumption; eager tuple retention does
     not reduce that once-per-span compilation count and makes overlapping
     input/output/CSR tensors coexist across all spans. Retain the decoder
     schedule, but compile and consume one encoder-dependency schedule at its
     decoder-span boundary, unless a future single segmented relation shares
     storage globally. Delete the eager tuple and carrier field now.

     **Resolved statically on 2026-09-03.** `TaskBasisDocumentDecoding` retains
     only the decoder schedule. Forward execution now constructs the encoder
     dependency schedule for the active decoder span, consumes it, and deletes
     that schedule and its span views before advancing. The eager tuple and its
     carrier field are deleted, so overlapping dependency tensors no longer
     coexist across decoder spans. No repository source or configuration was
     executed.
239. **AUDIO-REQUEST-DEVICE-USE-AFTER-RELEASE-01 — PCM request lowering reads
     an unrank product after deleting its local owner.** The function deletes
     `unranked`, then uses `unranked.document_ids.device` to transfer document
     sample starts, so every audio value request fails before analysis. Retain
     the device as a scalar execution operand before releasing the product, or
     release it after the transfer; do not keep the full product alive through
     later PCM compilation merely to recover its device.

     **Resolved statically on 2026-09-03.** PCM request lowering now retains
     only the request device before releasing the row-sized unrank relation and
     uses that scalar operand for source-start placement. No repository source
     or configuration was executed.
240. **TEXT-NATIVE-INTERVAL-LOWER-BOUND-ARITY-01 — text's sparse native-column
     searches pass each support boundary twice.** The Triton helper accepts
     one boundary followed by the channel offset, but both lower-bound calls
     supply an extra duplicate boundary operand. Kernel binding therefore
     fails before any text coefficient can materialize. Remove the duplicated
     operands and retain the one shared lower-bound signature; do not add an
     overload or wrapper matching the erroneous call.

     **Resolved statically on 2026-09-03.** Both native-column searches now
     pass exactly one support boundary followed by the channel/source geometry
     operands accepted by the shared lower-bound helper. No repository source
     or configuration was executed.
241. **AGENDA-DELETED-SOURCE-CARRIER-01 — the current source-boundary agenda
     names a carrier absent from live code.** Its checked claim says
     `RealizedTaskBasisSource` retains the plan, but the live products are
     `TaskBasisSource` and `TaskBasisSourceDocuments`. Replace the stale current
     claim with the exact live ownership statement; retain dated occurrences
     in the historical record as evidence rather than rewriting history.

     **Resolved statically on 2026-09-03.** The checked current agenda claim now
     names `TaskBasisSource` as the intact source-plan owner and
     `TaskBasisSourceDocuments` as the compact complete-statistics/PDF owner.
     Dated `RealizedTaskBasisSource` occurrences remain unchanged in the
     historical record. No repository source or configuration was executed.
242. **AUDIO-PYRAMID-TEMPLATE-FOREIGN-KEY-ORDER-01 — analysis and synthesis
     assign dense template identities in different traversal orders.** Analysis
     first encounters exact keys family-major then document-major, while
     synthesis encounters them document-major then family-major. Heterogeneous
     document extents and odd tails can therefore assign one integer to
     different pyramid structures, and inverse grouping will treat unequal
     templates as equal. Dense foreign keys must be derived from one
     order-independent canonical ordering of the exact immutable pyramid keys
     in both directions; encounter order is not identity.

     **Withdrawn before intervention.** The dense IDs are construction-local
     grouping foreign keys. Analysis and synthesis each group their own exact
     immutable keys and carry the corresponding pyramid object; no numeric ID
     is compared or transported across the forward/inverse boundary, whose
     coefficient slot order is owned separately. Traversal-local renumbering is
     therefore harmless, and no source change was made for this diagnosis.
243. **CONTROLLER-ACCELERATOR-IMPORT-COUPLING-01 — the Mac artifact controller
     imports GPU coefficient kernels before launching remote work.** The
     documented `uv run --extra viz ... remote_experiment.py run` path imports
     the evidence parser, then selection serialization, then `src.data.header`,
     which imports Triton. A controller that only resolves configuration,
     launches, mirrors, and verifies artifacts must not require accelerator
     kernels on the Mac. Move receipt-schema parsing onto literal
     transport/evidence products that do not import the coefficient runtime;
     do not install Triton locally or add a missing-dependency fallback.

     **Resolved statically on 2026-09-03.** Evidence, evaluation-report,
     selection, presentation, training-trajectory, and checkpoint receipt
     parsing now import their literal policy, discovery, artifact-identity, and
     digest owners directly rather than the coefficient header.
     `task_basis_types` keeps coefficient packet/layout
     annotations under `TYPE_CHECKING`, so importing the literal PDF/budget
     products does not load product-refinement kernels. Text OCR receipt parsing
     likewise keeps the renderer arrival type under `TYPE_CHECKING` and imports
     the renderer consumer only inside the actual artifact-consumption operation.
     The `remote_experiment` controller import closure therefore contains no
     `src.data.header` or Triton edge, with no dependency fallback or local
     accelerator installation. No repository source or configuration was
     executed.
244. **DETACHED-RUNTIME-ENVIRONMENT-PATH-01 — remote launch names `uv` but
     does not place its installed directory on the detached process PATH.**
     The exact `63605162` r19 launch reached the H200, created its immutable
     job directory, and then exited before entering the producer with
     `nohup: failed to run command 'uv': No such file or directory`. The
     noninteractive transport PATH omits the user-local `uv` installation,
     while the prepared project environment is already present at
     `.venv/bin/python`. Both the producer and its workload must execute with
     that one project-local interpreter. Do not encode a workstation user's
     home directory, depend on interactive shell initialization, or add a
     fallback interpreter search.

     **Resolved statically on 2026-09-03.** Detached producer launch and the
     nested accelerator workload now name `.venv/bin/python` directly. The
     two command levels therefore use the same prepared runtime environment
     without PATH discovery or a second dependency realization path. The
     failed r19 receipt is retained as evidence; the next launch uses a fresh
     r20 configuration and output identity. No repository source or
     configuration was executed after this edit.
245. **HAAR-ADJACENT-BREAK-PAIRING-01 — every nontrivial compact Haar cold
     compile zips unequal breakpoint sequences under `strict=True`.** The
     present-parent block constructor introduced in `a1e529eb` pairs each
     complete row- or column-break sequence of length `N` with its shifted
     suffix of length `N - 1`. Strict zip therefore raises after emitting the
     intended adjacent intervals. Both axes contain this error; repairing only
     the inner column traversal merely exposes the outer row failure. Express
     the literal adjacent-pair operation once on each ordered breakpoint
     sequence and retain the corrected bounded/odd-tail parent law.

     **Resolved statically on 2026-09-03.** Both traversals now use
     `itertools.pairwise`, the literal `N` breakpoints to `N - 1` adjacent
     intervals operation. The present-parent stage construction is otherwise
     unchanged. No repository source or configuration was executed.
246. **HAAR-MANDATORY-UNRANK-STALE-CALL-01 — compact selection calls a
     deleted private unranker.** Commit `3ef8702c` replaced
     `_compact_haar_complete_rows` with the public shared `unrank_haar_rows`
     product but missed the mandatory-floor caller. Every compact Haar
     selection which gets past cold compilation consequently reaches an
     undefined name. Replace the caller with the current product and consume
     its address and root-span fields intact; do not restore an alias or
     forwarding wrapper.

     **Resolved statically on 2026-09-03.** Mandatory rows now pass through
     `unrank_haar_rows` and consume its row product. The deleted private name
     remains absent. No repository source or configuration was executed.
247. **HAAR-ROOT-SPAN-IDENTITY-01 — compact selection discards the exact
     ragged root-span ordinal and substitutes a complete-row position.**
     `unrank_haar_rows` already computes the packed root-span foreign key, but
     the selector ignores it and reconstructs
     `document_row_offset + root_complete_row_position`. These coordinates
     agree only when stage-zero roots form a complete canonical prefix. For a
     bounded `2 x 4`, two-level layout, root complete positions
     `{0, 1, 4, 5, 6, 7}` map to dense root-span positions `{0..5}`; the
     reconstruction emits invalid identities `6` and `7`. Preserve the exact
     prefix field through ancestor ownership and mandatory-row unranking.

     **Resolved statically on 2026-09-03.** Prefix rows retain their unranked
     root-span positions, present ancestors inherit that foreign key from
     their owning prefix row, and mandatory rows retain their independently
     unranked root-span positions. The complete-position reconstruction and
     its now-dead root-coordinate intermediates are deleted. No repository
     source or configuration was executed.
248. **HAAR-MANDATORY-FLOOR-DENSE-RETENTION-01 — the compact layout retains
     every mandatory complete-row position separately.** Stage-zero compact
     blocks already own exactly the same floor relation. The duplicated dense
     tuple is retained in every cached template and repacked into every
     physical microbatch before selection. Expand stage-zero block intervals
     only into the selected output relation and delete the dense layout and
     template fields.

     **Resolved statically on 2026-09-03.** The layout now retains only one
     mandatory row count per document. Selection expands stage-zero compact
     block descriptors directly into the mandatory output rows and passes
     those identities through `unrank_haar_rows`. Dense mandatory identity and
     template-slice fields are deleted. No repository source or configuration
     was executed.
249. **HAAR-BLOCK-DECLARATION-DOUBLE-COMPILE-01 — cold template planning
     computes the same present-parent block partition twice.** The uncached
     compiler constructs the declarations, then
     `_compact_haar_document_relation_counts` invokes the whole constructor
     again merely to recover block and mandatory counts. The five-scalar tuple
     additionally retains plane and local origins that no live tensor
     consumes. Construct the compact relation once, derive slice counts from
     that result, and delete the second producer and dead coordinates.

     **Resolved statically on 2026-09-03.** One `_HaarDeclaration` containing
     short `_HaarBlock` products is constructed for each missing template key
     and passed intact to uncached compilation and template slicing. The
     second declaration producer and its unused plane/local block coordinates
     are deleted. No repository source or configuration was executed.
250. **HAAR-COMPLETE-TOPOLOGY-FORK-01 — Haar owns two independent complete
     graph and schedule compilers.** `compile_haar_edge_domain` expands all
     rows, reconstructs roots and parents, and synthesizes geometry for epsilon
     inference. `compile_explicit_haar_task_basis_layout` expands all rows
     again, independently synthesizes geometry, and sends a second graph
     declaration through the shared lowerer. Both schedule paths assume every
     stage refines both axes even after a bounded axis has stopped, and the
     private edge compiler relies on unchecked parent-plane `searchsorted`
     protected only by agreement with the separate block constructor. Author
     Haar geometry once with the exact active axis events, lower the complete
     topology once through the shared document lowerer, derive edge-row
     alignment from that product, and delete the private complete compiler.

     **Resolved statically on 2026-09-03.** Haar now declares each document's
     literal schedule from its actual maximum present-parent depth and the
     per-axis dyadic extents capped by that depth. An axis disappears from
     later stages when its extent is exhausted. The sole complete topology is
     produced by `lower_declared_document_layout` and
     `construct_product_refinement_index`; the independent Haar and
     finite-product edge compilers are deleted. `explicit_edge_domain`
     projects present child edges back through
     `serialized_input_row_positions` into maximal contiguous canonical-row
     segments, so learned PDF inference reuses the same occupied topology and
     exact source-row namespace. No repository source or configuration was
     executed after this edit.
251. **TEXT-GLYPH-OFFSET-STORE-RANK-01 — the retained text arena writes one
     block mask through a scalar Triton pointer.** The r21 run reached
     coefficient-native TinyStories acquisition and failed compiling
     `_count_document_glyphs_kernel`: `document == 0` has `BLOCK` lanes while
     bare `glyph_offsets` is scalar. Commit `ad11b489` introduced the malformed
     store while replacing the previously executed zero-plus-prefix tensor
     construction. Preserve the retained GPU arena and exclusive ragged-prefix
     semantics by indexing the destination with the same block document
     coordinate; do not restore per-call tensor concatenation, a CPU fallback,
     or dense rasterization.

     **Resolved statically on 2026-09-03.** The zero write now addresses
     `glyph_offsets + document` under `document == 0`, so pointer and mask have
     the same block rank and only program-zero lane-zero writes offset zero.
     A repository-wide review of all Triton stores found no other definite
     pointer/mask rank mismatch. No repository source or configuration was
     executed.
252. **HAAR-STATISTICAL-COORDINATE-STRIDE-01 — Haar passes strided address
     columns into repeated population searches.** The r21 log records
     PyTorch's `searchsorted` warning that the noncontiguous value tensor is
     copied internally. Haar statistical class and resolution-band coordinates
     are immutable row-boundary products, not borrowed matrix views. Materialize
     those two columns contiguously at their source boundary so both sparse and
     scale-covariant population programs consume the same owned layout without
     hidden per-search conversion.

     **Resolved statically on 2026-09-03.** `haar_coefficient_row_boundary`
     now owns a contiguous basis-round column and, for the orientation law, a
     contiguous orientation column before constructing the statistical
     coordinate product. No preconditioner branch or fallback was added. No
     repository source or configuration was executed.
253. **EPSILON-EDGE-INTEGRAL-SCALAR-RANK-01 — the epsilon edge integrator has
     an unexecuted scalar/block-one store ambiguity.** Its program index and
     output pointer are scalar, while the loop-carried log-sum-exp state is
     initialized with `tl.full((1,), ...)`. Static Triton review therefore
     cannot establish that storing the resulting block-one value through the
     scalar edge pointer is admitted. Uniform-PDF execution does not reach this
     kernel. Resolve this together with the complete-topology consolidation in
     item 250 and exercise the actual epsilon PDF deployment path; do not add a
     speculative alternate kernel or claim runtime evidence from the uniform
     run.
254. **HAAR-INTERVAL-RECURRENCE-MIXED-RANK-01 — the shared odd-tail Haar
     interval functional initializes recurrence state at the geometry rank
     rather than the queried-prefix rank.** Commit `4779444a` translated the
     previously executed coefficient-native vector recurrence into Triton with
     shape-uniform callers. Commit `0c75b097` then introduced the direct
     selected-row text acquisition kernel: one scalar coefficient geometry is
     evaluated against a block of native-cell column intervals. The resulting
     prefix is block-valued while depth and live-leaf count remain scalar.
     `_haar_approximation_prefix_weight_sum_tl` consequently enters its loop
     with scalar remaining-leaf, multiplier, and accumulator state, then a
     block-valued branch promotes those loop-carried values on the first
     iteration. Triton rejects the scalar-to-block loop yield before any
     coefficient is produced. Initialize the recurrence once at the queried
     prefix relation's shape, preserving the exact odd-tail algebra and both
     scalar and broadcasted callers; do not restore the deleted vector
     launcher, rasterize text, or add a text-local functional.

     **Resolved statically on 2026-09-03.** The shared recurrence now owns its
     shape contract. It converts depth, live-leaf count, and prefix count to
     int64 at `prefix_count.shape`, and initializes both floating states at the
     same shape before entering the loop. Every loop-carried rank and dtype is
     therefore invariant for scalar and block interval queries, while the
     recurrence body and odd-tail normalization law are unchanged. No caller
     branch, text-local functional, raster path, or fallback was added. No
     repository source or configuration was executed after this edit.
255. **TRITON-SHAPE-ALIAS-MATERIALIZATION-01 — the first mixed-rank repair
     stored a tensor shape in a local before passing it to Triton constructors.**
     The r23 run at revision `6a7070f5` reached the same coefficient-native text
     acquisition path, then failed compiling `tl.zeros(recurrence_shape, ...)`:
     Triton 3.7.1 received a tensor-valued shape element where `constexpr[int]`
     was required. The frontend preserves `prefix_count.shape` as a constexpr
     tuple when the attribute expression is passed directly to `tl.zeros` or
     `tl.full`, but assignment through an unannotated local materializes its
     elements as tensors. Delete the local shape alias and use the direct shape
     expression at the three constructors. Retain the shared recurrence-local
     int64 broadcasts from item 254; do not move normalization into callers or
     derive rank by arithmetic on coefficient values. A repository-wide scan
     found no second Triton constructor fed by a local `.shape` alias.

     **Resolved and exercised on 2026-09-03.** The local alias was deleted and
     all three constructors consume `prefix_count.shape` directly. The r24
     workload subsequently passed coefficient-native text acquisition and
     completed 14 joint-source optimizer updates, exercising the mixed-rank
     interval recurrence that had stopped r22 and r23.
256. **EVALUATION-SYNTHESIS-IMPORT-OMISSION-01 — the one source integration
     module calls three shared synthesis operations without importing them.**
     The r24 run completed training, then evaluation failed when the
     TinyStories terminal-target path evaluated the class pattern
     `HaarRasterSynthesisAccumulator()`. Commit `6ccb0f31` introduced four such
     references without importing the already header-exported accumulator;
     postponed annotation evaluation hid the first occurrence until the class
     pattern executed. Commit `3ec401f6` likewise changed motion and pulse
     evaluation to the shared finite-product synthesis allocator and span
     accumulator but omitted both imports. Import
     `HaarRasterSynthesisAccumulator`,
     `allocate_finite_product_chirplet_synthesis_accumulator`, and
     `accumulate_finite_product_chirplet_synthesis_span_` from the sole
     coefficient header. Do not restore deleted evaluation helpers or add
     source-local wrappers. A lexical sweep of the integration and evaluation
     modules found no fourth unresolved called or class-pattern symbol.

     **Resolved statically on 2026-09-03.** The integration module now imports
     the three existing shared names from `src.data.header`. No implementation,
     wrapper, or source case was added. Repository source was not executed after
     this edit.
257. **REMOTE-POSTRUN-WORKTREE-REJECTION-01 — the artifact producer mistakes
     declared output for uncommitted source after execution.** The controller
     and producer both proved exact clean revision `36c081a4` and empty output
     roots before r24 executed. After the workload returned, the manifest
     builder re-ran Git status and recorded the intentionally nonignored r24
     figure directory. The receiver then rejected the manifest because that
     post-run status was nonempty, preventing even the failed-evidence receipt.
     Capture the producer's one pre-execution repository product and carry that
     immutable provenance into the manifest; never reclassify declared output
     as source state after execution. Receipt recovery must likewise not demand
     a clean current controller checkout after artifacts have been received.
     Invocation digest, exact revision, machine, command, retained roots,
     artifact scope, byte sizes, hashes, and exit binding remain the terminal
     receipt proof. No other post-run Git-status consumer survives.

     **Resolved statically on 2026-09-03.** The producer passes its admitted
     pre-execution `RemoteRepositoryState` intact to the manifest builder, which
     no longer reads Git after the workload. Recovery no longer inspects the
     current controller worktree; every invocation and artifact binding remains
     unchanged. Repository source was not executed after this edit.
258. **TERMINAL-TELEMETRY-OMISSION-01 — a run ending before its first cadence
     boundary publishes no training observation.** The immutable r24 middle
     checkpoint records step 7 at 314.593 seconds and 4,480 documents; final
     records step 14 at 608.782 seconds and 8,960 documents. Telemetry cadence
     was 16, so `training.jsonl` is exactly empty despite completed training,
     and the series writer would reject it while producing the training
     overview. The one telemetry law for both trainers is every configured
     cadence boundary plus the final completed optimizer update, de-duplicated
     when they coincide. Retain the last update's ordinary training observation
     without a publication fence; at termination, synchronize and publish it
     only when it has not already been published. A zero-update run has no
     observation and must not manufacture one. Source-specific checkpoint
     quality belongs to evaluation rather than the common telemetry row.

     **Resolved statically on 2026-09-03.** One shared `telemetry_due` functional
     now realizes cadence-or-terminal publication with step de-duplication for
     both trainers. The autoembedding-only per-source task-MSE branch, carrier,
     position reconstruction, and payload were deleted; checkpoint evaluation
     remains their one owner. Ordinary updates acquire no publication fence or
     scalarization. Repository source was not executed after this edit.
259. **JOINT-ACCEPTANCE-TRAJECTORY-DOCUMENT-DRIFT-01 — the acceptance plan
     still names only two trajectory figures.** Current evaluation and the
     user's behavioral requirement include coefficient MSE, coefficient
     histogram KL, spatial source-form quality, and color source-form quality.
     The executable presentation path therefore requires four figures, while
     `docs/joint-source-acceptance-revision-plan.md` lines 64–65 and 72–77 and
     the published-output list in
     `docs/training-batch-autoembedding-and-presentation-requirements.md` still
     describe only MSE and channel-histogram KL. Amend those stale summaries to
     enumerate the four existing shared trajectory outputs; do not create
     another presentation path.

     **Resolved on 2026-09-03.** Both acceptance summaries and the published
     output list now name the existing MSE, coefficient-histogram-KL, spatial,
     and color trajectory reports. No presentation implementation was added.
260. **FALSE-COLOR-FUNCTIONAL-IDENTITY-01 — the difference artifact's declared
     law omits three operations performed by its renderer.** The receipt names
     `four_times_target_minus_reconstruction_positive_red_absolute_green_negative_blue_v1`,
     but `signed_difference_false_color` reduces the scaled signed difference
     across value lanes, multiplies the absolute green channel by `0.35`, and
     clamps every output channel to `[0, 1]`. The image remains a qualitative
     diagnostic, but it is not a literal RGB presentation of
     `4 * (target - reconstruction)` and its intensity cannot be interpreted
     from the present identity. Make the functional literal and single-owned:
     either render the declared transform exactly or name every reduction,
     gain, and clipping operation actually applied. Do not leave two difference
     laws or a presentation-only hidden constant.

     **Resolved statically on 2026-09-03.** One immutable `DifferenceColor`
     product now names the gain, value-lane reduction, signed RGB projection,
     clamp interval, and denominator law. The image and temporal presentation
     products carry that exact value through tensor production and artifact
     serialization; the receipt parses and retains the same product and checks
     its representative denominators. The undeclared green multiplier and the
     configurable gain were deleted. The format change is v6 only: retained v5
     evidence remains historical data of its producing revision rather than a
     reason to preserve a second live rendering contract. Repository source and
     configuration were not executed after this edit.

## 2026-09-03 r24 retained checkpoint evaluation

This section is an evidence report, not a user quotation or a new requirement.
Revision `36c081a4` trained the four-source production-autoembedding policy for
14 optimizer updates, 8,960 documents, and 608.782 training seconds. That is
14.718 documents/second under a contended H200 also running an unrelated vLLM
process, so it is not an uncontended throughput benchmark. Revision `fdb95210`
then evaluated the immutable r24 initial, middle, and final checkpoints in one
opened source session after repairing item 256. All twelve member reports and
all 360 configured representative PNGs were retained locally. Four metric
trajectory PNGs were also written. The series manifest remains deliberately
`incomplete`: r24's zero-line telemetry cannot be reconstructed honestly, so
the training overview and complete series receipt were not manufactured.

The initial-to-final aggregate means are:

| source | coefficient MSE | source-form MSE | spatial correlation error | gradient cosine error | RGB W1 | RGB KL | chroma KL | conditioning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TinyStories | 0.827022 → 0.134194 | 0.827043 → 0.134217 | 0.649266 → 0.441575 | 0.827556 → 0.680451 | 0.859538 → 0.344672 | 17.881909 → 17.157781 | 15.856678 → 14.118577 | -0.001643 → 0.006564 |
| Dragon | 0.251124 → 0.054166 | 0.251126 → 0.054167 | 1.116568 → 0.526800 | 1.061126 → 0.744953 | 0.435237 → 0.187013 | 16.384619 → 12.721970 | 15.822874 → 15.794570 | 0.000000 → -0.085424 |
| Animatrix | 0.129940 → 0.025045 | 0.130061 → 0.025167 | 0.739960 → 0.186949 | 0.996482 → 0.976514 | 0.250334 → 0.103255 | 11.898985 → 7.258176 | 12.704828 → 10.347525 | 0.003039 → 0.038740 |
| Utena | 0.216616 → 0.032879 | 0.216730 → 0.032994 | 0.740815 → 0.098044 | 0.993408 → 0.947658 | 0.370197 → 0.138918 | 13.341752 → 8.402853 | 11.891939 → 10.198172 | 0.000151 → 0.069444 |

Lower is better for every column except conditioning. Dragon conditioning
therefore regressed even while its direct color distances improved. TinyStories
paired OCR character similarity moved from `0.0` to `0.018224` and word support
from `0.0` to `0.007108`; mismatched baselines at final were `0.016833` and
`0.004096`, respectively. Visual inspection of Animatrix, Utena, Dragon, and
TinyStories representatives confirms coarse spatial recovery but severe
low-frequency blocking and amplitude/chroma compression. The final images are
not faithful reconstructions and do not establish recovery of the data
manifold. Spatial correlation and gradient cosine are gain/DC-insensitive and
must not be used alone to contradict that visual and color evidence.

261. **TRAJECTORY-IDENTITY-AS-PRESENTATION-LABEL-01 — metric figures print
     serialized authority identities as subplot titles.** The retained r24 MSE,
     spatial, and color trajectory PNGs concatenate source member, task,
     relation, table, and full functional column identity above every small
     panel. Those sentence-length strings overlap neighboring panels and make
     the figures unreadable. Exact series identity belongs in the retained
     trajectory relation; a rendered title is a short projection such as
     source plus metric. Give that projection one presentation owner and keep
     the underlying structured series identity intact. Do not shorten authority
     by inventing ambiguous alternate metric names, and do not place another
     label map in each figure writer.

     **Resolved statically on 2026-09-03.** One structural projection now gives
     every quality panel a concise source-and-metric title. All four figure
     writers call it, while trajectory JSON retains the exact relation, table,
     selection, replay seed, and metric identity. Unsupported relation/table/
     metric products are rejected rather than printed through a generic label.
262. **COEFFICIENT-METRIC-BASELINE-CANCELLATION-PRECISION-01 — exact task MSE
     subtracts a float32-rounded complete-target baseline.** Complete source
     row energy is accumulated into float32 `row_energy` and float32
     `document_energy`, then converted to float64 only when the metric
     accumulator is allocated. Bounded metric covers subtract float64
     target-zero energy and add float64 reconstruction error, so the earlier
     rounding survives cancellation. The raster source-form-minus-coefficient
     MSE residual is approximately checkpoint-invariant and reaches about
     `4.3e-4` on individual r24 documents. Denominators, complete-row positions,
     zero extension, and odd-tail Haar normalization agree exactly. Initialize
     task-error baseline at float64 zero and let the already-exhaustive bounded
     baseline-cover fold add float64 target-zero energy; support-RMS energy is
     not the metric baseline. Do not create a second complete-row traversal.

     **Resolved statically on 2026-09-03.** The metric accumulator starts its
     float64 target-zero baseline at zero. Each exhaustive decoder-owned cover
     derives target-zero error, reconstruction error, live scalar lanes,
     groups, and normalization once in one immutable cover product. The unread
     population-normalized document MSE and its accumulator columns were
     deleted. Repository source and configuration were not executed after this
     edit.
263. **UNIFORM-BLOCK-RACE-OVERDRAW-01 — uniform PDF identity is erased before
     realization, turning one document prefix into a race per block.** Commit
     `6d7b0a76` deleted the document-level `E + 1` swap-or-not prefix retained
     through `d1523c82` and `f7228c76`. The current uniform producer becomes
     blockwise ones; `_block_race_prefix` emits
     `min(block_population, budget) + 1` candidates for every compact block,
     performs segmented scans and repeated ragged merge passes, and only then
     retains 4,097 proposals per document. A representative 802-by-1912 raster
     emits at least 55,284 candidates per document even under the optimistic
     one-block-per-plane count. Restore the exact document-domain permutation
     inside the single shared race owner and emit exactly `min(N, E + 1)` rows;
     do not restore an alternate selector or branch in source integration.

     **Resolved statically on 2026-09-03.** `UniformPDF` now crosses source
     integration intact into the sole `race_prefix` operation. That owner uses
     one private counter-keyed swap-or-not bijection over each arbitrary
     complete document domain and emits exactly
     `min(N, max(budget, mandatory floor) + 1)` canonical rows. Compact block
     segmentation is irrelevant to this equal-weight relation; the all-ones
     block-PDF constructor and export were deleted. Compact log-linear stage
     weights continue through `BlockPDF`; donor and epsilon weights remain
     dense complete-row tensors. Repository source and configuration were not
     executed after this edit.
264. **HAAR-CLOSURE-PREFIX-BY-DEPTH-MATERIALIZATION-01 — ancestor closure
     expands every proposal across maximum depth before recovering present
     ancestry.** `select_compact_haar_task_basis_layout` constructs a dense
     prefix-by-level mask, compacts it, concatenates prefix, ancestor, and floor
     rows, globally tuple-sorts them, and dynamically coalesces duplicates.
     Present parent spans are already owned by compact block/stage authority.
     Lower actual ancestor intervals directly into causal order without the
     rectangular `P * L` relation or a second global ordering pass.

     **Resolved statically on 2026-09-03.** Compact Haar closure now lowers
     each bounded race row through exactly its block-authored count of proven
     present parents. One ragged ancestor relation contains
     `sum(refinement_stage)` rows rather than a proposal-by-maximum-depth
     rectangle; it never searches or allocates absent parents. This is worst-
     case `Theta(P * L)` when every selected row has depth `L`, and is output-
     sized only when the selected paths are disjoint; shared ancestry is
     removed by one parallel coalesce. The race, actual ancestors, and exact
     stage-zero floor coalesce once by canonical row with minimum activation
     rank and one document/stage/root/exact-axis Morton ordering. The second
     global causal sort and all Python stage dispatch are deleted. There is no
     explicit host transfer, Python depth recurrence, or rectangular proposal-
     by-maximum-depth relation. Eager exact-output operations for mandatory
     expansion, ragged ancestor expansion, duplicate compaction, and final
     selection retain dynamic allocation synchronizations. Removing those
     allocator boundaries requires a segmented execution arena, not restoration
     of either the rejected rectangle or a serial stage recurrence. No
     repository source or configuration was executed after this edit.
265. **RASTER-DECODE-CACHE-DELETION-01 — immutable raster members are fetched,
     hashed, and Pillow-decoded on every acquisition interval.** Commit
     `0c75b097` deleted the finite cache introduced by `8846e7b4`. The executed
     r17 history climbed from roughly 45–50 documents/second while filling its
     Animatrix cache to 123–145 documents/second after warmup. R24 draws half
     of its documents from two raster catalogs and never warms. Restore one
     bounded immutable decoded-member cache owned by the dataset acquisition
     service or plan, with explicit byte capacity; do not restore the prior
     unbounded multi-gigabyte process dictionary or add a source-specific
     trainer cache.

     **Resolved statically on 2026-09-03.** One dataset-service-owned decoded
     tensor LRU is constructed from the required run configuration and shared
     by every source opened for training, checkpoint evaluation, or population
     measurement. Its key contains the complete immutable dataset and payload-
     blob descriptors, member byte range and digest, and decoder law, format,
     mode, scalar width, and shape. Retained tensors are charged by exact
     storage bytes, hits promote recency, and eviction stays within the single
     configured byte capacity; an oversized member remains request-local
     without evicting residents. Both raster catalogs use this authority and
     retain no member cache of their own. Repository source and configuration
     were not executed after this edit.
266. **RASTER-SELECTED-ROW-FULL-PYRAMID-01 — the proposed sublinear selected-
     budget repair is disproved by mandatory roots.** Typical r24 catalog
     documents contain roughly 1.5 million native samples, while a selected
     coefficient relation contains about 4,096 rows. That comparison does not
     establish avoidable work: the exact stage-zero approximation roots are
     mandatory, their disjoint supports cover the complete raster, and changing
     any native pixel can change its owning root coefficient. Initial exact
     analysis of an arbitrary dense raster without a retained sufficient
     statistic therefore has an information-theoretic `Omega(N)` native-read
     bound even when the sampled scalar budget is one or below the mandatory
     floor. The shared packed transform performs
     `Theta(N + A + K)` scalar work, where `A` is the sum of low/low layer sizes
     and `K` is the requested-row count; for ordinary two-dimensional dyadic
     reduction `A < N`, so this is `Theta(N + K)`. Its work is not sublinear in
     `N`, but neither is any exact implementation under the mandatory law.

     Commit `151199dd` is not a correct implementation to restore: its request-
     local support relation expands every unique requested coefficient over
     every native point in its support, costing
     `Theta(sum(request support area))`. Its loose `O(K * N)` bound hides the
     Haar scale law: a complete two-dimensional basis costs
     `Theta(N * log(N))` support incidences. Commit `254c9f6b` deleted the
     packed form of that incidence expansion and routed the then-live Dragon
     dense source through the shared approximation reduction. The later fused
     and retained transform is
     the correct one-owner forward law. A future rolling-layer implementation
     could reduce retained approximation storage, but it cannot make exact
     mandatory-root work budget-only and must replace the shared transform
     rather than create a raster-specific alternate. Item 266 is therefore
     closed as a false asymptotic premise, not as an implemented optimization.
267. **ACQUISITION-OFFSET-HOST-FENCE-01 — source acquisition rediscovers
     interval boundaries by copying device offsets to Python.** Each source
     group in each physical microbatch calls `_acquire_selected_source_values_`
     and converts GPU document offsets through `.to(cpu).tolist()` before a
     serial interval loop. The four-source, two-cover r24 update therefore has
     at least eight ordinary host fences. Carry the already plan-owned group and
     row interval bounds through the shared packed request; do not infer them
     again from device output.

     **Resolved statically on 2026-09-03.** `BytePartition` now performs one
     bulk construction-time transfer of every source group's int64 byte
     measure, and `RowRoute` lowers the retained document intervals to their
     concrete selected or complete row layouts with one bulk bounds transfer.
     Selected acquisition, complete target covers, epsilon input, population
     measurement, and the Opus prior consume the same direct contiguous spans.
     Prepared complete routes cross packing on the physical
     `TaskBasisSourceSpan`; the execution workspace reuses them without
     recopying byte counts or document offsets. The per-source selected,
     complete-cover, complete-layout, and audio-prior offset copies were
     deleted. Python still dispatches the retained bounded spans. Repository
     source and configuration were not executed after this edit.
268. **TEXT-ROW-LANE-TRAVERSAL-DUPLICATION-01 — selected text evaluation
     repeats common row setup and traversal once per value lane, while native
     optical density is stored and reduced three times.** Chromatic delay is
     live configuration: the three RGB lanes use offsets `-1, 0, +1`, so their
     query intervals, lower-bound results, and Haar weights can differ and must
     not be shared or broadcast. The current direct kernel nevertheless
     launches three programs per selected coefficient row, replaying the same
     address, scene, support, document-index, and traversal-envelope work.
     `_emit_native_cell_density_kernel` also writes the same scalar optical
     density into three columns, and the sparse reduction carries all three
     identical columns even though chromaticity enters only the later spatial
     translation and RGB foreground/background values. Use one selected-row
     program whose vector lanes retain their exact shifted searches and weights
     while walking the union of their native row/cell intervals, and carry
     native density once as `[N, 1]`. Do not restore dense rasterization, a
     coefficient incidence table, or a resolution cap.

     **Resolved statically on 2026-09-03.** Authored native coverage now emits
     and reduces one scalar `density` column instead of three identical int64
     columns. `_text_haar_rows_kernel` launches one program per selected row,
     loads the common address, scene, support, and native-cell relation once,
     and retains the exact `-1, 0, +1` chromatic offsets as vector lanes. One
     masked lower-bound recurrence derives the three lane-specific row and cell
     intervals; `_next_union_position_tl` skips gaps and walks their discrete
     union, while each lane still evaluates its own query bounds and odd-tail
     Haar weights. Program count falls from `3K` to `K`, native-density storage
     and sparse-reduction width from `3N` to `N`, and traversal
     coordinate/density reads occur once per block of the exact interval union
     rather than once per lane. RGB remains the three coefficient value lanes.
     No raster, incidence relation, or resolution-dependent allocation was
     introduced. This is static source evidence; repository source and
     configuration were not executed.
269. **OPTIMIZER-BATCH-COVER-PLAN-SERIALIZATION-01 — the trainer plans each
     320-document cover only after the preceding cover has executed and been
     released.** The two covers are bounded physical execution tranches of one
     640-document optimizer batch, not separate task semantics. Shared immutable
     policy, source schedule, and layout-template work can be realized once for
     the optimizer transaction while coefficient values and model activations
     remain bounded per cover. Recover that transaction boundary without
     stacking documents, retaining both covers' payloads, or restoring the old
     dense/VQ carrier.

     **Resolved statically on 2026-09-03.** Commit `33bb6c67` established the
     correct one-draw 640-document batch and split it into two physical covers,
     but left compact source planning inside the serial cover execution loop;
     the older standalone path independently drew 320-document covers and
     could revisit identities. `plan_covers` now constructs both covers'
     compact `TaskBasisSource` groups before execution, submits every group byte
     measure to one `acquisition_partitions` call, and splits the resulting
     partitions back by unchanged cover/group order. Each immutable
     `CoverPlan(sources, partitions)` retains compact layouts and source
     schedules, but no expanded complete layout, coefficient value, or model
     activation. Both trainers build the full tuple before cover 1, prepare,
     execute, and release one cover at a time, then release the transaction
     plans before optimizer work. PDF runtime resolution is
     transaction-invariant and occurs once before either loop. Sampling,
     source counts, order, and optimizer denominators are unchanged. This is
     static source evidence; no repository source or configuration was
     executed.
270. **METRIC-COVER-DERIVATION-DUPLICATION-01 — baseline and replacement folds
     independently reconstruct the same row/scalar relation.** The first
     float64-baseline correction still computed target-zero row error, live
     lane masks, scalar groups, and population normalization in the baseline
     fold, then recomputed them in the immediately following reconstruction
     fold. One bounded coefficient cover owns those quantities once; one
     accumulation operation must consume that intact product and update both
     contributions so callers cannot apply only half of the metric algebra.

     **Resolved statically on 2026-09-03.** One live lane projection now owns
     target-zero energy, histogram scalars, groups, and normalization. The
     existing exhaustive source-value sweep consumes it once to form the
     complete compact baseline; a decoder cover consumes the same projection
     once to form its reconstruction replacement, and one decoder accumulator
     operation applies that replacement. The former adjacent decoder-baseline
     and decoder-reconstruction derivations were deleted. Repository source
     and configuration were not executed after this edit.
271. **TRAJECTORY-RECEIPT-SCHEMA-LOOSENESS-01 — figure receipt typing and
     structural matching disagree with the four admitted metric classes.** The
     trajectory consumer's type admitted only MSE and histogram KL while live
     calls also pass spatial and color-distribution cases, and its outer mapping
     accepted unknown fields. Consume the existing `QualityMetricCase` union
     and reject residual mapping fields. The short-label projection must bind
     channel histogram metrics to the same secondary-synthesis document
     relation as the serialized report rather than accepting arbitrary tables.

     **Resolved statically on 2026-09-03.** The receipt consumes the shared
     four-case `QualityMetricCase`, requires an empty mapping remainder, and the
     label projection binds channel-histogram series to the exact
     secondary-synthesis document relation. No permissive label or receipt
     fallback remains. Repository source and configuration were not executed.
272. **SPARSE-METRIC-BASELINE-OMISSION-01 — a selected autoembedding packet
     cannot stand in for the complete target.** The first item-262 correction
     initialized energy and histogram baselines at zero and filled them only
     from decoder-owned covers. That is exact for a complete decoder sweep but
     wrong for production autoembedding, whose packet contains only the
     selected coefficient rows: unselected target coefficients must contribute
     target-versus-zero error and histogram mass. The existing complete-value
     preparation already reads every coefficient once for support significance.
     In that same bounded sweep, accumulate the float64 target energy and
     normalized target-versus-zero histogram into compact document/lane state,
     carry that baseline intact, and let decoder covers replace selected rows.
     Do not add another complete traversal, retain complete values, or use the
     float32 support-RMS reduction as metric authority.

     **Resolved statically on 2026-09-03.** The existing exhaustive source-
     value cover now folds complete target energy in float64 and exact
     normalized target/zero-reconstruction histogram counts while the same
     values are live for support significance. Only that compact baseline is
     retained on the target. Metric allocation consumes it intact; each
     decoder-owned cover adds the selected reconstruction-minus-zero energy
     and histogram deltas, so unselected rows remain target-versus-zero. The
     float32 support-energy relation remains separate, no complete values are
     retained, and no second source traversal or source case was added.
     Repository source and configuration were not executed after this edit.
273. **TRAJECTORY-METRIC-APPLICABILITY-COVERAGE-01 — every trajectory metric
     class is incorrectly required from every member.** Coefficient MSE and
     coefficient-histogram KL apply to every coefficient source, while spatial
     and color-distribution relations occur only in retained member schemas
     that publish those metric classes. Requiring the latter from audio,
     motion, or pulse members rejects an otherwise complete joint trajectory;
     accepting whatever member names happen to appear in the trajectory cannot
     detect omissions. Derive applicability from each retained member report
     at the exact PDF, budget, and replay coordinate, require that schema to
     agree across checkpoints, and compare the trajectory member set with that
     authority. Do not hardcode source names or introduce a second metric
     classifier.

     **Resolved statically on 2026-09-03.** Each retained member-report receipt
     now carries the exact relation, table, selection, replay seed, metric, and
     shared `QualityMetricCase` identity already validated from its report.
     Initial, middle, and final schemas must agree. At the trajectory's one
     selection coordinate, each metric-class series must equal that schema as a
     multiset, so non-applicable members are absent while missing, extra, and
     duplicated applicable series fail. Repository source and configuration
     were not executed after this edit.
274. **RACE-PREFIX-INT64-SUCCESSOR-OVERFLOW-01 — nonuniform prefix sizing adds
     one to a possibly maximal budget.** Both the compact block race and dense
     row race compute `min(positive rows, max(budget, floor) + 1)`. The budget
     contract admits int64 maximum, so that addition can wrap negative before
     the minimum. Use the shared saturation identity
     `min(N,E) + [E < N]`, which equals `min(N,E+1)` without forming the
     overflowing successor, in every race-prefix realization.

     **Resolved statically on 2026-09-03.** Uniform, compact-block, and dense
     race paths now call one private saturation relation implementing
     `min(N,E) + [E < N]`; no path forms the possibly overflowing successor.
     Repository source and configuration were not executed after this edit.

275. **ACQUISITION-REQUEST-ROUTE-HOST-SPLIT-01 — sparse decoder requests still
     project retained row routes to Python dispatch bounds.** The physical
     document and complete-row interval authority is now retained once, but
     `_source_interval_bounds` and `_source_interval_requests` still transfer
     request-dependent `searchsorted` results for Python source dispatch. A
     complete removal requires one packed request-route binder or a segmented
     source executor; moving these reads into another wrapper would only hide
     the synchronization. This remains live after the item-267 repair.

276. **OPUS-PRIOR-ROUTE-RECOMPILE-01 — checkpoint selection coordinates
     recompute one plan-invariant donor PDF.** `audio_chirplet_prior` rebuilds
     the donor byte partition and compact row route, reacquires reference and
     donor values, and refolds the same PDF for each applicable selection
     coordinate even though the source plan, donor authority, capacity, and
     row layout are unchanged. Retain that immutable PDF in the evaluation
     runtime keyed by those actual operands; do not mix donor caching into the
     common source acquisition route or add a source-specialized selector.

277. **EPSILON-EDGE-VALUE-REACQUIRE-01 — Current and Frozen epsilon discard
     complete source values after PDF inference and acquire them again.**
     `_prepare_edge_inputs` acquires every complete coefficient value required
     by the estimator. `_select_sources` retains only the resulting PDFs and
     selected layouts, so selected-only autoembedding reacquires the selected
     source intervals and ordinary preparation reacquires every complete
     interval for support and metric folding. For dense Haar sources that is a
     second packed sampled-field transfer and complete approximation analysis,
     not the unavoidable first `Omega(N)` root reduction. Retain the edge-input
     value product through its selection consumer: gather selected values from
     its sole complete-row swizzle for selected-only execution, and fold the
     same complete tensor into support and metric reductions during ordinary
     Current/Frozen preparation. Uniform, log-linear, and prior selection keep
     their existing post-selection acquisition. This agenda is not yet
     implemented.

     Resolved statically on 2026-09-03. `_prepare_edge_inputs` now writes every
     complete cover into group-width views of one `_CompleteValues` packet and
     `_EpsilonSelections` retains that relation only through selection and
     complete folding. Selected-only execution maps compact source positions
     once through `input_serialized_row_positions`; ordinary preparation
     gathers the final `select_nodes` serialized positions from the same group
     view. Evaluation terminal forms are copied, projected, or accumulated by
     `task_basis_source_complete_value_covers` during that first acquisition.
     Non-epsilon policies still acquire only after selection. The retained
     packet is deleted before the prepared model products leave source
     preparation. This is static source evidence; no repository source or
     configuration was executed.

278. **EPSILON-EDGE-PACKET-REPACK-01 — epsilon inference allocates and copies a
     second complete coefficient packet.** `_prepare_edge_inputs` allocates one
     complete value tensor per source group. `_epsilon_ztc_pdfs` then allocates
     another packed coefficient tensor and copies every group value into it,
     adding `Theta(complete coefficient scalars)` work and overlapping storage
     before model execution. The sole packed edge-input allocation must be the
     acquisition destination; group spans are views into that product, not
     separately allocated tensors later repacked into it. That retained packet
     is also the value authority required by item 277. This agenda is not yet
     implemented.

     Resolved statically on 2026-09-03. `_prepare_edge_inputs` performs the one
     `allocate_basis_autoembedding_packet` call and acquires directly into its
     per-source row-and-lane views. `_epsilon_ztc_pdfs` consumes that exact
     packet and contains no allocation or group copy. This deletes the second
     complete coefficient allocation and `Theta(complete coefficient scalars)`
     repack. This is static source evidence; no repository source or
     configuration was executed.

279. **COMPLETE-FOLD-RETAINED-BOUNDARY-HOST-FENCE-01 — the complete-value fold
     host-reads two retained-row bounds for every bounded cover.** After
     `RowRoute` has already retained concrete acquisition and row intervals,
     `_complete_source_values` calls `torch.searchsorted` for each cover and
     copies the two device results through `.to("cpu").tolist()` merely to slice
     its retained destination. This is a surviving repeated fence omitted by
     item 267's earlier resolution. A complete epsilon destination is already
     aligned with `[begin:limit]` and must be written directly. A sparse
     retained destination must consume an already-owned row route or one
     device-side compact/index relation; neither case needs Python to rediscover
     device bounds. This agenda is not yet implemented.

     Resolved statically on 2026-09-03. Complete epsilon packet covers use
     their aligned `[begin:limit]` views directly. Sparse non-epsilon retention
     derives all cover boundaries from the host-owned `RowRoute`, evaluates one
     device `searchsorted` over that whole boundary relation, and transfers the
     small offset vector once. Exact per-cover slices replace the former two
     scalar device-to-host reads per cover without scanning every selected row
     for every cover. This retains one bulk route-realization synchronization;
     it does not claim a device-only segmented source executor. Row energy and
     the FP64 metric baseline now share the one bounded
     `_fold_complete_values` owner in both paths. This is static source
     evidence; no repository source or configuration was executed.

R24 averaged 43.484 seconds per 640-document update. Its second seven updates
still averaged 42.027 seconds, excluding cold compilation as the principal
cause. The resulting 14.718 documents/second is contended by unrelated H200
work and is not a clean benchmark, but it remains far below the same-task r17
warm rate of 123–145 documents/second. The older 1,695.5 documents/second run
used a smaller dense 128-square workload and is not a like-for-like target;
the 2,059-update diagnostic used four-document microbatches and corresponds to
68.6 documents/second. These denominator corrections do not alter the named
asymptotic defects above.
