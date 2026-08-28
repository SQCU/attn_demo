# Chirplet rate and production-autoembedding authority history

Status: binding recovered history and correction ledger, 2026-08-28.

This note records why the complete chirplet coefficient document, codec-rate
conditioning, epsilon-ZTC, population preconditioning, production
autoembedding, task metrics, and source-form artifacts are one ordered data
flow. It is reconstructed from user-authored transcript turns. Later code or
prose does not acquire authority by contradicting this history.

## Chronology

### 2026-08-06: resolution bands have different statistics

The first normalization requirement was explicitly within one representation:

> "the current sit module and paper note that different scales/resolutions end
> up having magnitude mismatches and other variance problems that come from
> fine coeffiients and coarse coefficients having literally different
> statistical properties."

The same turn required the variable-depth data preparation to preserve this
fact. It is recorded at `2026-08-06T06:05:11.618Z` in:

`/Users/mdot/.codex/sessions/2026/08/05/rollout-2026-08-05T17-17-07-019fd46e-5057-7942-aab3-c94575fab836.jsonl`.

### 2026-08-20 through 2026-08-21: EDM preconditioning is a population metric

The cross-source extension was explicit:

> "look at using EDM paper style normalization of data (even though we aren't
> injecting noise lol) so that we can have something more consistent in scale
> and so on between audio, motion, image wavelet"

The immediately resulting specification was `c_in = 1 / sigma`,
`c_out = sigma`, and loss in normalized coordinates, where sigma is measured
per coefficient class and resolution band over a declared population. It also
stated that document RMS remains the separate content-adaptive support metric
for epsilon/ZTC. The user then requested the next training run "while using
the edm style input normalization."

These turns and their in-session reduction occur at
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

The 2026-08-20 turns are in the Claude transcript above. The 2026-08-24 turns
begin at `2026-08-24T00:10:13.523Z` in:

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
`2026-08-27T03:12:26.980Z` in the Codex transcript above.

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

The accepted source set subsequently includes Haar as the fourth source. One
optimizer update receives one independently sampled ragged microbatch from
each source by gradient accumulation; source names do not order or stack a
same-shaped batch.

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
`2026-08-28T06:01:21.661Z`, and `2026-08-28T09:24:41.856Z` in the Codex
transcript above.

## Binding reduction

For one sampled source document, the ordered computation is:

```text
source analysis
  -> complete coefficient document C
  -> declared generalized-Morton refinement relation over every row of C
  -> source-owned codec donor comparison on those same row identities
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
   donor.** The semantic target is correctly complete, but current preparation
   builds a second complete coefficient document, header, refinement graph,
   layout, aligned value relation, and several full-row distortion vectors for
   the decoded Opus signal. Only one transient row priority and document-level
   donor reductions are consumed. The correction is to stream unchanged
   refit analysis chunks against the original row-identity permutation and
   discard rowwise donor intermediates before policy covers are retained.
3. **The production-autoembedding evaluator cannot complete.** It dereferences
   the normalization schema through an unimported module name. This is a
   direct source error, not a model-quality result.
4. **The production-autoembedding evidence contract stops at one density
   figure.** It omits the existing invariant task metric relation and publishes
   no source-form artifacts. Its prose says source synthesis is not applied,
   contradicting the later explicit evidence requirement.
5. **A single old audio normalized MSE was interpreted as model behavior.** It
   was measured under the regressed document-RMS boundary and without retained
   source-form output. It has no baseline status.

The 20,754,432-row eight-second stereo audio target is not itself a regression.
It is the declared complete population of three half-overlap window families,
nine chirp rates, and every complex FFT bin. Rate policies may select a small
`C_R`, and execution may cover `C` in bounded pieces, but neither may silently
replace `C`. The correct optimization target is removal of duplicate physical
representations and earlier subtree rejection before model allocation, not a
change to the scientific coefficient target.
