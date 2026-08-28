# Coefficient normalization authority and recovered history

Status: binding correction, 2026-08-28.

This note records the normalization contract recovered from the user
transcripts and the former repository source.  It distinguishes the statistic
used to define epsilon-ZTC significance from the statistic used to condition
the shared neural coefficient boundary.  They are different quantities with
different scopes.  No implementation may collapse them into one scale.

## User authority

On 2026-08-06 the user identified the original within-representation problem:

> "the current sit module and paper note that different scales/resolutions end
> up having magnitude mismatches and other variance problems that come from
> fine coeffiients and coarse coefficients having literally different
> statistical properties."

The same turn asked how much the embeddings for those resolutions could share.
The contemporaneous repository analysis measured approximately `4.4`, `0.17`,
`0.060`, and `0.023` RMS across the coarsest and three Haar resolution bands.
The user then directed that the conclusions be written and that variable-depth
data preparation use them.

On 2026-08-20 the user generalized the requirement across source
representations:

> "look at using EDM paper style normalization of data (even though we aren't
> injecting noise lol) so that we can have something more consistent in scale
> and so on between audio, motion, image wavelet"

The resulting in-session specification stated `c_in = 1 / sigma`,
`c_out = sigma`, and loss in normalized coordinates, with a measured
population sigma for each coefficient class and resolution band.  It expressly
kept document RMS as the separate content-adaptive epsilon/ZTC support metric.
The user then ordered a ten-minute run "while using the edm style input
normalization" on 2026-08-21.

On 2026-08-28 the user rejected the later complete-document interpretation and
restated the within-document requirement:

> "the eps ztc structure clearly demonstrated that different coefficeint
> resolution bands in the same media need different rms scale nromalization
> factors"

The transcript records are:

- `/Users/mdot/.codex/sessions/2026/08/05/rollout-2026-08-05T17-17-07-019fd46e-5057-7942-aab3-c94575fab836.jsonl`, beginning at
  `2026-08-06T06:05:11.618Z`;
- `/Users/mdot/.claude-personal/projects/-Users-mdot-attn-demo/dac5ee8f-5640-44cf-8383-ec5f8ff00479.jsonl`, beginning at
  `2026-08-20T23:47:19.196Z`.

## Recovered implementation history

The repository contained two successive, compatible pieces of normalization
work.

First, `docs/coefficient-normalization.md` and
`src/data/scale_preconditioning.py` measured RMS per document and per Haar
resolution band for a discrete likelihood/companding experiment.  That work
established the within-document magnitude mismatch and showed why one fixed
ladder or one document-wide constant could not describe every band.  It did
not yet define the later cross-source network metric.

Second, the cross-source EDM work replaced the network-side statistic with a
fixed population statistic while retaining the document statistic for support.
The former files were:

- `src/data/span_class_preconditioning.py`;
- `tools/measure_span_class_statistics.py`;
- `docs/span-class-preconditioning-receipt-20260820.md`;
- `docs/span-frame-functional-losses-receipt-20260820.md`; and
- `figures/training_evidence/span_class_statistics/receipt.json`.

The source applied `rows / sigma[:, None]` before embedding and
`rows * sigma[:, None]` after unembedding.  The measuring program estimated
sigma over a declared corpus per `(coefficient table class, resolution band)`.
The retained receipt reported population sigmas spanning approximately `29.6`
to `0.19`, and a cross-class MSE spread reduced from approximately `17735x` to
`10.9x` after preconditioning.  It stated explicitly that document RMS remained
the epsilon/ZTC support metric and that normalized-coordinate training loss was
reported separately from raw-coordinate evaluation after `c_out`.

Those files were later deleted.  Subsequent prose and source assigned one
complete-document `coefficient_row_l2_rms_v1` value all of the following jobs:

1. epsilon/ZTC row significance;
2. encoder input normalization;
3. decoder output restoration;
4. normalized autoembedding evidence; and
5. cross-source loss balancing.

That collapse is the regression.  A selected audio band can be nearly ten
times the complete-document RMS even when its own population scale is ordinary;
squaring that ratio manufactures an approximately hundred-fold normalized MSE.
It does not diagnose the shared affine pair until normalization is restored to
the declared resolution-band relation.

Historical Git objects are cited only as content locations, not as semantic
authority derived from commit names:

- `074ca57b4add40aca87b89af1d18cc6b4a1be474` contains the former
  `docs/coefficient-normalization.md`;
- `c9ed982` contains the former
  `docs/sit-variable-depth-scale-statistics-paper-audit.md`;
- `6f7de0544ab6893021828379adafef04fedec846` contains the former
  `src/data/span_class_preconditioning.py` and statistics program;
- `d4c606d5e8474e925deb215eedf71d0767000fa8` contains the former
  cross-source receipt; and
- `749ceb3180dc499dff19d448db2c3fec5ae3a5e4` is the tree state in which those
  cross-source files disappeared.

## Structural regressions exposed by the restored run

Restoring population-coordinate normalization made two independent data-path
errors visible before a second optimizer update could complete.

First, the geometry header copied every causal-root identity and every root's
temporal-key digits into `metadata_img`. The exact integer RVQ then correctly
expanded that noncompact relation: one observed Haar document produced 1,303
geometry rows and 124,122 exact metadata tokens, of which 117,605 were residual
tokens. These rows had no synthesis consumer; their only use was assigning
metadata-loss ownership to physical covers. The underlying false premise was
that the already explicit `complete_layout` coefficient addresses were a
side-channel and root placement had to be retransmitted in the header. The
shared decoder contract says the opposite: metadata is compact generative
geometry, while the complete coefficient layout is the declared output
relation. The corrected header has `1 + axis rows + schedule-event rows +
source rows`; full root/key/edge relations remain in `ProductRefinementIndex`.
For the observed Haar case this is eight geometry rows, independent of root
population.

Second, graph construction materialized all generalized-Morton digits for all
complete coefficient rows as a dense `N x E` integer tensor, together with
same-sized quotient/remainder scratch and `N x R` divisors. The audio source
reached roughly 20.7 million complete rows and 17 schedule events, causing a
single 5.25 GiB allocation after model and optimizer state already occupied
the accelerator. Morton is the causal sequence swizzle and refinement-parent
relation, not a transmitted code object. Construction must therefore advance
one refinement stage at a time from parent identity plus that stage's digit
tuple, retaining only present CSR edge digits and the final row permutation.

## The two-scale algebra

Let document `d` contain complete coefficient rows `v[d,r]`, with each norm
restricted to the row's live scalar lanes.

The content-adaptive support statistic is

```text
support_rms[d]
  = sqrt((1 / row_count[d]) * sum_r ||v[d,r]||_2^2)

support_log_epsilon[d,r]
  = log(max(||v[d,r]||_2 / support_rms[d], tiny)).
```

`support_rms` belongs only to coefficient significance, epsilon calibration,
and the exact metadata needed to interpret that support law.  It is computed
from the complete coefficient document before selection.  It is not `c_in`,
`c_out`, or a loss-balancing operand.

Let `band(d,r)` be the source-declared coefficient statistical class and
resolution band for row `r`, and let `sigma[band]` be its positive population
standard deviation measured from a declared corpus:

```text
normalized[d,r]       = v[d,r] / sigma[band(d,r)]
normalized_hat[d,r]   = shared_model(normalized[d,r])
v_hat[d,r]            = sigma[band(d,r)] * normalized_hat[d,r]

training_value_loss
  = mean_live((normalized_hat - normalized_target)^2).
```

Raw coefficient support/value metrics compare `v_hat` with `v` after the exact
matching `c_out`.  Named normalized metrics compare `normalized_hat` with
`normalized_target`.  Synthesis and its secondary metrics consume `v_hat`,
never the normalized rows.

The sigma table is fixed for a declared source population and retained in the
resolved source configuration and checkpoint contract.  It is never estimated
from a selected document, selected support, physical cover, decoder output, or
evaluation sample.  Changing the population statistic creates a new training
and comparison series.

## Resolution band is explicit data, not model inference

A normalization band is a source-declared statistical grouping of coefficient
rows.  It need not equal product-refinement graph depth.

- Haar uses the coarsest approximation band and each declared detail octave.
- Multi-window audio chirplets use window family as a resolution-band operand:
  different window lengths have different time/frequency resolution even
  though the shared containment graph places their coefficient atoms on one
  common finest product lattice.
- A finite-product chirplet analysis with one block-resolution family has one
  band.  If its analysis later declares multiple block-resolution families,
  those become additional explicit bands without adding a model path.

The shared model must not infer a band from source name, modality, address
width, tensor width, coefficient values, or graph depth.  Source configuration
selects the analysis and its measured sigma table before execution.  Source
lowering carries the exact row-to-band relation and the resulting per-row
`c_in/c_out` scale beside the coefficient layout.  The scale is an affine
boundary operand, not a token, refinement axis, attention row, embedding-table
selector, or architectural branch.

The old term `table class` denoted a coefficient statistical class in a former
packet representation.  It does not authorize restoring source-kind tables or
alternate model embedders.  The current implementation has one shared
coefficient path and two already-admitted affine families selected only by
coarsest versus refined row scatter/gather.  Normalization does not add another
family.

## Retained population measurement

The corrected source-side population program was executed from revision
`7ff2fcc743a1410b197f4b187612786e58abb2ac` on `ws-1`, and its complete
device-produced relation was retained on the local Mac at
`figures/data_evidence/sit_joint_coefficient_resolution_band_population_20260828_ws1_streamed/`.
The retained sparse rows are:

| source | statistical class | resolution band | population sigma |
| --- | ---: | ---: | ---: |
| Haar | 0 | 0 | 1.852264775075248 |
| Haar | 1 | 1 | 0.28625864614158386 |
| Haar | 1 | 2 | 0.11547130392231864 |
| Haar | 1 | 3 | 0.04785033748740175 |
| audio chirplet | 0 | 0 | 0.060163220230297236 |
| audio chirplet | 0 | 1 | 0.060138529850682965 |
| audio chirplet | 0 | 2 | 0.060045278949417955 |
| motion chirplet | 0 | 0 | 0.11392086566848102 |
| pulse echo chirplet | 0 | 0 | 0.009042503401626047 |

These rows are corpus measurements over complete raw coefficient relations,
not values estimated from a training example, selected support, or decoder
output. The resolved source fragments carry these exact sparse tables.

## Required source correction

The regressed single `coefficient_rms` authority is replaced without a legacy
branch. The binding correction consists of:

1. Rename and retain complete-document RMS solely as `support_rms` throughout
   analysis, epsilon/ZTC preparation, and its metadata summary.
2. Add one explicit normalization-band ordinal per complete coefficient row.
3. Resolve one positive, corpus-measured EDM sigma per declared band from the
   source configuration, and lower it to one exact scale per row.
4. Carry selected and complete row scales through the same row selection,
   cover, scatter, and decoder-layout relations as coefficient identities.
5. Apply `c_in` before the production embedding and `c_out` immediately after
   production unembedding, including autoembedding.
6. Train coefficient value reconstruction in normalized coordinates.  Retain
   separately named normalized loss telemetry and raw task-basis metrics after
   `c_out`.
7. Normalize coefficient histograms and autoembedding densities with the same
   row scale.  Partition retained evidence by declared normalization band as
   well as by the coarsest/refined projection family.
8. Replace the one-document normalization literal in every source fragment,
   checkpoint contract, geometry description, SML reduction, acceptance plan,
   and presentation column that currently assigns it network authority.
9. Measure and retain the four-source population sigma tables before the next
   joint training run.  Identity placeholder scales do not constitute the EDM
   experiment.

After this migration, an autoembedding failure means that the shared production
affine pair failed to transport normalized coefficient signal.  A raw
coefficient, audio, motion, or pulse-echo synthesis failure then has a named
location after the exact inverse scale.  The former hundred-fold audio number
has no evidentiary status under the corrected contract and must not be carried
forward as a baseline.
