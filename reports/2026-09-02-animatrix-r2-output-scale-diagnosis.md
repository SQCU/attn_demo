# Animatrix r2 output-scale diagnosis

## Scope and retained evidence

This diagnosis covers the committed ten-minute H200 run
`sit_haar_animatrix_raster_production_autoembedding_10min_h200_nkcut2_20260902_r2`.
The run artifacts are retained in:

- `runs/sit_haar_animatrix_raster_production_autoembedding_10min_h200_nkcut2_20260902_r2/`
- `figures/training_evidence/sit_haar_animatrix_raster_production_autoembedding_10min_h200_nkcut2_20260902_r2/`

The checkpoints identify source revision
`9f10dea67c0f36d6c94014d53ea936061579129c`.  This report compares the
committed initial, middle, and final checkpoints and all eight retained
source/reconstruction presentations.  The rapid-fit historical source used for
comparison is `59fce01b7aa8e2a6c973654eceb5dcebc7dab8d9`.

## Finding

The nearly black output is explained by two optimizer updates applied to the
strongly contractive random composition of the independent production encoder
and decoder projections.  There is no additional scaling, normalized-loss, or
FP32-optimizer defect in this run.

The run completed one 640-document optimizer update at 370.548 seconds and a
second at 741.082 seconds.  The wall-clock limit is checked before beginning an
update, so a nominal 600-second run retains the second update after it crosses
the limit.  Effective throughput was 1.727 documents per second.  Consequently,
the run is evidence for only two Adam updates, not for the rapid-fit behavior of
the historical 120-second execution, which stepped after every four-document
microbatch.

Changing the required 320-document physical microbatch or 640-document
optimizer batch to reproduce that historical update frequency would violate
the current batch contract.  The direct follow-up is therefore throughput work
that increases the number of valid 640-document updates in the evaluation
window, not a source-specific projection, an identity initialization, a tied
projection, a pseudoinverse, or another loss.

## Parameter-scale evidence

The checkpoint contains four independent BF16 `512 x 512` affine weights and
four BF16 biases: coarsest/refined embedding and coarsest/refined unembedding.
All eight tensors changed.  Their Adam moments are FP32 and nonzero, with step
counters 1 and 2.  Weight norms remain approximately 13.07, while each first
update changes a weight matrix by approximately 0.0385 in norm and the total
two-update change is approximately 0.0764.  The largest quantized element step
per update is `0.001098633`.

For the three live coefficient lanes, let
`A = W_unembed[:3] @ W_embed[:, :3]`.  The observed diagonal and distance from
identity are:

| family | checkpoint | diagonal of A | `||A - I||_F` |
| --- | --- | --- | ---: |
| coarsest | initial | `[-0.00407, 0.00370, -0.02462]` | 1.7469 |
| coarsest | middle | `[0.00881, 0.01678, -0.01319]` | 1.7258 |
| coarsest | final | `[0.02176, 0.03011, -0.00130]` | 1.7048 |
| refined | initial | `[0.00044, -0.00302, 0.02119]` | 1.7216 |
| refined | middle | `[0.01390, 0.00924, 0.03313]` | 1.7004 |
| refined | final | `[0.02768, 0.02155, 0.04546]` | 1.6792 |

At the final checkpoint, the mean absolute off-diagonal response is 0.02960
for the coarsest family and 0.02909 for the refined family.  Thus the wanted
same-lane gain is still only about two to four-and-a-half percent and is of the
same order as cross-lane response.  The projections are learning in the right
direction, but two updates do not undo their initial contraction.

## Output-scale and metric evidence

Aggregate statistics across the eight retained RGB presentations are:

| image | channel mean | channel standard deviation | maximum | luminance above 0.05 |
| --- | --- | --- | ---: | ---: |
| source target | `[0.250998, 0.282572, 0.238992]` | `[0.236754, 0.282165, 0.239747]` | 1.000000 | 67.500% |
| initial reconstruction | `[0.022467, 0.000204, 0.000002]` | `[0.008760, 0.000871, 0.000135]` | 0.070588 | 0.000% |
| middle reconstruction | `[0.034775, 0.011580, 0.004763]` | `[0.016574, 0.010552, 0.003486]` | 0.105882 | 0.029% |
| final reconstruction | `[0.047211, 0.025104, 0.017373]` | `[0.024693, 0.019288, 0.010916]` | 0.160784 | 13.878% |

The task coefficient MSE improves `0.129437 -> 0.119353 -> 0.109632` and
source-form MSE improves `0.128700 -> 0.118608 -> 0.108874`.  The color and
correlation diagnostics also improve as low-frequency amplitude grows, but
gradient cosine error remains `0.998897 -> 0.984259 -> 0.977906`.  The rendered
evidence therefore does not support a recovered image autoencoder: it records
small low-frequency/color gains while spatial edges remain almost entirely
absent.

## Dataflow audit

`src/data/coefficient_population_preconditioning.py` applies the declared
population law as `c_in = value / sigma` and `c_out = normalized_value * sigma`;
these are exact inverses on the live scalar lanes.  The production embedding
path pads those lanes to hidden rank, applies the shared stage projection, and
the production unembedding path projects back before `c_out`.

`src/data/task_basis_document_execution.py` compares normalized targets and
outputs only on live scalar lanes, excludes the physical tail by row validity,
and computes source/task values after `c_out`.  The training objective averages
each document's normalized scalar error and then averages the 640 documents;
there is no extra scalar-count or batch-size division.  The FP32 master AdamW
implementation accumulates gradients into FP32 masters, steps them, and copies
the result back to BF16 parameters.  The changed tensors and FP32 moment state
in both checkpoints corroborate that execution.

The historical `59fce01b` implementation used the same production
embedding/unembedding topology, the equivalent population normalization, and
the same Adam hyperparameters (`lr=0.001`, betas `0.9/0.95`, no weight decay).
Its decisive execution difference was optimizer-step frequency.  No direct
architectural deregression is therefore warranted by the retained r2 evidence.
