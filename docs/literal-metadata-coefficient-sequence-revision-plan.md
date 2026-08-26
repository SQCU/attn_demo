# Literal metadata and coefficient sequence

## Authority

The executable reduction in
`docs/literal-metadata-coefficient-sequence.sml` is the architecture contract.
Production tensors implement that reduction with packed rows and document
offsets. Python container shapes do not define another model relation.

For every basis span, sequence lowering is exactly

```text
[metadata_img RVQ tokens]
[intrinsic metadata_sparsity RVQ tokens]
[realized metadata_sparsity RVQ tokens]
[ordinary basis coefficient embeddings]
```

Multiple spans are concatenated in source-declared order. No value inside a
span selects an embedder, unembedder, basis, metric, evaluator, or model path.
The source and model configuration select those functions before execution.

Every sequence row has model rank H. Runtime coefficient channels are scalar
coordinates of one basis row and are zero-extended to H immediately before
the shared coefficient embedding. They never multiply attention context and
never select a parameter bank.

## Geometry header

`metadata_img` names the exact domain, normalization, and ordering operands
needed to interpret a Morton-coded coefficient relation. For audio chirplets
these include sample count, sample rate, runtime channel count, configured
scale count, coefficient row count, Morton axis widths, normalization scale,
and the two following header extents. For Haar images they include height,
width, runtime channel count, level count, coefficient row count, Morton axis
widths, normalization scale, and the same extents.

The descriptor is a small fixed-width integer row. Its codec is exact integer
residual VQ:

```text
r_0 = descriptor
k_s = argmin_k mean((r_s - round(Q_s[k]))^2)
r_s+1 = r_s - round(Q_s[k_s])
```

Each selected stage identifier is one learned H-rank token. Nonzero final
residual coordinates use the configured signed-radix token grammar. Decoding
sums rounded selected atoms and the residual exactly. Learned stages improve
rate; parser correctness does not depend on their fit.

The decoded geometry contains the intrinsic-field and realized-graph token
counts. Reading these exact extents is literal parsing. It does not authorize
semantic dispatch.

## Sparsity headers

The intrinsic sparsity field records the critical rejection coordinate over
the declared coarse-to-fine graph. The realized graph records the sampled
child outcomes whose surviving leaves enumerate the coefficient body. Both
are packed scalar fields carrying explicit document IDs, Morton-prefix codes,
depths, and document offsets.

Each complete field is encoded into one document latent:

```text
m_g = norm_out(P_doc(norm_in(mean_v(P_source(g(v))))))
```

The document latent uses the residual finite-scalar quantizer:

```text
r_0       = m_g
u_s       = tanh(r_s D_s)
digit_s   = round(clamp(7 (u_s + 1) / 2, 0, 7))
dequant_s = 2 digit_s / 7 - 1
k_s       = pack_base8(digit_s)
r_s+1     = r_s - dequant_s U_s
header_s  = stage_s + dequant_s T_s
```

The forward value through rounding is
`u + stop_gradient(dequant - u)`. The admitted configuration uses 21
eight-level coordinates per stage, packed into one 63-bit identifier, and 12
residual stages. There is no learned table indexed by that identifier. `T_s`
projects all 21 dequantized coordinates to H, and `stage_s` supplies stage
identity.

Training exposes each document to full and sampled prefix extents. A sampled
extent gates residual subtraction, field reconstruction, transport, and the
literal header length by the same stage count; it never replaces omitted
stages with identifier zero. Evaluation uses the complete configured prefix
unless a named rate coordinate supplies another extent.

Latent fit is

```text
mean(r_S^2) / max(mean(stop_gradient(m_g)^2), 1)
```

The decoded field is evaluated at explicit graph coordinates. Let `phi(v)` be
the learned full-rank feature of the byte decomposition of the declared
`(depth(v), Morton-prefix(v))` operands:

```text
digits(v) = bytes(depth(v)) ++ bytes(Morton-prefix(v))
phi(v)    = norm_out(P_out(silu(P_hidden(norm_in(sum(embed(digits(v))))))))
latent_s  = dequant_s U_s
decoder_s = contract(latent_s, W_decoder)
g_hat(v)  = base + sum_s contract(phi(v), decoder_s) + bias_s
```

This coordinate feature is internal to field reconstruction. It is never
added to a header or coefficient token payload and is never interpreted as a
basis or modality selector. Intrinsic and realized fields own separate dense
maps because their value distributions differ. Their emitted H rows
nevertheless enter the same literal header sequence.

Before optimizer construction, each field codec is calibrated from one
source-selected packed relation: the field median initializes `base`, and the
shared decoder form is initialized at one tenth of the measured centered field
spread. Only the residual-FSQ down/up maps and coordinate-conditioned field
decoder forms use the configured short-run learning-rate multiplier; pooling,
normalization, base field, token projection, and stage embeddings remain at the
base optimizer rate. The optimizer begins at one tenth of its configured
maximum, warms by cosine over the first five percent of 1,050 updates, follows
the finite cosine descent, and caps the global gradient norm at eight. Field
fit, latent residual fit, identifier entropy, support accuracy, and
coefficient-task error remain separate retained measurements.

The realized field is evaluated breadth-first. Positive child logits advance
the frontier. The recovered leaves define the body coefficient coordinates.
Support metrics therefore measure edge classification and final coordinate
recovery, including omitted and invented coordinates.

## Coefficient body

For one coefficient value vector `c` of runtime width C and shared model rank
H,

```text
pad_H(c)[i] = c[i] when i < C, else 0
body_coefficient_embedding(c) = W_embed pad_H(c) + b_embed
```

The decoder uses the ordinary shared affine unembedding:

```text
c_hat = prefix_C(W_unembed h + b_unembed)
```

Encoder and decoder transformer trunks consume the same header/body lowering.
Autoembedding applies these exact production affine modules and weights with
both trunks omitted. Basis orientation, chirp rate, time, frequency, scale,
and spatial coordinates remain explicit row addresses; none are concatenated
into wider coefficient values.

## Source boundary

A selected source module owns its sampling configuration and emits a packed
coefficient document plus the three metadata relations. Shared data, model,
trainer, and evaluator interfaces do not enumerate source sampling axes.

Audio chirplet sources sample the corpus uniformly by source identity and
time, with configured 2, 8, and 16 second durations. The configured chirplet
lattice includes every declared window, time, signed-frequency, and chirp-rate
coordinate. Audio and Haar both lower to `PackedBasisRows` before model
execution.

Documents in one update remain ragged. Training concatenates independently
sampled documents and carries offsets; it never pads or shape-buckets them to
a common coefficient count.

## Pre-execution configuration closure

No further training or evaluation precedes configuration and evidence closure.
One recursive import fold composes separately authored model, immutable
dataset, source sampling, source-identity population, evaluation-policy, and
presentation fragments. A leaf experiment contains run duration, optimizer,
checkpoint, and telemetry operands plus explicit fragment imports; it does not
repeat any transitive source or evaluation definition. Source identities are
opaque reproducibility coordinates interpreted only by the selected source.
They are not model metadata, coefficient coordinates, or generic keys carrying
optional control state.

Statistics and visualization consume the same retained metric relations.
Every retained relation receives a bounded visual reduction under the normal
`figures/` mapping, while selected source identities additionally receive the
declared audio, video, coefficient, and difference artifacts. Logging,
statistical reduction, and figure generation are shared top-level functions;
trainers, evaluators, and basis-specific leaves do not reimplement them.
Metric panels are paginated into presentation-configured grids; a scalar
column does not acquire its own directory or one-file-per-sample export. The
overview, complete metric pages, and serialized trajectory are three terminal
views of the same retained columns, including optimizer loss descent and data
transport rather than reconstructed after the run by a second evaluator.

## Policy family

Every training and evaluation policy is a coordinate inside the declared
intrinsic graph envelope:

```text
(critical_epsilon, child_logit_tail_mass)
```

Critical-epsilon sweeps and child-logit-tail sweeps provide independent
fine-to-coarse rejection families. Their composition always produces an
ordinary coefficient document and its realized graph. A policy does not
create a model output type or evaluator branch.

## Loss and metric relation

Every loss-bearing output passes through the same task-basis metric
functional. For target support `A`, reconstructed support `B`, and basis
coefficient vectors `C_A`, `C_B`, the primary relation retains:

- support intersection, union, precision, recall, omissions, and inventions;
- coefficient value error on `A ∩ B`;
- policy rejection error between the complete intrinsic document and the
  selected target;
- total output error between the complete intrinsic document and the
  reconstruction;
- channel/component histogram KL divergence;
- covariance of coefficient error over declared basis coordinates;
- geometry, intrinsic-header, realized-header, and coefficient-body rates.

Training combines ordinary task-space terms:

```text
L = alpha_value * selected_coefficient_error
  + alpha_autoembed * production_autoembedding_error
  + alpha_support * realized_graph_error
  + alpha_intrinsic * intrinsic_field_error
  + alpha_rvq * (geometry_rvq_fit + sparsity_rvq_fit)
```

No synthesized-raster or waveform loss replaces the emitted coefficient
task. A named synthesis functional may add secondary log-mel, rendered-field,
or perceptual measurements.

## Evaluation and artifacts

Initial, middle, and final checkpoints use identical sample identities and
policy coordinates. The evaluation series retains population means and
variances for all metric columns, training wallclock, presented documents,
header/body rates, dataset service counters, and accelerator transfer/stall
measurements.

Representative audio artifacts are time-indexed media. They include target
and reconstructed audio, coefficient atlases over time, false-color magnified
coefficient differences, and metric trajectories. Image evaluations use the
corresponding declared field synthesis and never establish raster amplitudes
as a canonical task space.

Execution evidence belongs under the configuration's normal
`figures/training_evidence/<experiment-name>` mapping. Artifact count follows
the representative sample and checkpoint schedule; it is not multiplied by
every metric row.
