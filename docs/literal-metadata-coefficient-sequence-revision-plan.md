# Literal metadata-and-coefficient sequence revision

## Purpose

This is the blocking integration plan for removing the assistant-invented
``program`` tier, rent-ordered interleaving, and every model/data/evaluator
special case derived from them.

The user-authored sequence law is the sole authority:

```text
[metadata-A tokens][basis-A coefficient embeddings]
[metadata-B tokens][basis-B coefficient embeddings]
...
```

The words ``field/route program`` first entered the current transcript as an
assistant description.  The user later quoted that sentence while redirecting
the task; the quotation was not an authorization.  It was subsequently copied
into repository instructions, prose, SML, packet names, audio types, and
evaluation language.  This plan removes that propagation rather than
preserving it as a compatibility surface.

Likewise, metadata rent is a measured rate relation.  It has no authority to
reorder basis spans.  The sentence requiring modalities to be interleaved by
rent is a countermand of the literal sequence law, not an alternate
serialization worth retaining.

No training, evaluation, benchmark, or evidence collection may occur between
the beginning of this revision and the committed end-to-end implementation.
No compatibility adapter will make the forbidden representation executable.

## Correct formal object

The executable specification will be replaced by an SML reduction equivalent
to the following.  Names identifying a basis operation exist only at the
source/configuration boundary; they are not token types and the model never
infers them.

```sml
type coordinate = int vector
type scalar_row = real vector
type hidden = real vector

type coefficient =
  { coordinate : coordinate
  , value : scalar_row
  }

type metadata_header = hidden list

type coefficient_span =
  { metadata : metadata_header
  , coefficients : coefficient list
  }

type basis_boundary =
  { analyze : real vector -> coefficient list
  , synthesize : coefficient list -> real vector
  , measure : coefficient list * coefficient list ->
              (string * real vector) list
  , measure_rate : coefficient list ->
                   (string * real vector) list
  }

type shared_autoencoder =
  { embed : scalar_row -> hidden
  , unembed : int * hidden -> scalar_row
  , encode : hidden list -> hidden list
  , decode : hidden list -> hidden list
  }

fun lower_span model ({metadata, coefficients} : coefficient_span) =
  metadata @ List.map (fn {value, ...} => #embed model value) coefficients

fun lower_document model spans =
  List.concat (List.map (lower_span model) spans)
```

The replacement ``docs/literal-metadata-coefficient-sequence.sml`` will make
the affine rule executable rather than leaving ``embed`` and ``unembed`` as
unconstrained signatures.  Its core reduction is:

```sml
type affine =
  { weight : real vector vector
  , bias : real vector
  }

fun dot (left, right) =
  Vector.foldl op+ 0.0
    (Vector.tabulate
      (Vector.length left,
       fn i => Vector.sub (left, i) * Vector.sub (right, i)))

fun dense ({weight, bias} : affine) input =
  Vector.mapi
    (fn (row, offset) => offset + dot (Vector.sub (weight, row), input))
    bias

fun padH hiddenDim input =
  Vector.tabulate
    (hiddenDim,
     fn i => if i < Vector.length input then Vector.sub (input, i) else 0.0)

fun prefix count input =
  Vector.tabulate (count, fn i => Vector.sub (input, i))

fun embedCoefficient hiddenDim inputProjection coefficient =
  dense inputProjection (padH hiddenDim coefficient)

fun unembedCoefficient validCount outputProjection hidden =
  prefix validCount (dense outputProjection hidden)
```

The production kernels are required to be a device lowering of this
reduction.  Python types and function signatures are not accepted as a
substitute for it.

The production lowering may use flat device tensors, counted high-water
arenas, offsets, scans, and fused kernels.  Those physical types must implement
this reduction exactly.  They may not add a third semantic member, inspect
decoded integers to select a model path, or attach an uncharged addressing
feature to every coefficient embedding.

### Exact autoencoding task

This revision is an autoencoder experiment.  It does not require coefficient
content latents to be a discrete byte codec.  Rate means the retained
coefficient-row population, metadata-token population, and resulting attention
sequence length.  BF16 or other continuous content latents are allowed and do
not block the experiment; reports simply may not relabel those row/context
rates as compressed payload bytes.

Let ``C`` be the complete mathematical coefficient relation of the configured
basis and let ``G`` be its declared virtual coordinate graph.  Production
analysis may stream slabs and reduce selection statistics without ever
materializing all of ``C`` or ``G``.  A sampled on-policy rejection functional
produces the compact relation ``R = pi(C)``.  The model autoencodes ``R``:

```text
M             = metadata_img(G) ++ metadata_sparsity(field(C), graph(R))
(M_hat, R_hat) = AE(M, R)
C_hat(lambda)  = R_hat(lambda) when lambda is recovered as present
                 0             otherwise
```

The model is trained to recover the selected coefficient document ``R`` and
its metadata.  It is not silently assigned a generative inpainting task for
coefficients that policy ``pi`` deliberately removed.  Full-reference
evaluation scatters the recovered selected document back into ``G`` and
compares ``C_hat`` with ``C``.  It therefore decomposes error into:

```text
autoencoding error = error on coordinates retained by pi
rejection error    = reference energy on coordinates rejected by pi
support error      = omitted or invented coordinates when graph(R) is decoded
total error        = all three terms on the union coordinate relation
```

This distinction is mandatory in every report.  An all-drop input measures
only the rejection control and says nothing about trained autoencoding.  It is
not an evaluator mode.  A future model trained to infer omitted coefficients
would be a separately named generative ablation with a different loss, not an
implicit interpretation of this task.

### Standard coefficient embedding and unembedding

The baseline coefficient boundary is an ordinary pair of learned dense affine
maps.  It is not a channel binder, an orientation packer, a basis classifier,
or a coordinate-conditioned network.

For one atomic basis coordinate ``lambda``, let ``m_lambda <= H`` be the
metadata-declared number of live real scalars and let

```text
x_lambda = [coefficient scalar 0, ..., coefficient scalar m_lambda - 1]
```

For a complex C-channel chirplet coefficient, this scalar order is simply
``[Re(c_0), Im(c_0), ..., Re(c_C-1), Im(c_C-1)]``.  A real-valued basis uses
one real scalar per channel.  Runtime channel count therefore changes
``m_lambda``; it does not change a parameter shape or create context tokens.
Let ``pad_H`` append zeros to H and let ``prefix_m`` retain the first m
components.  The sole baseline equations are

```text
x_bar_lambda = pad_H(normalize_document(x_lambda))
e_lambda     = W_in x_bar_lambda + b_in

h_lambda     = shared_decoder_state_at(lambda)
y_bar_lambda = W_out h_lambda + b_out
x_hat_lambda = denormalize_document(prefix_m_lambda(y_bar_lambda))
```

where ``W_in, W_out`` are H by H and ``b_in, b_out`` are H.  Both maps are
trained jointly.  They are independent ordinary autoencoder projections;
forcing a transpose, inverse, low-rank factorization, per-basis bank, or other
weight tying is a named ablation rather than baseline behavior.  EDM-style
document normalization is an explicit exterior normalization relation whose
scale is recovered from metadata and inverted after unembedding.  It is not a
reason to change the affine maps.

The corresponding autoembedding operation, before any transformer training,
is exactly

```text
x_tilde_lambda = prefix_m_lambda(
    W_out (W_in pad_H(x_lambda) + b_in) + b_out)
```

scored on every live scalar and on independently sampled coefficient
documents.  The autoembedding entry point must instantiate and optimize the
same production ``basis_row_embedding`` and ``basis_row_unembedding`` modules
later used by the SiT.  It may not instantiate a smaller proxy model, copy the
weights into a different module after training, or use source-local
embedding/unembedding code.

Coefficient coordinates do not enter either affine map.  Morton order,
chirplet time/frequency/rate order, and any other canonical basis order are
the literal row order described by metadata and reflected in sequence
positions.  The decoder obtains its output coordinates and ``m_lambda`` from
recovered metadata, never from a target-side packet.  Its unembedding only
recovers the value at each recovered coordinate.

Physically, both maps lower to batched dense GEMMs over the device logical row
count.  A high-water tail is not multiplied and a valid-scalar tail is not
scored.  The configured backend must be the fastest measured hardware-native
implementation of these equations.  A backend may fuse or tile the GEMM, but
it may not change the algebra.  This is the standard reference against which
any non-dense projection is an explicitly named, matched ablation.

### What metadata means

Metadata is only the compact, learned, in-context information required to
interpret the following coefficient span.  It may contain independently
tokenized descriptions such as:

- ``metadata_img``: resolution, aspect ratio, domain geometry, document and
  span extent, basis sampling lattice, normalization and boundary law, and the
  canonical ordering graph;
- ``metadata_sparsity``: compact learned RVQ tokens for (a) the epsilon-ZTC
  field or its basis-independent coarse-to-fine equivalent and (b) the
  realized graph of which coefficient nodes survived the sampled rejection
  policy; and
- temporal or cross-span geometry when it is necessary to interpret the
  coefficient coordinates: sample rate, duration, clocks, and alignment.

These are all metadata-header tokens.  They do not create additional syntax.
Each token occupies one honest sequence position at the same H rank as the
model latents.  Metadata is not a literal list of every coefficient address;
its retained rate must be measured and must amortize over the domain decisions
it resolves.

For one span the concrete prefix order is

```text
[metadata_img RVQ tokens]
[intrinsic metadata_sparsity field RVQ tokens]
[realized rejection-graph RVQ tokens]
[ordinary coefficient embeddings]
```

The sub-prefix extents are encoded in the first geometry/header extent; they
do not introduce tags or a third sequence tier.  Evidence reports resolved
geometry/graph decisions per token, with the intended regime measured in
thousands of resolved decisions per metadata token rather than one descriptor
row per address.

The first recovered header extent may delimit the remaining metadata systems
and coefficient span.  Reading explicit extents is parsing, not type
inference.  A header value may not select a projection, unprojection,
transform, metric, model branch, or table class.

### Exact geometry/order metadata codec

``metadata_img`` is the existing name for domain geometry metadata; it is not
restricted to rasters.  For audio, its integer descriptor contains at least

```text
sample_count, sample_rate, runtime_channel_count,
configured_scale_count, reduced_duration_ratio,
normalization_log_scale_fixed_point,
coefficient_row_count
```

For an image the corresponding descriptor contains height, width, runtime
channel count, reduced aspect-ratio numerator/denominator, normalization, and
the same sequence extents.  The configured basis supplies the axis names,
window/lattice law, and Morton bit-interleave schedule.  It is not encoded as
a basis tag.  Given the decoded extents, construction of ``G`` is a
deterministic integer functional.

Let ``d`` be this small fixed-width integer descriptor after the
configuration-declared fixed-point conversions.  Its learned codec is the
ordinary integer residual VQ:

```text
r_0 = d
k_s = argmin_k ||W_metric (r_(s-1) - Q_s[k])||^2
r_s = r_(s-1) - round(Q_s[k_s])
```

The selected code ``(s,k_s)`` is one H-rank learned token ``T_s[k_s]``.  The
remaining integer residual is emitted in the configured signed radix and each
radix digit is also one H-rank token.  Exact residual digits are required here
for the fields whose error would change row ordering, tensor extent, or live
scalar width.  This O(axis-count) exact geometry residual is not the forbidden
O(coefficient-count) support/address escape hatch.

Decoding sums the selected rounded code vectors and radix residual exactly,
then derives aspect ratio, per-scale chirplet extents, Morton path widths,
document graph ``G``, coefficient row count, and valid scalar counts by integer
functionals.  A fixed-width exact-radix framing prefix, located by the exterior
document offset, contains the geometry-RVQ, intrinsic-sparsity-RVQ, and
realized-graph-RVQ token counts.  Its physical width is fixed by the model's
maximum context capacity, not by a data type, and it never contains a modality
or basis selector.  The decoder therefore performs, in order:

```text
decode exact geometry/order descriptor
-> construct G and all coefficient coordinates
-> decode intrinsic sparsity field on G
-> decode realized rejection graph on G
-> enumerate recovered coefficient rows
-> unembed their H-rank values
```

The same production geometry RVQ, token embedding, radix residual lowering,
and integer graph construction are used by autoembedding, training, and
evaluation.  No source-local metadata encoder or target-side decoder geometry
packet remains.

### What remains outside the sequence

The following authorities remain outside the learned token sequence because
they are agreed operations or physical execution details, not hidden facts
about the represented signal:

- source sampling and augmentation parameters that are not part of the task
  representation;
- the configuration-selected basis analysis and synthesis functionals;
- the basis-native task and rate metric functionals;
- physical capacities, pointers, storage strides, arrival slots, and device
  logical counts;
- ordinary causal succession, masks, RoPE/NoPE, and exact boundary
  scatter/gather; and
- terminal selected artifact rendering.

If changing an exterior value changes the mathematical interpretation of a
coefficient span, the required disambiguating value must instead be represented
by the span metadata or fixed by the declared codec.  It may not be supplied as
a secret decoder operand.

## Chirplets are coefficients, not programs

A chirplet is a localized basis or frame atom.  A typical coordinate is

```text
lambda = (duration/scale, time location, frequency, chirp rate)
```

and the represented datum is the coefficient ``c_lambda`` with respect to the
analysis atom or dual-frame atom.  Chirp rate is a coordinate like wavelet
scale or orientation.  It does not establish a ``chirp program``, temporal
model class, source interpreter, or special decoder.

### Exact discrete audio chirplet frame

For channel ``c`` let ``x_c[n]`` be an N-sample document at sample rate
``F_s``, extended by zero outside ``0 <= n < N``.  The default model/basis
configuration declares scale index ``j``, window length ``L_j`` in samples,
hop ``h_j``, a real window ``w_j[q]``, and a finite chirp-rate lattice
``kappa_j,r`` in hertz per second.  Time origins are ``tau_j,p = p h_j`` and
the full orthonormal DFT frequency lattice is
``f_j,k = signed(k) F_s/L_j`` for ``0 <= k < L_j``.  For
``u = (n - tau_j,p - (L_j-1)/2)/F_s``, the atom is

```text
psi_j,p,k,r[n] =
    w_j[n - tau_j,p] / sqrt(L_j)
    * exp(2 pi i (f_j,k u + 1/2 kappa_j,r u^2))
```

and analysis is the ordinary inner product

```text
c_j,p,k,r,c = sum_n x_c[n] conjugate(psi_j,p,k,r[n]).
```

Complex phase lives in ``c``; it is not another coordinate or a metadata
field.  Every configured ``(j,p,k,r)`` atom is analyzed.  There is no
best-rate selection before coefficient publication.

Because each ``(j,p,r)`` block contains the complete orthonormal DFT lattice,
chirp modulation is unitary and the frame operator is diagonal.  Define

```text
d[n] = sum_(j,p,r) |w_j[n - tau_j,p]|^2
```

with the default basis configuration choosing windows/hops for which ``d[n]``
is positive on every live document sample.  The declared canonical dual is

```text
psi_tilde_j,p,k,r[n] = psi_j,p,k,r[n] / d[n]
```

and synthesis is

```text
x_hat_c[n] = Re(sum_(j,p,k,r) c_hat_j,p,k,r,c
                                psi_tilde_j,p,k,r[n]).
```

With complete coefficients this is exact up to floating-point arithmetic.
With a rejected or missing coordinate, its coefficient is zero and the same
dual is used; no policy-specific inverse is introduced.  Final-block zero
extension and the original sample count are the sole boundary law.  Window,
hop, duration, frequency, chirp-rate, normalization, and dual definitions live
in the default model/basis configuration, never in an audio source.

The accelerator lowering is batched window multiplication, chirp modulation,
and FFT over flat ragged clip/block relations, followed by graph reductions
and compact coefficient publication.  It may stream scale/rate slabs through
one reusable device workspace; it may not materialize a Python object per
block or stack same-shaped audio documents.  Synthesis is the matching batched
inverse FFT, inverse chirp modulation, dual-window multiply, and flat
overlap-add.  These are performance lowerings of the equations above, not
alternate transforms.

### Coarse-to-fine chirplet graph

Valid atomic addresses form the integer relation ``(j,p,k,r)`` with
scale-dependent extents derived from N and the basis configuration.  Their
canonical serialization is the Morton order obtained by interleaving the
binary digits of scale ordinal, time ordinal, signed-frequency ordinal, and
chirp-rate ordinal.  Non-power-of-two or scale-invalid exterior cells do not
exist in the relation.  Deleting the final interleaved Morton bit gives the
unique parent and appending the next bit gives at most two children.  A leaf
names exactly one atomic coefficient coordinate ``(j,p,k,r)``.

This prefix tree, not the SiT layer/scale structure, is the chirplet
coarse-to-fine graph.  Duration scale is one ordinary Morton coordinate axis,
not a distinguished tree tier.  A policy may not obtain a rate point by
retaining or deleting whole configured scales alone.

For an edge ``parent -> child``, the exact epsilon-ZTC value is

```text
log_critical_epsilon(child) =
    log(max_(lambda in descendants(child))
        ||c_lambda||_2 / document_coefficient_rms).
```

At queried epsilon the child survives exactly when its critical value is at
least ``log(epsilon)``.  The realized rejection graph is the ancestor closure
of surviving leaves after the epsilon and child-logit-tail rules are applied.
The child estimator predicts the survival logit for the next Morton-prefix
bit.  This supplies the previously missing basis-independent meaning of
``child node``, ``tail``, and ``fine to coarse`` for audio.

The first corrected chirplet task is audio.  It has no color pair, board,
shear, visual pose, or ``active level`` parameter.  Those notions came from a
copied visual generator and have no place in the definition, configuration,
metadata, metric, or evidence for an audio chirplet coefficient type.  A
chirplet transform is allowed to have a declared bank of time extents,
frequencies, and chirp rates because those are the coordinates of its frame.
It is not allowed to choose one source-wide chirp period or one enabled level
and then call that point sample the chirplet basis.

The current audio lowering must therefore change as follows:

1. Replace the coefficient address ``(block, frequency)`` plus a separate
   per-block chirp-rate row with the literal chirplet coordinate.  Analysis is
   performed over the configured time/scale, frequency, and chirp-rate
   lattice; it does not first pick one winning rate and hide that choice in
   metadata.
2. Derive final-block validity from declared sample count and block geometry;
   do not serialize it as a tagged executable block row.
3. Delete route rows that enumerate retained frequencies as metadata.  They
   currently make metadata scale approximately with coefficient support and
   fail the metadata-rent requirement.
4. Represent an actually needed sparse-support description through the
   ``metadata_sparsity`` code system.  The implementation must measure its
   sequence length and recovered support relation; it may not fall back to a
   literal address list hidden behind RVQ descriptor rows.
5. Make synthesis consume the recovered basis metadata plus recovered
   chirplet coefficients.  It must not reconstruct a waveform from source
   generator parameters in place of the coefficient document.
6. Keep complex values, channels, and any frame redundancy in the coefficient
   value/support relation.  They are not new token classes or model branches.

### One correct audio dataset module

The remedy for copied and inlined sources is concrete, not preventative
metaprogramming.  Delete the current synthetic checkerboard/spinner chirplet
sources, copied source-local autoencoders, and their configs and artifacts.
Replace them with one audio dataset module that is the inductive example for
future source work.

That module uses the existing standardized data/configuration boundary and
does exactly the following:

1. Load a configured media manifest.  The initial corpus may use audio tracks
   from the configured local media pool, including the previously identified
   ``dox/dl`` material, but no path or title is hard-coded in source.
2. Uniformly sample media identity and legal clip start over the entire pool,
   then sample a configured duration from 2, 8, and 16 seconds.  Duration,
   sample rate, channel count, and clip extent are retained as ordinary source
   and metadata relations.  Sample identity is never decoded into an
   augmentation choice.
3. Apply the one model/configuration-owned chirplet analysis over its complete
   declared coordinate lattice and emit only metadata headers plus ragged
   coefficient rows.  Source code does not choose a transform family, fixed
   period, winning chirp rate, or enabled level.
4. Use the one shared coefficient preparation, embedding, autoencoder,
   unembedding, task relation, and artifact path.  The dataset module samples
   data; it does not implement any of those operations again.
5. Make future source axes local changes to this dataset configuration and
   sampler.  No shared model, trainer, batching, or evaluator edit is needed
   to add a new duration distribution, corpus, channel population, or sampling
   relation.

This module is the positive implementation example.  There is no framework
that can prevent later duplication.  Later code is reviewed against this
example, and copied/inlined alternatives are deleted when found.

The configuration authorities are deliberately boring and disjoint:

| Authority | May choose | May not choose |
|---|---|---|
| audio dataset config | media manifest, uniform sampling seed, 2/8/16-second duration distribution, resampling/channel preparation | chirplet lattice, winning chirp rate, support policy, model path, metric |
| default model/basis config | chirplet time/scale, frequency and chirp-rate lattice, boundary law, analysis dual/synthesis dual | corpus identity, clip schedule, fixed source-wide transform point |
| training task distribution | epsilon and child-tail sampling distributions and their composition | a new row type, transform, decoder, or evaluator |
| metadata codec config | codebooks, stage/rate distribution, full-H token embedding | literal address escape hatch or source parameters |
| shared task relation | metric columns, coordinate interpretation, retained populations and artifacts | source-specific metric definitions or optional policy coverage |

## Authority table for the migration

| Existing concept | Correct authority | Required disposition |
|---|---|---|
| source-generation recipe | selected source only | remove from model packets and reconstruction |
| basis atom family and dual | configured basis boundary; metadata only if document-variable | rename ``basis_program`` records and keep them outside the sequence |
| geometry and canonical ordering | ``metadata_img`` header tokens | retain as learned, full-H, charged tokens |
| represented/omitted support | ``metadata_sparsity`` header tokens | retain only as a compact measured description |
| coefficient coordinate and value | basis coefficient span | make chirp rate, orientation, frequency, scale, and time ordinary coordinates |
| rate/dropout/selection policy | training task distribution | remove from inferred model and evaluator branches |
| task and rate relation | configured evaluator functional | apply to every loss-bearing/evaluated policy output |
| rent | reported metadata/domain rate relation | delete every use as serialization or scheduling authority |
| device capacity and offsets | execution workspace | keep nonsemantic and never expose as task selection |

## Documentation disposition

The documentation revision happens before code execution so that later source
work has one unambiguous authority.  Deletion means deletion from the active
tree; version control already preserves the rejected writing.

### Delete and replace

- ``docs/refinement-poset-codec-schema.md``: delete.  It makes rent an
  inter-modality serializer, introduces modality signature tables, and treats
  gauges/program rows as a third sequence tier.  Independently valid facts
  about refinement coordinates may be re-derived under the literal span law;
  this document is not their authority.
- ``docs/causal-span-frame-grammar.md``: replace with a literal
  metadata-header/coefficient-span grammar containing no program member.
- ``docs/chirplet-basis-integration-program.sml``: replace with
  ``docs/literal-metadata-coefficient-sequence.sml`` implementing the formal
  object above.  Delete ``basis_program``, ``field_program_tokens``, and every
  program-count field.
- ``docs/sparse-temporal-autoencoder-definition.md``: delete.  Its root/delta
  program and coefficient-query grammar is a separately invented temporal
  model contract.
- ``docs/unsupervised-sparse-delta-flow-decoder.md``: delete.  Its transmitted
  delta programs, query rows, and short-program-to-many-output decoder are not
  the coefficient autoencoder specified by the user.
- ``docs/causal-epsilon-ztc-image-path-proposal.md``: delete.  It introduces
  unquantized latent programs and query carriers as an alternate decoder task.
- ``docs/universal-decoder-and-latent-program-rate.md``: delete.  A universal
  short-program decoder is not a requirement of coefficient autoencoding.
- ``docs/context-to-morton-translation.md``: delete.  It explicitly endorses
  additive radix address embeddings, absence as a free side channel, arbitrary
  interleaving, and address-conditioned unembedding.

### Rewrite in place

- ``AGENTS.md`` and ``README.md``: replace every ``program`` sequence with
  ``[metadata][basis coefficients]``; remove ``source program`` and
  ``configured basis program`` as model-facing categories; link the new SML
  specification and this integration plan.
- ``docs/chirplet-basis-integration-rewrite.md``: rewrite around ordinary
  chirplet coordinates and coefficients.  Delete source-program/basis-program
  composition, program-span counts, program-token rates, and any implication
  that recovered generator parameters substitute for coefficient recovery.
- ``docs/representation-ontology-and-metric-authority.md``: replace
  source/gauge-program rate and error with basis-metadata rate/recovery where
  interpretation requires it; retain chirplet support, coefficient-value, and
  rate as the primary task relations.
- ``docs/continuous-epsilon-ztc-field.md``: call the learned object
  ``metadata_sparsity`` or ``support metadata``.  Remove program interpreters,
  transmitted RNG exceptions, and the distinguished public-route decoder.
- ``docs/boring-object-vs-recruited-strategies.md``: correct its pseudocode and
  prose so RVQ support metadata is data in the header, not a field program.
- ``docs/sparse-codec-training-transaction.md``,
  ``docs/sparse-ae-semantic-tire-kicking.md``, and
  ``docs/sit-variable-depth-scale-statistics-paper-audit.md``: replace field
  program terminology and remove any program-prefix or program-rate task.
- ``docs/temporal-coefficient-path-codec.md`` and
  ``docs/temporal-compression-reference-strategies.md``: distinguish
  source-generator description length used as an evaluator control from
  transmitted basis metadata.  Delete any proposal to decode coefficients
  from a source generator instead of from basis coefficients.
- ``docs/coefficient-data-boundary.md``: rename source-program storage to
  source preparation storage and make clear that nothing crosses the model
  boundary except metadata tokens and coefficient spans.
- ``docs/direct-sparse-haar-producer-refactor.md``,
  ``docs/open-source-sparse-codec-source-audit-20260821.md``, and
  ``docs/implementation-supersession-equivalence-tickets.md``: remove decoded
  source-program ABI requirements and any compatibility ticket preserving
  them.

### Delete or rewrite historical evidence that depends on the forbidden path

The following are not allowed to remain as active evidence with a warning
paragraph.  If their measurements require program interpreters, public-route
special cases, literal support rows presented as compact metadata, or
source-parameter reconstruction, delete them.  Retain only independently
meaningful raw relations after rewriting their semantics:

- ``docs/rvq-field-design-audit-20260821.md``;
- ``docs/rvq-overfit-intervention-receipt-20260821.md``;
- ``docs/edm-cout-dragon-10min-receipt-20260820.md``;
- ``docs/logu-edm-cout-graphless-receipt-20260821.md``;
- ``reports/bricks_counterexample_campaign.md``; and
- ``reports/audio_chirplet_autoembedding_20260824.md``.

The former audio-autoembedding configuration and active receipt were removed
with the alternate fixed/open SiT callers.  Any ignored local run or figure
directory with that name is non-evidence and must not be migrated into the
current figures mapping.  Only complete task-basis autoencoder checkpoints and
their initial/middle/final evaluations can become active evidence.

### Semantic documentation sweep

After the named files are handled, inspect every remaining Markdown, SML, and
README occurrence of:

```text
basis program          source program         field program
route program          chirp program          gauge program
program rows           program prefix         program span
interleave by rent     modality signature     table class
decoded source         public route           query carrier
```

Occurrences describing actual compiler programs or source code may remain only
when they explicitly do not name the learned signal representation.  This is a
semantic review, not a blind word substitution.  Any document implying
model-side type inference, a modality-specific projection, a separate temporal
decoder, generator-parameter reconstruction, or metadata/value interleaving is
deleted or corrected even if it does not contain one of the search phrases.

## Source and model migration

### 1. Remove the invented packet/type tier

- Delete ``PackedBasisProgramRows`` from ``src/data/basis_rows.py``.
- Replace ``program_rows`` in ``PackedAudioChirpletDocuments`` with the
  coefficient coordinates and genuinely required metadata-header relation.
- Delete ``DecodedAudioChirpletProgram`` and the 5100/5200/5300 tagged program
  constants.
- Rename packet fields from generic ``metadata_rvq_values`` only when needed
  to distinguish the actual metadata systems; do not add source or modality
  tags.
- Make all span boundaries derive from explicit document/header counts and
  offsets.  Delete tag scans and presence calculations.
- Remove target-owned ``addresses`` and ``valid_counts`` from the decoder
  packet.  Recovered geometry and sparsity metadata enumerate the decoder's
  coefficient coordinates and live scalar widths before unembedding.
- Rename ``tokenize_program`` and ``decode_program`` to the metadata relations
  they actually encode and decode.  No program-named compatibility method
  remains.

There is no adapter from the deleted products.  Every caller is changed or
removed in the same committed tranche.

### 2. Correct audio chirplet coordinates

- Fold per-block chirp-rate selection into each coefficient's declared
  coordinate or into a compact basis-lattice header when mathematically
  document-global.
- Keep one row per atomic chirplet coefficient.  Do not pack unrelated
  frequencies, chirp rates, channels, or time blocks into a wider semantic
  row.
- Remove ``src/data/audio_chirplet_program.py``.  Split any surviving pure
  geometry/header lowering into a metadata module named for the represented
  relation, not for a program.
- Remove the adaptive one-best-rate-per-block analysis from
  ``src/data/audio_chirplet_analysis.py``.  The configured chirplet lattice is
  analyzed literally, and chirp-rate ordinal is part of every coefficient
  address.
- Remove the magnitude-row policies in ``src/data/audio_chirplet_policy.py``.
  They are replaced by the shared epsilon-field and child-logit-tail policy
  family below; audio does not invent its own rate semantics.
- Rewrite ``audio_chirplet_documents_from_decoded_metadata`` as ordinary
  coefficient-document construction from recovered metadata and recovered
  coefficient rows.  It must not recover source generator state.
- Rewrite synthesis to use the configured inverse chirplet transform over the
  reconstructed coefficient relation.

### 3. Replace literal route enumeration with compact support metadata

The present ``_route_rows`` serializes retained frequencies into descriptor
rows.  It is neither compact nor a learned graph-shape description.  Replace
it with one ``metadata_sparsity`` system shared by every basis whose support
has a declared coarse-to-fine graph.

There are two learned graph values, not a new sequence grammar:

1. **Intrinsic sparsity field.**  For epsilon-ZTC this is the continuous
   per-edge critical-epsilon/survival field over the basis refinement graph.
   For another basis it is the equivalent field over that basis's declared
   coarse-to-fine ordering.  It says how support changes as a rejection
   threshold changes.
2. **Realized rejection graph.**  This is the retained/rejected outcome of the
   policy actually sampled for this document.  It records the graph that was
   presented, including the closure relations needed to interpret its
   coefficient order.  It is as RVQ-embeddable as the epsilon-ZTC field and is
   not a literal address list.

Let ``G=(V,E)`` be the basis graph recovered from ``metadata_img`` and let
``g(v)`` be either graph value above in canonical coarse-to-fine order.  The
learned metadata codec is a document-level residual field quantizer:

```text
r_0(v) = g(v)
k_s    = argmin_k sum_{v in V} w(v) ||r_(s-1)(v) - q_s,k(v ; G)||^2
r_s(v) = r_(s-1)(v) - q_s,k_s(v ; G)

g_hat(v) = g_base(v ; G) + sum_s q_s,k_s(v ; G)
```

The baseline weight is uniform per live graph node within each document,
``w(v)=1/|V|``.  A depth-, scale-, or source-weighted field fit is a named
ablation rather than an unreported change to graph meaning.

Each learned atom ``q_s,k`` is the same graph-coordinate-conditioned field
functional for every basis span; ``G`` is an explicit operand recovered from
the preceding geometry/order metadata, not a tag used to select Python or
model code.  Concretely, decoded graph extents determine a canonical path
coordinate for each ``v``.  One shared graph-position map forms

```text
phi_G(v)     = GELU(sum_(axis,digit) E_axis,digit[path_digit(v)])
q_s,k(v ; G) = A_s,k phi_G(v) + b_s,k
```

where each digit embedding and ``phi_G(v)`` is H-rank, ``A_s,k`` maps H to the
fixed graph-feature width, and no term is added to a coefficient embedding.
The nonlinearity is required: omitting it collapses every sum of residual
stages into one affine threshold over path digits and cannot represent a
general retained subtree.  This is the learned field unembedding used by both
graph values.  Greedy residual selection in the equations above is the learned
encoding algorithm.  Each selected
``(stage s, code k_s)`` occupies exactly one full-H metadata token
``T_s[k_s]`` through an ordinary learned token embedding.  An active RVQ prefix
therefore gives a variable number of honest context positions.  The decoder
uses the same selected atom IDs and declared graph to reconstruct ``g_hat``;
thresholded realized-graph logits followed by the declared closure operation
enumerate coefficient rows.

The intrinsic field and realized graph may use separate codebooks because
their statistics differ, but both token sequences remain members of the one
metadata header and both use the algebra above.  The first header extent
delimits their token prefixes.  There is no per-node token, coefficient
address token, exact-residual row escape hatch, or modality-specific graph
decoder in the baseline.

Training jointly measures graph reconstruction and RVQ fit, and applies token
prefix dropout over the real metadata token sequence.  Evidence retains exact
support error, omitted and invented coordinates, metadata token/count-code
mean and variance, graph-value error by RVQ prefix, and resolved graph
decisions per token.  This stage is incomplete unless metadata length is
materially sublinear in the described virtual support.  Packing several
literal frequencies into one wide descriptor row is not compression and is
not an accepted intermediate.

### 4. Preserve one shared neural boundary

- Keep coefficient values H-rank before the learned model.
- Use the same production embedding, encoder, decoder, and unembedding for
  every basis and modality.
- Metadata code systems may have their own ordinary token embeddings because
  their statistics differ, but every emitted token is H-rank and enters the
  same literal causal sequence.
- Delete model branches selected by tags, decoded values, tensor widths,
  channel counts, orientation counts, or modality identifiers.
- Delete source-local or tool-local projections, recurrent channel binders,
  orientation-in-brick packing, fake autoembedders, and alternate public
  decoders rather than retaining disabled compatibility laws.

### 5. Make policy and metric application orthogonal to representation

#### Required non-scale policy family

The baseline policy family already has two authorized continuous rejection
coordinates.  Neither is a complete-scale count:

1. **Epsilon-field sweep.**  Sample log-epsilon from the configured broad
   distribution (the already requested log-normal family, with its range
   explicit in configuration) and evaluate the estimator's epsilon-ZTC
   critical values at that epsilon.  As epsilon rises, reject eligible
   coefficient blocks from fine to coarse while preserving the declared
   ancestor/closure law.  The distribution, not a source-wide fixed epsilon or
   inherited low ceiling, is part of training and is reported explicitly.
2. **Child-logit tail.**  Use the estimator's child-node survival logits to
   identify the low-mass tail of the current fine frontier.  Sample a tail
   mass/rate and reject the least-supported child blocks fine to coarse while
   preserving the same closure law.  Sibling-logit noncommitment is an
   independent sparsity coordinate, not an alias for epsilon or scale.

The two coordinates may be sampled independently or composed, producing a
two-dimensional family of retained coefficient graphs at continuously varying
rates.  Training samples this family per document.  Evaluation reports a grid
inside the trained distribution plus the trained full-support endpoint.  A
result is named by its actual epsilon, child-tail parameter, retained rows,
metadata tokens/code bits, and attention positions; it is never named merely
``A``, ``B``, ``public``, or ``complete scales``.

The sampled epsilon and child-tail values are compact members of the same
metadata header as the realized graph.  They are not hidden trainer state and
they do not replace that graph.  Retained row count, metadata-code rate, and
attention length are measured outcomes, not a global target-token
hyperparameter used to define the data.

The old distinguished ``public`` all-drop path is deleted.  It was a train/test
divergence, not a rate point.  ``A`` and ``B`` may remain internal estimator
locations, but they do not define task outputs or evaluator modes.  An output
outside the sampled training family is explicitly a control and cannot be
reported as autoencoder performance.

Every selected output is an ordinary coefficient document in the same
declared basis.  The realized rejection graph is encoded into
``metadata_sparsity``; the policy does not create a token type, coefficient
value, decoder branch, or secret support operand.

#### One invariant metric reduction

Metrics have the same status as losses: the task produces no loss-bearing or
evaluated output to which the configured metric relation is not applied.  The
refactor leaves one device functional and one statistical serializer.  The
current evaluator inventory has these dispositions:

| Current source | Disposition |
|---|---|
| Former CPU/NumPy image metric implementations | deleted; they have no task-basis caller or compatibility alias |
| ``src/data/device_image_relation.py``, ``src/data/device_geometry_relation.py``, and ``src/data/covariance_metrics.py`` | move the retained channel-histogram/covariance algebra into the one coefficient-coordinate device relation; delete image-only duplicates |
| ``src/data/audio_chirplet_relation.py``, ``src/data/audio_chirplet_task_relation.py``, and ``src/data/audio_waveform_relation.py`` | retain only audio coordinate lowering and optional secondary waveform interpretation; delete independent metric math |
| ``codec/coefficient_evaluation.py`` and ``codec/sparse_coefficient_evaluation.py`` | replace fixed/sparse duplicate reductions with callers of the same task relation |
| ``codec/task_basis_evaluation.py`` | sole statistical reduction, mean/variance retention, and policy-coverage owner; the former terminal codec evaluator is deleted |
| Former continuous/sparse checkpoint evaluators | delete them and their experiment/CLI callers; ``codec/sit_task_basis_checkpoint_evaluation.py`` is the sole checkpoint evaluator |
| ``codec/device_metrics.py``, ``codec/device_evaluation_arrival.py``, and the audio artifact publisher/renderer | keep as metric-free device-arrival and selected-artifact terminals |

The surviving semantic owner is the shared task relation in
``src/data/task_metric_relation.py`` plus the consolidated terminal reduction;
``TaskBasisMetricProgram`` is renamed to a metric functional because it is not
represented data.  A repository-wide call-site sweep is part of the same
commit so an old evaluator cannot continue computing a differently defined
column behind another entry point.

At minimum, the one reduction publishes for every sample, metadata instance,
policy point, rate, and training step:

- channel-histogram KL divergence, retaining the per-channel population;
- covariance of the coefficient error over the declared basis-coordinate
  axes (spatial covariance for spatial bases and the same coordinate-covariance
  functional over time/frequency/chirp-rate axes for audio); and
- a selected false-color, explicitly magnified rendering of
  ``target - reconstruction`` in the declared coefficient-coordinate layout.

Their meanings are fixed algebraically.  Histogram bins are declared once in
normalized coefficient units and reused for every output.  For real
coefficients the histogram relation retains one distribution per signal
channel; for complex coefficients it retains real and imaginary component
distributions for every runtime channel.  With common smoothed target and
reconstruction histograms ``p`` and ``q``, the reported column is
``sum_i p_i log(p_i/q_i)`` for every retained channel/component before any
aggregate.

For error values ``e_lambda = c_hat_lambda - c_lambda`` on the union support,
let ``u_lambda`` be the metadata-normalized basis-coordinate vector and let
``w_lambda = ||e_lambda||^2 / sum_mu ||e_mu||^2``.  The coordinate covariance
of error is

```text
mu_error    = sum_lambda w_lambda u_lambda
Sigma_error = sum_lambda w_lambda
              (u_lambda - mu_error) (u_lambda - mu_error)^T
```

The same reduction applies to spatial axes or audio
duration/time/frequency/chirp-rate axes.  The false-color artifact renders the
signed coefficient difference after an explicitly reported gain and clipping
range on this same coordinate layout.  For audio, each selected scale and
chirp-rate plane has time on the horizontal axis and signed frequency on the
vertical axis; planes are placed in a fixed scale-by-rate atlas.  Long clips
use fixed-duration time windows as ordered MP4 frames, while the same
per-window coefficient MSE and channel-histogram KL values are plotted against
time.  Target and reconstructed WAV files are secondary artifacts beside this
coefficient-space evidence.  No renderer silently substitutes synthesized
waveform error for the coefficient relation.

These do not replace basis-native support, coefficient-value, metadata-token,
or attention-row rate error; they are mandatory columns/artifacts alongside
them.  The false-color view is a visualization of the already measured
coefficient error, not evidence from a privileged raster or waveform
ontology.  Audio waveform playback, image synthesis, and video synthesis are
secondary bounded interpretations of the same reconstructed coefficient
document.

The reducer retains population rows before calculating mean and variance.
Checkpoint evaluation applies it at initial, intermediate, and final training
steps, plots every metric against training time and retained rate, and attaches
representative autoencoding artifacts selected from materially different
parts of the metric distribution.  This produces the target needed for
training-loss/performance hill climbing without dumping every document into
the figures directory.

#### Exact basis-native loss and error decomposition

All coefficient relations are zero-extended onto the complete configured
coordinate graph ``G``.  Let ``m_lambda`` be the recovered live real-scalar
width and define, per document,

```text
coefficient_mse(A, B) =
    sum_(lambda in G) ||A(lambda) - B(lambda)||_2^2
    / sum_(lambda in G) m_lambda.
```

For complex chirplets, the norm is over real and imaginary components for all
runtime channels.  This is coefficient MSE.  It is not waveform, raster, or
``image`` MSE.  Training uses EDM-normalized coefficient values for numerical
conditioning; evaluation retains both normalized MSE and physical-unit
coefficient MSE after the metadata-recovered inverse normalization.

For reference ``C``, sampled selected document ``R``, and reconstructed
selected document ``R_hat``, every policy report contains

```text
policy_rejection_mse = coefficient_mse(C, R)
autoencoding_mse     = coefficient_mse(R, R_hat)
total_output_mse     = coefficient_mse(C, R_hat)
```

These three numbers are not conflated or assumed to add without a cross term.
Their exact relation is retained:

```text
||C - R_hat||^2 = ||C - R||^2 + ||R - R_hat||^2
                   + 2 <C - R, R - R_hat>.
```

The cross term is reported so accidental cancellation cannot make a poor
selector or autoencoder look good.  The relation also retains coefficient
absolute error, maximum error, per-channel/component MSE, complex magnitude
error, and magnitude-weighted circular phase error; phase rows with zero
reference magnitude remain undefined rather than being assigned an angle.

Support supervision is evaluated on the bounded child relation of visited
parents.  If ``s_e`` is the realized keep bit for one candidate edge and
``l_hat_e`` its recovered logit, then

```text
L_support = mean_e binary_cross_entropy_with_logits(l_hat_e, s_e).
```

Reports retain false-positive and false-negative edge counts, leaf-coordinate
precision/recall, and omitted/invented coordinates before reduction.  They do
not enumerate the unused coefficient-capacity tail or the complete unvisited
address space.

The training objective is

```text
L = alpha_value   * coefficient_mse(R, R_hat)
  + alpha_support * L_support
  + alpha_field   * mean_(v in V)
                    ||g_hat_intrinsic(v) - g_intrinsic(v)||^2
  + alpha_rvq     * (geometry_rvq_fit + sparsity_rvq_fit)
```

Each component is first reduced to a per-document mean in the normalized units
defined above.  The reference configuration sets every ``alpha`` to ``1.0``;
every key is required in the default model configuration, with no Python
fallback or source-specific replacement loss.  A different weighting is a
named training-objective ablation.  The same unreduced relations feed training
telemetry and checkpoint evaluation for every sampled epsilon/tail policy.
Channel-histogram KL, error-coordinate covariance, and false-color difference
artifacts are mandatory evaluation relations but do not silently replace the
coefficient objective above.

### 6. Obsolete implementation families removed

The former sparse/public/source-program architecture has been deleted rather
than confined behind compatibility adapters.  Its source modules, neural
modules, losses, launch configurations, tools, reports, tracked receipts, and
ignored run/figure trees are no longer repository inputs.  The surviving
model boundary contains only literal metadata, intrinsic-sparsity metadata,
realized-graph metadata, and ordinary basis coefficient rows.

The deletion also removes alternate model package exports and execution-recipe
branches.  A source-preparation implementation may still use an ordinary
compiler internally, but no generated instruction stream, source tag, public
route, basis classifier, or inferred modality may cross into the model packet,
task identity, reconstruction authority, or evaluator selection.

## Commit and execution order

1. **Authority correction commit.**  Add this plan, replace the SML authority,
   correct ``AGENTS.md``/``README.md``, and delete the countermanding design
   documents.  No source execution.
2. **Rejected evidence removal commit.**  Delete active reports, configs,
   figures, and run artifacts whose meaning depends on the forbidden
   representation.  The previously committed implementation remains the
   historical record.
3. **Tensor ABI commit.**  Remove program rows/tags/types and lower only
   metadata headers plus coefficient rows.  Delete all obsolete callers in
   the same commit; do not add compatibility branches.
4. **Standard projection commit.**  Implement the plain H-to-H affine
   embedding/unembedding equations above in the shared production modules,
   remove binders and alternate projection families, and make autoembedding
   optimize those exact modules.
5. **Audio dataset and chirplet-coordinate commit.**  Delete the copied
   visual/synthetic cases, install the uniformly sampled 2/8/16-second media
   module, analyze the complete configured chirplet lattice, and make
   analysis/synthesis operate on ordinary chirplet coefficient documents.
6. **Compact metadata and policy commit.**  Implement learned
   ``metadata_img`` plus intrinsic-field and realized-rejection-graph
   ``metadata_sparsity`` RVQ tokens.  Replace literal support enumeration and
   scale-only policies with the epsilon-field and child-logit-tail family.
7. **Shared evaluator commit.**  Route every basis through the same production
   encoder/decoder and every trained policy output through the one mandatory
   metric reduction and artifact publisher.
8. **Static audit commit if needed.**  Remove every remaining semantic
   occurrence discovered by the documentation and source sweep.  Do not add
   guards, tests, or compatibility shims.
9. Only after the entire non-ignored tree is committed, run the existing
   end-to-end autoembedding, training, and evaluation entry points on an
   accelerator workstation.

## Admission evidence for the corrected implementation

No pytest, unit test, runtime assert, or network guard is authorized.  The
end-to-end evidence must instead include:

- model-free complete-frame audio analysis/synthesis over independently
  sampled 2/8/16-second clips, reporting physical waveform error and
  coefficient round-trip error with population mean and variance;
- shared production autoembedding on independently sampled image and audio
  coefficient documents before transformer training;
- exact ``metadata_img`` geometry/order recovery plus intrinsic-field and
  realized-graph reconstruction/rate distributions, including mean and
  variance and resolved-domain-decisions-per-token;
- chirplet support, coefficient-value, retained-row, metadata-token, and
  attention-sequence relations for every
  trained epsilon/tail policy point at initial, middle, and final checkpoints;
- the explicit policy-rejection, selected-document autoencoding, cross-term,
  and total full-reference coefficient errors at every such point;
- the equivalent basis-native relations for Haar or any other basis used in
  the matched comparison;
- channel-histogram KL, basis-coordinate error covariance, and magnified
  false-color coefficient-error artifacts for every evaluated policy output;
- representative task-space failures selected from the retained metric
  distributions, plus bounded audio/video/image synthesis artifacts only as
  secondary interpretations;
- d(metric)/d(training time) trajectories with representative artifacts at
  materially different points along those curves; and
- matched wall-clock or FLOP comparisons before admitting any nonstandard
  architectural feature.

The implementation is not complete while any reported coefficient can be
interpreted only through a source generator, a program interpreter, a hidden
address side channel, an inferred modality branch, or a metric that was not
applied uniformly to every policy output.
