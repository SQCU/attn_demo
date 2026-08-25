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
type hidden = real vector
type coordinate = int vector

type coefficient =
  { coordinate : coordinate
  , value : hidden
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
  { embed : hidden -> hidden
  , unembed : hidden -> hidden
  , encode : hidden list -> hidden list
  , decode : hidden list -> hidden list
  }

fun lower_span model ({metadata, coefficients} : coefficient_span) =
  metadata @ List.map (fn {value, ...} => #embed model value) coefficients

fun lower_document model spans =
  List.concat (List.map (lower_span model) spans)
```

The production lowering may use flat device tensors, counted high-water
arenas, offsets, scans, and fused kernels.  Those physical types must implement
this reduction exactly.  They may not add a third semantic member, inspect
decoded integers to select a model path, or attach an uncharged addressing
feature to every coefficient embedding.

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
- ``metadata_sparsity``: a compact learned description of which coordinates
  of that declared basis are represented or omitted; and
- temporal or cross-span geometry when it is necessary to interpret the
  coefficient coordinates: sample rate, duration, clocks, and alignment.

These are all metadata-header tokens.  They do not create additional syntax.
Each token occupies one honest sequence position at the same H rank as the
model latents.  Metadata is not a literal list of every coefficient address;
its retained rate must be measured and must amortize over the domain decisions
it resolves.

The first recovered header extent may delimit the remaining metadata systems
and coefficient span.  Reading explicit extents is parsing, not type
inference.  A header value may not select a projection, unprojection,
transform, metric, model branch, or table class.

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
lambda = (time location, duration/scale, frequency, chirp rate, phase)
```

and the represented datum is the coefficient ``c_lambda`` with respect to the
analysis atom or dual-frame atom.  Chirp rate is a coordinate like wavelet
scale or orientation.  It does not establish a ``chirp program``, temporal
model class, source interpreter, or special decoder.

The current audio lowering must therefore change as follows:

1. Replace the coefficient address ``(block, frequency)`` plus a separate
   per-block chirp-rate row with the literal chirplet coordinate, including the
   chirp-rate index wherever the analyzed atom requires it.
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

The sampled generator for a synthetic chirp or checkerboard remains a data
source.  Its oscillator, colour, phase, shear, or motion parameters do not
become reconstruction metadata merely because the source knows them.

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

The current audio receipt and its ``runs/sit_audio_chirplet_autoembedding_10min``
and ``figures/training_evidence/sit_audio_chirplet_autoembedding_10min``
artifacts were produced with tagged block/route metadata and literal retained
frequency enumeration.  The executed implementation is already preserved in
version control.  The removal tranche must delete these active artifacts so
they cannot be mistaken for evidence about the corrected representation.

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
- Rewrite ``audio_chirplet_documents_from_decoded_metadata`` as ordinary
  coefficient-document construction from recovered metadata and recovered
  coefficient rows.  It must not recover source generator state.
- Rewrite synthesis to use the configured inverse chirplet transform over the
  reconstructed coefficient relation.

### 3. Replace literal route enumeration with compact support metadata

The present ``_route_rows`` serializes retained frequencies into descriptor
rows.  It is neither compact nor a learned graph-shape description.  Replace
it with one ``metadata_sparsity`` tokenization shared by every basis:

- input: the basis-coordinate support relation plus the declared ordering
  graph;
- encoded representation: a variable-length learned RVQ/FSQ token sequence;
- output: recovered support in the same basis-coordinate space;
- training: metadata reconstruction plus token-prefix dropout over the actual
  metadata sequence;
- evidence: exact support error, omitted/invented coordinates, token-count and
  serialized-bit mean and variance, and resolved-domain-decisions-per-token.

This stage is incomplete unless metadata length is materially sublinear in the
described virtual support.  Packing several literal frequencies into one wide
descriptor row is not compression and is not an accepted intermediate.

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

- A training/evaluation policy selects a subset/rate from the configured
  family; it does not create a token type or decoder path.
- Every selected output is a coefficient document in the same declared basis.
- The one configured task relation is applied to every loss-bearing and
  evaluated policy output at every retained checkpoint.
- Retain sample, metadata instance, policy, rate, and training-step axes before
  computing means and variances.
- Presentation through image, video, or audio synthesis is secondary and uses
  the same reconstructed coefficient document already scored in task space.
- Delete the distinguished ``public`` all-drop pseudo-evaluation.  Any control
  outside the trained policy distribution is named as a control and cannot be
  reported as autoencoder performance.

### 6. Remove obsolete implementation families

Audit and either delete or locally confine every remaining
``public_metadata_program``, source-program arena, analytic field program,
video coefficient block program, and decoded-source-program call.  A literal
compiler program used wholly inside an AVC or source-preparation boundary may
remain only if it cannot cross into model packets, model selection, task
identity, or reconstruction authority.

Old sparse-Haar, spinner, and temporal-program implementations are not
compatibility paths.  If they cannot emit the literal metadata-plus-coefficient
sequence through the shared modules, delete them and their configs, tools,
reports, and artifacts.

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
4. **Chirplet-coordinate commit.**  Move chirp rate and every other atom
   parameter into the basis-coordinate relation and make analysis/synthesis
   operate on that coefficient document.
5. **Compact metadata commit.**  Implement learned ``metadata_img`` and
   ``metadata_sparsity`` token sequences with honest context accounting and
   no literal support enumeration.
6. **Shared model/evaluator commit.**  Route every basis through the same
   production embedding/encoder/decoder/unembedding and the same mandatory
   metric reduction.
7. **Static audit commit if needed.**  Remove every remaining semantic
   occurrence discovered by the documentation and source sweep.  Do not add
   guards, tests, or compatibility shims.
8. Only after the entire non-ignored tree is committed, run the existing
   end-to-end autoembedding, training, and evaluation entry points on an
   accelerator workstation.

## Admission evidence for the corrected implementation

No pytest, unit test, runtime assert, or network guard is authorized.  The
end-to-end evidence must instead include:

- shared production autoembedding on independently sampled image and audio
  coefficient documents before transformer training;
- metadata reconstruction and rate distributions, including mean and
  variance and resolved-domain-decisions-per-token;
- chirplet support, coefficient-value, and serialized-rate relations for every
  trained policy/rate at initial, middle, and final checkpoints;
- the equivalent basis-native relations for Haar or any other basis used in
  the matched comparison;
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
