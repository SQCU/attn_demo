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

Body rows are ordered by temporal precedence key, refinement stage, stable
root ordinal, and generalized-Morton prefix. Equal-key roots are simultaneous
and therefore share one stage-major frontier. No value inside a span selects
an embedder, unembedder, basis, metric, evaluator, or model path.
The source and model configuration select those functions before execution.

Every sequence row has model rank H. Runtime coefficient channels are the
codomain/value lanes of one basis row and are zero-extended to H immediately
before the shared coefficient embedding. They are not refinement axes, Morton
digits, or graph branches; they never multiply attention context and never
select a parameter bank.

## Geometry header

`metadata_img` names the exact domain, support normalization, and ordering operands
needed to interpret a Morton-coded coefficient relation. It is one ragged
integer relation inside the existing first header span, not a new basis
coordinate header. It begins with a small exact prologue containing the axis
record count, temporal-axis count, refinement-stage count,
refinement-schedule event count, selected and complete coefficient row counts,
runtime scalar count, root-span count, source-synthesis row count, one declared
support-RMS summary, and the two following header extents. Every imported
source configuration names the versioned epsilon/ZTC support law
`document_coefficient_row_l2_rms_v1`; the resolved mapping is retained in the
checkpoint training contract. The prologue's summary is Q16 `log2` of the
exact document `support_rms` computed under that law. It is not a network
preconditioning operand or a second support authority. The prologue is
followed by source-declared axis records, refinement-stage records, and exact
integer source-synthesis operand rows.
Their local record tags parse the grammar of the source-selected synthesis
functional; they cannot select that functional or any model path. A 231-axis
document therefore has more geometry records than a two-axis document without
changing the outer sequence grammar.

Root identities, temporal availability keys, occupied Morton paths, and CSR
edges are source-side execution relations generated from those compact
operands. They determine row order, causality, epsilon-ZTC targets, and skipped
subtrees, but are not copied row-for-row into `metadata_img`. Neuralizing that
expanded schedule would make header length proportional to the coefficient
population instead of the compact description of its geometry.

Let total support rank be `R = axis record count` and temporal support rank be
`T = temporal-axis count`. Every document declares `R > 0` and
`0 <= T <= R`. Axis ordinals `[0, T)` are temporal support axes; ordinals
`[T, R)` are spatial support axes. Here spatial means the non-temporal part of
the declared product support, not an image or modality tag. `runtime scalar
count` declares coefficient codomain width C and is disjoint from both ranks.
No integer value selects an audio, image, video, or other model path.

Each axis record declares one refinable support coordinate: its extent,
physical origin and spacing, coarse-to-fine digit radices, and boundary
operands. Each refinement-stage record declares an ordered set of
`(axis ordinal, axis-local digit ordinal, radix)` events. The source-selected
analysis and synthesis functionals establish what those axes mean. Their
integer records may reconstruct geometry, but no record value may select a
model operation, basis, projection, metric, or evaluator.

The prologue, axis records, and schedule records use the same exact integer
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
counts. Reading these exact document extents is literal parsing. It does not
authorize semantic dispatch. The complete metadata image and both graph-field
RVQ streams are prepared once and occupy one literal prefix of the document's
logical sequence. A physical execution bound never makes these extents
span-local, repeats their tokens, or creates a second header target. Header
transport is evaluated once against that one document target.

The corresponding logical sequence is always exactly

```text
[metadata_img][intrinsic_sparsity][realized_graph][coefficient body]
```

and every row has one absolute position in that sequence. Bounded physical
calls are continuation calls over ranges of this one position space; they are
not independently lowered `[header][body-fragment]` documents and their local
tensor offsets never replace absolute positions for RoPE or causal masking.

For the Haar source, the source-synthesis suffix contains one policy record
carrying Q16 `log2(critical_epsilon)` and Q16
`child_logit_tail_mass`. Exact `(basis_round, row, column, orientation)` task
addresses already belong to the source-authored `complete_layout` row
relation. Copying those addresses again as one metadata row per causal root
would duplicate coefficient-layout authority and make header rate scale with
the expanded root population. The policy tag parses only this source-selected
grammar and never selects a basis or model path.

## Single causal product-refinement reduction

Let axis `i` have coarse-to-fine digits

```text
a[i, q] in [0, r[i, q])  for q = 0 ... L_i - 1.
```

A coefficient row at refinement stage `q` carries its coordinate rank on the
lattice formed by the first `q` stages. It is not pre-rescaled to a hypothetical
finest lattice. Coordinate-to-path lowering expands that stage-local mixed-radix
rank using only the row's active prefix events. Thus a coordinate `1` on the
first binary refinement contributes digit `1`, even when the declared axis has
many later refinements; later absent digits cannot silently turn it into `0`.

A source-declared refinement stage `S_q` is an ordered collection of active
axis-digit events. In the ordinary synchronized schedule it contains every
axis `i` for which `q < L_i`; an axis simply stops contributing after its
digits are exhausted. The stage child rank and logical branch count are

```text
d_q = fold_left(0, S_q, (acc, (i, q)) => acc * r[i, q] + a[i, q])
k_q = product((i, q) in S_q, r[i, q]).
```

The generalized Morton path is semantically the variable-radix sequence
`[digit_tuple(S_0), ..., digit_tuple(S_q)]`. Dropping the final tuple gives the
parent prefix. Storage retains each tuple once on its present CSR edge; parent
links provide the transitive path. Neither a mixed-radix scalar rank nor a
second copy of every node's full prefix is the representation, so it has
neither a 63-bit limit nor a fixed dimension.

For synchronized dyadic axes, three dimensions form an octree (`k = 8`), four
form a 16-tree (`k = 16`), seventeen form a 131072-tree, and 231 form a
`2^231`-tree. These are applications of the same packed present-edge
reduction; no dense child product is materialized. A declared refinement stage
remains one semantic stage no matter how many axis events it contains. It may
not be split into independently rejectable connector stages merely to bound an
implementation tuple. In particular, a synchronized two-axis refinement is
one genuine four-child logical stage rather than two independently prunable
binary inventions.

Channels never enter those counts. A field with three independently refinable
time coordinates, 24 independently refinable space coordinates, and 14
channels declares exactly 27 refinement axes. Each coefficient row has value
width `C = 14`; a synchronized dyadic stage has logical branch count `2^27`,
never 41 axes or `2^41` branches.

The approaching two-time/two-space dataset is therefore the literal
`R = 4, T = 2` instance. Every coefficient row has four refinement-coordinate
columns. All four columns contribute their declared Morton digits and graph
ancestry. The first two axes additionally define each root span's two-digit
availability key; they are not removed from the refinement product, collapsed
to one time coordinate, or interpreted through an audio/video case. Its
synchronized dyadic stages are ordinary 16-child logical stages, stored as a
ragged present-edge relation when some children are absent.

The four immediately required source cases are applications of this one
construction and model path, not four source-specific representations or
model paths. Let `S` be the number of
non-temporal support axes. Then `R = T + S`, temporal axes occupy `[0,T)`, and
non-temporal support axes occupy `[T,R)`:

| requested field | `R` | `T` | synchronized dyadic logical branch count |
| --- | ---: | ---: | ---: |
| two temporal + two non-temporal support | 4 | 2 | 16 |
| one temporal + two non-temporal support | 3 | 1 | 8 |
| one temporal | 1 | 1 | 2 |
| one non-temporal support | 1 | 0 | 2 |

For all four, the source emits coefficient values, exact task addresses,
ragged refinement-coordinate rows, refinement stages, root-span positions,
root precedence keys, axis records, and the stage/event schedule. The shared
lowering is literally

```text
R := number of this document's axis records
T := this document's declared temporal-axis count
canonical := stable_lexicographic_order(task_address_rows)
index := product_refinement(
  root_span_positions[canonical],
  refinement_coordinates[canonical, 0:R],
  refinement_stages[canonical],
  declared_schedule,
  declared_root_precedence_keys)
body := coefficient_rows[canonical][index.coefficient_row_positions]
complete_row_position := arange(length(body))
```

A policy-selected body retains the corresponding `complete_row_position` for
each surviving row. The relation is local to one ragged document microbatch;
no preceding source or member count rebases it. It exists only to
scatter selected H-rank latents back into the source-authored complete decoder
layout without reconstructing or sorting task addresses; it is not serialized
as a metadata token, Morton object, refinement axis, or model feature.

No arm in this reduction asks whether a document is audio, motion,
pulse-echo, or a static field. `T = 0` supplies ordinary empty precedence-key
rows. `T > 0` supplies exactly `T` key values per root. Morton digits remain
source-side ordering/ancestry operands: the neural sequence receives the
resulting gathered float coefficient rows and float graph-field RVQ blocks,
not byte-expanded coordinate objects.

Graph storage is a ragged present-edge relation. For `N` nodes and `E` present
edges it carries node stages, `parent_positions[N]`, `child_offsets[N+1]`,
`child_positions[E]`, and packed incoming edge digit tuples with
`edge_digit_offsets`. Following parents and their incoming tuples is the path;
full prefixes are not copied into a second node relation.
A schedule radix names the logical child alphabet; boundary children absent
from the source domain have no edge but retain their unreassigned logical
digits. Consequently neither `parent_arity` nor the number of present children
may be used to manufacture a child code. Dense `parent x maximum_arity`
expansion, fixed child heads, and machine-word successor masks are forbidden.

A causal root span is the smallest source-declared support product whose
coefficients become available together. Every root span carries a temporal
precedence/topological key `kappa(s)` and a stable source root ordinal. The
source must publish/buffer roots so `kappa(s) < kappa(t)` means every row of
`s` is available before `t` is published; every required data dependency must
follow that order. The key may be empty when `T = 0`; it is never a modality
code. Equal keys name roots deliberately made simultaneously available and are
ordered only by the stable source ordinal. A raw multidimensional temporal
coordinate is not such a key until the source declares the acquisition or
buffering order that makes this totalization true.

For a finite-product block analysis, causal availability and Morton ancestry
are coupled by one explicit source buffering operand. Let `G_d` be the
rank-`R` block-grid extent of document `d`, and let the source declare the
positive rank-`T` temporal buffering extent `E` in block coordinates. For a
global block coordinate `b`, the lowering is literally

```text
temporal_epoch        = floor(b[0:T] / E)
local_temporal        = b[0:T] - temporal_epoch * E
root_grid             = ceil(G_d[0:T] / E)
root_ordinal          = mixed_radix_rank(temporal_epoch, root_grid)
refinement_coordinate = local_temporal ++ b[T:R]
root_extent           = min(E, G_d[0:T]) ++ G_d[T:R]
root_key[j]           = min(
                          (temporal_epoch[j] + 1)
                          * E[j]
                          * analysis_block_extent[j],
                          document_sample_extent[j])
```

The root key is therefore the exclusive source-sample availability endpoint
declared by buffering, while the same temporal axes remain literal leading
columns of the local refinement coordinate. A terminal partial epoch has
ordinary absent children under the document schedule. The global block
ordinal remains an explicit task address used by synthesis and metrics; it is
not substituted for the local refinement coordinate. `T = 0` is the ordinary
one-root empty-key product. For `T > 0`, choosing `E[j] = 1` while
`G_d[j] > 1` would place every distinct temporal coordinate in its own root and
collapse that temporal axis to unary connector edges, so it cannot demonstrate
temporal refinement. The source configurations used for the joint run declare
buffering extents, and their sampled populations include documents with at
least two coordinates on every temporal axis.

This relation is literal source-side execution data, not an address inference
and not neural metadata. The selected source constructs the root table and its
ragged temporal keys from the declared axis, buffering, and boundary operands
before shared lowering. The graph retains that table beside the coefficient
relation; `metadata_img` retains only the compact operands from which the
source construction follows. The decoder never invents a second root table by
inspecting coefficient values, basis kind, or address width.

The literal headers precede the body once per basis document. Body nodes and
coefficient rows are then serialized lexicographically by

```text
(document, temporal precedence key, refinement stage,
 stable source root ordinal, generalized Morton prefix,
 explicit non-refinable row coordinates).
```

Equal temporal keys name roots that become available together, so refinement
stage precedes root ordinal inside that availability class. Every parent
therefore precedes every descendant, and the complete coarse frontier across
all simultaneously available roots precedes every finer frontier. All stages
under an earlier temporal key still precede the first stage under a later key.
A root-major walk or a depth-first Morton walk that spends the prefix budget
inside one early root/prefix is not this ordering.

Define the data/refinement partial order by three edges: a root-span
availability edge, a graph parent-to-child edge, and a document-header-to-body
edge. The ordering above is a linear extension of that partial order. Therefore
the ordinary document-local lower-triangular attention mask
`visible(query_j, key_i) iff i <= j` admits every required predecessor and no
unavailable successor. A later root span cannot influence an earlier one, and
a child or descendant cannot influence its parent. Morton order adds a stable
order only among already available, same-stage incomparable nodes. A sparse or
local causal mask may remove allowed pairs, but it may never add a pair that
reverses this order.

### Exact bounded continuation of the one logical sequence

Carrier capacity is a physical execution bound, not a serialization rule. Let
one transformer trunk contain `L` strictly local-causal layers, each with
window `W` including the query row, and let `P` be the ordered set of logical
positions actually present in this stream. For a physical call owning the new
output set `O_0 = P intersect [first, limit)`, define the reverse dependency
sets

```text
O_(r+1) = union over q in O_r of {p in P | 0 <= q - p < W}
raw input = O_L.
```

`O_L` lies inside the numeric envelope
`[first - L * (W - 1), limit)`, but holes in `P` are not dependencies and are
not charged against carrier capacity. The schedule chooses the largest owned
range whose exact `O_L` cardinality fits that capacity. Recomputed rows keep
their original absolute document positions for RoPE and the causal mask;
positions never restart at a physical-call boundary. By induction over the
local layers, output on `O_0` equals the one unbounded logical call. Gradient
paths from those new outputs through recomputed context remain live. Outputs
outside `O_0` are discarded, and only `O_0` owns coefficient outputs, losses,
metric contributions, and receipt rows. Adjacent owned sets partition the
logical outputs exactly; their physical inputs may overlap only through this
same present-row transitive closure.

This overlap is neither another logical transmission nor another document.
In particular, copying raw prefix rows into a bounded carrier when they lie in
the dependency cone does not add header tokens, header rate, header targets, or
header-owned loss. Re-running metadata or graph-field RVQ preparation for each
call, resetting sequence positions, detaching overlap state, or assigning the
overlap a second output receipt changes the declared computation.

Encoder, epsilon-ZTC censored-encoder, and decoder continuation ranges are
constructed independently. The encoder's one logical body is the selected
conditioning coefficient relation; the epsilon-ZTC path consumes its one
already prepared geometry/selected-coefficient relation; the decoder's one
logical body is the complete decoder coefficient relation. Their body
cardinalities and logical position relations differ, so each has its own owned
ranges and exact overlap slices. A selected-row identity relation scatters
encoder results into the complete decoder layout; it never supplies a shared
physical schedule for another stream. A continuation span is only a bounded
input carrier plus disjoint output ownership inside one logical stream. It is
never a document, a new header, or a source/rate policy.

This is the current Python execution contract. Metadata and graph RVQ are
prepared once, the decoded metadata product is reused by the decoder, and
training and checkpoint evaluation execute the encoder, epsilon-ZTC encoder,
and decoder through the shared exact-continuation reduction. The former cover
execution modules that rebuilt header-bearing fragments are deleted and are
not compatibility APIs.

The same capacity bounds materialization, not merely transformer invocation.
For an active dependency cone, literal IDs are embedded and coefficient
`C`-lane rows are normalized/projected to `H` only after their exact physical
positions have been selected. No preparation step may first construct a whole
body `N x H` tensor, no continuation reducer may concatenate all owned hidden
spans back into one `N x H` tensor, and no estimator may project a complete
censored stream to `N x 3H` before selecting its candidate/K/V span. The
epsilon-ZTC execution unit owns a bounded set of candidate edges plus the union
of their parent-bounded K/V positions; parent positions are remapped only
inside that physical carrier. A decoder span requests only the selected
encoder latents present in its exact dependency cone. Training immediately
folds each span's loss and cotangent before releasing that span's H-rank graph.
Production autoembedding is the row-local production affine relation and uses
the same bounded `C -> H -> C` materialization, folding recovered C-lane rows
and compact metric sufficient statistics without a whole-document H carrier.

At any later stage, all descendants of one prefix occupy one contiguous Morton
interval. In a complete product tree, for prefix `p` at stage `q` and later
stage `l`,

```text
suffix_count(q, l) = product(h = q ... l - 1, k_h)
begin(p, l) = level_offset[l] + mixed_rank(p) * suffix_count(q, l)
end(p, l)   = begin(p, l) + suffix_count(q, l).
```

For bounded or ragged domains the source publishes the corresponding
per-prefix valid descendant counts, preserving the same interval relation
without enumerating out-of-domain cells. Rejecting a prefix therefore skips
one interval at every remaining stage. A streaming frontier does not request,
transfer, embed, or attend to those descendant rows. This is the mechanism by
which spatial, temporal, and spatiotemporal refinement adds attention sequence
length only for retained coefficient rows.

That interval law, causal order, and epsilon-ZTC decision are one reduction.
They may not be implemented as an arbitrary Morton sort followed by an
independent sparsifier. Let `G = (V, E)` be the source-authored present-edge
forest for one available root span. For one swept rate or epsilon coordinate
`rho`, let `K_rho` be the coefficient-bearing nodes preserved by the declared
source policy or codec-rate example, and let `M` be the source-mandatory nodes.
The target node set is

```text
A_rho = ancestor_closure_G(M union K_rho)
y_rho(e = (parent, child)) = 1 iff child is in A_rho.
```

Thus every present CSR edge has exactly one Boolean target at every sampled
`rho`; missing logical children have no row and no target. Ancestor closure is
part of target construction, not a repair after prediction. A child edge can
be positive only when its parent node is present. For a monotone epsilon sweep,
the intrinsic target for edge `e` is its transition coordinate
`ell_e = log(epsilon_e*)`, while the realized target is `y_rho(e)`. The learned
two-parameter edge form may be read as

```text
p_e(log epsilon) = sigmoid(tau_e * (ell_e - log epsilon)),  tau_e > 0,
```

where `ell_e` is threshold location and `tau_e` is positive transition
precision. The supervised observations are still the per-edge
`y_rho(e)` values from randomly swept examples; neither a fixed child vector
nor a modality-specific target exists.

An edge is evaluated only after its parent is in the accepted causal frontier.
Its estimator visibility is the declared rate coordinate and the ordinary
sequence prefix ending at that parent: completed earlier root spans, the
current available span's preceding literal headers, and preceding accepted
coefficient rows under the same stage-major Morton order. It cannot see the
candidate child's coefficient, any descendant coefficient, a later root span,
or the held-out target for that edge. A sparsity-header RVQ decoder may of
course read the header code it is explicitly reconstructing; an epsilon-ZTC
prediction head may not read the edge label it is scored against.

For every negative edge decision, the child prefix's precomputed occupied
descendant interval at every later refinement stage is removed from the read
plan. Those rows are suppressed before dataset byte-range selection, device
transfer, coefficient embedding, sequence allocation, and attention-mask
construction. Only positive edges advance the frontier, and only accepted
coefficient-bearing nodes produce body rows. Connector nodes preserve
ancestry but never invent a coefficient row. The surviving rows remain in the
same temporal-key, stage-major, root, generalized-Morton order, so the lower
triangular mask remains a linear extension after every rate decision. This is
the complete causal product-refinement reduction; Morton order, causal
visibility, epsilon-ZTC targets, and subtree skipping have no independent
implementation authority.

## Sparsity headers

The intrinsic sparsity field records the critical rejection coordinate over
the declared coarse-to-fine graph. The realized graph records the sampled
child outcomes whose surviving leaves enumerate the coefficient body. Both
are packed scalar fields evaluated on the shared graph index. That index
carries the source-owned root table, refinement stages, parent positions, and
one packed generalized-Morton digit tuple per present edge. Field-row document
ownership and offsets are derived through the root table; the fields do not
duplicate them.

The fields are already serialized by the causal product-refinement reduction
above. Their RVQ therefore consumes that ordinary ragged row sequence directly;
it does not reconstruct a field from a graph coordinate. For document `d`, let
the ordered field rows be

```text
F_d[0], ..., F_d[n_d - 1]  in R^P
```

where `P` is the configured field width. Packed document offsets delimit these
rows. For fixed block width `W`, document `d` owns
`ceil(n_d / W)` consecutive blocks. Block `b` is

```text
B[d,b,j] = F_d[b W + j]  when b W + j < n_d
           0             otherwise,
for j = 0 ... W - 1.
```

Only the terminal block of a document may contain zero fill, and that fill is
never a field row or a graph node. Documents remain ragged; their block counts
are prefix-summed into document block offsets. Empty documents own no blocks.
No block may cross a document boundary.

Let `base in R^P`, and let learned residual codebook stage `s` contain
`Q_s[k] in R^(W x P)` for `k = 0 ... K - 1`. Quantization of one block with
`m = min(W, n_d - b W)` live rows is exactly

```text
B_hat_0[d,b,j] = base
r_s            = B[d,b] - B_hat_s[d,b]
k[d,b,s]       = argmin_k
                   (1 / (m P))
                   sum_(j < m, p < P) (r_s[j,p] - Q_s[k,j,p])^2
B_hat_s+1      = B_hat_s + Q_s[k[d,b,s]].
```

Padded terminal positions are excluded from selection error. Residual
selection is stop-gradient; the ordinary residual-VQ reconstruction and
commitment terms fit the selected float codebook blocks. The reconstructed
packed field is gathered without reordering:

```text
F_hat_d[r] = B_hat_S[d, floor(r / W), r mod W]
             for r = 0 ... n_d - 1.
```

Across the packed live rows, the retained fit objective is

```text
field_scale = max(mean(stop_gradient(F)^2), 1)
field_fit =
    (mean((F_hat - stop_gradient(F))^2)
     + 0.25 mean((stop_gradient(F_hat) - F)^2))
    / field_scale.
```

Terminal fill contributes to neither mean.

Each block emits one identifier per residual stage in block-major,
stage-minor order. The local identifier is stage-namespaced:

```text
token[d,b,s] = s K + k[d,b,s].
```

Thus one document has `ceil(n_d / W) S` field tokens and its token offsets are
its block offsets multiplied by `S`. Intrinsic and realized fields own
separate bases and float codebooks. Their local vocabularies receive disjoint
outer namespace offsets after the exact geometry-token vocabulary, and all
three spans use the one shared literal metadata embedding. Decoding subtracts
the known outer and stage namespaces, sums the selected float block atoms with
`base`, flattens blocks in their existing order, and discards only the terminal
fill beyond `n_d`. It neither sorts rows nor reconstructs coordinates.

Generalized-Morton paths, root ordinals, refinement stages, schedule records,
CSR edge positions, and descendant intervals remain source-side integer
control relations for ordering, causal visibility, epsilon-ZTC targets, and
subtree skipping. They never become byte strings, neural tokens or
embeddings, coordinate-conditioned decoder features, or a separately
materialized Morton object. Their induced linear causal extension is still
the position relation for attention, exactly as Morton-induced coefficient
order supplies body positions to the encoder. The epsilon-ZTC estimator uses
that linear extension only as RoPE and mask geometry: it does not embed or
decode the underlying integer graph relations. The only neural
sparsity-field operands are the already ordered float field blocks and their
stage-namespaced RVQ token identifiers.

Field-row document ownership and offsets are derived through the shared root
table before blocking. They are not inferred from field values, rank,
modality, or a fixed-width coordinate encoding. The intrinsic and realized
token counts written into decoded geometry remain the literal extents of these
two block-token spans.

Field RVQ fit, support accuracy, and coefficient-task error remain separate
retained measurements. Model optimizer and schedule choices belong to the
imported run configuration; they do not alter this serialization or decoder
algebra.

The realized field is evaluated over the same present CSR edge order used by
the causal frontier. Positive child logits advance the frontier. The explicit
source/body relation remains the authority for coefficient coordinates;
neither field decoder invents an address. Connector nodes preserve ancestor
closure but do not invent coefficient rows. Support metrics measure per-edge
classification and final support-set agreement, including omitted and
invented support.

The epsilon-ZTC estimator is the edge operation in the causal
product-refinement reduction above at every rank and at its shallow and deep
placements. It emits one threshold location and one positive transition
precision for each present candidate edge. A four-edge or eight-edge tensor is
only a vectorized frontier, never a fixed model arity. Candidate edges are a
ragged relation and no source kind selects another head.

The literal input sequence carries transmitted intrinsic and realized
sparsity-header RVQ identifiers before the coefficient body. Those identifiers
encode the very fields scored against the estimator, so neither placement may
read the header-complete autoencoder residual stream. A and B instead share
one additional label-censored view, with the same encoder trunk weights, over
exactly `[geometry literal rows][accepted coefficient rows]`. A consumes that
view before the trunk and B consumes its final encoder residuals. For each
accepted parent, its present candidate edges receive distinct query positions
in CSR order after the parent's accepted coefficient rows. K/V contains only
the censored literal/body view and is capped at the accepted parent's last
available row. A finite estimator context is the last configured number of
physical visible K/V rows ending at that parent. Candidate-only query ordinals
remain RoPE geometry; they cannot evict the parent prefix or create an empty
attention row. Consequently the candidate child, descendants, later roots,
intrinsic/realized header codes, and held-out edge outcome are all absent from
visibility. This extra view is part of one model invocation, objective, and
backward pass; its rows, attention work, and wallclock are retained rather
than hidden.

The censored view has two distinct coordinates which may never be mixed.
Physical row position indexes the packed tensor; induced event position is
the causal/RoPE coordinate and may contain holes where candidate events were
withheld from K/V.  Sparse local-attention block envelopes are lowered by
searching the ordered physical rows of the same document.  For the first
physical query row of a block, the first physical key row is the lower bound
of `query_induced_position - context + 1`.  For the last physical key row of
a block, the last physical query row is the upper bound of
`key_induced_position + context - 1`.  Document position bases make these
searches globally monotone, while the element mask still applies the exact
same-document and induced-distance relation.  Subtracting an induced ordinal
from a physical row index is forbidden: omitted events would otherwise
produce negative or incomplete live block identifiers even though the exact
element relation contains a self key.

Its learning is unsupervised with respect to human labels. Complete source
coefficients provide exact descendant critical-epsilon fields. A
configuration-selected codec donor provides randomly swept, rate-sorted
preservation and distortion examples; its output is reanalyzed into the
task's coefficient coordinates and ancestor-closed through the declared
forest. A source configuration may select Opus or a declared motion codec, but
that choice is resolved before lowering and is never serialized as an audio,
video, or modality sentinel. Training samples rates above and below donor
operating points and fits the same causal epsilon-ZTC edge estimator. The donor
supplies source-side allocation evidence; it never becomes the model target,
task ontology, or inference branch.

The estimator's two parameters are a continuous field and do not depend on
the sampled rate. A swept rate is used only afterward to evaluate
`tau * (ell - rho)` against its retained/rejected observation. In particular,
the joint trainer lowers its supplied
`(critical_epsilon, child_logit_tail_mass)` policy through the complete
intrinsic graph and retains the resulting attainable coefficient-row count as
the audio policy budget. It may not attach that policy as a label to an
identity-seeded budget. The donor priority allocates support at the policy
budget; the source then inverts the complete intrinsic epsilon-selection rate
curve under the same mandatory closure, ancestor closure, and indivisible
node-row costs. An interior discrete rate interval uses the midpoint of its
adjacent distinct finite critical values; the exclusive upper extreme uses
the next representable value above its maximum and the inclusive lower
extreme uses its minimum. The donor's support chosen at that same row budget
remains the observed `y_rho`. This produces one source-owned document slot
`(observed, sampled_log_epsilon)` per packet document. Documents lacking a
finite coefficient-bearing transition set `observed = false`; only candidates
owned by `observed = true` document slots contribute swept-outcome likelihood;
every source still contributes its exact
intrinsic-field error. Deep B fits the exact field and observed swept
outcomes. Shallow A fits the exact field and detached agreement with B.

## Coefficient body

For one coefficient value vector `c` of runtime codomain width C, shared model
rank H, literal graph refinement stage `s`, and sparse population foreign key
`(statistical_class, resolution_band) -> sigma`, the projection family is the
total shared reduction

```text
p(s) = coarsest when s == 0, else refined
```

and the coefficient boundary is

```text
c_in(c)[i] = c[i] / sigma
pad_H(c_in(c))[i] = c_in(c)[i] when i < C, else 0
body_coefficient_embedding(c) = W_embed[p(s)] pad_H(c_in(c)) + b_embed[p(s)]
```

The decoder first emits the normalized coefficient row and then applies the
exact matching population `c_out`:

```text
c_hat_normalized = prefix_C(W_unembed[p(s)] h + b_unembed[p(s)])
c_hat = sigma * c_hat_normalized
```

Encoder and decoder transformer trunks consume the same header/body lowering.
Autoembedding applies these exact production affine modules and weights with
both trunks omitted. Every varying basis coordinate remains an explicit row
address and is never concatenated into a wider coefficient value. A coordinate
with declared containment/refinement semantics participates in the axis table
and generalized Morton path. A finite basis-family coordinate without such a
refinement law follows the path as an explicit row coordinate. Window, gauge,
and chirp operands belong to global geometry only when they are literally
constant for the span; otherwise they obey the same row-coordinate rule.
Refinement support extent follows from the schedule and path. It is not a
separate source-side `scale` object. The admitted coarsest-versus-refined
embedding distinction is derived once from the literal row-aligned graph-stage
relation at the shared packet boundary. Stage zero selects the coarsest affine
pair and every positive stage selects the refined pair for Haar, audio, motion,
pulse echo, and every later transitive basis. A source analysis cannot select a
model matrix through an address field, window family, source kind, tensor width,
or additional projection-family column. Statistical class and resolution band
remain independent source-declared population coordinates used only for
`c_in`/`c_out`.

### Decoded-header execution authority

The literal header RVQ tokens are part of the transmitted autoencoder code;
they are not labels for the decoder to predict and they are not an
architectural side channel. The required dataflow is literally

```text
source-owned analysis operands
  -> metadata_img integer rows
  -> header RVQ tokens
  -> decoded metadata_img integer rows
  -> source-selected synthesis operands
  -> synthesis from decoded coefficient rows
```

The last two arrows are causal. A source-owned synthesis or presentation
functional may receive the decoded metadata relation and the decoded
coefficient relation. It may not recover its window, gauge, chirp, boundary,
sampled-domain extent, runtime codomain width, or normalization operands by
reopening the source configuration or by reading the target document's
pre-tokenization fields. Source identities and compact provenance may join
the synthesized field for reporting, but they do not supply analysis or
synthesis operands.
Procedural scene colours, target poses, trajectories, random seeds, background
scatterers, noise parameters, and dropout parameters are generator provenance,
not basis geometry. They remain source-side and never enter `metadata_img` as a
shortcut from a generating scene to the coefficient reconstruction.

The complete coefficient layout remains the explicit task-coordinate
relation supplied to the decoder. This is not permission to infer basis
operands from its tensor width or coefficient statistics. A finite-product
chirplet header therefore carries the block geometry and boundary law; its
coefficient addresses carry the declared block, frequency, and chirp
coordinates. The decoded header fixes the sampled domain and block
functional, and those explicit decoded row coordinates fix each coefficient's
atom. Synthesis consumes both relations without a modality branch.

For the complete audio frame, each decoded document header carries its exact
sample count, sample rate, runtime channel count, causal epoch law, window
family records (including the declared first zero-extended window origin),
chirp-rate records, and boundary record. A coefficient's
window-family and chirp-rate ordinals index those decoded records. Canonical
dual overlap-add must use the resulting recovered window and modulation
operands. Passing `prepared.target.window_lengths`,
`prepared.target.chirp_rates_hz_per_second`, or any equivalent source-side
configuration into post-model synthesis is a header bypass and is forbidden.

Evaluation retains, per document, the decoded integer-row mismatch fraction
and reconstruction error for `metadata_img`. These are secondary metadata
transport measurements; the primary task loss remains the declared complete
coefficient relation. An exact residual RVQ is expected to make the integer
metadata relation exact, but that expectation never licenses bypassing its
decoded value.

## Source boundary

A selected source module owns its sampling configuration and emits a packed
coefficient document plus the three metadata relations. Shared data, model,
trainer, and evaluator interfaces do not enumerate source sampling axes.

Every selected source declares `R`, `T`, the support-axis records, the
refinement schedule, and every root span's temporal precedence key before the
shared reduction runs. It does not emit a source-kind or modality sentinel. A
two-axis `(time support, signed-frequency support)` product declares `R = 2`
and `T = 1`; a synchronized dyadic stage is a quadtree. A three-axis
`(time support, spatial-y support, spatial-x support)` product declares
`R = 3` and `T = 1`; the same stage rule is an octree. Three independently
refinable temporal supports declare `T = 3`, regardless of how many spatial
supports or codomain channels accompany them.

The temporal partition is operational geometry, not a comment on otherwise
identical axes. For `R = 3`, a `T = 0` document has an empty precedence key and
all source roots enter one simultaneous stage-major frontier. A `T = 1`
document has one key coordinate and cannot expose a later root to an earlier
query. A `T = 2` document has a two-coordinate topological key; lexicographic
serialization is its declared acquisition/buffering order. The source must
publish roots so every row at an earlier key is genuinely available before
every later key; raw temporal coordinates whose product order leaves roots
incomparable are not silently totalized without that buffering declaration.
All three use the same Morton digit reduction, but they do not define the same
causal sequence. This is why temporal rank is literal metadata and why no
`audio`, `video`, `static`, sentinel extent, or source-name branch may stand in
for it. The construction is unchanged for every `R > 0` and every
`0 <= T <= R`, including ranks whose physical interpretation is unusual.

The task-basis address and the refinement coordinate are separate explicit
ragged relations. The address retains every coordinate required by synthesis
and task-space metrics. In document `d`, each coefficient row has exactly
`R_d` refinement-coordinate values framed by row offsets; another document in
another separately executed microbatch in the same optimizer accumulation
window may declare a different rank. Those values name only
the stage-local support lattice consumed by generalized Morton lowering.
Shared code never guesses one from selected address columns, so adding time to
a static basis cannot silently reinterpret a window-family, chirp-rate, gauge,
orientation, channel, or other finite basis coordinate as a refinement axis.

Spatial frequency, temporal frequency, spatial location, additional temporal
supports, or chirp coordinates participate as axes exactly when the declared
analysis gives them refinement and containment laws; otherwise they remain
explicit finite row coordinates. The shared lowering receives only that
geometry, the causal root spans, the present-edge forest, and coefficient
rows. All sources therefore use the same hierarchy construction, causal/Morton
ordering, epsilon-ZTC estimator, sparsity-header RVQ, coefficient
embedding/unembedding, SiT trunks, and support/value/rate metric functional.
Configuration selects analysis, synthesis, codec donor, and named secondary
presentation before lowering; no sequence value reopens that selection.

Documents in one optimizer update remain ragged and execute as independent
model microbatches. Each microbatch independently selects one configured source
uniformly, prepares one document, exhausts that document's exact continuation
spans, and contributes its objective divided by the one configured global
microbatch count. The sole optimizer step follows that many independent draws.
Repeated and absent source cases inside one accumulation window are ordinary
sampling outcomes; there is no source sequence, every-source quota, or
execution permutation. The implementation never concatenates sources, pads,
stacks, or shape-buckets documents to a common coefficient count.

### Source-assigned complex audio chirplet source v2

The admitted audio source preserves one complete multi-window complex chirplet
frame without materializing a redundant window-by-rate Cartesian product. The
configuration retains the complete allowed chirp-rate population
`alpha_0 ... alpha_(Q-1)` and literally declares
`sample_identity_phase_window_round_robin_v1`. For document sample identity
`id_d`, window family `s`, and window ordinal `m`, assignment is

```text
phase_d = unsigned_remainder(mix_uint64(id_d), Q)
q(d,s,m) = (phase_d + s + m) mod Q.
```

For window length `L_s`, hop `H_s`, window `w_s`, source channel `c`, and

```text
t[n] = (n - (L_s - 1) / 2) / sample_rate,
```

analysis is

```text
A[d,s,m,k,c]
  = FFT_ortho(
      x[m H_s + n,c]
      * w_s[n]
      * exp(-2 pi i (alpha_{q(d,s,m)} / 2) t[n]^2))[k].
```

The task address remains literally
`(window_family, global_window_ordinal, signed_frequency,
chirp_rate_ordinal)`, with its final coordinate equal to `q(d,s,m)`. One
coefficient row carries interleaved real and imaginary values of width `2C`;
quadrature never doubles sequence length. The self-describing source geometry
retains every allowed chirp-rate ordinal and value, the literal assignment-law
identifier, and the document phase.
Synthesis zero-fills absent task addresses, applies the orthonormal inverse
FFT and conjugate chirp modulation, multiplies by `w_s`, overlap-adds every
window contribution, and divides by the accumulated `sum(w_s^2)`, counting
each window exactly once. Selection changes only which exact addresses are
present; it does not replace this canonical-dual synthesis. Model-free
coefficient reanalysis applies the identical assignment to the original and
reconstructed clips. Opus refits retain the original sample identities and
therefore receive the identical assignment before coefficient comparison.

The overcomplete window families have different time/frequency aspect ratios.
A shorter window is narrower in time and wider in frequency, so it is neither
the parent nor the child of an aligned longer-window atom. Consequently window
family is never a refinement stage, causal root kind, or disguised `scale`.
All coefficient rows are placed at one common finest two-axis index; connector
prefixes, rather than coefficient atoms, form the refinement hierarchy.

Let

```text
E = max_s L_s
g = gcd({L_s} union {H_s})
time_extent = ceil(E / g)
frequency_extent = E
D = max(bit_length(time_extent - 1), bit_length(E - 1)).
```

For a window ending at the exclusive sample `a = m H_s + L_s`, define

```text
epoch              = floor((a - 1) / E)
temporal key       = ((epoch + 1) E)
time coordinate    = floor(((a - 1) - epoch E) / g)
j                   = signed_frequency + floor(L_s / 2)
frequency coordinate = floor(j E / L_s)
coefficient stage  = D.
```

The frequency coordinate is the left boundary of the native half-open bin
`[j/L_s, (j+1)/L_s)` on the common `E`-cell lattice; the admitted dyadic window
lengths divide `E`, so this placement is exact. The source buffers every row
assigned to one epoch and publishes that root at `(epoch + 1)E`; rows in an
epoch therefore become available together by declaration, while every row in
an earlier epoch precedes every row in a later epoch. The two graph axes are
time-availability and signed-frequency position (`R = 2`, `T = 1`). Window
family, global window ordinal, and chirp-rate ordinal remain explicit task
address coordinates used by synthesis and metrics, but they do not become
graph axes or roots. Multiple task rows may occupy one finest graph node and
are ordered there by the literal task address.

This lowering retains the exact complete-frame coefficient population before
any rate policy. Critical-epsilon and child-tail decisions operate only on the
resulting present-edge forest. A context or storage limit may split physical
execution into exact bounded continuation spans, but it may not delete complete
coefficients or redefine the target before this relation exists. One logical
microbatch prepares one sampled document, one header prefix, one selected
encoder body, one epsilon-ZTC geometry/selected-coefficient view, and one
complete decoder body. Bounded model calls independently exhaust the owned
ranges of all three model streams with the exact raw-input overlap above before
the next source draw. They neither reconstruct the header nor turn a body range
into another document. Exact row and
selected-autoembedding receipts fold each newly owned row once; the document's
normalized gradient joins the accumulation window before the one shared
optimizer step.
The execution bound never changes coefficient membership, source identity,
or the scientific complete-document objective.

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
Primary coefficient measures and named secondary synthesis measures use the
same `TaskMetricRelation` table grammar. There is no report-only secondary
metric carrier. Audio retains its document and mel-time tables; chromatic
motion retains exact-dual field error, channel-histogram KL, and spatial-error
covariance at every frame. Pulse echo retains exact-dual receiver-field error,
channel-histogram KL, and elevation/azimuth error covariance over the full
`(slow_time_sample, fast_time_sample)` temporal product. Its bounded line
figures are the explicitly named arithmetic mean over fast time at each slow
time. The separately named slow-time/range/beam phase-false-color functional
is an interpretive video artifact, not the field on which those retained raw
receiver statistics are claimed to have been measured. Metric figures select
and explicitly reduce retained rows; they may not recompute an unnamed visual
substitute.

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
functional. Let `C` be the complete source coefficient document, `C_R` the
zero-extended coefficient document retained by the supplied rejection policy,
and `C_hat` the decoder reconstruction. The primary task relation is the true
coordinate union of `C` and `C_hat`; `C_R` is a separate conditioning operand,
not the task target and not an output mask. The relation retains:

- support intersection, union, precision, recall, omissions, and inventions;
- `matched_coefficient_mse` on the support intersection of `C` and `C_hat`;
- policy rejection error between the complete intrinsic document and the
  selected conditioning document;
- zero-extended conditioning/reconstruction error `||C_R - C_hat||^2`, both
  per retained scalar and per complete scalar;
- total output error between the complete intrinsic document and the
  reconstruction;
- channel/component histogram KL divergence;
- covariance of coefficient error over declared basis coordinates;
- geometry, intrinsic-header, realized-header, and coefficient-body rates.

The retained decomposition is literal:

```text
total_squared_error
  = policy_rejection_squared_error
  + conditioning_reconstruction_squared_error
  + policy_conditioning_reconstruction_error_cross_term
```

Support precision/recall, inventions/omissions, coefficient histograms,
coordinate-error covariance, and time-indexed quality tables all use the
complete `C` versus `C_hat` task union. Consequently a coefficient recovered
outside `C_R` is not called an invention merely because the encoder did not
receive it. Only the explicitly named conditioning/reconstruction columns use
`C_R` versus `C_hat`. The production autoembedding diagnostic is a separate
selected-to-selected relation. Training telemetry retains
the additive normalized target, output, and squared-error sums, then derives
`selected_autoembedding_normalized_coefficient_mse_before_c_out` and
`selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out`.
Production evaluation retains the same normalized energy context and
`selected_autoembedding_raw_coefficient_mse_after_c_out` as a distinct
post-`c_out` column.

Production autoembedding uses the exact source-declared sparse population
table in `complete_layout`. Every complete coefficient row carries one
statistical-class/resolution-band foreign key whose unique table row supplies
the fixed positive population root mean square `sigma_r`. Statistical class
and resolution band are source analysis facts, not model routes. In particular,
refinement-graph stage is not a resolution band and may not be used to infer
`sigma_r`.

The production affine relation is literal:

```text
c_in(r)  = 1 / sigma_r
c_out(r) = sigma_r
z_r      = v_r / sigma_r
v_hat_r  = sigma_r * z_hat_r
```

The encoder coefficient projection receives `z_r`; the decoder coefficient
unprojection emits `z_hat_r`, and `c_out` restores task coefficient units.
The loss-bearing coefficient error is computed between normalized target
`z_r` and normalized decoder output `z_hat_r`, before `c_out`. Raw coefficient
metrics and every declared synthesis functional consume `v_r` and `v_hat_r`
after `c_out`.

Separately, every imported Haar, audio, motion, and pulse-echo source
configuration and checkpoint training contract names the epsilon/ZTC support
literal `document_coefficient_row_l2_rms_v1`. If complete rows are
`v_0, ..., v_(N-1)`, with each `v_r` restricted to its declared live scalar
prefix, the law is

```text
support_rms = sqrt((1 / N) * sum_r ||v_r||_2^2)
serialized_log_epsilon(r) = log(max(||v_r||_2 / support_rms, tiny))
```

This is deliberately per-row L2 RMS rather than per-scalar RMS. A real row has
`C` live lanes and a complex chirplet row has `2C` interleaved real/imaginary
live lanes; capacity padding beyond the live prefix contributes neither
energy nor denominator. The denominator remains `N`, never `N*C` or `N*2C`.
The geometry prologue carries Q16 `log2(support_rms)`. This per-document value
is used exclusively to prepare epsilon/ZTC significance and is never `c_in`,
`c_out`, a coefficient-loss weight, or a substitute for the population table.
A finite-product source computes it only after complete zero-extended block
analysis, over the resulting complex coefficient rows; RMS of its pre-analysis
real source field is a different quantity and may not populate the prologue.
The fixed population sigmas are measured over the declared source population
for each observed statistical-class/resolution-band pair and retained in the
source configuration and checkpoint contract; the Cartesian product is never
materialized. Changing either versioned law invalidates checkpoint reuse and
starts a new comparison series. Epsilon coordinates are recalibrated when the
support law changes, and joint and standalone matched-wallclock operands are
retrained under the same population-sigma contract. An evaluator may neither
rescale an old checkpoint nor present pre-change and post-change measurements
as one curve.

The support relation used by these metrics is the true coordinate union. For
target support `A` and reconstruction support `B`, it contains `A ∪ B` with
zero extension only on the absent side. Consequently reconstruction-only rows
in `B \ A` contribute to inventions, support precision, and total coefficient
error. A target-side left join is not a coefficient union and may not retain
union metric names.

Training combines ordinary task-space terms:

```text
L = alpha_value * population_normalized_complete_document_coefficient_error
  + alpha_autoembed * population_normalized_production_autoembedding_error
  + alpha_support * realized_graph_error
  + alpha_intrinsic * intrinsic_field_error
  + alpha_rvq * (geometry_rvq_fit + sparsity_rvq_fit)
```

No synthesized-raster or waveform loss replaces the emitted coefficient
task. Raw task-coordinate coefficient errors are retained after `c_out`; a
named synthesis functional may add secondary log-mel, rendered-field, or
perceptual measurements after that same restoration.

## Evaluation and artifacts

Initial, middle, and final checkpoints use identical sample identities and
policy coordinates. The evaluation series retains population means and
variances for all metric columns, training wallclock, presented documents,
header/body rates, dataset service counters, and accelerator transfer/stall
measurements.

Production autoembedding has one coefficient-native evidence relation whose
ragged document axis contains one independently prepared representative from
every configured source. It applies the actual
encoder coefficient embedding followed immediately by the actual decoder
coefficient unembedding, with both transformer trunks omitted, separately to
each representative's ragged `PackedBasisRows` relation. Only compact metric
receipts and bounded selected artifacts compose afterward; there is no
cross-source model packet. The shared comparison uses no modality branch or
source-specific autoembedding operation. After that shared coefficient
relation, the existing source-owned task-address interpretation and inverse
synthesis publish bounded WAV, image, motion-video, and pulse-echo-video
evidence from the same post-`c_out` rows. For each identical representative document at the
initial, middle, and final checkpoints it retains exactly:

- selected coefficient-row and live-scalar counts;
- target and autoembedded coefficient RMS in task coefficient units after
  `c_out`;
- raw coefficient MSE after `c_out`;
- loss-coordinate coefficient MSE using each row's exact source-declared
  statistical-class/resolution-band population sigma; and
- one fixed-bound two-dimensional density of normalized target scalar versus
  normalized autoembedded scalar, with the identity diagonal and out-of-bound
  and non-finite counts shown explicitly.

The density bounds and bins are shared across all sources and checkpoints, so
a diagonal population means that input coefficient signal survived the
production affine pair, a horizontal population at zero means that it did
not, and a diffuse population means that the pair changed the signal.  Empty
selected support has undefined error and zero retained rows/scalars; it is
never reported as perfect zero error.  The device relation lowers that
mathematical optional value to JSON `NaN`, and the presentation spells it
`undefined`.  A non-finite output does not erase the independently measured
finite target RMS.  Coarsest and refined row counts
and normalized errors are retained separately because they exercise the only
two admitted coefficient projection pairs.  A separate sparse observed
population table retains source identity, statistical class, resolution band,
configured sigma, row/scalar count, raw post-`c_out` MSE, and normalized
pre-`c_out` MSE; it is not the Cartesian product of every configured axis.
One bounded joint coefficient figure contains the four source rows crossed
with the three checkpoint columns. It is accompanied by the invariant task
metric relation and selected source-owned inverse-synthesis artifacts for the
same rows and checkpoints. Coefficient evidence establishes the primary
ingress/egress relation; source-form artifacts are mandatory secondary
evidence that the recovered coefficients retain interpretable source signal.

For a retained training run, the representative input is an orderless mapping
from each configured source-case name to one source-owned population identity,
plus one named training-policy step. They are retained in one content-
addressed observation contract rather than repeated as evaluator literals.
Source-local identities remain keyed by source-case name, so equal integer
identities from different sources remain distinct observations. Runtime
deployment may replace only dataset-service discovery endpoint leaves; it
cannot alter the source, population, policy, density, or presentation
semantics bound by that contract.  The
same independently prepared coefficient relations are reused at the initial,
middle, and final checkpoints. The evaluator invokes the same
`production_autoembedding_evidence` operation once per source representative
per checkpoint; each call invokes `autoembed_task_basis_rows` once. It does
not search for a convenient policy, infer a source case from row values, or
replace an empty
relation with complete coefficients after observing the result.

Representative audio artifacts are time-indexed media. They include target
and reconstructed audio, coefficient atlases over time, false-color magnified
coefficient differences, and metric trajectories. Image evaluations use the
corresponding declared field synthesis and never establish raster amplitudes
as a canonical task space.

Representative motion and pulse-echo artifacts are videos, not dense lists of
frames. Each selected video is accompanied by a coefficient-task trajectory
and a separate named-synthesis trajectory containing channel-histogram KL and
spatial-error covariance over presentation time. Both figures are views of
the population relations serialized by checkpoint evaluation.

Execution evidence belongs under the configuration's normal
`figures/training_evidence/<experiment-name>` mapping. Artifact count follows
the representative sample and checkpoint schedule; it is not multiplied by
every metric row.
