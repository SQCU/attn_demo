# Restored joint training: execution record

Source revision `864aa341` removes the clipped-prefix/word source overrides
and restores all seven existing corpus members to the shared joint source,
population, evaluation and presentation composition. These are four Haar
corpora and the audio, motion and pulse-echo members. The unchanged sampler
is uniform over members; this differs from a four-member uniform run.

The GPU observer previously waited two updates, warmed up for one and recorded
the fourth. The retained `text_iteration_device_trace_20260914` attempt only
completed two updates and therefore produced no GPU trace. The observer now
exposes its warmup and active-update counts and records the second update by
default. These boundaries observe actual optimizer transactions; they do not
add training updates.

The first restored joint attempt used runtime commit `7d6841bd`, the normal
320/640-document full-backbone trainer, and explicit zero observer warmup to
retain the first interval even if cold compilation exhausted the time budget.
It stopped before training during audio donor initialization. Its retained
trace and log under
`figures/training_evidence/joint_iteration_device_trace_20260914/`
measure initialization, not training bandwidth.

The H200 dataset service advertises donor digest `02d79583…`, while the
configuration requests `47f059ae…`. Commit `c1d1695e` records that exact donor
rebuild on ws-2. The matching immutable replica remains there at
`/home/user/dataset-replicas/ghost_in_the_shell_audio_opus_donor_v1-20260828-rebuild`.
The correction copies that artifact without changing its identity and adds
its H200 service endpoint at port 49861. No corpus is removed to bypass the
initialization failure.

Commit `cc1e56d6` deletes the encoder/decoder replay loop and its dependency
scheduler. Each ragged microbatch executes one encoder and one decoder under
one connected graph. Complete decoder patch positions directly receive the
selected encoder latents; the loss consumer backpropagates once through that
graph. The two independent workspaces now follow the actual sequence extents
and remain owned through backward, removing the old per-span duplicate
workspace allocation. This is not activation checkpointing.

Commit `867f1b2e` also deletes censored-estimator replay and the unused
`local_causal_cones.py` scheduler. Each physical microbatch now executes one
ordinary encoder, one decoder and one label-censored encoder pass. Both
estimator heads share the latter pass and retain their stop-gradient and loss
normalization rules. No successful training update or subsecond performance
is established by source inspection.
Runtime revision `e6da4a5e` executes the deletion on the restored seven-member
workload, with the exact `47f059ae…` donor now served on H200 port 49861. Its
outputs are retained separately under `after_replay_deletion/` so they do not
overwrite the failed initialization trace.

The `e6da4a5e` run remained in source planning for more than nine minutes before
any update completed. A live stack and ten-second py-spy sample are retained
in that same directory. Of 999 main-thread samples, 994 ended at
`tensor_product.py:28`, the blocking per-tensor `tensor.to(device=target)` call
under `compile_audio_frame`. This is a sampled hotspot observation, not a
measurement of transformer execution or a completed optimizer update.

Commit `5f4da61b` replaces individual leaf transfers with one packed transfer
per source device/dtype and views reconstructing the original product. Tensor
identity sharing is retained. The following run uses the separate
`joint_iteration_no_replay_20260914` output mapping and CPU call profiling;
it does not record every initialization CUDA event. Runtime improvement and
complete-mixture reconstruction remain to be demonstrated.

The subsequent CPU-observed run still spent minutes constructing audio plans.
Its retained sample has 948/999 main-thread samples in reconstruction of views
from packed buffers. Coalescing transfers alone therefore does not establish
a fast source pipeline. The unprofiled `joint_iteration_compact_audio_20260914`
run also remained before its first update after four minutes.

Further source corrections remove work before transfer:

- `0c338799` replaces per-axis padding/concatenation with native ragged padding.
- `b68de07e` removes dense window-by-sample index and validity grids from the
  value-free audio plan. One source operation now constructs those operands
  only for requested acquisition windows or explicit synthesis.
- `ae0b2e2b` compiles each distinct window-coordinate pyramid once per support
  construction. Equal rate/pyramid patterns are made consecutive before
  affine-run compression, rather than constructing repeated per-epoch
  emissions whose intervening patterns prevent compression.

The last change reorders source storage while retaining every source window,
root epoch and coefficient coordinate. Shared causal ordering still determines
the neural sequence. A fixed random ordinal selection can consequently select
different coordinates; its uniform sampling law and full target are retained.
This is not an exact selected-input pairing with the former storage order.
The subsequent unprofiled run uses `joint_iteration_affine_audio_20260914`.
Runtime validation of the source compression and training remains outstanding.

The unprofiled runtime `26bb266f` reached Haar layout lowering, then failed
before any backbone execution. The retained
`joint_iteration_affine_audio_20260914/run.log` records 111.84 GiB process
memory (102.78 GiB allocated by PyTorch) and a failed 3.37 GiB allocation in
the complete-address lexicographic sort. No optimizer update completed.

This is a layout/dataflow regression, not evidence of two interchangeable
Haar transforms. `haar.py` owns sampled-field analysis/synthesis;
`text_requested_haar.py` evaluates requested coefficients from the typeset
text source using shared Haar weights. `haar_coefficient_source.py` owns the
compact layout, unranking and selection. The unconditional training call to
`complete_source_layouts` expands that compact authority before selection.
Commit `3ef8702c` introduced the current compact-to-complete bridge on
September 3, but did not originate the eager training behavior. Its predecessor
already passed `CompleteTaskBasisLayoutPreparation()` unconditionally.
September 2's `9b45510f` introduced compact pre-value selection while explicitly
retaining complete preparation for full-backbone training. September 3 removed
those strategy names but preserved the full-frontier dependency. The global
address canonicalization dates to `f6a4d3d8` on September 1. Centralized imports
did not remove the eager execution strategy.

The current correction removes preliminary global address ordering and the
copies of addresses, refinement coordinates, roots and stages into that
order. The shared product-refinement constructor now resolves address ties
only among coefficients sharing the same causal graph node. Unique-node
rows require no address sort. Source-row positions flow directly through the
graph serialization permutation and its inverse; address tie-breaking remains
part of the same shared ordering owner.

It also replaces whole-document event bounds inside each graph-stage loop
with the maximum declared event count for that stage. This removes sorting
of absent event columns and repeated empty digit extraction. The compact
per-stage counts cross to the host once, rather than synchronizing per stage.

These changes do **not** yet make full training compact. The complete Haar
row expansion, complete graph and complete decoder patch relation still
exist. Eliminating those dependencies is outstanding; moving an expansion
into a shared module does not satisfy that requirement, and removing full
target rows or reducing TinyStories content would change the task.

Runtime `38257807` exercised `75313474` on the unchanged joint workload.
It passed the former address-sort allocation and failed allocating
`previous_node_positions_by_coefficient` in the shared graph constructor:
3.37 GiB requested, 109.78 GiB process memory, 101.55 GiB PyTorch allocated.
This is evidence that the former failure site was removed, not a completed
training update or a throughput improvement.

The next deletion removes `unrank_haar_rows`, its only caller, and its header
export. Complete preparation had built a full `TaskBasisLayoutSelection`
solely to extract addresses, stages and roots, retaining unused full-population
validity, identity and storage-position columns while the shared lowerer built
the actual row relation again. It now uses `_unrank_haar_coordinates` and
`_haar_row_roots`, the same owners used by compact selection, and releases
ordinal and refinement scratch before graph lowering. There is no replacement
row-packet wrapper or alternate unranking algorithm.

Runtime `42a4846b` exercised the packet deletion on the same full joint
workload. It passed the previous allocation, then failed in
`_occupied_packed_stage_runs` at its group-position `argsort`, requesting
6.80 GiB with 107.56 GiB process memory (98.18 GiB PyTorch allocated).
The source and logs are retained under `joint_iteration_single_haar_rows_20260915`;
the name refers to eliminating the duplicate row carrier, not to changing the
source mixture or the eight-coefficient projection patch. No update completed.

The remaining large algorithm is the complete occupied-prefix constructor:
at each stage it enumerates all coefficients at that stage or deeper and
sorts that population to rediscover ancestor groups. Compact selection has
already implemented source-authored ancestry, but full-training consumers
still request the expanded relation. A complete correction must remove that
dependency through graph fields, decoder rows and complete-target accounting.
The changes above remove confirmed duplicate work; they do not establish that
the overall dense-preparation regression has been fixed.

`ca465cbe` replaces repeated complete-coefficient ancestor discovery. Each
stage now coalesces its own coefficient rows with one representative per
distinct child node. A fused coordinate-prefix kernel uses the declared
per-axis schedule products; it does not encode a fixed-dimensional Morton word.
The shared event digits and parent ranks then order each occupied frontier
once. The previous full-coefficient traversal and its helper are deleted.
Complete targets, missing intermediate ancestors and address tie-breaks remain.

The existing complete-source population evaluator now records exact layout
content hashes, lowering time and peak allocated bytes. The separate diagnostic
configuration takes the first existing evaluation identity from each of the
seven members and retains its full content and complete coefficient domain.
It changes no training population, batch, corpus, renderer, template or source
definition. Synchronization and hashing belong to that explicit evaluator,
not to training preparation.

Runtime `8b1decee` measured the old algorithm and `f3812638` measured the
replacement. All seven layout SHA-256 hashes match exactly, covering row
addresses, ordering, metadata, permutations and CSR relations. Row/scalar
counts match; raw and scale-covariant FP64 squared-sum relative differences
are below 8e-15. Those floating reductions are not bitwise identical.
The retained `joint_layout_population_20260915/comparison.json` records both
outcomes without converting approximate moment agreement into exact equality.
Peak allocated memory fell for every measured source. First-execution lowering
times increased; the new Triton specializations were compiled in those calls,
so these are not evidence of improved warm throughput. Warm measurement and
the unchanged full joint training workload follow separately.

Source review of the new kernel found unnecessary compile-time row-count,
stage, axis and metadata-stride operands. These are now runtime operands;
only the fixed launch tile is specialized. The slower first-execution figures
above remain retained and are not presented as unavoidable compilation cost.

The dynamic-operand run retains exact layout hashes on all seven members.
Observed lowering changed from 0.257 to 0.221 seconds for TinyStories,
0.306 to 0.267 for Utena and 0.598 to 0.508 for audio. Other cases remained
slower, including first-use specializations; the complete table is retained
in `dynamic-comparison.json`. This is not a full-batch throughput claim.

The full-batch runtime `8ba8730e` passed occupied-prefix grouping but exhausted
memory inside `_packed_stage_digit` while allocating another 2.25 GiB event
index vector. Its process held 111.29 GiB, with 98.21 GiB PyTorch allocated.
No update completed. The subsequent correction writes packed edge digits
directly with one shared Triton decoder; it removes per-column owner, event,
axis, divisor and destination vectors and their concatenation/scatter. Row
operands are loaded once while emitting a packed row. Exact ragged allocation
needs one final extent read per stage, replacing per-column `nonzero` extent
reads. The same decoder produces individual sorting columns.

The shared causal and CSR ordering operations now consume their existing
column tensors instead of materializing four- and two-column key tables.
Implicit Triton scalar/alignment specialization is also disabled for the
prefix kernel's runtime operands. The full target and the sampling law remain
unchanged. Correspondence measurement and full-batch execution are still
required for these latest changes.

The first fused-digit population run (`75c72ec5`, `fused.json`) failed exact
layout correspondence on all seven members. Source review found a kernel
addressing error: schedule axes and radices are columns of the shared event
relation and have non-unit strides. Treating them as contiguous changed event
digits. The correction carries those physical strides, as well as source
coordinate, offset and stage strides, into both fused kernels. The failed
run's timings are not valid performance gains. No full training run used
that erroneous fused revision.

Runtime `0885156a` corrects the stride handling, composes the edge permutation
once and gathers packed digits without per-digit owner/index tables. Its
`corrected.json` reproduces all seven baseline layout hashes exactly.
`corrected-comparison.json` retains the measurements. Lowering seconds changed
from 0.257 to 0.164 (TinyStories), 0.315 to 0.198 (Animatrix), 0.306 to 0.196
(Utena), 0.598 to 0.424 (audio), 0.144 to 0.085 (motion), and 0.140 to 0.087
(pulse echo). First-use Dragon lowering increased from 0.866 to 1.304 seconds;
this call includes compilation of the new kernels. These are complete-case
population diagnostics, not steady-state training-update timings.
Peak allocated memory changed from 753 to 446 MB for Animatrix and 765 to
454 MB for Utena (decimal MB). The full 320/640-document run remains the
training-performance criterion.

That full-batch run (`0885156a`, `joint_iteration_fused_ancestry_20260915`)
still exhausted memory in a complete coefficient-prefix sort: 2.81 GiB
requested, 111.57 GiB process memory and 98.78 GiB PyTorch allocated. No
optimizer update completed. Faster explicit lowering does not satisfy the
remaining requirement to keep the complete domain implicit through selection.

The restored TinyStories source exposes why this is a structural mismatch.
`compile_tinystories_geometry_schedule` implements
`open_dyadic_constant_budget_v1`: each additional sampled level doubles both
image axes. The source configuration sets `depth_step_probability = 0.5`.
Under the ideal geometric sampling law, complete area has terms proportional
to `4^k * (1/2)^k`; its expectation does not converge. The intended bounded
coefficient request remains bounded while the virtual complete domain does
not. Even a constant-factor improvement in explicit layout memory cannot
make eager complete-domain construction reliable for this source.

The removed prefix/word overrides also set `depth_step_probability = 0.0`
and reduced `target_coarsest_dimension` to 8 or 10 (the restored source uses
16), besides truncating text, narrowing aspect ratios and disabling chromatic
variation. Earlier word-run throughput therefore hid both a content regression
and a geometry/configuration regression. The source policy must remain intact;
bounding or truncating it would reproduce that error.

Outstanding work is the complete-layout ownership/dataflow itself: compact
source ancestry and complete-row identities must support selection, target
accounting and requested decoder rows without expanding the virtual domain.
Complete target metrics must remain complete-domain metrics. The verified
kernel improvements above are retained, but the larger pathology is not yet
resolved and full-backbone bandwidth remains unmeasured on the restored mix.


## Constructed-domain decoder, loss, and sparse restriction (2026-09-15)

The larger investigation found a second construction in the model: preparation
built one patch relation from transmitted rows and another from every complete
row, mapped selected latents into the latter, and filled other latent slots
with zeros. Commit `8f9bdc82` deletes that second relation, its mapping, and the
separate decoder product. Both backbones receive the same immutable document
relation. Decoding uses its existing patch slots and emits its existing row
identities; it does not gather those rows into another all-row copy. Training
uses the retained target tensor directly instead of reopening source acquisition.

Following the user's explicit instruction that losses use the construction's
singular header, `2769304d` makes
`task_basis_population_normalized_document_error` the normalization owner for
both backbone and standalone-autoembedding training. For document d, its value
objective is the sum of valid-lane squared errors before c_out divided by the
int64 valid-scalar count of the same constructed packet. It is no longer diluted
by the size of an independently expanded coordinate universe. Patch support
energy likewise counts the same constructed patches. The separate full-domain
metric accumulator already starts from zero reconstruction and replaces emitted
rows, so omitted support still contributes its target energy to reporting.

Commit `9e62d453` removes two full-node inverse tables and the full-coefficient
scan/sort from shared graph restriction. Parent lookup searches selected causal
node positions; edge lookup searches the actual parent's ordered CSR segment;
coefficient gathering uses selected node CSR offsets. Commit `6aa9c161` passes
selected node positions through `src.data.header.select_nodes`, deleting the
full-domain Boolean mask reconstruction, its full coefficient scan, and the
obsolete intermediate selection product/functions. This is a sparse restriction
algorithm, not another domain-sized table hidden behind the header.

The first constructed-domain evaluation reached five source members and then
exposed an attention geometry bug: neighbor-list width was derived only from
the configured context window, even when there were fewer total sequence
blocks. FlashAttention rejected the oversized metadata with
`Block sparse tensorsforward n-block dimension must be <= 10`. Commit
`8d426b56` bounds that width by the actual sequence block count. The original
failed evaluation and correspondence figures are retained under
`figures/training_evidence/constructed_domain_20260915`; its runtime revision
was `0fb112ca`. This diagnostic used unchanged full source cases and initial
weights; it is not evidence of trained reconstruction or training bandwidth.

The source complete-layout and intrinsic-field lowering still precede these
operations and still expand the virtual domain. These commits remove concrete
downstream expansions; they do not establish that the entire source-to-loss
path is implicit. Full-mixture optimizer throughput remains unmeasured.


The `ec451ae2` evaluation completed all seven source cases, including the motion
case that previously failed FlashAttention. Its shared value-loss output
gradients were finite on all cases. Runtime `c863bc41` then completed all seven
with direct selected-node callers: selected-value SHA256 hashes were unchanged
on all seven, and packing error plus transmitted row/document-identity distances
were zero on all seven. The measured output-gradient L2 norms agree with
`2 * sqrt(document_MSE / valid_scalar_count)` within 5e-7 relative error for
these one-document cases. These measure actual production outputs and shared
losses; they are not optimizer-update or trained-quality measurements.

Encoded metadata was not bitwise identical across those preparations: TinyStories
and Utena changed, with TinyStories also changing by two tokens. Therefore the
comparison receipt explicitly does not claim exact metadata correspondence.
A further source review found a duplicate complete-row FP32 document-energy
reduction in support preparation even though the metric baseline already owned
the complete FP64 target energy. Commit `863345c7` passes that existing compact
energy into the shared support constructor and removes the second full-row
reduction. Document statistics/quotients stay compact FP64; the per-row intrinsic
field explicitly uses its existing FP32 dtype so this change does not double
its storage. Censored field inputs without an existing metric fold supply their
energy through the shared grouped reduction. The measurement now also retains
fingerprints of source geometry, intrinsic field, realized field and parent
relation to distinguish preparation variation from metadata encoding. The
metadata variation's cause is not yet experimentally isolated.

The surviving prefix is itself substantial: the audio case has 92,646 metadata
tokens for 717 constructed coefficient patches; TinyStories has roughly 28,172
metadata tokens for 2,874 patches. Those counts demonstrate that eliminating
the complete decoder body alone does not eliminate complete-domain work. The
source intrinsic/realized field construction and its literal encoding remain
part of the larger unresolved path, alongside eager source layout ownership.


Runtime `e1c1290e` completed the final folded-energy evaluation on all seven
source cases. Selected-value hashes remained identical to `c863bc41`; all seven
packing and transmitted identity distances were zero and all seven shared-loss
output gradients were finite. Actual geometry/field/parent fingerprints are in
its context-sensitivity artifact. This single preparation does not establish
repeatability of encoded metadata; it supplies the missing intermediate evidence
for that follow-up. Artifacts for all four evaluations were copied locally,
SHA256-verified and committed before cleaning their owned remote output folders.
No new full optimizer run was attempted while the known source complete-domain
allocation remains in the training path.


## Explicit domain requests and lost connector ancestry (2026-09-15)

Commit `23bd97c7` replaces the public eager Haar/finite-product compiler entry
points with `src.data.header.lower_task_basis_source_rows(planned, positions)`.
The caller supplies document-grouped source identities explicitly. Haar root,
axis, refinement and synthesis declarations are constructed independently of
coefficient row enumeration, in the immutable `DeclaredCoefficientDomain`;
finite-product lowering uses the same declared-document reduction. The deleted
`compile_explicit_haar_task_basis_layout`, `explicit_finite_product_layout`, and
codec `complete_task_basis_source_layout` have no aliases or fallback paths.
The remaining `complete_source_layouts` caller still requests every position
explicitly; that caller remains a training-path defect, not a sparse result.

Runtime `2a6d1dce` requested the seven complete diagnostic cases through this new
boundary. All seven complete-layout hashes match runtime `0885156a` exactly,
covering source rows, geometry, permutations and CSR. Those timings do not show
a general speedup for asking to enumerate every row: two cases are slower and
Haar retains the explicit request during lowering. The sparse request is the
intended use, and its separate correspondence evaluation is retained.

The first sparse comparison (`5d6adcd1`) exposed two structural differences:

- The generic lowerer inferred maximum refinement depth from the rows it was
  given. An Animatrix selection containing only coarse rows consequently lost
  its declared depth. `681f3742` binds the source-declared stage count directly
  and deletes the row-wide scatter reduction. This defect was exposed by the
  sparse migration; it is not evidence that this field was wrong in every
  former complete-domain execution.
- Source preparation lost coefficient-free connector ancestors: audio retained
  298 nodes where direct requested-row lowering constructed 346, motion had
  16 versus 18, and pulse-echo had 18 versus 20. Pulse-echo retained all 2,304
  coefficient rows and still lost connectors, demonstrating that coefficient
  completeness is not graph completeness.

The connector regression has an exact consolidation provenance. Before commit
`50199501` (2026-09-03, “Collapse coefficient runtime to shared algebra”),
`src/data/basis_rejection.py:select_rows` passed
`close_refinement_node_mask(complete.topology, retained_nodes)` to `select_nodes`.
That consolidation inlined the coefficient-row-to-node projection into the
codec and called `select_nodes` directly, omitting closure. The later sparse
mask deletion preserved that omission until this correspondence measurement
exposed it. This is a concrete example of consolidation retaining a smaller
function body while deleting an essential semantic operation.

Commit `a3ea1074` makes the shared `select_nodes` own ancestor closure before
reindexing. The generic device walk follows actual parent links and preserves
connector nodes; its temporary storage follows the requested paths, not the
complete-node namespace. It uses one ragged allocation extent read and causal
coalescing rather than a complete-domain Boolean mask or inverse table. Source
callers no longer need to remember a separate closure call. The selected
coefficient cost remains distinct from the count of structural nodes.


Runtime `15a2431e` completed the repaired sparse comparison on all seven source
cases. Every compared source identity, row-address, declared-depth, parent,
child, edge-digit and coefficient-node relation has zero unequal scalars and
matching shape. The audio case realizes 346 structural nodes for 4,069 requested
rows instead of enumerating its 4,608,000-row universe; additional PyTorch peak
allocation during that lowering was 1,515,008 bytes. The other cases used
1,216,000–2,470,400 additional bytes. These are allocation increments for the
requested lowerer, with the diagnostic's reference state already resident, not
whole-process memory or training bandwidth.

A second complete-population run at `15a2431e` also matches all seven full
layout hashes from `0885156a`. Thus restoring depth and connector closure has
not changed those complete source declarations. The allocation figure was
published from the retained measurement JSON through the committed production
evaluation publisher (`a918ea64`), not by rerunning model computation.

The next migration must preserve the distinction between request-local
serialization permutations and source-native row identities: the new lowerer's
permutations index its explicit request. Passing those request-local indices to
a source as though they were whole-source ordinals would read the wrong
coefficients. Existing compact selected-value acquisition already retains the
correct `TaskBasisLayoutSelection` source keys. Training must use that same
construction for values, graph fields and metadata; full-domain metric
baselines and source synthesis still need their own correct source-key routing.
`complete_source_layouts` still allocates an all-position request and remains
in training preparation, so the larger dense-domain pathology is not yet fixed.

## Keep loss and model packing on the constructed relation

> “loss etc obvious has to work the same way the data has been constructed,
> trivially by using the same singular header instead of bespoke bs...”
>
> — User, 2026-09-14

The backbone and standalone autoembedding trainers both consume
`task_basis_population_normalized_document_error` from `src/data/header.py`.
For document d its value objective is the sum of squared errors before `c_out`
over its valid constructed coefficient lanes, divided by the int64 count of
those same lanes. Document averaging belongs to the optimizer batch reduction.
No complete-universe denominator or renderer-derived target is substituted.
Task-coordinate reporting remains after `c_out`, aligned through source-authored
complete-row identities.

Commit `aef33269` removes another independent reconstruction of this relation.
Previously multi-source packet packing concatenated every complete target row
layout and its population foreign keys, then gathered selected rows again.
It now packs the existing constructed layouts directly, rebasing their storage
and population keys once. The complete target layout resides in `TaskBasisTarget`
for source-side reporting and acquisition; the neural packet carries only its
namespace cardinality. `task_basis_coefficient_layout`, exported through the
shared header, is the sole binder of projection and population columns. This
removes the duplicate complete-row layout allocation in multi-source packing;
it does not remove complete-source preparation or complete intrinsic fields.

Runtime `15b7ea9b` completed all seven source-wise production evaluations after
this packet change. Packing squared error and transmitted document/row identity
distances are zero, requested-domain correspondence remains exact, and all
normalized output gradients are finite. Observed gradient L2 matches
`2 * sqrt(document_MSE / valid_scalar_count)` within `5.8e-7` relative error.
This measures the actual shared coefficient objective's output gradient, not
full-backbone backward performance or learned reconstruction quality.
Artifacts are retained in `figures/training_evidence/source_side_target_20260915`.

Prefix accounting now separates geometry from fields: audio has 4,610 geometry
tokens out of 92,642 metadata tokens; TinyStories has 26,636 out of 28,172.
Consequently graph fields explain most of this audio prefix, while
geometry dominates this text case. Removing only one of those mechanisms cannot
resolve both costs. The selected identity intervals required by the executable
sequence contract must remain recoverable through any representation change.


Runtime `0795eba9` also completed the actual heterogeneous packet packing path:
seven source packets, 27,086 constructed rows, 7,831,236 complete-domain rows.
All 21 comparisons of rebased complete-row storage keys, projection IDs and
population-sigma foreign keys report zero unequal scalars. Packing took
0.008008 seconds, with 1,220,876,288 additional PyTorch allocated bytes. The
remaining complete graph packing still consumes substantial memory; the small
selected row relation does not make the whole packet sparse. This single
packing observation is neither an optimizer-update timing nor a before/after
speedup measurement. The JSON, figures and log are retained under
`figures/training_evidence/constructed_packet_packing_20260915`.


## Stop carrying the source graph through neural packet packing

The 1.22 GB packing allocation came from `pack_product_refinement_indices`
inside `pack_basis_encoder_packets`. `PackedBasisGraphField` carried an entire
`ProductRefinementIndex`, so concatenating two float fields also concatenated
parents, CSR child relations, mixed-radix edge digits, and complete coefficient
ownership. The executable SML instead declares a graph field as ordinary float
rows and document offsets. RVQ and its losses need those boundaries, not the
source graph. The estimator needs induced causal events and separately held
targets, not a second complete graph in the model packet.

Commit `7a68504c` changes the shared field product to those literal operands.
Packet construction derives the estimator relation while it has the source
index. Neural preparation prefixes its actual encoded geometry onto these
already constructed events. Packing concatenates field sequences, estimator
events and target columns; source graph coordinates remain source-side. Complete
row, root and node namespace sizes remain scalar packing operands for selected
row foreign keys. The unused complete-layout branch of `epsilon_row_pdf`, which
allocated a full node-priority table, is deleted; its live source caller already
uses the shared affine row-segment reduction.

Commit `2bfa9811` further removes complete-node event scans from the sole estimator
inference reduction. Only coefficient owners and candidate parents can contribute
an event. Their ordered union preserves the cumulative event counts and parent
boundaries exactly; zero-event nodes contribute nothing. The existing coefficient
prefix now supplies both local row ordinals and parent visibility limits instead
of three equivalent prefix reductions. Neither change removes field values,
negative support outcomes, rate observations, or estimator losses. Complete-source
layout preparation and complete field acquisition are still upstream work.

The before (`92a1c2c8`) and after (`709559c7`) production evaluations completed
all seven sources. All 19 recorded source/estimator-event/target columns per
source have identical SHA-256 hashes: 133 byte-identical column comparisons.
This includes induced query coordinates, parent K/V boundaries, field values,
critical-epsilon targets and rate targets. Heterogeneous packing also has zero
unequal scalars across all 21 coefficient foreign-key and 49 estimator relation
comparisons. The existing row-identity/patch measurements remain zero and shared
coefficient-loss output gradients remain finite.

The same seven-packet observation reduced additional PyTorch peak allocation
from 1,220,876,288 to 81,431,552 bytes (about 15 times lower), and packing time
from 0.007700 to 0.005280 seconds. These are single synchronized packing
observations, not a repeated throughput benchmark or optimizer-update timing.
The remaining allocation still includes complete field values. The full-source
preparation caller continues to enumerate the domain before selection and
remains the main obstacle to the restored 320/640-document workload. There is
still no successful restored-mixture optimizer update establishing the requested
training bandwidth. Evidence, comparison JSON and figures are retained under
`figures/training_evidence/graph_boundary_before_20260915` and
`figures/training_evidence/graph_boundary_after_20260915`.

## Remove depth scans and host waits from support propagation

`critical_refinement_field` scanned the whole node-stage column at every depth,
materialized a `nonzero` child list, gathered values and parents, and scattered
maxima. Boolean ancestor closure repeated the same depth loop; combining
mandatory and requested closure also ran two closures in succession. The stage
scan entered this file in `fad2e4c42` (2026-08-26, generalized causal refinement),
and `c002324c8` subsequently centralized the empty-safe maximum-depth host read.
The problem was the execution algorithm, not arbitrary support rank.

`53ceeb1c` replaces both reductions with the shared header's
`refinement_subtree_maximum`. Every original leaf starts one device lane.
Its completed maximum is atomically contributed to its parent, then the lane
decrements the parent's remaining-child count. Only the last child continues
from that parent. Every edge is visited once; no lane spins waiting for another block, and no
host depth read, per-stage `nonzero`, or host stage barrier remains.
The leaf predicate reads immutable CSR offsets, not the mutable completion
counter, so a late-starting internal-node lane cannot duplicate a continuation.
The continuation uses int64 node positions (`4e17f62f`). Boolean closure uses
integer atomics and restores Boolean storage at the boundary.

The completion counter uses GPU-scope acquire/release atomics after publishing
the parent maximum; the continuing lane bypasses L1 for that completed value.
These memory-order and scope operands are explicit in the kernel. Their API
semantics are documented by Triton's
[atomic_add](https://triton-lang.org/main/python-api/generated/triton.language.atomic_add.html)
and [atomic_max](https://triton-lang.org/main/python-api/generated/triton.language.atomic_max.html).
This is a work-completion reduction over the existing forest, not an activation
checkpoint, chunk scheduler, or change in field targets.

Preparation profiling is opt-in only in `measure_task_basis_conditioning.py`
(`--profile-preparation`). It retains operator counts, CPU/device time and
allocation aggregates for the actual source preparation, without inserting a
profiler or instrumentation into ordinary optimizer steps. Its timings include
observer overhead and possible first-use compilation; they are not training
bandwidth claims.


The opt-in baseline profiler itself exposed an observation cost. At process
elapsed 8:07, an external `py-spy` sample placed its main thread in
`FunctionEventAvg.add` recursively computing `device_time_total` and
`self_device_time_total` during `key_averages`; RSS was 24,485,464 KiB. An earlier
sample was in `_parse_kineto_results`. This was after audio source preparation
had completed, not an optimizer update or an idle GPU job. The stack is retained
with the baseline artifacts. The diagnostic now reduces raw Kineto events once
by `(device type, operation name)`, retaining call counts and event durations.
It does not construct the recursive event tree or attribute every memory event
to all containing scopes. Memory-event capture is also removed from that
observer; normal packing peak allocation still uses the separate CUDA allocator
measurement. CPU operation counts remain comparable; raw device-event durations
are not presented as the former inclusive per-operator device-time statistic.

`06028ec6` additionally retains the already computed mandatory-row floor in
`LogEpsilonRateCurve` and deletes its second graph closure/count reduction.
Rate-coordinate row ownership uses the known level extent instead of a device
counting read. Estimator layout preparation initializes a document column from
an expanded device scalar and allocates from its existing row shape, removing
scalar extraction from `torch.full` and `new_empty`. No support normalization or
rate-target definition changes.

The first revised run (`8c6a81aa`) and final run (`fdae53b2`) completed all seven
sources. Against `9fd5f100`, all 133 recorded source, field, estimator-event and
rate-target columns have identical hashes; output-loss gradients remain finite.
The final diagnostic observes 300 fewer `cudaStreamSynchronize` calls and 142
fewer `aten::nonzero` calls across the seven preparations. For example, TinyStories
changes from 110 to 80 stream synchronizations and 37 to 23 `nonzero` calls;
Animatrix changes from 312 to 277 and 106 to 89. These totals include all source
preparation operations and are not counts per optimizer update.

Final raw device-event duration for the new subtree kernels is 12–318
microseconds per source case, including that source's float and Boolean
reductions. No isolated old-kernel timing was collected, so these durations do
not establish a numerical kernel speedup ratio. Ordinary backbone training is
still unverified on the restored full mixture.

The large audio outlier remains: final preparation records 30,209 stream
synchronizations, 12,652 `nonzero` calls and 2,080 `unique_dim` calls. In the first
revised run, CPU stream-wait durations summed to 58.8 seconds. This preparation
launches over 500,000 CUDA kernels; it is dominated by work outside the now-small
subtree reduction. Source review also finds that the complete-value cover loop
calls audio request compilation and source-position acquisition again for each
cover when terminal source-form retention is false; its true branch reuses
retained PCM. That couples presentation retention to acquisition reuse. The
relative contributions of request compilation, source I/O and repeated pyramid
execution still need direct source-stack attribution; the operator counts alone
do not distinguish those callers.

Raw profiler aggregation takes roughly 0.02–0.13 seconds for the six other
sources and 22.6 seconds for audio's large event stream. A retained 10-second
external sample in the final run captured profiler completion/aggregation,
not the acquisition loop; it is named `profiler-completion-stacks.json` for that
reason. It is not evidence assigning the source bottleneck to a particular
caller. The final observer releases raw profiler storage before model execution.

All three runs, logs, comparisons and figures are retained under
`figures/training_evidence/subtree_reduction_{before,after,final}_20260915`.
The source layout's unconditional all-position request and complete field
acquisition remain unresolved, alongside the measured audio preparation
outlier. The goal is not complete.

## Remove repeated finite-product identity work

The finite-product selector first coalesces ancestor requests by the complete
`(root, stage, coordinates)` key and reduces their activation ranks once.
`_compact_emission_closure_nodes` then repeated a wide uniqueness operation and
minimum-rank reduction for each emission. At fixed stage, lookup on the source's
distinct ordered coordinate axes and mixed-radix composition is injective.
Filtering that already-coalesced relation cannot introduce a duplicate, and
its root/local-ordinal order is preserved. The second grouping therefore had
no semantic work to perform. It was introduced by `ce1f38f10` (2026-09-03,
“Factor repeated coefficient segments across roots”) and extended with the
inverse/minimum reduction by `3ef8702c1` (“Unify compact coefficient selection
and edge inference”).

`58d1297f` deletes that regrouping and computes present membership once for the
three aligned output columns. The essential initial ancestor coalescing remains.
Runtime `532e9654` preserves all 133 recorded source, field, event and target
columns across seven sources. Audio's `unique_dim` count falls from 2,080 to 72,
`nonzero` from 12,652 to 8,636, and stream synchronizations from 30,209 to 14,385.
Profiler start/stop log timestamps put that audio preparation at approximately
45 seconds versus 79 seconds in the retained baseline. These are profiled
preparation intervals, not optimizer-update times.

`55a54bd3` gives the sole finite-product value index source-authored contiguous
run/generator offsets. Value requests now unique scalar generator storage
positions and recover the same run/repeat columns, replacing the remaining
per-request pair-key sort. The allocation measure is updated for the scalar
keys and their temporary storage. Its duplicated variable-radix composition
helper is deleted in favor of the shared `mixed_radix_ordinals` implementation.
`8185a986` omits empty emission relations before axis lookup and row publication;
mandatory nonempty emissions and coefficient rows are preserved.

Runtime `9d95cab0` again matches all 133 construction-column hashes, with finite
loss gradients. Audio now has one `unique_dim` call (the shared initial ancestor
coalescing), 13,990 stream synchronizations, and 8,636 `nonzero` calls. Recorded
CPU stream-wait duration is 24.7 seconds versus 57.4 seconds in the baseline.
The total profiled preparation remains roughly 44 seconds, so the scalar-key
change alone does not solve the remaining work. The live source still issues
about 488,000 CUDA launches in that preparation. All four Haar cases retain
their prior operation counts; motion and pulse-echo also remove their redundant
wide uniqueness calls and preserve their fields and row identities.

Artifacts are retained under `figures/training_evidence/emission_injection_20260915`
and `figures/training_evidence/generator_storage_20260915`. The latter includes
`comparison.json` against the preceding `fdae53b2` baseline. The remaining source
cost needs caller attribution, and no restored-mixture training throughput or
reconstruction-quality result is claimed by these preparation diagnostics.


## Constructed loss authority and external source attribution

The backbone and standalone autoembedding trainers both consume
`task_basis_population_normalized_document_error` through `src/data/header.py`.
Its normalized execution contains the constructed target, prediction, valid
lanes and document ownership. Counts come from that packet. No complete-domain
expansion is required by this coefficient loss. Complete-source reporting and
support-significance preparation remain separate costs upstream.

Revision `05287609` removes the support objective's inline lane-mask construction
in favour of `live_scalar_mask`, and hoists invariant target squares and absolute
values out of its epsilon loop. It preserves the support gates, population law,
STE and document reduction. The affine correspondence evaluator now uses the
header's masked float64 row-error reduction instead of an unmasked rectangular
sum. Revision `e2a31f30` adds observations of the actual shared support objective
and its output gradients to the existing conditioning evaluation.

The external stack capture at runtime `9d95cab0` completed all seven source
cases without PyTorch event profiling. Its retained stacks contain 2,045 samples
inside source preparation: 1,062 at selection and 950 at complete-value
preparation. Inclusive samples include 723 at finite-product layout selection,
608 at audio materialization and 478 at audio PCM request compilation. These
are sampled caller attribution, not independent additive kernel timings or
optimizer-update measurements. Both selection and complete-value acquisition
remain material costs. Raw stacks, results and per-frame counts are retained in
`figures/training_evidence/source_call_attribution_20260915/`.

The follow-up evaluation at runtime `4dba003d` completed all seven original
source identities. Signal hashes are unchanged; both coefficient and support
objectives have zero nonfinite output-gradient scalars in every case. Support
output-gradient L2 norms range from 0.0181 to 0.1180. Packing and decoded row/
document correspondence errors remain zero. This is an initial-checkpoint,
source-wise diagnostic, not optimizer training or evidence of reconstruction
recovery. Results, comparison, figure and verified remote SHA-256 receipt are
retained in `figures/training_evidence/constructed_loss_authority_20260915/`.

## Repeated generator ownership and empty audio intersections

Source review of the externally sampled callers found two further regressions:

- `3ef8702c1` placed the affine-generator root membership calculation inside
  every emission lookup. All emissions of that generator have the same root
  membership. `52413dc1` and `ab763ebc` restrict the already selected ancestor
  closure once per generator, preserving sorted identities and activation
  ranks; emission lookups then select their stage and exact coordinate axes.
  Mandatory stage-zero emissions retain their existing construction.
- `0c75b0979` introduced audio request traversal over every source template and
  every active pyramid batch. Empty intersections still built leaf ranges,
  window metadata and downstream analysis work. `1190cfd7` omits an empty
  intersection immediately and omits templates with no requested leaves.
  Window records carry explicit source-template identities, so removing an
  empty record does not renumber any source or coefficient identity. The empty
  request remains an empty int64 source-position relation.

These changes retain the authored sources, requested coefficients, analysis,
selection PDF and loss operands. They do not resolve complete-source expansion.

The generator-only run at runtime `ef49d4db` preserves all 140 observed source,
selected-value, event and target columns byte-for-byte against `9d95cab0`.
Audio launches fall from 487,671 to 470,125, but stream synchronizations rise
from 13,990 to 14,171 because each generator now performs its own restriction.
Profiled audio preparation remains approximately 45 seconds. This is a
reduction in repeated kernels, not a demonstrated elapsed-time improvement;
the extra synchronization remains work to remove. The corresponding raw
profile, figure and verified artifacts are in
`figures/training_evidence/generator_closure_20260915/`.

Omitting empty intersection bodies at runtime `e444ce66` preserves all 140
columns and removes another 2,694 audio launches (470,125 to 467,431), but leaves
14,171 stream synchronizations and approximately 45-second profiled preparation.
The empty-body check comes after the synchronizing Boolean selection, explaining
why it does not remove discovery cost. Artifacts and the verified receipt are in
`figures/training_evidence/nonempty_audio_requests_20260915/`.

Revision `dbc9b92b` replaces that Cartesian discovery with a stable grouped join
of the actually present source-template and pyramid-batch identities. It binds
one batch identity per active generator, sorts scalar pair keys, and transfers
compact active spans once per request. Within each span, generators retain their
original increasing order; source-template and batch traversal retain their
previous order. These keys enumerate source execution relations, not coefficient
addresses or Morton ancestry. Only present spans reach leaf/window construction.

The next independent duplication is in emission extents. `6eb9103a7` constructed
an extent tensor from host axis shapes inside coordinate lookup; the selection
helper also rebuilt that same vector. The compiled shared row index already
stores these extents. `d90de71c` passes its exact emission row to both selection
and node unranking, eliminating both repeated host-to-device constructions.
There is no new extent table, cache or alternative unranking law.

The present-pair join at runtime `d7a424ee` preserves all 140 columns. Compared
with `e444ce66`, audio `nonzero` calls fall from 8,817 to 4,776 and stream
synchronizations from 14,171 to 10,272. Accumulated CPU stream-wait time falls
from 25.908 to 17.604 seconds; profiled source preparation falls from about
45 to 35 seconds. CUDA launches fall from 467,431 to 448,007. The image, motion
and pulse cases retain their operation counts. These are single matched
source-preparation observations, not completed optimizer-update throughput.
The local verified evidence is in
`figures/training_evidence/present_audio_join_20260915/`.

The final shared-extent run at runtime `90719500` preserves all 140 observed
construction, selected-value, event and target columns byte-for-byte against
`9d95cab0`. Both coefficient and support output gradients remain finite in all
seven source cases. Relative to that starting revision:

| Audio preparation measure | Before | After |
| --- | ---: | ---: |
| Profiled preparation interval, approximately | 44 s | 25 s |
| Stream synchronizations | 13,990 | 6,115 |
| Accumulated CPU stream-wait time | 24.704 s | 8.098 s |
| `aten::_to_copy` calls | 5,304 | 1,218 |
| CPU time within `aten::_to_copy` | 8.907 s | 1.119 s |
| `aten::nonzero` calls | 8,636 | 4,776 |
| CUDA kernel launches | 487,671 | 448,007 |

The extent change alone removes 4,157 stream synchronizations from the
present-pair revision (10,272 to 6,115), without changing its launch count.
Motion synchronizations fall from 183 to 163 and pulse from 197 to 173;
Haar operation counts are unchanged. Times are single profiled observations;
inclusive CPU operator times must not be added to stream-wait time.

Results, comparison, figure and verified remote SHA-256 receipt are retained
in `figures/training_evidence/shared_emission_extents_20260915/`. This establishes
less preparation work on the original cases. It does not establish an optimizer
update under one second, a successful restored-mixture training update, or image
reconstruction recovery. Complete-domain preparation remains unresolved; the
remaining 4,776 audio `nonzero` calls and repeated complete-value analysis are
further source-side work to remove.

## Stage spans and repeated pyramid copies

The remaining emission helper still selected its stage with a separate
`nonzero` for every emission. `09f7d244` and `6f814cde` stably order the selected
ancestor relation by stage once, retaining the original root/coordinate order
within each stage. Each generator obtains stage boundaries with `searchsorted`
against the declared stage domain, then emissions consume ordinary slices.
Stage-zero mandatory construction is unchanged. This removes repeated dynamic
stage filtering; coordinate-axis membership still uses exact present selection.

The shared forward pyramid introduced by `0c75b0979` cloned each result of
`index_select` before modifying it. `index_select` already owns a new value
buffer. Its inverse repeated the same copy. `069e701a` removes both redundant
clones and computes each axis's paired child indices once outside the branch
loop. The same shared butterflies, orientations, source positions and synthesis
order remain in use. No alternative transform or source-specific family is
introduced.

At runtime `80f93e4b`, stable stage spans preserve all 140 observed columns.
Audio `nonzero` calls fall from 4,776 to 2,768 and stream synchronizations from
6,115 to 4,288; profiled preparation falls from about 25 to 20 seconds. CUDA
launches fall from 448,007 to 438,384. Explicit contiguous coordinate-column
views replace the previous gathers, so aggregate clone counts rise; this is
not a claim that all copies were removed. Motion synchronizations fall from
163 to 154 and pulse from 173 to 163. Verified artifacts are retained in
`figures/training_evidence/stage_spans_20260915/`.

At runtime `857aca69`, the pyramid cleanup preserves all 140 columns and finite
coefficient/support output gradients in all seven source cases. Audio clone
calls fall from 53,280 to 19,682, and `cudaMemcpyAsync` calls from 49,861 to
16,263: 33,598 redundant copies removed. Reused pair indices remove another
2,540 `index_select` calls and CUDA launches. The rounded profiled preparation
interval remains approximately 20 seconds, so this is demonstrated removal of
work without a further elapsed-time speedup claim. Forward-path evidence and
verified hashes are retained in
`figures/training_evidence/pyramid_value_reuse_20260915/`; inverse synthesis is
being exercised separately through the normal checkpoint evaluation path.

The first ordinary checkpoint evaluation exposed a configuration inconsistency
before inverse synthesis: `joint_layout_population_20260915.json` narrowed the
diagnostic identities in `4e9f37d7` but inherited the full training presentation
identity lists. The dragon artifact request therefore contained five identities
absent from the declared evaluation population. Its `KeyError` is retained in
`figures/training_evidence/pyramid_reuse_evaluation_20260915/run.log` with a
verified SHA-256 receipt. The diagnostic now imports a separately authored
presentation fragment naming exactly its seven existing evaluation identities.
It retains the selection, source records, source distributions and model defaults;
it does not change the training corpus or establish joint-training acceptance.

The corrected presentation run reached and retained all four image sources,
then failed in the shared coefficient histogram relation because audio source
identities were on CPU. `6d7b0a764` routed the audio accumulator directly to the
donor schedule, bypassing the device-aligned `FiniteProductSourcePlan` identity
field retained by the consolidation. The accumulator now reads
`source_plan.source_identities` once for every source. It does not repair device
placement inside individual metric functions or add a source-specific metric.
The failed traceback and 16 actual image artifacts have verified local copies;
the receipt is in
`figures/training_evidence/pyramid_presentation_evaluation_20260915/`.

The next ordinary evaluation completed source-form publication for all seven
sources, including finite-product inverse synthesis, but failed while writing
the member report. Image conditioning is intentionally undefined for a
singleton population. The shared metric receipt counted it as undefined, while
the retained-column serializer introduced in `65f97f1cc` passed its NaN directly
to strict JSON. The shared serializer now emits `null` for undefined retained
values, preserving every row coordinate and the existing undefined count.
It does not turn undefined conditioning into zero or change losses. The failed
report log and completed artifacts are retained under the
`initial_constructed_identity_20260915` suffix, with a verified receipt in
`figures/training_evidence/constructed_identity_evaluation_20260915/`.

The final ordinary evaluation at runtime `8271d192` completed successfully for
all seven source identities. It retained eight JSON reports, sixteen image
artifacts and nine audio/video artifacts; all 34 remote files including the log
match their local SHA-256 receipts. Every primary coefficient metric value is
finite. The only undefined secondary metric is the cross-image color-histogram
conditioning statistic, once for each of the four singleton image populations;
its retained value is `null` and its undefined count remains one.

Tesseract ran on the TinyStories target and reconstruction without timeout, but
recognized no characters in either. The authored target is 512 by 192 pixels;
this sampled case supplies no parsable target string, so character error is
undefined, not successful OCR recovery. This is an initial-checkpoint evaluation,
not a training comparison. The successful reports and artifacts use the
`initial_metric_serialization_20260915` suffix; the verified receipt and metric/
OCR audit are in `figures/training_evidence/metric_serialization_evaluation_20260915/`.
Full restored-mixture optimizer training and the subsecond-update target remain
unproven, with complete-domain expansion still unresolved.

## Rejected descendants in neural graph-field metadata

The shared packet builder still sent full-source intrinsic and realized edge
fields into RVQ, even though the literal selection rule omits rejected
descendant intervals before embedding and attention. `351e9337` projects both
fields onto the already constructed accepted-parent frontier. Negative immediate
frontier labels remain; exact critical-epsilon targets, source RMS, population
preconditioning and coefficient selection remain unchanged. RVQ reconstruction
loss consumes that same projected field product. Original edge namespace size
is now explicit as `edge_count`, rather than inferred from field length.

At runtime `5bf7a544`, all 126 source/estimator columns outside the intentionally
projected fields remain byte-identical. Every projected intrinsic value matches
its exact estimator target with zero squared error; every realized frontier
label matches with zero unequal scalars. Both coefficient and support gradients
are finite, and all packed row and estimator correspondence distances are zero.

| Source | Full source edges | Presented frontier edges | Metadata tokens before | After |
| --- | ---: | ---: | ---: | ---: |
| Dragon Haar | 23,040 | 9,936 | 18,906 | 18,704 |
| TinyStories Haar | 97,920 | 12,484 | 28,172 | 26,834 |
| Animatrix Haar | 1,526,229 | 4,860 | 24,423 | 650 |
| Utena Haar | 1,553,242 | 13,336 | 44,458 | 20,398 |
| Audio chirplet | 5,633,680 | 1,173 | 92,642 | 4,630 |
| Motion chirplet | 48 | 34 | 668 | 668 |
| Pulse echo | 18 | 18 | 662 | 662 |

This is a correction to the neural field domain, not a claim that changing
initial-checkpoint outputs improves reconstruction. Geometry/ordering metadata
still dominates several image contexts, and complete source preparation still
materializes its full target authority. Neither issue is solved by this packet
projection. Verified results and the comparison are retained in
`figures/training_evidence/frontier_metadata_20260915/`.

### Constructed-data loss ownership review

Source review at `e3f8aff0` confirms that both training entry points import
`task_basis_population_normalized_document_error` from `src/data/header.py`.
Its implementation in `task_basis_document_execution.py` consumes one
`TaskBasisNormalizedSpanExecution`: aligned normalized predictions and targets,
plus the constructed packet's valid scalar counts and document ownership.
The live-scalar denominator is reduced from that packet. It does not expand
the complete source domain or invent a target ordering.

The decoder unpacks using `prepared.patches.row_patch_positions` and
`row_slots`, retaining `prepared.layout`. The backbone trainer binds its
constructed target values to that output layout. The support-energy objective
uses those same patch owners and patch document IDs; task-coordinate reporting
applies the packet's matching population sigma through the shared header.
Normalized-coordinate training error and error after `c_out` intentionally
measure different coordinates, as specified in the normalization authority.

This review required no new loss implementation. The retained seven-source
frontier diagnostic above provides correspondence and finite-gradient evidence,
not successful full-mixture training. Complete-domain expansion remains in
upstream source preparation; moving or duplicating it inside loss construction
would repeat the defect rather than remove it. No runtime was executed for this
documentation-only review.

### Exact interval gaps remove repeated absolute-address context

Revision `244b783f` (runtime `ca8066ed`) changes the shared ordering payload
from absolute `(start, count)` pairs to `(gap from previous end, count minus
one)` pairs. The previous end resets per document. The same geometry owner
decodes a document-local prefix sum; payload version 3 is explicit in the
ordering record and executable SML parse. No source rows, patch slots, Morton
schedules or datasets were removed. The existing integer RVQ codec remains the
single exact transport implementation.

The absolute-pair construction dates to `a5c7b506`; `f4a5e321` packed seven
pairs per descriptor but retained repeated large absolute starts. The pinned
codec transmits nonzero residual values as signed variable-length digits, so
those magnitudes consumed literal attention context.

The existing seven-source conditioning diagnostic completed at `ca8066ed`,
against the same initial checkpoint and evaluation configuration as
`5bf7a544`. Geometry token counts were:

| Source | Absolute pairs | Gap pairs |
|---|---:|---:|
| Dragon | 18,544 | 10,877 |
| TinyStories | 26,634 | 16,571 |
| Animatrix | 570 | 570 |
| Utena | 20,182 | 14,428 |
| Audio | 4,606 | 3,952 |
| Motion | 660 | 657 |
| Pulse echo | 654 | 654 |

All seven decoded selected-ordinal and document distances were zero. All 133
source/estimator column hashes compared unchanged, as did the seven complete
selected-signal hashes. Coefficient and support output gradients remained
finite. Heterogeneous packing correspondence remained exact. Five remote
artifacts/logs were copied locally and SHA-256 verified; evidence is retained
under `figures/training_evidence/interval_gaps_20260915/`.

This establishes reduced neural context and preserved correspondence, not a
measured optimizer throughput gain or trained reconstruction recovery. The
initial model's predictions change with the revised exact metadata encoding.
Complete-domain preparation remains unresolved.

A separate source finding in pinned `de_fault_transformer` revision
`401707ffd9043257d8af50fc27628d7dcee1c948` is
`IntegerMetadataRVQ._learned_stages`: nearest-codeword selection materializes
the broadcast difference of shape `[descriptor rows, codebook size, descriptor
width]`, then squares and reduces it. The production geometry configuration is
2,048 codewords and 16 lanes per stage. This is an allocation to remove in the
dependency owner, not by introducing a local competing codec. Its contribution
to update latency has not yet been isolated or corrected.

### Remove the RVQ broadcast-distance allocation in its dependency owner

`de-fault-transformer` revision
`2545405ee7e01c982a2d49413806833579a5c071` replaces the broadcast difference in
`IntegerMetadataRVQ._learned_stages` with native direct `torch.cdist` followed
by the same hard argmin. Descriptor lanes are reduced inside the distance
kernel rather than retained in a `[rows, codewords, lanes]` tensor. The direct
mode avoids cancellation from the squared-norm/matrix-product identity. The
distance operand is detached: the selected-atom fit remains differentiable,
while discrete argmin never provided a gradient. There is no attn_demo-local
codec copy, new backend selector, or altered model configuration.

Attn_demo commit `5b89d496` pins that dependency in both project and lockfile.
The existing conditioning diagnostic now measures synchronized wall time and
additional peak allocation around production metadata encoding. Those calls
exist only in the diagnostic, not either trainer. The before/after runtime
revisions are `d3037a62` and `55946f6c`; both use the same seven-source config,
initial checkpoint, and exact interval-gap encoding.

| Source | Peak bytes before | Peak bytes after | Seconds before | Seconds after |
|---|---:|---:|---:|---:|
| Dragon | 83,799,040 | 8,715,264 | 0.1309 | 0.1220 |
| TinyStories | 118,378,496 | 12,224,512 | 0.0615 | 0.0633 |
| Animatrix | 5,135,872 | 965,120 | 0.0835 | 0.0859 |
| Utena | 84,904,448 | 8,879,104 | 0.0614 | 0.0626 |
| Audio | 21,562,368 | 2,222,080 | 0.0610 | 0.0613 |
| Motion | 4,940,800 | 770,048 | 0.0702 | 0.0701 |
| Pulse echo | 4,909,568 | 738,816 | 0.0606 | 0.0605 |

The large cases remove about 90% of this stage's peak allocation. These single
timing observations establish no material latency gain. They isolate an
allocation defect rather than explain the full slow update.

All seven selected-signal hashes, source fields, and epsilon/rate target hashes
remain unchanged. All decoded selected-ordinal/document distances are zero;
coefficient and support output gradients are finite. Literal token hashes match
for Dragon and TinyStories but differ for the other five cases: direct
Euclidean reduction is not bitwise identical to the former float32 squared-mean
reduction. Exact residual framing still recovers the row identities. Some
geometry token counts change, so seven sequence-position columns rebase in four
cases; these are not changed source identities or target labels. Initial model
outputs consequently are not bitwise identical. The evidence does not isolate
which differences are reduction rounding versus resulting argmin ties.

Both runs completed. Their ten remote artifacts/logs were SHA-256 verified and
retained under `figures/training_evidence/metadata_distance_before_20260915/`
and `metadata_distance_after_20260915/`; the latter includes installed Git
dependency provenance and the comparison. Complete-domain support/metric
preparation still blocks full training, and no OCR recovery or optimizer
throughput claim follows from this diagnostic.

### Consume constructed order directly and end completed graph ownership

Commit `1d21053e` (runtime `9c23192b`) removes two cancelling order changes.
Both mandatory masks and coefficient log-support values were already in the
serialized coefficient-node incidence order. Their callers scattered them to
source order with `source_order_values`; the immediate consumers gathered them
back with the same permutation. The shared consumers now accept their original
serialized operands. The unused conversion helper and header exports are
deleted. Neither source identities nor graph ordering changes.

The seven-source conditioning run retains all 133 observed source/estimator
columns exactly. Its preparation profile removes the corresponding
`index_copy_`, `index_select`, and `empty_like` calls: one of each per Haar case
inside the profiled window and two per finite-product case. Haar's initial
mandatory-layout construction happens before that window. This verifies removed
work, not a material latency improvement. Evidence is in
`figures/training_evidence/direct_coefficient_order_20260915/`.

Commits `614ff6e3` and `9e5a54c7` then replace
`TaskBasisSourceDocuments.complete` with the existing `TaskBasisLayoutSelection`
product, named `acquisition_rows`. The only post-preparation consumer of the
complete object needed its row relation and serialized-to-source positions for
later value acquisition. `_source_acquisition_rows` now owns that projection
for both estimator preparation and retained acquisition. The complete topology,
critical field, and support statistics are no longer retained through that
training product. Target rows and their preconditioning remain unchanged.

At runtime `ea17b226`, the existing diagnostic counts unique physical tensor
storages across its immutable products. The following bytes belonging to the
complete layout are absent from the prepared product:

| Source | Complete-layout bytes no longer retained |
|---|---:|
| Dragon | 2,568,624 |
| TinyStories | 10,319,440 |
| Animatrix | 160,675,212 |
| Utena | 163,281,008 |
| Audio | 540,321,556 |
| Motion | 103,450 |
| Pulse echo | 20,548 |
| Total | 877,289,838 |

All 133 observed source/estimator columns, seven selected-signal hashes, and
seven metadata-token hashes match `9c23192b`. Selected ordinal/document
correspondence is exact and coefficient/support output gradients are finite.
Both runs completed; their ten remote artifacts/logs were copied and SHA-256
verified. The retention evidence is in
`figures/training_evidence/source_graph_release_20260915/`.

The storage number measures ownership removed from the prepared immutable
product, not a measured process-memory drop: this diagnostic's evaluation
session separately retains complete layouts for its reference comparisons.
It also excludes additional critical-field storage from the old complete
document object. Full training still creates complete layouts eagerly before
preparation, so neither this ownership correction nor the eliminated swizzles
establishes a successful optimizer update or resolves its peak allocation.
