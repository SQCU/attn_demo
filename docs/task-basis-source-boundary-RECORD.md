# Task-basis source boundary RECORD

## R83 — 2026-09-01 — isolated Haar autoencoding training evidence

> “catastrophic slowness can be fixed later after first measuring whether
> images autoencode in any spatially aware metric and any channel distribution
> aware metric (rather htan doing nothing, or regressing in all cases, or no
> longer being able to learn to autoencode text in the same images as
> textures)”
>
> — User, 2026-09-01

Run evidence — the isolated Haar Dragon regression configuration
`sit_haar_dragon_task_basis_autoencoding_regression_20260901_10min_h200_r5`
executed one 640-document optimizer update on ws-1 from committed revision
`2b556456adf41e28259ec608c2a51e5aa7ad28cb`. The measured throughput of
`0.8867609094745404` documents per second gives 721.727799638 seconds inside
the update; recorded training time at the middle checkpoint was
722.7115133720217 seconds. The evaluation revision
`deefec96f2d2be8d42161106c95a605a30f1fa13` corrected only the evaluator's
access to the canonical population selection relation and evaluated the
immutable initial, middle, and final checkpoints against the same six fixed
source identities, uniform complete-row PDF, 4,096-row budget, and replay
seed.

The spatially aware metric,
`error_after_orthonormal_haar_2d_inverse_synthesis_raster_amplitude_mse`, fell
from 0.3274309334 initially to 0.2474909983 at the middle checkpoint and
0.2515190021 finally: reductions of 24.4143% and 23.1841%. Every one of the six
documents improved at both trained checkpoints. Primary coefficient MSE moved
nearly identically, from 0.3274266249 to 0.2474869902 and 0.2515149334.

The channel-distribution-aware scalar-lane coefficient-histogram KL fell from
2.9053062459 initially to 2.3275206398 at the middle checkpoint and
2.3409525047 finally: reductions of 19.8873% and 19.4249%. Thirteen of eighteen
document/lane populations improved at middle and fourteen of eighteen at
final. Its variance increased from 0.8404305923 to 1.5742486415 and
1.9640477437, so the mean improvement is not a claim of uniform lane quality.

Interpretation boundary — this run establishes that the current shared Haar
path executes and responds to optimization in both requested metric spaces. It
does not establish visually faithful autoencoding: the retained representative
reconstruction is still dominated by periodic block structure after one
optimizer update. The fixed representative target contains no readable text,
so the run cannot support a claim about jointly reconstructing text and
texture. Catastrophic throughput is recorded, not diagnosed here. This is a
single-source development diagnostic and is not four-source joint acceptance.

Evidence is retained under
`figures/training_evidence/sit_haar_dragon_task_basis_autoencoding_regression_20260901_10min_h200_r5`.
No test or fixture was created and pytest was not invoked.

## R82 — 2026-09-01 — direct plural Haar layout lowering

Implementation evidence — `compile_haar_task_basis_layout` now constructs one
document-major ragged coefficient-address relation, refinement-coordinate
relation, rebased causal-root relation, and geometry relation directly from the
plural source-shape operand. It calls `lower_declared_document_layout` once.
Haar address width remains four, refinement rank remains two, root ordinals
restart within each document, coefficient root positions are rebased by packed
root offsets, temporal keys remain the ordinary empty product, and mandatory
stage-zero rows retain their input-to-serialized alignment.

The former `_haar_document_layout_operands` constructed a complete singleton
`ExplicitCoefficientDocumentLayout`, `TaskBasisGeometryLayout`, and
`PackedCausalRootSpans` for every document only to unpack and concatenate them.
It is deleted. Its sole repacking operations,
`pack_explicit_coefficient_document_layouts` and
`pack_task_basis_geometry_layouts`, are deleted from `document_lowering` and
the signal-processing header. The now-unreferenced
`pack_geometry_payload_row_documents` helper is deleted as well;
`concatenate_geometry_payload_rows` remains because it combines distinct
geometry relations within already-packed finite-product documents.

Evidence boundary — exact-name searches, caller inspection, and diff checks
only. Source and configuration were not executed, no test or fixture was
created, pytest was not invoked, and no runtime or numerical-equivalence claim
is made.

## R81 — 2026-09-01 — one bounded coefficient-value materialization authority

Implementation evidence — `TaskBasisValueMaterializationAuthority` composes
the packed encoder packet's selected conditioning rows with the sole packed
complete-row source route. Both singleton source preparation and heterogeneous
microbatch packing produce that same product. The former union-shaped
materializer over `PreparedTaskBasisAutoencoding` and
`PreparedTaskBasisMicrobatch` is deleted; every consumer passes the authority
itself. The source-case acquisition operation is private to the integration
module and no longer presents a second public materializer.

The authority retains only budget-selected conditioning rows, not a complete
coefficient tensor. A bounded request overlays those rows by stable complete
storage identity and sends only absent positions to source acquisition.
Training decoder targets use this operation directly. Checkpoint evaluation
now folds each acquired decoder target span into its complete zero baseline,
coefficient comparison, and, for Haar, target source-form synthesis before the
span is released. The former allocation-time complete-target sweep is deleted,
so baseline and selected presentation no longer reread the same absent rows
later owned by decoder spans.

Evidence boundary — static reference inspection and diff checks only. Source
and configuration were not executed, no test or fixture was created, pytest
was not invoked, and no runtime, metric-quality, or four-source acceptance
claim is made.

## R78 — 2026-09-01 — configuration authority deletion pass

User authority is the verbatim 2026-09-01 requirement added to the SPEC. This
entry records implementation evidence only.

The ignored audio log-Mel configuration block, obsolete 16/32 and 32/64 batch
fragments, two disconnected coefficient-population evaluation leaves, and two
run leaves named for deleted exact-nested-row metrics are removed. The six
retained run leaves which imported the small-batch fragments now import the
single 320/640 fragment.

Literal JSON decoding is owned once by `src/literal_json.py` for configuration
and immutable artifact manifests. Configuration imports are exact one-field
products, repository-contained, duplicate-name rejecting, non-finite-constant
rejecting, and cycle rejecting. Execution recipes are exact products and no
longer carry or conditionally fill projection seeds; model defaults remain the
only seed authority. Task-basis model lowering no longer coerces booleans,
integers, reals, or strings and rejects unknown or missing fields. The latest
binding projection history records both the standard learned H-rank maps and
the explicitly exercised scalar-2:4 constraint. That semantic backend now
lives once in the model default; physical recipes no longer repeat or override
it. The deleted
metadata-RVQ data-supported-initialization field no longer survives as ignored
configuration.

The former restoration work-ticket document is reduced to a tombstone which
explicitly cannot authorize restoration of deleted auxiliary report families.
No source or configuration was executed and no test was added or invoked for
this static pass.

## R73 — 2026-09-01 — repository-wide duplicate-authority review

The following is a historical review report attributed to Codex. It is not
user-authored requirement authority. The SPEC's later verbatim user direction
makes its enumerated deletion scope current; individual review descriptions
remain defeasible observations until closed by implementation evidence.

The review identified sixteen numbered authority defects: source-grouped
epsilon-ZTC estimator execution; an audio-only global Opus producer; premature
remote lease renewal; arbitrary-tool workload fallback; per-document sampled
field carriers; singleton planning followed by repacking; audio-specialized
chirplet planning; push/pull continuation spans; duplicate packed forward
executors; repeated checkpoint-series source analysis; NaN synthesis fallback;
permissive configuration parsing; ignored audio log-Mel configuration;
obsolete small-batch fragments; competing coefficient-projection authorities;
and a current-looking restoration queue that commanded deleted metrics.

It additionally identified representative receipt cardinality disagreement,
duplicate trajectory/retention parsing, singleton target-value materialization,
duplicate trainer checkpoint publication, float presentation of integer
identities, unused DNN fields and export registries, dead Dragon cache behavior,
and out-of-bound helper tools. The review found no exact copied function bodies,
but expressly did not treat that negative syntactic result as evidence against
semantic duplication.

## R1 — 2026-08-30 — duplicated source document products: unattended to partial

Code — four source-specific products repeat the shared row/graph prefix:

> class PackedAudioChirpletDocuments(NamedTuple):
>     rows: PackedBasisRows
>     complete_rows: PackedBasisRows
>     geometry: PackedIntegerDescriptorRows
>     intrinsic_graph: PackedBasisRefinementGraph
>     realized_graph: PackedBasisRefinementGraph

> class PackedHaarDocuments(NamedTuple):
>     rows: PackedBasisRows
>     complete_rows: PackedBasisRows
>     intrinsic_graph: PackedBasisRefinementGraph
>     realized_graph: PackedBasisRefinementGraph
>     geometry: object

> class PackedMotionChirpletDocuments(NamedTuple):
>     rows: PackedBasisRows
>     complete_rows: PackedBasisRows
>     geometry: object
>     intrinsic_graph: PackedBasisRefinementGraph
>     realized_graph: PackedBasisRefinementGraph

> class PackedPulseEchoDocuments(NamedTuple):
>     rows: PackedBasisRows
>     complete_rows: PackedBasisRows
>     geometry: object
>     intrinsic_graph: PackedBasisRefinementGraph
>     realized_graph: PackedBasisRefinementGraph

History — `git blame` locates the audio document carrier at `765e3750`, the
audio-only rate-example carrier at `e51ff1cc`, the three copied source products
and analyzed-source wrappers at `c3b3fff3`, and the PDF-budget fields added to
the audio-only carrier at `38d03506`.

## R2 — 2026-08-30 — duplicate packed graph index: unattended to partial

Code before the correction — `pack_basis_autoencoding_packets` invoked the
same index-packing operation independently for both scalar fields:

> intrinsic_sparsity=_pack_graph_fields(
>     intrinsic_fields,
>     original_node_namespace_sizes,
>     complete_row_sizes,
> ),
> realized_sparsity=_pack_graph_fields(
>     realized_fields,
>     original_node_namespace_sizes,
>     complete_row_sizes,
> ),

Working-tree correction — one `packed_refinement_index` is constructed and
passed to both field-value packings. This remains partial until committed and
exercised through the retained joint evaluation path.

## R3 — 2026-08-30 — one shared selected document and receipt: partial to full

Code — `src/data/basis_rows.py` defines the source-independent selected target
and the document-aligned realization receipt:

> class SelectedTaskBasisDocuments(NamedTuple):
>     """One source-independent complete target and realized conditioning relation."""
>
>     rows: PackedBasisRows
>     complete_rows: PackedBasisRows
>     geometry: PackedIntegerDescriptorRows
>     intrinsic_graph: PackedBasisRefinementGraph
>     realized_graph: PackedBasisRefinementGraph
>     address_column_counts: torch.Tensor
>     complete_coefficient_counts: torch.Tensor
>     complete_coefficient_energy: torch.Tensor
>     retained_coefficient_energy: torch.Tensor
>     support_rms: torch.Tensor

> class RealizedTaskBasisSelectionRateReceipt(NamedTuple):
>     """Document-aligned selection realization and intrinsic rate coordinate."""
>
>     coefficient_row_budgets: torch.Tensor
>     achieved_conditioning_rows: torch.Tensor
>     mandatory_row_floor: torch.Tensor
>     rate_observed: torch.Tensor
>     sampled_log_epsilon: torch.Tensor
>     achieved_intrinsic_rows: torch.Tensor

Code — `src/data/basis_rejection.py` constructs both products once after a
complete source analysis:

> realized = realize_uniform_coefficient_row_budget(
>     complete,
>     intrinsic_graph,
>     complete_coefficient_energy,
>     coefficient_row_budgets,
>     source_identities,
>     replay_seed=replay_seed,
> )
> rate = refinement_log_epsilon_rate_coordinates(
>     intrinsic_graph,
>     coefficient_row_budgets,
> )
> return (
>     SelectedTaskBasisDocuments(

Code — after source-case matching has selected complete analysis and
source-owned evidence, `codec/task_basis_source_operations.py` has one shared
integration tail:

> budgets = document_coefficient_row_budgets(
>     source_identities,
>     selection_preparation.coefficient_row_budget,
>     replay_seed=selection_preparation.replay_seed,
>     device=complete_rows.values.device,
> )
> target, selection_rate = realize_uniform_task_basis_documents(
>     complete_rows,
>     intrinsic_graph,
>     complete_coefficient_energy,
>     geometry,
>     address_column_counts,
>     support_rms,
>     budgets,
>     source_identities,
>     replay_seed=selection_preparation.replay_seed,
> )
> return PreparedTaskBasisAutoencoding(
>     source_reference=source_reference,
>     target=target,
>     selection_rate=selection_rate,

The former source-specific selected-document carriers quoted in R1 are absent
from this integration boundary. `PackedAudioChirpletDocuments` remains only as
the complete audio analysis and synthesis/metric operand; it no longer owns a
selected row relation, a realized graph, or a selection/rate receipt. This is
static working-tree evidence, not a runtime, training, or evaluation claim.

## R4 — 2026-08-30 — one packed graph index: partial to full

Code — `src/data/model_tensor_packets.py` constructs the packed refinement
index once and supplies the identical relation to both scalar-field packings:

> packed_refinement_index = pack_product_refinement_indices(
>     tuple(field.index for field in intrinsic_fields),
>     original_node_namespace_sizes=original_node_namespace_sizes,
>     original_coefficient_namespace_sizes=complete_row_sizes,
> )

> intrinsic_sparsity=_pack_graph_field_values(
>     intrinsic_fields,
>     packed_refinement_index,
>     node_bases,
> ),
> realized_sparsity=_pack_graph_field_values(
>     realized_fields,
>     packed_refinement_index,
>     node_bases,
> ),

This closes the structural duplication recorded in R2 in the current working
tree. No executed packet construction or retained joint evaluation is claimed.

## R5 — 2026-08-30 — shared packet and metric seams: unattended to full

Code — `src/data/model_tensor_packets.py` accepts only the shared selected
document product at the encoder-packet boundary:

> def task_basis_encoder_packet(
>     documents: SelectedTaskBasisDocuments,
>     rate_observations: PackedBasisRateObservations,
>     coefficient_preconditioning: PackedCoefficientPreconditioning,
> ) -> "BasisEncoderTensorPacket":

Logged static search over the shared packet, selection, and tokenizer modules:

> $ rg -n "audio|haar|motion|pulse|Audio|Haar|Motion|Pulse" src/data/model_tensor_packets.py src/data/basis_rejection.py src/dnn/modules/task_basis_tokenizer.py src/dnn/modules/task_basis_operations.py
> [no matches]

Code — `codec/task_basis_source_operations.py` appends the same selection and
epsilon-rate tables after each source-owned task relation has returned:

> tables=(
>     *measured.tables,
>     realized_coefficient_selection_metric_table(
>         source_identities,
>         selection_rate,
>     ),
>     epsilon_rate_observation_metric_table(
>         source_identities,
>         selection_rate,
>     ),
> ),

These are static import, type, and call-site observations only. They do not
claim source/configuration execution or runtime validation.

## R6 — 2026-08-30 — compact audio evidence: partial to full

Code — `AudioChirpletSourceEvidence` retains source-only operands and no
shared coefficient carrier:

> class AudioChirpletSourceEvidence(NamedTuple):
>     source_clips: PackedAudioClips
>     donor_evidence: PackedAudioChirpletDonorEvidence
>     sample_counts: torch.Tensor
>     channel_counts: torch.Tensor
>     sample_rate: int
>     window_lengths: tuple[int, ...]
>     hop_lengths: tuple[int, ...]
>     window_start_samples: tuple[int, ...]
>     chirp_rates_hz_per_second: tuple[float, ...]
>     sample_ids: torch.Tensor
>     duration_indices: torch.Tensor
>     media_start_samples: torch.Tensor
>     artifact_ids: torch.Tensor

Code — `codec/task_basis_source_operations.py` extracts the shared complete
coefficient operands once, constructs the shared target once, and retains only
the source metric coordinates above for audio. The former
`complete_analysis: PackedAudioChirpletDocuments` field is absent. This is a
static type-and-construction observation, not runtime evidence.

## R7 — 2026-08-30 — private transform import: unattended to full

Code — the shared coarse-to-fine transform is a named operation exported by
`src/data/header.py`:

> from .finite_product_chirplet import (
>     coarse_to_fine_pyramid_forward,
>     coarse_to_fine_pyramid_inverse,
> )

Code — audio analysis and synthesis import those operations from the one
header; the private `_pyramid_forward` and `_pyramid_inverse` names no longer
exist. The finite-product implementation and audio application therefore share
one definition rather than a private cross-source dependency.

## R8 — 2026-08-30 — PDF/budget surface: partial to full

Code — the only general selection input has exactly the two realized fields
named by the specification:

> class CoefficientRowPDFSelection(NamedTuple):
>     coefficient_row_budget: torch.Tensor
>     complete_coefficient_pdf: torch.Tensor

Code — every current source reaches `realize_coefficient_row_pdf_budget`
through the one shared post-source integration tail. The uniform producer
constructs an all-ones complete PDF and invokes that reduction; its helper is
private and is not exported by `src/data/header.py`. The epsilon-ZTC rate
receipt is constructed after selection and is not a third selector operand.
This is static source evidence only.

## R9 — 2026-08-30 — final static correction and remaining carrier defect

Correction to R1 — commit `38d03506` did not add PDF fields to
`PackedAudioChirpletDocuments`. Its audio document change only renamed the
docstring from policy-selected to row-PDF-selected. In the separate
`PackedAudioChirpletRateExample`, it renamed the already-present budget field:

> -    policy_row_budgets: torch.Tensor
> +    coefficient_row_budgets: torch.Tensor

The two-field PDF/budget selector recorded in R8 was introduced in shared
selection code, not added to the audio document carrier.

Correction to R3 — the current shared realization accepts one
`CompleteTaskBasisDocuments` product, not the separately passed row, graph,
energy, geometry, count, and support operands quoted in R3:

> def realize_uniform_task_basis_documents(
>     complete: CompleteTaskBasisDocuments,
>     coefficient_row_budgets: torch.Tensor,
>     source_identities: torch.Tensor,
>     *,
>     replay_seed: int,
> ) -> tuple[
>     SelectedTaskBasisDocuments,
>     RealizedTaskBasisSelectionRateReceipt,
> ]:

> target, selection_rate = realize_uniform_task_basis_documents(
>     complete_documents,
>     budgets,
>     source_identities,
>     replay_seed=selection_preparation.replay_seed,
> )

The corresponding AGENDA wording is also singular where the implementation
has two distinct shared document products: `CompleteTaskBasisDocuments` owns
complete analysis, `SelectedTaskBasisDocuments` owns the realized conditioning
relation and complete target reference, and
`RealizedTaskBasisSelectionRateReceipt` owns the selection/rate receipt.

The R3 statement that `PackedAudioChirpletDocuments` remains is also
superseded. Static lookup of all four former specialized selected-document
names now returns no definitions or consumers:

> $ rg -n "PackedAudioChirpletDocuments|PackedHaarDocuments|PackedMotionChirpletDocuments|PackedPulseEchoDocuments" src codec
> [no matches]

Correction to R6 — audio evidence is now nested through one source-owned
analysis-coordinate product rather than repeating those coordinate fields on
the outer evidence product:

> class AudioChirpletSourceEvidence(NamedTuple):
>     source_clips: PackedAudioClips
>     donor_evidence: PackedAudioChirpletDonorEvidence
>     analysis: AudioChirpletAnalysisEvidence

Remaining source-carrier defect — finite-product analysis correctly separates
the shared complete product from five source-owned operands:

> class AnalyzedFiniteProductChirpletDocuments(NamedTuple):
>     """Shared complete task documents plus finite-product source evidence."""
>
>     complete: CompleteTaskBasisDocuments
>     source_evidence: FiniteProductChirpletSourceEvidence

However, the motion and pulse branches retain the entire analyzed wrapper as
the prepared source reference after extracting that shared complete product:

> case MotionChirpletConfig(), AnalyzedMotionChirpletSource():
>     complete_documents = analyzed.task_basis.complete
>     source_identities = analyzed.fields.source_identities
>     boundary = finite_product_chirplet_coefficient_row_boundary(
>         complete_documents.rows
>     )
>     source_reference = analyzed

> case PulseEchoConfig(), AnalyzedPulseEchoSource():
>     complete_documents = analyzed.task_basis.complete
>     source_identities = analyzed.fields.source_identities
>     boundary = finite_product_chirplet_coefficient_row_boundary(
>         complete_documents.rows
>     )
>     source_reference = analyzed

Consequently those two `source_reference` values still retain
`task_basis.complete` beside the shared selected target. Audio and Haar already
project compact source-only evidence at this boundary. The AGENDA has no
explicit frontier for eliminating a retained second reference to shared
*complete* document semantics; its completed carrier item names only selected
rows, realized graph, selection receipt, and rate observations. This is static
working-tree evidence only. No source/configuration execution, training,
evaluation, or runtime validation is claimed.

## R10 — 2026-08-30 — copied complete and rate products: unattended to full

The remaining defect recorded in R9 is corrected. Motion and pulse-echo now
retain compact prepared-source evidence containing their source fields and the
rank-generic finite-product synthesis operands, but not the complete task-basis
analysis:

> class MotionChirpletSourceEvidence(NamedTuple):
>     fields: PackedMotionFields
>     chirplet: FiniteProductChirpletSourceEvidence

> class PulseEchoSourceEvidence(NamedTuple):
>     fields: PackedPulseEchoFields
>     chirplet: FiniteProductChirpletSourceEvidence

Code — the selected product now owns the complete relation once rather than
flattening and copying its members:

> class SelectedTaskBasisDocuments(NamedTuple):
>     rows: PackedBasisRows
>     complete: CompleteTaskBasisDocuments
>     geometry: PackedIntegerDescriptorRows
>     realized_graph: PackedBasisRefinementGraph
>     retained_coefficient_energy: torch.Tensor

Code — the two rate fields are one product shared by the selection receipt and
the encoder packet:

> class PackedBasisRateObservations(NamedTuple):
>     observed: torch.Tensor
>     sampled_log_epsilon: torch.Tensor

> class RealizedTaskBasisSelectionRateReceipt(NamedTuple):
>     coefficient_row_budgets: torch.Tensor
>     achieved_conditioning_rows: torch.Tensor
>     mandatory_row_floor: torch.Tensor
>     rate_observations: PackedBasisRateObservations
>     achieved_intrinsic_rows: torch.Tensor

The central preparation operation passes
`selection_rate.rate_observations` directly to `task_basis_encoder_packet`.
The packet packer constructs only the necessary heterogeneous-microbatch
concatenation. These are static ownership and call-site observations only.

## R11 — 2026-08-30 — Haar physical capacity is not source semantics

Code — `HaarTaskBasisSourceEvidence` retains source raster geometry and live
channel counts, but no physical high-water scalar capacity:

> class HaarTaskBasisSourceEvidence(NamedTuple):
>     sample_ids: torch.Tensor
>     heights: torch.Tensor
>     widths: torch.Tensor
>     channel_counts: torch.Tensor
>     levels: torch.Tensor

The Haar task metric obtains the allocation width from
`target.complete.rows.values.shape[1]`. That width is used only to operate on
the shared physical row storage; it is not a source coordinate, model field,
serialization choice, or task semantic. This is static source evidence only.

## R12 — 2026-08-30 — disconnected alternate architectures: unattended to full

Static reference and history inspection found no live repository consumer of
`codexroom` or `mouse_trajectory`. `codexroom` retained a second model family,
fixed brick-width projection, private Morton path, and separate RVQ codec whose
required root-level dependencies and runnable program had already been
deleted. The remaining mouse-trajectory package retained a standalone NumPy
Haar/RVQ pipeline after its model, configuration, and documentation were
removed.

The two retained mouse-trajectory implementation files were compared byte for
byte with their declared preserved copies under
`/Users/mdot/dff_sparsify/legacy/mouse-gpt/mouse_trajectory` before deletion.
The disconnected local `codexroom` and `mouse_trajectory` packages are now
deleted, and the README points the whole historical mouse probe and codec to
that archive.

The same deletion removes the remaining repository dataclass declarations.
`src/data/wavelets.py::Subbands`, which remains on a live coefficient path,
was converted to one immutable `NamedTuple` definition. A tracked-source scan
now finds no `dataclass`, `dataclasses.replace`, or generated dataclass
serialization. These are static source and byte-comparison observations only.

## R13 — 2026-08-30 — obsolete mixed transform owner: unattended to full

Correction to the last paragraph of R12: the `Subbands` conversion was an
intermediate working-tree state. The mixed-owner `src/data/wavelets.py` module
is now deleted rather than retained.

History — commit `6cf42a6b` moved the old root wavelet module into `src/data`
and recorded `Claude Fable 5 <noreply@anthropic.com>` as co-author. That move
left CDF 9/7 lifting, dense Mallat source storage, and orthonormal Haar
butterflies in one module. Later source consumers imported that mixed owner
directly, while a root `surface_chroma.py` and
`tools/render_dragon_icosa.py` still depended on the already-deleted and
forbidden root `mortcoder` module.

At the revision recorded by R13, code assigned each then-surviving telic
operation once. This revision-local inventory is superseded by R61 below:

- `src/data/cdf97.py` owns CDF 9/7 lifting and its inverse;
- `src/data/coefficients.py` owns `CoefficientSubbands`, Mallat slices, and
  archive packing/unpacking;
- `src/data/haar.py` owns the orthonormal butterfly pair and Haar inverse;
- `src/data/header.py` is the consumer import surface for all three.

The unused dense CDF orchestration, level map, and duplicate subband helper
methods were not moved. The broken root surface/Morton demonstration was
deleted with the obsolete wavelet module. Static searches find no executable
reference to `wavelets`, `mortcoder`, `surface_chroma`, or the removed render
tool, and no codec, tool, model, or source consumer imports header-owned rows,
graphs, packets, selections, metrics, CDF, Haar, or coefficient storage from an
implementation module. No runtime or evaluation claim is made.

## R14 — 2026-08-30 — committed runtime import and coefficient pipeline

Revision `59237b9b` preserved the complete consolidation before execution and
was pushed to `origin/main` and the workstation repository as an isolated
runtime branch. Local compile-all completed; the Mac import could not begin
because its Python environment has no `torch`. A clean detached checkout of
that pushed revision on `ws-2` compiled, then exposed one missing header export:
`PackedBasisGraphField` remained defined once in `basis_rows.py` but was not
bound by `src.data.header`.

That rejected executed revision remains intact. Revision `df192160` adds only
the missing header binding, was committed and pushed, and was deployed into a
new clean detached workstation checkout. Under the frozen project environment:

> import src.data.header
> import codec.task_basis_source_operations
> import src.dnn.modules.task_basis_encoder
> import src.dnn.modules.task_basis_decoder

completed successfully. The existing coefficient-pipeline benchmark, invoked
as the repository module at side 64 with one repetition, completed CDF analysis
and archive packing with 256 packed bricks. This is bounded integration evidence
for imports and the moved CDF/storage operations. It is not a four-source run,
training result, task-quality claim, or closure of the bounded-materialization
frontier.

## R15 — 2026-08-30 — generic two-operand selector seam

Authority — User, 2026-08-30:

> rejection smapling was specified in terms of two things: budget and pdf. a pdf that covers the entire coefficient tensor is complete. a budget which has a scalar value is compelte. that is two fields and if the serialization/morton lowering for representing causally ordered coarse-to-fine ordered coefficients was written at all, there is only one way to impose budgets on inputs. that way of imposing budgets could be a pdf drawn from converting the eps ztc field into a pdf, but any pdf would do, including a uniform pdf.

Authority — User, 2026-08-30:

> " The current pass’s learned estimator cannot choose its own input—it would be cyclic." would it be cyclic? construct a proof immediately under a sampling setting where the sampling budget is sampled from a distribution of budgets instead of fixed at all steps

Working-tree code — the realized selector remains exactly one
complete-row-aligned weight tensor and one scalar-per-document budget tensor:

> class CoefficientRowPDFSelection(NamedTuple):
>     coefficient_row_budget: torch.Tensor
>     complete_coefficient_pdf: torch.Tensor

Working-tree code — selection no longer enters through a uniform-specialized
document operation. The shared realization accepts the two-field product
directly:

> def realize_task_basis_documents(
>     complete: CompleteTaskBasisDocuments,
>     selection: CoefficientRowPDFSelection,
>     source_identities: torch.Tensor,
>     *,
>     replay_seed: int,
> ) -> tuple[
>     SelectedTaskBasisDocuments,
>     RealizedTaskBasisSelectionRateReceipt,
> ]:

The integration boundary realizes the configured budget law first, constructs
the complete-row PDF independently, and then forms the selector operand. Replay
identity and replay-uniform construction remain arguments to the realization,
not fields of `CoefficientRowPDFSelection`. Uniform weighting is therefore one
PDF producer, not a second selector:

> budgets = document_coefficient_row_budgets(
>     source_identities,
>     selection_preparation.coefficient_row_budget,
>     replay_seed=selection_preparation.replay_seed,
>     device=complete_documents.rows.values.device,
> )
> target, selection_rate = realize_task_basis_documents(
>     complete_documents,
>     CoefficientRowPDFSelection(
>         coefficient_row_budget=budgets,
>         complete_coefficient_pdf=(
>             uniform_complete_coefficient_row_pdf(complete_documents)
>         ),
>     ),
>     source_identities,
>     replay_seed=selection_preparation.replay_seed,
> )

Consequently an external codec telescope, a frozen epsilon-ZTC field, or any
other prior does not require another selection algorithm. Its producer must
emit one immutable nonnegative weight aligned with each row of
`complete.rows`; the existing generalized-Morton graph and the scalar budget
then determine the ancestor-closed realized relation. No such nonuniform
producer is claimed by this entry.

Random budget sampling does not remove a same-pass learned fixed point. For
complete input and graph `(X, G)`, replay randomness `U`, sampled budget `B`,
selector reduction `R`, and learned producer `F`, allowing the current
selection `S` to determine its own PDF requires, separately at every realized
budget value,

> S = R(X, G, CoefficientRowPDFSelection(B, F(S)), U).

Sampling `B` changes which fixed-point equation is presented; it does not
remove the dependence of `F(S)` on `S`. Random budget sweeps can supply targets
across rates. Current-pass selection remains acyclic only when the PDF is an
exogenous complete-row tensor, such as a uniform producer, a frozen/offline
epsilon-ZTC producer evaluated over the complete frontier, or a codec-derived
producer. This is a dataflow proof and static working-tree observation, not a
runtime, training, or evaluation claim.

## R16 — 2026-08-30 — pushed clean-runtime integration evidence

Commit `df490e26` was pushed to `origin/main` and to workstation branch
`runtime/df490e26` before execution. Workstation execution used the detached
clean worktree `/home/user/attn_demo-runtime-df490e26` at that exact commit;
the final status remained detached and clean.

Local and workstation `compileall` completed. The workstation imported the
shared header, source integration boundary, task-basis operations, shared
encoder, and epsilon-ZTC estimator modules. The existing bounded coefficient
pipeline benchmark completed for a 64 by 64 input with 256 packed bricks and
reported approximately 0.00163 seconds end to end. These are import and
existing-pipeline integration observations, not tests, training evidence, task
quality evidence, or closure of the four-source acceptance run.

An earlier workstation import invocation named nonexistent
`codec.task_basis_operations` after successfully importing the modules that
preceded it and therefore stopped with `ModuleNotFoundError`. The actual module
is `src.dnn.modules.task_basis_operations`; the corrected pushed-commit
invocation imported it successfully. This was an invocation error, not a
working-tree edit or a repository import failure.

## R17 — 2026-08-30 — canonical graph reductions and clean-runtime evidence

Commit `c710b761` (`Collapse redundant refinement graph reductions`) removes
the second full causal sort/reindex from `refinement_graph`: every public
constructor of `ProductRefinementIndex` already establishes the canonical
causal generalized-Morton order, packing preserves document order, and
topology-changing restriction remains the only site that reindexes.

The same commit routes node and coefficient masks through one ancestor-closure
reduction. Once that mask is closed, accepted edges are exactly those whose
parent and child are retained, while rejected frontier edges are exactly those
with a retained parent and rejected child. This replaces the stage-by-stage
mask reconstruction and its first duplicate descendant-interval expansion;
the returned skip relation still gathers the one required interval set.

The commit was pushed to `origin/main` and workstation branch
`runtime/graph-reductions` before execution. A detached clean worktree at
`/home/user/attn_demo-runtime-c710b761` completed local/workstation compile,
imports of the shared header/source/operation modules, and the existing 64 by
64 coefficient pipeline benchmark with 256 packed bricks (approximately
0.00165 seconds end to end). The final workstation status was detached and
clean. This is bounded integration evidence, not a test, training result, task
quality claim, or closure of four-source acceptance.

## R18 — 2026-08-30 — Opus rate-telescope PDF producer

Authority — User, 2026-08-30:

> is the opus compression curve for audio like a pdf? well, not really. but what if we telescope three different rate configurations? now it has something a lot like a pdf over a space. huh.

Working-tree source now consumes the rate curve already present in the donor
artifact instead of hashing every document down to one bitrate. One source
identity selects one duration and tile identity; all configured bitrate records
for that same interval form a rate-major `K` by `D` decoded relation, while the
original PCM interval is fetched once per document.

For each complete coefficient row, source-owned chirplet reanalysis computes
the zero baseline and every codec-rate distortion. A cumulative-minimum
distortion envelope produces nonnegative incremental gains, divided by the
strictly positive configured bitrate increments and reduced over rates to one
complete-row weight. The source retains this transient PDF and compact `K` by
`D` codec receipts; it no longer ancestor-closes a donor comparator mask.

Configuration preparation retains the explicit producer name rather than
discarding it. The central integration selects either the uniform tensor or,
for the explicit audio/Opus relation, the telescope tensor, then constructs the
same two-field `CoefficientRowPDFSelection` and calls
`realize_task_basis_documents`. No codec-specific selector, graph, ordering,
budget admission, closure, or metric alignment was added. Existing committed
configurations remain uniform until an explicit configuration selects the
Opus producer. This entry is a working-tree implementation record; runtime
evidence follows only after a committed, pushed clean revision.

## R19 — 2026-08-30 — pushed Opus integration evidence

Commit `9cea4bbf` (`Connect Opus rate telescope PDF producer`) was pushed to
`origin/main` and workstation branch `runtime/opus-telescope` before execution.
A detached clean worktree at `/home/user/attn_demo-runtime-9cea4bbf` completed
local and workstation compilation, imported the Opus carrier, chirplet rate
authority, source-owned codec metric relation, central source integration,
presentation parser, and shared signal-processing header, and completed the
existing 64 by 64 coefficient pipeline benchmark with 256 packed bricks
(approximately 0.00168 seconds end to end). The final workstation status was
detached and clean.

This establishes bounded import and existing-pipeline integration only. It is
not a test, did not contact the configured immutable donor dataset service, and
does not claim telescope values, task-quality improvement, training evidence,
or four-source acceptance. Those claims require the repository's ordinary
retained data/evaluation workload at this pushed revision.

## R20 — 2026-08-30 — residual Opus integration corrections

Static review after R19 identified four integration defects. The rate-ladder
change had reused replay stream `sampling_seed + 1`, which historically chose
the now-deleted single bitrate; immutable source interval selection belongs to
the preserved `sampling_seed + 2` stream. A document with no positive codec
gain produced zero total PDF mass. The checkpoint format identity still named
the uniform producer even though producer identity is now explicit. Finally,
source codec metric columns stacked int64 counts with float32 values before the
terminal float64 conversion.

The working tree restores the historical `+2` interval stream, defines the
Opus producer's zero-gain case as uniform complete-row weights for that
document, changes the checkpoint format to producer-neutral version 22, and
converts every retained codec metric column directly to float64 before
stacking. The per-document uniform zero-gain case is part of the named Opus
producer law; it is not a selector fallback and does not add a policy field.

The codec-rate table remains a device-local intermediate. The exhaustive
published-output authority admits only documents/second, loss,
`d_loss/d_second`, MSE, channel-histogram KL, selected source-form outputs, and
four-times residual presentations; this correction does not create a new
codec-rate report family. Runtime evidence follows only after a committed,
pushed clean revision.

## R21 — 2026-08-30 — pushed Opus invariant evidence

Commit `72c03afe` (`Correct Opus prior integration invariants`) was pushed to
`origin/main` and workstation branch `runtime/opus-invariants` before
execution. A detached clean worktree at
`/home/user/attn_demo-runtime-72c03afe` completed local/workstation compilation,
imports of the corrected Opus carrier, rate authority, source metric relation,
checkpoint-format authority, and central integration, and the existing 64 by
64 coefficient pipeline benchmark with 256 packed bricks (approximately
0.00166 seconds end to end). The final workstation status was detached and
clean. This remains import/existing-pipeline evidence, not donor-data or
task-quality evidence.

## R22 — 2026-08-30 — one complete-document constructor and synthesis surface

Working-tree source introduces one header-exported
`complete_task_basis_documents` operation over `PreparedSourceDocuments`,
document support RMS, document address widths, and a serialized-row mandatory
mask. It alone computes live-row energy, document row counts/energy,
`log(||c_r|| / rms_d)`, both source-order graph operands, the intrinsic graph,
and `CompleteTaskBasisDocuments`.

Audio, Haar, and finite-product chirplet producers now supply only their
source-authored analysis operands. Haar supplies its stage-zero mandatory mask;
audio and finite-product chirplets supply the ordinary all-false mask. Their
three private copies of graph/energy/significance/product assembly are removed.

Motion and pulse evaluation now call the header-exported finite-product
synthesis directly, and their source-named argument-reversing aliases are
deleted. Codec audio/Haar evaluation imports their lawful exact-dual synthesis
types and operations from the header. Shared audio analysis/synthesis constants
and chirp operations live in the source type/operand module so the header does
not acquire a circular import through the analysis implementation. This entry
records a working-tree refactor; runtime evidence follows only after a
committed, pushed clean revision.

## R23 — 2026-08-30 — pushed complete-document refactor evidence

Commit `3f3e867e` (`Centralize complete document graph construction`) was pushed
to `origin/main` and workstation branch
`runtime/complete-document-constructor` before execution. A detached clean
worktree at `/home/user/attn_demo-runtime-3f3e867e` completed local/workstation
compilation, imported the shared header, all three migrated analysis producers,
the audio/Haar exact duals, and all four codec evaluation modules, and completed
the existing 64 by 64 coefficient pipeline benchmark with 256 packed bricks
(approximately 0.00189 seconds end to end). The final workstation status was
detached and clean. This is bounded integration evidence rather than a task
quality or four-source acceptance claim.

## R24 — 2026-08-30 — one primary coefficient-document metric reduction

Working-tree source introduces one header-exported
`primary_task_basis_document_metrics` operation. Given the shared selected
target, conditioning rows/energy, reconstruction rows, complete layout, and
source-declared complete scalar cardinality, it alone constructs the
conditioning union, complete task union, document error reductions,
population-normalized error, retained row/scalar counts, rejected energy, and
the primary document metric columns.

Haar, audio chirplet, and the generic finite-product chirplet metric path now
consume that result. Audio retains only its duration-relative supplemental
columns, time relation, complex-component histogram, and coordinate covariance.
Haar retains its declared normalized address covariance and orientation
histogram. Finite-product sources retain their coordinate scaling/covariance,
scalar-lane histogram, temporal tables, and source-specific identities. This
entry records a working-tree refactor; runtime evidence follows only after a
committed, pushed clean revision.

## R25 — 2026-08-30 — pushed primary-metric refactor evidence

Commit `fa767834` (`Centralize primary task basis metrics`) was pushed to
`origin/main` and workstation branch `runtime/primary-metrics` before
execution. A detached clean worktree at
`/home/user/attn_demo-runtime-fa767834` completed local/workstation compilation,
imported the header, shared metric owner, all three migrated source metric
modules, and central source integration, and completed the existing 64 by 64
coefficient pipeline benchmark with 256 packed bricks (approximately 0.00191
seconds end to end). The final workstation status was detached and clean.

This establishes bounded import and existing-pipeline integration for the
refactor. It is not donor-data execution, a retained task-quality report, a
training result, or the required heterogeneous four-source acceptance run.

## R26 — 2026-08-31 — removal of duplicated carriers and transcriptions

Authority — User, 2026-08-31:

> "the old x still does y" then make it use the new contract and modules or
> subsume it into the current code by replacing all callers with the current
> caller then get rid o the old one. refactoring means recovering capabilities
> then *getting rid of old shit*. we *have to refactor* or our code becomes
> unusable

> why is there a pattern of push and pull instead of using the esingle correct
> construction in one place, deleting all attempts to inline alternatives, and
> settling the issue forever?

> are you writing hundreds of lines of code htat could have been *args,
> **kwargs? please fix all struct unloading and repacking pythonslop

> use structural pattern matching where relevant too

The working tree establishes `PackedSampledFields` as the sole values/offsets/
domain-extents/runtime-scalar-count carrier for sampled analysis and synthesis
fields. Motion, pulse, audio, and Haar compose that product with only their
additional evidence. One source-neutral field relation now owns domain
matching, mixed-radix coordinate recovery, undefined secondary relations,
bounded coordinate covariance, representative selection, and packed-field
extraction. Four source-named interpretation products, secondary-relation
forwarders, artifact consumers, and evaluation-context aliases are deleted.

Every source analysis now returns the same `AnalyzedTaskBasisSource` pair of
complete coefficient documents and intact source evidence. The central
structural match validates the concrete evidence case, passes that product
through without unloading and repacking it, and projects source identities in
one place. Motion and pulse share the one finite-product analyzed/evidence
products. Audio realizes the donor-tile selection once and passes it intact to
the distinct PCM and Opus fetches. Exact-schema updates use `_replace` or
`_asdict`; repeated argument bundles use exact `*operands`/`**operands`; the
larger-layout-to-coefficient-row projection has one header-exported owner.

The same removal pass deletes disconnected CDF97, image serialization and open
image geometry, old coefficient packing/writer paths, callback Haar sampling,
CPU coefficient benchmarking, source-sampling AOT, Dragon/TinyStories native
builders and payloads, and the orphan AVC/video-bitstream subsystem. These are
not aliases, compatibility paths, or fallbacks. Source-specific exact inverse
functionals, metric coordinate laws, acquisition math, and terminal media
writers remain where they compute distinct relations.

Static reference sweeps and `git diff --check` are clean at this working-tree
revision. No source or configuration has been executed and no runtime evidence
is claimed here: the repository mandate requires committing and pushing the
entire tree before local or workstation execution. The bounded-materialization
frontier remains open; this refactor does not claim that rejected descendant
values are skipped before initial complete-source materialization.

## R27 — 2026-08-31 — pushed representation-collapse integration evidence

Commit `6c7ef3f6` (`Collapse duplicated representation paths`) was pushed to
`origin/main` and workstation branch
`runtime/shared-representation-collapse` before source or configuration
execution. The Mac checkout and the detached workstation worktree at
`/home/user/attn_demo-runtime-6c7ef3f6` both resolved the exact full digest
`6c7ef3f6eeccac41b24dd197227931bf42dd2976` and remained clean.

Mac `python3` bytecode compilation completed for `codec`, `src`, and `tools`.
The Mac base interpreter has no Torch installation, so repository imports were
not attempted through that interpreter. On `ws-2`, the pinned
`uv run --frozen python` environment imported Torch, the shared data header,
all four source analyzers and evaluators, central source operations, DNN task
operations, remote experiment controller, ordinary trainer, and autoembedding
trainer. The imported joint configuration resolved exactly the four structural
source members and cases: Haar, audio chirplet, motion chirplet, and pulse echo.

This is bounded compilation, import, and configuration-integration evidence.
It is not a training run, task evaluation, source-data round trip, donor-data
measurement, quality claim, or four-source acceptance result. No test or
pytest invocation occurred. The unexecuted bounded-materialization frontier in
R26 remains open.

## R28 — 2026-08-31 — immutable frozen-field binding: unattended to partial

Code — `src/data/frozen_epsilon_ztc_edge_field.py` binds one content-addressed
frozen estimator artifact to its checkpoint, model configuration,
preconditioning, immutable source intervals, basis functional configuration,
and complete layout/topology digests. The response carries only the versioned
`E x 2` threshold/precision tensor and its byte count and digest. The one
source-neutral lowering reuses the caller-owned topology rather than copying
or reconstructing it:

> ```python
> def bind_frozen_epsilon_ztc_edge_field(
>     response: FrozenEpsilonZTCEdgeFieldResponse,
>     index: ProductRefinementIndex,
> ) -> PackedBasisGraphField:
>     """Bind a verified payload to its caller-owned complete topology."""
>
>     return PackedBasisGraphField(
>         response.payload.values,
>         index,
>         index.child_positions,
>     )
> ```

`src/data/header.py` exports the contract products and this sole binding
operation. This is static working-tree code evidence only. No artifact producer,
service resolver, digest verifier, or runtime selector call exists yet, so the
frontier is partial rather than full. No source or configuration was executed.

## R29 — 2026-08-31 — value-free structure and selector split

Code — `src/data/basis_rows.py` declares complete logical row identity once and
nests it beneath the value relation instead of duplicating its fields:

> ```python
> class PackedBasisRowLayout(NamedTuple):
>     """Value-free row identity and explicit model-boundary graph projection."""
>
>     addresses: torch.Tensor
>     root_span_positions: torch.Tensor
>     refinement_stages: torch.Tensor
>     refinement_node_positions: torch.Tensor
>     complete_row_positions: torch.Tensor
>     valid_counts: torch.Tensor
>     document_ids: torch.Tensor
>     document_offsets: torch.Tensor
> ```

The exact value-bearing `PackedBasisRows` fields are:

> ```python
>     values: torch.Tensor
>     layout: PackedBasisRowLayout
> ```

Code — `src/data/sampled_fields.py` likewise declares sampled-field geometry
once and nests that exact product beside values:

> ```python
> class PackedSampledFieldGeometry(NamedTuple):
>     """Value-free ragged sampled-field domain and codomain declaration."""
>
>     document_offsets: torch.Tensor
>     domain_extents: torch.Tensor
>     runtime_scalar_counts: torch.Tensor
>
>
> class PackedSampledFields(NamedTuple):
>     """Ragged sampled fields with runtime codomain width C."""
>
>     values: torch.Tensor
>     geometry: PackedSampledFieldGeometry
> ```

Code — `src/data/basis_rejection.py` now owns one selection-only reduction. Its
signature contains layout, graph, the exact two-field PDF/budget product, and
operational replay uniforms, and its result contains no coefficient values or
energy:

> ```python
> def select_coefficient_row_pdf_budget(
>     complete: PackedBasisRowLayout,
>     intrinsic_graph: PackedBasisRefinementGraph,
>     selection: CoefficientRowPDFSelection,
>     *,
>     replay_uniforms: torch.Tensor,
> ) -> BasisRefinementSelection:
> ```

The value-bearing realization calls that reduction and then the one existing
materializer; it does not copy the ranking or closure algebra:

> ```python
> return realize_basis_selection(
>     complete,
>     intrinsic_graph,
>     complete_coefficient_energy,
>     select_coefficient_row_pdf_budget(
>         complete.layout,
>         intrinsic_graph,
>         selection,
>         replay_uniforms=replay_uniforms,
>     ),
> )
> ```

Code — `src/data/audio_chirplet_analysis.py` retains only frame-wide geometry,
assignment phases, and lattice scalars in its global PCM-independent structure:

> ```python
> def _compile_complete_frame_structure(
>     geometry: PackedSampledFieldGeometry,
>     sample_ids: torch.Tensor,
>     config: AudioChirpletConfig,
> ) -> _AudioCompleteFrameStructure:
>     """Compile frame-wide operands without reading PCM."""
> ```

Each bounded window-family support relation is compiled inside the existing
generator immediately before that family's distinct PCM gather:

> ```python
> def _compile_window_structure(
>     frame: _AudioCompleteFrameStructure,
>     config: AudioChirpletConfig,
>     window_family: int,
>     length: int,
>     hop: int,
> ) -> _AudioWindowStructure:
>     """Compile one window family's bounded support immediately before use."""
> ```

> ```python
> def _gather_packed_windows(
>     sample_values: torch.Tensor,
>     structure: _AudioWindowStructure,
> ) -> torch.Tensor:
>     """Gather PCM only after the complete source-window support is compiled."""
> ```

These are structural seams, not completed bounded materialization or pre-read
skipping. The active audio entry point receives `PackedAudioClips` with resident
PCM; for each family it compiles the complete family support, gathers that
family's complete windows, and applies `coarse_to_fine_pyramid_forward` before
shared lowering. It bounds the positional high-water to one family but does not
reject windows before reading PCM. Haar still analyzes complete source values
before `complete_task_basis_documents`; motion and pulse still render complete
sampled-field values before generic finite-product analysis; and
`realize_task_basis_documents` still accepts a value-bearing
`CompleteTaskBasisDocuments` and calls the selector through
`complete.rows.layout`. Consequently rejected descendant intervals are not yet
removed before source read, pyramid/transform work, device transfer, or complete
value residency. Runtime integration and retained four-source evidence remain
open. This entry records static working-tree evidence only; no source or
configuration was executed.

## R30 — 2026-08-31 — topology/value separation and source-plan collapse

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records a later static code state and does not amend those requirements.

Code — `src/data/document_lowering.py` now retains the exact prepared layout
inside the complete layout rather than republishing its rows, geometry, address
widths, or runtime scalar widths:

> ```python
> class CompleteTaskBasisDocumentLayout(NamedTuple):
>     prepared: PreparedSourceDocumentLayout
>     topology: PackedBasisRefinementTopology
>     coefficient_counts: torch.Tensor
> ```

The sole complete value attachment is likewise explicit:

> ```python
> def complete_task_basis_rows(
>     documents: CompleteTaskBasisDocuments,
> ) -> PackedBasisRows:
>     return PackedBasisRows(documents.values, documents.layout.prepared.rows)
> ```

Code — `src/data/basis_rows.py` separates the value-free forest from the
value-derived critical epsilon field:

> ```python
> class PackedBasisRefinementTopology(NamedTuple):
>     index: ProductRefinementIndex
>     node_mandatory: torch.Tensor
>
> class PackedBasisCriticalEpsilonField(NamedTuple):
>     critical_log_epsilon: torch.Tensor
> ```

`src/data/basis_rejection.py` selects from the complete layout and topology
before its one value materializer is invoked. Replay seed is a separate call
operand; `CoefficientRowSelectionPreparation` no longer stores it beside the
PDF producer and budget configuration. The former combined selector,
value-alignment wrapper, fused graph name, combined document lowerer, and
compile-and-apply pyramid wrapper have no public aliases.

Code — Haar, audio, and finite-product sources now compile
`ExplicitCoefficientDocumentLayout`, `TaskBasisGeometryLayout`, and causal-root
products before coefficient values. Generic packers compose those products
without source-local field transcription. Audio retains one
`AudioCompleteFrameAnalysisPlan` containing the generic explicit layout and
audio-owned window/pyramid value operands; finite-product retains one
`FiniteProductChirpletAnalysisPlan` with the generic layout and transform-owned
value operands. Their values cross the shared serialized-input swizzle once
through `materialize_prepared_source_documents`.

The Opus telescope now maps its packed rate-major reconstructed rows directly
to target complete-row and bitrate positions. The source-neutral reduction
stores only operating-point distortion, positive telescope reduction, and the
resulting raw PDF; missing packed cells begin at positive infinity and
duplicate cells reduce by minimum distortion. Motion and pulse temporal
metrics consume the already-built primary task union instead of constructing a
second coefficient union.

Static reference sweeps find no old combined lowerer, fused refinement-graph
type, compile-and-apply pyramid wrapper, replay field in the policy
preparation, or source-specific complete-row carrier. `git diff --check` is
clean. No source or configuration has been executed at this working-tree
revision, so this record advances the structural evidence but does not claim
pre-read rejection, runtime correctness, training, evaluation, or four-source
acceptance. Those bounded-materialization frontiers remain partial.

## R31 — 2026-08-31 — pushed topology/materialization integration receipt

Commit `8f28982f832499418ff40889620fdecf171f5aa9` (`Separate coefficient
topology from materialization`) was pushed to `origin/main` and workstation
branch `runtime/shared-representation-collapse` before source execution. The
Mac checkout compiled `codec`, `src`, and `tools` with `python3 -m compileall`
and remained clean.

A new detached ws-2 worktree at
`/home/user/attn_demo-runtime-8f28982f` resolved the exact same full revision.
Its frozen environment compiled `codec`, `src`, and `tools`, imported the
shared header; Haar, audio, motion, and pulse source analysis; all four source
evaluators; shared source integration; DNN task-basis operations; remote
experiment control; ordinary training; and autoembedding training. The loaded
joint configuration resolved this literal relation:

> ```text
> TORCH 2.13.0+cu130
> REVISION 8f28982f832499418ff40889620fdecf171f5aa9
> SOURCE_CASES ('HaarTaskBasisConfig', 'AudioChirpletConfig',
>               'MotionChirpletConfig', 'PulseEchoConfig')
> ```

The detached workstation checkout remained clean. This is compilation,
import, and configuration-integration evidence only. It is not a source-data
round trip, donor-service experiment, pre-read rejection measurement, training
run, task evaluation, or heterogeneous four-source acceptance result. No test
file was created and pytest was not invoked.

## R32 — 2026-08-31 — cardinality and preparation-wrapper deletion

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records static code evidence under the same authority.

Code — `src/data/basis_rows.py` now owns the sole whole-layout scalar
cardinality reduction:

> ```python
> def basis_row_layout_document_scalar_counts(
>     layout: PackedBasisRowLayout,
> ) -> torch.Tensor:
>     return torch.zeros(
>         layout.document_offsets.shape[0] - 1,
>         dtype=torch.int64,
>         device=layout.valid_counts.device,
>     ).index_add(0, layout.document_ids, layout.valid_counts)
> ```

Training, autoembedding, epsilon-ZTC preparation, bounded document execution,
and task metrics consume that operation. Source-specific Haar, audio, and
finite-product complete-scalar formulas are deleted, and
`primary_task_basis_document_metrics` no longer accepts caller-authored
complete cardinality. `CompleteTaskBasisDocumentLayout` no longer stores a
copy of `prepared.rows.document_offsets.diff()`.

`prepare_task_basis_autoencoding_microbatch` now directly performs the grouped
source analysis/preparation and returns the existing microbatch product. The
one-caller `PreparedTaskBasisSourceGroup`,
`prepare_task_basis_source_autoencoding`, and
`_prepare_task_basis_microbatch_source_groups` transcription layers are
deleted. The vectorized `TaskBasisSourceDocumentGroup` remains the execution
schedule and is not a semantic batch type.

The unreachable `task_basis_source_metrics` dispatcher and its unreachable
audio leaf are also deleted; they never published their counters. No trainer
telemetry or evaluation schema was expanded. Dataset service/client counters
remain an open deployment-metric-path obligation rather than being inserted
into the contractually fixed three-column training telemetry.

Static reference sweeps and `git diff --check` are clean. No source or
configuration was executed, no test was created, and pytest was not invoked.

## R33 — 2026-08-31 — pushed cardinality-collapse integration receipt

Commit `58debbef0f279e1129b6de67375821c9aa1ab640` (`Collapse coefficient
cardinality ownership`) was pushed to `origin/main` and workstation branch
`runtime/shared-representation-collapse` before source execution. The clean
Mac checkout compiled `codec`, `src`, and `tools`.

A fresh detached ws-2 worktree at
`/home/user/attn_demo-runtime-58debbef` resolved that exact revision, compiled
the same source sets in the frozen environment, and imported the shared
header, epsilon-ZTC relation, bounded document execution, DNN task-basis
operations, central source integration, checkpoint evaluation, ordinary
trainer, and autoembedding trainer. The joint configuration receipt was:

> ```text
> TORCH 2.13.0+cu130
> REVISION 58debbef0f279e1129b6de67375821c9aa1ab640
> SOURCE_CASES ('HaarTaskBasisConfig', 'AudioChirpletConfig',
>               'MotionChirpletConfig', 'PulseEchoConfig')
> ```

Both checkouts remained clean. This is bounded compilation/import/configuration
evidence, not a task run, source-data round trip, pre-read rejection
measurement, or four-source acceptance result. No test was created and pytest
was not invoked.

## R34 — 2026-08-31 — duplicated source-carrier deletion

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records the next deletion pass under the same authority.

Haar no longer copies height, width, channel count, or level into a specialized
evidence record. Metrics recover those operands from the already-authored
complete geometry, and the source reference is only the source-identity tensor.
`HaarTaskBasisSourceEvidence` and its module are deleted.

Audio no longer constructs `AudioChirpletAnalysisEvidence`. Source identity,
duration, artifact, and media coordinates remain on the intact
`PackedAudioClips`; sample geometry, window laws, frame coordinates, channel
counts, and chirp-rate records are decoded once from the selected document's
`RecoveredAudioChirpletFunctional`. The repeated window-family field and two
source-local inverse-permutation scatters are deleted; both swizzles use the
header-owned `source_order_values` operation.

Motion and pulse echo now share one immutable
`FiniteProductChirpletFunctional` for block extents, chirp rates, boundary law,
and support-RMS law while remaining distinct pure-data source cases. The
generic finite-product preparation consumes that product intact and owns its
tensor/Q16 lowering. The intermediate
`AnalyzedFiniteProductChirpletDocuments`,
`FiniteProductChirpletSourceEvidence`, and
`FiniteProductChirpletTaskSourceEvidence` products are deleted, as are the
one-caller motion/pulse analysis wrappers and the fixed 7/9-column address
constants. Address width is derived once as `1 + 2R`. Pulse axis spacings are
preparation-only operands and are no longer retained as task evidence.

Exact same-authority row/layout/topology transformations use NamedTuple
`_replace` rather than unloading and reconstructing every field. Shared task
preparation types are exported through `src.data.header`, and external codec
consumers import them there. Direct microbatch-sampling imports remain at the
configuration/source-case cycle boundary; routing that module through the
header would create `header -> task_basis_microbatch_sampling ->
task_basis_source_case -> source module -> header`.

This change removed 642 lines and added 441. Static reference sweeps found no
Python caller of the deleted products or wrappers, `git diff --check` was
clean, no test was created, and pytest was not invoked.

## R35 — 2026-08-31 — pushed source-collapse integration receipt

Commit `81357a941ae94c05ff3f01768a0d66dfbbd5db36` (`Collapse duplicated
coefficient source carriers`) was pushed to `origin/main` and workstation
branch `runtime/shared-representation-collapse` before workstation execution.
The committed Mac checkout compiled `codec`, `src`, and `tools`; its frozen
environment imported the shared header, central source integration, and all
four source/metric modules. Full trainer imports are unavailable on the Mac
because that environment does not install Triton.

A fresh detached ws-2 worktree at
`/home/user/attn_demo-runtime-81357a94` resolved the exact pushed revision. Its
frozen environment compiled `codec`, `src`, and `tools`, then imported the
shared header, central source integration, Haar, audio, motion, pulse echo,
checkpoint evaluation, ordinary training, and autoembedding training:

> ```text
> REVISION 81357a941ae94c05ff3f01768a0d66dfbbd5db36
> TORCH 2.13.0+cu130
> accelerator-imports-ok
> ```

The detached workstation worktree remained clean. This is compile/import
integration evidence only. It is not source-data execution, a donor-service
experiment, pre-read rejection measurement, training, task evaluation, or the
heterogeneous four-source acceptance run.

## R36 — 2026-08-31 — shared audio topology and forward source identity

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records deletion of two more reverse/recomputed paths under that
authority.

`src/data/audio_chirplet_frame.py` is now the one audio-owned value-free window
support and pyramid compiler. Audio analysis and synthesis consume the same
`AudioChirpletWindowSupport` and `FiniteProductPyramidStructure`; the analysis
module's four private window/pyramid carrier types and two private compilers,
the synthesis module's `_window_relation`, and the combined
`coarse_to_fine_pyramid_inverse` interface are deleted. The finite-product
inverse consumes an already-compiled structure, whose emissions carry their
exact extents, instead of recomputing the stage lattice and orientation shapes.

Artifact source identity now flows in one direction from the selected
`TaskBasisSourceCase`. The checkpoint evaluator resolves its literal name once,
uses it for the member report, and passes it through source artifact publication
into the source-form receipt. `task_basis_artifact_receipt` consumes that exact
field and still compares it with the member report. The former table that
reverse-inferred a source case from a pair of descriptive functional and
presentation strings is deleted. The receipt format is bumped to
`source_selected_presentation_artifacts_v4_literal_source_case_document_row_budget_distribution`;
there is no compatibility fallback.

`task_basis_microbatch_sampling.py` now consumes only member-name tuples and
returns name/identity groups. Source-case lookup occurs once in the integration
module. Removing the sampler's import of `task_basis_source_case` breaks the
former header cycle, so its four shared products and operations are now exported
through `src.data.header` and the trainers import them there.

Finally, complete packet-layout construction consumes the value-free
`PackedBasisRowLayout` directly. It no longer calls `complete_task_basis_rows`
merely to discover row count, device, and refinement stage before discarding the
values.

The commit is net plus one line because the new 249-line shared audio structure
owner replaces dispersed analysis/synthesis implementations while the same
revision adds explicit artifact identity and the cycle-free sampling contract.
Static reference sweeps found no old inverse, window compiler/relation, artifact
format, or reverse source inference. No test was created and pytest was not
invoked.

## R37 — 2026-08-31 — pushed topology/source-identity integration receipt

Commit `edbd42d5af43b2e25dbd9249d150c1d0f8620a4f` (`Unify audio topology and
source identity flow`) was pushed to `origin/main` and workstation branch
`runtime/shared-representation-collapse` before workstation execution. The
committed Mac checkout compiled the repository and imported the shared header,
central source operations, evidence receipt, audio frame/analysis/synthesis,
finite-product transform, and microbatch sampler from the frozen environment.

A fresh detached ws-2 worktree at
`/home/user/attn_demo-runtime-edbd42d5` resolved the exact pushed revision. Its
frozen environment compiled `codec`, `src`, and `tools`, then imported the same
modules plus checkpoint evaluation, ordinary training, and autoembedding
training:

> ```text
> REVISION edbd42d5af43b2e25dbd9249d150c1d0f8620a4f
> TORCH 2.13.0+cu130
> accelerator-imports-ok
> ```

The detached workstation worktree remained clean. This is compile/import
integration evidence only, not source-data execution, training, evaluation,
pre-read rejection measurement, or four-source acceptance.

## R38 — 2026-08-31 — one heterogeneous value pack and bounded prior lifetime

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records removal of two more duplicated packing/retention paths under that
authority.

Every source now gives the header-owned document materializer its natural
tuple of per-document coefficient tensors. The materializer derives the one
physical scalar high-water width from those tensors, zero-extends each tensor
once, concatenates once, and applies the sole source-to-serialized row swizzle
once. Haar's private lane padder is deleted. Audio and finite-product analysis
retain per-document tensors directly instead of concatenating them, recovering
document boundaries through host scalar reads, and concatenating them again.
The old packed finite-product analysis carrier is deleted.

An analyzed source may also carry one transient source-produced complete-row
PDF. The central integration consumes that output only to construct the exact
two-field `CoefficientRowPDFSelection(pdf, budget)` and drops it after policy
realization. It is not retained in prepared training or evaluation state and
is not a third selector operand. The Opus producer now returns the transient
PDF separately from its compact retained metric receipt; transport telemetry
remains nested in that receipt. The audio-only analyzed-source wrapper and the
combined donor PDF/evidence carrier are deleted.

No test was created and pytest was not invoked.

## R39 — 2026-08-31 — pushed value-pack/prior-lifetime integration receipt

Commit `98616c5ba8a676661cd5617a9d6ee5236133db08` (`Centralize source values
and prior lifetime`) was pushed to `origin/main` and workstation branch
`runtime/shared-representation-collapse` before workstation execution. The
committed Mac checkout compiled `codec`, `src`, and `tools`; the wider trainer
import reached the Mac environment's absent Triton dependency.

A fresh detached ws-2 worktree at
`/home/user/attn_demo-runtime-98616c5b` resolved that exact pushed revision.
Its frozen environment compiled `codec`, `src`, and `tools`, then imported the
shared header, central source integration, all four source modules, checkpoint
evaluation, ordinary training, and autoembedding training:

> ```text
> TORCH 2.13.0+cu130
> frozen source/trainer/checkpoint import surface: ok
> ```

The detached workstation worktree remained clean. This is compile/import
integration evidence only, not source-data execution, donor-service
evaluation, pre-read rejection measurement, training, or four-source
acceptance.

## R40 — 2026-08-31 — request-local coefficient analysis

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records the first value-analysis primitives that do not disguise a
complete transform as a selected-row read.

Haar analysis now owns one device-side requested-basis-support functional. It
deduplicates requested addresses, constructs the exact ragged raster support
and orthonormal weights, reads the union of those raster positions, reduces
each unique coefficient once, and restores request order and duplicates. The
same Haar owner now gives the complete forward, inverse, and requested paths
one odd-extent law: an unpaired terminal sample propagates through the smooth
branch. The compiled Haar layout records the distinct low/high extent product
for each orientation instead of copying one detail shape across all three.

Finite-product pyramid analysis now compiles an exact-dual support relation
only for requested rows. The initially proposed complete slot-to-root CSR was
rejected and deleted because it would materialize the sparse transform matrix
for every coefficient. The retained request product contains only its unique
required roots and request/root/frequency/weight alignment. Audio and generic
finite-product analysis consume that same product; neither owns an alternate
pyramid selector. Global and per-document generator copies were collapsed to
one per-document generator relation and its row offsets.

Audio additionally binds immutable PCM byte intervals, its declared chirplet
functional, and its complete value-free layout/topology digest through the
source-neutral `ImmutableCoefficientDocumentAuthority`. Complete-row requests
lower through the one serialization swizzle into document-local generator
rows, transform only the needed windows and FFT roots, and preserve request
order and duplicates. The former audio-specific authority and independent
audio/Dragon hashing implementations are deleted. `src/data/source_authority.py`
owns the immutable interval/document products and canonical tensor-product
digest; the frozen epsilon-ZTC binding contains that same document authority.

Motion and pulse source configuration is now device-free, with device passed
as an execution operand rather than retained in two duplicated runtime
wrappers. Their shared finite-product requested-value primitive is real, but
their current procedural renderers remain complete-field producers. Likewise,
audio PCM transport is not yet range-minimal, exact per-document support RMS
has no compact immutable receipt, and the current target-relative Opus
telescope still performs complete analysis. None is described as completed
pre-read skipping.

No persistent test or fixture was created and pytest was not invoked.

## R41 — 2026-08-31 — pushed request-local numerical receipt

Commit `151199dd3248410f39ec8dd1cebc291ac73a9abe` (`Add request-local
coefficient analysis`) was pushed to `origin/main` and workstation branch
`runtime/shared-representation-collapse` before workstation execution. The
committed Mac checkout compiled `codec`, `src`, and `tools` and imported the
shared header plus every changed source integration module.

A fresh detached ws-2 worktree at
`/home/user/attn_demo-runtime-151199dd` resolved that exact pushed revision.
Its frozen environment compiled the repository and imported the shared header,
central source integration, checkpoint evaluator, ordinary trainer, and
autoembedding trainer under Torch 2.13.0+cu130. Two non-persistent device
comparisons then selected rows containing repeated identities and compared the
request-local values with the complete transform values:

> ```text
> ODD_HAAR_REQUEST_MAX_ABS_ERROR 4.76837158203125e-07
> FINITE_REQUEST_MAX_ABS_ERROR 1.7881393432617188e-07
> FINITE_REQUEST_ROOTS 15
> CANONICAL_BFLOAT_DEVICE_INVARIANT True
> frozen source/trainer/checkpoint imports: ok
> ```

The Haar comparison used an odd `7 x 9` raster, three levels, and duplicate
requests. The finite-product comparison used a ragged `3 x 5` root, two support
axes, four frequency positions, and duplicate requests. These are bounded
numerical integration receipts, not training, task evaluation, a donor-service
experiment, end-to-end pre-read measurement, or four-source acceptance.

## R42 — 2026-08-31 — coordinate-addressable source acquisition

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records source acquisition primitives needed by the one pre-read
PDF-and-budget selection reduction. It does not claim that the central
training/evaluation integration has switched to that reduction yet.

The dataset service now owns one source-neutral fixed-width position-row read.
It deduplicates and orders requested row positions on the device, coalesces
contiguous positions into bounded service ranges, transfers only the compact
range descriptors to the host transport, fills bounded pinned destinations,
and returns device values plus the request-order inverse. Audio compiles its
complete value-free frame structure before PCM acquisition, then compiles one
requested-analysis plan containing the exact finite-product root projection
and its live immutable corpus sample positions. Requested materialization reads
and transforms only those positions and restores duplicate coefficient
requests in caller order. The complete target-relative Opus donor operation
still deliberately reads the complete clip and coefficient population for its
support RMS and donor PDF; it is not represented as pre-read skipping.

The procedural motion and pulse-echo sources now expose coordinate-addressed
source-block acquisition. Their complete source-form operations are the
all-coordinate projection of the same owner rather than alternate renderers.
Motion evaluates only the native scene positions needed by the requested
bilinear depth-maximum projection. Pulse-echo evaluates only requested
`(pulse, fast-time, receiver-element)` coordinates and the exact causal
transmit-waveform halo of each coordinate. Both restore repeated block requests
and zero-extend terminal cells through their declared finite-product layout.

Shape-sequential random generation could not define a stable request-local
projection. Motion and pulse-echo therefore each declare a new canonical
document functional whose noise and receiver dropout are stateless functions
of source identity, sampling seed, stream, and explicit source coordinate. The
motion functional digest is
`coordinate_addressable_parametric_scene_motion_v2`; the pulse-echo document
digest is `procedural_amongus_pulse_echo_chirplet_document_v2`. Their complete
and requested acquisitions consequently name exactly the same stochastic
field. Configuration-schema and configured population labels remain unchanged;
canonical document content identity carries the functional revision.

The next integration must still consolidate the duplicated coordinate-hash and
finite-product block-request lowering into shared owners, construct selection
before value acquisition, provide compact support-RMS authority, and remove the
complete target/reconstruction and metric-union carriers. No persistent test or
fixture was created and pytest was not invoked.

## R43 — 2026-08-31 — pushed source-request numerical receipt

Commit `9bdd858af6f8d9ef846d3eaf84996a9dca3cf106` (`Add
coordinate-addressable source acquisition`) was pushed to `origin/main` and
workstation branch `runtime/shared-representation-collapse` before workstation
execution. The committed Mac checkout compiled `codec`, `src`, and `tools`; its
system Python has no Torch installation, so the Torch-backed import was
performed only from the pushed revision.

A fresh detached ws-2 worktree at
`/home/user/attn_demo-runtime-9bdd858a` resolved that exact revision. Its
`uv run --frozen python` environment compiled the repository and imported the
shared header, all changed source modules, central source integration,
checkpoint evaluator, and ordinary trainer under Torch 2.13.0+cu130.

Three non-persistent device comparisons selected repeated first/terminal source
blocks or coefficient rows and compared the request-local result with the
complete operation at the same canonical identities:

> ```text
> MOTION_REQUEST_MAX_ABS_ERROR 0.0
> MOTION_DOMAIN (10, 32, 32) REQUEST_BLOCKS (0, 47, 0)
> PULSE_REQUEST_MAX_ABS_ERROR 6.51925802230835e-09
> PULSE_DOMAIN (8, 13, 4, 6) REQUEST_BLOCKS (0, 23, 0)
> AUDIO_REQUEST_MAX_ABS_ERROR 8.195638656616211e-08
> AUDIO_SOURCE_IDENTITY 7 COMPLETE_ROWS 577024
> AUDIO_REQUESTED_PCM_ROWS 13824 UNIQUE_PCM_ROWS 9984
> DEVICE NVIDIA GeForce RTX 5090
> frozen-source-trainer-checkpoint-imports-ok
> ```

The audio comparison used the live immutable
`ghost_in_the_shell_audio_v1` service. One valid replica was reachable while
the desired count was two, so acquisition emitted the required redundancy
warning and proceeded. The requested four coefficient rows, including a
duplicate, reduced to 13,824 requested PCM positions and 9,984 unique source
rows; the service completed five coalesced ranges with no retry. This is
source-request and linear-algebra equivalence evidence, not an integrated
pre-read selector, training run, task evaluation, or four-source acceptance.

## R44 — 2026-08-31 — shared request owners and bounded metric covers

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records deletion of the duplicated request, transform, evaluation, and
metric carriers exposed by the preceding source-acquisition revision.

`source_sampling.py` now owns the exact counter-keyed and coordinate-row-keyed
uniform laws plus their shared Box–Muller map. Motion and pulse-echo consume
those header exports; their private hash/random implementations are deleted.
The rank-generic finite-product transform now owns one requested-source-block
relation: C-order block lowering, block and live-coordinate deduplication,
terminal zero extension, and restoration of caller order and duplicates.
Motion and pulse-echo supply only source-coordinate acquisition.

Finite-product document construction is now explicitly split. The value-free
`FiniteProductTaskBasisDocumentPlan` compiles block/root structure, refinement
schedule, literal geometry, serialization, topology, and complete layout from
geometry/configuration operands. A separate materializer attaches an analyzed
value/support-RMS product without relowering anything. Motion and pulse-echo
also use one generic `FiniteProductSourceDocumentPlan`: their planners sample
deterministic source authority and geometry and compile the task-basis plan
before rendering, while explicit materializers temporarily produce the
complete fields and coefficient target. The old combined field-sampling and
complete-document preparation operations are deleted.

Audio complete and requested analysis now share one PCM-window gather,
windowing, chirp demodulation, orthonormal FFT, and finite-product pyramid
reduction owner. Complete analysis retains its direct butterfly traversal and
does not construct a population-sized requested-transform relation. The
request path retains only its bounded root relation. The former complete and
requested gather/FFT implementations are deleted.

Primary metric reduction no longer constructs `BasisCoefficientUnion` or two
population-sized zero-filled value tensors. Decoder rows are definitionally a
selection of the source-authored complete layout, so one bounded cover aligns
their immutable complete-row storage positions while retaining exact target,
reconstruction, conditioning, valid-lane, support, error, and population-sigma
semantics. Compact histogram and weighted covariance accumulators retain int64
cardinalities and float64 moments. Haar, audio chirplet, generic finite-product
chirplet, and field-temporal metrics consume those covers. The old union and
its row-group/covariance helpers have no executable caller or compatibility
path.

Motion and pulse-echo exact-dual evaluation and video publication now live in
one structurally matched finite-product field module. The two parallel
evaluation modules are deleted; pulse-echo retains only its named chromatic
range/beam presentation operation.

Central source dispatch still calls each new plan and then immediately chooses
complete value materialization. Complete target values also remain resident
for loss and repeated bounded metric passes, and checkpoint evaluation still
allocates a complete reconstruction receipt. Therefore this revision exposes
the correct pre-read and bounded-reduction boundaries but does not yet claim
integrated pre-read selection or bounded target/reconstruction lifetime. No
persistent test or fixture was created and pytest was not invoked.

## R45 — 2026-09-01 — one complete layout and sampled-field evidence product

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records two literal duplicate-product deletions; it does not promote the
still-partial pre-read or bounded-target frontiers.

The committed shared autoencoding boundary now retains one packed complete
layout on the encoder packet and one independently packed value tensor. It no
longer packs a second copy of the complete address, root, stage, node,
document, offset, valid-count, and local-ordinal columns beneath a
`complete_rows` field:

> ```python
> class PackedBasisAutoencoding(NamedTuple):
>     complete_values: torch.Tensor
>     encoder: BasisEncoderTensorPacket
> ```

Each decoded span already carries the complete layout's stable packed storage
positions. Training loss now gathers targets through that retained relation
directly. The previous span-local `PackedBasisRows` repack followed by a global
`(document_id, complete_row_position)` identity join is deleted.

Motion and pulse-echo previously declared identical sampled-field evidence
products. Both now use the one header-exported source-neutral product, while
their distinct acquisition and presentation operations remain selected by the
pure-data source case:

> ```python
> class PackedSampledFieldSourceEvidence(NamedTuple):
>     samples: PackedSampledFields
>     source_identities: torch.Tensor
> ```

Commit `dc2f6cecbfab6bd800a74a7bc7dc48b0577b36ae` (`Collapse complete layout
and sampled-field carriers`) was pushed to `origin/main` and workstation branch
`runtime/shared-representation-collapse` before workstation execution. A clean
detached ws-2 worktree at `/home/user/attn_demo-runtime-dc2f6cec` compiled the
repository and imported the shared header, central source integration,
finite-product evaluation, and ordinary trainer under Torch 2.13.0+cu130.

One non-persistent device reduction then prepared an actual motion document
through the production source integration, selected a bounded span from its
complete layout, applied a fixed normalized perturbation, and compared the
direct storage-position loss with the explicit grouped perturbation energy:

> ```text
> PACKED_COMPLETE_VALUE_ROWS 12288
> SOLE_COMPLETE_LAYOUT_ROWS 12288
> HAS_OBSOLETE_COMPLETE_ROWS_FIELD False
> STORAGE_POSITION_IDENTITY_MAX_ERROR 0
> SPAN_ERROR_MAX_ABS_ERROR 2.5907678491421393e-07
> SPAN_MATCHED_ROWS (4096,)
> ```

The remaining complete value tensor is still population-resident; only its
duplicated layout and repeated span identity join were removed here. Checkpoint
evaluation still owns a population-sized reconstruction receipt, metric
relations still traverse complete covers repeatedly, and source integration
still realizes complete values before applying PDF plus scalar budget. No
persistent test or fixture was created and pytest was not invoked.

## R46 — 2026-09-01 — prior and reduction ownership collapse

Authority — the user-authored refactoring requirements are quoted in R26. The
sole selector remains the two-field complete-row PDF plus scalar budget
relation; this entry records deletion of work performed outside or repeatedly
around that selector.

`AnalyzedTaskBasisSource` now contains only the complete coefficient relation
and intact source evidence. Its optional produced-PDF field and the `None`
value carried by every non-audio source are deleted. Audio opens the immutable
PCM population at source-open time but retains the donor dataset configuration
unopened. Structural producer selection gives uniform audio an empty donor
selection and gives the Opus producer one immutable donor selection. Donor
decode and rate-distortion analysis occur only when that producer is selected.
After the PDF is realized, the transient donor selection is removed and only
its compact metric receipt remains.

Zero document mass now has one owner: the shared PDF normalizer realizes the
uniform distribution for that document. The Opus-local mass reduction and
uniform fallback are deleted. Uniform and Opus continue to enter the identical
`CoefficientRowPDFSelection` and causal closure reduction.

The complete coefficient-row L2 RMS law now accepts packed values, live scalar
counts, and document row counts in one source-neutral functional. Haar, audio,
and finite-product callers no longer compute row energy or construct private
document-ID/offset scaffolds around the formula. Generalized mixed-radix
coordinate and ordinal lowering now accepts either one shared extent row or
one extent row per operand. Finite-product temporal metrics and sampled-field
metrics consequently delete their private arithmetic, `vmap` wrappers,
per-document tensor slicing, and host-synchronized document loops.

Field interpretation now obtains metric compatibility and retained
reconstruction from one domain comparison. Metric arrival/receipt code forwards
intact product prefixes and uses common tensor-span and sufficient-statistic
reductions instead of restating every field. Audio presentation transports one
sample-count and channel-count relation after the source-form comparison has
established identical target/reconstruction shapes.

Commit `455ca35be1e4a8b03d967cfaaadae7f55f7f5429` (`Collapse prior and
reduction ownership`) was pushed to `origin/main` and workstation branch
`runtime/shared-representation-collapse` before execution. A clean detached
ws-2 worktree at `/home/user/attn_demo-runtime-455ca35b` compiled and imported
the shared header, source integration, checkpoint evaluator, metric transport,
and artifact publisher under Torch 2.13.0+cu130. Committed device reductions
then produced:

> ```text
> SUPPORT_RMS_MAX_ABS_ERROR 0.0
> BATCHED_MIXED_RADIX_ROUNDTRIP_MAX_ERROR 0
> ZERO_MASS_UNIFORM_SELECTED_ROWS_EQUAL True
> ZERO_MASS_SELECTED_ROW_COUNT 512
> AUDIO_POPULATION_HAS_OPEN_DONOR False
> UNIFORM_DONOR_PRIOR_OPERAND_COUNT 0
> UNIFORM_DONOR_RECEIPT_COUNT 0
> UNIFORM_AUDIO_COMPLETE_ROWS 577024
> ```

The uniform audio run used the live immutable PCM service. No Opus population
was opened or decoded. This establishes lazy producer behavior but does not
claim complete pre-read skipping: audio still materializes the complete target
coefficient relation before selection.

## R47 — 2026-09-01 — live Opus rejection and corrected receipt

The first live Opus execution of pushed commit `455ca35b` rejected that
revision's previously unexercised packed allocation call:

> ```text
> OPUS_PENDING_PRIOR_OPERAND_COUNT 1
> TypeError: new_full(): argument 'size' (position 1) must be tuple of ints, not int
> ```

The executed implementation remains preserved by that pushed commit. Commit
`17f7b16aa7038679c003172a196039c7ad812435` (`Fix Opus prior packed
allocation`) changes the scalar length to the required one-dimensional shape
tuple and was committed and pushed separately before rerunning from clean
detached worktree `/home/user/attn_demo-runtime-17f7b16a`.

The live immutable PCM and Opus donor services then completed the same source,
complete analysis, donor telescope, shared PDF/budget selection, and metric
relation paths:

> ```text
> OPUS_PENDING_PRIOR_OPERAND_COUNT 1
> OPUS_RETAINED_PRIOR_OPERAND_COUNT 0
> OPUS_DONOR_RECEIPT_COUNT 1
> OPUS_SELECTED_ROWS 72
> OPUS_PDF_SELECTED_WITH_SHARED_RECEIPT (72,)
> uniform_complete_coefficient_rows_v1 CODEC_DONOR_TABLE_COUNT 0 TABLE_COUNT 6
> opus_rate_telescope_complete_coefficient_rows_v1 CODEC_DONOR_TABLE_COUNT 1 TABLE_COUNT 7
> ```

Thus uniform retains no donor work or donor table, while Opus consumes and
deletes its transient prior operands and retains exactly one donor metric
table. No persistent test or fixture was created and pytest was not invoked.

## R48 — 2026-09-01 — value-free selection and one coefficient metric fold

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records deletion of fused selection/value attachment, repeated complete-
row metric traversal, presentation sentinel products, and dense population-key
matching. It does not yet claim source pre-read skipping or bounded checkpoint
reconstruction lifetime.

`select_coefficient_row_pdf_budget` is now the sole selector. It owns the one
PDF ranking, ancestor closure, budget cut, induced topology, and causal row-
layout reduction without receiving coefficient values or coefficient energy.
The old fused `realize_task_basis_documents`, `RealizedBasisRejection`, and
public `realize_basis_selection` paths are deleted. The separate
`materialize_selected_task_basis_documents` operation is the sole attachment
of selected values and retained coefficient energy.

Primary coefficient error, coordinate covariance, and normalized scalar-lane
histograms now share one bounded `BasisCoefficientMetricCover` traversal and
one mergeable `TaskBasisCoefficientMetricAccumulator`. Haar, audio chirplet,
motion chirplet, and pulse-echo chirplet all consume that reduction. The former
primary and histogram rescanners and their public entry points are deleted.
Coordinate normalization remains cover-local; no complete-row coordinate
matrix is materialized.

Source-form presentation no longer uses one audio/video/image mega-product
filled by inactive zero fields and a string case. One common artifact identity
is paired with exact image, video, or audio presentation products and consumed
through structural matching. Audio source-form compatibility is decided once
by the source-owned waveform metric relation and forwarded intact; the
presentation layer's second domain/shape comparison and duplicate target versus
reconstruction sample-rate fields are deleted. The analogous video frame-count
recheck is also deleted because field interpretation already retains a
reconstruction only after the one domain comparison.

Population preconditioning now binds the two-column complete-row foreign key
with one stable lexicographic sparse join. It no longer allocates the dense
`N_complete_rows × N_population_entries` Boolean relation and no longer retains
a second copy of complete-row population coordinates after binding. The packer
accepts its literal device rather than an unrelated tensor used only for
`.device`. Opus donor manifest serialization and selection/decode forwarding
likewise use their exact immutable products instead of transcribing each field.

Commit `d622a8a88fc37037e364fcf623706559c3d2385a` (`Collapse selection
presentation and metric reductions`) was pushed to `origin/main` and
workstation branch `runtime/shared-representation-collapse` before execution.
The first clean detached import attempt at
`/home/user/attn_demo-runtime-d622a8a8` rejected because the population entry
schema was not exported by the one signal-processing header. That executed
revision remains preserved. Commit `f3bcafc2eec6ca61c556a7666eb9c870c1b48bec`
(`Complete population preconditioning header surface`) added the missing
public schema exports and was separately committed and pushed before rerun.

A clean detached ws-2 worktree at
`/home/user/attn_demo-runtime-f3bcafc2` compiled the repository and imported
the header, source integration, presentation, and checkpoint evaluator under
Torch 2.13.0+cu130. One device reduction bound 200,000 complete rows against
4,096 population entries. The former pair matrix would contain 819,200,000
Boolean cells; the sparse join used 23,030,272 peak allocated bytes and
reproduced every expected population position:

> ```text
> SPARSE_JOIN_ROW_COUNT 200000
> SPARSE_JOIN_POPULATION_COUNT 4096
> SPARSE_JOIN_POSITION_EQUAL True
> SPARSE_JOIN_PEAK_ALLOCATED_BYTES 23030272
> PRECONDITIONING_FIELDS ('population', 'complete_row_sigma_positions')
> MERGED_COVARIANCE_MAX_ABS_ERROR 4.440892098500626e-16
> MERGED_WEIGHT_MAX_ABS_ERROR 0.0
> ```

A live production motion source then prepared one 12,288-row complete
coefficient document, selected 4,096 rows through the shared PDF/budget
selector, and evaluated an exact complete-row reconstruction through the one
metric fold:

> ```text
> LIVE_SOURCE_COMPLETE_ROWS 12288
> LIVE_SOURCE_SELECTED_ROWS 4096
> LIVE_SELECTION_RATE_ROWS (4096,)
> LIVE_IDENTITY_TOTAL_MSE 0.0
> LIVE_IDENTITY_NORMALIZED_MSE 0.0
> LIVE_IDENTITY_HISTOGRAM_KL_MAX 0.0
> LIVE_METRIC_TABLE_NAMES ('document', 'coefficient_error_covariance', 'coefficient_component_histogram', 'coefficient_time', 'coefficient_selection', 'epsilon_rate_observation')
> ```

The remaining selector signature still accepts complete geometry and the
intrinsic epsilon field only to construct a post-analysis rate receipt. The
selection layout itself no longer consumes them. Splitting that receipt from
selection, exposing value-free geometry before value analysis, and using the
result to skip source acquisition remain open. Checkpoint evaluation also
still owns a population-sized complete reconstruction receipt. No persistent
test or fixture was created and pytest was not invoked.

## R49 — 2026-09-01 — literal selector seam and span-owned common metrics

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records the next removal of post-analysis work from selection and of a
second complete-row common-metric sweep. It does not claim that source
acquisition or secondary synthesis is already pre-read/bounded.

The selector is now literally the two-field policy reduction. Its public
signature consumes only the value-free complete layout, one
`CoefficientRowPDFSelection` containing the row-aligned PDF and document-
aligned scalar budget, source identities, and replay seed. It returns only
selected complete-row storage positions, the selected row layout, and induced
topology. Selected geometry adjustment, value/energy attachment, intrinsic
epsilon-rate inversion, and the `RealizedTaskBasisSelectionRateReceipt` occur
once in the explicit post-analysis materializer. The selector no longer
receives geometry or an intrinsic field merely to manufacture that receipt.

Checkpoint decoding now folds each disjoint decoder-owned row span directly
into the shared `TaskBasisCoefficientMetricAccumulator` through stable complete-
row storage positions. Haar, audio, motion, and pulse-echo task-relation
assembly consumes the finalized primary/covariance/histogram summary instead
of traversing the complete reconstruction a second time. The checkpoint-only
continuation-statistics carrier and its unused host-synchronized metadata-header
count are deleted.

The same cleanup establishes one `PackedAudioOpusRateEvidence` product nested
intact by both the decoded donor observation and retained donor metric receipt;
the duplicated four fields and positional suffix forwarding are deleted. The
backbone and epsilon-ZTC estimator likewise now share one
`ProjectedAttentionConfig` and one `configured_projected_attention`
construction. The previous two nine-field configuration declarations and two
manual `ProjectedAttention` constructors are deleted; the existing flat JSON
grammar is lowered once at the configuration boundary.

Commit `9ae6ed50b6967d20d1f8c2f119130d3e42550b54` (`Split selector receipts
and stream checkpoint metrics`) was pushed to `origin/main` and workstation
branch `runtime/shared-representation-collapse` before execution. A clean
detached ws-2 worktree at `/home/user/attn_demo-runtime-9ae6ed50` compiled the
repository and imported the shared header, central source integration,
checkpoint evaluator, attention product, and Opus rate product under Torch
2.13.0+cu130.

One live motion source produced a 16,384-row complete coefficient document and
a 3,840-row selected relation. Its exact complete reconstruction was reduced
once as a single layout and independently as three decoder-style row spans.
The finalized relations agreed:

> ```text
> ATTENTION_PRODUCT_FIELDS ('num_heads', 'context_length', 'attention_backend', 'attention_native_kernel_target', 'rope_native_kernel_target', 'rope_dims', 'rope_kind', 'rope_theta', 'rotary_dims')
> ESTIMATOR_REUSES_ATTENTION_PRODUCT True
> SELECTOR_PARAMETERS ('complete', 'selection', 'source_identities', 'replay_seed')
> POST_ANALYSIS_MATERIALIZER_PARAMETERS ('complete', 'selected', 'coefficient_row_budgets')
> OPUS_DECODED_FIELDS ('refit_clips', 'document_indices', 'configured_bitrate_indices', 'rate_evidence')
> OPUS_METRIC_FIELDS ('comparator_coefficient_counts', 'coefficient_distortion', 'positive_distortion_reduction', 'rate_evidence')
> OPUS_SHARED_RATE_FIELDS ('encoded_byte_counts', 'configured_bitrate_bits_per_second', 'actual_bitrate_bits_per_second', 'transport')
> SPAN_FULL_PRIMARY_MAX_ABS_ERROR 5.898059818321144e-17
> SPAN_FULL_COVARIANCE_MAX_ABS_ERROR 0.0
> SPAN_FULL_HISTOGRAM_MAX_ABS_ERROR 0.0
> SPAN_IDENTITY_TOTAL_MSE 0.0
> SPAN_IDENTITY_HISTOGRAM_MAX 0.0
> LIVE_COMPLETE_ROWS 16384
> LIVE_SELECTED_ROWS 3840
> ```

`TaskBasisDocumentReceiptRelation` remains the exact full reconstruction
carrier: `summed_values [N_complete,C]`, `row_receipt_counts [N_complete]`, and
`span_receipt_counts [S]`. Whole-population secondary synthesis for all four
sources still consumes it; audio `coefficient_time` and finite-product temporal
task tables also retain complete-row reconstruction operands. Streaming those
source synthesis and temporal reductions is required before that carrier can
be deleted. Central source integration also still calls full analysis before
the now-correct selector seam: a cross-source plan/request/materialize boundary,
non-target-relative prior producers, and Haar immutable support-RMS authority
remain required for actual pre-read acquisition. No persistent test or fixture
was created and pytest was not invoked.

## R50 — 2026-09-01 — planned-source and bounded target-value collapse

Authority — the user-authored refactoring requirements are quoted in R26. This
entry records the unexecuted structural revision that removes the remaining
complete-value and source-evidence carriers. It does not claim runtime,
numerical, remote, pre-read, training, or four-source acceptance evidence.

Every source now compiles a value-free plan before coefficient acquisition.
One `RealizedTaskBasisSource` retains that plan, the compact shared complete-row
statistics, and the selected complete-row PDF. Checkpoint evaluation realizes
that authority once per source identity and PDF and reuses it across every
budget; budget preparation no longer repeats Opus donor realization or the
complete-statistics sweep. The former analyzed-source and audio-evidence
products are deleted rather than adapted.

The heterogeneous microbatch now contains its source-owned prepared products
and one `BasisEncoderTensorPacket`. `PackedBasisAutoencoding`, its complete
coefficient tensor, and its packet packer are deleted. Normal training asks the
owning source for each decoder span's stable complete-row storage positions;
autoembedding receives only the encoder packet. Checkpoint metrics likewise
request bounded target covers and fold them into one shared complete-support
baseline plus signed decoder-span replacement deltas. Missing decoder rows
therefore retain exact zero-reconstruction error instead of disappearing from
the metric population.

Haar target and reconstruction raster synthesis, audio exact-dual synthesis,
and generic finite-product exact-dual synthesis are mergeable bounded folds.
Motion and pulse-echo acquire complete sampled target fields only at the
explicit interpretation boundary. Audio and finite-product time tables name
their remaining conditional columns as `decoder_present_*`; tautological
support precision/recall columns are absent because the shared primary metric
is the sole complete-support authority.

Exact-schema carrier copies were removed in favor of intact products and
`_replace`; the old eager lowering helpers and whole-row synthesis wrappers are
deleted. The shared header again exports every live common coefficient
operation and no nonexistent eager finite-product symbol.

Literal pre-read skipping remains open. `realize_task_basis_source` still
sweeps every complete target row before budget selection to derive row energy,
document support RMS, and intrinsic critical epsilon. Although rejected rows
no longer enter conditioning storage, embedding, sequence allocation, or
attention, this sweep still reads and analyzes descendants that the subsequent
PDF-and-budget reduction rejects. No persistent test or fixture was created,
and pytest was not invoked.

The remaining acquisition duplication is also explicit. Backbone training
reads selected rows during the complete-statistics sweep, again for
conditioning, and again when their decoder target span is scored.
Autoembedding performs the first two reads despite having no complete decoder
target. Checkpoint evaluation additionally rereads every target for the common
metric baseline and may acquire complete source-form targets for presentation.
Request-local source-coordinate deduplication does not cross these consumers.
Audio Opus PDF realization is target-value-clean, but its producer name still
participates in source schedule planning and its external donor ladder is not
yet a bounded PDF fold.

## R51 — 2026-09-01 — committed local compile receipt

Commit `89eab690` preserved the first executed revision. Its compile exposed a
bare constant in a Python structural pattern, which Python correctly parsed as
an irrefutable capture. Commit `5611c284` replaced that rejected pattern with
an explicit guarded constant comparison.

The complete `src`, `codec`, and `tools` trees at `5611c284` then compiled
under the repository virtual environment. `src.data.header` and
`codec.task_basis_source_operations` imported successfully. Importing the
checkpoint evaluator proceeded through those modules and stopped only when the
Mac environment's installed `de_fault_transformer` requested unavailable
`triton`; no accelerator import success is claimed locally. No persistent test
or fixture was created, and pytest was not invoked.

## R52 — 2026-09-01 — pushed clean-worktree import receipt

Commit `eb4e47acff45235e6f0cbdfa2dec7effc04c58d7` was pushed to
`origin/main` and workstation branch `runtime/shared-representation-collapse`
before workstation execution. A clean detached ws-2 worktree at
`/home/user/attn_demo-runtime-eb4e47ac` resolved that exact revision. Its
frozen environment compiled `src`, `codec`, and `tools` and imported the shared
header, central source integration, checkpoint evaluator, ordinary trainer,
and autoembedding trainer:

> ```text
> REMOTE_REVISION eb4e47acff45235e6f0cbdfa2dec7effc04c58d7
> REMOTE_TORCH 2.13.0+cu130
> REMOTE_IMPORTS ok
> ```

This is a committed import receipt, not a numerical source round trip,
pre-read acquisition measurement, task evaluation, training run, or
four-source acceptance. No persistent test or fixture was created, and pytest
was not invoked.

## R53 — 2026-09-01 — complete-target ownership and packed lazy-read route

Authority — the user-authored refactoring requirements are quoted in R26.
This entry records an unexecuted structural revision; it makes no runtime,
numerical, training, evaluation, pre-read, or four-source acceptance claim.

`SelectedTaskBasisDocuments` no longer embeds the complete document product.
`PreparedTaskBasisAutoencoding` retains the selected target, one compact
complete-statistics product, one source-value authority, and its encoder
packet. The encoder packet is therefore the sole prepared owner of the
complete model-row layout; metric allocation receives that layout and the
compact statistics intact instead of reaching through a second target copy.

`pack_basis_encoder_packets` now emits the packed packet together with
`PackedBasisCompleteRowRoute`. That route stores the packing-produced source
row offsets. `PreparedTaskBasisMicrobatch` retains it and only the source-value
authorities needed for lazy coefficient reads; it no longer retains every
unpacked `PreparedTaskBasisAutoencoding` and encoder packet. Decoder target
materialization resolves packed positions through the stored route and does
not recompute cumulative row bases from those discarded packets.

No compatibility alias, fallback carrier, persistent test, or fixture was
added. Pytest was not invoked.

## R54 — 2026-09-01 — shared grouped metrics and sampled-field domains

Authority — the user-authored refactoring requirements are quoted in R26.
This entry records an unexecuted structural revision; it makes no runtime,
numerical, training, evaluation, or four-source acceptance claim.

`task_metric_relation.py` now owns one grouped coefficient-cover accumulator,
fold, merge, and finalizer. Audio and generic finite-product evaluation supply
only their source-authored group identities and output coordinates. Their
former repeated scalar-count, squared-error, normalized-histogram, merge, and
occupied-group reductions are deleted. The shared product retains explicitly
decoder-present conditional semantics; complete-support accounting remains in
the primary task metric baseline.

`packed_sampled_field_geometry` now consumes the literal per-document runtime
scalar-count relation, so audio, Haar, motion, pulse-echo, Opus, and exact-dual
synthesis no longer construct the same offsets/extents/runtime-count product
independently. `sampled_field_domains_equal` is the sole geometry-domain
comparison; audio adds only its source-owned sample-rate equality.

The transcription-only `AudioWaveformSynthesisMeasurement` carrier is deleted.
The waveform measurement returns its metric relation and the codec evaluation
boundary constructs the shared `TaskBasisInterpretation` directly. Audio mel
configuration is lowered through one exact structural match which rejects
unconsumed keys. No persistent test or fixture was created, and pytest was not
invoked.

## R55 — 2026-09-01 — pushed packed-route and grouped-metric import receipt

Commit `c8ffe4410f2e93813a70d686dbb4a320bacb2db1` was compiled and its
shared header and source-integration modules imported under the repository
virtual environment on the MacBook. It was then pushed to `origin/main` and
workstation branch `runtime/shared-representation-collapse` before any
workstation execution.

A clean detached ws-2 worktree at
`/home/user/attn_demo-runtime-c8ffe441` resolved that exact revision. Its
frozen environment compiled `src`, `codec`, and `tools` and imported the shared
header, central source integration, checkpoint evaluator, ordinary trainer,
and autoembedding trainer:

> ```text
> REMOTE_REVISION c8ffe4410f2e93813a70d686dbb4a320bacb2db1
> REMOTE_TORCH 2.13.0+cu130
> REMOTE_IMPORTS ok
> ```

The first import command named the deleted
`tools.checkpoint_eval_task_basis` module and consequently stopped with
`ModuleNotFoundError`; the corrected command imported the live
`tools.eval_sit_task_basis_checkpoint` entrypoint on the same clean detached
revision. This receipt claims compilation and importability only. It is not a
numerical source round trip, pre-read acquisition measurement, task
evaluation, training run, or four-source acceptance. No persistent test or
fixture was created, and pytest was not invoked.

## R56 — 2026-09-01 — one coefficient span loss and metric reduction

Authority — the user-authored refactoring requirements are quoted in R26.
This entry records an unexecuted structural revision and makes no runtime,
numerical, training, evaluation, or acceptance claim.

The standalone autoembedding trainer no longer computes its own population
sigmas, normalized targets, live-lane masks, normalized squared error, restored
task values, task-coordinate squared error, or document grouping. Both the
ordinary backbone trainer and standalone autoembedding now call
`task_basis_population_normalized_span_error`. Complete decoder targets and
selected autoembedding targets differ only through the explicit target-layout
operand; fixed-capacity autoembedding tail rows are excluded by the explicit
row-validity operand.

The shared span functional delegates post-`c_out` task-coordinate error to
`basis_coefficient_metric_cover`, the same coefficient-cover functional used
by checkpoint evaluation. Its contract consumes the already-resolved
population sigmas, so `c_in` loss normalization and `c_out` task restoration
share one lookup rather than asking the metric cover to derive it again. The
former autoembedding-local
`_document_squared_error_sums` implementation, the private forwarding helper,
and the obsolete complete-only span-function name are deleted, with every
caller moved to the single public contract. No compatibility alias,
persistent test, or fixture was added. Pytest was not invoked.

## R57 — 2026-09-01 — source-owned donor population and bounded codec prior

Authority — the user-authored refactoring requirements are quoted in R26.
This entry records an unexecuted structural revision and makes no runtime,
numerical, training, evaluation, codec-quality, or acceptance claim.

Audio source planning no longer accepts a coefficient-PDF producer. The audio
source case selects immutable intervals from its configured Opus donor catalog
before policy realization, and that source schedule remains unchanged for
uniform and Opus-derived complete-row PDFs. The Opus prior exact-joins its
packet ladder to those already planned interval identities; a missing or
non-unique donor row is an incompatibility rather than a request to change the
source distribution or synthesize a fallback.

The source-neutral rate/distortion prior is now a bounded coefficient-row
fold. Opus decoding retains the terminal-rate waveform and one operating-rate
waveform at a time, while chirplet comparisons are materialized only for the
current bounded row cover. The completed fold emits one weight for every
complete coefficient row plus compact per-document/per-rate evidence. Prior
evidence belongs to realized and prepared policy state, not to the value-free
source plan.

The central coefficient metric allocator also derives each document's runtime
scalar width from the canonical complete-row `valid_counts` relation. The
former audio, Haar, motion, and pulse-echo width reconstructions are deleted;
neither a source tag nor the physical high-water tensor width supplies metric
semantics. No compatibility alias, persistent test, or fixture was added.
Pytest was not invoked.

## R58 — 2026-09-01 — pushed codec-prior and shared-loss import receipt

Commit `954167dcb0e9ae9c23c316b0b2359fcbb74226a5` compiled and its shared
header and source-integration modules imported under the repository virtual
environment on the MacBook. It was then pushed to `origin/main` and workstation
branch `runtime/shared-representation-collapse` before workstation execution.

A clean detached ws-2 worktree at
`/home/user/attn_demo-runtime-954167dc` resolved that exact revision. Its
frozen environment compiled `src`, `codec`, and `tools` and imported the shared
header, central source integration, checkpoint evaluator, ordinary trainer,
and autoembedding trainer:

> ```text
> REMOTE_REVISION 954167dcb0e9ae9c23c316b0b2359fcbb74226a5
> REMOTE_TORCH 2.13.0+cu130
> REMOTE_IMPORTS ok
> ```

This receipt claims compilation and importability only. It is not an Opus
donor-service execution, numerical rate/distortion comparison, pre-read
acquisition measurement, task evaluation, training run, or four-source
acceptance. No persistent test or fixture was created, and pytest was not
invoked.

## R59 — 2026-09-01 — selected-value overlay before lazy source reads

Authority — the user-authored refactoring requirements are quoted in R26.
This entry records an unexecuted structural revision and makes no runtime,
numerical, acquisition, evaluation, training, or acceptance claim.

`BasisCompleteRowValueOverlay` is the one source-neutral requested-row join.
It matches the packet-owned selected relation against requested packed
complete-row storage positions, scatters selected values directly into
request order, and emits only unmatched request positions for source
acquisition. The match is a sorted storage-position lookup; it does not
concatenate document/address columns, globally unique a coefficient relation,
or retain a complete per-coefficient comparison table. Encoder metadata
alignment now uses this same overlay; the former concatenated
`(document_id, complete_row_position)` global-unique join is deleted.

Backbone decoder target materialization, checkpoint complete-target baseline
folding, and checkpoint decoder-span metrics now use this overlay. The
heterogeneous microbatch applies its packing-owned source route only to absent
positions, preserving each source's local complete-row positions and runtime
value width. Checkpoint source metrics likewise ask their sole source authority
only for absent rows. The former unconditional direct reads in those paths are
deleted rather than retained as a fallback.

Complete-statistics sweeps still read every coefficient because intrinsic
epsilon/ZTC and support RMS depend on the full value relation before selection.
Rows absent from the selected packet may also be acquired once for the bounded
checkpoint baseline and again when a later decoder span owns them; retaining
all baseline values to suppress that reread would recreate the prohibited full
complete-target tensor. No persistent test or fixture was added, and pytest
was not invoked.

## R60 — 2026-09-01 — sole Dragon packed point renderer

Authority — the user-authored refactoring requirements are quoted in R26.
This entry records an unexecuted structural revision and makes no runtime,
numerical, rendering, training, evaluation, or acceptance claim.

The Dragon source now owns exactly one packed point-rendering implementation:
`src.data.dragon_field_triton.sample_at_packed`. `sample_dragon_points`
imports that device implementation lazily so importing source configuration on
a non-accelerator does not create a second renderer or a fallback. The
`packed_renderer` choice is removed from `DragonExecutionContext`, strict
source configuration parsing, and the retained Haar Dragon configuration.

The duplicate Torch `dragonviews.sample_at_packed` implementation and its
private quaternion `_rotation` helper are deleted. Dragon sheet-pool creation,
parameter generation, crinkle construction, and the other source-generation
utilities remain. Old renderer names are rejected as unconsumed configuration
instead of being accepted through an alias. No persistent test or fixture was
added, and pytest was not invoked.

## R61 — 2026-09-01 — correction: no public packed-Haar archive API

Authority — User, 2026-08-31:

> "the old x still does y" then make it use the new contract and modules or
> subsume it into the current code by replacing all callers with the current
> caller then get rid o the old one. refactoring means recovering capabilities
> then *getting rid of old shit*. we *have to refactor* or our code becomes
> unusable

R13 is retained as revision-local history, including its attribution of the
mixed transform move to commit `6cf42a6b` and Claude Fable 5. Its description
of `CoefficientSubbands`, Mallat slices, archive packing/unpacking, dense Haar
inverse, and their header surface does not describe the current tree.

Current code evidence — `src/data/coefficients.py` contains only these private
archival-order definitions:

> ```python
> def _format_v1_bounded_extent(...):
> def _format_v1_rectangular_ranks(...):
> def _format_v1_plane_inverse(...):
> ```

The public `CoefficientLayout`, `CoefficientSubbands`, `CoefficientDocument`,
`CoefficientGeometry`, and `CoefficientBatch` carriers, Mallat band slicing,
archive unpacking, dense packed Haar DWT/IDWT, and flat-value analyzer are
deleted rather than wrapped. The coefficient header no longer imports or
exports that archive API. Haar retains only its shared butterfly pair and the
live requested-support analysis path. Static exact-name searches find no
executable consumer of the deleted names.

This is static working-tree evidence only. No source or configuration was
executed, and no runtime, archive-decoding, evaluation, training, or acceptance
claim is made.

## R62 — 2026-09-01 — correction: frozen epsilon-ZTC transport is absent

Authority — User, 2026-08-31:

> "the old x still does y" then make it use the new contract and modules or
> subsume it into the current code by replacing all callers with the current
> caller then get rid o the old one. refactoring means recovering capabilities
> then *getting rid of old shit*. we *have to refactor* or our code becomes
> unusable

The source-neutral linear algebra remains real and unchanged:
`PackedDocumentLogEpsilonProbabilityMeasure` represents a packed document-wise
measure over log epsilon, and `epsilon_ztc_complete_coefficient_row_pdf`
integrates a complete present-edge threshold/positive-precision field into one
complete coefficient-row PDF. That result is an ordinary PDF operand of the
single PDF-plus-scalar-budget selector.

The former `frozen_epsilon_ztc_edge_field.py` did not load an artifact, resolve
a replica, parse a manifest, verify model/source/basis/topology identity, verify
payload bytes or digest, or construct the log-epsilon measure. Its binder merely
attached an already-instantiated tensor to caller-owned topology. That facade,
its header exports, and its audio-only immutable-authority carrier chain are
deleted rather than retained as an implied implementation.

A content-addressed catalog and publisher, bounded payload decoder and digest
verification, configured-budget-distribution pushforward, and immutable source
authority covering every admitted source remain missing. No epsilon-ZTC prior
producer is connected to training or evaluation. This correction makes no
transport, numerical, runtime, evaluation, training, or acceptance claim. No
source or configuration was executed.

## R63 — 2026-09-01 — pushed duplication-collapse import receipt

Authority — the user-authored refactoring requirements are quoted in R26 and
R61. This entry records compilation and importability only; it makes no
training, evaluation, numerical-quality, acquisition, or acceptance claim.

Commit `e54bb71ccd1c40d8d60939a360b7cdd53a61dc53` was pushed from this
MacBook checkout to `origin/main` and workstation branch
`runtime/shared-representation-collapse` before workstation execution. The
MacBook repository compiled `src`, `codec`, and `tools`; its non-accelerator
environment imported the shared header, sole source-operation router, and the
audio, Haar, and finite-product evaluators. Importing the installed accelerator
transformer stack on the MacBook stopped at its absent external `triton`
dependency.

A newly created, clean detached ws-2 worktree at
`/home/user/attn_demo-runtime-e54bb71c` resolved the exact pushed revision.
Its frozen environment compiled `src`, `codec`, and `tools` and imported the
shared header, source router, checkpoint evaluator, ordinary trainer, and
autoembedding trainer:

> ```text
> REMOTE_REVISION e54bb71ccd1c40d8d60939a360b7cdd53a61dc53
> REMOTE_TORCH 2.13.0+cu130
> REMOTE_IMPORTS ok
> ```

No persistent test or fixture was created, pytest was not invoked, and no
trainer or evaluator workload was launched.

## R64 — 2026-09-01 — value-free fine-to-coarse log-linear PDF

Authority — User, 2026-09-01:

> why not recover these next? 'true pre-read skipping' isn't important as a
> feature when, as noted earlier, we always have our good friend the fine to
> coarse log linear pdf (fine pdf of drop exp higher than coarse, sampled from
> uniformly) for situations where want budgets but don't want an inductive
> bias about 'scales'.

Implementation — `fine_to_coarse_log_linear_complete_coefficient_row_pdf`
is a source-neutral, topology-only producer. For row `r` in document `d`, it
uses the literal row refinement stage `s_r`, the document's maximum present
stage `S_d`, and one replayable right-closed uniform endpoint `u_d` to compute

> ```text
> pi[r] = exp((s_r / S_d) * log(u_d))
> ```

with the stage fraction defined as zero when `S_d == 0`. Coarsest rows
therefore have weight one, finest rows have the uniform endpoint, intermediate
weights are log-linear, and a stage-zero-only document has the uniform PDF.
The endpoint key contains the immutable source identity, the existing
selection replay seed, and a producer-specific stable salt.

Integration — the producer is admitted as
`fine_to_coarse_log_linear_complete_coefficient_rows_v1` by the existing
selection parser and path descriptor. Training microbatch preparation and
checkpoint evaluation pass the existing replay seed into PDF realization as
operational draw state. The resulting tensor remains the ordinary complete-row
PDF beside the ordinary scalar document budget; no selector field, alternate
selector, source case, value statistic, or model route was added. Roots,
source-mandatory nodes, ancestor closure, weighted proposal ranking, node costs,
and the budget floor remain owned by `select_coefficient_row_pdf_budget`.

Replay preservation — `right_closed_counter_uniforms` now owns the historical
`(mantissa + 1) * 2^-53` lowering in `src/data/source_sampling.py`. Both the
existing coefficient-row replay draw and the log-linear endpoint use it. The
procedural-source `counter_uniforms` midpoint convention is unchanged, and the
uint64-to-float lowering has one source-neutral module owner.

This is static working-tree evidence only. No source or configuration was
executed, no persistent test or fixture was added, pytest was not invoked, and
no runtime, numerical-quality, evaluation, training, or acceptance claim is
made.

## R65 — 2026-09-01 — frozen prior authority split and prepass correction

Authority — User, 2026-09-01:

> why not recover these next? 'true pre-read skipping' isn't important as a
> feature when, as noted earlier, we always have our good friend the fine to
> coarse log linear pdf (fine pdf of drop exp higher than coarse, sampled from
> uniformly) for situations where want budgets but don't want an inductive
> bias about 'scales'.

Agenda correction — the sampled-budget fixed-point proof recorded in R15 and
`epsilon-ztc-RECORD.md` R5 applies to `pi = F_theta(S)` when `S` is selected by
that same `pi`. It does not apply to an exogenous complete-frontier producer:

> ```text
> pi_complete = F_theta(X_complete)
> B ~ P_B
> S_b = R(X_complete, pi_complete, b, U)
> ```

`X_complete` is fixed before the producer and selector. Therefore no selected
relation feeds the estimator and the dataflow is acyclic for every budget in
`P_B`'s support. The estimator field is emitted by one ragged batched causal
attention evaluation over all present edges, not by a recurrent or serialized
proposal procedure. This construction intentionally pays for a complete-
frontier estimator prepass. The source-neutral fine-to-coarse log-linear PDF
remains the value-free producer for budgets without that learned prior, so
universal pre-read omission is no longer an acceptance frontier.

Implementation — the frozen document-field catalog and frozen model artifact
have separate responsibilities. `src/data/frozen_epsilon_ztc_catalog.py` is a
strict fixed-identity cache/evidence store. Its document key binds the whole
source-member authority, dataset configuration, source identity, complete
layout/topology, checkpoint, training contract, resolved model, and producer
revision. Publication writes contiguous `E x 2` fields incrementally; loading
uses verified dataset-service ranges and refuses absent identities, slice
digest mismatches, nonfinite fields, and nonpositive precision.

`src/data/frozen_epsilon_ztc_model_artifact.py` carries only the immutable
checkpoint/model authority and therefore does not enumerate document
identities. `codec/frozen_epsilon_ztc_online_runtime.py` resolves that artifact
once and retains its source-member and preconditioning contracts for online
full-frontier evaluation of subsequently planned identities. The new
local-only `codec/frozen_epsilon_ztc_model_publication.py` streams the exact
checkpoint into its immutable blob in bounded blocks, validates the copied
checkpoint's retained contract, writes the strict manifest, and atomically
publishes the ordinary dataset descriptor last.

Static evidence — exact-name and diff inspection cover the strict artifact
schemas, descriptor/digest relations, bounded transports, fixed versus
unbounded identity split, and explicit local-only remote boundary. No source
or configuration was executed. No test or fixture was created, pytest was not
invoked, and this entry makes no runtime selector, acquisition-goodput,
numerical-quality, evaluation, training, or four-source acceptance claim.

## R66 — 2026-09-01 — complete producer plumbing and catalog binding

Authority — User, 2026-09-01:

> why not recover these next? 'true pre-read skipping' isn't important as a
> feature when, as noted earlier, we always have our good friend the fine to
> coarse log linear pdf (fine pdf of drop exp higher than coarse, sampled from
> uniformly) for situations where want budgets but don't want an inductive
> bias about 'scales'.

Static integration evidence — every admitted complete-row PDF producer now has
one pure-data case and one strict mapping round trip. Existing literal string
configurations for uniform, fine-to-coarse log-linear, Opus telescope, and
current-full-frontier producers remain valid. Frozen-online and frozen-catalog
cases retain their complete immutable artifact reference and discovery product;
descriptors hash the whole serialized producer, and runtime lookup compares the
whole product rather than a generic name.

Ordinary and autoembedding training open their one configured producer runtime
once with the experiment. Checkpoint evaluation collects every distinct full
producer product across member selections, opens each once, and uses exact
product equality when realizing documents. Training, autoembedding, evaluation,
and catalog publication call the same `realize_task_basis_source` signature.
The source-neutral identity projection covers audio, Haar, motion, and
pulse-echo plans; frozen-catalog binding adds no source-kind branch.

The fixed-catalog flow is literal and live in the shared source operation:

> ```text
> publication field -> immutable catalog -> verified replica resolution
> -> packed source/document/layout identity binding -> E x 2 field
> -> exact configured-budget measure -> complete-row PDF
> -> existing PDF-plus-scalar-budget selector
> ```

The manifest and model-artifact loaders share one strict JSON decoder that
rejects duplicate object members and non-JSON constants. Descriptor, range,
destination, byte-length, per-slice digest, and whole-blob digest relations are
verified. Catalog publication and binding use fixed 8 MiB host covers rather
than allocating one whole host `E x 2` field; the only full field allocation is
the logical device result consumed by PDF lowering. Zero-edge catalogs and
zero-row PDFs remain legal. Shared document-layout splitting and `_replace`
own local identity projection without a source-specific carrier or repeated
field-by-field product transcription.

The sole realized selector remains exactly two tensors named
`coefficient_row_budget` and `complete_coefficient_pdf`. Producer descriptors,
artifact authorities, budget laws, replay seeds, measures, and runtime objects
do not enter it. The log-linear producer remains connected through the same
source realization branch and is not a dead prior or alternate selector.

Closure — the frozen-online opener no longer imports the model publisher or
requires deployment HEAD to equal the retained producer revision. Publication
alone owns clean committed revision derivation and rechecking; runtime
compatibility verifies the immutable checkpoint, retained training contract,
and model configuration identities. The dead singular catalog identity,
document-layout hash, and field-binder adapters and their header exports are
deleted. Publication and packed source realization now use only the plural
identity/binder operations over the one shared document-layout split.

Evidence boundary — no source or configuration was executed. No test or
fixture was created, pytest was not invoked, and no importability, numerical,
artifact-publication, evaluation, training, or four-source acceptance claim is
made.

## R67 — 2026-09-01 — exact-revision runtime and prior-algebra receipt

Revision relation — commit
`4ffc9bc099f6883c105b8044e366a6ce2f00916d` was present at both the GitHub
`main` ref and the workstation runtime ref before execution. The workstation
used a fresh detached worktree at that revision. Whole-tree bytecode compilation
completed on both machines, and the provisioned accelerator interpreter loaded
the header, producer serialization, experiment/runtime binding, shared source
operations, immutable model and field paths, and catalog publisher together.

Inductive example — the value-free log-linear producer was evaluated on one
stage-0/1/2 document and one stage-0-only document. It produced the literal
coarse/middle/fine relation `[1, sqrt(u), u]`, measured by
`middle^2 / fine == 1.0`, while every stage-zero row remained one. Its complete
producer mapping round-tripped structurally. The public selector product still
reported exactly the two tensor fields `coefficient_row_budget` and
`complete_coefficient_pdf`.

Budget-measure example — an inclusive-uniform scalar budget over three
attainable rates became a ragged log-epsilon measure with three atoms of mass
`1/3` and total mass one. Integrating two distinct positive-precision edge
fields produced root weight zero and distinct edge priorities
`[1.0, 0.6185707518935303]` after the admitted document-local PDF scaling.
This exercises the actual budget-law pushforward and field-to-complete-row-PDF
functions, not a narrative approximation or a second selector.

Evidence boundary — no persistent test/fixture, pytest, trainer, evaluator,
dataset service, artifact publisher, or donor codec was run. This receipt
establishes compilation, imports, producer serialization, selector cardinality,
log-linear algebra, probability-mass conservation, and edge-priority
integration only. End-to-end retained evaluation and four-source acceptance
remain open.

## R68 — 2026-09-01 — reject document-catalog and post-selection forks

Authority — User, 2026-09-01:

> 'duplicated source transport' 'duplicated checkpoint evaluatoin' 'duplicated s tructural match integration module' all of that has to be corrected in turn to avoid even the appearance of forking or cased-by-document tensor operations or data preparation specializations after we have selected coefficients of a certain dimensionality and sparsity pattern from a signal source.

> "  - mandatory enumeration of every configured source member,
>   - a separate catalog-backed selectable PDF producer,
>   - two coequal publisher systems,
>   - splitting every packed layout back into singleton layouts merely to
>     obtain identities." all these gotta go byebye...

Correction — the finite per-document epsilon field catalog, its every-member
publisher, its second selectable PDF producer and runtime branch, and the
packed-layout-to-singleton transcription are deleted. The external learned
producer is the one immutable frozen estimator model artifact; it emits the
same source-neutral complete-row PDF consumed by the sole PDF-plus-budget
selector. Historical R65–R67 statements about a coequal document-field path
remain provenance only and are superseded by this authority.

Evidence boundary — no source or configuration was executed. No test or
fixture was created, and pytest was not invoked.

## R69 — 2026-09-01 — generic transport and packed checkpoint evaluation

Authority — User, 2026-09-01:

> 'duplicated source transport' 'duplicated checkpoint evaluatoin' 'duplicated s tructural match integration module' all of that has to be corrected in turn to avoid even the appearance of forking or cased-by-document tensor operations or data preparation specializations after we have selected coefficients of a certain dimensionality and sparsity pattern from a signal source.

Implementation — the audio-only selected-row carrier and byte-range reader are
deleted. Audio analysis now consumes the ordinary dataset-service selected-row
relation, preserving only its genuine sample-rate, container, and source
analysis operands.

Checkpoint evaluation now plans and analyzes each source member's complete
identity population once. Members are grouped by the complete selection
preparation and replay seed, their prepared coefficient packets are composed
into one heterogeneous ragged microbatch, and the model executes that packed
relation once per distinct product. The decoded packed relation is partitioned
only when assigning exact source-authored metric and terminal presentation
ownership. Singular artifact receipts select representatives from that already
computed interpretation and do not repeat planning, analysis, or model work.

The motion and pulse-echo source arms now share finite-product request
compilation and coefficient materialization. Their structural match remains
only around genuinely different raw-source acquisition; there is no duplicate
post-acquisition tensor-preparation arm.

Evidence boundary — static inspection and diff checks only. Source and
configuration were not executed, no test or fixture was created, and pytest was
not invoked.

## R70 — 2026-09-01 — first committed import and static-lint receipt

Revision `22ca0cf2ae0b3b1b0f59997336136d649cd80c44` was pushed to
`origin/main` and `ws2hub/runtime/shared-representation-collapse` before
execution. Whole-tree bytecode compilation completed locally. The Mac import
closure stopped in the external `de_fault_transformer` package because the Mac
environment has no Triton installation. A clean detached ws-2 worktree at the
same revision compiled the tree and imported the shared header, source
operations, checkpoint evaluator, experiment opener, and selection serializer;
the worktree was then removed.

Static lint of that committed revision found one transport-refactor regression:
the retained `AudioChirpletRateAuthoritySelection` annotation no longer had its
type import. It also found a stale header import and unused local bindings. The
executed revision remains preserved; the corrections are made in the following
commit rather than rewriting its evidence.

No test or fixture was created, pytest was not invoked, and no training,
checkpoint evaluation, or artifact publication was run.

## R71 — 2026-09-01 — remove post-selection coordinate forks

Authority — User, 2026-09-01:

> 'duplicated source transport' 'duplicated checkpoint evaluatoin' 'duplicated s tructural match integration module' all of that has to be corrected in turn to avoid even the appearance of forking or cased-by-document tensor operations or data preparation specializations after we have selected coefficients of a certain dimensionality and sparsity pattern from a signal source.

Implementation — the shared coefficient metric accumulator now retains only
total task-coefficient MSE, population-normalized task-coefficient MSE, and
scalar-lane histogram KL. Selection/support counts, precision/recall,
conditioning-policy decompositions, and their cross-term are no longer
published metric columns. The coefficient-error covariance and
coefficient-time tables, selection and epsilon-rate observation tables,
source-specific temporal/Mel/histogram relations, mixed-radix metric-coordinate
helpers, per-source coordinate names and normalization operands, and their
header exports are deleted. Named source-form MSE begins only after terminal
exact synthesis. Historical temporal/covariance execution recorded in R48 and
R49 remains evidence about those revisions, not current requirement or output
authority.

Terminal exact source synthesis remains source-owned. Its packed decoded
metadata partition now uses one compact set of contiguous document/row group
boundaries instead of expanding a row-sized document-to-source routing tensor
and repeating `nonzero`/`index_select` per source group. Presentation passes
the complete configured representative tuple to the already plural publisher
once per source group and selection instead of invoking it once per document.

Evidence boundary — static source inspection, reference search, and diff
checks only. Source and configuration were not executed, no test or fixture
was created, and pytest was not invoked.

## R72 — 2026-09-01 — one packed topology lowering

Authority — User, 2026-09-01:

> 'duplicated source transport' 'duplicated checkpoint evaluatoin' 'duplicated s tructural match integration module' all of that has to be corrected in turn to avoid even the appearance of forking or cased-by-document tensor operations or data preparation specializations after we have selected coefficients of a certain dimensionality and sparsity pattern from a signal source.

Implementation — `lower_declared_document_layout` now canonicalizes the whole
ragged document pack in document/address order, canonicalizes the packed
schedule once, selects ragged coordinate rows once, and invokes one packed
`construct_product_refinement_index`. The former per-document slices, local
root namespace rebasing, index tuple, subsequent repack, and repeated scalar
device-to-CPU boundary transfers are deleted.

The product-refinement constructor consumes packed schedules and ragged
coordinates directly. It streams schedule digit columns without materializing
an `N×R`, `N×event`, dense-arity, or full-prefix tensor; document identity is
the leading causal key, and the result retains exact mixed-radix edge digits,
temporal-key precedence, parent relations, and coefficient identities.

Evidence boundary — static source inspection and diff checks only. Source and
configuration were not executed, no test or fixture was created, and pytest was
not invoked.

## R73 — 2026-09-01 — second-wave committed import correction

Revision `f6a4d3d8159fba47941b8b7ca8146b26359dc5b5` was pushed to
`origin/main` and `ws2hub/runtime/shared-representation-collapse` before
execution. Changed-file lint and whole-tree bytecode compilation completed on
the Mac. A clean detached ws-2 worktree at that exact revision then exposed one
stale import: the reduced finite-product terminal relation referenced a removed
named finalizer even though the synthesis accumulator already owns the exact
reconstructed `PackedSampledFields` product.

The executed revision is preserved. This following commit removes the stale
import and returns the accumulator's composed reconstruction directly; it does
not reintroduce a wrapper or another source-form carrier.

No test or fixture was created, pytest was not invoked, and no training,
checkpoint evaluation, or artifact publication was run.

## R74 — 2026-09-01 — terminal representative-owner import correction

Revision `bcafd1584eb818bc6ed5e7093b43c47a9e7fbc9f` was pushed to both
configured repositories before execution. Its clean detached ws-2 import found
that the reduced terminal sampled-field module still imported representative
selection from the deleted metric-table owner. The surviving sole owner is
`codec.task_basis_artifacts`; this following commit imports it directly. The
correction creates no wrapper, source case, or per-document tensor path.

No test or fixture was created, pytest was not invoked, and no training,
checkpoint evaluation, or artifact publication was run.

## R75 — 2026-09-01 — heterogeneous packed-lowering algebra receipt

Revision `f2fa88e56f0d79f06846e4c6a743c8c98c81897f` was pushed to both
configured repositories before execution. Whole-tree compilation and the
production header/source-operations/checkpoint-evaluator import closure passed
in a clean detached ws-2 worktree.

A second clean detached worktree constructed one heterogeneous coefficient
pack with the literal rank cases Haar `(R=2,T=0)`, audio `(R=1,T=1)`, motion
`(R=3,T=1)`, and pulse-echo `(R=4,T=2)`. The one packed lowerer produced row
counts `[5, 3, 9, 17]`. Scattering the serialized coefficient relation back
through its retained input positions had maximum absolute residual `0.0`.
Parent-before-child violations and cross-document order violations were both
zero.

The same run compared the packed epsilon edge×measure reduction against a
direct dense two-atom sigmoid integral. Maximum absolute PDF residual was
`4.440892098500626e-16`, and every causal-root row retained exactly zero PDF
weight. Both detached worktrees were removed after execution.

No persistent test or fixture was created, pytest was not invoked, and no
training, checkpoint evaluation, or artifact publication was run.

## R76 — 2026-09-01 — committed authority-collapse import evidence

Implementation evidence — revision `6f3ca4fd` was pushed to `origin/main` and
`ws2hub/runtime/shared-representation-collapse` before execution. Local
whole-tree compilation and literal parsing of all 60 retained configurations
succeeded. The Mac import closure was blocked only by the environment's
missing Triton installation. A clean detached ws-2 worktree at the exact
revision compiled successfully and imported the changed shared boundaries,
including remote retention, artifact publication, checkpoint state, packed
model execution, source operations, sampled-field transport, presentation,
and configuration parsing.

This receipt is implementation evidence, not a user quotation. No persistent
test or fixture was created, pytest was not invoked, and no training,
evaluation, numerical-quality, or four-source acceptance claim is made.

## R77 — 2026-09-01 — exact report and nested-source schema collapse

Implementation evidence — aggregate evaluation reports, member reports, and
quality relations now have one typed exact parser and binder consumed by both
training-trajectory construction and the terminal evidence receipt. The two
transcribed report parsers and coercive Boolean interpretation are removed.
Telemetry and report files use the one duplicate-key- and non-finite-rejecting
literal JSON decoder.

The audio chirplet frame, Opus rate authority, Haar, Dragon, motion, pulse
echo, finite-product functional, parametric scenegraph, source-sampling range,
and coefficient-population preconditioning schemas reject undeclared nested
keys and coercive scalar aliases through the shared literal numeric authority.
The evaluator statistical-dataflow proposal is now a historical tombstone;
the Opus document no longer promises deleted audio-only report leaves; and the
epsilon-ZTC algorithm tombstone no longer claims that a current producer is
future, absent, or necessarily cyclic.

Evidence boundary — this entry records working-tree source inspection and
static syntax/diff checks only. Source and configuration were not executed, no
test or fixture was created, and pytest was not invoked.

## R80 — 2026-09-01 — third-wave executable-authority deletion

Authority — User, 2026-09-01:

> "code review the entire repository for inlining, code duplication, feature duplication, ambiguity of authority, or 'fallback' code."

Implementation evidence — the training-series tool's partial `json.loads`
aggregate-report parser is deleted. The one exact report parser now retains
the already-mandatory evaluation scope in its bound aggregate product. The
series opens and binds each initial/middle/final aggregate once, passes those
same immutable products to trajectory construction, and derives its uniform
scope from them. Exact field sets, duplicate-key refusal, literal scalar types,
format identity, source-member cardinality/order, and training-contract digest
binding remain owned by `codec/task_basis_evaluation_reports.py`. The report
parser lowers exact typed field maps into its immutable products with keyword
composition rather than repeating positional field transcription.

Ordinary training and production autoembedding retain their distinct envelope
formats, model-state scopes, training states, and optimizer/model payloads.
Their duplicated `publish_file_atomic(lambda: torch.save(...))` blocks are
deleted: `codec/task_basis_checkpoint_state.py` is the one torch serialization
and durable-publication owner used by both trainers.
The ordinary checkpoint model-state scope is no longer an unowned trainer
literal: the shared format module names it and the checkpoint binder verifies
it together with the envelope format and training-contract digest.

Nineteen historical executable configuration leaves are deleted: joint RTX
5090 revisions r2-r7; production-autoembedding H200 r4 and RTX 5090 r6, r9,
and r12; the dated series03-series07 leaves; and the superseded population-
preconditioned variants. Their only configuration references formed a closed
historical import chain. Existing immutable run and figure receipts that name
those former paths remain historical evidence; no current run surface imports
them. The current model default, shared source/population/evaluation/
presentation fragments, current H200 run surfaces, and the 320/640 ragged
batch authority remain.

The repository overview now lists the retained production-autoembedding tool
and current H200 configuration in its executable boundary. Its prior blanket
claim that autoembedding entrypoints were absent is narrowed to the actually
deleted substitute probe-autoembedding paths; the separate backbone-free
policy over the production embedding/unembedding modules is no longer both
implemented and denied by the authority prose.

The 530-line `aligned-program-pair.md` is deleted because every named Vine
tool and artifact is absent and that compiler campaign is outside this
repository's current boundary. Its last stale `figures/vine_lowering`
reference is removed from the historical authority note. The 148-line
production-boundary diagnosis is reduced to a 19-line dated tombstone; its
present-tense commands naming deleted selectors, publishers, video modules,
and restoration work no longer compete with the SPEC/AGENDA/RECORD and current
representation authority.

Static inspection found no remaining training caller of the deleted report
parser, no trainer-local torch checkpoint publisher, no live configuration
import of the deleted leaves, and no live Vine tool or artifact reference.
Dataset-descriptor serving and remote retention/controller paths now decode
persisted descriptors, contracts, manifests, telemetry relations, and receipts
through `src.literal_json.literal_json_loads`; their permissive direct
`json.loads` alternatives are deleted. Dataset-service wire framing remains
owned by the dataset service and is not confused with persisted artifact
authority.
`git diff --check` reports no whitespace error. Source and configuration were
not executed, no test or fixture was created, and pytest was not invoked.

## R79 — 2026-09-01 — source-neutral external-prior and plural realization

User authority is quoted verbatim in the SPEC sections “external priors are
ordinary PDF operands,” “eliminate specialized shared semantics,” and “one
parallel ragged edge field.” This entry is implementation evidence, not an
additional user quotation.

The audio-named `OpusRateTelescopeCompleteCoefficientRowPDFProducer`, its
serialized global case, path descriptor, runtime branch, header export, and
central global-producer match are deleted. The surviving selection coordinate
is `SourceOwnedCompleteCoefficientRowPDFProducer`: it identifies no source or
codec and carries no source operands. The one integration module structurally
selects a total four-source relation: audio uses its configured Opus donor
telescope, while Haar, motion, and pulse-echo use the existing source-neutral
fine-to-coarse log-linear functional with their immutable identities and the
same replay seed. This is an explicit source-integration case, not a selector
fallback or an inference from coefficient values. Opus packet transport,
decode, rate telescope, and compact comparator evidence remain entirely in the
audio source modules. Their result crosses the integration boundary only as
the ordinary complete-row PDF tensor plus opaque source-owned evidence. The
transient audio-only product which merely repacked that tensor and evidence is
also deleted.

Estimator realization is now plural by construction. Training and checkpoint
evaluation both call `realize_analyzed_task_basis_sources` with the complete
active source-member and analyzed-source tuples. Current and frozen epsilon-ZTC
producers invoke the packed estimator PDF operation once over those tuples.
The former singleton analyzed-source function, its `(member,)` / `(source,)`
repacking and `[0]` projection, and the dead analyze-then-realize public wrapper
are deleted. Uniform, fine-to-coarse, and source-owned priors use the same
plural result boundary without pretending that their source-local algebra is a
global source kind.

The finite-product integration also calls the shared
`packed_field_source_form_interpretation` owner directly. The former
`interpret_finite_product_field_output` function and export, which only
forwarded the same operands and a functional name, are deleted after replacing
both callers. The three-function `finite_product_chirplet_relation.py` facade
is likewise deleted: allocation and accumulation now call the shared synthesis
accumulator directly, finalization reads its `reconstructed` product, and the
facade's header exports are gone.

Evidence boundary — exact-name searches, caller inspection, static AST parsing,
and diff checks only. Source and configuration were not executed, no test or
fixture was created, and pytest was not invoked. No runtime, numerical-quality,
training, evaluation, donor-quality, or four-source acceptance claim is made.

## R83 — 2026-09-01 — publication and incomplete-API deletion

Authority — User, 2026-09-01:

> "code review the entire repository for inlining, code duplication, feature duplication, ambiguity of authority, or 'fallback' code."

Implementation evidence — the atomic publication transaction moved from the
codec package to the neutral `src/artifact_publication.py` boundary. Its one
pending-file transaction now exposes both callback and streaming forms. Every
existing model, checkpoint, evaluation, figure, presentation, controller, and
tool publisher imports that owner. The audio-media corpus and Opus-donor packet
builders use its streaming transaction, and their manifests and descriptors
use its byte/JSON publication operations. Their direct corpus, packet,
manifest, and descriptor writes are deleted. Literal JSON publication rejects
non-finite numeric constants, matching the strict persisted-artifact reader.

The unused `src/terminal_host.py` module and the unused complete-sequence scene
renderer are deleted. The finite-product request alias which only unpacked a
plan and forwarded to `compile_finite_product_task_basis_value_request` is
deleted after its sole caller was changed to the actual owner. Coefficient
population table packing and table-to-row binding remain implementation stages
of the one configured-preconditioning operation, but are no longer exported as
two incomplete competing public APIs. The pulse-echo masked gather no longer
calls its safe inactive key a fallback; this was a misleading local name, not
an alternate acquisition policy.

Evidence boundary — caller and exact-name searches plus `git diff --check`
only. Source and configuration were not executed, no test or fixture was
created, and pytest was not invoked. No training, evaluation, dataset build,
artifact publication, or four-source acceptance claim is made.

## R84 — 2026-09-01 — second whole-repository authority review

Authority — User, 2026-09-01:

> "code review the entire repository for inlining, code duplication, feature duplication, ambiguity of authority, or 'fallback' code."

Continuation authority — User, 2026-09-01:

> "wipe out these bihs. document this previous turn in repo. thereafter i want a total elimination of all 16 issues, then the 'additional concrete duplications' eliminated as well. there should be a substantial reduction in the volume of source code, documentation, 'tests', 'scripts', 'helpers', etcetera. this does not entail the removal of features and you and i both know it."

Review evidence — the clean tracked tree at revision `3ec401f6` contains 410
files, including 120 Python sources (41,326 lines), 77 JSON configurations or
artifacts, and 43 Markdown documents. Three independent static reviews covered
coefficient/data authority, training/evaluation/publication, and public/dead
surfaces. Exact-name searches, AST body comparison, import inspection,
configuration inspection, and tracked-artifact identity comparison established
the sixteen-family elimination ledger appended to the AGENDA.

The highest-impact contradictions are literal. Source analysis reads every
complete coefficient before the PDF-plus-budget selection, and learned
full-frontier realization reads it again. Per-source prepared packets coexist
with their packed copy. Checkpoint loading binds and discards a verified
product before evaluation binds and scans it again. The two trainers retain
separate optimizer, telemetry, checkpoint-envelope, and checkpoint-lifecycle
implementations. Report outputs and representative artifacts are written and
then independently reparsed by trajectory and retention code. Audio source and
Opus donor paths separately lower the same complete-row request, and the donor
telescope repeatedly transforms its terminal reference.

The review also corrected two prior completion statements. The Haar task-basis
module imports `compile_haar_task_basis_layout` directly from its implementation
module because the header does not export it. The claimed deletion of
TinyStories-era material is false: tracked `data/indexes` and `data/splits`
occupy approximately 172 MiB and 86 MiB respectively, have no live caller, and
sit outside both the repository boundary and dataset-service authority.
Tracked `.rsync-partial` evidence and byte-identical report/figure media add
further competing artifact locations.

The review deliberately excludes required specialization: source-owned audio,
motion, pulse-echo, and Haar analysis/synthesis laws; immutable Opus decoding;
and explicitly selected terminal image/video/audio presentation. No per-source
branch was found in `src/dnn`, and no dataclass, root-level Morton/transform
implementation, `CoefficientBatch` model ingress, or exception-driven runtime
fallback remains.

One clean detached ws-2 diagnostic imported the Haar compiler from its current
implementation module and lowered shapes `(5,7)`, `(8,4)`, `(1,1)`, and
`(3,2)`: expected and actual row counts were `[35,32,1,6]`, with 74 total rows,
51 edges, zero parent-stage inversions, and zero cross-document edges. The
failed preceding header import is the authority defect; the lowering algebra
itself is not rejected.

No source or configuration was changed during the review, no test or fixture
was created, and pytest was not invoked. R84 makes no completion claim: every
unchecked AGENDA row is an implementation/deletion ticket.

## R85 — 2026-09-01 — whole-repository authority elimination

Authority — User, 2026-09-01:

> "code review the entire repository for inlining, code duplication, feature duplication, ambiguity of authority, or 'fallback' code."

Continuation authority — User, 2026-09-01:

> "wipe out these bihs. document this previous turn in repo. thereafter i want a total elimination of all 16 issues, then the 'additional concrete duplications' eliminated as well. there should be a substantial reduction in the volume of source code, documentation, 'tests', 'scripts', 'helpers', etcetera. this does not entail the removal of features and you and i both know it."

Implementation — every R84 ticket now has one surviving owner. Value-free PDF
producers select before source-value acquisition. Current/frozen learned
producers use one bounded complete-value fold, evaluate the ragged batched
epsilon-ZTC field from that temporary frontier, and seed the selected-row cache
without rereading the source. Row energy is consumed into intrinsic epsilon and
document statistics and is not retained. Source-owned, fine-to-coarse,
current-frontier, and frozen-online producers are distinct literal cases; a
source without an external prior refuses the source-owned case rather than
silently using the fine-to-coarse law.

One packed materialization and encoder packet now own each heterogeneous
microbatch. Source groups retain compact spans instead of singleton packets,
copied values, or per-document source strings. Audio source and donor analysis
share one requested-row compiler; the Opus telescope transforms each terminal
reference once per cover. Sampled-field error, metric identity, source-form
publication, video publication, dataset publication, artifact digests, literal
mapping reduction, checkpoint binding, report parsing, evidence references,
and remote retention products each have one owner.

The two training policies now share batch geometry, optimizer finalization,
telemetry, checkpoint publication, output mapping, midpoint timing, and the
initial/middle/final lifecycle. Production autoembedding binds exactly the four
production coefficient-affine modules, never loads or executes either trunk,
and closes the same task-space metric, source-form presentation, trajectory,
evidence-reference, and Mac-side retention relation under its own strict
checkpoint format. One loaded configuration product flows from each CLI
boundary through runner, trainer, evaluator, and controller without repeating
the import fold.

The post-ledger sweep removed the detached epsilon-ZTC metric/training stack,
repacked encoder receipts, an unreachable dense two-dimensional attention
branch, repeated relation intersections, a metadata-embedding wrapper, dead
FLOP and arrival-queue accounting, unused evaluation/checkpoint dispatchers,
duplicated metric and retention carriers, product-only destructuring, and dead
Dragon demonstration programs. No model-side source or modality branch,
fixed-channel coefficient path, dataclass, function registry, `partial`
dispatch, exact cross-file function-body clone, or tracked test remains.

Configuration composition now has one joint H200 composition root, one
deployment-neutral four-source population, one shared uniform-PDF/budget/ragged
batch fragment, and policy-only training leaves. Four obsolete coequal design
notes, one obsolete repository-local post-run skill, an empty submodule file,
the old literal-lint program, text-era workers, TinyStories indexes, repair
corpora, tracked partial transfers, and six byte-identical report copies were
removed. Every remaining figure/report artifact is byte-unique; all unique
retained evidence and the two live procedural Among Us source assets remain.

Static inventory — the prospective committed tree contains 293 files: 121
Python files totaling 40,076 lines, 75 JSON files, and 36 Markdown files. R84's
reviewed tree contained 410 files and 41,326 Python lines. The feature-bearing
Python surface therefore fell by 1,250 lines while adding the autoembedding
runner/evaluator closure and shared lifecycle/configuration owners. Full-digest
SHA-256 grouping found no duplicate among the 285 currently existing tracked
files; removed duplicate media had already been reduced to their authoritative
copies.

Evidence boundary — all 121 prospective Python files parse as Python syntax;
local-import resolution is complete; deleted-symbol, obsolete-path,
dataclass/registry/partial, tracked-test, and exact AST-clone searches are
empty; `git diff --check` passes. This is static integration evidence only.
Repository source and configuration have not yet been executed at this dirty
revision, no test or fixture was created, and pytest was not invoked. The exact
revision must be committed and pushed before local or workstation execution.

## R86 — 2026-09-01 — pushed whole-repository integration evidence

Implementation evidence — revision
`33bb6c6749665430d84e83895170bbed19aa6214` was committed with the complete
non-ignored worktree and pushed to `origin/main` and
`ws2hub/runtime/shared-representation-collapse` before any repository source or
configuration was executed.

On the Mac, whole-tree bytecode compilation completed for `src`, `codec`,
`tools`, and the two retained procedural Among Us source assets. All 43 JSON
configuration files then folded successfully through the one
`LoadedConfiguration` import algebra. The wider shared import closure reached
the known host-environment boundary in the pinned external
`de_fault_transformer` package: its adaptive scalar projection imports Triton,
which is not installed on this Mac. The failure occurred outside this
repository before the changed accelerator modules were imported.

On ws-2, the pushed workstation branch resolved to the exact same revision. A
new clean detached worktree at `/home/user/attn_demo-runtime-33bb6c67` compiled
the same complete source surface, folded all 43 configurations, and imported
`src.data.header`, source operations, checkpoint state, typed evaluation
reports, the shared checkpoint evaluator, the production-autoembedding
binding, the shared training runtime, and the remote retention controller.
Bytecode was redirected to an explicit temporary directory outside the
checkout. The checkout remained clean and an exit trap removed both the
temporary worktree and bytecode directory; a following read-only check
confirmed that the worktree was absent and the workstation branch still named
the exact revision.

No test or fixture was created, pytest was not invoked, and no training,
checkpoint evaluation, benchmark, artifact publication, or numerical-quality
claim was made. This receipt establishes import/configuration integration and
clean pushed-revision execution only; the retained four-source acceptance run
remains a separate unfinished AGENDA item.

## R87 — 2026-09-02 — analytic text population recovery opened

Authority — User, 2026-09-02:

> most critically you refused to enable the text dataset and have no reason
> for this afaict?

> text is also not raster ontologically so grow up. you cna describe all text
> rendering applications in terms of coefficeint bases just as well as
> rasterization ,and rasterization to densely materialize then convert a haar
> image sounds stupid and backwards in like 3 ways. reconcile this antinomy by
> recovering the functional behavior of the old text renderer without
> introducing performance pathologies or resolution limits by presuming image
> fine frequency a priori

Surviving specification evidence —
`src/data/text_sparse_scene_functional.sml` separates scene authorship from a
later basis query:

> val authorScene : glyphMetrics -> layoutPolicy -> seed -> text -> scene
>
> (* Querying extends one immutable Morton tree; it never re-typesets. *)
> val querySparseHaar : queryDepth -> scene -> coefficientRows

Archaeology — Git object `e2f3a8c7` contains the last decomposed implementation
of corpus selection, immutable glyph-coverage slabs, packed text layout, BVH
construction, sparse glyph-point reduction, analytic background evaluation,
and point-to-all-Haar-band scatter. Merge `af9b825b` selected the deletion-side
tree, and `9d2b8d55` had deleted the public text implementation together with
the old sparse architecture. The current shared task-basis replacement then
integrated only the procedural Dragon Haar source. This is evidence of an
unfinished migration, not authority to replace the text functional with a
dense raster or a new renderer.

State — partial. Recovery is restricted to the source-owned corpus, glyph,
layout, scene, and direct-basis functionals. Old coefficient archives,
selection/rejection machinery, Morton serializers, carriers, and model paths
are not restoration authority. Completion requires the recovered source to
join current `PackedBasisRows`, PDF-plus-budget selection, training,
coefficient metrics, and optional terminal presentation in one retained
end-to-end execution.

Recovery continuation — the exact external-replica descriptor is now retained
as `configs/data/datasets/tinystories_text_source_v1.json`. Its 21 blob rows
come from the two verified historical manifests and the already-authoritative
replica exporter; the descriptor digest is
`56d83264beed8f059972e7ea8ab807c76713e58c44b1ed8ee5ac831a2eb9b8e5`.
This publishes identity and transport operands without restoring repository-
resident corpus/index files. Query-depth and aspect lowering now remain
batched tensor relations, and the obsolete optional maximum-scale cap is
deleted rather than retained as a dense-resolution fallback.

An enabled training member is still deliberately not claimed. The repository
contains no measured TinyStories population-RMS relation for the recovered
analytic source, and the immutable replica was not locally reachable for that
measurement. Inventing identity sigmas or borrowing another image source's
statistics would contradict coefficient-preconditioning authority. The next
source-config/population revision must cite a retained measurement over this
descriptor and the declared open-dyadic sampling population.

## R88 — 2026-09-02 — generic raster population recovery opened

Authority — User, 2026-09-02:

> there's a third data loader which was specified and apaprently deleted, for
> arbitrary images known only as raster sources, e.g. literally any image ever.
> include this by using one of the canonical datasets for this package (e.g.
> the anime reference datasets) sampled uniformly rather than over a distorted
> a priori selection to ensure that neither text nor dragon curves end up
> 'entangled' in implementation for the coefficient basis, embedding,
> unembedding, etc.

Archaeology — the pre-deletion tree contains both
`src/data/sources/frame_directory.py` and later
`src/data/sources/frame_sparse_documents.py`, with Sakugabooru and cel/anime
configuration fragments. The former distorted every source by cover-resizing
and center-cropping to one fixed square. The latter coupled a generic raster
field to video-specific transport, sparse-publication, epsilon, and rejection
machinery. Neither implementation is a second coefficient contract worth
restoring.

State — partial. Recovery retains only the source capability: a declared
immutable raster catalog, uniform identity-to-member sampling, native geometry,
and decoded sampled fields. The current shared Haar layout, PDF-plus-budget
selection, coefficient preconditioning, model, synthesis, and metric paths are
the sole downstream contract. A canonical corpus replica and retained
end-to-end execution are still required.

## R89 — 2026-09-02 — source-neutral Haar convergence implemented

Authority — User, 2026-09-02:

> include this by using one of the canonical datasets for this package (e.g.
> the anime reference datasets) sampled uniformly rather than over a distorted
> a priori selection to ensure that neither text nor dragon curves end up
> 'entangled' in implementation for the coefficient basis, embedding,
> unembedding, etc.

Implementation state — the procedural Dragon field, coefficient-native text
scene, and immutable native-raster catalog now meet one
`PackedHaarDocumentSupport` layout and one shared Haar task-basis plan. Text
candidate support is a packed ragged event × rectangle relation; selected glyph
cells, exact rectangle moments, and solid-background moments remain packed and
never become singleton document products. Raster members enter through the one
`PackedSampledFields` carrier and the shared packed requested-Haar reduction;
catalog identities are uniform unsigned remainders over the complete catalog,
and duplicate member positions share one concurrent pinned dataset read and
decode within an acquisition.

The model embedding, unembedding, decoder, value loss, PDF-plus-budget
selection, synthesis, and metric reducers contain no Dragon, text, anime, or
raster-source branch. Pillow is now a production dependency because native
raster decoding is part of the production source boundary rather than an
optional plotting feature.

Evidence state — implementation only. No repository source or configuration
was executed while this tree was uncommitted. Immutable Utena/Animatrix
descriptors, measured coefficient-population preconditioning, configuration
fragments, remote execution, training, and retained figures remain pending.

## R90 — 2026-09-02 — complete Utena raster Haar population measurement

Revision `fa6a890f` measured the complete immutable
`attn_demo_utena_raster_catalog_v1` descriptor, digest
`983a5e1f9dbdf230da72200ecce73b7d68902bc651ef6fb110e35a959198a661`.
All 1,248 catalog members contributed all 1,555,200 native Haar rows each at
depth six: 1,940,889,600 coefficient rows and 5,822,668,800 RGB scalar
coefficients in total.

The retained receipt is
`figures/data_evidence/utena_raster_haar_population_fa6a890f.json`. Its compact
root-plus-six-band sufficient statistics are produced by the shared packed
Haar unitary energy telescope, not by a source-specific transform or selected
training support. The measured population RMS relation is
`[31.493502972711827, 2.4838751276816016, 1.102241039754003,
0.4598360374816907, 0.1834348564453252, 0.06212475364455882,
0.017325333214670856]` for resolution bands zero through six.

This receipt establishes source population normalization only. It makes no
training or reconstruction-quality claim.

## R91 — 2026-09-02 — complete Animatrix raster Haar population measurement

Revision `82ac6612` measured every member of immutable dataset
`attn_demo_animatrix_raster_catalog_v1`, digest
`6d6f60e4c32fe2b4f9e914b466d4957876ba7021307515084e431556690d579d`.
The 1,152 native frames retain their three declared rectangular geometries;
the measurement neither resizes nor shape-buckets them. The retained receipt
is `figures/data_evidence/animatrix_raster_haar_population_82ac6612.json`.

The measured population RMS relation for resolution bands zero through six is
`[25.133351227144782, 2.7676649506157784, 1.0350213761105043,
0.43739301394739016, 0.17758943312797365, 0.06620582966929235,
0.02000711339944162]`. Together with R90, these are two independent complete
catalog priors over the same shared Haar coordinate contract. Dataset,
source/preconditioning, population, evaluation, presentation, and deployment
seed operands remain separate configuration fragments.

## R92 — 2026-09-02 — finite populations use a complete keyed permutation

Authority — User, 2026-09-02:

> include this by using one of the canonical datasets for this package (e.g.
> the anime reference datasets) sampled uniformly rather than over a distorted
> a priori selection

Implementation state — a finite source population no longer visits identities
in catalog order. The shared population sampler derives one keyed affine
permutation of the complete configured identity period from the population
sampling seed and member name. Every identity occurs exactly once in every
period, while a short training prefix no longer inherits media, filename, or
timestamp order. This is population scheduling shared by all sources; the
raster loader neither owns a sampling fork nor narrows either anime catalog.

Configuration state — the Utena and Animatrix population fragments bind the
complete catalog cardinalities, 1,248 and 1,152 respectively, as their finite
identity periods. They do not name a smaller training pool or a held-out
partition.

## R93 — 2026-09-02 — H200 Animatrix autoembedding configuration composed

Authority — User, 2026-09-02:

> include this by using one of the canonical datasets for this package (e.g.
> the anime reference datasets) sampled uniformly rather than over a distorted
> a priori selection to ensure that neither text nor dragon curves end up
> 'entangled' in implementation for the coefficient basis, embedding,
> unembedding, etc.

Configuration state —
`configs/sit_haar_animatrix_raster_production_autoembedding_10min_h200_nkcut2_20260902.json`
composes the default continuous SiT model, ten-minute standalone production
autoembedding policy, complete Animatrix source and uniformly permuted
population, checkpoint evaluation, metric figures, raster presentation, and
portable H200 execution recipe. Its only deployment override is
`configs/deployment/nkcut2_animatrix_raster_dataset_loopback_seed.json`, which
names `127.0.0.1:49762` for a replica service running on the H200 host itself.
Neither the MacBook nor ws-2 RTX 5090 endpoint is presented as an H200 endpoint.

This record establishes configuration state only. No training, evaluation,
render, metric, throughput, or reconstruction-quality claim is made.

## R93a — 2026-09-02 — three-source Haar control population composed

Authority — User, 2026-09-02:

> there's a third data loader which was specified and apaprently deleted, for
> arbitrary images known only as raster sources, e.g. literally any image ever.
> include this by using one of the canonical datasets for this package (e.g.
> the anime reference datasets) sampled uniformly rather than over a distorted
> a priori selection to ensure that neither text nor dragon curves end up
> 'entangled' in implementation for the coefficient basis, embedding,
> unembedding, etc.

Configuration state —
`configs/data/haar_text_dragon_animatrix_control_population.json` composes the
coefficient-native TinyStories scene, procedural Dragon field, and generic
immutable-raster loader bound to the complete Animatrix catalog. The existing
order-independent source sampler assigns the three named members equal
probability. TinyStories and Dragon retain unbounded source identities;
Animatrix visits one keyed affine permutation of all 1,152 catalog members per
period. No training subset, shape bucket, quota, source weight, or source-order
schedule is introduced.

`configs/sit_haar_text_dragon_animatrix_production_autoembedding_10min_h200_nkcut2_20260902.json`
binds those three sources to the same production embedding/unembedding pair,
PDF-plus-budget policy, coefficient loss, checkpoint evaluator, and terminal
presentation machinery. The arbitrary-raster source changes only source-side
analysis, acquisition, and synthesis authority; it does not add a raster-,
text-, or Dragon-specific coefficient or model path.

This record establishes configuration state only. Execution evidence must name
the clean pushed revision and retain all three source reports and artifacts.

## R94 — 2026-09-02 — accelerator computation is not controller-gated

Authority — User, 2026-09-01:

> "the training run commits suicide if an unrelated computer is hibernating"
> dawg that's not from a spec or a user turn and you knwo it.

Implementation state — standalone production-autoembedding training and
checkpoint evaluation no longer require a controller-authored retention
environment or receipt before computation. Checkpoint provenance reads the
committed revision directly from the executing clean checkout. Copying durable
outputs back to their configured local mapping remains orchestration around the
workload, not a prerequisite, heartbeat, lease, or acknowledgement gate inside
it.

## R95 — 2026-09-02 — standalone autoembedding reads selected values only

Authority — User, 2026-08-31:

> that way of imposing budgets could be a pdf drawn from converting the eps ztc
> field into a pdf, but any pdf would do, including a uniform pdf.

Implementation state — standalone production autoembedding now realizes the
configured complete-row PDF and scalar document budget before coefficient
value acquisition. It acquires exactly the resulting selected row positions,
binds their shared population preconditioning coordinates, and discards each
document's complete value-free layout before planning the next document. It no
longer performs the complete coefficient-energy fold used to produce intrinsic
epsilon fields, metadata, and decoder targets that this backbone-free policy
does not consume. The ordinary backbone autoencoder retains that complete
measurement because its decoder and source-form evaluation do consume it.

Configuration state — the default execution recipe gives source preparation a
32-document capacity. The capacity shards already-completed independent draws
after source grouping and is absent from every source identity, coefficient
address, loss, and model relation. All shard outputs are repacked into the same
320-document physical microbatch before the production affine path executes.

## R96 — 2026-09-02 — FP32 optimizer execution is architecture-neutral

Authority — User, 2026-08-26:

> without any rampant excesses in allocation, performance, flops, runtime
> complexity, or multiplicity of specially named and string-typed special
> casing

Implementation state — the shared task-basis training owner now uses ordinary
PyTorch AdamW over FP32 master parameters and the existing FP32 accumulated
gradient buffers, then publishes each master update back to the model-dtype
parameters. It replaces the pinned dependency's unconditional SM120 fused
epilogue, which refused to construct on an H200 before any data was read. There
is one optimizer construction and update path; no accelerator-name branch or
fallback selector was added.

## R97 — 2026-09-02 — TinyStories replica and coefficient population recovered

Authority — User, 2026-09-02:

> most critically you refused to enable the text dataset and have no reason
> for this afaict?

> text is also not raster ontologically so grow up. you cna describe all text
> rendering applications in terms of coefficeint bases just as well as
> rasterization ,and rasterization to densely materialize then convert a haar
> image sounds stupid and backwards in like 3 ways.

Dataset state — the exact 21-blob
`attn_demo_tinystories_text_source_v1` replica is present on the nkcut2 runtime
host with descriptor digest
`56d83264beed8f059972e7ea8ab807c76713e58c44b1ed8ee5ac831a2eb9b8e5`.
The dataset service launched from clean pushed revision `be97a1ac` and reported
that identity, digest, and one reachable replica at `127.0.0.1:49763`.

Measurement state — the source-neutral complete-row reducer measured all raw
coefficient rows for the 16 identities declared by
`configs/data/populations/haar_tinystories_uniform_v1.json`. The clean pushed
runtime revision was `be97a1ac9fca1c7649bb93a8dc9b9f95d4e99f44`; its
receipt is retained locally at
`figures/data_evidence/tinystories_text_coefficient_population_be97a1ac/coefficient_population.json`.
The measured RMS relation is `24.35928438793859` for statistical class zero,
band zero, followed by `[1.0640820599681502, 1.0338964672521203,
0.7700759936385434, 0.6833028705012314, 0.48681586965764034,
0.28557754098423876]` for statistical class one, bands one through six. The
receipt covers 457,555 complete coefficient rows and 1,372,665 live RGB
scalars.

Implementation state — `materialize_planned_task_basis_source_values` is the
one public source-integration operation for acquiring values at planned row
positions. The generic population reducer uses the same plan, analysis,
source-authored complete-row boundary, and value materializer as every source;
the former raster-only population tool is deleted. The measured relation now
resides in the TinyStories source fragment, and
`configs/sit_haar_tinystories_production_autoembedding_10min_h200_nkcut2_20260902.json`
composes the default model, 320/640 ragged training policy, unbounded uniform
identity population, text evaluation/presentation, loopback replica seed, and
portable H200 execution recipe.

Limit — this measurement makes no training or reconstruction-quality claim.
The open-dyadic geometry law has no fixed resolution ceiling, while the current
strict configured population relation contains only observed keyed bands. A
future identity may therefore author a band beyond six. No fixed geometry cap,
borrowed sigma, nearest-band fallback, or finite training pool is introduced to
conceal that remaining unbounded-preconditioning requirement.

## R98 — 2026-09-02 — continuous Dragon identities replace the sheet pool

Authority — User, 2026-09-02:

> "a fixed pool of 12 Dragon mesh sheets;" this is also not to spec. dig
> deeper, no matter how deep it takes.

Implementation state — the deleted v1 source selected one of twelve startup-
constructed `(turns, amplitude)` pairs through a categorical parameter. The v2
source instead draws both continuous values from explicit half-open uniform
intervals as part of every source identity's 28-scalar field description. One
identity-independent execution geometry owns the Dragon crinkle grid and
icosahedron planes; its Triton kernel is the sole renderer. The sheet pool,
sheet index, pool seeds and arrays, stateful CPU SDF/texture renderer, and v1
dataset identity are deleted rather than retained as aliases or fallbacks.

Pilot measurement state — the H200 executed clean pushed revision
`834b0b0be87d522e89eba9e5d1331b39f1c02e40` through
`configs/evaluation/haar_dragon_continuous_sheet_coefficient_population.json`.
The retained receipt is
`figures/data_evidence/dragon_continuous_sheet_pilot_834b0b0b/coefficient_population.json`.
It covers all 154,560 complete coefficient rows and 463,680 live RGB scalars
for the six declared identities. Its diagnostic band-zero-through-three RMS
values are `[3.923266652495121, 0.2604480815427298,
0.09878336366318555, 0.04080264540322054]`. Six identities do not establish
population preconditioning for the unbounded continuous law. The pilot makes
no training or reconstruction-quality claim.

Population measurement state — clean pushed revision
`eb73c820d00e188357bda829e4542a9f70a28b68` then measured 512 unique
consecutive source identities and retained ten cumulative power-of-two
identity prefixes at
`figures/data_evidence/dragon_continuous_sheet_population_eb73c820/coefficient_population.json`.
Every prefix's RMS values reconstruct its float64 sufficient statistics within
floating-point roundoff. From 256 to 512 identities, bands zero through three
changed by 1.05135%, 1.46011%, 1.30921%, and 1.27577%. The source fragment now
admits the final empirical table `[4.476907119483739,
0.27194335227744065, 0.1062520718685909, 0.044935617752554745]`; these are
declared 512-identity measurements, not exact continuous-law integrals.

## R99 — 2026-09-02 — arbitrary raster control population restored

Authority — User, 2026-09-02:

> there's a third data loader which was specified and apaprently deleted, for
> arbitrary images known only as raster sources, e.g. literally any image ever.
> include this by using one of the canonical datasets for this package (e.g.
> the anime reference datasets) sampled uniformly rather than over a distorted
> a priori selection to ensure that neither text nor dragon curves end up
> 'entangled' in implementation for the coefficient basis, embedding,
> unembedding, etc.

Implementation state — `immutable_raster_catalog_v3` is the sole arbitrary-
raster loader. The Animatrix v3 immutable replica contains 1,152 unique native-
geometry RGB members and pins both catalog and payload hashes. Conditional on
an Animatrix draw, the configured coprime affine identity permutation visits
every catalog member exactly once per 1,152 visits. The source emits
`PackedSampledFields`; compact uniform or fine-to-coarse selection occurs before
value acquisition, and the resulting rows use the same Haar lowering, encoder
packet, production embedding, and production unembedding as text and
continuous Dragon. No raster, Animatrix, or Utena branch exists in the neural
modules.

Execution state — clean pushed revision
`85b5ca41bdea59cba6042d4a2d0d5ae37407a611` completed
`configs/sit_haar_text_dragon_animatrix_production_autoembedding_10min_h200_nkcut2_20260902_r2.json`
on the H200. Three 640-document optimizer batches supplied 810.461 seconds of
training over 1,920 independently drawn documents. Loss changed from 1.100803
after the first update to 0.973211 after the third. The retained telemetry SHA-
256 is `d51c031995cd95bb16fe3e2103bde35c61b95cb6024adb31b0abc46c944081a5`.

Evaluation state — the complete local artifact tree is retained at
`figures/training_evidence/sit_haar_text_dragon_animatrix_production_autoembedding_10min_h200_nkcut2_20260902_r2/`.
Initial-to-final means at the shared 4,096-row uniform policy are:

| source | coefficient MSE | spatial error | gradient error | RGB W1 | RGB KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyStories | 3.77925 to 2.89550 | 0.74800 to 0.27412 | 0.75385 to 0.43333 | 0.84889 to 0.75276 | 17.46108 to 16.62685 |
| continuous Dragon | 0.24793 to 0.19327 | 1.16088 to 0.51913 | 1.04211 to 0.79846 | 0.42859 to 0.37941 | 16.29759 to 15.39075 |
| Animatrix raster | 0.12944 to 0.10128 | 0.87472 to 0.20919 | 0.99906 to 0.97480 | 0.24725 to 0.22087 | 11.37004 to 10.12898 |

TinyStories paired OCR character recovery changed from 0.03480 to 0.04008 and
word support from 0.00294 to 0.01130. Final character recovery does not exceed
its mismatched-document baseline of 0.04639; final word support does exceed its
0.00945 mismatch baseline only narrowly.

Visual limit — all eight target/reconstruction/histogram bundles were retained
for TinyStories and Animatrix and all six for Dragon at initial, middle, and
final checkpoints. Direct inspection finds text glyph geometry and Dragon/
raster silhouettes in the final reconstructions, but the generic-raster and
Dragon outputs remain severely under-amplitude and dark after only three joint
updates. Therefore this run establishes that the restored arbitrary-raster
source reaches the shared model and improves multiple independent metric
spaces; it does not establish visually faithful reconstruction. The retained
32-update single-Animatrix run produces recognizable coarse images through the
same coefficient/model path, locating the immediate limitation in joint update
count and throughput rather than a raster-specific neural implementation.
