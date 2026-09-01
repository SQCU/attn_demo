# Epsilon-ZTC RECORD

Entries are append-only. They quote code, algebra/proof, logged results,
artifacts, or algorithmic work; they do not use an agent assertion as evidence.

## R1 — 2026-08-30 — charter the selection frontier

Algorithmic work — `docs/literal-metadata-coefficient-sequence.sml`:

> ```sml
> type coefficientSelectionInput =
>   { coefficientRowBudget : int
>   , completeCoefficientPDF : scalar vector
>   }
> ```

## R2 — 2026-08-30 — present-edge identity and causal visibility: unattended to partial

Code — `src/data/epsilon_ztc_estimator_relation.py`:

> The graph's packed present-edge relation determines candidate identity and
> order.  It never becomes a neural token.  Instead, this reduction constructs
> one induced linear causal event ordinal per candidate query and one explicit
> K/V boundary ending at the accepted parent.  The estimator receives only
> those execution operands.  Exact critical-epsilon values and realized swept
> outcomes remain in a separate target product which cannot enter its forward
> signature.

> ```python
> parent_key_positions = (
>     censored_document_offsets.index_select(0, candidate_documents)
>     + geometry_token_counts.index_select(0, candidate_documents)
>     + parent_local_coefficient_limits
>     - 1
> )
> candidates = PackedEpsilonZTCCandidateEdges(
>     edge_positions=selected_complete_edges,
>     parent_node_positions=selected_parents,
>     query_sequence_positions=query_sequence_positions,
>     parent_key_positions=parent_key_positions,
>     document_ids=candidate_documents,
>     document_offsets=candidate_offsets,
> )
> ```

Code — `src/dnn/modules/epsilon_ztc_estimator.py`:

> The module receives a label-censored K/V stream and a pure-data ragged
> candidate relation. Candidate identity is expressed only by its position in
> the induced linear causal event order. That ordinal reaches RoPE and attention
> mask geometry; it is never tokenized, embedded, decoded, or collapsed into a
> Morton integer. Every query is capped at its accepted parent before attention.

## R3 — 2026-08-30 — parallel complete-row-PDF selection: unattended to partial

Code — `src/data/basis_rejection.py`:

> ```python
> normalized_pdf = _document_normalized_row_pdf(
>     complete,
>     selection.complete_coefficient_pdf,
> )
> proposal_keys = _weighted_row_proposal_keys(
>     normalized_pdf,
>     replay_uniforms,
> )
> row_proposal_ranks = _document_weighted_row_ranks(
>     complete,
>     proposal_keys,
>     normalized_pdf > 0,
> )
> node_activation_ranks = _node_activation_ranks(
>     intrinsic_graph,
>     row_proposal_ranks,
> )
> ```

> ```python
> cumulative_costs = activation_row_costs.cumsum(0)
> accepted_rank_slots = (
>     document_cumulative_costs
>     + floor_row_counts.index_select(0, complete.document_ids)
>     <= effective_row_ceilings.index_select(0, complete.document_ids)
> )
> accepted_prefix_lengths = torch.bincount(
>     complete.document_ids[accepted_rank_slots],
>     minlength=document_count,
> )
> retained_nodes = minimum_retained_nodes | (
>     node_activation_ranks
>     < accepted_prefix_lengths.index_select(0, node_documents)
> )
> ```

## R4 — 2026-08-30 — bounded ragged execution: unattended to partial

Code — `tools/train_sit_task_basis.py`:

> ```python
> spans = epsilon_ztc_candidate_execution_spans(
>     model,
>     prepared_encoding,
>     physical_row_capacity=physical_row_capacity,
> )
> for span in spans:
>     with torch.no_grad():
>         deep_states = encode_deep_epsilon_ztc_candidate_span(
>             model,
>             prepared_encoding,
>             span,
>             workspace,
>         )
> ```

## R5 — 2026-08-30 — same-pass cyclicity under sampled budgets: unattended to full

Proof. Let `X` be the complete source relation, `B ~ P_B` the sampled budget,
`U` replay state, `R(X, pi, B, U)` the sole selector, `S` the selected
conditioning relation, and `F_theta(S)` the current pass's learned complete-row
PDF. Same-pass learned selection requires both equations:

> ```text
> pi = F_theta(S)
> S  = R(X, pi, B, U)
> ```

Substitution gives:

> ```text
> S = R(X, F_theta(S), B, U).
> ```

Condition on any `b` with `P_B(B=b) > 0`:

> ```text
> S_b = R(X, F_theta(S_b), b, U).
> ```

The estimator input requires `S_b` before `F_theta(S_b)` is available, while
the selector requires `F_theta(S_b)` before `S_b` exists. Marginalizing over
`P_B` repeats that fixed-point dependency for every budget in its support; it
does not orient the dependency graph. An acyclic realization therefore uses an
exogenous PDF, a previous/frozen estimator relation, or an explicitly separate
fixed-point/multipass algorithm rather than the current pass choosing its own
input.

## R6 — 2026-08-30 — current budget construction: chartered but unattended

Historical revision: `3e707ea4`.

Code at revision `3e707ea4` —
`src/data/audio_chirplet_rate_authority.py`:

> ```python
> budgets = torch.full(
>     (complete.complete_rows.document_offsets.shape[0] - 1,),
>     coefficient_row_budget,
>     dtype=torch.int64,
>     device=complete.complete_rows.values.device,
> )
> epsilon_rate = refinement_log_epsilon_rate_coordinates(
>     complete.intrinsic_graph,
>     budgets,
> )
> ```

## R7 — 2026-08-30 — documentary separation and obsolete-algorithm quarantine: unattended to partial

Algorithmic documentation — `docs/eps-ztc-field-algorithms.md`:

> This file is a tombstone for a rejected algorithm family. It does not define
> the current epsilon-ZTC estimator, selector, decoder, or execution law.

Algorithmic documentation — `docs/audio-opus-donor-dataset.md`:

> Selection has exactly two policy operands for each document: one scalar
> `coefficient_row_budget` and one nonnegative `complete_coefficient_pdf`
> aligned with every row of the already analyzed complete coefficient relation.

## R8 — 2026-08-30 — supersede R6 budget construction: unattended to full

Code — `src/data/task_basis_types.py`:

> ```python
> class UniformIntegerCoefficientRowBudgetDistribution(NamedTuple):
>     """Inclusive uniform distribution for one scalar budget per document."""
>
>     minimum: int
>     maximum: int
>
>
> class UniformCoefficientRowPDFPreparation(NamedTuple):
>     """Configuration-bound uniform PDF/budget law plus replay identity."""
>
>     coefficient_row_budget: (
>         int | UniformIntegerCoefficientRowBudgetDistribution
>     )
>     replay_seed: int
> ```

Code — `src/data/basis_rejection.py`:

> ```python
> class CoefficientRowPDFSelection(NamedTuple):
>     """One scalar budget per document and one weight per complete row."""
>
>     coefficient_row_budget: torch.Tensor
>     complete_coefficient_pdf: torch.Tensor
> ```

> ```python
> match configured_budget:
>     case int() as budget:
>         return torch.full_like(identities, budget)
>     case UniformIntegerCoefficientRowBudgetDistribution(
>         minimum=minimum,
>         maximum=maximum,
>     ):
>         cardinality = maximum - minimum + 1
>         mixed = mix_uint64(
>             mix_uint64(identities)
>             ^ identities.new_tensor(replay_seed)
>             ^ identities.new_tensor(0x425544474554)
>         )
>         return minimum + unsigned_remainder(
>             mixed,
>             torch.full_like(identities, cardinality),
>         )
> ```

Code — `src/data/audio_chirplet_autoencoding.py`:

> ```python
> budgets = document_coefficient_row_budgets(
>     complete.sample_ids,
>     selection_preparation.coefficient_row_budget,
>     replay_seed=selection_preparation.replay_seed,
>     device=complete.complete_rows.values.device,
> )
> realized = realize_uniform_coefficient_row_budget(
>     complete.complete_rows,
>     complete.intrinsic_graph,
>     complete.complete_coefficient_energy,
>     budgets,
>     complete.sample_ids,
>     replay_seed=selection_preparation.replay_seed,
> )
> ```

## R9 — 2026-08-30 — device-authored cuts for one logical ragged field: unattended to partial

Code — `src/dnn/modules/task_basis_operations.py`:

> ```python
> candidate_stops = torch.minimum(
>     torch.searchsorted(
>         ordered_charge_keys,
>         cone_bases + candidate_positions + physical_row_capacity,
>         right=True,
>     ),
>     candidate_limits,
> )
> ```

> ```python
> reachable.index_fill_(0, nonempty_document_starts, True)
> jumps = successors
> for _level in range((candidate_count + 1).bit_length()):
>     propagated = torch.zeros_like(successors)
>     propagated.index_add_(0, jumps, reachable.to(torch.int64))
>     reachable |= propagated > 0
>     jumps = jumps.index_select(0, jumps)
>
> span_starts = torch.nonzero(reachable[:candidate_count]).flatten()
> span_stops = candidate_stops.index_select(0, span_starts)
> ```

> ```python
> schedule = _epsilon_ztc_candidate_segment_schedule(
>     model,
>     prepared,
>     physical_row_capacity=physical_row_capacity,
> )
> call_bounds = torch.stack(schedule, dim=1).detach().to("cpu").tolist()
> spans = []
> for candidate_start, candidate_stop, key_start, key_stop in call_bounds:
> ```

Code — `src/dnn/modules/task_basis_operations.py`:

> ```python
> candidate_count = relation.sequence.candidates.edge_positions.shape[0]
> reference = relation.targets.log_critical_epsilon
> shallow_log_critical = reference.new_empty(candidate_count)
> shallow_precision = reference.new_empty(candidate_count)
> deep_log_critical = reference.new_empty(candidate_count)
> deep_precision = reference.new_empty(candidate_count)
> ```

> ```python
> shallow_log_critical.index_copy_(
>     0,
>     span.candidate_positions,
>     shallow.log_critical_epsilon.detach(),
> )
> shallow_precision.index_copy_(
>     0,
>     span.candidate_positions,
>     shallow.positive_precision.detach(),
> )
> deep_log_critical.index_copy_(
>     0,
>     span.candidate_positions,
>     deep.log_critical_epsilon.detach(),
> )
> deep_precision.index_copy_(
>     0,
>     span.candidate_positions,
>     deep.positive_precision.detach(),
> )
> ```

## R10 — 2026-08-30 — distinguish complete structural edges from accepted-parent queries

Code — `src/data/basis_refinement_graph.py`:

> ```python
> def intrinsic_refinement_field(
>     graph: PackedBasisRefinementGraph,
> ) -> PackedBasisGraphField:
>     """Expose one transition coordinate for every present CSR edge."""
>
>     child_nodes = graph.index.child_positions
>     return PackedBasisGraphField(
>         values=graph.critical_log_epsilon.index_select(0, child_nodes)[:, None],
>         index=graph.index,
>         field_node_positions=child_nodes,
>     )
> ```

Code — `src/data/epsilon_ztc_estimator_relation.py`:

> ```python
> parent_present = node_present.index_select(0, edge_parents)
> selected_field_edges = edge_positions[parent_present]
> selected_complete_edges = selected_field_edges
> selected_parents = edge_parents[parent_present]
> ```

The first relation supplies one target row for every structural CSR edge. The
second relation admits an estimator query only when that edge's parent is in
the selected ancestor-closed frontier. This evidence does not establish neural
field coverage for structural edges below rejected parents.

## R11 — 2026-08-30 — commit the parallel reductions and documentary split

Revision: `052c973c` (`Parallelize epsilon field and sampled budget
reductions`).

Committed tree evidence:

> ```text
> 100644 blob daa90bc4b1bd990b137f13568f8850d0ed65a78f docs/epsilon-ztc-SPEC.md
> 100644 blob 1031bda5dc65ccd39b7972c0b2ff154aeba88498 docs/epsilon-ztc-AGENDA.md
> 100644 blob 1d0232ed50aa0e502a743455d80d9997d4021cc5 docs/epsilon-ztc-RECORD.md
> 100644 blob d56b93b4dbb1c7d97df618903c8783ffd9fdab0b docs/eps-ztc-field-algorithms.md
> 100644 blob 43d6bf2cf670b0e397a83cc24a957dd84129ac1d docs/audio-opus-donor-dataset.md
> 100644 blob 5c4e9a192621febfa196707d9435c249bfddb01a src/data/basis_rejection.py
> 100644 blob 2c2bcbf3e3632618b7ca547c7fb083303b3118b9 src/dnn/modules/task_basis_operations.py
> ```

The committed source blobs make R7 through R10 durable evidence rather than
claims about an uncommitted worktree. Runtime behavior remains partial until a
pushed-revision end-to-end artifact closes the open AGENDA entries.

## R12 — 2026-08-30 — present candidate edge reconciliation

Repository authority — `AGENTS.md`:

> The epsilon-ZTC estimator emits one threshold and one positive transition
> precision per present candidate edge from the causal prefix ending at its
> accepted parent.

The unqualified phrase “every present edge” in SPEC is therefore read through
the repository's explicit candidate definition, not as every edge of the
complete structural graph. For accepted node mask `A` and structural edge set
`E`, the estimator domain is the parallel relation

> Q(A) = { (parent, child) in E | parent in A }.

Working-tree code constructs that relation without a per-edge walk:

> parent_present = node_present.index_select(0, edge_parents)
> candidate_edge_positions = edge_positions[parent_present]
> selected_parents = edge_parents[parent_present]

Each candidate has the required selected-stream K/V prefix ending at its
accepted parent. An edge below a rejected parent remains in the intrinsic and
realized structural target fields but is not a present candidate for that
pass, because its parent-ending selected-stream prefix does not exist. This
reconciliation does not claim the still-open four-source end-to-end candidate
cardinality artifact.

## R13 — 2026-08-30 — frozen deep-field transition-priority algebra

Algorithmic definition.  Let a frozen full-frontier deep/B artifact carry one
threshold location `mu[e]` and one positive transition precision `p[e]` for
every structural edge `e`.  Let `d(e)` be the document owning that edge.  A
ragged budget-rate quadrature is represented by offsets `o[d]`, positive masses
`alpha[k]`, and log-epsilon coordinates `t[k]`, with

> ```text
> sum(alpha[k] for o[d] <= k < o[d + 1]) = 1
> t[k] = rho_G[d](b[k])
> ```

where `rho_G[d]` is the existing deterministic inversion from a scalar
coefficient-row budget to the complete intrinsic graph's log-epsilon rate
coordinate.  The frozen field's conditional transition priority is

> ```text
> q[e, k] = sigmoid(p[e] * (mu[e] - t[k]))
> priority[e] = sum(
>     alpha[k] * q[e, k]
>     for o[d(e)] <= k < o[d(e) + 1]
> )
> ```

A point budget has one atom of mass one.  For an inclusive uniform integer law
`B_d ~ UniformInteger[L_d, U_d]`, let the integer support be partitioned into
the maximal constant regions of `rho_G[d]`,

> ```text
> I[d, j] = [lo[d, j], hi[d, j]] intersect Z
> t[d, j] = rho_G[d](lo[d, j])
> alpha[d, j] =
>     (hi[d, j] - lo[d, j] + 1) / (U_d - L_d + 1)
> ```

after intersecting every region with `[L_d, U_d]` and dropping empty regions.
The region boundaries are exactly the mandatory-floor and cumulative
indivisible-node row-cost breakpoints already used by the rate inversion.
This is exact quadrature over the declared discrete budget law, not a sample
of that law and not an allocation proportional to the numeric width of a
log-epsilon interval.  Its ragged storage cardinality is the number of rate
regions reached by each document, not `U_d - L_d + 1`.

Let `v(r)` be the graph node that owns complete coefficient row `r`, and let
`e(v)` be the incoming edge of a non-root node.  The epsilon-derived
complete-row PDF is the direct transition priority

> ```text
> complete_coefficient_pdf[r] = priority[e(v(r))]
> ```

for discretionary non-root rows.  Root rows carry zero because the selector
retains them independently of PDF rank.  Source-mandatory descendants may
carry their incoming edge priority because the selector's mandatory closure
also retains them independently; that value does not consume a race slot.
Connector-only nodes carry no invented row.

There is deliberately no product of transition probabilities along the
root-to-row path.  Each `q[e,k]` is already the conditional priority of taking
that transition given the accepted-parent prefix used by its estimator query.
The sole selector subsequently reduces descendant row race ranks to node
activation ranks and applies root/mandatory/ancestor closure.  Multiplying by
ancestor transition probabilities before that reduction would penalize the
same ancestry once in the PDF and again in selector closure, suppressing deep
rows for an operation the selector is already required to perform.  The
producer supplies conditional transition priorities; it does not attempt to
predict a marginal whole-path occupancy measure.

The deep/B field is the frozen producer field.  The current objective gives B
the direct swept-rate outcome objective, while shallow/A is trained as the
early approximation with detached B agreement.  Averaging threshold and
precision parameters is not a probability mixture, and mixing their
post-sigmoid probabilities would introduce a new policy operand.  Neither is
part of this definition.

This completes the pure algebra once an immutable, full-edge-aligned deep
field is supplied.  The remaining gap is integration: current checkpoints
contain B's weights and evaluation computes B's candidate field, but no
retained service artifact binds source identity, checkpoint/training-contract
digest, complete graph identity, stable original child-node identities,
full-frontier edge cardinality, threshold values, precision values, byte
counts, and digests.  Producing, retaining, serving, resolving, and aligning
that artifact is missing plumbing, not a missing field-to-PDF functional.  A
partial accepted-parent field cannot be silently promoted to the required
full-frontier artifact.

## R14 — 2026-08-30 — committed edge-field quadrature receipt

Code — revision `a051eaa5`, `src/data/basis_rejection.py`:

> ```python
> paired_mass * torch.sigmoid(
>     paired_precision * (paired_critical - paired_log_epsilon)
> )
> ```

> ```python
> node_priority.index_copy_(0, child_nodes, edge_priority)
> node_priority = torch.where(
>     index.parent_positions < 0,
>     torch.zeros_like(node_priority),
>     node_priority,
> )
> return node_priority.index_select(
>     0,
>     complete.rows.refinement_node_positions,
> )
> ```

Execution record.  Revision `a051eaa5` was pushed to `origin/main` and to
workstation branch `runtime/epsilon-opus-algebra` before source execution.  A
clean detached worktree at `/home/user/attn_demo-runtime-a051eaa5` compiled the
source and evaluated the production reduction on two ragged document measures:
document zero had atoms `(t, alpha) = ((0, 0.25), (2, 0.75))`; document one had
the point mass `(1, 1)`.  Four edge fields were integrated and scattered over
six complete rows, including two roots.

Logged workstation result:

> ```text
> EPSILON_COMPLETE_ROW_PDF tensor([
>   0.0000000000, 0.3096014610, 0.2144021915,
>   0.5577646447, 0.0000000000, 0.5000000000
> ], dtype=torch.float64)
> EPSILON_ROOT_ROWS tensor([0., 0.], dtype=torch.float64)
> EPSILON_EDGE_QUADRATURE_MAX_ABS_RESIDUAL
> tensor(0.0000000073, dtype=torch.float64)
> ```

The residual compares the float64 production reduction with independently
formed float32 sigmoid reference scalars promoted to float64.  It is reference
rounding, not a path-product or graph-order discrepancy.  No test file or
fixture was created and pytest was not invoked.

## R15 — 2026-08-31 — immutable frozen edge-field contract and topology binding

Superseded on 2026-09-01 by
`docs/task-basis-source-boundary-RECORD.md` R62. The declarations described
below were revision-local scaffolding, not an implemented or verified artifact
transport, and have been deleted. The source-neutral edge-field-to-PDF
functional remains.

Code — `src/data/frozen_epsilon_ztc_edge_field.py` defines an immutable
source-neutral request whose binding names the exact frozen model and source
operands, and a response whose payload is the versioned, content-addressed
`E x 2` edge field. It deliberately carries no budget, PDF, selector, source
tag, or copied graph.

Code — the sole response-to-field lowering binds verified values to the
caller-owned `ProductRefinementIndex` and its literal `child_positions` edge
order:

> ```python
> return PackedBasisGraphField(
>     response.payload.values,
>     index,
>     index.child_positions,
> )
> ```

The contract products and operation are exported by `src/data/header.py`.
This advances explicit immutable identity and topology alignment only. It does
not establish full-frontier artifact production, service resolution, digest
verification, runtime selector binding, or end-to-end evidence. No source or
configuration was executed.

## R16 — 2026-08-31 — value-free packed selection reduction

Code — `src/data/basis_rejection.py` separates PDF/budget ranking and graph
closure from coefficient materialization:

> ```python
> def select_coefficient_row_pdf_budget(
>     complete: PackedBasisRowLayout,
>     intrinsic_graph: PackedBasisRefinementGraph,
>     selection: CoefficientRowPDFSelection,
>     *,
>     replay_uniforms: torch.Tensor,
> ) -> BasisRefinementSelection:
> ```

The reduction normalizes the complete-row PDF, forms the replayable weighted
race, reduces row ranks to node activation ranks, applies mandatory ancestor
closure and scalar document budgets, and returns the shared selection product.
Its row cardinality is read from `complete.document_ids`; it does not inspect a
coefficient value tensor. `realize_coefficient_row_pdf_budget` calls this
operation once and passes its result to `realize_basis_selection`, which remains
the sole value/energy materializer.

This sharpens the existing partial packed-selector evidence but does not close
it. Current source integration constructs value-bearing complete documents
before selection, and no frozen epsilon-ZTC service field is yet resolved into
this operation before source read or coefficient analysis. No source or
configuration was executed.

## R17 — 2026-08-31 — complete topology separated from critical epsilon

Code — R16's fused-graph names and combined realization wrapper are superseded
by the following static products in `src/data/basis_rows.py`:

> ```python
> class PackedBasisRefinementTopology(NamedTuple):
>     index: ProductRefinementIndex
>     node_mandatory: torch.Tensor
>
> class PackedBasisCriticalEpsilonField(NamedTuple):
>     critical_log_epsilon: torch.Tensor
> ```

Code — the selection signature now consumes the value-free complete layout,
whose nested prepared layout owns the exact coefficient-row identity and whose
topology owns the forest:

> ```python
> def select_coefficient_row_pdf_budget(
>     complete: CompleteTaskBasisDocumentLayout,
>     selection: CoefficientRowPDFSelection,
>     *,
>     replay_uniforms: torch.Tensor,
> ) -> BasisRefinementSelection:
> ```

`realize_task_basis_documents` invokes that reduction once, then passes the
selection to `realize_basis_selection`; the former public combined selector is
deleted. Haar, audio, and finite-product callers now compile explicit layout,
geometry, roots, serialized row order, and complete topology before attaching
coefficient values. Replay seed is threaded as execution state rather than a
field in `CoefficientRowSelectionPreparation`.

This remains partial evidence. The active integration operation still chooses
the PDF and invokes `realize_task_basis_documents` only after each source has
materialized its complete coefficient values. Frozen epsilon-ZTC resolution
and pre-read rejected-subtree omission remain absent. No source or
configuration was executed.

## R18 — 2026-09-01 — acyclic complete-frontier prior and two artifact authorities

Authority — User, 2026-09-01:

> why not recover these next? 'true pre-read skipping' isn't important as a
> feature when, as noted earlier, we always have our good friend the fine to
> coarse log linear pdf (fine pdf of drop exp higher than coarse, sampled from
> uniformly) for situations where want budgets but don't want an inductive
> bias about 'scales'.

Correction — R5's proof is retained exactly for the selector-conditioned
producer `F_theta(S)`. It does not prove that every current-revision estimator
call is cyclic. Let `X_complete` be the independently constructed complete
document relation and let one all-row/full-frontier ragged causal-attention
evaluation produce

> ```text
> pi_complete = F_theta(X_complete).
> ```

Then draw `B ~ P_B`, realize one scalar `b`, and apply the sole selector:

> ```text
> S_b = R(X_complete, pi_complete, b, U).
> ```

The dependency graph is

> ```text
> X_complete -> F_theta -> pi_complete -> R -> S_b
> B ---------------------------------------> R
> U ---------------------------------------> R
> ```

There is no edge from `S_b` to `F_theta`. Sampling `B` changes the selected
rate but is irrelevant to acyclicity because the complete-frontier producer
does not consume `B` or `S_b`. `F_theta(X_complete)` is one parallel ragged
batched causal-attention operation over present edges; this proof introduces
no recurrent proposal walk or serialized edge evaluation. Its explicit cost
is the full-frontier prepass. The cited authority makes eliminating that cost
an optional producer property rather than a universal feature requirement;
the topology-only fine-to-coarse log-linear PDF remains available when no
learned/value prior is wanted.

Implementation — two immutable authorities now have deliberately different
identity cardinalities. `src/data/frozen_epsilon_ztc_catalog.py` publishes and
resolves verified `E x 2` document fields keyed by exact source member,
dataset, source identity, complete layout/topology, and frozen-model digests.
It is fixed-identity cache/evidence: a missing document identity is an error,
never an invitation to infer or recompute one.

`src/data/frozen_epsilon_ztc_model_artifact.py` instead resolves a strict
content-addressed checkpoint manifest and bounded byte-range loader with no
finite document catalog. `codec/frozen_epsilon_ztc_online_runtime.py` binds
that verified checkpoint to its retained training contract and opens one
separate estimator model, so subsequently planned source identities are not
limited to a published document list. The local-only publisher
`publish_checkpoint_frozen_epsilon_ztc_model_artifact` copies and hashes the
exact checkpoint in bounded blocks, derives the retained contract and model
digests from the copied blob, writes the strict manifest, and atomically
publishes the dataset descriptor last.

Static evidence boundary — the catalog parser/serializer, range decoder,
publishers, digest checks, positive-precision validation, and model-runtime
opener were inspected as working-tree source. Remote publication remains
unauthorized until it owns the controller retention contract and Mac-side
receipt closure. No source or configuration was executed, no persistent test
or fixture was added, pytest was not invoked, and no runtime selector,
numerical-quality, evaluation, training, or four-source acceptance claim is
made.

## R19 — 2026-09-01 — live external-prior selector path, static audit only

Authority — User, 2026-09-01:

> why not recover these next? 'true pre-read skipping' isn't important as a
> feature when, as noted earlier, we always have our good friend the fine to
> coarse log linear pdf (fine pdf of drop exp higher than coarse, sampled from
> uniformly) for situations where want budgets but don't want an inductive
> bias about 'scales'.

Implementation evidence — `CompleteCoefficientRowPDFProducer` now admits the
current full-frontier estimator, a frozen online model artifact, and a frozen
document-field catalog beside the uniform, log-linear, and Opus producers.
Each producer's complete immutable preparation is parsed, serialized, used for
path identity, compared structurally, and opened once at the training or
checkpoint-evaluation boundary. Ordinary training has one fixed configured
producer; checkpoint evaluation deduplicates and opens every distinct full
producer product before iterating source identities and selections.

The frozen catalog path is now connected rather than merely publishable:

> ```text
> catalog reference + discovery
>   -> verified run-scoped catalog
>   -> source-member/source-identity/local-layout binding
>   -> packed present-edge field
>   -> configured-budget log-epsilon measure
>   -> complete-row PDF
>   -> CoefficientRowPDFSelection(
>          coefficient_row_budget=realized_scalar_budget,
>          complete_coefficient_pdf=pdf)
> ```

The packed binder uses the shared document-layout split, verifies every local
layout and edge count, and reads fixed-size host covers into the one logical
device field. Publication likewise folds fixed-size device-to-host covers into
the payload and both per-document and whole-payload digests. Empty edge fields
remain legal zero-byte slices; empty row relations remain ordinary empty PDFs.
The current/frozen-online producer uses one complete all-node layout, including
connector nodes with no coefficient rows, before the one batched deep/B
evaluation. Audio, Haar, motion, and pulse-echo supply identities through the
same source-operation branch; there is no epsilon-specific audio route.

Selector boundary — `CoefficientRowPDFSelection` still has exactly two fields:
one document-aligned scalar budget tensor and one complete-row PDF tensor. The
budget distribution, replay seed, log-epsilon measure, artifact reference,
discovery configuration, and estimator runtime are preparation or operational
state, never selector fields.

Closure — frozen-online execution no longer imports publication authority or
requires its checkout HEAD to equal the retained producer revision. The model
publisher alone derives and rechecks the clean committed revision around
publication; the runtime verifies content-addressed checkpoint, training-
contract, and model identities. The dead singular catalog identity, layout-
hash, and field-binder adapters and their header exports are deleted. Catalog
publication and packed source realization both use the plural identity/binder
operations and the one shared document-layout split.

Evidence boundary — this entry records exact-name, call-chain, allocation, and
schema inspection of the working tree only. No source or configuration was
executed, no persistent test or fixture was added, pytest was not invoked, and
no numerical-quality, evaluation, training, publication, or four-source
acceptance claim is made.

## R20 — 2026-09-01 — committed import and algebraic producer evidence

Execution authority — implementation commit
`4ffc9bc099f6883c105b8044e366a6ce2f00916d` was pushed to both `origin/main`
and `ws2hub/runtime/shared-representation-collapse` before source execution.
The workstation evidence used a clean detached worktree at that exact revision;
it did not execute or retain edits in the workstation repository checkout.

Import receipt — `python3 -m compileall -q src codec tools` completed on the
Mac and the exact workstation revision. The workstation's provisioned PyTorch
2.13.0/CUDA 13 interpreter then imported `src.data.header`, the producer
serializer, experiment/runtime integration, source operations, both immutable
artifact paths, and the field publisher in one process. The literal receipt was
`epsilon_ztc_import_surface=ok`.

Algebraic receipt — a two-document packed row relation with stages
`[0, 1, 2]` and `[0, 0]` produced

> ```text
> [1.0, 0.8547609564566063, 0.7306162926826124, 1.0, 1.0]
> ```

under the fine-to-coarse log-linear producer. The measured middle-stage
identity was `pdf[1]^2 / pdf[2] == 1.0`; every stage-zero weight was exactly
one. The producer mapping round trip returned the same product, the inclusive
uniform budget `[1, 9]` retained `(minimum, maximum, cardinality) == (1, 9,
9)`, and `CoefficientRowPDFSelection._fields` remained exactly
`('coefficient_row_budget', 'complete_coefficient_pdf')`.

A separate one-document, two-edge forest pushed the inclusive-uniform budget
law `[1, 3]` through the intrinsic rate curve. Its retained measure was

> ```text
> offsets = [0, 3]
> log_epsilon = [1.0000000000000002, 0.0, -1.0]
> probability_mass = [1/3, 1/3, 1/3]
> mass_sum = 1.0
> ```

Integrating fields `[0.75, 2.0]` and `[-0.25, 1.0]` over that measure yielded
the complete-row PDF `[0.0, 1.0, 0.6185707518935303]`: roots remain outside
the conditional edge race, per-document positive rescaling preserves the
largest edge at one, and the second transition retains its distinct integrated
priority.

Evidence boundary — these were nonpersistent compilation, import, and
algebraic commands over the committed revision. No persistent test or fixture
was created, pytest was not invoked, and no training, evaluation series,
artifact publication, donor-quality, or four-source acceptance claim is made.

## R21 — 2026-09-01 — finite per-document catalog architecture rejected

Authority — User, 2026-09-01:

> "  - mandatory enumeration of every configured source member,
>   - a separate catalog-backed selectable PDF producer,
>   - two coequal publisher systems,
>   - splitting every packed layout back into singleton layouts merely to
>     obtain identities." all these gotta go byebye...

Correction — R18 and R19 remain historical implementation evidence, not a
license to retain the architecture they describe. The finite per-document
edge-field catalog, its every-member publisher, its selectable producer and
runtime branch, and the packed-layout-to-singleton transcription are deleted.
The immutable frozen estimator model artifact and its one publisher remain the
source-neutral external epsilon-ZTC authority. Current-full-frontier, frozen
online, topology-only, and external-codec producers still meet at the same
complete-row PDF plus scalar-budget selector.

Evidence boundary — this entry records the correction in the working tree.
No source or configuration was executed, no test or fixture was created, and
pytest was not invoked.

## R22 — 2026-09-01 — packed edge-field integration

Authority — User, 2026-09-01:

> 'duplicated source transport' 'duplicated checkpoint evaluatoin' 'duplicated s tructural match integration module' all of that has to be corrected in turn to avoid even the appearance of forking or cased-by-document tensor operations or data preparation specializations after we have selected coefficients of a certain dimensionality and sparsity pattern from a signal source.

Implementation — `epsilon_ztc_complete_coefficient_row_pdf` constructs one
ragged edge×budget-measure relation from packed offsets. Fixed-capacity covers
evaluate the transition field and combine segmented log-sum-exp contributions;
document-local positive scaling is one final packed reduction. The former
Python document/edge/atom loops and CPU offset lists are deleted. Roots retain
zero weight, and no path product or second selector is introduced.

Evidence boundary — static source inspection and diff checks only. Source and
configuration were not executed, no test or fixture was created, and pytest was
not invoked.

## R23 — 2026-09-01 — packed PDF dense-algebra receipt

Revision `f2fa88e56f0d79f06846e4c6a743c8c98c81897f` was present on
`origin/main` and `ws2hub/runtime/shared-representation-collapse` before
execution. A clean detached ws-2 worktree constructed one heterogeneous pack
with Haar `(R=2,T=0)`, audio `(R=1,T=1)`, motion `(R=3,T=1)`, and pulse-echo
`(R=4,T=2)` documents. One two-atom log-epsilon measure per document and one
positive transition field per present edge were evaluated by the packed
edge×measure reduction and independently by the direct dense sigmoid sum.

The maximum absolute PDF residual was
`4.440892098500626e-16`; root-row weight was exactly `0.0`. The same packed
construction had zero parent-before-child and cross-document ordering
violations. The detached worktree was removed after execution.

No test or fixture was created, pytest was not invoked, and no training,
checkpoint evaluation, or artifact publication was run.
