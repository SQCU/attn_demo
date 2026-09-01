# Epsilon-ZTC AGENDA

## Protocol

- States are `[ ]` unattended, `[~]` partial, and `[x]` full.
- Every state transition requires an appended entry in
  `docs/epsilon-ztc-RECORD.md`.
- Frontiers are never deleted. A regression changes state and appends evidence.
- Requirements are indexed only by `docs/epsilon-ztc-SPEC.md`.

## Present-edge field and visibility

- [x] The packet retains intrinsic and realized target rows for every
  source-present structural CSR edge. (R10)
- [~] One logical ragged batched causal-attention field covers every
  accepted-parent present candidate edge; bounded physical spans do not create
  another logical estimator field. (R2, R4, R9)
- [x] Reconcile the SPEC's unqualified "every present edge" with the
  repository ontology: a present estimator candidate is a structural edge
  whose parent is accepted, so its causal prefix exists. Structural edges
  below rejected parents remain complete-graph targets but are not present
  candidates in that pass. (R10, R12)
- [~] Candidate identity is the source-declared present-edge relation and is
  not a fixed-arity child tensor or serialized Morton/address operand. (R2)
- [~] Every candidate query is label-censored and its K/V prefix ends at its
  accepted parent. (R2)
- [ ] Retain an end-to-end evaluation artifact demonstrating complete
  candidate cardinality, parent-bounded visibility, and shallow/deep metric
  coverage for all four source members.

## Selection and sampled rates

- [~] The sole realized selector consumes one document-aligned vector of scalar
  coefficient-row budgets and one complete row-aligned PDF, with budget/PDF
  replay state outside the policy relation. Its ranking and graph-closure
  reduction now consumes value-free complete-row layout and topology; active
  source callers still materialize complete values first. (R1, R3, R8, R16,
  R17)
- [~] Proposal ranking, ancestor-closure cost, accepted-prefix length, and
  causal gather are expressed as one value-free packed reduction rather than a
  proposal walk. Pre-materialization runtime integration remains open. (R3,
  R16, R17)
- [x] Prove that sampling the budget from a distribution does not remove the
  same-pass learned-input dependency cycle. (R5)
- [x] Accept either a literal point-mass budget or a declared inclusive-uniform
  integer budget distribution during source preparation, then realize one
  scalar per document before constructing the two-field selection.
  (R6, R8)
- [ ] Select a non-degenerate budget distribution in the acceptance
  configuration and retain its document-aligned budget receipt through the
  existing evaluation path.
- [~] Define an epsilon-ZTC-to-complete-row-PDF producer that is exogenous to
  the pass it selects, or bind a previous/frozen estimator artifact explicitly.
  The conditional transition-priority algebra, exact ragged budget-rate
  quadrature, immutable request/response identity, and sole caller-topology
  binding are defined. Full-frontier deep/B artifact production, service
  resolution and verification, and runtime selector integration remain open.
  (R13, R15)

## Ragged and bounded execution

- [~] Candidate/KV execution is rank-generic, ragged, parent bounded, and
  allocated in bounded physical spans from one device-authored cut schedule.
  (R2, R4, R9)
- [~] Physical continuation owns disjoint output rows and recomputes only the
  required causal dependencies without creating another document or header.
  (R4)
- [ ] Retain an end-to-end execution artifact relating logical candidate count,
  physical span count, dependency replay work, and task metrics.

## Documentation reconciliation

- [x] Separate immutable quoted requirements, mutable frontier state, and
  append-only evidence into SPEC, AGENDA, and RECORD documents. (R7, R11)
- [x] Remove the rejected Bernoulli/density, fixed-Haar, A/B truncation, and
  public-decode algorithm presentation from the former algorithm document.
  (R7, R11)
- [x] Rewrite the Opus donor document around the sole complete-row-PDF plus
  scalar-budget selector and distinguish comparator evidence from a future
  donor-PDF producer. (R7, R11)
