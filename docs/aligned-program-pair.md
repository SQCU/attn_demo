# The aligned program pair: what the Vine↔Python object is, formally

Artifact: `figures/vine_lowering/encoder_callgraph/*.bundle.tar.gz`
(`tools/vine_bundle.py`). One program, two graph representations, plus an
alignment relation:

* **G_py** — the Python callgraph: nodes are statements/expressions with
  source spans, edges are dataflow + call ordering; leaves are the native
  boundary (83 Triton launches, 26 `autograd.Function` applies, 9 cute
  callables, 2 CUDA graphs, 2 aten ops, ...), reached *through* arbitrary
  `py_wraps(dep_wraps(native))` chains that the emitter flattens.
* **G_vine** — the same program emitted as a Vine module and lowered
  through TIR → VIR (stages, interfaces, per-interface liveness, ports and
  polarity), carrying the inferred types Python never wrote down.
* **R ⊆ nodes(G_py) × lines(G_vine)** — the alignment: statement-granular
  (`pygraph.nodes[].vine_lines` ↔ `paired.fragments[].lines[].py_nodes`),
  covering essentially every emitted function body, with TIR let-types
  attached (205/216 current roster annotations carry them).

## What this object is in the literature

* **Translation validation** (Pnueli et al. 1998; Necula 2000): R is a
  candidate simulation relation between two IRs of one program. Facts
  proven on the richer side (G_vine's types, liveness, independence)
  transport along R to sites on the other side. Our transform roster *is*
  that transport: each annotation is a Vine-side fact addressed to a
  Python statement.
* **Equality saturation / e-graphs** (Tate et al. 2009; egg): the pair is
  two members of one equivalence class; rewrites can be explored where the
  representation makes them visible (Vine's loop/interface structure) and
  extracted where they execute (Python/Triton). The launch-merge atomics
  family is a hand-run instance.
* **MLIR multi-dialect modules**: one module holding the computation in
  several dialects with progressive lowering; R plays the role of the
  dialect conversion trace. MLIR's PDL (pattern description language) is
  the natural comparison point for making roster entries *executable*.
* **Ownership/mode systems** (linear/affine types, Rust borrows, Mercury
  modes): Vine's per-interface liveness and borrow structure is an
  ownership analysis. The counted-arena discipline is exactly an affine
  capability story — *capacity is a type-level fact, count is a runtime
  value* — and the `inplace_mutation_on_borrowed` /
  `scalar_structure_leak` classes are its violation lattice.

## Graph-neighborhood properties worth computing (established homes)

| Property | Where it lives in the pair | Literature home | What it queues |
|---|---|---|---|
| Loop classification (independent vs carried, via interface liveness) | `paired.loops` | dependence analysis; DOACROSS/DOALL | fusion atomics (done: 5 classes) |
| Repeated stage windows / congruent subgraphs | `paired.repeated_stage_windows` | procedural abstraction, outlining, CSE | dedup/outline + batch candidates |
| Dominator/loop forests over call edges | G_py control + calls | classical opt | placement of capture/graph boundaries |
| Affine bounds at launch sites | roster `scalar_structure_leak` | polyhedral (ISL/Polly) | grid normalization to capacity constants |
| Borrow/liveness regions | Vine analyzer interfaces | region inference, ownership | de-aliasing (slab passing), functional twins |
| Type-refinement delta per pair edge | TIR types vs Python `Any` | gradual typing, type inference | *ranking*: information gain marks where transforms hide |
| Unification conflicts (1047) & holes (664) | `pygraph.type_conflicts` | bisimulation residue | either defects or emitter gaps — both are work queues |

## Function-body-pair edge properties

The pair edge itself has measurable structure: **information gain** (how
many locals Vine refines beyond `Any`), **conflict density** (where
unification failed — the alignment is locally *not* a bisimulation), and
**surface class** of the body's leaves. A principled prioritization: rank
bodies by (information gain × leaf hotness), audit conflict-dense bodies
by hand — dynamism that resists typing is either a defect or a discovery.

## ML compilers/SDKs to contemplate against (modes of comparison)

* **TVM TensorIR + MetaSchedule** — a transform roster *as a schedule
  space* with search; ours is currently a static queue, theirs is a
  search domain. Mode: borrow the "trace of applied transforms" record.
* **Halide** — algorithm/schedule separation; the counted discipline is an
  algorithm-side normal form that makes the schedule side (fusion,
  capture, AOT) trivial. Mode: treat roster classes as schedule legality
  preconditions.
* **XLA/HLO, StableHLO/JAX** — the functional, static-shape discipline as
  a *norm*; our mutation/leak annotations literally measure a program's
  distance from that norm. Mode: distance metric.
* **torch.fx / Inductor pattern matcher** — the executable form nearest to
  home: a roster entry compiles to an fx pattern + replacement. Mode:
  implementation target for "tentatively doing things".
* **ProGraML / GNN-over-IR** — the pair is a labeled heterograph with two
  node families and three edge families; ready-made input for learned
  cost/priority models if the roster grows past hand-ranking.

## The criterion for "transformations that matter"

A transform earns a roster slot iff:
1. its **enabling fact is provable in G_vine but invisible to (or unused
   by) torch.compile** — loop-iteration independence, capacity/count
   distinction, borrow discipline, static tuple structure;
2. the fact **transports across R with stated confidence** (`path`-proven
   dataflow vs `pattern` syntactic); and
3. it lands on a **hot boundary surface** (triton_launch and
   autograd_function dominate runtime here).

The 2026-08-18 campaign is the empirical validation of this criterion run
by hand: every fix that mattered (capacity carriers, counted document
ids, de-aliased slabs, in-kernel clamps) was a class-1 fact, and the
composite payoff was measured end-to-end (one-graph training; a 124.8 MB
`.pt2` that loads in 0.05 s and runs the full NFE at ~22.8 ms). The static
roster now predicts 10/11 of the dynamically discovered sites, with the
11th (implicit broadcast shape equation) noted as its own class.

## Retrieval-composition: the relation as a matching engine, not a proof gate

(Operator reframing, 2026-08-19.) The TVSS relation's scope is wider than
"detect simple pure compilation rules with a cheap equivalence checker."
Because validation is **a posteriori** — a candidate composition is checked
by counted-prefix parity, then benchmark, then A/B — the relation can be
used as a *matching engine* over ambiguous territory:

* **Cross-SDK lowering**: kernels from different backend families (Triton,
  cute/cuasm, aten, hsand native) with no formal translation relationship
  land in one annotated representation; whether two of them "do the same
  thing" becomes a retrieval score plus a cheap test, not a theorem.
* **Kernel smashing**: given k fast fragments with good local/benchmark
  properties, propose a translated partial program equivalent *in the
  relation* needing only j lines of glue, and let the validator stack
  decide. The glue estimate is the fragment's dataflow boundary cut.

This is the superoptimization posture (STOKE: generate candidates, test
cheaply, verify late), crossed with sketch synthesis (glue lines = holes)
and autotuned fragment libraries (FFTW/PetaBricks: choice among measured
implementations). The compilation strategy is open and well-behaved
precisely because nothing upstream must be proven: richer detectable IR
properties just widen the candidate net — better lookup tabling, better
indexing, vector representations of large fragment databases, better
compositions.

First instrument: ``tools/index_kernel_fragments.py`` over the bundle —
1060 windows/loop-body fragments, each with leaf sequence, TIR-type
signature, boundary-surface mix, discipline-defect profile, dataflow cut
(glue cost), and measured perf where the capture harness has it. Index
forms: exact lookup tables (81 repeated leaf sequences, 57 across distinct
functions; 122 repeated TIR signatures) and 256-dim hashed feature vectors
for cosine retrieval. Early signal: similarity clusters the counted-verb
pattern family (``is_compiling -> zeros -> saved_tensors``) across
different modules at ~0.78 — cross-module composition candidates no
syntax-level matcher would pair.

Growth directions: densify the perf column (capture harness over more
sites), add cross-repo fragments (DFT/dca kernels through the same
emitter), replace hashed vectors with learned embeddings if hand-ranking
saturates, and wire the validator stack (parity + benchmark) so a
``--compose`` hit can be promoted to an A/B candidate mechanically.

## Reference anchors: type metadata as the optimization driver, in general

The point of the tool, stated without reference to any particular
program: **recover and carry type-level metadata (sizes, capacities,
ownership, independence, effects) for programs whose host language
discards it, and use that metadata to drive graph transformation** — the
same lever these lines of work pull:

* **Relay / typed tensor IRs** (Roesch et al. 2019): shape-carrying types
  on a functional graph IR make fusion, layout, and memory planning
  whole-program decisions rather than peephole ones.
* **Futhark size types** (Henriksen et al. 2017): array sizes in the type
  system — the capacity/count distinction as *typing discipline*, cashing
  out as fusion legality and bounds-check elimination.
* **Dex typed index sets** (Paszke et al. 2021): loop structure itself in
  types; iteration independence is a type fact, not an analysis result.
* **Liquid/refinement types** (Rondon, Kawaguchi, Jhala 2008): predicate
  refinements discharge runtime guards statically — guard elimination as
  the archetypal type-metadata transform.
* **Region inference** (Tofte & Talpin 1997) and **ownership/borrow
  systems**: lifetime/aliasing metadata as types, driving arena and
  in-place transforms with static legality.
* **Effect systems** (e.g. DPJ, Bocchino et al. 2009): noninterference
  proofs from annotations → parallelization/fusion legality.
* **Sea of nodes** (Click 1995): dependence-only program graphs — the
  representation family the dataflow channel of a callgraph pairing
  approximates.
* **Type-directed retrieval and synthesis** (Hoogle; MYTH, Osera &
  Zdancewic 2015; Synquid, Polikarpova 2016): types as the index key for
  finding and composing program fragments — the database/matching mode.
* **Negative space — dynamic guard machinery** (TorchDynamo/torch.compile):
  when type metadata is *not* carried, it is re-derived per run as guards
  and specializations; the measured cost of that re-derivation is the
  value proposition of carrying it statically.

## Evaluation protocol: fresh uniform samples

Claims about what the pipeline detects are evaluated on uniform random
samples from the PyTorch compile benchmark populations (TIMM
architectures, HuggingFace ``transformers`` modeling classes, TorchBench
when present) via ``tools/sample_benchmark_callgraphs.py``: entropy-seeded
draws, seed and sample recorded in a ledger, and **every previously drawn
entry excluded from later rounds** — no test/retest ever reuses material
the tooling might have been tuned on. The pipeline is AST-static end to
end, so rounds need no GPU and no model execution; emission failures on
foreign code are recorded as findings about the compiler.

### First fresh-sample rounds (ledger seeds 429742399, 895006895)

Populations: 514 TIMM forward-bearing classes, 6118 ``transformers``
modeling classes (AST-discovered, uniform). Of the first 6 fully-attempted
entries after harness hardening, 5 ran the entire pipeline (emit → lower →
pair → roster → bundle); 1 failed in Vine lowering (a compiler finding,
recorded). Typed-locals fractions ranged 0.5–1.0 (large entries 0.79–0.86).
On the unseen samples the roster recovered, statically, the sites that
class of model is known to hit dynamically under ``torch.compile``:
``.item()``/``.tolist()`` host syncs and shape-derived
``repeat_interleave``/allocations in a multimodal rope-index block;
in-place LayerScale mutation in a vision transformer block. Detector
classes generalize beyond the program family they were first observed in.

### Failure shakeout (ledger rounds 0–5, 104 fresh draws)

Not-full-pipeline per round: 4/4 → 2/4 → 1/6 → 8/30 → **0/30 → 0/30**.
Every failure class the uniform population surfaced was a general defect,
fixed once:

* harness: module naming relative to the site root; unresolvable relative
  imports degrade to unresolved instead of aborting the walk;
* emitter: fallback opaque structs (``T_Any``/``T_Tensor``) now always
  declared; ``a, b = x, y`` binds element-wise instead of materializing a
  composite literal and projecting (Vine's form system rejects
  mixed-form composites in polyformic position).

All five round-3 lowering failures re-verify clean after the fixes. The
last 60 consecutive fresh draws (seeds 392274000, 1810277955) ran emit →
lower → pair → roster → bundle without a single failure, up to
1149-node forwards.

Population statistics over the 89 full-pipeline samples so far — what the
type metadata cashes out to across ML programs in general: typed-locals
fraction median 0.77 (IQR 0.60–0.91, range 0.23–1.00); unification-conflict
density median 0.086 conflicts/node (max 0.41). The low-typed tail and
high-conflict tail are the standing audit queues.

### Population structural comparison (first census, 420 bodies / 89 pairs)

``tools/compare_population_structure.py`` runs the comparison featureset
across every sampled aligned pair:

* **Congruence census**: 5 strict signature classes span multiple
  modules; under identifier canonicalization (operation tokens survive,
  spellings normalize) **50 classes span multiple programs and 4 span
  both suites**. Largest: two 49-leaf ``*ForSequenceClassification
  .forward`` bodies from different model families, structurally
  identical — a derivation relationship recovered from structure + types
  alone. The rest are shared-library bodies (mask construction, cache
  init, chunked forward), i.e. the fragment-database density a
  retrieval-composition compiler feeds on: one DB entry, one perf
  measurement, many programs.
* **Structural families** (greedy cosine over leaf+TIR+defect vectors):
  37 families with ≥2 members across programs — RMSNorm bodies cluster
  across 4 unrelated models at typed≈0.75; mask combinators, chunking
  helpers, config plumbing each form clean families. Defect incidence is
  a *family property*: the KV-cache-init family carries
  ``host_sync_in_network`` in all 3 occurrences.
* **Pair-edge metrics per family**: typed fraction varies by family
  (0.0 for fake-tensor plumbing to 1.0 for mask combinators), so the
  information-gain ranking is family-structured, not program-structured.

### Correction: the algorithmic layer (heuristics demoted)

The token-hash and cosine-cluster census above is a *heuristic prefilter*,
not the comparison theory. The principled layer
(``tools/graph_congruence.py``) computes, over the population's dataflow
DAGs with identifier-blind operator labels and TIR-type seeds:

* **Global value numbering** (Alpern–Wegman–Zadeck / congruence closure)
  on the union DAG of all programs: 19,122 nodes → 10,669 value classes,
  **1,435 shared across programs**, largest shared cones 50+ nodes
  (whole causal-mask construction expressions congruent bottom-up).
  Stated caveat: emitter dataflow edges lack operand position, so
  congruence is modulo argument order until the emitter records
  positions. These classes are exactly the initial e-classes of a
  population e-graph: adding rewrite rules and saturating (equality
  saturation) is the continuation that finds compositions beyond
  syntactic congruence.
* **1-WL refinement** (directed, typed seeds, 4 rounds) per body:
  566 bodies → 500 invariant classes, 38 cross-program, **18 exact
  isomorphisms** (refinement individualized all nodes, making the
  invariant decisive) — the classic filter-verify pipeline with the
  verify step free for half the candidates.

Remaining theory instruments, in order: record operand positions in the
emitter (removes the GVN caveat); **Paige–Tarjan bisimulation refinement
over the alignment relation R** so alignment quality is the computed
coarsest-bisimulation residue rather than a conflict count; **DPO
rewriting** as the formal semantics of composition (the fragment boundary
cut is the interface graph K; the gluing condition is well-formedness of
a proposed splice); equality saturation over the population e-graph.

## The foreign type system as an unexploited vector space

torch.compile's effective type lattice is FakeTensor (shape, dtype,
stride, device) + SymInt ranges + functionalization's alias/mutation
flags; everything else Inductor derives by local pattern matching inside
one captured region. The Vine-side lattice carries dimensions orthogonal
to all of that, none of which any existing fusion/scheduling/kernel
strategy consumes:

1. **Polarity** — every wire has demand and supply ends. License:
   *global materialization elision* (deforestation, Wadler 1988): push a
   consumer's restriction (slice, mask, reduction) through producers
   across module and kernel boundaries, decided by types rather than
   captured-region adjacency.
2. **Per-interface liveness = activation-lifetime types.** The live-byte
   cut at every stage boundary is a typed quantity. License: whole-model
   fusion partitioning and exact rematerialization schedules, versus
   greedy adjacent fusion and heuristic recompute.
3. **Linearity / fork structure per wire.** A linear wire licenses
   destructive update and buffer reuse statically; more importantly it is
   the *seam condition for tile-level pipelining*: a boundary whose types
   are linear and per-tile independent can be crossed by a
   producer–consumer software pipeline with no materialization and no
   sync. This is the quantitative payload of the DPO interface graph K —
   the legality certificate for "compose k fast kernels with j glue".
4. **Capacity/count refinements.** Sizes as types with counted prefixes:
   guard trees collapse to one static graph per capacity epoch,
   CUDA-graphability becomes unconditional (demonstrated empirically:
   one-graph training; an exported program with `symbols []`).
5. **Typed loop independence over module lists.** DOALL typing plus GVN
   congruence of repeated bodies licenses horizontal batching across
   ``nn.Module`` boundaries (N congruent small GEMMs → one batched GEMM)
   — a merge no existing scheduler attempts because module calls are
   opaque to it.

### Roofline ascent as a typed cut problem

The unifying analytic: the roofline position of a fused region is
FLOPs(region) / bytes(∂region), and with liveness+shape types the
boundary bytes are a *static edge weight*. Ascent is then a graph
partition problem — partition the dataflow DAG to maximize the minimum
arithmetic intensity of any region, subject to on-chip capacity bounding
the live bytes interior to a region. Existing compilers approximate this
with local pattern sets precisely because they lack trustworthy
cross-boundary byte weights; the foreign type system makes the objective
computable, turning the optimizer into a graph algorithm with a known
family (min-cut / balanced partition) instead of a heuristic library.
The measured kernel-time decomposition (GEMM fraction per program) gives
each program's current roofline position; the typed partition gives its
ceiling; the difference is the map of where the big wins are, program by
program, on arbitrary DNN-shaped torch code.

Instance-grounding note: architectures whose structure lives in module
*trees* (config-built ``nn.Sequential``) are data, not code; the pair for
such programs must be emitted from the instance's concrete class set
(entries = classes present in the module tree), which the measurement
harness already instantiates anyway.

### Measured: the numerics-refinement lever vs the whole existing stack

Same frozen sample, RTX 5090, batch 8. The full Inductor mode stack on the
matmul-bound ViT trio (gemm_fraction 0.91–0.97): ×1.005–1.11, flat across
default / reduce-overhead / max-autotune — at that GEMM fraction, no
scheduling of the residual 3–9% can reach 10%, and the autotuned Triton
GEMMs do not beat the vendor library. One step in the numerics dimension
of the type lattice (TF32 accumulation, `ALLOW_TF32` — which every
measured configuration had OFF): **×1.65–2.02 on the same three
programs** (196.9→97.3 ms, 83.7→49.6, 230.8→139.8). The lever no
existing optimizer pulls autonomously is a *type* decision; making it
sound is refinement typing over the pair — per-wire mantissa-tolerance
certificates (normalization-absorbing wires vs accumulation-sensitive
ones) — the same move Liquid Types makes for bounds, applied to numerics.
Performance guarantee measured; the correctness certificate is the
research object.

## A tile-level lowerer over the pair: v1 contract

What "a simple cutile-level lowerer and compiler" takes, given what
already exists (typed dataflow DAG; region selection via the pipeline
analysis; a fragment DB with measured kernels; an a-posteriori validator
stack):

* **Input**: one typed region from the partition — nodes classified
  {gemm, norm, pointwise}, wire types carrying shape, dtype refinement,
  linearity, and cut membership (the region boundary).
* **Lowering rules (v1 scope)**: GEMM node → tile mma loop; attached
  single-consumer epilogue/prologue chains → in-register/SMEM epilogue;
  boundary wires → TMA/global loads and stores, one per cut edge. Tile
  shape selection is a small constraint problem: SMEM/register capacity
  bounds the bytes of live interior wires (the liveness types are the
  constraint coefficients); double-buffer depth comes from linearity
  (linear wire → stages=2; forked wire → materialize).
* **Backend**: emit an existing tile DSL rather than PTX — Triton for the
  fastest path, CuTe DSL where layout/mma control matters, cuTile as it
  stabilizes. The lowerer's value is *which* kernel to make and *what is
  legal to fuse into it* — decisions the type system supplies — not
  re-deriving copy/mma microcode the DSLs already own.
* **Composition duty**: the same lowerer is the glue synthesizer of the
  retrieval-composition strategy — when a region matches a DB fragment
  (congruence or WL class), it emits only the boundary adaptation (the
  interface graph K); it authors a fresh kernel only for unmatched
  residue. Kernel families that already exist as measured fragments
  (grouped block-scaled GEMMs among them) are spliced, not rewritten.
* **Validation**: unchanged — counted-prefix parity from a clean state,
  then benchmark row, then A/B; every emitted kernel is a candidate until
  the ledger says otherwise.

## The numerics ladder as refinement types with scale witnesses

Measured so far on the frozen matmul-bound trio: fp32→TF32 = ×1.65–2.02
with the whole Inductor mode stack worth ×1.005–1.11. The hardware ladder
continues roughly ×2 per rung (TF32 → BF16 → FP8 → block-scaled NVFP4 on
sm_120-class parts), so the numerics dimension holds another ~4–8× of
GEMM throughput beyond TF32 — by far the largest unexploited direction in
the lattice. The typing story per rung:

* **TF32/BF16**: a per-wire mantissa-tolerance refinement; certificates
  from dataflow context (normalization-absorbing wires — anything whose
  only consumers rescale, softmax/LayerNorm — accept aggressive rounding;
  accumulation-sensitive wires — loss reductions, long unnormalized
  residual chains — keep width; mma accumulators stay fp32 in hardware).
* **FP8 / block-scaled NVFP4**: the value is a *pair* (codes, scale
  witness) — per-16-element scales turn a statically unknown dynamic
  range into a locally computed witness. The type system's job is exactly
  linear-logic bookkeeping: the scale travels with the tile as a
  capability; dropped or doubled scales are type errors, consumers must
  eliminate the pair coherently. Weight wires get static range witnesses
  (known tensors); activation wires get block witnesses computed in the
  producer's epilogue. Automatic inference = solving for the lowest rung
  per wire such that every certificate discharges — a refinement
  inference problem with the same shape as Liquid Types' predicate
  inference.

## Linearity-typed tile pipelining vs pattern-fusion granularity

Inductor's fusion legality is a fixed op-category pattern set inside one
captured region, with buffer materialization at every "unfusable" seam.
Linearity typing replaces the pattern set with a proof obligation on the
seam itself: any boundary whose wires are linear and per-tile independent
admits producer–consumer tile handoff through SMEM with no
materialization and no sync — including GEMM→softmax→GEMM (the
flash-attention shape, derived rather than hand-recognized) and
GEMM→GEMM chains. Both bounds improve: the *ceiling* rises because
fusions outside the pattern vocabulary become reachable (typed
megakernels over whole linear chains), and the *floor* rises because
legality is proven per seam instead of asserted per pattern, so the
lowerer never has to decline a fusion merely because the pattern library
lacks the case.

### Portfolio dominance: first measured round

Round seed 3224465482 (10 fresh draws): the typed backend as a
*portfolio* — candidates {inductor, typed-rewrites, typed-authorized
reduce-overhead}, selected by measurement, parity as a hard rollback gate
— achieved **geomean +6.9% over the inductor backend, min 1.000, max
1.35**. The dominance floor held exactly (where nothing beat baseline,
baseline was chosen); the parity gate rolled back one miscertified
intervention set (volo_d5, 0.090 rel). The widest win channel this draw
was typed authorization of cudagraph capture (host-sync-free certificate
from the roster), which stock torch.compile will not self-select.

Next integration stage (operator direction): the cudagraphs machinery
*itself* is improvable for the same structural reasons as every prior
stage — capacity/count typing supports fewer graph partitions, stable
addresses, and whole-program capture beyond what cudagraph-trees
heuristics attempt — to be built after these first-order edits are fully
measured and hooked.

### The boundary-tax regime: crush certificates

For models where the frozen counterfactuals show launch-tax dominance
(``tools/crush_certificate.py``, no new JITs — CPU activation profiling +
frozen kernel counts): the small-model half of the population spends
**41–83% of its wall time on kernel boundaries**, not math (e.g.
swiftformer_s: 314 kernels in 1.13 ms → est. 83% seams; lcnet_035: 75%;
resnet14t: 57%). Five of eleven candidates carry the **L2-residency
certificate** (whole working set — weights + max boundary live-set —
under the 96 MB L2), which licenses collapse into a single persistent
kernel with device-side barriers: predicted crush gains 2.3–5.0x.
The ladder, each rung typed-licensed and parity-gated:

1. **PDL overlap** (post-Inductor edit on the existing kernel sequence;
   dataflow types prove which seams may overlap) — recovers part of the
   tax with no new kernels.
2. **Persistent megakernel** where the L2 certificate holds — recovers
   all of it; generated as staged tile pipelines (cuTile/CuTe), weights
   TMA-streamed, barriers device-side.
3. **cuasm — the final lowering, unsealed**: SASS-level scheduling for
   the persistent kernel's inner loops, entering exclusively through the
   fragment DB with WL/GVN signatures and the parity/benchmark validator
   stack. Certificates and gates make the depth of the lowering
   irrelevant to safety.

### Persistent macrokernels: measured mechanism (device-level, model-free)

Two microbenchmarks on the accelerator (no model fitted, no samples
spent) resolved the boundary-tax hypothesis into a precise mechanism:

* **Refuted**: full-device memory-bound stages + ``grid.sync()``
  persistence — 0.73–0.83x vs both chain and cudagraph. On this
  driver/silicon, back-to-back full-device kernels cost almost nothing at
  the boundary (chain ≈ graph), and a grid barrier is itself a boundary
  that also forfeits the hardware scheduler's tail overlap.
* **Confirmed**: the under-filled regime (small stages, the shape of
  small-model kernels) with **tile-local dependencies and zero barriers**
  — each persistent block pipes its tile through all stages privately:
  **1.57–1.72x over cudagraph replay** at 8–18 µs stages x 60.
* **Open**: neighbor (halo) dependencies with naive spin-flag barriers
  eat the whole win (0.96x). Dataflow barriers need Citadel-grade
  engineering (Jia et al., arXiv:1804.06826 — flag coalescing, membar
  scope, retire-order scheduling); such stage fragments belong in the
  fragment DB as measured SASS/CuTe entries with occupancy/register
  metadata.

The compiler-side condition selecting macrokernelization is *typed*: a
maximal callgraph segment qualifies iff its inter-stage dependencies are
tile-local (linearity + per-tile independence — the same seam condition
as §linearity-typed pipelining), and its working set carries the
L2-residency certificate. Depthwise/1x1-dominated families (lcnet,
mobilenet-class) are natively tile-local; 3x3 convs need halo staging.
Macrokernel scope is invisible to Python-level tooling by construction —
it is exactly the "larger sections of a callgraph than normally
detectable" that the pair's whole-program view exists to see.

### The dependency-relation algebra: first census

Strategy selection is name-free: every seam is classified by the
structure of its index relation (identity / bounded-shift / low-rank
broadcast-reduce / associative-scan / bijection / sparse-bounded-degree /
contraction), each class owning one strategy family; novel architectures
decompose into the algebra without being recognized (scan (x) gather
covers RWKV-graph hybrids; reduce+scan+identity covers ssm-attention
blocks). First census over 177 sampled programs, 28k seams: of the
~7.3k confidently classified tensor seams — identity 37%, low-rank 24%,
bijection 21%, contraction 11%, bounded-shift 6%, sparse 0.3% — i.e.
**~88% of classified tensor seams are locality-recoverable**;
contraction, the only intrinsically global class, is ~11% and is exactly
what the fragment DB supplies. 111/177 programs carry macro segments of
>=4 consecutive recoverable seams (longest: 38) — persistent-macrokernel
scope is population-wide, not a small-model quirk. Caveats queued: the
unclassified mass is mostly non-tensor plumbing (denominator needs a
tensor-typed filter), and the scan detector needs a tensor-carry filter
(current certificates catch integer loop counters — formally affine
carries, not compute recurrences).
