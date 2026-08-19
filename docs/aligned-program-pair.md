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
