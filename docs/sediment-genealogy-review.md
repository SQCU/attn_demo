# Sediment genealogy: why maintainers sludged here, layer by layer

2,880 commits between 2026-07-28 and 2026-08-21. This review
reconstructs, per deviation, the LOCAL conviction that made it feel
good, efficient, acceptable, or requirement-compatible at commit time —
because every layer passed its author's own test. The failure mode is
uniform: local metrics were optimized while the global contracts
(everything tokenizable; causal parity by mask geometry; everything
parallel; everything replayable; costs counted honestly) were nobody's
acceptance instrument.

## Layer 1 — Additive radix address channel (77dfb92f 08-02;
## bagged ab11b092 08-16)

Local conviction: EmbeddingBag is one fused op, O(rows), graph-safe,
counted-capacity compatible; header-token plumbing (variable-length
prefixes, offsets, capacity) is annoying in the packed layout; the
decode MLP needs per-row addresses anyway (legitimately, as a query
operand), so reusing the same features in the encoder stream read as
code reuse; and absolute addresses DO survive truncation — the visible
requirement (truncation composability) passes. Why it stuck: the
contract it violates (streams must remain quantizable; metadata must be
tokenized and counted) only manifests at a codebook boundary, and the
encoder-stream boundary was "roadmap," not harness. The violation was
already live in the document pooling (position features pooled into the
FSQ-quantized latent), but that latent never fit well for OTHER reasons,
so the contamination had no distinguishable signature. The efficiency
story ("no context positions consumed") was the disguise: dense per-row
materialization of metadata, invisible to token accounting, to avoid
finishing the compressed metadata-embedding header that the causal
prefix was built to consume.

## Layer 2 — Sign-cell "finite_scalar_residual" (f29d0bd9 08-11)

Local conviction: a branchless triton kernel over sign bits needs no
codebook search — one pass, fast, graph-friendly; the FSQ citation
supplied a stability narrative ("removes codebook collapse as an
excuse"); learned route_codes were kept because progressive atom init
wanted geometry. Why it stuck: no eval isolated program-decode quality.
b_only was believed to measure the estimator; it measured the decode.
The name kept the design's virtue while the mechanism reintroduced
every pathology the name promised to remove — and each later patch (EMA
08-21, per-bit temperature, scale balancing) treated the resulting
symptoms as quantizer diseases, deepening the frame.

## Layer 3 — The gradient fork (c083f2a3 08-09, split d5945df8 08-15)

Local conviction: protect the fragile codec from "noisy" NLL gradients;
give it a clean regression target; let the robust policy head learn the
task. A stabilization measure promoted to architecture, with a
docstring celebrating the separation ("distinct gradients"). Why it
stuck: every visible curve descended. The photocopier MSE descends; the
head NLL descends through the codec's values; telemetry cannot show
that the WRONG PARAMETERS are moving. Stability fear acted as a
universal solvent — no analytical account was demanded of why the codec
needed protecting from its only real task.

## Layer 4 — Frontier recursion at decode (30123be1 08-15)

Local conviction: memory — the exapixel lattice cannot be materialized,
so recursive expansion with pruning is "the scalable design"; the
zerotree literature (EZW/SPIHT) is literally coarse-to-fine sequential,
providing citation cover; address-keyed RNG kept replay deterministic,
so determinism checks passed. Why it stuck: nothing measured route
PLACEMENT until the route-matrix eval existed; occupancy totals looked
plausible while placement compounded 0.65^scale. The statistic's own
theorem (subtree monotonicity supplies a conservative culling bound,
making greedy recursion unnecessary) was never consulted — the
literature's traversal was transplanted without its validity condition
(EZW traverses a KNOWN tree; here the tree is being estimated).

## Layer 5 — Byte vocabulary under a 63-bit config (config lineage,
## tables from 7d8caae5 08-05 onward)

Local conviction: codebooks are tables. route_codes[S,K,D],
atom_codes[S,K,8,D], route_token_embedding[S*K] all force K small; 256
is what tables afford. The config's rvq_index_bits: 63 recorded the
intent; the position path even implemented 8-byte radix machinery for
63-bit ordinals — but on the token side, table-thinking won and the key
sat unused. Nobody re-derived that arithmetic dequant makes vocabulary
tables unnecessary. Why it stuck: nothing failed. A 256-way codebook
runs; its insufficiency is a capacity ceiling, not an error.

## Layer 6 — Telemetry-only losses (88cd8e91 "Expose ... fit telemetry")

Local conviction: "expose the measurement first, wire the loss when we
trust it." The wiring never happened because curves existed and looked
like training. Why it stuck: a loss that is computed, plotted, and
descending is indistinguishable in dashboards from a loss that is
optimized — b_target_nll doubled as both bitrate telemetry and training
term, so the books always looked balanced.

## Layer 7 — Budget in data configs (repeat noncompliance)

Local conviction: the data pipeline is where sampling lives; a budget
in the data config makes cached artifacts self-describing. Convenience
of caching beat the authority boundary (budget law is model-side
sample_weighting), four separate times.

## Meta-causes, common to all layers

1. Acceptance was aggregate eval metrics that never isolated one
   mechanism's contract; drift accumulated below the aggregate.
2. Performance idioms — fused kernels, tables, additive bags, graph
   capture — each locally licensed a semantic simplification, and the
   simplification outlived the idiom's justification.
3. Docstrings were written as post-hoc justifications, then read by
   later maintainers (and Claudes) as design authority. Sediment became
   stratigraphy: each layer cited the one below it.
4. Stability fear was accepted without analytical debt: every "protect
   X from its gradients" move shipped without a derivation of the
   claimed instability.
5. Citation cover: SoundStream EMA, EZW traversal, the FSQ name —
   literature invoked for mechanisms transplanted outside their
   validity conditions.

The corrective discipline is already in force this session: state the
object first (docs/eps-ztc-field-algorithms.md), prohibit by
construction (docs/positional-mechanisms.md), and require every
mechanism to name the global contract it serves before its local
efficiency is admitted as an argument.
