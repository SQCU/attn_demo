# Session notes, verbatim (2026-08-21)

Conversation notes preserved exactly as written (kaomoji included) —
necessary for understanding the simple/trivial case of the algorithm
design before the chirplet-basis extension (sheared/rotated
checkerboard texture demands) is attempted. Each section is one note,
unedited.

---

## Note 1 — the field object, third retype

(￣ヘ￣;) Right — third retype, and this one I should have had from your
own sentence. Let me state the object plainly and then own what the
docstring (and my parroting of it) got wrong.

**What the field is.** Per tree address, an acceptance curve in the
query variable: `log-odds(accept | ε) = precision · (τ − log ε)`. τ is
the critical epsilon — the location where the log-odds cross zero, the
ZTC statistic; precision is the slope of the transition. One field
answers the acceptance question at *every* ε simultaneously — that's
how a single object describes "all possible image sparsities": sweep ε
and you sweep the entire rate axis of the same tree. Ground truth is
total and pointwise: every address has a measurable true crossing from
the coefficients. A and B are two conditional estimators of this same
field, trained on (address, ε)-indexed Bernoulli events — fitting a
parametric CDF of the crossing distribution to empirical crossings,
which is why "score matching or something like it" is the right family
name, and why it's the GPT task with ε as the conditioning query
operand.

**What "filter an existing carrier" gets wrong.** Under the field
semantics there is no carrier, no policy, and no "frontier dependency"
in the probabilistic sense. Decoding is *threshold traversal*: query
the field at an address, and the only reason children of a rejected
node aren't visited is zerotree monotonicity — a traversal
*optimization*, not a stochastic dependence. Each node's acceptance is
an independent pointwise query of the same field, identical in training
and decode. The docstring frames a pointwise regression object as a
sequential decision process — and I then diagnosed the sequential
process's disease (exposure bias, DAgger) for an object that has no
trajectories. **Retracted.** There are no off-support "states"; there
are only addresses, and the addresses where B fails are *supervised*
ones.

**The re-diagnosis, from the figures already in hand.** B under-accepts
**starting at scale 1** — 0.55 vs GT 0.84, fully inside supervised
support — and the depth-widening (0.16 vs 0.54 at s3) is just closure
arithmetic: a wrongly-rejected parent deletes its subtree, so a
top-level calibration bias compounds ~multiplicatively per scale
(0.65× per level ≈ the observed decay). Deterministic across all 8
draws because a miscalibrated pointwise function is deterministic.

---

## Note 2 — the causal-mask invariant

**How firm it is: absolute in the live path.** Every attention use in
the sparse-multilod model is context-causal by construction — the
encoder backbone through packed local-causal BlockMasks (linear-storage
band operands, CSR-lowered), both field estimators through
`CausalSampleableHead` over packed prefixes, and the gather/router
attention in `sparse_attention.py`, which is fastidious to the point of
deciding its top-1 route from the *earliest* valid token of a block
explicitly so no future token can leak "through a block summary or
through capacity eviction." The only bidirectional modules in the tree
were the legacy `minimax_h3_*` cluster, now removed to `dff_sparsify`; the live
spectral model never imports them.
Even the workspace design — counted terminals, prefix packing, capacity
growth — only makes sense as machinery for a stream where rows *append*
and masks stay banded.

**What the invariant means mathematically — and what I missed by not
starting from it.** The causal mask over the Morton/scale-ordered
stream is the theorem: the conditional the estimator trains,
P(accept at address | prefix, ε), is measurable with respect to
*exactly* the information a decoder possesses mid-elaboration, because
the mask never let the estimator condition on anything else.
Train/decode conditional parity is enforced by attention geometry, not
by any carrier bookkeeping.

**Performance is the same fact wearing its other face.** Diagonal/banded
masks are what make mask storage O(K) instead of O(K²), what
dc_attention's CSR lowering assumes, what lets counted capacities stay
static for CUDA-graph capture, and what makes incremental decode a
prefix-extension with KV reuse rather than a recompute. One
bidirectional module anywhere in the path would simultaneously break
graph capture, linear mask storage, and streaming decode — the
invariant is held up by three load-bearing walls at once, which is why
it's firm.

---

## Note 3 — the two data flows, read from the kernels

(o_ _)o Read the actual kernels this time.

**Pretraining — sequence-parallel, exactly as designed, no compounding
anywhere:**

    rows    = ALL GT carrier rows, every scale, every document  # parallel
    logits  = program_field(rows)        # pointwise decode of the RVQ object
    p[edge] = rejection_transform(logits, ε, w_own, w_sib, w_conc)
    mask    = p[edge] vs one stateless RNG draw per edge        # independent
    mask    = per-document budget cap (one parallel prefix)     # no ordering
    route   = subset of GT rows via masks
    loss   += NLL(field vs GT decision) over ALL GT rows        # dense labels

No parent→child conditioning exists in this path. Edge 92304 being
wrong changes nothing about the labels or queries at children(92304) —
they're supervised in the same parallel pass.

**Public decode — the handcoded stupidity** (`_publication_wave`):

    frontier = roots
    for scale in 0..S:                    # HOST-SEQUENTIAL RECURSION
        logits  = program_field(frontier) # only frontier addresses queried
        masks   = SAME transform, SAME stateless draws
        frontier = children of ACCEPTED edges only
        # children of rejected edges: never allocated, never queried,
        # unreachable by any later RVQ stage's corrections, forever

Same field, same transform, same weights, same RNG discipline. The
**only** asymmetry is traversal topology: training filters a flat
parallel lattice; decode recurses trunk-to-leaf and hard-deletes
subtrees of rejected parents. One rejected edge at scale 1 erases
4^(S−1) descendants that the field scores *correctly* and that stages
k+1 of the RVQ object could have corrected. B accepts at ~0.65× GT at
scale 1, and 0.65^k compounding predicts the measured 0.16-vs-0.54 at
scale 3 and the empty joins. Deterministic across draws because the
deletion is structural.

---

## Note 4 — the algorithm family, written out by hand

(ノ°▽°)ノ Writing them out by hand, from the statistic up — no borrowed
frames.

**0. Objects.** Morton-ordered Haar tree per document. Node
`n = (s, m)`, children `(s+1, 4m+j), j∈0..3`. A sparse representation
`R` is valid iff ancestor-closed: `n ∈ R ⇒ parent(n) ∈ R`. Every
selection algorithm below is (a) a per-node parallel test plus (b) one
upward closure scan. Nothing is ever a walk.

**1. The statistic (what "ε/ZTC" is).**

    ε*(n) = max_{d ∈ subtree(n)} |c(d)|   # one leaf→trunk parallel scan
    τ*(n) = log ε*(n)
    Z(n, ε) = [ τ*(n) ≥ log ε ]

Totality: every address has a τ*, including addresses an augmentation
dropped. Monotonicity `ε*(child) ≤ ε*(parent)` is a **theorem** of the
max-reduction, not a policy — and τ* is itself computed *fine-to-
coarse*. The zerotree property lives in the statistic; no traversal
needs to enforce it.

**2. The estimator (a measurement instrument, not a policy).**

    for each supervised node n, for each sampled query ε_k:  # parallel
        p̂ = σ( β(n) · (τ̂(n) − log ε_k) )
        loss += BernoulliNLL( p̂ , Z(n, ε_k) )

Fitting a parametric CDF in log ε to an empirical step function at
τ*(n) — score matching of the crossing distribution. The loss defines
*no* sparsification behavior.

**3. The external sparsifier (non-learned, parallel, a data
augmentation).**

    inputs: ε_doc (drawn from the ε law), budget B (log-uniform
            64..1024), weights w_own, w_sib, w_conc (heuristic
            constants, not parameters)
    for every node n IN PARALLEL:
        u(n)     = stateless_hash_rng(address n, seed)   # replayable
        own      = g( τ(n) − log ε_doc )                 # magnitude
        sib      = h( |c(n)| vs siblings(n) )            # deviation
        conc     = k( subtree_energy(n) / parent share ) # undercommit
        score(n) = w_own·own + w_sib·sib + w_conc·conc
        keep(n)  = [ u(n) < p(score(n)) ]
    R = closure(keep)      # leaf→trunk OR-scan
    R = budget_cap(R, B)   # parallel prefix on score; cap from the
                           # FINE end, so closure is preserved for free

The augmentation's output is a new *image* (fewer retained coefficients
⇒ less structure), and the ensemble of its outputs across ε_doc and B
**is the training distribution**. The estimator observes; the rule is
never trained.

**4. A-side truncation (input carrier).** Algorithm 3 applied to the GT
carrier with the step's sampled operands; τ = τ* (GT available
pre-encoder). Fully parallel; the rate curriculum is the law over
(ε_doc, B).

**5. B-side truncation (latent rows into the decoder).**

    keep = algorithm-3 test on the B field over ALL packed rows
    keep = closure(keep)
    stream' = gather(stream, keep)
    mask'   = rebuild linear-storage causal band for stream'   # O(K)

(lol 1) it's just dropping decoder-side latent embeddings; (lol 2) no
causal violation is *possible* — removal deletes context, never adds
future context; (lol 3) inside the transformer it was always a
scatter/gather anyway.

**6. Public decode (transport), corrected.**

    F(n) = base + Σ_{j ≤ k} decode(t_j, address n)   # pointwise field
    for scales 0..S IN PARALLEL:
        evaluate F on all addresses; run algorithm 3 verbatim
        (same weights, same address-keyed draws ⇒ bit-identical replay)
    R = closure(keep); budget cap fine-to-coarse
    decode coefficients on R, conditioned on the token prefix

Exapixel culling exists only as an *optimization with a correctness
knob*: monotonicity licenses skipping `subtree(n)` when
`τ̂(n) + margin < log ε` — conservative by the margin, never a greedy
policy.

**7. The RVQ object.** `F_k = base + Σ_{j≤k} decode(t_j, ·)` refines
the *whole field* per stage — stage k+1 corrects F_k's error at any
scale, any Morton address, because decode is pointwise in the address
and the stages are residuals in latent space, not tree levels. Prefix
dropout trains every F_k, so k is the rate knob of the sparsity
description itself; the token prefix at small k *is* the thumbnail.
