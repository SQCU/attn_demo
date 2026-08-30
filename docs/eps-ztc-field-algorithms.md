# The eps/ZTC field algorithms, written out

Hand statement of the algorithm family, replacing frames that crept into
docstrings and sessions (carriers, frontiers, policies, acceptance laws —
all wrong). Everything below is a per-node parallel test plus one upward
closure scan; nothing is a walk.

## 0. Objects

Morton-ordered Haar tree per document; node n = (scale s, ordinal m),
children (s+1, 4m+j). A sparse representation R is valid iff
ancestor-closed: n in R implies parent(n) in R.

## 1. The statistic

    eps*(n) = max over subtree(n) of |c(d)|     # leaf->trunk parallel scan
    tau*(n) = log eps*(n)
    Z(n, eps) = [ tau*(n) >= log eps ]

Total (every address, including dropped ones). Monotone in the tree by
containment — a THEOREM, not a policy. Computed fine-to-coarse.

## 2. The estimator (measurement instrument, not a policy)

A and B emit (tau_hat(n), beta(n)) from causal contexts. Loss, all
parallel over supervised nodes and sampled query epsilons:

    p_hat = sigmoid( beta(n) * (tau_hat(n) - log eps_k) )
    loss += BernoulliNLL( p_hat, Z(n, eps_k) )

The GPT task with eps as the conditioning query operand; score matching
of the crossing CDF. Defines no sparsification behavior.

## 3. The external sparsifier (non-learned data augmentation)

    inputs: eps_doc ~ eps law, budget B ~ log-uniform 64..1024,
            heuristic constants w_own, w_sib, w_conc
    for every node n IN PARALLEL:
        u(n)     = stateless_hash_rng(address, seed)      # replayable
        score(n) = w_own*g(tau(n) - log eps_doc)
                 + w_sib*h(sibling deviation)
                 + w_conc*k(subtree undercommitment)
        keep(n)  = [ u(n) < p(score(n)) ]
    R = closure(keep)        # leaf->trunk OR-scan
    R = budget_cap(R, B)     # parallel prefix; cap from the FINE end so
                             # closure is preserved by construction

Output: an alternate image with a sparser representation. The ensemble
of outputs IS the training distribution. Never trained, never
differentiated through.

## 4. A-side truncation

Algorithm 3 on the GT carrier with the step's sampled operands (tau =
tau*, available pre-encoder). Fully parallel; the rate curriculum is the
law over (eps_doc, B).

## 5. B-side truncation

Algorithm 3 on the B field over ALL packed latent rows, closure upward,
then gather-compact the stream and rebuild the linear-storage causal
band. No causal violation is possible: removal deletes context, never
adds future context. It was always a scatter/gather op.

## 6. Public decode (transport)

    F(n) = base + sum_{j<=k} decode(t_j, address n)   # pointwise field
    for scales 0..S IN PARALLEL:
        evaluate F on all addresses; run algorithm 3 verbatim
        (same weights, same address-keyed draws => bit-identical replay)
    R = closure(keep); budget cap fine-to-coarse
    decode coefficients on R conditioned on the token prefix

Exapixel culling is an optimization with a correctness knob only:
monotonicity licenses skipping subtree(n) when tau_hat(n) + margin <
log eps — conservative by the margin. Never a greedy policy.

## 7. The RVQ object

F_k refines the WHOLE field per stage: stage k+1 corrects F_k anywhere
(any scale, any ordinal) because decode is pointwise in the address and
stages are residuals in latent space, not tree levels. Prefix dropout
trains every F_k; k is the rate knob of the sparsity description; the
short prefix is the thumbnail.

## The defect this replaces

`_publication_wave` implemented greedy coarse-to-fine subtree deletion
with the estimator as value function (children of rejected parents never
allocated) — an uninvited policy optimizing maximum deletion of image
structure, compounding at ~0.65^scale in the measured runs, and
contradicting the statistic's own theorem, which already supplies a
conservative bound for any culling a traversal could want.

## Superseded implementation note (2026-08-30)

The 2026-08-28 density/Bernoulli implementation described here was rejected
and deleted. `src/data/refinement_rejection_pdfs.py`,
`sample_refinement_rejection_mask`, and `sample_basis_rejection` are not
current APIs. The sole current reduction is
`header.realize_coefficient_row_pdf_budget`: its policy relation contains one
complete coefficient-row PDF and one scalar coefficient-row budget. A named
producer may lower epsilon-ZTC fields to that complete PDF, but the shared
selector neither infers a density family nor adds epsilon, tail mass, or seed
as policy fields. Replay identity remains separate execution state.
