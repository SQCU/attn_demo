# Online mask distillation: dense -> (local/global + DSA indexer), continuously

Spec (user, 2026-07-27): distill a full-self-attention model into a sliding-window +
lightning-indexer model *continuously during pretraining, for any pretraining duration*,
by incrementally swapping attention masks as loss equalizes between branches; spend the
freed capacity on batch size on the same accelerator layout.

Placement: `dc_attention.indexer` ships the scorer, deterministic top-k selection and the
IndexShare schedule, but its score core is `@torch.no_grad` serving code and carries no
training recipe. By DCA's own block contract -- "mask construction and cache ownership
remain with the caller" -- masks are caller-owned state, so their schedule is trainer
code. This recipe therefore lives here, with the mask owner, not in dc-attention's model
files.

## Objects

One doc-packed causal stack, L layers. Per layer l and query i an allowed key set
S_l(i) subset of {j <= i, doc(j) = doc(i)}; attention weights p_i^l(j) over S_l(i);
layer output a_i = sum_j p_i^l(j) v_j.

Regimes, as masks:

    S_dense(i)    = { j <= i } ∩ doc                      (the teacher)
    S_target_l(i) = { |i-j| <= w }        for local layers
                    topk_k(s_i)           for the every-k_alt global layers

The homotopy M(tau): M(0) = dense everywhere; M(1) = target; moved by two monotone
knobs per layer -- the window w_l shrinking from infinity, and each global layer flipping
from all-keys to indexer top-k with k_l shrinking. Edges are only ever REMOVED (a
ratchet), so every intermediate mask contains the target and is contained in dense.

## The certificate (no second branch required)

The mass about to be removed is computable in the CURRENT forward, free:

    m_i^l = sum over j in S_now \ S_next of p_i^l(j)

Restricting p to S and renormalizing has total variation exactly m_i, so the layer
output perturbation obeys

    || a_i - a_i^S || <= 2 m_i * max_j || v_j ||

and the loss perturbation of one shrink is bounded through the layerwise Lipschitz
chain. Gate: advance layer l only while quantile_q(m_i^l) < delta. Training between
steps re-equalizes; the whole is a gated homotopy, not phases -- which is what makes it
valid for any pretraining duration: d(tau) adapts to however long the run is.

## Indexer trained online -- the model is its own teacher

Scorer (the shipped shape; MQA, one key per token, fp32 score path):

    s_i(j) = sum_h (W_w x_i)_h / sqrt(H) * relu( <W_q^h x_i, W_k x_j> / sqrt(d_I) )

While a global layer still runs any superset regime, its true head-mean attention
p_bar_i is available in the same forward. Train the scorer online:

    L_idx = sum_i KL( p_bar_i || softmax_{j<=i} s_i(j) )        added at weight lambda

No warmup phase, no teacher checkpoint. Flip gate for a global layer:
quantile_q(1 - recall_k) < delta, where recall_k(i) = sum over topk_k(s_i) of
p_bar_i(j). After the flip p_bar is observable only on audit forwards: re-run that
layer dense on a probe fraction phi of batches; recall regression re-opens the layer
(hysteresis, one-way ratchet otherwise).

## Loss equalization between branches

The user's gate, on a probe fraction phi: evaluate L under M(tau_next) against L under
M(tau) and advance while the difference < epsilon. The removed-mass certificate is the
cheap continuous signal; the explicit branch comparison is the audit that the bound is
not doing the work.

## The batch dividend

FLOPs/token C(tau) falls monotonically. Measured at this project's shapes (page bricks,
d = 256, 4 layers): 12.99 GF dense -> ~2.6 GF at the local/global end state -> ~1.2 GF
with the span router; at N = 25k bricks (largest drawn pages): ~1,280 GF -> ~90 GF.
On a fixed accelerator layout and step time:

    B(tau) = B_0 * C(0) / C(tau)

raised only while B(tau) <= B_crit (gradient-noise scale). The gates cooperate: B_crit
grows as loss falls, and tau ratchets late. Freed capacity is spent, never banked.

## Scope

The same ratchet-with-certificate covers all three sparsifiers in this project:

    local windows      removed-mass certificate m_i
    indexer top-k      recall certificate 1 - recall_k
    span router        routed-away energy vs the declared lowfloornoise floor

One recipe: shrink a keep-set under a mass certificate, gated by loss equalization,
spend the savings on batch. The three coefficient imagespaces audit the end state: a
sparsified model that keys on zeros or absence cliffs between budgetpresparsified and
lowfloornoise on the same field.
