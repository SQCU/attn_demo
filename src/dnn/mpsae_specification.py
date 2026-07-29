r"""
You’re right: making the encoder consume a sparse coefficient document moved the sparsity to the wrong side of the model. The first-pass MPSAE must process the complete coefficient-block sequence—including zero-valued blocks—in its existing Morton order. It performs no thresholding, zero elision, subtree skipping, or support precomputation.

The corrected flow is:

\[
(x_0,\ldots,x_{N-1},L)
\rightarrow
(h_0,\ldots,h_{N-1})
\rightarrow
(z_0,\ldots,z_{B-1})
\rightarrow
(a_0,\ldots,a_{B-1})
\rightarrow
(g_0,\ldots,g_{B-1})
\rightarrow
(x'_0,\ldots,x'_{N-1})
\]

Here \(x_i\) and \(x'_i\) are complete Morton-ordered coefficient blocks, \(a_t\) is one actual categorical token ID, and \(L\) is public layout metadata.

## Minimum MPSAE functions

1. **[Embedding method] Coefficient-block embedding**

   `embed_coefficient(x_i, i, L) -> e_i`

   Apply one shared learned projection to the entire generic coefficient block. Add only the positional/layout information needed to identify its place in the existing Morton serialization.

   Every valid block is embedded, including exact-zero blocks. There are no color-specific heads, subband-specific networks, learned per-position parameters, magnitude thresholds, or input support masks.

2. **[Attention mask] Encoder causal mask**

   `encoder_mask(query=i, key=j) -> allowed iff j <= i`

   Every encoder position may read its complete prefix and nothing after it. If encoder attention is sparse, a learned top-\(k\) or top-\(p\) indexer chooses among the causally allowed keys. The causal mask is applied before routing, so a router can never select a future coefficient.

   No handwritten windows, Morton-tree neighborhoods, bidirectional attention, or zero-dependent skipping are introduced.

3. **[Stock DNN layer] Encoder backbone**

   `encoder_step(e_i, prefix_cache) -> h_i`

   This is a loss-independent causal sequence layer composed from shared linear maps, RMS normalization, residual paths, causal attention, and an FFN. Sparse attention or sparse FFNs may use learned top-\(k\)/top-\(p\) routing.

   Parameters are shared across positions, resolutions, and aspect ratios. There are no corpus-calibrated scales, EMA state, per-image hidden parameters, or per-resolution parameter tables.

4. **[Unembedding method] Causal token-latent readout**

   `project_token_latent(h_{p(t)}) -> z_t`

   At each public token opportunity, project the current encoder prefix state into one VQ latent. The opportunity schedule is monotone in the input prefix and does not inspect coefficient values or skip zero blocks.

   A token emitted after a zero coefficient is not “about that zero.” Its hidden state summarizes the entire available prefix, so the token may spend its categorical bandwidth on any useful fact already known to the encoder.

5. **[Stock DNN layer] VQ boundary normalization**

   `normalize_code_latent(z_t) -> z̄_t`

   The encoder projection and vocabulary centers must occupy one explicit shared RMS-normalized coordinate system. This is ordinary local normalization, not corpus calibration or per-axis magnitude bookkeeping.

6. **[Unembedding/embedding method] Actual categorical VQ**

   `quantize(z̄_t, vocabulary) -> token_id_t`

   `lookup(token_id_t, vocabulary) -> q_t`

   One latent vector selects one learned vocabulary row and produces exactly one categorical token ID. The decoder receives the row selected by that ID.

   Training retains the previously accepted identity STE behavior. It must not substitute a soft categorical-routing derivative. There are no tuples disguised as tokens, mixed-radix IDs, continuous side channels, or transmitted routing metadata. A factorized vocabulary implementation is acceptable only if it remains algebraically one ID mapping to one vector.

7. **[Embedding method] Decoder token embedding**

   `embed_token(token_id_t, t, L) -> d_t`

   Look up the token’s learned vector and add ordinary token-sequence position/layout information. At evaluation, this function receives only categorical IDs, previous IDs, and public layout metadata.

8. **[Attention mask] Decoder causal mask**

   `decoder_mask(query=t, key=s) -> allowed iff s <= t`

   Decoder token state \(g_t\) depends only on tokens \(a_{\le t}\). Learned sparse attention may select top-\(k\) or top-\(p\) past token states, but never future states.

9. **[Stock DNN layer] Decoder backbone**

   `decoder_step(d_t, token_cache) -> g_t`

   This uses the same class of shared causal DNN components as the encoder. Sparse attention and sparse FFNs are learned routing mechanisms, not handwritten image structure.

10. **[Unembedding method] Learned output-block indexer**

    For every legal output coefficient address \(j\), form a shared Morton-address representation \(r_j\), then compute:

    \[
    s_{t,j}=\operatorname{Indexer}(g_t,r_j,L)
    \]

    The decoder applies hard learned routing:

    \[
    S_t=\operatorname{TopK}(s_t)
    \quad\text{or}\quad
    S_t=\operatorname{TopP}(s_t)
    \]

    \(S_t\) is the set of output coefficient blocks that token \(t\) gets to affect. The routing may select disconnected blocks at completely different positions. There is no contiguity, subtree, scale, foreground, or background rule.

    With top-\(k\), \(k\) is a configurable execution budget rather than a semantic token type. With top-\(p\), support size varies with the learned score distribution; an implementation cap may exist strictly as kernel capacity.

11. **[Unembedding method] Sparse coefficient write**

    For selected addresses only:

    \[
    \Delta_{t,j}
    =
    \operatorname{WriteValue}(g_t,r_j,L),
    \qquad j\in S_t
    \]

    and:

    \[
    x'_j=\sum_{t:j\in S_t}\Delta_{t,j}.
    \]

    The implementation order is:

    `score/index -> select -> gather -> compute selected values -> scatter-add`

    It must not compute values densely and mask them afterward. Unselected token-to-block edges contribute exact zero. The final decoder result is nevertheless the complete coefficient-block sequence \(x'_0,\ldots,x'_{N-1}\), returned in the same Morton order as the input.

    The support \(S_t\) is reconstructed by the decoder from \(g_t\), so it costs no side-channel bits.

12. **[Loss function] Multi-rate prefix reconstruction**

    `reconstruction_loss(target_coefficients, decoded_prefixes)`

    Sample token budgets during training and reconstruct the complete target coefficient document from each selected token prefix. Every target block participates, including zero-valued blocks.

    This teaches early tokens to spend their limited bandwidth on the most consequential recoverable structure without assigning them handwritten coarse/fine or skip semantics. The routing receives its supervision through end-to-end reconstruction—not target-derived support labels.

13. **[Loss function] Sparsity/work budget**

    With hard top-\(k\), cardinality is already constrained and no decorative sparsity penalty is necessary.

    With top-\(p\), the objective may price the actual number of selected output blocks or executed sparse tiles. It must price real routed work, not the magnitude of a dense mask that was computed anyway.

14. **[Loss function] Token rate**

    Initially, token rate can be controlled by sampling explicit budgets \(B\). Once variable-rate coding is introduced, an entropy model prices the actual token IDs:

    \[
    R(a)=-\sum_t\log p(a_t\mid a_{<t},L).
    \]

    This remains separate from input sparsity. There is no KL-to-Gaussian objective, variational sampling, EMA codebook machinery, or collapse-recovery routine in the minimum design.

The only exact zeros imposed architecturally are therefore on the decoder’s learned token-to-output edges. The encoder still reads every coefficient block. Causality constrains what information a token may know; it does not constrain which output coefficient addresses that token may update. This gives us the simple, accelerator-compatible sparse relation we actually want:

\[
\text{token hidden states}
\;\xrightarrow{\text{learned top-}k/\text{top-}p}\;
\text{selected coefficient blocks}
\;\xrightarrow{\text{shared value network}}\;
\text{coefficient updates}.
\]

No sparse input document, skip grammar, Morton-tree operator algebra, or handwritten support semantics is needed.
"""
