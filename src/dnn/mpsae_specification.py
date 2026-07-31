r"""
The first-pass MPSAE uses brutalist causal streaming compression. Its
`encoder_context_maximum_blocks` configuration owns the streamed coefficient
document maximum \(M\) independently of the original field geometry \(N\).
The encoder and reconstruction target both contain the first
\(\min(M,N)\) coefficient blocks—including zero-valued blocks—without
thresholding, energy routing, subtree selection, or pre-embedding winnowing.
No suffix block is embedded or passed through the encoder backbone. A learned
input-support router is explicitly deferred beyond V1.

The V1 flow is:

\[
(x_0,\ldots,x_{\min(M,N)-1},L)
\rightarrow
(h_0,\ldots,h_{\min(M,N)-1})
\rightarrow
(z_0,\ldots,z_{B-1})
\rightarrow
(a_0,\ldots,a_{B-1})
\rightarrow
(g_0,\ldots,g_{B-1})
\rightarrow
(x'_0,\ldots,x'_{\min(M,N)-1})
\]

Here \(x_i\) is an explored Morton-prefix block, \(x'_i\) belongs to the
complete reconstructed coefficient geometry, \(a_t\) is one actual categorical
token ID, and \(L\) is public layout metadata. Increasing \(N\) alone does not
increase encoder work after \(M\) has been reached.

## Minimum MPSAE functions

1. **[Embedding method] Coefficient-block embedding**

   `embed_coefficient(x_i, i, L) -> e_i`

   Apply one shared learned projection to the entire generic coefficient block. Add only the positional/layout information needed to identify its place in the existing Morton serialization.

   Every block inside the configured prefix is embedded, including exact-zero
   blocks. Blocks after the prefix are not materialized for the encoder. There
   are no color-specific heads, subband-specific networks, learned per-position
   parameters, magnitude thresholds, or input support masks.

2. **[Attention mask] Encoder causal mask**

   `encoder_mask(query=i, key=j) -> allowed iff j <= i`

   Every explored encoder position may read its complete explored prefix and
   nothing after it. If encoder attention is sparse, a learned top-\(k\) or
   top-\(p\) indexer chooses among the causally allowed keys. The causal mask is
   applied before routing, so a router can never select a future coefficient.

   No handwritten windows, Morton-tree neighborhoods, bidirectional attention, or zero-dependent skipping are introduced.

3. **[Stock DNN layer] Encoder backbone**

   `encoder_step(e_i, prefix_cache) -> h_i`

   This is a loss-independent causal sequence layer composed from shared linear maps, RMS normalization, residual paths, causal attention, and an FFN. Sparse attention or sparse FFNs may use learned top-\(k\)/top-\(p\) routing.

   Parameters are shared across positions, resolutions, and aspect ratios. There are no corpus-calibrated scales, EMA state, per-image hidden parameters, or per-resolution parameter tables.

4. **[Unembedding method] Causal token-latent readout**

   `project_token_latent(h_{p(t)}) -> z_t`

   At each public token opportunity, project the current encoder prefix state
   into one VQ latent. Opportunities are distributed monotonically across the
   explored prefix, not the unmaterialized suffix, and do not inspect
   coefficient values or skip zero blocks within that prefix.

   A token emitted after a zero coefficient is not “about that zero.” Its hidden state summarizes the entire available prefix, so the token may spend its categorical bandwidth on any useful fact already known to the encoder.

5. **[Stock DNN layer] VQ boundary normalization**

   `normalize_code_latent(z_t) -> z̄_t`

   The encoder projection and vocabulary centers must occupy one explicit shared RMS-normalized coordinate system. This is ordinary local normalization, not corpus calibration or per-axis magnitude bookkeeping.

6. **[Unembedding/embedding method] Actual categorical VQ**

   `quantize(z̄_t, vocabulary) -> token_id_t`

   `lookup(token_id_t, vocabulary) -> q_t`

   One latent vector selects one learned vocabulary row and produces exactly one categorical token ID. The decoder receives the row selected by that ID.

   Training retains the previously accepted identity STE behavior. It must not substitute a soft categorical-routing derivative. There are no tuples disguised as tokens, continuous side channels, or transmitted routing metadata. Private arithmetic may factor one categorical row index into Cartesian scalar coordinates only when it remains algebraically one ID mapping to one vector.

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

    It must not compute values densely and mask them afterward. Unselected token-to-block edges contribute exact zero. The final decoder result is the streamed coefficient-block sequence \(x'_0,\ldots,x'_{\min(M,N)-1}\), returned in the same Morton order as the input. A terminal exporter interprets the unstreamed suffix of the declared field as exact zero.

    The support \(S_t\) is reconstructed by the decoder from \(g_t\), so it costs no side-channel bits.

12. **[Loss function] Multi-rate prefix reconstruction**

    `reconstruction_loss(target_coefficients, decoded_prefixes)`

    Sample token budgets during training and reconstruct the entire streamed target coefficient document from each selected token prefix. Every streamed target block participates, including zero-valued blocks; no loss is assigned to coefficients the encoder was not given.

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

The encoder truncation is a value-blind rate/configuration choice rather than a
learned support decision. Within the explored prefix it reads every block.
Causality constrains what information a token may know; it does not constrain
which output coefficient addresses that token may update. This gives us the
simple, accelerator-compatible sparse relation we actually want:

\[
\text{token hidden states}
\;\xrightarrow{\text{learned top-}k/\text{top-}p}\;
\text{selected coefficient blocks}
\;\xrightarrow{\text{shared value network}}\;
\text{coefficient updates}.
\]

No input router, skip grammar, Morton-tree operator algebra, or value-dependent
support semantics is present in V1.

## External module ownership

The learned sparse output selector is not an inline codec network. Its dependency
direction is:

`MPSAE codec -> de-fault-transformer -> dc-attention`.

`dc-attention.sparse_cross` owns the generic indexing algebra and sparse tensor
lowering:

- `SparseCrossIndexerConfig`
- `SparseCrossIndexer`
- `SparseCrossSelection`
- `gather_sparse_cross`
- `scatter_sparse_cross`

`SparseCrossIndexer` receives packed decoder source states
`(total_tokens, model_dim)`, packed destination feature vectors
`(total_coefficient_blocks, address_dim)`, and the source/destination document
offsets. It evaluates cross scores independently inside each corresponding
pair of document spans. It never constructs a padded batch axis or admits an
edge between different documents. Learned source, destination, and head-gating
projections form inexpensive low-dimensional DSA-style cross scores inside
each span. The indexer then produces either a hard top-\(k\) support or a hard
top-\(p\) support bounded by a configured route capacity.

The route gate is exactly one for a selected edge and exactly zero for an
unselected edge in the forward pass. Its backward derivative is taken through
the selected softmax probability. Thus reconstruction gradients train the
indexer without probability-attenuating the magnitude of a selected coefficient
write. This routing STE is independent of, and does not replace, the accepted
identity STE at the categorical VQ boundary.

Only the low-dimensional index score table is dense. Destination features are
gathered after support selection, coefficient deltas are computed only for those
selected rows, and the selected deltas are scatter-added. The DCA primitive has
no Morton knowledge, image semantics, causal policy, per-position parameters, or
learned state outside its shared projections.

`de_fault_transformer.sparse_cross` owns the model-facing learned composition:

- `SparseCrossWriteLayerConfig`
- `SparseCrossWriteLayer`
- `SparseCrossWriteOutput`

For each selected pair of decoder state \(g_t\) and address feature \(r_j\), the
layer computes:

\[
\Delta_{t,j}
=
W_o\operatorname{SiLU}(W_g g_t + W_r r_j).
\]

The source, destination, and output maps are ordinary shared learned linear
projections. They are shared over every token, coefficient address, resolution,
and aspect ratio. The layer returns both selected per-edge writes and the
complete scatter-added destination table, along with route diagnostics such as
support cardinality, selected probability mass, and route entropy.

The codec imports this layer directly:

```
from de_fault_transformer.sparse_cross import (
    SparseCrossWriteLayer,
    SparseCrossWriteLayerConfig,
)
```

The codec does not redefine a query projection, destination projection, head
gate, route STE, selected-value network, gather, or scatter. Its local
responsibilities are limited to constructing the public Morton-address features
\(r_j\), passing the packed source and destination document offsets, invoking
the imported layer, and interpreting the returned destination rows as
coefficient blocks.

The two masks in this decoder have different types and must not be conflated:

1. The decoder causal attention mask has shape over token positions and ensures
   \(g_t\) depends only on \(a_{\leq t}\).
2. The sparse-cross document segmentation pairs each token span only with its
   own output-coefficient span. There are no nonexistent or padded addresses.
   Every destination present in that document span is legal for every token in
   the corresponding token span.

There is no notion of a “future coefficient address.” Once a causally valid
decoder hidden state exists, it may route a write to any valid Morton-addressed
coefficient block, including a disconnected block far from every address chosen
by earlier tokens. The selected support is recomputed from the categorical token
prefix and public layout metadata, so it is not serialized and consumes no
side-channel bits.

The model-facing configuration names every capacity rather than embedding codec
constants in the network:

```
SparseCrossWriteLayerConfig(
    source_dim=model_dim,
    destination_dim=morton_address_dim,
    index_heads=index_heads,
    index_head_dim=index_head_dim,
    route_capacity=maximum_routes_per_token,
    write_hidden_dim=write_hidden_dim,
    output_dim=coefficient_block_dim,
    selection_mode=selection_mode,
    top_p=top_p,
    temperature=route_temperature,
    bias=use_projection_bias,
)
```

For arbitrary shapes, unrelated documents are concatenated into packed source
and destination streams. Offsets identify their spans; no common
coefficient-block extent exists. Address features remain functions of local
Morton ordinal and public layout \(L\); no per-resolution table or per-position
parameter is introduced. A top-\(k\) route capacity is an explicit work budget.
In top-\(p\) mode it is only the maximum storage/kernel capacity for the learned
variable-size support.

## NVFP4 Fourier-address capacity

Let the complete embedding width be `embdim = D` and reserve `d` coordinates
for the Morton-address Fourier features:

\[
e_i =
\left[
\operatorname{FourierFeatures}_d(i,L)
\,;\,
\operatorname{Linear}_{D-d}(x_i)
\right].
\]

This is a split of an already allocated hidden vector, not an increase in its
width. The positional subspace costs `d` coordinates and leaves `D - d`
coordinates for the learned coefficient projection. A 32-coordinate split is
3.125% of a 1024-wide embedding and 6.25% of a 512-wide embedding. A
48-coordinate split is respectively 4.6875% and 9.375%. The first transformer
projection can learn any desired mixing between the two subspaces, or learn to
ignore the Fourier columns.

NVFP4 is not bare E2M1 storage. Each group of 16 E2M1 values shares one FP8
E4M3 scale, and the complete tensor has an additional shared FP32 scale. The
NVFP4 representation is:

\[
x=x_{\mathrm{E2M1}}s_{\mathrm{block}}s_{\mathrm{global}}.
\]

Consequently a `d`-coordinate Fourier subspace occupies, before the amortized
global scale:

\[
B_{\mathrm{stored}}
=
4d+8\left\lceil\frac d{16}\right\rceil
\quad\text{bits}.
\]

The 32- and 48-coordinate choices are especially convenient because they are
exactly two and three complete NVFP4 microscale blocks. The Fourier coordinates
can occupy contiguous blocks and never share a block scale with coefficient
content. Their standalone materialized footprints are only 18 and 27 bytes per
position. In a fixed-width split embedding even those bytes are not incremental
activation width: they replace the same number of coefficient-feature
coordinates.

The E2M1 positive magnitudes are:

\[
0,\;0.5,\;1,\;1.5,\;2,\;3,\;4,\;6.
\]

A fixed-scale sine/cosine pair traversing the unit circle reaches roughly 56
distinct quantized phase pairs, or about 5.8 optimistic phase bits. The design
does not need to operate near that collision boundary. Budgeting only 16
well-separated phase sectors gives four robust address bits per sine/cosine
pair. With `d / 2` pairs this gives the conservative design capacity:

\[
B_{\mathrm{address}}\approx
4\frac d2=2d
\quad\text{Morton-ordinal bits}.
\]

For \(N\) coefficient bricks and an approximately square coefficient field
with \(c\) coefficient cells per brick:

\[
N_{\max}\approx2^{2d},
\qquad
S_{\max}\approx\sqrt{cN_{\max}}=\sqrt c\,2^d.
\]

| Fourier dimensions | NVFP4 blocks | Materialized bytes | Conservative ordinal bits | Approximate square side |
|---:|---:|---:|---:|---:|
| 32 | 2 | 18 | 64 | \(2^{32}\sqrt c\) |
| 48 | 3 | 27 | 96 | \(2^{48}\sqrt c\) |

Both choices therefore provide an effectively unusably large Morton indexing
capacity: execution, memory, and the number of coefficient blocks become
impossible constraints enormously earlier than address exhaustion does. The
extra positional width is a modest and deliberate purchase of route separation
and quantization margin, not an attempt to approach the theoretical capacity
limit.

Dimension alone does not repair a bad frequency schedule. The frequency bank
must give supported Morton ordinals separated phase signatures, with high
frequencies supplying local resolution and lower frequencies disambiguating
wraps. NVFP4 block scaling then preserves the useful phase geometry across each
16-coordinate group; its scale metadata supplies dynamic range and numerical
fidelity rather than independent address payload.

The format details are documented by NVIDIA:

- [NVFP4 data format and hierarchical block scaling](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.16/user-guide/features/low_precision_training/nvfp4/nvfp4.html)
- [E2M1 representable magnitudes](https://developer.nvidia.com/blog/creating-the-nvidia-nemotron-3-ultra-nvfp4-checkpoint-with-nvidia-model-optimizer/)

## Implemented source mapping

The first-pass functions above are split at their actual algebraic boundaries:

- `src.data.CoefficientGeometry` is the bitstream-public document framing. It
  contains layouts, packed offsets, and layout coordinates but no coefficient
  values or source parameters.
- `src.data.EncoderCoefficientStream` separates the explored prefix offsets
  from complete public geometry. `src.data.pack_encoder_morton_prefixes`
  applies the configuration-owned value-blind context depth.
- `src.data.prefix_token_schedule` maps caller-owned token counts to monotone
  states inside the explored prefix. `src.data.pack_token_prefixes` forms
  heterogeneous multi-rate decoder work without padding or a same-shape batch
  axis.
- `src.dnn.modules.PackedMortonFourierEmbedding` and
  `PackedSplitEmbedding` implement the admitted encoder-embedding and
  decoder-unembedding address bias.
- `src.dnn.modules.MPSAEEncoder` owns explored-prefix embedding, imported
  packed causal Transformer execution, and RMS-normalized latent readout.
- `src.dnn.modules.MPSAEIntercode` applies a tied 17-factor, four-level
  orthogonal FSQ vocabulary. One public 34-bit categorical ID names one
  Cartesian row; the scalar digits remain private implementation arithmetic.
  The encoder analysis and decoder lookup use the same square orthogonal
  frame, and the hard row retains the exact identity encoder derivative.
- `src.dnn.modules.MPSAEDecoder` owns categorical-row embedding, imported packed
  causal Transformer execution, and the imported packed CSR sparse write.
- `src.dnn.modules.MPSAECodec.decode_ids` is the strict categorical-ID plus
  public-geometry decoder boundary. Its training `forward` has the identical
  hard token-vector forward value and only adds the accepted encoder-gradient
  estimator.
- `src.dnn.modules.coefficient_reconstruction_losses` measures robust
  coefficient error together with per-document mean, RMS, and covariance
  recovery. The trainer does not install a variational objective, commitment
  weighting, EMA state, or corpus calibration.
- `codec/encoder_mpsae.py`, `codec/intercode_mpsae.py`,
  `codec/decoder_mpsae.py`, and `codec/mpsae.py` are stable composition-only
  checkpoint/import names.
"""
