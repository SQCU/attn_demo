r"""
The first-pass MPSAE uses brutalist causal streaming compression. Its
`encoder_context_fraction` selects a value-blind fraction of each document and
`encoder_context_maximum_blocks` bounds the streamed coefficient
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

10. **[Unembedding method] Shared Morton-address basis**

    Form one learned basis coordinate for every legal coefficient address:

    \[
    b_j=B(r_j,L)\in\mathbb{R}^{R}.
    \]

    The same map is shared across positions, documents, shapes, and rates.
    \(R\) is configured model capacity. There is no per-position table,
    selected support, image-derived mask, or coefficient-query Transformer
    sequence.

11. **[Unembedding method] Per-state coefficient unembedding**

    Every causal decoder state produces coefficients in that shared basis:

    \[
    A_t=A(g_t)\in\mathbb{R}^{R\times D},
    \qquad
    x'_{t,j}=\sum_h A_{t,h,:}b_{j,h}.
    \]

    Consequently token position \(t\) directly emits the complete streamed
    coefficient reconstruction available from \(a_{\le t}\). The algebra is
    one factorized linear output head evaluated for all sequence positions,
    not attention, cross-attention, a routed writer, or a repeated decoder
    call. A terminal exporter interprets the unstreamed suffix of the declared
    field as exact zero.

12. **[Loss function] Multi-rate prefix reconstruction**

    `reconstruction_loss(target_coefficients, decoded_prefixes)`

    Sample token budgets during training and reconstruct the entire streamed target coefficient document from each selected token prefix. Every streamed target block participates, including zero-valued blocks; no loss is assigned to coefficients the encoder was not given.

    This teaches early tokens to spend their limited bandwidth on the most consequential recoverable structure without assigning them handwritten coarse/fine or skip semantics. The routing receives its supervision through end-to-end reconstruction—not target-derived support labels.

13. **[Loss function] Deferred routed sparsity**

    The first reconstruction gate contains no output router or sparsity loss.
    Learned top-k/top-p output support remains a later ablation after the dense
    causal output head demonstrates non-regression.

14. **[Loss function] Token rate**

    Initially, token rate can be controlled by sampling explicit budgets \(B\). Once variable-rate coding is introduced, an entropy model prices the actual token IDs:

    \[
    R(a)=-\sum_t\log p(a_t\mid a_{<t},L).
    \]

    This remains separate from input sparsity. There is no KL-to-Gaussian objective, variational sampling, EMA codebook machinery, or collapse-recovery routine in the minimum design.

The encoder truncation is a value-blind rate/configuration choice rather than a
learned support decision. Within the explored prefix it reads every block.

## Decoder execution contract

Each decoder document is one causal sequence:

\[
[\text{four frame tokens},\ \text{categorical content tokens}].
\]

The decoder backbone runs this sequence exactly once. Every causal content
state \(g_t\) is then passed through the same factorized coefficient
unembedding. For each Morton/layout address representation \(r_j\):

\[
x'_{t,j}=\sum_h A(g_t)_{h,:}B(r_j)_h.
\]

Thus a document with \(K\) content tokens exposes \(K\) complete causal
reconstructions without replaying headers, token prefixes, Transformer blocks,
or coefficient-query sequences. The factorization is an ordinary shared
output head over every decoder sequence position. It performs no top-k/top-p
selection, transmits no routing metadata, and is not cross-attention.

DFT owns the causal Transformer blocks and DCA owns their configured attention
kernels. DSA candidate selection, when configured inside those blocks, is an
attention implementation and teacher-distillation mechanism; it does not
inject an alternate coefficient-output graph. Sparse MoE likewise changes only
the Transformer FFN execution. The codec defines no additional neural network
between the decoder residual stream and its linear coefficient unembedding.

For arbitrary shapes, unrelated documents are concatenated into packed causal
streams. Offsets and attention-mask geometry identify their spans; no common
coefficient extent or materialized document-by-token matrix exists. Address
features remain functions of local Morton ordinal and public layout \(L\); no
per-resolution table or per-position parameter is introduced.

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
- `src.data.prepare_encoder_input` preserves the coefficient sequence axis
  exactly. One Morton coefficient-block row produces one encoder state, one
  quantized content token, one decoder state, and one reconstructed block at
  the same local ordinal. A caller may choose a leading Morton prefix, but no
  codec-internal schedule resamples thousands of coefficient positions into
  an unrelated fixed number of token positions.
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
- `src.dnn.modules.MPSAEDecoder` owns categorical-row embedding, one imported
  packed causal Transformer execution over the framed tokens, and one shared
  affine block unembedding. It emits exactly one coefficient block from every
  content state at that state's Morton ordinal; it contains no Cartesian
  token-by-destination expansion or independently configured readout schedule.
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

## The missing VBR serialization layer

The position-preserving path above is the semantic control codec, not yet a
compressed variable-rate representation. VBR must not be manufactured by
changing what its sequence positions mean. It requires a public event grammar
whose encoder and decoder share the same deterministic Morton-tree cursor.

After the four-token layout header, the cursor begins at the coarse root of
the coefficient tree. At each visited interior node, a public support event
names the ordered liveness mask of its four Morton successors at the selected
epsilon or rate. Mask zero is an explicit skip-subtree event. Live successors
enter the canonical traversal frontier; a live leaf is followed by its FSQ
coefficient-value token. Omitted leaves are reconstructed as exact zero. The
decoder consumes the same events with the same cursor, so the current leaf's
Morton address is implicit in parser state and never requires a dense writer,
cross-attention, or a token-by-destination materialization.

The epsilon-conditional support model supplies

\[
P(m_i\mid m_{<i},\epsilon,\mathrm{header}),
\qquad m_i\in\{0,\ldots,15\},
\]

for entropy coding and learned branch prioritization. Its existing auxiliary
likelihood is useful, but without the cursor, frontier, support-event
vocabulary, and entropy-coded serializer it does not remove a single content
token. Those four objects are therefore the missing data structure and
algorithmic relationship. A document with 2,300 possible leaves and about 12
live energetic leaves should pay for the branch masks along those live paths
plus 12 value payloads, not for 2,300 value tokens. Lower epsilon opens more
branches, so longer streams are progressive refinements of the same tree and
every completed event prefix has stable semantics.
"""
