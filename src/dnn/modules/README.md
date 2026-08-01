# DNN architectural source of truth

This package owns the reusable learned algebra for the post-III codec family.
Codec files may compose these modules and give the composition a generation
name. They may not quietly recreate parameters, projections, routing,
coupling equations, or modality-specific feature kernels.

The package does not decide what a coordinate means. The caller supplies an
already ordered field/coefficient sequence. In particular, a codec may supply
its earned coarse-to-fine Morton coefficient order; none of these modules
invent scale labels, image patches, square layouts, or a hidden second
serialization. Vector prefixes preserve the caller's order.

The one admitted specialization is the explicitly named MPSAE boundary:
`PackedMortonFourierEmbedding` represents the local rank and public layout of
an already Morton-serialized coefficient document. It does not perform a
transform, infer support, skip input rows, or reinterpret coefficient content.

The explicitly named logsnrcat pair is an ablation, not an admitted MPSAE
baseline feature. `LogSNRCatPatchAutoencoder` ports the upstream fractional
frequency/amplitude patch code over coefficient-plane patches.
`LogSNRCatMortonCausalAutoencoder` shares the same parameters and data flow but
Morton-orders the center codes and applies causal center attention. Its decoder
returns center states to ordinary plane-patch order for the same 3x3 neighbor
head and amplitude/frequency synthesis maps, so the comparison changes only
center serialization and causality.

## Endorsed runtime vocabulary

Normalization:

- `RMSPostNorm` applies affine RMS normalization along the final vector
  dimension at an explicitly chosen pre- or post-update boundary.
- `CausalSourceRelativeRMSGate` removes an update network's global scale gauge,
  caps every update position in causal source-prefix RMS units, and keeps its
  learned scalar strength inside an explicit near-identity trust region
  without consulting future coefficients. Its denominator is floored by the
  source scale, so a near-zero raw direction is never amplified into an
  ill-conditioned normalized update. Its zero-preserving soft source RMS
  prevents the numerical epsilon from inventing a branch scale for an exactly
  zero coefficient prefix.

Learned support and route geometry:

- `TopKRouting`, `topk_straight_through`, and `LearnedTopKRouter` provide a
  fixed-support hard forward route with a dense straight-through gradient.
- `VariableSupportRouting`, `variable_topk_straight_through`, and
  `LearnedVariableSupportRouter` learn both route identities and a support
  count from zero through a configured ceiling.
- `RouterOutput` and `VariableSupportRouter` are the concise public aliases
  for `VariableSupportRouting` and `LearnedVariableSupportRouter`.

Sparse learned compute:

- `LearnedRoutedSparseAttention` is the actual content-routed sparse
  dot-product attention/indexer. It never creates an `N x N` score matrix;
  fixed route and source capacities make score storage linear in sequence
  length. It is strictly block-causal and exposes no bidirectional mode.
  `SparseAttentionAux` exposes its routing losses and diagnostics.
- `LearnedSparseExpertFFN` executes selected low-rank experts through
  capacity-shaped batched matrix multiplies without materializing token-wise
  expert weights. `SparseFFNAux` exposes routing losses and diagnostics.
- `RoutedSparseSequenceUpdate` composes RMS-preconditioned sparse attention,
  sparse expert compute, completed-residual post-normalization, and one
  bounded source-relative output gate. Hidden post-normalization controls
  routed compute; the source-relative gate separately controls coefficient
  geometry.

Morton prefix streaming:

- `MortonFourierConfig` names the address subspace width, public layout width,
  and radix. `PackedMortonFourierEmbedding` constructs shared Fourier address
  rows over packed document spans without a position table.
- `PackedSplitEmbedding` concatenates those address rows with one shared
  learned projection of a complete coefficient block or categorical
  vocabulary row.
- `EncoderCoefficientStream` is one flat concatenation of independently
  truncated document prefixes. For document \(i\), its row count is
  `min(encoder_context_maximum_blocks,
  ceil(encoder_context_fraction * declared_blocks_i))`; no document axis,
  padding, or common explored length exists.
- `CausalTokenLatentReadout` gathers the public monotone token opportunities,
  projects their causal prefix states, and RMS-normalizes each complete VQ
  vector. `MPSAEEncoder` composes that readout with an imported packed causal
  `TransformerModel`; it defines no attention or FFN internally.
- `MPSAEIntercode` applies a tied square orthogonal FSQ frame directly to those
  normalized vectors. Seventeen four-level scalar factors name one implicit
  34-bit Cartesian row with one public ID. The factor digits are private
  arithmetic, analysis and synthesis share the same frame, and the training
  estimator has the established exact identity derivative.
- `MPSAEDecoder` embeds vocabulary rows, applies an imported packed causal
  `TransformerModel`, then invokes DFT's `SparseCrossWriteLayer`. Tokens select
  sparse Morton-addressed coefficient destinations and scatter-add learned
  deltas; no coefficient-query cross-attention is present.
- `DenseNormalizedCrossWriteLayer` is the route-free acquisition control. It
  evaluates the same learned token/address write over every legal pair in each
  ragged document and averages per destination. It has no router, route logits,
  top-k/top-p selection, DSA indexer, or sparse expert. The corresponding MPSAE
  configuration retains the FSQ and epsilon-support objectives while isolating
  reconstruction acquisition from routed sparsity.
- `MPSAECodec` owns the complete composition. Its training path feeds the
  hard-forward identity-STE row to the decoder, while `decode_ids` performs
  vocabulary lookup from integer IDs and public `CoefficientGeometry` only.
  These two paths have the same forward token vectors and the latter is the
  deployment/evaluation bitstream boundary.
- `pack_token_prefixes` forms arbitrary heterogeneous rate examples by
  concatenating selected token prefixes and streamed targets.
  `coefficient_reconstruction_losses` jointly measures robust coefficient
  error plus per-document mean, RMS, and covariance recovery.
- `MPSAEConfig` owns capacity and the maximum streamed coefficient context.
  `MPSAEFiniteScalarConfig` and `MPSAERoutingConfig` own their respective
  capacities. Source sampling, token-budget sampling, and evaluation policy
  remain outside the network configuration.

Conditioning, vocabulary, and one-token vector quantization:

- `hard_identity_quantization` and `HardIdentityQuantization` preserve the
  successful hard-row VQ estimator: the forward value is the selected row,
  the encoder-vector derivative is exactly identity, and private row slices
  sum to the same estimator without becoming public tokens.
- `IdentityGatedOrthogonalFrames` supplies shared, exactly identity-initialized
  learned coordinate changes without introducing a scale/shear gauge.
- `IntercodeIV`, `IntercodeIVContext`, and `PackedDeltaReadout` are the
  established paired radial map and private-slice readout, moved here
  unchanged from the prior codec source.
- `CodexIIIVocabulary`, `CodexIIITokenizer`, and
  `CodexIIITokenization` are the established zero-inclusive factorized row
  vocabulary and categorical STE, also moved here rather than rewritten.
- `IntercodeVCore` composes those exact operators. `IntercodeVContext`,
  `IntercodeVAux`, and `IntercodeVEncoding` expose their context,
  already-computed routing statistics, and encoding record.
- The compatibility names `FactorizedSparseVocabulary`, `FactorizedSliceReadout`,
  `VariableSupportTokenizer`, and `FactorizedTokenization` alias those
  canonical implementations; they do not name alternate numerical paths.

Vector-rate boundary:

- `TiedCoordinateBasis` generates resolution-independent learned spatial rows,
  retracts their active runtime realization to an orthonormal frame, and uses
  one shared row-orthogonal channel lift for analysis and exact-adjoint
  synthesis. Runtime rectangle coordinates are caller-owned activations;
  parameter shapes never depend on image height, width, or aspect ratio. Its
  ordered QR is evaluated only for the requested token prefix. Coefficient
  scales may retain the historical training EMA or freeze after calibration;
  the frozen mode keeps analysis/synthesis algebra identical while preventing
  near-unused axes from acquiring an unbounded inverse normalization gain.
- `VectorPack` performs only a feature-axis reshape.
- `VectorPrefix` selects the externally requested prefix.
- `PrefixZeroUnpack` restores an omitted suffix with exact zeros.
- `VectorAnalysisOutput` is the prefix-plus-auxiliary-loss record.

Exact reversible geometry:

- `ReversibleModule` is the shared-parameter forward/inverse contract.
- `UpdateOutput` is the canonical updater-plus-scalar-loss record.
- `StreamingHouseholder` represents an arbitrary-width orthogonal operator
  only by its learned reflector directions. `HouseholderTilePlan` makes the
  operand-row, coordinate, and reflector-panel workspace limits explicit.
  Forward, inverse, left-multiply, and right-multiply stream those tiles
  through compact WY products and never construct the dense operator.
  `matrix_tile` and `iter_matrix_tiles` materialize bounded pieces only for
  consumers that genuinely require matrix entries. Adjacent directions made
  by `paired_identity_reflectors` initialize the complete transform at
  algebraic identity while remaining independently learnable.
- `AdditiveCouplingBlock` implements one exact two-update additive coupling.
- `ReversibleCouplingStack` accepts two already-constructed updater modules
  per block and composes their exact inverses in reverse order.
- `ReversibleCouplingOutput` carries values and namespaced scalar auxiliary
  losses.
- `ReversibleVectorAnalysis` applies the reversible map and packs a vector
  prefix. `ReversibleVectorSynthesis` shares that exact transform, zero-fills
  a missing suffix, and applies its algebraic inverse.

`SparseTokenBottleneck` remains a compatibility alias for `IntercodeVCore`;
new codec compositions use the canonical name.

## Algebra and loss contract

For a split vector `(a, b)`, an `AdditiveCouplingBlock` computes
`b' = b + f(a)` and `a' = a + g(b')`. Its inverse subtracts `g` and `f` in
reverse order. Consequently analysis and synthesis are algebraic inverses at
step zero and after every optimizer step. There is no separately initialized
decoder that must learn to approximate an inverse.

Updaters that implement `forward_with_aux` can return `UpdateOutput` or the
conventional `(tensor, auxiliary-record)` pair. Coupling stacks collect scalar
`*_loss` fields and namespace them by block and update side. The stack applies
no hidden coefficients; the training objective owns all loss weighting.

Truncation and quantization can still be lossy. The exact-inverse claim applies
to the continuous reversible coordinate map, so degradation has an explicit
location instead of being mixed with decoder drift.

## Explicit exclusions

This package does not endorse:

- convolution, image patches, pixel shuffles, grids, or square-image logic;
- dense full attention or the old kernel/linear-attention substitutes;
- a fixed wavelet, frequency basis, Morton transform, or codec-specific
  coefficient featurizer hidden inside a generic module;
- separately parameterized encoder/decoder transforms where an exact shared
  inverse is available;
- direct parameter construction or coupling algebra inside codec generation
  wrappers.

## Enforcement

`APPROVED_RUNTIME_EXPORTS` is the executable allowlist and must be kept in sync
with the public package exports during review. `assert_composition_only`
parses a source file with Python's AST: it requires public-boundary imports,
rejects unapproved constructors and architectural kernels, and rejects direct
tensor/scalar algebra in thin codec wrappers.

`assert_composition_only_codec_tree` enforces the standing targets
`encoder_iv.py`, `intercode_v.py`, and `decoder_iv.py` as soon as they exist.
New endorsed runtime primitives require a generic definition, documentation
here, and an explicit allowlist update. Repository tests are prohibited unless
the one-test citation process in `AGENTS.md` and `TEST_AUTHORIZATIONS.md` has
been satisfied.
