# Positional mechanisms: the prohibition and its replacements

## The prohibition

Additive positional components in any stream a codebook quantizes are
FORBIDDEN by construction. Quantization does not commute with additive
superposition: Q(content + address) - address != Q(content). A codebook
over such a stream must tile the PRODUCT space contents x addresses;
with packed variable-rank addresses the cardinality is unreachable, so the
quantizer
rounds the address component as noise and the scatter-by-address
unembedding writes content to wrong nodes. This destroys the repo's
foundational factorization (address independent of content; truncation
composes; subspans self-describing) exactly at the codebook boundary --
including the roadmap case of a GPT-class model whose emitted image
embeddings are themselves tokenized.

## Where the violation currently lives

- Encoder brick rows: radix address vectors added into the residual
  stream (the stream a future embedding-tokenizer quantizes).
- Document pooling: position features pooled into the latent that the
  document FSQ codebook quantizes TODAY. Live violation, not
  hypothetical.

Legitimate exception: pointwise query heads. The field decode asking
"tau at address n, epsilon e?" takes (n, e) as function inputs -- the
conditioning query operand pattern. Query paths may consume addresses
as data; value/residual/pooled streams may not.

## The side-channel is also a compression lie

"No context positions consumed" is the tell, not the feature: the
additive channel densely materializes metadata onto EVERY brick row --
paid in per-row bandwidth, invisible to token accounting, unquantizable
-- precisely to avoid implementing the real object: a compressed
(FSQ/RVQ) metadata-embedding header, fully tokenized and expressed
entirely in context, where the causal prefix already consumes headers
and the cost is counted honestly as tokens. The strict decomposition:
relative geometry -> algebra only (rotary/mask structure, zero data);
metadata content -> compressed tokenized header in context; dense
per-row side channels -> none, anywhere, ever.

## Replacements (established, algebraic, parameter-free where possible)

1. Rotary position on Q/K only: R(m)^T R(n) = R(n-m); relative address
   geometry lives in the attention inner product; the residual stream
   stays pure content. The source reduction has already linearized temporal
   precedence, refinement stage, root ordinal, and generalized-Morton prefix
   into the literal sequence ordinal. Ordinary sequence RoPE therefore acts
   on that causal linear extension; it does not deinterleave a presumed
   `(x, y)` pair or select an axis-specific model path. Zero parameters.
2. Relative attention-logit biases (T5/ALiBi family) where only
   locality/decay is needed.
3. Structural geometry already present: the linear-storage causal band
   is built from `(document, refinement stage, generalized Morton prefix)`.
   Stage-major ordering makes every parent causal to its descendants, and a
   rejected prefix removes its descendant intervals from later frontiers.
4. Address-as-operand for pointwise heads only (the bilinear field
   decode is the existing correct instance).

## Migration

Strip additive address vectors from encoder rows and document pooling; retain
ordinary RoPE on the already-lowered causal sequence ordinal and
address-as-operand in pointwise query paths. No audio-only, image-only, or
two-dimensional positional branch is admitted.
