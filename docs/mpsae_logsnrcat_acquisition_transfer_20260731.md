# MPSAE reconstruction-acquisition transfer

The source-equivalent LogSNRCat coefficient ports established that finite-step
input-conditioned reconstruction depends on the complete optimization contract,
not merely the presence of an image-shaped decoder. This MPSAE control transfers
only the parts of that contract which do not encode LogSNRCat's patchifier.

## Preserved MPSAE algebra

The encoder still consumes ragged coefficient documents in causal Morton order.
Its RMS-normalized latent rows cross the same tied 17-factor, four-level
orthogonal FSQ boundary. One public categorical ID names one complete Cartesian
row. The decoder still receives only the four-token public frame header and
categorical content IDs, applies causal self-attention, and emits Morton-ordered
coefficient blocks. Encoder and decoder epsilon-conditioned support heads remain
active, including both target NLLs and the stopped-teacher information-projection
loss.

## Decoder acquisition path

The decoder serializes the four frame rows, categorical content rows, and
Morton-addressed coefficient-query rows into one causal self-attention
document. Each causal content state is factorized against every shared Morton
address basis row to emit one complete prefix reconstruction.
There is no cross-attention unit, token-to-coefficient writer, routed output
support, scatter-add network, or dense Cartesian token/destination interaction.
The only sparsity mechanisms are those configured inside the ordinary
Transformer attention and FFN layers.

## Transferred training contract

Training applies cumulative signed-coefficient MSE at every configured token
prefix while retaining the epsilon-support auxiliary. AdamW follows the
demonstrated source-scale cosine OneCycle clock: maximum learning rate `3e-4`,
100 warmup updates in a 1,000-update schedule, initial divisor 10, and final
divisor 25. The clock advances in optimizer updates rather than a remote
example-count target that a ten-minute run cannot approach.

The first control emits 128 content tokens and scores every nested integer
prefix from 1 through 128 under the unchanged complete-budget frame. The
7/17/27/64/128-token points remain named reporting slices of that complete loss
curve. This bounds the deliberately dense acquisition calculation; it is not a
claimed final bitrate ceiling. The strict checkpoint
evaluator reports exact-black recovery, paired-versus-mismatched conditioning,
joint colour-collapse margin, histogram transport, spatial and chroma
covariance, and SDF/SVG transport alongside the coefficient objectives.

## Acceptance order

1. Training and evaluation decode only from categorical IDs and public headers.
2. Additional tokens do not increase output energy merely by increasing the
   number of writes.
3. Reconstruction crosses the strict joint collapse gate: it improves over
   exact black and matches its own input better than a different target.
4. Input chroma peaks move toward the corresponding reconstruction histogram,
   and spatial covariance becomes positive.
5. Only after these hold may learned sparse attention, sparse FFNs, or sparse
   coefficient writes return as isolated ablations.
