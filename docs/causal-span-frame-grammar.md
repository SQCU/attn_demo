# Causal span-frame grammar for multi-modal coefficient documents

One serialization grammar covers still images, audio, video, and their
mixtures, using only the established primitives: metadata token spans
prefixed before the data spans they describe, separate embedding and
unembedding tables for spans with qualitatively different statistics, and
no interleaving.  The transformer is a plain causal single-stream model;
bidirectional mixing exists only inside parse and export blocks.

> "we don't want for bidirectional mixing to happen anywhere inside of
> our embeddings, our transformers, anything ... this can only be allowed
> in preprocessing and decoding, and even then under the very reasonable
> 'block-causal spans of no more than ~500ms local recurrence in whatever
> handles inputs and outputs'"
>
> — User, 2026-08-20

The 500ms bound is therefore the root-cell cap of every temporal
refinement structure: audio analysis spans and video temporal blocks may
mix samples internally, never across blocks, and worst-case parse and
export latency equals one root span.

## The span-frame

The atomic unit is one contiguous frame of tokens:

```text
span-frame = [span header] [field/route program] [data rows]
```

- **Span header**: integer metadata tokens: modality kind, geometry words
  (extent, depth, sample rate), presentation-time words (PTS, signed
  gaps), temporal-cell identity for video cells.  Serialized words follow
  the existing geometry-header accounting.
- **Field/route program**: the epsilon/ZTC RVQ program, epsilon word, and
  RNG words for this span's coefficient document.  It deterministically
  elaborates the sparse addresses of the data rows that follow, so the
  decoder needs no other guidance.
- **Data rows**: retained coefficient bricks, contiguous, coarse-to-fine
  Morton order.  Row count is data-conditional and ragged.

A span-frame is never interleaved with another.  What a contiguous data
span means spatially and temporally is carried by its preceding metadata;
the model's use of that correspondence is learned positional inference and
is unsupervised.  Because the addresses are deterministically decodable
from the in-channel prefix, surfacing them as explicit position operands
is a reparameterization of transmitted information, not a side channel;
whether data rows receive explicit position operands is an ablation axis,
not a grammar requirement.

## Document ordering

A document is an ordered sequence of span-frames, sorted lexicographically
by

```text
(presentation-time block, modality ordinal, temporal scale coarse-first)
```

with spatial coarse-to-fine order inside each span-frame's data rows.
The modality ordinal is a declared stable constant (FORCED arbitrary
order), so identical content always serializes identically.  Documents
are ragged-concatenated into packs under the existing rules; no
same-shape stacking, bucketing, or padding.

## Instances

- **Still image**: one span-frame.
- **Audio**: one span-frame per root span (2^k samples, span <= 500ms),
  in PTS order.  Wavelet-packet refinement inside a span is an antichain
  of the packet tree selected by the same route machinery.
- **Video**: frames grouped into temporal blocks of <= 500ms.  Each block
  is a binary temporal tree over its frames; each temporal cell emits one
  span-frame (one temporal-approximation cell, then temporal-detail cells
  coarse-first).  A held span yields detail span-frames whose route says
  nothing follows: holds cost metadata only.
- **Thumbnail with audio behind it**: the image span-frame at its PTS,
  then audio span-frames in PTS order.  Audio rows attend the image
  prefix causally; no fusion module exists.

## Embedding and unembedding table classes

Spans with qualitatively different statistics get their own tables, per
the spectral-image-tokenizer precedent of separate zeroth-scale and
detail-scale matrices:

1. integer metadata and route tokens: vocabulary embeddings;
2. spatial approximation rows: one projection pair;
3. spatial detail rows: one shared projection pair;
4. temporal-detail (increment) rows: one projection pair, because signed
   increment statistics differ from still-detail statistics;
5. audio approximation and detail rows: one pair each per stalk width.

Adding a modality adds signature-table rows and projections only; the
backbone, field estimator, sampler, and losses are unchanged.

## Three seconds of checkerboard, canonically

At 24 fps, 72 frames, 256 square, the spinner serializes as 9 temporal
blocks of 8 frames (333ms each).  Each block emits 8 span-frames: one
temporal approximation and 7 temporal details (4 + 2 + 1, coarse-first).
Using the identity temporal gauge and the mid-anchor measurements of
`docs/spinner-ztc-probe-receipt-20260820.md` (~3.9k rows per still-like
document, ~5.8k per increment document), one block costs on the order of
4 x 10^4 data rows and the clip on the order of 4 x 10^5, plus route and
header tokens.

That is the honest dumb cost.  The spinner's six-number generative
program is deliberately not recovered by the parse: the gauged-carrier
probe showed hand canonicalization loses, and the grammar assigns no
task knowledge to preparation.  The clip's compactness must be realized
as low cross-entropy of this token stream under the trained prior --
inter-block route and coefficient tokens are nearly determined by
earlier blocks -- and later as short learned residual tokenizations of
the same stream.  Parse stays honest; compression lives in the model.

## Decoder contract

The decoder consumes the identical grammar with no guidance beyond it:
per span-frame, the header and route program deterministically elaborate
the output address carrier; the decoder emits coefficient values on those
addresses through the matching unembedding table; terminal export applies
the inverse transforms per block (inverse temporal lifting, inverse
spatial and audio trees) with block-causal buffering bounded by one root
span.  Bidirectional work exists only inside that export block.

## Required data-preparation modules

1. a span-frame composer generalizing the current prefix packer to the
   (PTS block, modality, temporal scale) ordering;
2. an audio blocked-tree producer wrapping the existing chirp-gauged
   lifting module with 500ms root spans and document emission;
3. a video temporal-block producer forming binary temporal trees over
   per-frame coefficient documents (identity gauge as the baseline);
4. pack assembly routing span kinds to their embedding-table classes; and
5. per-modality terminal export inverses.

All five are source or export side.  None touches the model graph.
