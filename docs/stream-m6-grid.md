# A 4,096-wide causal decoder on twelve M6s

The [experiment](../configs/pal_m6_4096.json) combines the
[model](../configs/stream_m6_4096.json), [tensor grid](../configs/stream_m6_grid.json)
and [PAL source](../configs/pal_av_source.json). The model has 1,101,111,296
parameters, including 8,396,800 input and output parameters and 6,291,456 Engram
table parameters. This is the measured operating point for a first training run.
Width is constrained by the local matrix products. Four layers are an
experimental depth choice. Kernel utilization alone gives no lower bound on
depth or universal minimum parameter count.

## Which dimension has to be large?

For a product `[M,K] [K,N]` a cold, single-read lower bound on traffic is
`a MK + b KN + c MN` bytes for operand widths `a,b,c` in bytes. Arithmetic
intensity is at most `2 M K N / (a MK + b KN + c MN)` under that model. As
`M` increases its limit is `2 K N / (a K + c N)`. A thin output dimension
can cap reuse regardless of the number of available documents. Real traffic
also depends on caching, block scales, packing and requantization.

There are three disjoint groups of four feature ranks. Each group processes
4,096 real next-ID positions per cover. Gate and up see local
`[4096,4096] [4096,4096]` products because their global width is 16,384.
The down product has the same local dimensions. Four ranks sum partial
outputs. All three sequence partitions contribute to one loss and update.
The gradient reduction and parameter distribution run on the four columns
of the same grid. Each column shards FP32 Adam state across three ranks.
A local bandwidth sum would double-count traffic if treated as shared RAM
accessible at that bandwidth from any one rank.

The model uses 32 heads of width 128 with RoPE and a 4,096-position causal
window. The first two blocks each have twelve 64-wide Engram heads, three
copies each of S2, S3, E2 and E3 with separate salts. Their logical
concatenation gives additive contributions to the projected key and value.
Each projection has one shared similarity gate. The contextual operands are
the already committed parent, role and current ID. This run has a shared
SwiGLU and zero routed experts. It measures one point outside any
[MoE allocation sweep](live_engram_protocol.md).

## Where a scale may look

For a token `t`, `X[t,:]`, output cotangent `G[t,:]` and row-oriented
weight `W[o,:]`, a block scale reads adjacent features of exactly one row.
All learned parameters and gains are frozen until the optimizer boundary.
The [linear module](../src/dnn/modules/microscaled_linear.py) uses the
following order. Here `Q` includes the numerical value of the block scale.

```text
X4 = Q16_NVFP4(X)                  W4 = Q16_NVFP4(W)
Y  = (X4 @ W4.T) * gain            gain[o] = 1 / length(W4[o,:])
H  = Q32_MXFP8(G * gain)
dX = H   @ Q32_MXFP8(W4)
dW = H.T @ Q32_MXFP8(X4)
```

All three products use row-local scales. No tensor-wide activation peak
is supplied. For the two adjoints, stochastic rounding re-encodes the
actual forward operands. The left operand is rounded to MXFP8, decoded
into BF16, then transposed where needed. The right operand stays packed
along features with `transpose=False`. Quantizing `X.T` or `G.T` would
choose a scale from 32 different token positions. Even a suffix with
zero loss could then change the contribution from an earlier row. This
is a deliberate variation on the [Thinking Machines training recipe](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/).
The counters are useful product rates for MLX on this fleet. They say
nothing about which internal multiply instructions run on the silicon.

The [weight geometry](../src/dnn/modules/stream_sphere.py) projects each
logical FP32 direction to unit Euclidean length before the first batch and
after each update. Rows of the attention output, Engram projection and FFN
down matrix span four feature ranks. Sum their squared norms before taking
a reciprocal square root. Depthwise temporal filters normalize over their
four taps. The scalar gain per RMSNorm coordinate stays learnable. Fixed
Engram read and tap gains are 0.16 and 0.04. Vectors stored in BF16 have
roundoff. For the NVFP4 maps, recompute one detached output gain from each
rounded weight row at each new weight version, including reload. The
optimizer uses a straight-through derivative with that gain held fixed.

This takes the weight constraint from [nGPT](https://arxiv.org/html/2410.01131v1)
and the output-filter convention from [EDM2](https://github.com/NVlabs/edm2/blob/main/training/networks_edm2.py).
It keeps the residual stream, RMSNorm and attention architecture of this
decoder. There is no batch gradient clipping or weight decay. Whole-grid
gradient norms are diagnostics. Adam updates weights and moments only
after both covers have contributed. A later supervised loss can send
gradients through earlier keys and values. A loss supported on a prefix
has no path through later activations.

[Streaming attention](../src/dnn/modules/packed_attention.py) computes the
softmax online over each visible interval. Its reverse traverses those same
edges in both directions using the saved row normalizer. No square mask
or score matrix is allocated. Repeated input IDs and hash collisions have
one [ordered table reduction](../src/dnn/modules/ordered_lookup.py) in
original occurrence order. Changing a later document cannot reorder the
earlier additions.
