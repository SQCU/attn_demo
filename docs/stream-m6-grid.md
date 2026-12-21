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
Each rank has its own unified memory. Aggregate memory bandwidth measures
concurrent local transfers. Cross-rank reads still pay for Thunderbolt traffic.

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
after each [Adam update](../src/dnn/modules/stream_adam.py). This includes
each input embedding, output classifier row, Engram lookup row and matrix
output row. Rows of the attention output, Engram projection and FFN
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

For one unit row `w` and a bias-corrected Adam direction `d`, the update
is `u = w − ηd` followed by `w' = u / ||u||₂`. To first order,
`w' − w = −η(d − w〈w,d〉) + O(η²)`. Projection cancels radial motion
to first order and preserves tangential motion. It places no hard cap on
the gradient or the angular step. This is why learning-rate calibration
still matters. For a row split across ranks `r` the denominator is
`sqrt(Σᵣ〈uᵣ,uᵣ〉)`. Projecting the four pieces independently would give
the assembled row length two.

Across initialization and all 24 updates, the largest absolute error in
the FP32 row lengths was 4.17e−7. Storage rounding took this to 9.14e−4.
For the shared feed-forward weights the largest error after NVFP4
quantization alone was 0.01785. The computed row length times its
weight-only correction differed from one by at most 5.96e−8. This last
number measures the scale calculation. The rounded components and the
matrix product still have numerical error. All 24 recorded gradient
multipliers were exactly one.

[Streaming attention](../src/dnn/modules/packed_attention.py) computes the
softmax online over each visible interval. Its reverse traverses those same
edges in both directions using the saved row normalizer. No square mask
or score matrix is allocated. Repeated input IDs and hash collisions have
one [ordered table reduction](../src/dnn/modules/ordered_lookup.py) in
original occurrence order. Changing a later document cannot reorder the
earlier additions.

## What was actually measured

[Open the offline token inspector](../figures/training_evidence/enclosures_20261221/inspect.html)
or [view its WebKit rendering](../figures/training_evidence/enclosures_20261221/inspector.png).
The inspector uses the [saved sampler traces](../figures/training_evidence/enclosures_20261221/trace24).
It needs no server. The six starts are immediately before program bytes,
runtime bytes, text, audio, image and motion. Select a column to see a
decoded integer, a coordinate or a support digit. The slider is an actual
byte cut. The faded bars are an offline reference. At a
[partial cut](../figures/training_evidence/enclosures_20261221/mobile.png)
the reader exposes only arrived bits and the remaining legal IDs.

![Training, speed, weight norms and prefix behavior](../figures/training_evidence/enclosures_20261221/grid.png)

### Inputs and loss

The [source receipt](../figures/training_evidence/enclosures_20261221/pal/presentation.json)
records 48 original PAL programs and 235 full 320 × 200 display fields.
The 6510, VIC-II and SID cycle engines are pinned in the
[build recipe](../src/data/live_guest/Makefile) to a specific revision of
[chips](https://github.com/floooh/chips/tree/7ef8776f637a6424ac615da64de6b968b06de791).
The clock is 985,248 Hz, with 19,656 cycles per captured display interval
and 819 mono samples at 41,052 Hz. The sampled intervals have 3–7 display
updates after 12–113 warmup ticks. Program, snapshot, text, audio chirplet,
image wavelet and motion chirplet entries share the same sparse rank grammar.
The joint view has
41,522,228 next-ID targets in 35,089,169 wire bytes. Its appearance and
motion coefficients can use a complete released interval. This defines
causality with respect to the coded sequence. It does not imply that the
original signal was processed one frame at a time.

The split reserves episodes 7, 15, 23, 31, 39 and 47. Training draws among
the other 42 with replacement. Each cover has 320 independent source draws
with random lengths summing to 12,288. Each sequence partition draws local
cut points without replacement in its 4,096 slots. That gives a mean of
38.4 targets per window. The configurable anchor mixture deliberately gives
short sections exposure. These are sampled windows, not a uniform per-byte
estimate over whole performances. Every window resets its serial history.
The decoder inherits the source-authored parent and role at the start of
each window. No target, value flag, region or legal interval enters the
neural input. Acquisition uses bounded binary range reads.

The [training receipt](../figures/training_evidence/enclosures_20261221/unit24/train-0.json)
covers 24 optimizer updates. Two covers give 640 sampled windows and 24,576
targets per update. The full 1,025-way softmax on a fixed held-out mix went
from 10.743 to 4.044 bits/ID, or 16.50 final perplexity. The same final
logits renormalized over the legal interval cost 3.264 bits/ID. The
training objective uses the full vocabulary. Metadata, including layout
and support, cost 2.988 bits/ID over 12,710 observations. Value IDs cost
5.175 bits/ID over 11,866 observations. These are predictive costs. They
are distinct from the physical length of the serialized message.

The longer-context sample went from 10.358 to 3.487 bits/ID. It has
a different mix of regions, so the difference between the two sets
does not isolate the benefit of context. These six programs were used for
calibration as well as reporting. The short run shows learning. It cannot
establish generalization to other renderers or the optimal division
between experts and lookup memory.

### What changes when a suffix changes?

[Reload the four feature shards](../src/dnn/stream_execution.py) and run
[the prefix measurement](../src/dnn/stream_prefix.py). The first cover
keeps 2,051 targets of one long stream, varies later legal P2 values
and recomputes the inherited bindings. The cut crosses a prospective
32-token quantization group. The second cover keeps a prefix of complete
windows, replacing later windows with other episodes of the same extent.
Hold the loss coefficient, weights, topology and rounding keys fixed.
Set the loss cotangent to zero outside the selected prefix.

Across all twelve ranks, 7,812 changed input IDs produced a maximum suffix
logit change of 9.5625. The maximum differences in 12,616,725 distinct
prefix logits, residual streams, residual adjoints and all five parameter
gradient groups were zero. The parameter comparison is made before the
cross-sequence sum. The suffix adjoints were zero. An identical-input
repeat also appears in the [rank receipts](../figures/training_evidence/enclosures_20261221/replay24).
This is empirical evidence for the chosen cuts. Changing the set of scored
targets normally changes the optimizer update.

The [conditional sampler](../src/dnn/stream_generation.py) drew 48 IDs
from each of six prefixes. It uses at most the latest 4,096 neural inputs
for prefill and preserves the reader's inherited state. It sampled within
the legal interval, reporting raw and conditional surprise separately.
All 288 IDs replayed with identical bindings and wire data. There were
198 cuts inside digits with zero disagreements. None of the sampled
program bytes were executed. The display fields and PCM above came from
the original programs.

### Timing boundaries

The [calibration](../figures/training_evidence/enclosures_20261221/matrix/roof-0.json)
measured 102.51 aggregate TFLOP/s for 4,096³ NVFP4 and 1.27 for
16,384 × 96 × 32. The [deployed run](../figures/training_evidence/enclosures_20261221/deployment24/profile-0.json)
uses the trained weights and includes the per-output gain. It uses two
warmups and the median of five synchronized repetitions, taking the
slowest participant each time. Product counts use two FLOPs per FMA.
The three local projections and SwiGLU use 82.68 aggregate TFLOP/s at
4,096 rows per rank. The isolated FFN with its feature sum uses 44.05.
Two serialized covers took 212.39 ms. Queueing the second during the
first reduction took 188.55 ms, or 52.48 useful TFLOP/s. This is about
51% of the calibration product rate. That ratio is specific to the paired
FFN workload.

The entire model used 23.07 TFLOP/s for one long span per partition and
24.47 for four unequal spans per partition. The training estimate counts
three times the useful forward products over the wall time of the actual
updates. It excludes recompute from the numerator and includes its latency,
the input reads, communication, weight projection and optimizer I/O. It
excludes the separate held-out passes and final publication. The 589,824
targets took 311.74 seconds of updates, or 1,892 IDs/s and 12.39 useful
TFLOP/s. The complete run took 348 seconds. Peak MLX allocation across
ranks was 2,920,018,922 bytes, separate from CPU network scratch and
process overhead. The configured MLX memory limit is advisory.
[Summary and exact norms](../figures/training_evidence/enclosures_20261221/summary.json)
include the effect of quantization before and after gain correction.

The [early learning-rate calibration](../figures/training_evidence/enclosures_20261221/learn2/train-0.json)
was unstable. The final model uses 1.2e-5 for backbone parameters and
3.6e-5 for lookup rows, three warmup updates and a cosine tail ending at
30% of the peak. Earlier directories preserve the intermediate timing,
rounding and attention measurements. In particular, `prefix2` contains
nonfinite long-span adjoints, `prefix3` uses the bounded kernel and
`replay24` records the trained checkpoint replay with ordered table sums.

## Reproducing the measurements

The 21 December 2026 decision closes the scaling investigation. Use the
archived `replay24` receipts when rebuilding the original plot. Omit that
phase from new work.

Use the same committed `attn_demo` revision and a separate local `JOB`
directory on each Mac. This run used the Apple command line tools, Python
3.12.14 and Torch 2.15.0. Stage MLX and mlx-metal 0.32.5 and nanobind 3.1.0
(including their headers) in `$JOB/vendor`. The report also uses Pillow
12.3.0. The PAL build fetches the four pinned headers if absent. They can
also be staged in `$JOB/vendor/chips-7ef8776f637a6424ac615da64de6b968b06de791`.

The PAL entry points are `tools/run_stream_grid.py` and the offline
`inspect.html`. The older PC01 allocation and prediction clients refer
to their historical model interface at revision `74615360`.

Use zero-based ranks 0 through 11 in the order `m6v1` through `m6v12`.
Put the same link file in `$JOB/transfer/links` on every machine. Each
of the 18 direct Thunderbolt links has one line per direction, with
space-separated `rank peer localIPv6%interface remoteIPv6%interface`.
Scope both addresses using the sender's interface. Refresh the addresses
after cabling changes. The recorded link file lives under
`project_outputs/enclosures_20261221/links` on the controller. Ports
49632 and 49641–49643 carry the replica and tensor traffic. A local range
server listens on loopback port 49893 during each model phase.

Run each line of the [rank launcher](../tools/pal_grid_rank.sh) on all
twelve ranks concurrently. Finish a phase everywhere before starting
the next. Use a fresh job directory to repeat training without replacing
the existing files. These commands assume `rank` is already set on each
host and the current directory is the checkout root.

```sh
export JOB="$HOME/attn-m6-reproduction" PY="$HOME/.venv-mesh-uv/bin/python"
export PYTHONPATH="$JOB/vendor:$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
sh tools/pal_grid_rank.sh "$rank" capture pal
sh tools/pal_grid_rank.sh "$rank" replicate pal
sh tools/pal_grid_rank.sh "$rank" train unit24
sh tools/pal_grid_rank.sh "$rank" profile deployment24 --checkpoint "$JOB/results/unit24"
sh tools/pal_grid_rank.sh "$rank" draw trace24 --checkpoint "$JOB/results/unit24"
```

`capture` writes a binary part and a provenance receipt per rank. `replicate`
assembles the shared immutable data under `$JOB/immutable/pal`. The
[repeat capture](../figures/training_evidence/enclosures_20261221/recapture/presentation.json)
has the same descriptor digest as the training source. A second
[draw through the launcher](../figures/training_evidence/enclosures_20261221/from_cli)
produced identical sample records on all twelve ranks.

The sequence-zero ranks 0, 9, 10 and 4 own `feature-0.safetensors` through
`feature-3.safetensors` in that order. They distribute the corresponding
weights to the other two sequence partitions at reload. Each file is
575,030,072 bytes. The controller holds all four under
`project_outputs/enclosures_20261221/unit24` with `SHA256SUMS`. To reuse
them, place each shard on its owner under `$JOB/results/unit24` and skip
`train`. The saved files contain inference weights. The sharded FP32 masters
and Adam moments in `optimizer/` are transient working files. Training
starts from initialization. Omitting `--checkpoint` for `profile` measures
the freshly initialized model.

Collect the twelve rank receipts from each of `unit24`, `deployment24`
and `trace24` plus the archived `replay24` under the respective subdirectories of `$r`
on a reporting Mac. Keep `grid.png` alongside `inspect.html`. The last
command selects motion and stops after 15 bytes.

```sh
r="$JOB/results"
"$PY" tools/report_stream_grid.py "$r/unit24" "$r/deployment24" "$r/replay24" "$r/trace24" "$r"
swiftc tools/render_stream_inspector.swift -o "$JOB/render"
"$JOB/render" "$r/inspect.html" "$r/inspector.png" 1240 1015
"$JOB/render" "$r/inspect.html" "$r/mobile.png" 412 1455 M4 15
```
