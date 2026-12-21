# Inactive capacity and conditional prediction on live IN01 streams

The [allocation experiment in Engram](https://arxiv.org/html/2601.07372v2#S3.SS1)
suggests looking for an interior minimum. Its numerical optimum is a reference
for the grid. The scale, synthetic source law and conditioning variables differ.
We observed the one-pass development of the addressing paths at 25% before
freezing this comparison. Those runs are separate from the three-epoch panel.

## Comparison defined before the sweep

Run the full grid in [the configuration](../configs/live_engram_allocation.json).
Use final checkpoints on equal exposures. Each seed pairs initial embeddings,
attention weights, output head and training permutations. Each permutation
presents every training episode in each of its three schedules once. Use the
same full 1,025-way cross-entropy over all next IDs, including release lengths
and end. No legal-set supervision, zeroed holes, added fields or memory-specific
loss. No padding or boundary prediction across episodes.

The primary measure is the **ordinary softmax body loss per source tick** on
new rule tables. The guest header and arriving release lengths are given.
Pool the three presentations with equal source exposure. Quote the conditional
legal loss alongside it, plus raw full-stream bits per ID and perplexity.
Report both coarse and detail costs, invalid mass and the support/sign
factorization. Score the independent-word law on the same observations.
Distinguish re-use of a known table, a held-out shape combination, a genuinely
new table and the independent-word control. These are different populations.

For each address family choose the interior grid point with lowest pooled
development body loss, averaged over training seeds. Compare that *fixed*
point on new rules with pure MoE, the smallest positive allocation, and
100% memory. Resample rule families as clusters with all histories and
schedules inside the cluster and pair across models. Show the individual seed
contrasts as well. A lower average alone is insufficient evidence for a
U. Inspect both arms of the curve, signs across seeds and differences against
the lowest positive budget to distinguish a jump at memory insertion from a
capacity effect. Avoid claiming a universal optimizer or extrapolating to
language. Keep the two dense models outside the allocation axis.

## What is fixed

Each block has a 128-wide residual, four attention heads, RoPE, query and
key normalization and a shared SwiGLU. All documents fit the 512-position
causal window. The routed models use normalized top-three sigmoid scores with
an auxiliary-free balancing bias. Each expert has width 32. The two Engram
layers have eight independent 16-wide lookups, key and value projections, the
single shared query-key gate, three RMS scales and four depthwise taps at
stride three. A linear projection of the concatenation adds the per-kind
contributions before the common nonlinearities.

Let h denote residual width, r retrieved width, w expert width, e the expert
count per block, k the active expert count, a the shared width and J the
number of memory layers. In addition to the unchanged common backbone,
the activated count is

    sum_blocks h [3(a + k w) + e] + J [2 r h + 7 h + r].

Each retired expert moves 3hw inactive weights to memory. One row per head
is active and charged separately. Distribute integer remainders over blocks.
The mild changes to shared widths pay for the changing router and for adding
memory. This ensures identical total and active counts. It does not imply
identical execution costs or identical functional capacity. At 100% only
the three active experts remain, all evaluated. The dense references spend
either the same active count or the same total count entirely on dense
transformer layers. Vocabulary and untied output projection are constant
and excluded from all these counts.

## Two causal observations of one stream

S2 and S3 observe the last two and three consumed IDs, with an out-of-alphabet
sentinel at document starts. E2 reads (parent, role) of the next public
question. E3 also reads the most recent consumed ID. M3 reads (parent, prior
ID, last ID). The allocation uses four heads per order. The additive version
uses two of each order per family. The mixed version uses three serial, three
closure and two mixed heads. Hashing and lookup restart at document start,
never at a transport split.

For the live sparse profile the role includes the open pass, column and
remaining suffix capped at 32 alternatives. The detail parent projects the
nearest already disclosed register write in a 32-tick radius, its relative
distance and sign, the applicable presentation bit and any preceding sound
sign in the open tick. The coarse parent contains the running presentation
bit. All these operands are obtained by replaying the ID prefix, including
the possibility that a coarse fact occurs later in source time than the next
fine fact. This additional **access to parser state** is an intervention.
A serial-only decoder would have to compute similar state in its residual
stream. No causal key names an unrevealed next detail.

The source and bit/ID specification are in attn_demo at revision 9722dbcb,
the instrumented guest in closure-bytecode at a5dc2ce. The content digest
for the primary run is 5fe1d4ac945ffd369309642a9c5595ad7a4e33a049a99c044e5aa9f37436385c.

## Prism extension, frozen before training

Use the small performance as a control. The [larger program](../configs/prism_engram_allocation.json)
has sixteen time-varying fields, a separate site digit and a value only on
selected sites with multiple legal alternatives. The recorded observations are
the code edits, post-write register trace, instrument and scene commands and
finite stereo and spatial packet samples. Consumer synthesis produces 1080p60
RGB and 48 kHz stereo. The prediction target is the mixed sparse program
description. Its cost excludes the shared renderer. A predictive likelihood on
this description cannot be interpreted as a likelihood on arbitrary movies.

Keep the comparison rules above and train two epochs on this larger population.
Use a 1,024-position causal window to cover every document. Increase unselected
experts per layer from 30 to 105, and lower the reference shared width from
96 to 71 to keep the same active count. The total-to-active ratio is now
approximately ten. Use 5% as the smallest positive memory fraction for integral
allocations. Every model sees the identical permutation for each seed.
Separate the loss on placement, including explicit closes, from the loss on
values. Do not apply the five-field theoretical entropy to this richer source.
The independent-word arm preserves the score structure and swaps only the
private words that modulate the motif. The source digest is
cec3ddbb36506a06cf0ab4eee561ea486cf2c074ff22f40b6d0e20a18dc48fd4.
