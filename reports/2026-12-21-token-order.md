# What survives a local coefficient edit?

This report covers the earlier release order. Use `f5266903` to read its
untagged tapes and [joint refinement](2026-12-21-canonical-frontiers.md)
for the current order, time support and key measurements.

[Interactive measurements](../cmux-assets/main/closure-atlas/order/index.html) ·
[Ten source scenes](2026-12-21-closure-atlas.md) ·
[Original question about truncation](../docs/metadata-access-SPEC.md#q1--what-should-truncation-remove)

**The atlas imposed simulated live availability on a source already held in
full. Its image and motion stages refine the spatial support only.** Every
temporal bin is eligible at the first spatial location. A reader can restore
each available group exactly. An early cut of the saved movie cannot supply
a coarse pass over the entire duration.

## The earlier contract

* [Q1 and Q12](../docs/metadata-access-SPEC.md#q12--availability-and-levels-of-detail-in-bytecode)
  distinguish the material known when committing a prefix from the time
  depicted by that material. The [worked AV example](../docs/metadata-live-demonstration.md#L427)
  describes one outstanding buffer, a few long arrivals or many short ones.
  The lengths 3–7 and 63–128 are experimental choices.
* The [ordering rule](../docs/literal-metadata-coefficient-sequence-revision-plan.md#L320)
  and [SML comparator](../docs/literal-metadata-coefficient-sequence.sml#L1244)
  compare document, availability key, refinement stage, stable root ordinal,
  generalized Morton prefix and remaining row coordinates, in that order.
  **Stage precedes root for every root available together.** A Morton walk
  alone can exhaust one subtree before visiting its neighbor.
* [The August correction](../docs/literal-metadata-coefficient-sequence-revision-plan.md#L988)
  requires actual coefficient content at coarse levels. The
  [butterfly pyramid](2026-08-28-coarse-to-fine-existence/pyramid-implementation-evidence.md)
  folds sibling blocks within a causal root. Its [forward map](../src/data/finite_product_chirplet.py#L706)
  emits smooth values at stage zero and detail values at subsequent stages.
  That is an earlier finite-product construction. The atlas uses a
  [different finite video analysis](../src/data/enclosure_video.py#L130).
* [The replay law](../docs/metadata-access-relations.md#partial-order-and-replay)
  fixes a compatible plan and version of the facts. If the intended coarse
  view is $U$, visible prefix $P$, shared context $C$ and source $X$, the
  [two requirements](../docs/metadata-access-relations.md#how-much-did-truncation-actually-remove)
  are $H(U\mid P,C)=0$ for recoverability and $I(X;P\mid U,C)=0$ to exclude
  extra fine disclosure. The second includes observable lengths, support
  and header choices. A coarse-looking raster proves neither.

Let `a,b,c` denote three temporal roots and numbers denote increasing
refinement. With all three available the prescribed order is
`a0 b0 c0 | a1 b1 c1 | a2 b2 c2`. With three separate live deadlines
one possible publication is `a0 a1 a2 | b0 b1 b2 | c0 c1 c2`. A low
streaming case could release `a,b` together and `c` later. Then the first
part is `a0 b0 | a1 b1 | a2 b2`. A bar marks where a receiver can use the
named view. Transport fragmentation makes none of these decisions.

## Where the atlas departs

The [publisher](../tools/closure_atlas/encode.py#L91) always called the
short-group sampler. It [finished each group](../tools/closure_atlas/encode.py#L47)
before starting the next. Its public header carries between groups.
Its coefficient support ends at each group boundary. Time was used twice,
first as a simulated availability deadline and second as the extent of
the transform. The source file did not require either choice.

Within a group of $T$ frames the [schedule](../src/data/enclosure_video.py#L130)
emits image, motion and sound by increasing level. Image and motion share
spatial Haar coordinates. A motion coordinate packs $2T-1$ possible
real scalar components per channel inside a location. The flattened order
is shifted frequency bin, real or imaginary part, then channel, with the
forced real pivot missing. [The address inverse](../src/data/enclosure_video.py#L171)
exposes this directly. The first bin is $-\lfloor T/2\rfloor$. This bin
has the largest or tied-largest absolute FFT index. All of these chirplets
span the group. Bin index, physical time support and refinement depth are
different coordinates.

In [Aphelion](../cmux-assets/main/closure-atlas/01/full.events.tsv), ID
positions `[45,48)` already give a motion value at spatial (0,0), bin −3,
in the first six-frame interval. Across the 283 short intervals, spatial
level zero contains **7,769 of 7,791** possible motion scalars. The
[whole-buffer measurements](../cmux-assets/main/closure-atlas/order/joint-support.tsv)
reach **8,591 of 8,610**. All ten whole-buffer fits begin their motion
payload at bin −72. The audio path has its own
[dyadic frequency passes](../src/data/enclosure_pcm.py#L51) over blocks
up to 256 stereo frames. JPEG uses nested frequency squares across blocks.
These three meanings of a level are distinct.

A faithful whole-buffer coarse cut needs both a joint availability class
and declared nested coefficient-bearing stages for the axes being promised.
Reordering existing sections alone cannot produce a coarser temporal
ancestor. Sorting by absolute bin alone cannot create time containment
either. A later representation change should preserve the existing public
commitments or identify its new basis and its new inverse explicitly.

## Motion sampling and token count

The temporal transform in `f5266903:src/data/field_volume.py` at line 463 operates on the
real trajectory $x$ of a single spatial coefficient. Let $D$ be the fixed
chirp modulation, $F$ the shifted unitary DFT, $A=FD$, $c=Ax$ and
$g=A\mathbf1$. At the shifted zero bin $p$ the appearance value is
$a=\Re(c_p)/\Re(g_p)$ and motion is $b=c-ga$. Thus $\Re(b_p)=0$.
A constant trajectory has no motion. A general real trajectory has at
most $T-1$ independent real residual degrees of freedom, while this
spelling can store $2T-1$ real components. Quantized nonzero components
take a variable number of ID digits, including gap information.

The sample clock sets units. The [evaluation map](../src/data/finite_axes.py#L188)
can evaluate one spectrum at arbitrary real sample indices. Holding the
six input frames fixed in each scene and relabeling 25, 50 or 100 Hz
preserved every body ID. Requesting 3, 6 or 12 instants from those same
codes also cost no additional IDs. Actually resampling and reanalyzing
the images changed the basis length and gave 20,158,942, 46,802,645 and
99,785,312 motion IDs across the ten excerpts. Six copies of the first
frame gave zero motion IDs. [Clock controls](../cmux-assets/main/closure-atlas/order/poll.tsv)

### A concrete failure of sparse reanalysis

A [single legal motion coefficient](../cmux-assets/main/closure-atlas/order/one-atom.u16)
at Haar (0,0), channel 0, real bin +2, has integer value 7,034,062 and
scale 128. It costs seven value digits and 24 predicted IDs in total.
The same tape evaluates at 72 or 144 instants. The 72 shared samples match
exactly. The pulse is an intentionally supplied synthesis description.

Even before image rounding, for an arbitrary complex coefficient vector $c$,

$$
A\Re(A^*c)=\tfrac12(c+AA^{\mathsf T}\bar c).
$$

This real projection can redistribute a single spectral value across bins.
For this example, reanalyzing the real trajectory and applying the carrier
split and quantizer occupied **143 motion components** before spatial
synthesis. The unrounded time-domain round-trip maximum error was
$2.73\times10^{-12}$. After spatial synthesis and RGB rounding, the
[second description](../cmux-assets/main/closure-atlas/order/reanalyzed.u16)
has 286 motion components and 1,194 predicted IDs. It agrees at every
original pixel and differs at 3,571,712 pixel positions across 38 of the
72 intervening instants. [Per-instant differences](../cmux-assets/main/closure-atlas/order/one-atom.tsv)
and [measured counts](../cmux-assets/main/closure-atlas/order/atom.txt)
differentiate the sampled and continuous observations.

The grammar gives a canonical spelling for a fixed finite description
under a fixed prior. It does not assign every continuous signal agreeing
on one sampled raster the same description. The one-atom example also
shows that the current analysis can miss a much sparser exact description
of the **sampled** observation.

### Changing the fit

All ten films supplied the same 1,440 RGB frames and stereo soundtrack.
The following counts exclude headers and horizon seals. Each row uses
the actual analysis at the specified support and the ordinary grammar's
digit counters. The inverse recovered the source RGB and PCM for every
group. These observations involve no trained network.

| New input per fit | Image IDs | Motion IDs | Body IDs including sound |
|---|---:|---:|---:|
| One sample frame | 984,863,730 | 0 | 1,005,936,157 |
| Ragged 3–7 | 278,338,540 | 1,036,446,880 | 1,335,862,203 |
| 12 | 129,488,435 | 1,475,561,718 | 1,626,118,621 |
| 24 | 65,901,147 | 1,698,162,595 | 1,785,131,670 |
| Two long arrivals per film | 23,641,069 | 2,163,919,568 | 2,208,632,759 |
| All 144 | 11,998,423 | 2,257,801,538 | 2,290,867,439 |

The two long intervals split at the first recorded boundary at or beyond
63 frames. One-frame fits move all visual cost into repeated appearances.
Over the [short intervals](../cmux-assets/main/closure-atlas/order/release-width.tsv)
398,610,489 motion scalars were occupied. Over the
[whole films](../cmux-assets/main/closure-atlas/order/joint-support.tsv)
738,108,948 were occupied. The mean number of motion IDs per occupied
scalar rose from 2.60 to 3.06. Temporal extent changes the bins, carrier,
rounding scale (32 to 128 here), and motion density together. Longer
availability permits more choices. This particular analysis did not use
them to minimize length. No token count here is an information lower bound.

## The actual prefix

For a projection of a fixed description with the same public prior, the
kind, layout, field values, eligible coordinates, section order and
addresses of surviving rows are invariant. So are retained scalar values
for these deletion-only projections. Ordinals remain relative to the
complete domain. Deleting a run changes the next occupied site's gap.
Deleting a whole section can change its parent's next route or seal.
After a shared site the two local cursors may agree again even though
their global offsets have separated. A literal suffix cut and a fresh
projection with an explicit seal have different semantics.

For the usual warm full-attention prefix cache let $L$ be the raw ID
longest common prefix, $N$ the new request length and $B$ the effective
full-block alignment. A useful upper bound for the ordinary generation
path is
$B\lfloor\min(L,N-1)/B\rfloor$.
[vLLM chains each block to its predecessor](https://docs.vllm.ai/en/latest/design/prefix_caching/)
and [reserves the final token for logits](https://github.com/vllm-project/vllm/blob/main/vllm/v1/request.py).
[Fine-grained lookup](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/single_type_kv_cache_manager.py)
can use a smaller interior alignment. Assume identical model, preceding
context, positions, extra cache keys, head projections and cache residency.
Using different whole-media hashes, context truncation, eviction or
scoring prompts can change the usable result.

The [actual pairs](../cmux-assets/main/closure-atlas/order/prefix-matches.tsv)
include the one input-only start. Each full recording was the hypothetical
cached reference for its own A and B requests. Sums use 20 separate
comparisons per format and divide by total requested IDs. These are
eligibility counts. No inference engine was asked to hold a 100-million-ID
context.

| Requests | Exact LCP range | Reusable positions at 16 | Share of requested IDs |
|---|---:|---:|---:|
| JPEG | 22,019–23,342 | 455,824 / 1,221,510 | 37.316% |
| Movie | 38,744–100,081 | 1,241,952 / 956,259,284 | 0.130% |

All first JPEG splits were in the 2 × 2 pass. The first movie splits
were **image level 6** after the common base. For a shorter prefix use
the actual requested $N$. For example, at 32,768 input IDs every movie
pair still matches and can reuse 32,752 positions at alignment 16.

### Hold the atoms fixed and change the order

For one [isolated edit](../cmux-assets/main/closure-atlas/order/isolated.tsv)
the original stream used a subset of one family's sites in one release.
The first interval used B and the later ones A so the chosen sound half
actually removed detail. The midpoint means the first release starting
at or after frame index 72. All 120 edits left the next header prior
unchanged. In Aphelion a first-release motion edit leaves 107,071,428 IDs
unchanged after that release. The prefix cache cannot jump to this suffix.

Below, only the first row measures the original stream order. The other
rows are [order-only calculations](../cmux-assets/main/closure-atlas/order/order-only.tsv).
Hold every existing section string fixed, move the group's headers ahead
of its payload, then order by stage and root. Remove the later-stage
cost of earlier roots from the old prefix and add the earlier-stage and
header cost of later roots in that group. This isolates ordering at fixed
atoms. It prices no new framing and supplies no decoder for that permutation.
These percentages are **not** cache measurements on the new long fits.

| Edit begins at motion level 6 | First | Near midpoint | Last |
|---|---:|---:|---:|
| Recorded short releases | 0.062% | 51.922% | 98.242% |
| Two availability groups, estimated | 0.618% | 46.844% | 48.128% |
| One availability group, estimated | 1.348% | 2.750% | 4.004% |

For a first-interval edit restricted to motion level 9, the corresponding
shares are 1.71%, 16.45% and 35.80%. Stage-major order changes which
distinctions are protected. The first key after the protected stage can
still depend on which root is visited first.

## Engram addresses can agree again

Use the [repository's three keys](../docs/metadata-engram-neighborhoods.md#three-ways-to-read-one-committed-event)
at the end of a **committed** coefficient. Match corresponding typed
addresses by the identical public geometry, release, section and
section-local site. Use the actual consumed ID for $z_i$.

* Serial $S_3=(z_{i-2},z_{i-1},z_i)$ reads all adjacent IDs, including
  route and magnitude digits. Once three successive IDs coincide it can
  match at a shifted offset.
* Enclosure $E=(p_i,r_i,z_i)$ keeps the parent and the original role.
  At matched coordinates these two fields already agree. The last digit
  can still change because of the gap. A second key
  $E_v=(p_i,r_i,v_i)$ uses the decoded signed value, available on commit.
  It remains equal whenever all three operands survive. A changing
  ancestor state or a key that includes the beam itself would alter this.
* Mixed $M=(p_i,z_{i-2},z_i)$ keeps the parent and two serial symbols.
  Keys ending at the current commitment can inform the following choice.
  They cannot be used to predict the answer they contain.

The [native sparse merge](../src/data/enclosure_neighborhoods.h) counted
common sites **outside** the exact prefix for full → A and full → B.
The following are exact operand matches before hashing, conditional on
the site surviving. The value column follows directly from keeping
the same signed values and roles. It gives no information about omitted sites.

| Family | Common sites past split | Serial 3 | Mixed 3 | Enclosure with last ID | Enclosure with value |
|---|---:|---:|---:|---:|---:|
| JPEG | 484,713 | 87.762% | 88.082% | 94.899% | 100% |
| Image | 50,352,086 | 98.990% | 98.997% | 99.849% | 100% |
| Motion | 285,144,491 | 99.798% | 99.800% | 99.952% | 100% |
| Sound | 6,187,770 | 99.995% | 99.995% | >99.999% | 100% |

[Aphelion, first motion level 6, site 34](../cmux-assets/main/closure-atlas/order/key-examples.tsv)
has value −3 with final ID 774 in both streams. Its serial triples are
`768 776 774` and `772 771 774`. The structural keys match even though
the serial triples differ. Conversely A and B share no JPEG detail sites
after the prefix, yet 79.60% of B's raw triples occur somewhere in A.
[All-ID coverage](../cmux-assets/main/closure-atlas/order/suffixes.tsv)
can include unrelated locations and digits internal to an answer.

The [Engram paper](https://arxiv.org/html/2601.07372v2) combines static
lookup with contextual gating. Matching operands under a fixed table
and head select the same row. The hidden query, gate, convolution,
attention state and logits may still differ. These observations measure
neighborhood stability. They do not measure a learned model's precision,
loss or cache speedup.

## Reproduction

The [atlas directory](../cmux-assets/main/closure-atlas/) holds the
per-scene inputs. The large full-length movie tapes are local and can
also be reproduced with [the replay command](2026-12-21-closure-atlas.md#reproduce-from-the-published-files).
Use the same M6 environment and build the current native extension.
In each scene directory on a worker place the recorded tapes, `full.tsv`,
`a.tsv`, `b.tsv` and `fields.tsv`. Set `n` to the corresponding number
from 1 to 10. All data processing here used worker processes and native
loops. Nothing trained. [Worker measurements](../cmux-assets/main/closure-atlas/order/workers.tsv)
include wall time and maximum resident bytes.

```sh
sh tools/build_enclosure.sh "$JOB/vendor"
"$FFMPEG" -nostdin -v error -y -i "$DIR/input.mp4" -map 0:v -pix_fmt rgb24 \
    -f rawvideo "$DIR/input.rgb" -map 0:a -f s16le "$DIR/input.s16"
"$PY" -m tools.closure_atlas.neighborhoods "$n" "$DIR"
"$PY" -m tools.closure_atlas.branch "$n" "$DIR"
"$PY" -m tools.closure_atlas.time_support "$n" "$DIR"
"$PY" -m tools.closure_atlas.frontiers "$n" "$DIR"
c++ -std=c++20 -O3 tools/closure_atlas/suffixes.cc -lz -o "$DIR/suffixes"
"$DIR/suffixes" "$n" "$DIR" > "$DIR/suffixes.tsv"
"$PY" -m tools.closure_atlas.time_support 1 "$DIR" --atom
```
