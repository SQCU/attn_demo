# Where did the first five levels go?

21 December 2026 · [Compare the same frame](../cmux-assets/main/closure-atlas/cl3/index.html#spatial) · [Remove one coefficient](../cmux-assets/main/closure-atlas/cl3/index.html#response) · [CL3 reversal](2026-12-21-cl3.md)

The movie exposes every joint cut, including a single spatial root per
channel. This makes the algebra easy to inspect. It gives the first
few views very little spatial detail. **The number of spatial positions
is small. Each early wavelet has broad support.** The first three
contrasts can each affect the entire 512 × 320 field.

I found no reference encoder optimization behind this choice. Revision
`b1a68af7` introduced the full spatial Haar rows and temporal chirplets.
`cc0d3d47` put the axes on the joint product schedule. `c91fe291`
exposed its complete cuts. The [transform note](../docs/metadata-file-tokenizer-history.md)
bounds reconstruction error at full detail. The
[reversal study](2026-12-21-cl3.md) checks which facts a prefix discloses.
Neither result identifies an optimal first image or allocation among axes.

## What is actually available?

The [source declaration](../src/data/enclosure_video.py) applies one
full Haar decomposition to each spatial axis. The
[temporal transform](../src/data/enclosure_temporal.py) describes the
trajectory of each such coefficient. There are nine windows of sixteen
instants for Aphelion. The real smooth pivot belongs to appearance.
The other quadratures belong to motion. Within a product a position
appears at the largest of its axis depths. Every cut spans the entire
2.88 seconds. The width and height below count spatial coefficient
positions per channel before omission. All renders are full size.

| Movie cut | Spatial grid | Spatial positions | Window coordinates × signed bins | Appearance values | Motion values | All bytes so far |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 × 1 | 1 | 1 × 1 | 3 | 3 | 359 |
| 1 | 2 × 2 | 4 | 2 × 3 | 12 | 132 | 765 |
| 2 | 4 × 3 | 12 | 3 × 7 | 36 | 1,476 | 4,148 |
| 3 | 8 × 5 | 40 | 5 × 15 | 120 | 17,863 | 40,945 |
| 4 | 16 × 10 | 160 | 9 × 16 | 480 | 134,816 | 282,123 |
| 5 | 32 × 20 | 640 | 9 × 16 | 1,878 | 511,236 | 1,012,338 |
| 6 | 64 × 40 | 2,560 | 9 × 16 | 7,330 | 1,692,389 | 3,325,900 |

At L4 each spatial position and channel has one possible appearance
value and $2(9)(16)-1=287$ possible motion values. Of the 282,123 bytes,
1,152 encode appearance values, 275,446 motion values, 3,632 audio values
and 1,893 headers and support. Motion accounts for **97.63%**. These are
the [actual spans](../cmux-assets/main/closure-atlas/cl3/atoms/grids.tsv)
under this chart. Counts of retained values, bytes and independent real
degrees of freedom are different quantities.

I independently analyzed frame 27 as a still and compared its same-depth
inverse with that instant from the movie. At L4 all 491,520 RGB samples
agreed. At L5, 512 differed by one unit, the largest difference. The
lack of spatial detail at L4 persists even with the complete temporal
domain. No camera instants were discarded.

## Reference implementations on the same frame

Both still encoders received [this exact RGB frame](../cmux-assets/main/closure-atlas/cl3/atoms/source.png)
from the archived video. The [codec ledger](../cmux-assets/main/closure-atlas/cl3/atoms/references.tsv)
includes input and output hashes, options and versions.

* **OpenJPEG 2.5.4** through Pillow 12.3 wrote one layer and five
  decompositions using the reversible 5/3 transform. This matches the
  [OpenJPEG utility's resolution default](https://github.com/uclouvain/openjpeg/blob/master/src/bin/jp2/opj_compress.c).
  Its [coarsest decode](../cmux-assets/main/closure-atlas/cl3/atoms/jp2-0.png)
  has $512/32$ by $320/32$ pixels, the same grid size as [movie L4](../cmux-assets/main/closure-atlas/cl3/atoms/movie-4.png).
  Reduced-resolution reads had access to the full JP2 file.
* **libjpeg-turbo 3.1.4.1** through Pillow used its [progressive scan script](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/main/src/jcparam.c#L486-L504).
  The [first scan](../cmux-assets/main/closure-atlas/cl3/atoms/dc-only.jpg)
  ends at byte 2,094 exclusive. The display file adds EOI. Its spectral
  selection is DC only with one low bit deferred. The luminance grid
  has 64 × 40 positions, matching [movie L6](../cmux-assets/main/closure-atlas/cl3/atoms/movie-6.png)
  spatially. Each subsampled chroma grid has 32 × 20. The existing
  [atlas JPEG](../cmux-assets/main/closure-atlas/cl3/physical/01.cl)
  separately carries a 4:4:4 picture. Its CL3 levels disclose successive
  1, 2, 4 and 8 wide DCT squares inside every block.

Grid equality fixes only one variable. The comparisons differ in basis,
component handling, rounding and temporal coverage. They establish
concrete starting resolutions and give no ranking at equal byte cost.

## The topology and the raster appearance

A full transform along one axis followed by a full transform along the
other gives a tensor wavelet basis. The common multilevel 2D decomposition
recurses only on the low-pass approximation. [PyWavelets illustrates both](https://pywavelets.readthedocs.io/en/latest/ref/2d-decompositions-overview.html).
The [actual butterflies](../src/data/finite_axes.py) sum and difference
pairs. Truncating those detail bands gives piecewise constant patches.
At a fixed cut the resulting samples can look identical to a coarse raster.
Inspect the effect of a single signed coordinate to distinguish them.

In the [native reader](../tools/closure_atlas/signed_support.py) I took
the original prefix through each of L0–2, omitted one occupied blue
scalar and serialized the projected observation. The inverse received
the edited bytes. The sign below is the original minus the edited blue
sample at frame 27. Coordinates are zero-based $(y,x)$.

| Appearance term | Original byte span | Integer | Observed response |
|---|---|---:|---|
| (1,1) | [389,392) | 32,625 | All 163,840 pixels. Top left and right +4 and −4, bottom left and right −8 and +8 |
| (2,3) | [833,836) | 22,362 | Only rows [0,256), columns [256,512). Four lobes of +6, −5, −5 and +5 |
| (0,2) | [777,780) | 25,650 | Left 256 columns, all rows |
| (2,0) | [808,811) | −84,107 | Upper 256 rows, all columns |

The [address predecessor](../cmux-assets/main/closure-atlas/cl3/atoms/geometry.tsv)
of (2,3) is (1,1). Each predecessor in this example is available
earlier. L1 contrasts have equal outer footprints. The final two strips
overlap and neither contains the other. The nested objects are the
**sets of admitted coefficient positions**. A tree of disjoint spatial
rectangles would be a stronger requirement. Even an occupied child
requires no physical token for an inherited zero parent, as the
[single-contrast example](../cmux-assets/main/closure-atlas/cl3/atoms/one-term.cl)
shows.

The [14 omissions](../cmux-assets/main/closure-atlas/cl3/atoms/response.tsv)
include every blue appearance coefficient through L2 and the largest
new blue motion magnitude at a nonzero bin at each of L1 and L2.
All replayed. Across all 144 instants no changed sample lay outside
its spatial support or in another channel. The L1 motion omission
changed no rounded blue sample. The L2 motion omission changed
1,114,112. The [traces](../cmux-assets/main/closure-atlas/cl3/atoms/traces.tsv)
measure the displayed integer differences at a fixed spatial location.

## A separate boundary effect

With 320 rows the final spatial fold combines a subtree of 256 leaves
with one of 64. The current spatial transform gives the two normalized
subtrees equal weights. Its root basis function is twice as large per
pixel on the short tail. For a flat input $128+c$, the root-only inverse
is $128+3c/4$ above row 256 and $128+3c/2$ below it, before rounding.
The [uniform 160 field](../cmux-assets/main/closure-atlas/cl3/atoms/fields.tsv)
gave 152 and 176. Its first vertical contrast restored 160 everywhere.
The temporal window folds already weight by leaf count. Changing the
spatial weights would alter the meaning of existing coefficients.
This investigation preserves the recorded transform, schedule and bytes.

## Reproduce

Use the [media worker commands](2026-12-21-cl3.md#worker-commands)
through the film step. With the same variables, run

```sh
gzip -dc "$d/pub/full.cl.gz" > "$d/full.cl"
"$PY" -m tools.closure_atlas.resolution "$root/cl3" "$d" "$work/atoms" --with-responses
```

[Resolution measurements](../tools/closure_atlas/resolution.py) use the
full stream and independently decoded RGB. The scalar omissions read
only [the open L5 prefix](../cmux-assets/main/closure-atlas/cl3/movie/prefix-5.cl).
The edited records include the declaration and explicit completion by
inheritance beyond the chosen level. Their bytes can therefore be longer
than a cut of the original tape.
