# Text sparse-scene functional

The text source first samples a domain and a fixed text div. It then lays the
complete corpus record into that div by changing wrapping and the continuous
glyph transform. The div does not grow vertically or horizontally around the
story. The result is an immutable analytic glyph scene. Coefficient scale depth
is a later query against that scene; it is not an input to layout.

```sml
val sampleDomain    : seed -> domain
val sampleTextDiv   : layoutPolicy -> seed -> domain -> rect
val typeset         : glyphMetrics -> layout -> text -> glyphScene
val authorScene     : glyphMetrics -> layoutPolicy -> seed -> text -> scene
val querySparseHaar : queryDepth -> scene -> coefficientRows
val epsilonZTC      : epsilon -> coefficientRows -> ztcRows
```

Consequently, for one authored scene `s`, `querySparseHaar 7 s` and
`querySparseHaar 27 s` query one Morton-indexed coefficient tree. The latter
extends the former. Neither call may reflow text, choose another font transform,
change the text div, or consume a different prefix of the record.

## Python transcription

[`src/data/text_sparse_scene.py`](../src/data/text_sparse_scene.py) translates
the algebra directly:

| Functional term | Python construct | Native operation |
|---|---|---|
| `layoutPolicy` | `TextLayoutPolicy` | packed integer/float policy slabs |
| `sampleDomain` | `backend.sample_domain` | batched tensor program |
| `sampleTextDiv` | `backend.sample_text_div` | batched tensor program |
| `typeset` | `backend.typeset` | complete-record glyph layout |
| `scene` | `SparseGlyphScene` | counted packed tensors |
| `querySparseHaar` | `backend.query_sparse_haar` | sparse keyed contribution/reduction |

`author_text_scene` deliberately has no LOD, raster shape, image-size, epsilon,
or ZTC operand. Its domain is a normalized fixed-point rectangle plus sampled
aspect, and `typeset` returns a transform from font-metric coordinates into the
already sampled div. `query_text_scene_coefficients` is the first operation that
accepts maximum coefficient depths. Both CPU and accelerator implementations
implement the same four native operations and borrow caller-owned tensor
arenas; the hot path does not exchange per-document Python objects.

## Complete-story source distribution

[`configs/data/text_sparse_scene_complete_story.json`](../configs/data/text_sparse_scene_complete_story.json)
contains the three presentation arms. Every arm uses `fit_complete`,
`continuous_max_fit`, and `scene` coordinates. The negative-space arm samples a
small text div, then fits the whole record inside it. More characters therefore
change line breaks and the continuous glyph transform; they do not enlarge the
div or disappear.

## The retired renderer is only an operand selection

[`configs/data/text_sparse_scene_legacy_depth_coupled_prefix.json`](../configs/data/text_sparse_scene_legacy_depth_coupled_prefix.json)
expresses the previous behavior without another renderer:

| Previous imperative behavior | Policy operand |
|---|---|
| derive the layout canvas from queried coefficient depth | `coordinates = query_grid` |
| choose among 28/32/36 pixel fonts | `scale = discrete_uniform` |
| try 36, then 32, then 28 | `scale = discrete_first_fit` |
| stop when the vertical extent is exhausted | `content = clip_prefix` |
| force an eight-em minimum column | `minimum_line_em_count = 8` |
| use the old pixel floor for margins | `padding = maximum_of_fraction_and_units` |

Those operands execute the three old arms through the same renderer: canonical
column, negative space, and the misleadingly named `full_text` arm. The latter
tries the configured scales in order and, if none fits the query-grid div,
publishes the prefix that fits at the final scale. The old implementation was
therefore both a wrong production policy and an unnecessary second algorithm.
It now exists only as this explicit ablation configuration.
