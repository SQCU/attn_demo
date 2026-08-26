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

The active Python composition translates the algebra directly:

| Functional term | Python construct | Native operation |
|---|---|---|
| `layoutPolicy` | `TextLayoutPolicy` | packed integer/float policy slabs |
| `sampleDomain` / `sampleTextDiv` / `typeset` | `text_layout_triton.py` | complete-record batched layout |
| `scene` | `ImagePatternScene` | authored device-resident pattern product |
| text point query | `query_sparse_text_points` | counted spatial RGB deltas |
| `querySparseHaar` | `scatter_sparse_point_haar_contributions` | shared sparse Haar addressing |

`author_image_pattern_scene` receives domain geometry but no coefficient LOD,
epsilon, or ZTC operand. The text author maps font-metric coordinates into the
already sampled div. `query_sparse_text_points` consumes that authored scene;
the shared point-to-Haar leaf is the first text-related composition that
observes coefficient depth. The hot path exchanges only caller-owned tensor
products, never per-document Python objects.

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
