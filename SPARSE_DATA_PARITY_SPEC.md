# Sparse data canon-parity specification

Restoration target for the sparse multi-LOD data path. The reference is the
canon run `figures/training_evidence/sit_dragon_text_1472_support_preserving_ztp`
(experiment `sit_continuous_dragon_text_haar_morton_1472_support_preserving_epsilon_ztp_10min`,
training data `configs/data/dragon_text_haar_legible_multiaspect_levels3_equal.json`).

Goal: the statistical properties of documents produced by the sparse sources
must be indistinguishable from the canon sources, except for the single
sanctioned deviation listed at the end. Every deviation below was introduced
without recorded justification and is classified as drift to be reversed.

## Mixture (`configs/data/dragon_text_sparse_multilod_equal.json`)

| Property | Canon value | Drifted value | Action |
| --- | --- | --- | --- |
| `assignment_seed` | `20260804` | `20260805` | restore `20260804` |
| members / weights | dragon_sdf 1, tinystories_glyph_fields 1 | same | keep |

## Dragon source (`configs/data/dragon_sparse_multilod.json`)

| Property | Canon value | Drifted value | Action |
| --- | --- | --- | --- |
| `mesh_seed` | `20260801` | `20260805` | restore `20260801` |
| `sampling_seed` | `20260801` | `20260805` | restore `20260801` |
| `mesh_pool_size` | 12 | 12 | keep |
| `crinkle_resolution` | 1024 | 1024 | keep |
| aspect ratio range | 0.25–4.0 (shapes 256×1024, 512×512, 1024×256) | 0.25–4.0 open_dyadic | keep bounds |
| coefficient budget | exactly 262144 | open | **sanctioned deviation — keep open** |
| relative epsilon | operating points {0.001, 0.003, 0.01, 0.03} | sampled anchors 0.001–10.0 | restore canon range (below) |

## Text source (`configs/data/tinystories_haar_sparse_multilod.json` + sparse page program)

| Property | Canon value | Drifted value | Action |
| --- | --- | --- | --- |
| `sampling_seed` | `20260803` | `20260805` | restore `20260803` |
| fonts | TTF `font_path_groups`: [Arial + LiberationSans + DejaVuSans], [Verdana + DejaVuSans], [Courier New + LiberationMono + DejaVuSansMono], [Avenir Next + DejaVuSerif] | pillow_basic glyph coverage manifest | **no action** — sweep confirmed the manifest preserves all 4 canon faces, kerning pairs, and anti-aliased coverage; face selection statistics unchanged |
| `font_sizes_px` | [28, 32, 36] | manifest carries the same 3 sizes | **no action** — size-draw statistics preserved |
| aspect ratio range | 0.25–4.0 (shapes 1024×256, 768×384, 512×512, 384×768, 256×1024) | 0.5–2.0 | restore 0.25–4.0 |
| background | solid only: (250,248,242), (238,246,252), (247,241,252) | solid (246,241,224)/(222,239,247)/(244,225,239) + checkerboard (245,224,118)/(77,204,219) + dragon_sdf backdrop | restore canon solids; remove checkerboard and dragon_sdf styles |
| foreground | (12,18,25), (25,12,31), (8,31,24) | (8,8,8), (248,248,248), (28,4,36) — includes near-white ink | restore canon inks |
| chromatic aberration | none | `chromatic_delay_pixels` [0.75,1.5,3,6], `chromatic_contrast` 1.5 | remove |
| text blocks | 1 | `text_block_counts` [1,2,3,5] | restore 1 |
| `line_spacing_ratio` | 1.25 | 1.25 | keep |
| `margin_fraction` / `minimum_margin_px` | 0.055 / 14 | 0.055 / 14 | keep |

## Epsilon schedule (both sources)

Canon operating points: `relative_epsilons` = [0.001, 0.003, 0.01, 0.03]
(loss `relative_epsilons` and `data.epsilon_successor_targets`).

Drift: `relative_epsilon_schedule` anchors [0.001 … 10.0], min 0.001, max 10.0.

Action: restrict the sparse `relative_epsilon_schedule` to anchors
[0.001, 0.003, 0.01, 0.03], minimum 0.001, maximum 0.03, and trim any loss
`anchor_epsilons` lists that extend beyond 0.03 to the same four canon points.
Sampling epsilon per document remains a sparse-path mechanism (the epsilon
conditioning dimension is unchanged); only the sampled range returns to canon.

## Trainer boundary

`tools/train_sit_sparse_multilod.py` `task_data_distribution` enumerates source
sampling dimensions (`a_sampling_mass`, `b_sampling_mass`,
`epsilon_anchor_mass`, `depth_step_probability`), violating the AGENTS.md
opaque-source-boundary rule, and its `depth_step_probability` curriculum
(0.03125 → 0.2) silently conflicts with the source configs' 0.5. Action: the
source configuration is authoritative for sampling dimensions; the trainer may
pass an opaque configuration mapping only.

## Sanctioned deviation (the only one)

Open maximum coefficient count / open depth (`open_dyadic` geometry with
`scale_depth` and no `maximum_coefficients` ceiling) is the sparse feature
itself and is retained. It must not, however, alter any other marginal of the
distribution above.

## Code-level deviations (hardcoded, confirmed by sweep)

Text renderer (`src/data/sparse_renderers/text.py`, `native/tinystories_packed_layout.cpp`,
`native/tinystories_sparse_layout.cpp`):

- Vertical ink extent capped at `height // 3` (`text.py:370-371`,
  `tinystories_packed_layout.cpp:263`). Canon uses the full column
  `height - 2*margin` (retired fixed-depth reference behavior).
  Restore the full-column bound. This is the largest text deviation
  (~3x ink coverage; the `0.386x` target spatial variance recorded in
  `docs/implementation-supersession-equivalence-tickets.md:290-294`).
- Chromatic split applied unconditionally with a random angle, plus a
  hardcoded `chromatic_contrast`-driven alpha multiply (`text.py:207,
  222, 325-329`). Canon has no aberration. When the config omits
  `chromatic_delay_pixels`/`chromatic_contrast`, the renderer must apply
  none (no split, alpha multiplier 1.0).
- Block origins are independent uniform draws that can overlap
  (`text.py:394-397`); canon pins `x = margin`,
  `y = margin + row*line_height` (retired fixed-depth reference behavior).
  With a single block the sparse layout must reproduce canon placement
  and full-width wrap (`width - 2*margin`), not the hardcoded
  `font_size * 8` minimum column.
- Out-of-range codepoints clamp to `~`/space (`text.py:249-250,
  408-409`); the retired fixed-depth reference substituted space.
  Latent (corpus pre-sanitized) but align to canon substitution.
- Glyph manifest pins Pillow BASIC layout and macOS face variants;
  acceptable (canon build host lacked raqm), record as known-equal.

Dragon renderer (`src/data/sparse_renderers/dragon.py`,
`src/data/analytic_field_triton.py`):

- Quaternion components (params 1-4) and background sine frequencies
  (params 25-26) drawn uniform `2u-1` (`dragon.py:52-68, 96-111`); canon
  draws Gaussian `randn` (`dragonviews.py:338, 346`,
  `native/dragon_draw_params.cpp:35, 41`). Restore Gaussian draws
  (Box-Muller from paired uniforms) in both the Triton path and the CPU
  mirror.
- No-winding SDF fallback leaves `best = inf` → coverage 0
  (`analytic_field_triton.py:262-271`); canon falls back to `rho - R1`
  (`dragonsdf.py:106`). Restore canon fallback.
- `native/artifacts/dragon_field_manifest.json` carries only the
  `pool12-seed20260805` mesh pool; a
  `pool12-seed20260801-crinkle1024-float32` entry must exist so the
  canon mesh pool is loadable. Artifact construction is deferred to the
  post-commit verification phase.

Sampling streams:

- All renderers mix the same `sampling_seed` with shared stream
  constants, so text typography draws are bit-identical to dragon
  parameter draws and dragon backgrounds duplicate dragon documents
  (`src/data/sources/analytic_sparse_multilod.py:544-571`). Restoring
  distinct canon member seeds (20260801 / 20260803) plus removing the
  checkerboard/dragon background styles eliminates the collision
  surface.

Trainer/source boundary:

- `analytic_sparse_multilod.py:965-968` overwrites
  `geometry_float_parameters[:, 2]` (depth step) for all kinds on every
  stage batch with the trainer curriculum value
  (`tools/train_sit_sparse_multilod.py:509-510, 860-861, 925-926`),
  while `codec/sit_sparse_multilod_checkpoint_evaluation.py:325` uses
  the config value — a train/eval distribution mismatch. The source
  configuration becomes authoritative; the trainer stops passing
  enumerated sampling dimensions.
- `analytic_sparse_multilod.py:834-836` pins the analysis epsilon to the
  schedule minimum (0.001); with the canon-restricted schedule this
  coincides with the canon minimum — acceptable, record as known-equal.

## User-authorized text-arm extension (2026-08-12)

> "okay now that we're here at this point of performance it's worth extending
> the data engine by finding out whatever weird redefinition or configuration
> lead to narrow oddly aspect ratioed crops of fields of text becoming the
> primary output of the text to image renderer rather than large negative
> space, parametrically chosen negative space randomized layouts, and
> inclusion-of-full-input-text-in-render 'arms' with three characteristic
> deformations: sub pixel 'anti-aliasing' artifacting, checkerboard
> backgrounds, dragon curve backgrounds"
>
> — User, 2026-08-12

Diagnosis of the narrow-crop redefinition (three compounding causes):

1. `native/open_dyadic_geometry.cpp:66-77` implements aspect by shrinking the
   short side of the `target_coarsest_dimension` root before dyadic scaling,
   so page area collapses proportionally to aspect (256x64 at 4:1). The canon
   shape menus held area constant across aspect (262144 pixels for all three
   dragon shapes). Introduced by 08cf0d3.
2. `level = max(minimum_levels, maximum_levels - geometric_steps)`: depth
   steps subtract from a ceiling set by the resolution curriculum's admitted
   scale count, pinning typical long sides near 256 until admission.
3. Text font sizes stayed absolute (28-36 px manifest) while pages shrank,
   so ink dominates the page and negative space and full-story inclusion
   disappeared.

Authorized extension (supersedes the blanket removal of these deformations —
their *unauthorized drift* was the defect, not their existence):

- Geometry: add a source-owned `aspect_mode` with a `constant_budget` option
  (root cell count approximately preserved across aspect:
  `root_h ~ D/sqrt(a)`, `root_w ~ D*sqrt(a)`), configurable per kind; the
  current behavior remains available as `constant_long_side`.
- Layout arms (config-mass selected, text source only):
  - `full_text`: the render includes the full sampled story; the page level
    is raised (within the sampled depth ceiling) until the wrapped story
    fits the column.
  - `negative_space`: ink occupies a parametrically drawn fraction of the
    page (`ink_fraction` range in config) at a uniformly random block
    origin; the remainder is background.
  - canon margin-pinned column remains the third arm.
- Deformation arms, each with an explicit config mass (never implicit):
  - sub-pixel anti-aliasing artifacting (the chromatic split machinery,
    gated by a `chromatic_probability` mass instead of all-or-nothing);
  - checkerboard backgrounds (weighted `background_styles` masses);
  - dragon curve backgrounds (weighted `background_styles` masses).
- All of these are sampling dimensions of the text source: configuration
  plus text-source module changes only, per the opaque-boundary rule.

## Epsilon input publication

The model input is the sampled-epsilon subtree: a row is published iff
its scale is below `minimum_embedded_scales` or its parent's measured
critical edge meets the document's sampled epsilon (ancestor-closed by
edge monotonicity); successor-mask bits follow the same predicate, so
masks and membership agree exactly. The analysis-minimum tree exists
only inside the source as the supervision measurement (critical-edge
targets must include edges below the sampled epsilon) and is never a
model input. Training-time epsilon sampling is continuous on log
epsilon (`anchor_probability: 0.0`); anchors are evaluation probe
points only.

## Minimum embedded scales (declared knob; sweep authored, not run)

`minimum_embedded_scales` (required in every sparse source
configuration, integer >= 1) pins the coarsest N scales into every
sampled-epsilon publication regardless of the sampled threshold:
survival gains `scale < N` and successor-mask bits for children below N
are forced, keeping mask/membership consistency. `1` is the previous
behavior exactly (approximation scale only, `scale == 0`). Rationale:
guaranteeing scales 0..N-1 pins the estimator supervision floor so
every document, however loose its epsilon, still trains the
scale-(N-1)-to-N frontier conditionals.

A hypothetical parameter sweep is AUTHORED AND DELIBERATELY NOT RUN:
`configs/sit_sparse_multilod_ztc_minscales{2,3}_10min.json` over
`configs/data/dragon_text_sparse_multilod_ztc_equal_minscales{2,3}.json`
(minscales1 is the ztc mixture itself). No evidence has been collected
from these configurations; running them is a future decision, not an
implication of their existence.

## Rejection transformation: parameterized family, in-channel, policy-deferred

There is no non-arbitrary scalar for how hard to apply coefficient
rejection: any budgeted selection is a global order statistic over
scores, and every softening of it carries a sweep parameter. The
design therefore declares a parameterized family instead of choosing a
value:

- The publication/route decision is a linear transformation on
  per-edge scores — own survival logit, deviation from the sibling
  group, sibling-concentration (local-floor) term — together with the
  sampled epsilon. The independent-threshold rule is the family member
  with weights (1, 0, 0).
- Pretraining samples the parameter vector per document from declared
  ranges wide enough to be unregretted across natural inputs
  (multiply-reencoded imagery, computer graphics with deliberate
  artifacts, raw and pre-denoised sensor outputs). Epsilon sampling is
  log-normal with a top end well above one; range edges are degeneracy
  bounds, not targets.
- The sampled parameters are published in-channel as document metadata,
  in the same arrangement as the metadata RVQ tokens prefixing the
  coefficient embeddings: the regime is part of the code stream and is
  read, never inferred.
- Selecting within the family is deferred to a later policy-optimization
  phase: a learned policy chooses the dropout transformation
  context-conditionally against its scoring objective. Pretraining owes
  only coverage and explicitness; no single parameter value is ever
  blessed as a decision.

The family applies at both presentation sites — the pre-encoder (A)
and pre-decoder (B) presentations are produced by the same functional
under declared tuples, never by different rules — so trainer and
evaluation are behaviorally uniform by construction. The family
contains the historical budgeted behavior as a coordinate: with zero
mass on epsilon-choice and sibling terms, selection degenerates to
uniform draws within scales, coarse first, until the embedding budget
exhausts — scale-prefix truncation as a declared member, not a
composed legacy filter. Because every member is a linear
transformation on scores, one input signal yields continuous families
of degraded coefficient-patch literals across embedding budgets, each
stamped in-channel with its producing tuple; the later policy phase
optimizes over a smooth action space rather than a program space.

All of it lives in the one publication functional
(`src.data.ztc_publication`) as explicit operands, and in the source
configurations as declared sampling ranges; no second rule site.

## Out-of-scope siblings (recorded dispositions)

- `tools/build_high_resolution_text_fields.py` replicates the drifted layout
  constants (`height // 3`, `font_size * 8`, random block origins) but builds
  the separate `tinystories_haar_high_resolution_spectral_stress` artifact — a
  deliberately distinct stress distribution outside the canon-parity mandate.
  Left untouched by this restoration; do not use it as a parity instrument.
- `configs/sit_continuous_epsilon_ztc_field_probe_*.json` carry 9-point
  epsilon anchors for the standalone field-probe experiment path; not part of
  the canon-parity surface.

## Deferred post-commit steps

1. Build the canon dragon mesh pool artifact (fills the
   `PENDING-DEFERRED-BUILD` digests in
   `native/artifacts/dragon_field_manifest.json`):
   `python3 tools/build_dragon_field_artifact.py --manifest
   native/artifacts/dragon_field_manifest.json --mesh-pool-size 12
   --mesh-seed 20260801 --crinkle-resolution 1024`
2. Rebuild the AOT text layout artifacts per platform
   (`python3 tools/build_tinystories_layout_aot.py`) and refresh
   `native/artifacts/tinystories_layout_manifest.json` digests — the prebuilt
   `.so` files still embed the drifted layout.
3. Rebuild the source-sampling AOT artifact per platform
   (`python3 tools/build_source_sampling_aot.py --build-directory
   <scratch build directory>`) and refresh
   `native/artifacts/source_sampling_manifest.json` digests — the
   `aspect_mode` extension widened the geometry integer operand block from
   stride 3 to stride 4 (`seed, target_coarsest_dimension, minimum_levels,
   aspect_mode` per kind), and the prebuilt `.so` files still read stride 3.
   Until this rebuild lands, the mixture source packs stride-4 operands that
   the stale artifact would misread; do not sample from
   `analytic_sparse_multilod` against a pre-extension artifact.
4. Run the existing parity instruments (Verification section below).
5. Optional cleanup: strip the now-inert sampling kwargs from
   `stage_coefficient_program` /`stage_batch` signatures and retire the
   unconsumed `src/data/sparse_task_distribution.py`.

## Verification

Distribution parity must be demonstrated through existing end-to-end
instruments only (source distribution parity gate, the
`sit_continuous_sparse_multilod_*_data_rca_*` and
`*_text_distribution_restore_*` configurations). No new tests, no pytest, no
asserts in network code — see `AGENTS.md` and `TEST_AUTHORIZATIONS.md`.
