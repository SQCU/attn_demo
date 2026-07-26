# wildcard configs, and the wavelet front end SRVQ was supposed to have

status: part 1 is BUILT (`wildcard.py`, `tests/test_wildcard_configs.py`). part 2 is
DESIGN -- pseudocode only; `wavelets.py` ships the transforms, nothing wires them into the
codec yet.

two things, written together because the second is the first one's first real user.

---

## part 1 — the wildcard configuration model

### the problem

a sweep currently costs one JSON file per point. `configs/` already carries twelve, the
two study arms are required to stay diff-minimal, and provenance is by filename. adding a
three-way wavelet ablation across two arms means six more files that must stay in lockstep
on every field except the two that vary.

worse, the interesting sweeps are not grids. we want to sample.

### the model

a config value may be a **wildcard**: a declared distribution instead of a literal. at run
start the loader **resolves** every wildcard into a concrete value and persists the
resolved config beside the run, so what was chosen is discoverable after the fact from the
run itself rather than from a filename convention.

```
WILDCARD FORMS (a JSON object with exactly one $-key is a wildcard)

  {"$choice":     [v1, v2, ...]}          uniform over an explicit set
  {"$choice":     [v1, v2], "$p": [.7,.3]} weighted
  {"$uniform":    [lo, hi]}               continuous
  {"$loguniform": [lo, hi]}               continuous, log-spaced (learning rates)
  {"$intuniform": [lo, hi]}               integer, inclusive
  {"$ref":        "path.to.other.key"}    copy another resolved value

anything that is not an object with a single $-key is a literal and is left alone.
nesting: wildcards may appear at any depth, including inside model_config.srvq.
```

### resolution

```
resolve(config, group_seed):
    rng = deterministic_rng(group_seed)
    walk config depth-first in a CANONICAL order (sorted keys) so the sequence of
      draws does not depend on dict iteration order
    for each wildcard encountered, in that order:
        value = draw from its distribution using rng
        record (json_pointer, wildcard_spec, value) in a resolution log
    resolve $ref last, after everything it can point at is concrete
    return concrete_config, resolution_log
```

three properties this must have, in order of how badly they bite if missing:

1. **reproducible.** `resolve(spec, seed)` is a pure function. same spec + same seed →
   same config, on any machine, any torch version. the rng is seeded explicitly and is
   NOT `torch`'s global generator, which the trainer also uses.

2. **group-scoped, not run-scoped — this is BLOCKING, not confound prevention.** the seed
   is a **group seed** shared by every arm of a comparison, and the draw order is
   canonical, so both arms resolve identically for every shared key.

   the first version of this document said per-run draws would "confound" the two-arm
   comparison. that is wrong. **randomizing a nuisance variable independently of the
   treatment does not confound — it marginalizes.** confounding requires the nuisance to
   correlate with the arm. drawn independently of whether MTP is on, per-run families give
   an unbiased estimate of the MTP effect *averaged over the family distribution*, which is
   arguably a more general result than one conditioned on a single family. the cost is
   variance, not bias.

   so group-scoping is a paired-design variance reduction. **whether it buys anything is
   unmeasured** — it depends on how much variance the family actually explains, and no run
   on the current corpus has measured that.

   it also has a cost worth naming: holding the family fixed within a pair means the
   **family x MTP interaction** is estimable only by deliberately running all three blocks,
   not incidentally.

   an arm-varying opt-out is not built. unblocked draws would be a legitimate design
   (marginalize over families), not a mistake — so if the opt-out ever falls out for free,
   it should not be actively prevented.

3. **validated after resolution, not before.** the repo validates model configs by value
   against a declared schema (`config_utils.MODEL_CONFIG_SCHEMA`, extended by
   `model_schema` / `srvq_schema`). a wildcard is not a legal schema value. so:
   resolve first, then validate the concrete result, and additionally validate at
   *declaration* time that every value a wildcard can produce is in-schema — a
   `{"$choice": ["haar", "cdf53", "banana"]}` should fail when the config is written,
   not on the run that happens to draw `banana`.

### persistence

```
logs/<run_name>-<uuid>/
    resolved_config.json     the fully concrete config, exactly what ran
    resolution.json          [{pointer, spec, value, group_seed}, ...]
```

`resolved_config.json` must be **runnable as-is** — feeding it back reproduces the run
with no wildcards left. that is the test: resolve, write, re-load, assert the second
resolution is a fixed point.

`resolution.json` is what makes post-facto discovery work: "which wavelet did run 7 use"
is a grep, and "collect every run that drew cdf97" is a filter over runs rather than a
naming convention nobody maintained.

### what this does NOT do

it is not a scheduler, a search strategy, or a stopping rule. it draws values and writes
down what it drew. anything smarter (bandits, successive halving) is a separate thing that
would consume these logs, and should not be smuggled in here.

---

## part 2 — the wavelet front end

### what was specified, and what shipped

the intent, restated:

> given a pre-transformation into wavelet basis function coefficients, use an internal
> codebook which recovers a sparse subset of ground-truth wavelets, such that the most
> energy — and the most image-semantic content — is recovered at any level of imposed
> sparsity.

the shipped `srvq.py` operates on **raw pixel tiles**. the pre-transformation is absent.
three consequences, all of which we have now measured:

- **the rounds have no ordering.** wavelet subbands are a scale hierarchy by construction.
  without them, every round re-queries the same undifferentiated support and nothing makes
  round 4 less important than round 0, so the optimizer is free to put everything in the
  first few rounds and leave the rest inert. that is not collapse, it is a depth budget
  with no gradient of importance along it. (this was measured on the retired 1-bit corpus;
  the numbers are in git and are not restated here, and it has not been re-measured on the
  q90 corpus.)

- **`prefix_depth_probabilities` truncates an unordered set**, so it cannot express
  "any level of imposed sparsity". with scale-ordered rounds, truncating to depth *d* IS
  the *d*-th sparsity level, and the depth curriculum trains one model to be good at every
  rate — progressive decoding, learned.

- **there is no rate knob and no exact-at-full-support property.** a complete invertible
  transform gives both.

### where it sits

```
raster  --W-->  coefficients  --SRVQ-->  sparse support + values  --W^-1-->  reconstruction
                                                                              |
                                                          +-------------------+-------------------+
                                                          |                   |                   |
                                                       pixels             SDF fit             SVG fit
```

the codec's job moves from "compress pixels" to **"choose which coefficients survive"**.

that is the thesis, and it has an obvious null to beat: **top-k by magnitude**. that is
what a linear codec does, it is free, and a learned sparsifier is only interesting if it
beats it at equal sparsity — by keeping coefficients that matter semantically rather than
energetically. every experiment below reports against that baseline. if we cannot beat
magnitude-thresholding, the honest result is that we cannot beat magnitude-thresholding.

### the three families, and why all three

| family | orthogonality | arithmetic | invertible | taps | where it wins |
|---|---|---|---|---|---|
| **Haar** | orthogonal | integer, lifting | exact | 2 | hard edges, binary-ish content, cheapest |
| **CDF 5/3** | biorthogonal | integer, lifting | exact | 5/3 | JPEG2000 lossless mode; smooth + edges |
| **CDF 9/7** | biorthogonal | float | near-exact | 9/7 | JPEG2000 lossy mode; best energy compaction on continuous tone |

they are ablated rather than chosen because our own data no longer justifies a choice by
inspection. the renderer now emits three arms — a fractal-SDF gaussian field (energy at
every scale), a rotated checkerboard (regular high-frequency structure, aliasing, and
foreground no longer separable from background), and subpixel anti-aliasing (continuous
tone and chromatic fringing). picking Haar because "it's text, it's basically binary" is
the same bitter-lesson error as picking a tile size from Computer Modern's glyph
geometry, and the data exists specifically to make that error fail loudly.

### pseudocode

```
FORWARD (analysis), one level, separable:
    for each row:    lo, hi = lifting_predict_update(row, family)
    for each column: apply the same to lo and to hi
    -> subbands LL, LH, HL, HH   each half resolution in both axes
    recurse on LL for `levels` levels

    LL_n is the coarsest approximation; the (LH, HL, HH) triples are detail at each scale.

INVERSE (synthesis): run the lifting steps in reverse order with signs flipped.
    for Haar and CDF 5/3 with integer lifting this is EXACT.
    for CDF 9/7 it is exact in exact arithmetic; in float it is near-exact and the
    round-trip error must be MEASURED, not assumed.

SCALE-ORDERED ROUNDS:
    round r of SRVQ selects support within the subbands of decomposition level r,
    coarse to fine.  round 0 sees LL_n (few coefficients, most energy); the last round
    sees the finest detail bands.
    truncating after round d = keeping levels 0..d = a coarser reconstruction.
    THIS is what makes the depth curriculum mean something.

SUPPORT vs VALUE  -- an open question this document does not close:
    (a) codebook selects POSITIONS, true coefficient values are kept.
        rate = cost of describing the support. reconstruction at full support is exact.
    (b) codebook selects positions AND quantized values.
        rate = support + value bits. this is closer to a real codec and further from
        "recovers a sparse subset of ground truth wavelets".
    the phrasing of the spec reads as (a). (b) is what JPEG does. they are different
    problems with different rate accounting and they should not be conflated silently.
    DECIDE BEFORE IMPLEMENTING.
```

### reconstruction targets

pixels is the easy one and the least interesting. the other two are where "semantic"
acquires teeth, because a stroke that is thin in energy can be decisive for an outline:

- **SDF fit** — signed distance to the glyph outline. the standard GPU text
  representation; smooth, and it penalises topology errors that pixel MSE forgives.
- **SVG fit** — the true vector outlines. and we do not have to fit these post hoc: the
  renderer is LaTeX, so ground-truth outlines are available upstream of rasterisation.
  supervising against the real vector form rather than a rasterised proxy of it is a
  strictly stronger signal and we are currently throwing it away.

all three can be eval-only at first. only the pixel term needs to be in the training loss
on day one.

### what the ablation measures

for each family, at matched sparsity levels, against top-k-by-magnitude:

- reconstruction error in all three targets
- error conditioned on the recorded per-document render parameters (the renderer already
  records ~19 of them; the three new arms add theirs) — "which family handles the
  checkerboard" is a real question and pooling hides it
- round-trip error at FULL support, which is the invertibility check: Haar and CDF 5/3
  must be exact, CDF 9/7 must be reported not assumed
- whether the scale-ordered rounds actually populate — the first thing to establish on the
  current corpus is whether the later rounds are inert WITHOUT scale ordering, because if
  they stay inert WITH it then the problem was never the ordering

---

## build order

1. wildcard resolution + persistence, with the fixed-point test. no wavelets involved.
2. the three transforms, with exactness tests before anything learned touches them.
3. scale-ordered rounds in SRVQ, with the magnitude-thresholding baseline implemented
   FIRST so there is something to lose to.
4. the three-arm renderer.
5. only then, the ablation.

steps 2 and 3 are worthless without step 3's baseline, and step 5 is worthless without
step 4, because the family choice is only tested by data that contains structure at more
than one scale — which is what the three augmentation arms exist to supply.
