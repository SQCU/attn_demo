# LogSNRCat replication RCA — 2026-07-31

## Runtime retirement — 2026-08-22

The fixed-channel LogSNRCat executable runtime, its training and checkpoint
evaluation entry points, and their configurations were retired on 2026-08-22.
This RCA and the comparison tools remain as historical evidence only. Existing
LogSNRCat checkpoints are not executable in the current repository.

## Finding

`src/dnn/modules/logsnrcat_ablation.py` is not a faithful replication of
SQCU/logsnrcat at commit `f990fd99214840fba39be3bdc977095d9e26b39e`.
Calling it a reference implementation was incorrect.  It is a separate codec
which retained several nouns from the source design while changing the
optimization problem and important layer algebra.

The proximate process failure was that the port was named and interpreted as a
reference before the upstream executable had been run as a control.  Conceptual
similarity was treated as behavioral equivalence.  Compilation, throughput and
coefficient-I/O work then continued without a gate requiring the alleged
reference to demonstrate input-conditioned reconstruction.  This permitted an
input-independent circuit to remain labelled as a replication.

DFT/DCA, ragged coefficient documents, mask-mod construction and sparse FFNs
are not themselves explanations for the failure.  The relevant questions are
whether the instantiated layer graph, masks, optimization schedule and loss
match the control, and whether the result reconstructs its particular input.

## Executed upstream control

The exact upstream source was checked out at:

```
f990fd99214840fba39be3bdc977095d9e26b39e
```

The repository's own entry point and `configs/sparse_ae_swiglu.toml` were run
with `uv`.  The unavailable, out-of-repository `sprite_atlas` dataset stanza was
omitted; the model, optimizer, AE training loop and the remaining upstream data
generators were unchanged.  The effective command was:

```
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled uv run python -u main.py \
  <(sed -n '1,310p' configs/sparse_ae_swiglu.toml)
```

The run completed all 1,000 AE optimizer steps in about 77 seconds before a
post-training sprite-atlas-only sensitivity report encountered the same absent
external dataset.  Its saved AE history and round-trip renders were complete.

Selected upstream trajectory values:

| step | MSE | active `k` |
|---:|---:|---:|
| 0 | 0.68569 | 32 |
| 10 | 0.37684 | 30 |
| 50 | 0.14464 | 25 |
| 100 | 0.04390 | 19 |
| 250 | 0.01992 | 9 |
| 500 | 0.01233 | 9 |
| 999 | 0.01064 | 9 |

The saved 128-pixel round-trip report gave first-pass MSE `0.02139` and
round-trip MSE `0.02197` over its plotted examples.

## Collapse gate

`codec/collapse_metrics.py` now measures target-to-reconstruction occupied-bin
KL in luminance plus joint red-minus-green/blue-minus-green support.  Target
mass assigned to a bin missing from the reconstruction pays `-log(epsilon)`.
The acceptance margin is the smaller of:

1. normalized improvement over an exact-black reconstruction of the target;
2. normalized improvement over pairing the reconstruction with a different
   target.

Thus black output fails the first comparison, while colorful but unconditional
noise fails the second.  This is a direct hyperplane between reconstruction
behavior and the two collapse modes, not a proxy based on MSE magnitude.

The exact upstream round-trip grid and all local checkpoint renders were scored
through the same terminal CPU export implementation:

| codec | support KL ↓ | black recovery ↑ | input conditioning ↑ | joint gate ↑ | collapsed views ↓ |
|---|---:|---:|---:|---:|---:|
| exact upstream LogSNRCat | 8.543 | +0.759 | +0.637 | +0.627 | 0% |
| Morton block VQ+BPE, initial | 3.731 | +0.881 | +0.679 | +0.669 | 0% |
| Morton block VQ+BPE, final | 3.596 | +0.885 | +0.726 | +0.716 | 0% |
| local plane port, initial | 28.624 | +0.084 | -0.002 | -0.012 | 50% |
| local plane port, final | 28.162 | +0.099 | +0.001 | -0.009 | 50% |
| local Morton port, initial | 28.284 | +0.095 | -0.003 | -0.013 | 50% |
| local Morton port, final | 28.069 | +0.102 | +0.001 | -0.009 | 50% |
| MPSAE, initial | 18.028 | +0.424 | -0.003 | -0.013 | 50% |
| MPSAE, final | 17.705 | +0.434 | -0.002 | -0.012 | 50% |

The local ports move slightly away from exact black but do not become
input-conditioned.  Their paired and mismatched-target support errors are
effectively equal.  MPSAE emits more color energy but is likewise
input-independent under this gate.

The complete local evidence is written beneath the gitignored directories:

```
figures/training_evidence/upstream_logsnrcat_exact_f990fd9/
figures/training_evidence/collapse_gate_reference_comparison/
```

## Source-level differences that invalidate the reference label

1. **Residual levels are independent upstream and shared locally.**  Upstream
   constructs a distinct encoder and decoder for every residual level.  The
   local port reuses one encoder backbone, decoder backbone, embedding and pair
   of output heads for all seven levels.  The same decoder bias and readout are
   consequently added repeatedly, and residual levels cannot independently
   specialize as in the source program.

2. **The upstream sparsity curriculum was removed.**  The executed control
   anneals active coordinates from `k=32` to `k=9` over 250 optimizer steps.
   The local port starts and remains at `k=9`.  It therefore begins with the
   final discrete support restriction instead of the source's dense-gradient
   acquisition phase.

3. **Attention geometry is different.**  The control uses its configured
   alternating `gemma_bigbird` masks: two-dimensional patch adjacency plus
   global register paths.  The local plane port supplies packed one-dimensional
   positions to a windowed DFT call; the Morton port applies the same mechanism
   causally.  DFT/DCA can express mask-defined ragged execution, but the source
   mask was not actually expressed by the local call.

4. **The supervised objective is different.**  Because the upstream loss
   schedule is enabled, its loss factory applies scheduled MSE/BCE to every
   cumulative level reconstruction.  The local trainer instead supervises
   levels 1, 3 and 7 with coefficient Charbonnier plus document mean, RMS and
   covariance terms.  That may be a later coefficient-domain ablation; it is
   not the upstream reference objective.

5. **The optimizer timebase is different by orders of magnitude.**  Upstream
   uses its AE OneCycle schedule at `3e-4`, warming over about 100 of the 1,000
   optimizer steps.  The local trainer warms over 16,384 examples.  Its
   ten-minute runs ended after only 79–84 optimizer steps and 332–352 examples,
   at learning rates `6.08e-6` and `6.45e-6`.  Their logged losses fluctuate
   around `0.75` without a descending trajectory.  This does not explain or
   excuse an allblack initial circuit; it proves that the comparison did not
   exercise an analogous optimization schedule.

6. **The coefficient cast changes the source task without an equivalent
   normalization contract.**  Upstream trains its scheduled pixel-domain loss
   on values in its declared image range.  The local model consumes Mallat
   coefficient patches directly, but neither copies an upstream normalization
   nor states an invertible coefficient-domain replacement.  This is another
   ablation which must be isolated after the upstream-equivalent learned map is
   demonstrated, not silently included in a reference result.

7. **The local support selector did not learn.**  The stored
   `sparsity.dimension_logits` are bit-identical between initial and final
   checkpoints.  The current top-k STE only differentiates logits already
   selected by top-k; it gives excluded coordinates no counterfactual route to
   enter the support.  The missing upstream `k=32 -> 9` curriculum makes this
   frozen-support behavior especially damaging.

The earlier claim that the local task demanded recovery of an unseen 95%
suffix was also incorrect.  `prepare_morton_prefix_autoencoding` scores the same
Morton prefix it exposes and `select_coefficient_target_prefix` slices decoder
output to that target.  The full public geometry is zero-filled only for model
framing.  Whether processing that large zero suffix is desirable is a separate
efficiency and mask-semantics question; it is not an information-theoretic
impossibility in the recorded loss.

## Correct comparison order

The next implementation comparison has a strict dependency order:

1. retain the exact upstream executable and collapse-gate result as the control;
2. reproduce its independent residual modules, `k` curriculum, mask geometry,
   loss and optimizer timebase while changing only the coefficient-document
   boundary;
3. require positive input-conditioned collapse margin at initialization and
   throughout finite optimization, plus descent comparable by optimizer step
   and wall clock;
4. change only plane serialization to Morton serialization and causality;
5. transfer only regressions isolated by those two controls to MPSAE.

No implementation may be called a LogSNRCat reference again merely because it
contains binary FSQ, Haar/amplitude paths and a neighbor head.

## Corrected coefficient ports

Commit `292ec97` replaces the defective control flow with two explicitly named
coefficient-domain variations.  The exact upstream executable remains the
reference; these ports deliberately retain the repository's coefficient data
type and DFT/DCA execution.

Their end-to-end data flow is now:

1. The data library samples a heterogeneous dragon field, produces Mallat
   coefficient bricks, selects the configured Morton prefix, and zero-fills the
   unstreamed public geometry used for model framing.  The scored target is the
   same selected prefix; no unseen suffix is demanded by the loss.
2. `coefficient_patches` casts that coefficient field into 16-by-16 patch rows.
   The plane control keeps plane patch order.  The Morton variation permutes
   only these center rows into Morton order.
3. Every residual level owns an independent encoder.  Raw signed coefficient
   patches and their Haar analysis are projected in parallel, concatenated,
   and transformed by that level's DFT backbone.
4. Separate frequency and amplitude heads emit 128 FSQ logits.  Binary FSQ
   maps them to signed codes.  Training begins with 32 active coordinates and
   exponentially anneals toward 9 over 250 optimizer updates, matching the
   source curriculum instead of installing the final hard support at step zero.
5. Every residual level owns an independent decoder embedding, backbone,
   neighbor SwiGLU and pair of output heads.  The frequency head is inverse-Haar
   transformed and added to the direct amplitude head.
6. The decoded contribution is added to the cumulative reconstruction; later
   encoders receive a detached residual scaled by two.  This restores the
   source program's independently learnable residual stages.
7. Training applies cumulative MSE to all seven signed-coefficient prefix
   reconstructions.  Pixel BCE is not applied to signed coefficients.  The
   optimizer uses the source-scale `3e-4` OneCycle timebase starting at `3e-5`,
   rather than warming for 16,384 examples at ineffective BF16 update sizes.
8. The plane control uses noncausal attention.  The Morton variation differs at
   the intended center serialization boundary and uses causal attention.  The
   decoder boundary is exercised through public binary codes during every
   checkpoint evaluation.

### Ten-minute results

Both variants began on the failed side of the strict collapse gate and crossed
it during finite optimization.

| measure | plane noncausal | Morton causal |
|---|---:|---:|
| wall-clock training | 600.01 s | 603.73 s |
| optimizer updates | 213 | 173 |
| images seen | 1,104 | 1,148 |
| first-10 mean training loss | 5.781 | 5.780 |
| last-10 mean training loss | 0.851 | 0.824 |
| final active dimensions | 11 | 13 |
| median steady observed images/s | 7.43 | 7.48 |
| maximum observed images/s | 8.45 | 8.24 |

At the final rate nearest 6,000 payload bytes:

| held-out measure | plane, 4,671 B | Morton, 5,519 B |
|---|---:|---:|
| support KL ↓ | 6.861 | 5.519 |
| recovery from exact black ↑ | +0.779 | +0.822 |
| paired-input conditioning ↑ | +0.443 | +0.569 |
| strict joint gate margin ↑ | +0.433 | +0.559 |
| spatial correlation ↑ | +0.126 | +0.109 |
| chroma spatial correlation ↑ | +0.099 | +0.097 |
| color-histogram W1 ↓ | 0.109 | 0.093 |
| SDF/SVG transport ↓ | 0.190 | 0.175 |

At their complete seven-level streams, plane reaches spatial/chroma correlation
`0.191/0.178`; Morton reaches `0.184/0.184`.  These results remain below the
Morton block VQ+BPE control, but they are input-conditioned image codecs rather
than allblack circuits.  The trajectory and literal render evidence are under:

```
figures/training_evidence/logsnrcat_plane_source_equivalent/
figures/training_evidence/logsnrcat_morton_source_equivalent/
figures/training_evidence/logsnrcat_source_equivalent_comparison/
figures/training_evidence/logsnrcat_corrected_collapse_comparison/
```
