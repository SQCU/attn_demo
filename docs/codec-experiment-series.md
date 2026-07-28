# Codec experiment series

This directory is a sequence of field-to-coefficient-to-token autoencoding
experiments. The shared question is whether a learned codec can begin from an
exactly invertible and well-conditioned continuous map, preserve useful
coarse-to-fine coefficient prefixes, and then learn a terse categorical
bottleneck without collapsing into black, white, or unconditional image
outputs.

The data source is intentionally treated only as rendered image fields. Codec
code must not depend on its procedural origin. Rectangular images and aspect
ratios from 1:4 through 4:1 are first-class inputs.

## Invariants

- Coefficients on both physical sides of the bottleneck are serialized in
  coarse-to-fine Morton rank.
- Token positions and token IDs do not inherit a fake coarse/fine semantics.
- One public token is one scalar categorical ID.
- A factorized embedding row such as `E = C B` is an efficient implementation
  of one large VQ matrix, not several hidden public tokens.
- Encoder and decoder continuous maps are tied algebraic inverses wherever the
  experiment claims an exact initialization.
- Quantization uses finite, bounded code vectors and a differentiable or
  straight-through categorical selection path.
- Evaluation covers multiple token prefixes and multiple optimization
  checkpoints.

## Lineage

| Scheme | Purpose | Analysis / synthesis | Configuration |
| --- | --- | --- | --- |
| Codex I | Establish the exact causal-innovation baseline. Its learned predictor emits innovations and the paired decoder performs the exact serial algebraic inverse. | `encoder_codex_i.py`, `decoder_codex_i.py` | `dragon_views_codex_i.json` |
| Codex I scan | Remove the serial inverse bottleneck with logarithmic-depth affine causal scan lifting while preserving exact analysis/synthesis. | `encoder_codex_i_scan.py`, `decoder_codex_i_scan.py`, `affine_scan.py` | `dragon_views_codex_i_scan.json` |
| Codex II | Test full-dimensional non-causal attention lifting with an exact inverse around a factorized vector quantizer. | `encoder_codex_ii.py`, `decoder_codex_ii.py`, `linear_attention.py` | `dragon_views_codex_ii.json` |
| Codex II Householder | Positive control initialized from a global orthogonal basis. It demonstrated that useful coarse and fine approximations can exist immediately, but its data-derived basis is deliberately not the final learned solution. | `encoder_codex_ii_householder.py`, `decoder_codex_ii_householder.py`, `householder_basis.py` | constructed by the common trainer |
| Codex II Morton | Replace the fixed positive control with a learned global field basis, tied Morton-addressed synthesis, learned token frames, and an optional sparse attention/MoE coefficient refiner. | `encoder_codex_ii_morton.py`, `decoder_codex_ii_morton.py`, `sparse_coefficient_refiner.py` | `dragon_views_codex_ii_morton.json`, `dragon_views_codex_ii_morton_xl.json` |
| Rectangular token AE | Generalize the field interface to arbitrary rectangular rasters and compare several one-token factorized vocabularies, including lookup-free scalar/binary and routed NVFP4 experiments. | `encoder_token_ae.py`, `decoder_token_ae.py`, `token_autoencoder.py`, `rectangular_field.py`, `tied_field_basis.py` | `dragon_views_token_ae.json`, `dragon_views_token_ae_routed_nvfp4.json` |
| Codex III | Current scalable design. A shared reversible transform maps Morton coefficients to ordinary continuous VQ vectors. Each vector becomes one scalar token naming one variable-support sparse row. The decoder reads the row's private delta slices in parallel, reverses a bounded radial intercode, zero-pads omitted vector suffixes, and applies the exact tied inverse back to Morton coefficients. | `encoder_codex_iii.py`, `decoder_codex_iii.py`, `codex_iii_lifting.py`, `vocab_codex_iii.py`, `intercode_iv.py` | `dragon_views_codex_iii_xl.json` |

`codec/codex_experiment.py` is the common assembly layer. It wires the detached
analysis, vocabulary/intercode, and synthesis modules into rate-matched codec
objects used by the common train and evaluation harnesses.

## Codex III data flow

For a rectangular image field `x`:

```text
x
  -> coarse-to-fine Morton coefficients c
  -> shared reversible analysis A_theta(c)
  -> bounded Intercode-IV vectors z
  -> learned variable-support VQ row IDs t
  -> private factorized row slices E[t]
  -> learned parallel slice readout z'
  -> Intercode-IV inverse
  -> zero-padded vector prefix
  -> A_theta^-1
  -> coarse-to-fine Morton coefficients c'
  -> reconstructed rectangular field x'
```

The scalar token is not a mixed-radix tuple exposed to the model. Internally,
the huge categorical embedding matrix is applied through sparse private row
coordinates. Every sparse slot has an exact zero candidate, so support ranges
from zero through the configured maximum and is selected by a learned router;
there is no fixed top-k support rule.

Intercode IV supplies shared per-position/per-axis units, learned orthogonal
frames, bounded radial log/square-root companding, and an analytic inverse.
Those units are model state, not per-example side information. Its packed
delta readout is identity-initialized so it exactly reproduces the earlier
parallel tuple readout before learning a more expressive map.

## Training and evaluation entry points

- `tools/train_codex_codecs.py` trains every control and supports rectangular
  curricula, batched prefix decoding, structural recovery losses, sparse basis
  losses, and retained trajectory checkpoints.
- `tools/train_codex_iii.py` is the variable-rate Codex III driver. It samples
  a logarithmic token-rate mixture with explicit upper-tail pressure and
  adjusts gradient accumulation from an online critical-batch estimate.
- `tools/eval_codex_codecs.py` is the strict common checkpoint evaluator.
- `tools/eval_codec_trajectory.py` evaluates optimization trajectories rather
  than selecting one anecdotal checkpoint.
- `tools/eval_render_strips.py` applies the same strict metrics to historical
  renders.
- `tools/compare_strict_codec_evals.py` produces comparison figures.

See `docs/strict-codec-evaluation.md` for the mandatory colour-distribution,
histogram-conditioning, SDF, vector-contour, and filled-volume evidence
contract.
