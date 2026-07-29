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
- A token-only decoder receives the scalar token stream, shared learned model
  state, and deterministic format metadata such as output shape. It receives
  no procedural generator parameters, encoder activations, per-example
  normalization scales, or other unreported side data.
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
| Rectangular token AE | Generalize the field interface to arbitrary rectangular rasters and compare one-token factorized vocabularies. The variable-support line ties learned coordinate analysis to its exact adjoint, names each sparse Cartesian-product row with one scalar ID, and trains variable token prefixes at 7/27/JPEG-Q2/JPEG-Q80-equivalent rates. V2 records the undercomplete coordinate-feature control; V3 removes that hard rank ceiling; V4 freezes the calibrated invertible coefficient scales after continuous EMA drove unused axes toward zero and made their inverse Jacobian dominate training. | `encoder_token_ae.py`, `decoder_token_ae.py`, `token_autoencoder.py`, `rectangular_field.py`; reusable tied basis and sparse VQ algebra in `src/dnn/modules/` | `dragon_views_token_ae_variable_support_v2.json`, `dragon_views_token_ae_variable_support_v3_full_rank.json`, `dragon_views_token_ae_variable_support_v4_frozen_scale.json` |
| Codex III | Establish the learned reversible-transform and one-row vocabulary checkpoint. A shared reversible transform maps Morton coefficients to ordinary continuous VQ vectors; each vector becomes one scalar token naming a factorized row whose private slices are read in parallel. | `encoder_codex_iii.py`, `decoder_codex_iii.py`, `codex_iii_lifting.py`, `vocab_codex_iii.py`, `intercode_iv.py` | `dragon_views_codex_iii_xl.json` |
| Codex IV / Intercode V / Decoder IV | Current scalable composition. A shared additive-coupling map uses learned, strictly causal routed sparse attention and learned sparse expert FFNs. Intercode V performs bounded conditioning and learned variable-support residual VQ. Every selected vector produces exactly one scalar token; token-only synthesis zero-fills the omitted suffix and runs the same coupling parameters through their exact algebraic inverse. | `encoder_iv.py`, `intercode_v.py`, `decoder_iv.py`, `codex_experiment.py`; reusable algebra in `src/dnn/modules/` | `dragon_views_codex_iv_xl.json` |
| Codex IV kernel 0 | Identity-backbone control for separating Intercode-V optimization from the routed sparse transform. Morton packing, vocabulary, losses, variable-rate curriculum, and strict evaluation are unchanged; only the reversible coupling stack is empty. | same IV/V/IV composition with `reversible.kernel=identity_v0` | `dragon_views_codex_iv_identity_v0.json` |
| Codex IV kernel 2 | Identity-initialized learned orthogonal control. Adjacent independently learnable Householder reflectors begin as exact identity; compact-WY panels stream the transform without constructing its dense matrix. Morton packing, Intercode V, rate curriculum, losses, and strict evaluation remain matched to kernels 0 and 1. | same IV/V/IV composition with `reversible.kernel=streamed_householder_v2` | `dragon_views_codex_iv_householder_v2.json` |

`codec/codex_experiment.py` is the common assembly layer. It wires the detached
analysis, vocabulary/intercode, and synthesis modules into rate-matched codec
objects used by the common train and evaluation harnesses.

## Codex IV / Intercode V / Decoder IV data flow

For a rectangular image field `x`:

```text
x
  -> coarse-to-fine Morton coefficients c
  -> shared reversible Codec-IV analysis A_theta(c)
       [causal learned routed sparse attention
        + learned sparse expert FFN inside additive couplings]
  -> feature-axis vector packing and requested prefix
  -> learned bounded Intercode-V coordinates z
  -> learned variable-support residual VQ
  -> one scalar categorical ID t per vector
  -> private factorized row slices E[t]
  -> learned parallel slice readout and Intercode-V inverse
  -> zero-padded vector prefix
  -> A_theta^-1
  -> coarse-to-fine Morton coefficients c'
  -> reconstructed rectangular field x'
```

The image boundary is exact and deliberately narrow. The common evaluator
calls `serializer.useful_serializer(image, levels)` once, yielding coefficient
bricks in coarse-to-fine Morton rank. It supplies the corresponding integer
ranks to the codec. On the other side it calls
`serializer.useful_deserializer(coefficients', shape, levels)`. Morton order
belongs to the physical coefficient serialization before analysis and after
synthesis. Token IDs have no separately imposed coarse/fine labels; their
useful prefix behavior follows from preserving the already ordered
coefficient stream through vector packing.

In routed sparse kernel 1, `A_theta` is a stack of additive coupling blocks.
Each learned coupling update projects its current half-state into a model
vector, applies RMS-preconditioned content-routed sparse dot-product
attention, writes that update into an unnormalized residual stream, applies
an RMS-preconditioned routed sparse low-rank expert FFN, and projects the
completed residual into a bounded source-relative coupling update. Attention
can gather only complete preceding blocks and never forms an `N x N` score
matrix. The FFN is positionwise. Consequently the learned update is causally
ordered, while the shared additive-coupling equations make synthesis the
exact algebraic inverse of analysis before and after every optimizer step.
Increasing the learned updater's capacity does not weaken that inverse.

Identity kernel 0 uses the same analysis/synthesis interfaces with an empty
coupling stack. It is not a proposed final codec. It is the exact control for
asking whether Intercode V and its loss learn smoothly before any sparse
backbone parameters are introduced.

Intercode V then applies an invertible bounded radial compander. Its residual
tokenizer learns both which
atom to select and whether each private slot is active. Every slot includes an
exact zero; support may vary from zero to the configured slot count. The
selected private delta slices are consumed in parallel by learned readout
maps. Their Cartesian row is named by one ordinary scalar integer ID. The
private row coordinates are an efficient implementation of `E[t]`, not extra
tokens and not a tuple serialized onto the public stream.

Token-only decoding calls `decode_ids(ids, morton_ordinals)`. Intercode V
reconstructs its learned units from model parameters, not from encoder output;
the decoder API accepts no per-example Intercode context. Morton ranks are
deterministic from the declared field shape. The procedural source of an
evaluation image, its latent geometry, and its rendering parameters never
enter the codec. The transmitted representation is therefore the scalar token
prefix, plus ordinary format metadata such as output shape and the shared
trained model.

The name “IV/V/IV” records the actual boundary: Codec-IV analysis, Intercode-V
tokenization, and Decoder-IV synthesis. It is not a four- or five-token
swizzle.

## Training and evaluation entry points

- `tools/train_codex_codecs.py` trains every control and supports rectangular
  curricula, batched prefix decoding, structural recovery losses, sparse basis
  losses, and retained trajectory checkpoints.
- `tools/train_codex_iii.py` is the variable-rate Codex III driver. It samples
  a logarithmic token-rate mixture with explicit upper-tail pressure and
  adjusts gradient accumulation from an online critical-batch estimate.
- `tools/train_codex_iv.py` runs the IV/V/IV composition through the same
  variable-rate, critical-batch, throughput, validation, and retained-
  trajectory protocol. A canonical run is:

  ```sh
  .venv/bin/python tools/train_codex_iv.py \
    --config configs/dragon_views_codex_iv_xl.json \
    --out runs/dragon_views_codex_iv_xl.jsonl \
    --ckpt runs/dragon_views_codex_iv_xl.pt \
    --device cuda:0 \
    --minutes <budget> \
    --bf16
  ```

  The trainer writes the final checkpoint, a `.best` checkpoint, and
  wallclock-uniform snapshots in an attempt-specific directory beneath
  `runs/dragon_views_codex_iv_xl.pt.trajectory/`.
- `tools/eval_codex_codecs.py` is the strict common checkpoint evaluator.
- `tools/eval_codec_trajectory.py` evaluates optimization trajectories rather
  than selecting one anecdotal checkpoint.
- `tools/eval_render_strips.py` applies the same strict metrics to historical
  renders.
- `tools/compare_strict_codec_evals.py` produces comparison figures.

See `docs/strict-codec-evaluation.md` for the mandatory colour-distribution,
histogram-conditioning, SDF, vector-contour, and filled-volume evidence
contract.

The modern training entry points enforce that contract transactionally. Raw
JSONL is written to a private pending path while optimization runs. Once the
training worker exits and releases the accelerator, every retained checkpoint
is evaluated and rendered into a fresh attempt directory beneath the
gitignored `figures/training_evidence/` tree (or a gitignored `--evidence-dir`
beneath `figures/`). The requested `--out` file is atomically published only
after the trajectory JSON, colour/SDF evidence PNGs, contour SVGs, and summary
figures have all been verified and attached to the terminal `phase: "final"`
row. A failed or interrupted evidence pass therefore cannot leave a new run
that looks like completed training telemetry.
Published telemetry is immutable at the entry point: `--out` must name a fresh
path, so an older completed run cannot be silently relabelled by a failed
replacement attempt.

The archived `tools/diloco_dragon_views.py` uses a different raw distributed
checkpoint format and is refused before distributed initialization. It cannot
emit new codec telemetry until it is ported through the same strict rendered-
trajectory transaction.
