# Codex room

## What is implemented

`codexroom` is independent of `codec`; it imports only the project config loader and the
required external transformer primitives. No existing project file was edited.

- `pack_fields()` consumes `SparseField.bricks` in their existing Morton order. Documents
  are concatenated, identified by integer document IDs, and followed by one
  block-multiple `PAD_DOC` suffix. Documents are never stacked or padded to a document
  maximum.
- `build_layout()` constructs the shifted prediction rows for the three causal models.
  Non-transmitted BOS contexts price the first symbol instead of silently dropping it.
- `build_codec_masks()` is called before the model forward. It produces document-isolated
  causal and rectangular cross-attention `BlockMask` objects from `flex_masks` block
  bounds. `MaskPolicy(window, full_every)` is caller-owned and supports all-full, all-local,
  and local-with-periodic-full schedules without changing model code.
- Every causal block is an imported `PreNormDenseTransformerBlock` containing imported
  `GatedAttention`, `DCAttentionLayer`, `RMSNorm`, and `SwiGLUFFN`. The container calls the
  imported block's residual methods directly so it can pass explicit positions into DCA.
  Causal DCA configs have `rope_dims=[head_dim // 2]`; RoPE is executed, not merely
  configured.
- `SimVQ` has a seeded frozen random buffer, one learned bias-free linear
  reparameterisation, nearest-code selection, residual stages, and straight-through
  stage vectors. Its codebook-side loss is the sum of
  `||stop_gradient(stage_query) - chosen||^2` over active stages. There is no EMA,
  dead-code restart, or commitment term.
- The render path receives only ordinal queries and the z-side vectors. It shares the
  lifted z vectors with the bits decoder but never receives x values or decoder x hidden
  states.

The codelength columns are sums, not means:

```text
L_E  diagonal-Gaussian bits for every x position under [BOS ; x]
L_R  categorical bits for every active residual code ID under [BOS ; residual IDs]
L_D  diagonal-Gaussian bits for every x position under [BOS ; z ; x]

transmitted_bits = L_R + L_D
```

For `L_E`, the BOS row predicts the first brick and the hidden row for `x_i` predicts
`x_{i+1}`. For `L_D`, the final z row predicts the first brick; when z is empty, the BOS
row does. Every later brick is predicted at the preceding x row. The Gaussian heads emit
one mean and positive sigma per brick coefficient and position. `LossColumns` includes
both scalar sums and per-document sums.

A base z token is one residual-quantized vector. Budget truncation therefore counts base
z tokens. Its residual IDs are serialized token-major and stage-minor for `L_R`, so a
token kept at `s` stages costs `s` categorical symbols and its decoder/render vector is
the straight-through sum of those `s` chosen vectors. This prices every residual stage
while preserving the configured meaning of `codebook.tokens` as the stream-length
budget.

The random training plan is a pure function of `(seed, document ordinal)`. Each document
gets its own log-uniform z budget and its own residual-stage prefix. A newly seeded local
CPU generator is used for each document; there is no mutable generator in the batcher or
model.

## Morton position choice

Uniformly weighted ordinal bits do not expose scale. `MortonTreePosition` groups the
interleaved ordinal bits by k-tree level. The coarsest active group has fixed gain 1, the
next finer group gain 1/2, then 1/4, and so on. The active depth is derived from
`SparseField.total_bricks` and the `2**k` branching factor. Learned weights still choose
what to do with each bit, but their inputs now name scale explicitly.

For non-power-of-two grids, `SparseField.ordinals` are ranks in the restricted Morton
walk rather than unrestricted Morton codes. The same level weighting is consequently an
ordinal-tree approximation at missing-cell seams; it does not claim to reconstruct
coordinates that are absent from the `SparseField` interface.

## Config discipline

`codexroom.spec.load()` calls `codec.spec.load()` on `configs/codec.json` by default and
checks the fields used by this package. No config key was added.

`MaskPolicy.window` and `MaskPolicy.full_every` are runtime caller choices rather than
new config fields because the online-mask homotopy owns those values and changes them
during training. The homotopy, certificates, and indexer training are intentionally not
implemented.

The existing `reserved.stop`, `reserved.prune`, and `reserved.content` values are not used.
Stream length and residual depth are caller-owned layout operands, so this implementation
does not insert in-band stop/prune codes or remove entries from the SimVQ table.

Morton ordinals, field support, the selected z budget, and selected residual depth are
conditioning information supplied by the caller. The reported codelengths price all x
coefficient values and all transmitted residual IDs given that information; they do not
price a separate support/geometry header.

## What ran

All commands used `/Users/mdot/de-fault-transformer/.venv/bin/python` with
`/Users/mdot/attn_demo` first on `sys.path`. The environment reports Torch `2.13.0`,
no CUDA, and no MPS.

- `ast.parse` succeeded for all 11 Python files.
- Package import and project-config loading succeeded.
- Two-document ragged layout checks succeeded, including deterministic per-document
  random draws, selected causal/cross-mask predicate checks, and exact equality between
  scalar codelengths and sums of their per-document columns.
- A standalone SimVQ backward check reached the encoder query through the
  straight-through vectors, reached `reparameterise.weight` through the codebook-side
  term, and left the frozen table without a gradient.
- `lint_mask_traffic.py --files codexroom/masks.py` reported zero findings.
- The dynamic `AllocationAudit` passed while building full, local, periodic-full, and
  rectangular masks for sequence lengths 128/256/512. Its largest observed tensor was
  `(512,) = 512` elements; no token-by-token mask tensor was allocated.
- Eager inference handled a mixed ragged batch in which one document had empty z and
  another had two z tokens. The empty document had exactly zero `L_R` bits and a valid
  unconditional `L_D`.

The requested Dragon smoke used `DragonSheet`, side 32, brick `(8, 8, 8)`,
`fullcoeffs`, two wavelet levels, and the unmodified project model config:

```text
bricks                 64
coefficients/brick     512
sampled z budget       30
active residual stages 4
priced residual IDs    120
L_E bits               62106.87109375
L_R bits               1121.017822265625
L_D bits               59654.09765625
transmitted bits       60775.1171875
render MSE             0.4699966311454773
SimVQ codebook loss    2120.03857421875
```

A second inference packed all three imagespaces of the same Dragon as three documents:

```text
imagespace lengths     fullcoeffs=64, lowfloornoise=64, budgetpresparsified=55
sampled z budgets      [30, 2, 3]
residual stages        [4, 1, 4]
priced residual IDs    134
transmitted bits/doc   [60782.098, 59834.488, 52087.934]
forward time           0.522 s
```

The smoke uses two wavelet levels because an 8-wide brick has two useful recursive
coarse/fine splits in the existing Dragon codec smoke. `field.levels` is not a model
hyperparameter here: the model consumes an already transformed `SparseField`.

## What broke in this environment

### Eager FlexAttention warning

BlockMask construction itself works under Torch 2.13. Eager attention emits this exact
warning once:

```text
/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/attention/flex_attention.py:2481: UserWarning: flex_attention called without torch.compile() - this will use an unfused implementation that materializes the full scores matrix instead of generating a fused kernel.

SOLUTION: Use torch.compile(flex_attention)(...)

If you want to debug your score_mod/mask_mod, you can set:
torch.nn.attention.flex_attention._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = True

This will allow you to use print statements or breakpoints. Note: This doesn't work with the backwards pass and may produce incorrect results.
```

The package never creates a dense mask; this warning concerns Torch's eager attention
score implementation. The successful mask allocation audit above covers descriptor
construction.

### Full-model backward on CPU

The standalone quantizer backward works, but a full training backward cannot enter
Torch 2.13 FlexAttention on this CPU-only host. Exact traceback:

```text
Traceback (most recent call last):
  File "<stdin>", line 6, in <module>
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/attn_demo/codexroom/model.py", line 303, in forward
    encoder_hidden = self.encoder(
                     ^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/attn_demo/codexroom/blocks.py", line 48, in forward
    attended = layer.attention(
               ^^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/src/de_fault_transformer/gated_attention.py", line 26, in forward
    attn_out = self.attention(x, **kwargs)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1778, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1789, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/dc_attention/layer.py", line 6409, in forward
    out = self._attend(
          ^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/dc_attention/layer.py", line 2620, in _attend
    return flex_attention(
           ^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/dc_attention/flex.py", line 44, in attend
    return flex_attention(
           ^^^^^^^^^^^^^^^
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/attention/flex_attention.py", line 2318, in flex_attention
    _validate_device(query, key, value)
  File "/Users/mdot/de-fault-transformer/.venv/lib/python3.12/site-packages/torch/nn/attention/flex_attention.py", line 2082, in _validate_device
    raise NotImplementedError(
NotImplementedError: FlexAttention does not support backward on CPU. Please set the input requires_grad to False or use another device.
```

### Compiled CPU FlexAttention

A direct compile first requires DCA's fused projection residency to be prepared. After an
eager warm-up prepared it, compilation reached FlexAttention lowering and ended with this
exact terminal exception:

```text
torch._inductor.exc.InductorError: LoweringException: NotImplementedError: torch.compile on current platform is not supported for CPU.
  target: flex_attention
```

The generated Inductor diagnostic expands the full tensor IR and was about 90,000
characters; the exception above is its unmodified terminal message. No dependency,
DCA, project mask, or project config file was patched for either limitation.
