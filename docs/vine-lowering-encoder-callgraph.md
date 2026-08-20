# Vine lowering of the image-encoder call graph

Date: 2026-08-17. Vine compiler pinned at `third_party/vine` =
VineLang/vine `e459270bcbc05f69d22911ba00b13e682adb2f00` (2026-08-02).

## What this is

The static call graph of the SIT image-encoder kernel set (root
`codec.sit_capacity_execution:execute_sit_with_capacity_growth`, the same
walk `tools/report_encoder_callgraph_loc.py` reports) is re-expressed as a
Vine program and pushed through the Vine compiler front end. The dump records
what Vine's resolver inferred (typed TIR) and what the distiller lowered it
to (VIR stacked-flow-graph: layers, interfaces, stages, steps, ports, wires,
local flex), before and after the normalizer/analyzer.

Pipeline:

```text
tools/report_encoder_callgraph_loc.py    symbol-resolution library (CLI retired; the emitter imports it — the ast-only call graph, 138 fns / 164 edges, now emerges from the emit stage)
  -> tools/emit_encoder_callgraph_vine.py
       fn per Python function, param/return types = Vine image of the
       annotations; NamedTuple -> struct* over an object; other classes and
       external names -> opaque struct*(N32); one call per static edge with
       same-typed locals as arguments and inference holes `_` elsewhere
  -> figures/vine_lowering/encoder_callgraph/encoder_callgraph.vi   (+ .manifest.json)
  -> tools/vine_lowering  (Rust; Compiler::check + Hooks::distill capture)
  -> figures/vine_lowering/encoder_callgraph/encoder_callgraph.lowering.json
```

Reproduce:

```sh
git submodule update --init third_party/vine
(cd tools/vine_lowering && cargo build --release)     # nightly-2025-11-11 via rust-toolchain.toml
.venv/bin/python tools/emit_encoder_callgraph_vine.py
tools/vine_lowering/target/release/vine-lowering-dump \
  figures/vine_lowering/encoder_callgraph/encoder_callgraph.vi \
  --out figures/vine_lowering/encoder_callgraph/encoder_callgraph.lowering.json
```

`vine-lowering-dump` accepts any Vine module (`--all-fragments` also dumps
the 935 root-library fragments; `--root` overrides the standard library
path). Type structure is recovered from Vine's rendered type syntax because
`Types::kind` is crate-private; the parser covers every form `Types::show`
prints (`~`, `?N`, `_`, tuples, objects, `&`, `.key`, `fn path`, closures,
`Name[params]`, `if const`, `!`, `??`).

## Encoding decisions (see the manifest for the full ledger)

- 43 NamedTuple classes became object structs; 25 other classes and every
  external annotation (`torch.Tensor`, `BlockMask`, `dtype`, ...) became
  opaque handles; 8 `A | B` unions took their first alternative.
- `int`→`N32`, `float`→`F32`, `bool`→`Bool`, `str`→`String`, `X | None`→
  `Option[X]`, `list/Sequence/...`→`List[X]`, `dict[K, V]`→`List[(K, V)]`,
  `tuple[...]`→tuple. Zero annotations were left unmapped.
- Every struct derives `Default` so a hole `_` lowers to a `Default::default`
  const whose type Vine must infer from the callee signature or the return
  type. 338 of the 872 call arguments are holes; 671 are typed local reads.
- The main-module program compiles with 0 errors and 784 warnings (all
  "unused variable": params and call results that no later edge consumes).

## Headline structure

Scope: 139 fragments (138 kernel-set fns + `main`) out of 1074 in the
compilation unit; 77 main-module structs.

| measure | value |
| --- | --- |
| TIR expressions / patterns / locals | 1344 / 928 / 927 |
| TIR expr kinds | Local 671, Hole 338, Call 166, Let 165, +4 |
| static call rels | 166 (164 edges + 2 root calls from `main`) |
| distilled VIR | 139 layers, 139 interfaces, 139 stages, 2550 steps |
| final VIR | 0 layers (normalizer flattens), 139 Unconditional interfaces, 2550 steps, 2247 wires, 4494 wire ports |
| final step kinds | BarrierWrite 1065, Read 670, Const 338, Call 167, Link 165, ReadBarrier 139, ReadWrite 2, Ref 2, Composite 1, String 1 |
| local flex | every VIR local carries `Fork::fork` and `Drop::drop` rels (all types are `*`) |
| type constructors (as written) | nominal 3435, tuple 186, ref 2 |
| type constructors (structs expanded) | nominal 44538, object 1889, tuple 314, inverse 128, ref 2 |
| max type depth as written / expanded | 4 / 12 |
| max object width | 44 (`CountedEpsilonZTCRouteWorkspace`) |

Because the mirror has no branches or loops, distilled and final VIR agree
step-for-step; the analyzer only assigns interface effect variables
(`interior`/`exterior`) and the normalizer drops the one-layer nesting.

Deepest struct closures (depth once nominal contents are inlined):

| struct | written depth | expanded depth | expanded nodes | max width |
| --- | --- | --- | --- | --- |
| `SparseMultiLODForward` | 2 | 11 | 410 | 32 |
| `SparseMultiLODAuxiliaryStates` | 2 | 9 | 235 | 32 |
| `SparseMultiLODExecutionWorkspace` | 2 | 8 | 808 | 44 |
| `EpsilonZTCFieldEstimate` | 2 | 7 | 35 | 8 |
| `PackedCausalTransformerWorkspace` | 3 | 6 | 11 | 3 |
| `SparseCoefficientAutoencodingBatch` | 2 | 5 | 239 | 37 |
| `CountedEpsilonZTCRouteWorkspace` | 2 | 5 | 135 | 44 |

Largest fragments by lowered steps: `ContinuousSpectralImageTokenizer.forward`
(154 TIR exprs → 175 steps, 159 wires, 20 locals, 15 calls, 53 holes; return
type expands to depth 12 / 411 nodes), `sample_counted_epsilon_ztc_carrier`
(98 steps), `allocate_execution_workspace` (98), `EpsilonZTCFieldRVQ.forward_counted`
(92), `_decode_backbone` (71), `_join_policy_targets` (66).

Per-fragment expanded type depth histogram (fragments): 1:1, 2:33, 3:23,
4:42, 5:10, 6:13, 7:9, 8:1, 9:4, 10:1, 12:2.

## Where each field of the JSON comes from

- `structs[*]`: `Signatures.structs` content types + parsed features.
- `fragments[*].signature` / `tir`: `Fragment.tir` (params, body, locals,
  closures, fn/const rels); `expr_types` lists every expression's kind,
  depth, and rendered inferred type.
- `fragments[*].vir_distilled`: the `Vir` handed to `Hooks::distill`, i.e.
  the distiller's output before normalization.
- `fragments[*].vir_final`: `Compiler.vir` after normalizer + analyzer.
- Step/interface/header/port kinds mirror `structures/vir.rs` variant names.

## Control-flow mirror (`encoder_callgraph_cf.*`)

The default emitter mode now walks each function body in evaluation order
and mirrors its control flow around the call sites (`--flat` reproduces the
edge-only program above): `if`/`match`/`try` → Vine `if` on a `Bool` hole,
`for`/`while`/comprehensions → Vine `for _ in _[List[N32]]` / `while`,
`return`/`raise` → `return _`, `break`/`continue` kept, `let` results scoped
to their Vine block. Constructs found in the 137 reachable bodies: if 48,
if‑expression 15, short‑circuit 10, for 10, comprehension loops 13, while 1,
return 11 (non‑tail), raise 17, continue 1; 212 call sites over 163 static
edges. Compiles with 0 errors.

| measure | flat | control flow |
| --- | --- | --- |
| TIR exprs | 1344 | 2137 (If 73, For 23, While 1, Return 28, Continue 1, Seq 91) |
| distilled: layers / interfaces / stages / steps | 139 / 139 / 139 / 2550 | 235 / 378 / 475 / 4335 |
| distilled max layer depth | 0 | 4 |
| distilled `Diverge` steps | 0 | 29 (28 return + 1 continue) |
| distilled interface kinds | Unconditional 139 | Unconditional 281, Branch 74, Match 23 |
| final: interfaces / stages / steps / wires | 139 / 139 / 2550 / 2247 | 439 / 536 / 4536 / 3893 |
| final `Transfer` steps | 0 | 327 (97 before normalization) |
| final interfaces with 0 incoming (dead) / >1 incoming (joins) | 0 / 0 | 29 / 25 |
| final interfaces marked inlineable | 0 | 150 |
| interface↔local wire flags (read, write, barrier) | none | (·,w,b) 95, (r,·,·) 83, (r,w,·) 78, (·,w,·) 46 |

What the stacked flow graph shows that a Python graph compile does not:

- **Loops are layers with re‑entry, not back edges on a CFG.** The entry
  fragment `execute_sit_with_capacity_growth` distills to layers
  L0(fn) ⊃ L1(`while`) ⊃ {L2(`if workspace is None`), L3(`if status == 0`)};
  the loop body stage transfers to the loop header interface `i1`.
- **Non‑local exit is `Diverge(layer)`.** The `return` inside the nested `if`
  inside the loop is one step, `Diverge(L0)`, after `BarrierWrite` of the
  return local — a jump *to the function's layer* across three nested layers.
- **The normalizer is a CPS/basic‑block split.** It deletes every layer
  (final VIR has none), removes all 29 `Diverge`s, and splits the code that
  followed an interior `Transfer` into continuation stages: 61 new stages,
  230 new `Transfer`s. Every final stage ends in at most one `Transfer`; a
  stage with none is a function exit.
- **Unreachable continuations are explicit.** Each divergence leaves the
  stage that would have followed it as an interface with `incoming = 0`;
  the analyzer's reachability sweep marks 29 of them (one per return /
  continue). Loop headers and if‑joins appear as `incoming ≥ 2` (25).
- **Liveness across control‑flow boundaries is a per‑interface table.** The
  analyzer's `wires` map lists, for each interface, which locals cross it and
  whether they are read / written / barriered — e.g. `model` is read across
  every interface of the entry loop, the return local is written+barriered,
  and `prepared`, `document_capacity`, `scale_capacity`, `workspace` cross
  none (dead after the header in the mirror). 1285 of 1391 locals cross no
  interface; one crosses 38.
- **`for` is a `Match` on the iterator's `Option` with the iterator state
  threaded as data.** Match stage headers carry `()` and `(~N32, ~Iter[N32])`,
  and the body writes the iterator local back before re‑entering the header;
  the fn rels show `Iterate::iter` / `Iterator::advance` plus one
  `Fork::fork` / `Drop::drop` pair per loop‑carried local.
- **Control flow is an expression, so it has a value that must be dropped.**
  160 of 1391 VIR locals are `()`‑typed results of `if`/`while`/`for`, each
  with an explicit `Drop::drop` call.
- The most complex SFG in the set is a leaf with no call edges into the set:
  `dc_attention.sm90_dispatch.lower_block_mask_to_csr` (9 raises, 7
  comprehension loops, 15 ifs, 6 short‑circuits) → 112 → 136 stages, layer
  depth 4, 11 dead continuations, 10 joins. Edge count and lowering
  complexity are uncorrelated.

Caveats: conditions and loop iterables are holes, so no branch is
constant‑folded and every `if` produces a `Branch`; call arguments still use
first‑same‑typed‑local selection; nested defs/lambdas are skipped (8).

## Flow-typed mirror paired with the Python graph (`encoder_callgraph_flow.*`)

Third emitter generation (the current default). Bodies are mirrored
statement by statement with real dataflow, and every Vine line is tagged
with the Python AST node it came from:

- Python locals → hoisted Vine locals (`let l_x: T = _;` at fn top, then
  `l_x = …;` assignments), so Python's function-scoped rebinding survives
  Vine's block scoping and the analyzer's per-interface liveness tables name
  real Python variables.
- In-set calls keep their argument dataflow: positional + keyword mapping by
  parameter, method receivers (`self.f(...)`, `model(...)` → `forward`),
  `X` flowing into `Option[X]` slots wrapped as `Some(x)`.
- NamedTuple construction → Vine struct construction over an object;
  attribute reads through NamedTuple types → Vine field paths
  (`l_forward.a_route.status`); everything else (torch/Triton calls,
  methods, operators, subscripts, attribute reads of opaque objects) → one
  generic leaf kernel per name/arity in `mod leaves`
  (`pub fn k_torch_maximum_a2[A0*, A1*, R*; Default[R]](a0: A0, a1: A1) -> R`).
- Leaf result types are unified (union‑find) with the typed slots they flow
  into (in‑set params, returns, conditions, struct fields, annotations),
  with hints for builtins/comparisons/arithmetic; unresolved → `T_Tensor`
  for tensor‑ish leaves, else `T_Any`. Type arguments are passed explicitly
  at every leaf call because Vine searches Fork/Drop/Default impls at the
  call site (leaving `R` to inference hit the impl search limit).
- Sidecar `*.pygraph.json`: 3585 Python nodes (leaf 1674, call 888, assign
  463, expr 174, function 137, return 128, if 48, raise 17, if‑expr 15,
  short‑circuit 14, comprehension 13, for 10, with 2, while 1, continue 1),
  3108 dataflow edges, control edges, 341 leaf kernels, 597 recorded type
  conflicts. `tools/vine_lowering` records the Vine line of every TIR
  expression and VIR step/stage; `tools/pair_vine_pygraph.py` joins them
  into `*.paired.json`.

Result: 0 Vine errors (1385 unused warnings), 424 holes substituted at type
conflicts. 479 fragments (137 fns + 341 leaves + main), 14401 TIR exprs
(Local 4810, Let 2442, Call 1911, Hole 1847, Field 643, Rewrap 649, Assign
575, Seq 674, N32 439, If 79, For 23, While 1), distilled 582 layers / depth
4 / Branch 79 / Match 23; final 895 stages, 22007 steps, 31518 wires
(BarrierWrite 5004, Read 3660, Link 3087, Call 2607, Const 1930, Composite
1534, Rewrap 1255, ReadBarrier 766, Write 598, ReadWrite 576, Ref 576,
Transfer 339).

Reproduce:

```sh
.venv/bin/python tools/emit_encoder_callgraph_vine.py            # *_flow.vi/.manifest/.pygraph
tools/vine_lowering/target/release/vine-lowering-dump \
  figures/vine_lowering/encoder_callgraph/encoder_callgraph_flow.vi \
  --out figures/vine_lowering/encoder_callgraph/encoder_callgraph_flow.lowering.json  # ~40 MB, git-ignored
.venv/bin/python tools/pair_vine_pygraph.py                      # *_flow.paired.json + report
```

### What the pairing lets you ask

**Loops, classified by Vine's per‑interface liveness.** A local that is
read+written across the loop's interfaces *and* reassigned inside the loop
is loop‑carried; read+write without reassignment is Vine's place semantics
for a field projection (`p_workspace.coarse_values` borrows and writes back
the container), reported separately as "borrowed". 24 loops carry kernel
calls; **14 have independent iterations**, 10 are carried:

| loop | class | carried | kernels in body |
| --- | --- | --- | --- |
| `counted_coefficient_operands_triton.py:160` (`for detail, destination in ((False, coarse), (True, detail))` → `_prepare_interval_kernel[grid](…)`) | INDEP | — (borrows `workspace`) | 16 |
| `spectral_image_tokenizer_encoder.py:249` (`for stage_count in range(…)`: two `torch.full` + `metadata_rvq(...)`) | INDEP | — | 13 |
| `dc_attention/rope.py:281` (per‑position frequency application) | INDEP | — | 21 |
| `factorized_projection.py:1221/1373` (comprehension over `forward_with_terminal_offsets`) | INDEP | — | 4 (repeated sequence, 2 sites) |
| `integer_metadata_rvq.py:307/276` (digit‑plane loop) | CARRY | `work`, `active` | 20 / 11 |
| `integer_metadata_rvq.py:217` (RVQ stages) | CARRY | `residual` | 43 |
| `sit_capacity_execution.py:36` (`while True` grow‑and‑replay) | CARRY | `forward`, `row_capacity`, `workspace` | 11 |
| `spectral_image_tokenizer_transformer.py:286` (block stack) | CARRY | `states` | 4 |
| `dc_attention/rope.py:111` (Householder Q accumulation) | CARRY | `Q` | 9 |
| `sm90_dispatch.py:323/354/340/355` (host CSR building) | CARRY | `counts`, `indices`, … | 33 / 20 / 4 / 6 |

INDEP loops are the grid‑merge / batch‑launch candidates (same kernel,
static tuple of operands and a constexpr flag; same module call per stage
count); CARRY loops are vertical‑fusion or replay candidates. Every row is
addressed to the Python statement (`py` span) and to the VIR stages /
interfaces / layer depth in `paired.json`.

**Repeated kernel windows across distinct sites** (152 three‑kernel windows;
top: `getitem→shape→getitem` ×20, `make_fake_tensor` ×3 ×16,
`torch.empty` ×3 ×13, `device→empty→device` ×9). The recurring structure in
this kernel set is *allocation and shape plumbing*, not repeated compute
chains — the compute lives inside the loops above.

**Fork / drop of Python locals.** 1228 named Python locals reach VIR; 484
are forked (read >1: `p_workspace` ×43 in `forward`, `l_device` ×31 in the
RVQ workspace allocator, `l_a_route` ×31), 99 are dropped unread.

**Type gaps Vine sees in the Python dataflow.** Top unification conflicts:
`N32↔T_Tensor` 103, `Bool↔T_Tensor` 69+53, `N32↔Bool` 32+20,
`(N32,)↔T_Any` 20, `N32↔Option[T_Tensor]` 17, `Option[N32]↔N32` 14 — mostly
Python duck typing (0‑d tensors used as ints/bools, optional ints) plus the
mapping's coarseness; each is addressed to a `file:line` in
`pygraph.type_conflicts`.

Caveats: conditions/iterables that are not locals stay holes (no constant
folding); leaf kernels have no shapes; lambdas/nested defs skipped (8);
`.venv` sources are read from the working tree, so counts move with
concurrent edits.

## Fusion atomics from the annotation pass — first measured up

`tools/annotate_fusion_atomics.py` matches a lookup table of atomics against
the loop records of the pairing (kind, independent‑vs‑carried from the
analyzer's liveness, kernel sequence, borrowed containers, carried types)
and writes each match onto the Python graph node
(`*_flow.fusion_annotations.json`). With Triton launches named
`k_launch_<kernel>` and `Function.apply` followed into autograd
forward/backward, the reachable set is 192 fns / 521 leaves / 30 loops:

| atomic | sites |
| --- | --- |
| `static_tuple_constexpr_launch_merge` | **7**: `counted_coefficient_operands_triton.py` prepare/scatter‑fwd/gather‑bwd, `counted_coefficient_outputs_triton.py` gather_hidden/scatter_hidden_gradient/publish_values_backward, `de_fault_transformer/counted_terminal.py:2213` prefix_deinterleave_gradient |
| `independent_call_batch` | 8 (`spectral_image_tokenizer_encoder.py:249` stage‑count loop, `rope.py:281`, factorized_projection comprehensions ×2, …) |
| `carried_pointwise_chain` | 4 (RVQ digit‑plane loops `integer_metadata_rvq.py:276/307`; two sm90 host loops are heuristic false positives) |
| `grow_and_replay_capture` | 1 (`sit_capacity_execution.py:36`) |
| `carried_sequential_stack` | 1 (block stack) |

First rewrite: `prepare_counted_coefficient_projection_operands_merged` in
`src/dnn/modules/counted_coefficient_operands_triton.py`. The constexpr body
is factored into `_prepare_interval_body`; the paired kernel wraps it; the
merged kernel selects the coarse or detail specialization from a flattened
program id (`row_programs × (coarse_cols + detail_cols)`), so two launches
become one with no wasted programs. Measured with
`tools/benchmark_prepare_interval_fusion.py` on ws‑3 (RTX PRO 6000 Blackwell,
torch 2.11.0+cu128, 200 iterations, `prepare_interval_fusion_ws3.json`):

| rows | widths (c/d/src) | idx | eager paired → merged (µs) | × | CUDA‑graph paired → merged | × | host launch (µs) | max diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 | 48/96/96 | no | 24.2 → 13.2 | **1.84** | 6.2 → 4.1 | 1.50 | 23.6 → 13.2 | 0 |
| 32768 | 64/192/192 | no | 23.6 → 13.4 | **1.76** | 12.3 → 10.3 | 1.20 | 23.7 → 13.3 | 0 |
| 32768 | 64/192/192 | yes | 24.9 → 13.3 | **1.87** | 16.4 → 12.3 | 1.33 | 23.6 → 13.2 | 0 |
| 262144 | 64/192/192 | no | 177.0 → 165.0 | 1.07 | 177.4 → 165.9 | 1.07 | 23.2 → 13.3 | 0 |
| 262144 | 192/192/192 | yes | 228.3 → 185.4 | **1.23** | 228.8 → 186.1 | 1.23 | 23.4 → 13.2 | 0 |
| 1048576 | 64/192/192 | no | 435.6 → 405.1 | 1.08 | 436.0 → 405.9 | 1.07 | 23.6 → 13.1 | 0 |

Bit‑exact in every case. Small/medium arenas are launch‑bound and the merge
halves the host launch cost (1.8×); under CUDA‑graph replay the merge still
wins 1.2–1.5× (one kernel node, both scale classes fill the machine
together); at 262k–1M rows the kernels are memory‑bound and the merge gives
1.07–1.23× from co‑scheduling the narrow coarse pass with the detail pass.
The paired launch remains the default in the model path; switching it (and
applying the same rewrite to the other six sites) is a separate change now
that the difference is on record.

## Proving path: capture → codemod wave → replay (2026‑08‑17, later)

`tools/capture_triton_launches.py` ran the sparse SIT trainer
(`configs/sit_sparse_multilod_launch_capture_6s.json`, eager candidate chain,
batch 128, `cuda_graph_training_update: false`) for 6 s on ws‑1 GPU 1 (RTX
5090, torch 2.13.0+cu130) with `JITFunction.run` and the four fusion‑annotated
wrapper functions hooked: 8 steps, 6995 launches (**874 launches/step**),
~38 ms/step of Triton kernel time (median × count) inside a ~280 ms eager
step; two calls' operands per site cloned (`args.pt`, 725 MB, kept on ws‑1);
summary in `launch_capture_ws1_6s.json`.

Ranking by estimated Triton ms/step (the number the static pairing cannot
give): `_expand_text_sample_hash_kernel` 6.6 (data, 1.2/step),
`_linear_forward_kernel` 2.9 (22/step), `_packed_sparse_tree_law_kernel` 2.3,
`_bias_forward_kernel` 1.5 (**53/step**), `_initialize_sparse_keyed_rows` 1.4,
`_bias_parameter_backward_kernel` 1.25 (53/step), `_layer_norm_*` 0.9+0.9+1.1
(32–48/step), `_copy_live_rows_kernel` 0.9 (53/step) … The six
`static_tuple_constexpr_launch_merge` kernels total **≈0.4 ms/step**
(prepare 2/step, scatter 2/step, hidden 1/step, publish 1/step): the merge
class is mechanical and correct but ~0.1 % of an eager step and ~0 under
CUDA‑graph training. The per‑layer `bias → copy_live_rows` and layer‑norm
launch trains in `de_fault_transformer/counted_terminal.py` (53/step, ~3.6
ms/step) are the next structural target.

The remaining merge sites were rewritten in one workflow wave (two rewrite
agents, disjoint files, then two adversarial review lenses per file: per‑
program index/mask equivalence and launch‑config/autograd glue; 0 confirmed
defects) and proved by `tools/prove_launch_merges.py` on the captured
operands (`prove_launch_merges_ws1.json`): every site bit‑exact on outputs,
mutated arenas and input gradients.

| site | eager paired → merged (µs) | CUDA‑graph paired → merged |
| --- | --- | --- |
| `prepare_counted_coefficient_projection_operands` | 19.7 → 11.1 | 8.2 → 6.2 |
| `scatter_counted_projected_rows` (fwd+bwd merged) | 17.5 → 11.4 | 10.3 → 10.2 |
| `prepare_counted_decoder_hidden_operands` (fwd+bwd merged) | 17.2 → 11.2 | 8.2 → 8.2 |
| `publish_counted_decoder_values` (bwd merged; fwd single launch) | 10.3 → 10.4 | 4.1 → 4.1 |

The paired launches stay the default: the merged variants
(`*_merged`) are proven and available, but the production path runs under
CUDA graphs where the measured gain is nil except for the interval pack.

## Scale of the next interventions (measured, ws‑1 RTX 5090, batch 128)

Both candidate interventions were tried on the real trainer
(`configs/sit_sparse_multilod_intervention_*_{30,90}s.json`, single GPU,
`interventions_ws1.json`):

**(B) whole issued‑forward compilation** (`compile_codec_model` now wired into
the sparse trainer; the sparse candidate chain sets `compiler.enabled: false`)
— **fails today**: inductor rejects
`dc_attention::hsand_dequantize_grouped_activation_out` (out‑variant custom
op returning its alias, `Tensor(a!) output -> Tensor(a!)`; inductor's
functionalization needs functional custom ops), and dynamo graph‑breaks on
lazy artifact/extension binding inside the forward
(`dc_attention.native_artifacts.native_artifact_path` → `pathlib.read_text`
×9, `selfopt_cuda_ops.bind_selfopt_cuda_extension`,
`hsand_nvfp4_sm120.preflight_…` `lru_cache`). Prerequisites live in
dc_attention / de_fault_transformer: register functional variants (or
`torch.library.custom_op` wrappers) for the hsand out‑ops and hoist the lazy
binds to model build. Until then the DCA kernel is not yet a *boundary*.

**Steady‑state step budget** (per‑telemetry‑row wall time after warmup):

| variant | steady ms/step | mean ms/step incl. warmup (90 s) | images/s tail |
| --- | --- | --- | --- |
| eager | 130 | 660 | 912 |
| CUDA‑graph training update (production) | **45** | 231 | 2798 |
| graph, telemetry/control every 32 | 52 | 254 | 2563 |

Graph capture is the existing vLLM‑style advantage: 2.9× steady over eager
(eager is host‑bound: ~875 launches/step, autograd‑Function CPU cost of
1–5 ms per call). The mean is dominated by **warmup/capture**: ~2.1 s/step for
the first ~24 steps (≈50 of 90 s) — one‑time per capacity slot, but it
means 30‑second candidate runs mostly measure capture, not training.

Under graphs the 45 ms step is fully accounted: model fwd+bwd 38 ms (device
≈25–28 ms; eager‑profile device‑time split Triton/custom 47 %, aten 20 %,
other (flex/DCA/rope/memcpy) 24 %, GEMM 9 %), optimizer 6.3 ms, staging 2 ms.
So the interventions rank, per step:

| lever | ms/step | share | status |
| --- | --- | --- | --- |
| eager → CUDA graphs | 85 | 65 % of eager | already the production default |
| optimizer (`selfopt` fused epilogue + FP32MasterAdamW) | 6.3 | 14 % | not touched |
| counted_terminal launch trains (bias fwd/bwd ×53, copy_live_rows ×53, layer‑norm ×32–48) | 3–4 (device) | 7–9 % | structural fusion in de_fault_transformer (bias epilogue into linear; reduce+copy in one pass) |
| aten glue reachable by a whole‑forward compiler | ≤5, realistically 2–3 | ≤11 %, ~5 % | blocked on dc_attention functional ops |
| pageable DtoH memcpys (`Memcpy DtoH (Pageable)`, ~2.7 ms/step) | 2.7 | 6 % | pin the terminal‑host arrival buffers |
| `static_tuple_constexpr_launch_merge` ×6 (proved) | 0.4 | 1 % (0 % under graphs except interval pack) | done, off by default |
| warmup/capture per capacity slot | ~2.1 s per captured step | one‑time | shrink slots / persist captured graphs |

### Whole‑forward compile, second attempt (deferred compile + shims)

`tools/run_compiled_intervention.py` compiles the model forward after two
eager calls with two experiment shims installed (mutating, return‑nothing
custom‑op wrappers around the hsand dequantize out‑ops; idempotent guards
around `load_hsand_tensor_dispatcher` / `bind_selfopt_cuda_extension`).
Result on ws‑1 (5090): the alias error and the lazy‑bind breaks are gone,
compilation of the forward proceeds through ~130 dynamo frames in >20
minutes, then **the compiled backward fails**:
`one of the variables needed for gradient computation has been modified by
an inplace operation: torch.cuda.ByteTensor [11534336] version 408, expected
368` — the 11.5 MB `HumanSandExecutionWorkspace` uint8 arena. The hsand op
family declares `Tensor workspace` (non‑mutating) but writes it, and the
de_fault_transformer autograd Functions keep the arena on `ctx` rather than
`save_for_backward`, so eager never checks the version; AOTAutograd saves it
properly and the reuse across layers trips the check.

Remaining graph breaks (16): int‑returning workspace‑bytes ops
(`hsand_grouped_linear_workspace_bytes` → "unsupported operator"), quack
`sparse_tree_policy.py:551/568/579`, `sparse_tree_document_budget.py:121`,
`quack/cache`, DFT `counted_route.py:179/415`, and in‑repo
`src/dnn/modules/counted_epsilon_ztc_feature_copy.py:111/145`.

Prerequisites for (B), now enumerated:

1. dc_attention hsand ABI: `Tensor(a!) workspace` (and any other written
   operand) in every grouped‑linear/backward/wgrad schema; out‑ops return
   `()`; workspace‑bytes ops hoisted out of the forward or made SymInt‑safe.
   Needs the SM120 dispatcher DSO rebuilt (`tools/build_hsand_sm120.py`) —
   worktree `~/.cache/dca-worktrees/functional-hsand-ops` at the pinned rev.
2. de_fault_transformer: `save_for_backward` semantics for the arena (or a
   per‑layer arena slice with stable versions), idempotent binds, and
   `preflight` moved out of `_ensure_prepared` in the forward.
3. quack sparse tree policy / cache and the two in‑repo feature‑copy sites:
   graph‑break audit.
4. Fragmentation: ~130 frames means each counted_terminal autograd Function
   is its own opaque island; fusion across them needs them exposed as
   functional custom ops too.

Until 1–2 land, whole‑forward compilation cannot be measured; the ceiling
estimate stays ≤5 ms of the 45 ms graph‑mode step.

## (B) campaign log — whole issued‑forward compilation, 2026‑08‑18

Branches (all on top of the pins attn_demo installs):

- dc_attention `codex/functional-hsand-ops` (worktree
  `~/.cache/dca-worktrees/functional-hsand-ops`, base `2be80f6`): compile‑visible
  functional twins of the HumanSand ops in namespace `dc_attention_hsand::`
  (`grouped_linear_with_tape`, `grouped_narrow_linear_with_tape`,
  `grouped_packed_linear`, `dequantize_grouped_activation/weight` — scratch
  allocated inside the op from the dispatcher's own bytes query through the
  BF16 shape probe it requires; fake kernels reuse the C++ Meta impls; **no
  DSO rebuild**), idempotent dispatcher load, and a compile‑visible native RoPE
  launch (`dc_attention_native_compile::rope_standard`, plan resolved to
  artifact/symbol strings).
- de_fault_transformer `codex/hsand-compile-visible` (worktree
  `~/.cache/dft-worktrees/hsand-compile-visible`, base `0e0cd111`): compiled
  branches in `factorized_projection.py` and
  `thiccy/four_over_six_native_grouped_experts.py` (twins, no arena on `ctx`,
  fresh backward operands, no lazy preflight in the trace); counted MoE route
  build/combine as custom ops (`de_fault_transformer_counted_route::*`); the
  counted verbs (`counted_linear/bias/bias_/add/add_layer_norm/layer_norm/
  silu/softplus/attention_merge`) as **aten programs on a live‑row mask** under
  `is_compiling()` so Inductor fuses them (that is intervention (A) delivered
  through the compiler instead of hand‑fused Triton).
- attn_demo: compile‑visible fresh‑output branches in every arena‑returning
  autograd Function the sweep found (`counted_coefficient_{operands,outputs}_
  triton`, `counted_epsilon_ztc_{document_moments,field_fit,public_precision,
  field_vectors,reconstruction,feature_copy}`, `sparse_route_{latent,address_
  select}_join`, `losses/counted_epsilon_ztc_field_triton`); the carrier
  sampler `sample_counted_epsilon_ztc_carrier` marked `torch.compiler.disable`
  (one opaque host program instead of five cute‑kernel breaks);
  `tools/run_compiled_intervention.py` (deferred compile after N eager
  calls, static‑shape mode, input carriers bound like graph capture,
  flexible Triton layout constraint).

Measured on ws‑1 GPU 1 (`.venv_b`, branch files overlaid on the pinned
installs): graph breaks **16 → 1** (the intentional sampler boundary; the
RoPE break is fixed on the branch but not yet re‑run), the alias/version
failures are gone, dynamo traces the whole forward (~130 frames, 5–17 min
per static shape, cold), and the compiled forward **executes** until an
Inductor codegen fault: `cudaErrorIllegalAddress` from
`triton_poi_fused_as_strided_clone` — for a user Triton kernel whose mutated
operand is a *slice of an arena* (`workspace.scale_squared_sums[:documents,
:scales]`, `slice_4: f32[128,4]`), Inductor materializes the slice as a
compact 512‑element buffer and then clones it through
`as_strided(slice, [2036], [1], 0)` (the arena's storage size), reading past
the buffer. That is the counted‑ABI's "Triton kernels write caller‑owned
arena slices" pattern meeting Inductor's mutation functionalization; it
recurs at every plain‑function launch site that writes arena slices
(`selected_sparse_coefficient_statistics`, `measure_sparse_ztc_critical_
edges`, the target‑join statistics, …), not only in autograd Functions.

Also learned: model input extents vary per step (two token‑workspace slots
with their own high‑water capacities), so static compilation needs the
runner's carrier binding (exact high‑water, zero‑filled — headroom beyond
the workspace capacity faults, uninitialised tails device‑assert);
`dynamic=True` hits a dynamo `ConstantVariable(SymInt)` assertion on
`.stride()` inside Triton launches (torch 2.13 nightly). Eager steady state
on the idle box is 85–95 ms/step (130–145 with the neighbouring job), graph
mode 45 ms/step.

What (B) still needs, in order: (1) fresh full‑tensor outputs at the
remaining arena‑writing launch sites in the forward (or an upstream Inductor
fix for mutated sliced operands), (2) `.venv` rebased onto the sibling heads
(their `research/sparse-aggregate-tiles-current` / DFT head already carry
compile‑visible RMSNorm/route/RoPE work), (3) a compile‑time story — ~15 min
per static shape today, capacity growth recompiles.

## 2026-08-18: capacity discipline, one-graph training, and a real AOT artifact

Reframing (operator direction): a training run must not recompile across
forwards — recompiles are evidence of data-dependent *control flow*, i.e.
data-structure-implicitly-as-control-flow, where the correct form is data
structure **as operations** (scatter/gather over capacity arenas with
device-side counts). Under the counted ABI the capacities are the shapes;
data changes values and counted prefixes, never program shape.

The `TORCH_LOGS=+dynamic` audit of a compiled training run
(`runs/interventions/specialization_sites_w.txt`, 24 sites) showed every
recompile shared one root cause: inputs reached the model at *observed data
extent* (narrowed views of capacity slabs), so every `shape[0]`, Triton
grid, and `[:capacity]` slice minted a fresh Python int.

Fixes, all mechanical:

* **Capacity carriers** (`tools/run_compiled_intervention.py`): input
  carriers now bind to the *storage capacity of the slab* a view narrows
  (`_slab_rows`), optionally rounded up (`--carrier-headroom`), instead of
  the observed extent. One graph per capacity epoch; the only recompile
  seen in a 900 s run was a genuine slab-growth epoch.
* **Eager carrier-extent pass per epoch**: before any trace, one eager
  forward at carrier extents proves the counted ABI under capacity shapes
  and registers shape-derived contexts (route sampler handles) so traces
  only look up state (fixes a KeyError from dynamo committing traced dict
  mutations after graph execution).
* **DFT counted scatter/gather**: index reads clamped by the index arena's
  own capacity in-kernel (`INDEX_ROWS`); the host capacity guard
  (`row_indices.numel() >= values.shape[0]`) removed — value and index
  arenas may legitimately differ in capacity, the count is bounded by both.
* **Feature copy**: view destinations take the functional masked
  publication (in-place `detach_()` is illegal on views).
* **Four-Over-Six**: fresh `expert_cu_seqlens` under tracing (export forbids
  mutating program-owned tensors).
* **Kernel naming**: AOTInductor emits Triton parameter names as C++
  identifiers — a parameter named `public` broke the generated wrapper at
  C++ compile. No C++ keywords as Triton parameter names.

### torch.export → AOTInductor (target 2)

`tools/export_sit_forward_aoti.py` exports the whole codec forward:

* NamedTuples/dataclasses/BlockMask registered as pytree nodes; opaque
  childless nodes for non-tensor workspace members (CUDA-graph handles).
* `CarrierSet` binds prepared+operands to capacity carriers pre-export, so
  the exported graph is fully static (`symbols []`).
* `DealiasedForward` passes each unique storage slab once and rebuilds all
  683 views over 657 slabs *inside* the graph with `as_strided` —
  AOTAutograd refuses mutation through aliased inputs, but aliasing
  constructed in-graph over unique bases is the supported form.
* Route sampler: structural handle key (no `str(TreeSpec)`), traceable
  under strict export.

Result on ws-1 (RTX 5090, torch 2.13.0+cu130): strict dynamo export of the
full forward in ~11 s (5756 nodes, 0 graph breaks), AOTInductor package in
~614 s, **124.8 MB `.pt2` that loads in 0.05 s** (no dynamo, no Inductor,
no Triton JIT) and runs the whole codec NFE at ~74 ms first-call.
Outstanding: per-leaf parity triage vs the eager forward (first replay
showed diffs concentrated in a subset of leaves; determinism control and
leaf-level report added), and slab-growth headroom in the replay loop.
