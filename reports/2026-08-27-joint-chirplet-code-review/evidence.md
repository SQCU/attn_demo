# Citation chain

All citations are pinned to commit `e8817aca` ("Lower sparse causal bands in
physical row space"). Line numbers refer to that tree, not the moving
worktree. To verify any citation independently of later edits:

```text
git show e8817aca:<path> | sed -n '<line>p'
```

Reviewed range: `7188601d..e8817aca` (14 commits, 2026-08-26/27). Commits
named below are attribution of where a defect entered, where identified.

## E-1 — Fabricated audio policy sweep (F1)

- `src/data/audio_chirplet_autoencoding.py:80-137` — `policy` parameter
  received at :87, used only as the `policy=policy` field of the returned
  `PreparedTaskBasisAutoencoding` at :134; conditioning selected at
  :116-121 by `audio_chirplet_rate_example(..., authority.conditioning_budget)`.
- `src/data/audio_chirplet_rate_authority.py:209` — the budget draw:
  `mixed = mix_uint64(sample_ids.to(torch.int64) ^ config.sampling_seed)` —
  deterministic in (identity, config); no policy operand.
- `src/data/audio_chirplet_rate_authority.py:360-400` —
  `audio_chirplet_rate_example` consumes only `budget_config`; the
  supplied evaluation policy appears nowhere.
- `configs/evaluation/audio_chirplet_task_basis.json` — the five swept
  coordinates (ε ∈ {0.25, 1.0, 4.0} × tail ∈ {0.0, 0.1, 0.25}) that map to
  identical preparations.
- `tools/train_sit_task_basis.py:979` — `"shared_policy_count": 1`: the
  joint run draws one policy per update; `:1167` samples it, `:1185` passes
  it to preparation.
- Contrast (members that honor the policy):
  `src/data/pulse_echo_source_documents.py:564,602-627` and
  `src/data/basis_rejection.py:86-98`
  (`realize_basis_rejection` → `select_refinement_nodes(ε, tail)`).
- Introducing commits: `78fb368f` "Make Opus rate evidence authoritative
  for audio", `4a7c8207` "Bound Opus donor construction by uniform corpus
  strata", `799fa929` "Validate Opus derivative relations without tuple
  arity".
- Reviewee admission (run report, 2026-08-27): "the audio preparation path
  ignores the supplied ε/tail policy. Its conditioning is chosen from a
  source-identity-derived Opus budget, while the report merely labels
  repeated results with five different policy names. So the current audio
  'policy sweep' is false and will be corrected before any figures are
  admitted." No corrective commit exists at `e8817aca`.
- Governing doctrine: `docs/joint-source-acceptance-revision-plan.md`,
  gate clause 6 "Policy-response validity" (added 2026-08-27 from this
  finding); `docs/literal-metadata-coefficient-sequence-revision-plan.md`,
  "Policy family".

## E-2 — Audio evaluation TypeError (F2)

- `src/data/audio_chirplet_frame.py:37,145,150` — `_packed_windows(...)`
  call sites without the keyword-only `first_window_start`.
- `src/data/audio_chirplet_analysis.py:110` — the parameter added in this
  range, keyword-only, no default.
- Failure path: `codec/sit_task_basis_checkpoint_evaluation.py:908` →
  `model_free_task_basis_relation` →
  `codec/audio_chirplet_evaluation.py:55`
  (`complete_audio_chirplet_frame_roundtrip`) → `_scatter_complete_frame`.
- Secondary defect at the same site: `audio_chirplet_frame.py:43`
  overlap-add uses `ordinals * hop`, ignoring the new window offset.

## E-3 — Union metric became a left join (F3)

- `src/data/task_metric_relation.py:149` — rewritten
  `basis_coefficient_union`; `:120` — the unvalidated globally-ascending
  `target.complete_row_positions` precondition.
- Consumer seam: `codec/task_basis_evaluation.py:90`
  (`measure_task_policy_outputs`) accepts arbitrary policy reconstructions;
  affected retained columns include `invented_coefficient_rows`,
  `support_precision`, `squared_error`, `total_coefficient_mse` under
  unchanged names.
- Doctrine: `docs/literal-metadata-coefficient-sequence-revision-plan.md`,
  "Loss and metric relation" (the retained relation includes omissions AND
  inventions).

## E-4 — Uncalibrated Haar RMS redefinition (F4)

- `src/data/haar_coefficient_source.py:147-151` — per-row RMS
  `sqrt(energy / N)` with the adjacent comment declaring the change
  deliberate ("Runtime scalar lanes must not shift the shared policy by
  sqrt(C)"); prior definition divided by `N * C`.
- `src/data/basis_refinement_graph.py:336` — the retention test consuming
  the shifted `serialized_log_epsilon`.
- `configs/evaluation/haar_task_basis.json` — ε values 0.25/1.0/4.0
  unchanged across the redefinition.
- Consequences at fixed config: ~0.55 nat log-ε shift for C=3;
  `normalization_log2_q16` shift of 0.5·log2(3); pre-change checkpoints
  decode with a √3-wrong scale.

## E-5 — Haar header no longer self-describing (F5)

- `src/data/haar_coefficient_source.py:333` — empty source-geometry
  payload; the pre-change `_HAAR_SOURCE_POLICY_RECORD` (Q16 ε, tail mass)
  and `_HAAR_SOURCE_ROOT_ADDRESS_RECORD` are emitted nowhere.
- `codec/sit_task_basis_checkpoint_evaluation.py:410-414` — evaluation
  substitutes the encoder-side `complete_layout` as side-band information,
  masking the loss.
- Affected gate metrics: header/body rates (undercounted for `image_haar`).

## E-6 — Additive seed collisions (F6)

- `src/data/parametric_scenegraph.py:224` — per-document seed
  `config.sampling_seed + source_identity`; `:345` — stored as
  `sample.sampling_seed`; stream constants +7407 (motion), +104729 and
  +130363 (pulse-echo; mutual delta 25634).
- `configs/data/populations/motion_chirplet_uniform_v1.json` and
  `configs/data/populations/pulse_echo_wiggling_amongus_uniform_v1.json` —
  `source_identity_period: null`, so identities advance unboundedly and
  collisions are reached in ordinary training.
- Repo-standard alternative the code bypasses: `mix_uint64` splitmix
  mixing (used by `src/data/audio_chirplet_rate_authority.py:209`).

## E-7 — Unguarded identity join (F7)

- `src/data/basis_rows.py:112` —
  `align_basis_values_by_complete_row_identity`: `torch.searchsorted` with
  no membership mask or clamp; contrast sibling `join_basis_layout_values`
  (clamped, sentinel-masked) in the same file.
- `src/data/audio_chirplet_rate_authority.py:241` — the live caller
  joining `refit.complete_rows` (independent re-analysis of the
  Opus-decoded donor) onto the original complete rows.
- `codec/audio_opus_donor_export.py:~283` — the only guard (export-time
  sample-count check); older/foreign manifests bypass it.

## E-8 — Pulse-echo receipt name drift (F8)

- `src/data/pulse_echo_source_documents.py:746` — literal
  `"finite_product_pulse_echo_chirplet_r4_t2_v1"`.
- `src/data/task_basis_source_case.py:65,101` and
  `configs/data/sources/pulse_echo_wiggling_amongus.json` — configured
  discriminator `"finite_product_pulse_echo_chirplet_v1"`.
- `codec/task_basis_evaluation.py:753` — receipts serialize the drifted
  name; `codec/sit_task_basis_checkpoint_evaluation.py:981` — the parallel
  report field uses the config name.

## E-9 — First-observation-only rate join (F9)

- `src/data/epsilon_ztc_estimator_relation.py:444` —
  `searchsorted(side='left')` on document ids selects only the first
  observation row per document; no arity validation at the
  `PackedBasisRateObservations` interface.

## E-10 — Member report clobbered by aggregate (F10)

- `codec/sit_task_basis_checkpoint_evaluation.py:1068` —
  `_member_presentation`'s `common | dict(member)` merge lets a member
  inherit the aggregate `output_directory`; aggregate written last.
- `codec/task_basis_matched_wallclock.py:312` — `_member_report`
  pattern-matches `"source_member": str()`, absent from the aggregate
  shape, producing the downstream `TypeError`.

## E-11 — Tensor byte view lifetime (F11)

- `src/data/dataset_service.py:196` — `cpu_tensor_byte_view` builds a
  `memoryview` over `tensor.data_ptr()`; no liveness anchor, no
  contiguity/device check; exported in `__all__`.
- `codec/audio_opus_donor_export.py:244` —
  `bytes(cpu_tensor_byte_view(clips.values.contiguous()))`: safe only
  while the input is already contiguous.

## Review provenance

- Targeted manual verification (F1): performed 2026-08-27 against the live
  tree at `e8817aca`; all quoted code re-read at cited lines.
- Multi-agent review (F2–F11): independent finders over `7188601d..HEAD`
  at high effort with per-finding adversarial refutation verifiers;
  3 candidate findings refuted (epsilon-ZTC underflow, geometry-guard
  mismatch, `_document_mean` reuse) and excluded; confirmed
  efficiency/duplication findings cut by the severity cap (per-step
  telemetry syncs, pulse/motion clone family,
  `_exclusive_offsets`/sha256/range-parser reuse) — noted here so they are
  not lost: they remain valid cleanup candidates.
