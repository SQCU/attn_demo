# Production-boundary diagnosis: five findings

Date: 2026-08-29. Prompted by review of the r9 recovery renders.

## 1. Video rendered as PNG grids — a probe regression, not a repo one

The canonical machinery has existed throughout: `src/data/video_export.
write_rgb_video`, `codec/motion_chirplet_artifacts.py` (target /
reconstruction / difference montage videos at declared size and frame
rate), `codec/pulse_echo_artifacts.py` (`chromatic_range_beam_projection`
montage over slow time, written as video), plus the native video
bitstream/decode artifacts. `probe_video_renders.py` inlined matplotlib
PNG grids instead of calling the canonical publishers — the same
inlining disease this project keeps deleting, committed in a probe. The
probe must route through the canonical renderers; the PNG grids are a
type error.

## 2. Pulse-echo resolution is sufficient — for the phase-coherent form

First principles from the declared operands
(`configs/data/sources/pulse_echo_wiggling_amongus.json`): range window
1.5 units over 8–24 fast-time samples gives 0.06–0.19 units/bin; wiggle
amplitude 0.02–0.1 units is sub-bin in AMPLITUDE but the carrier is 12
cycles/range-unit, so the wiggle is up to ~1.2 carrier cycles of PHASE —
large, and exactly why the canonical presentation is
`slow_time_range_beam_maximum_projection_phase_false_color`. The r9
probe's max-|value| projection discarded the phase and then reported the
wiggle invisible. Shell geometry over slow time is constructible at the
declared 2–6 x 2–6 beam grid as a phase-refined range-of-peak surface
per beam per pulse; the canonical montage already carries the wiggle in
false color.

## 3. Selection violates the universal law everywhere

All four sources select via `realize_basis_rejection` — the absolute
`critical_epsilon` + tail-mass gate — through four per-source wrappers
(`reject_haar_coefficients`, `_select_motion_chirplets`, audio policy,
pulse policy). The universal law, `sample_basis_rejection` (composed
literal PDFs, ONE sampler, declared budgets, ancestor-closed,
fine-to-coarse), is exported from the header, evidenced in
`reports/2026-08-28-rejection-sampling-evidence.md`, and used by no
training path. Under the universal law the observed pathologies are
impossible by construction: ancestor closure means coarse content
survives whenever anything survives, and a per-document budget is
scale-free across sources — the absolute gate is what gutted motion and
left pulse-echo coarse-only at one shared epsilon draw. Selection must
be the one sampler under one declared density/budget fragment; the
per-source wrappers may only forward it.

## 4. The lattice: a backbone weight-compression bias on the boundary

The "production affine pair" was constructed as `ConfiguredProjection`
with `backend: torch_bf16_scalar_2of4_ste`, `bias: true`, RHT seeds —
the backbone's structured-sparse compressed-weight projection type,
randomly initialized. A random affine pair's constant component, stamped
once per basis block, IS the dull monotone lattice in the r6/r9 renders;
and 2:4 structured sparsity cannot represent the dense rotation needed
to invert RHT mixing, so the identity round trip was unreachable — a
hard fidelity ceiling, not undertraining. Fixed with no design freedom:
the pair is now the dense backend (`torch_bf16`) initialized at the
EXACT identity with zero bias (verified: max err 0.0 at step 0), so
autoembedding starts lossless and training explores from there.
`configs/sit_continuous_model_default.json` + `task_basis_encoder/
decoder` identity init. Prior r-series checkpoints are shakedowns of the
abolished pair.

## 5. The general charge: per-document-class featurization

Confirmed in the selection layer (finding 3) and standing in the
analysis layer: haar and audio retain source-specific analysis paths
beside the (R, T)-dictated `finite_product_chirplet` functional. The
specification is that preparation is dictated entirely by temporal and
support dimensionality; haar is the R=2, T=0 case and audio the T=1
spectral case of the same functional. Unification is the standing
direction; finding 3 is its selection-layer instance and is actionable
immediately.

## 6. After the capacity fix: the residual cost is host orchestration

r4 (fixed-capacity convention) reached step 1 with ZERO new triton cache
entries — compile churn is eliminated. Step 1 still took 742 s: py-spy
shows the time in per-document Python orchestration of span machinery
(`packed_literal_prefix_span_positions` et al.), each call cheap but
sync-bound (`torch.nonzero` forces a host sync) and invoked per span per
document per phase from sequential loops. The next surgery is batching
span orchestration across documents inside one packed carrier (the
packed relations are already multi-document) and hoisting sync-forcing
ops out of per-span calls.
