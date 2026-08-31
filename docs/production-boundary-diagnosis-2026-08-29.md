# Production-boundary diagnosis: five findings

Date: 2026-08-29. Prompted by review of the r9 recovery renders.

Status: archival diagnosis. Its present-tense implementation descriptions name
the 2026-08-29 source state, not the current repository. In particular,
finding 3's epsilon/tail and density selectors were deleted and superseded by
the sole complete-row-PDF plus document-budget selector described in
`docs/literal-metadata-coefficient-sequence-revision-plan.md`. This file is
retained as dated evidence and has no current interface authority.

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

## 7. The motion "4x grid" is enclosure inversion in the stage ladder

Bisected on CPU with exact rows: complete-rows synthesis matches the
target at 1.1e-13; SELECTED-rows synthesis (budgeted, ancestor-closed)
renders the blob tiled once per block of the grid (rel err 0.238) — the
same tiling as the video's reconstruction panel. Cause, verified from
the complete relation: stage 0 carries the ENTIRE within-block spectrum
(256 distinct within-block frequency tuples at stage 0), because
refinement stage counts only the across-block pyramid and assigns every
within-block coordinate its root's stage. "Coarse" therefore means
"full 4x8x8 within-block texture with no across-block variation": every
block reconstructs the average block, i.e. the image shrunk to block
size and repeated per grid cell. The haar member is immune only because
it is full-depth Mallat with no block partition. Fix (no design
freedom): refinement stage must be the JOINT enclosure ladder —
across-block stage plus within-block scale (Mallat level on spatial
axes, frequency octave on spectral axes) — so budgeted rejection removes
the highest total scale first. Graph edges (ancestor closure) are
unchanged; the stage relabel also refines the per-orbit sigma quotient.

## 8. Pulse-echo: under-declared aperture and the unbuilt mesh

The declared beam grid is elevation x azimuth in [2,6] x [2,6] — up to
36 beams against a 12-20 x 20-32 x 20-32 voxel volume: roughly two
orders of magnitude below the angular sampling the volumetric mandate
implies (a 32 x 32 aperture is the natural floor). And the transcript's
mandate — the estimated 3D form that EXPLAINS the echo coefficient
literals, reconstructed over slow time — was never implemented as a
required presentation; the canonical montage shows projections, not the
estimated shell. Required: raise the declared aperture operands, and add
the shell estimator (phase-refined range-of-peak per beam per pulse -> a
wiggling surface over slow time) as a canonical pulse-echo presentation
beside the montage.

## 9. Source provenance asymmetry

Audio trains on REAL media: the content-addressed
ghost_in_the_shell_audio_v1 PCM corpus with the Opus donor rate
authority. Motion trains on sample_parametric_scene — procedurally
generated scenes sharing parametric_scenegraph (volumes, trajectories,
scatterers) with the pulse-echo source. That sharing is the one honest
justification: motion and pulse-echo are two sensors of the same
procedural scene family, exact ground truth, no service dependency. The
film-video counterpart to the audio member DID exist — the
src/data/video_sparse_* superwindow pipeline with native
video-bitstream/decode artifacts (sm120 builds present in
native/artifacts) — and was deleted at 9d2b8d55 ("Delete obsolete sparse
public program architecture") rather than being made the motion member's
corpus. Media parity with audio requires reviving film video as a source
(the natives and the ws-1 media fabric are still in place); the
parametric member remains valid as the pulse-echo-paired synthetic
family, not as the video-modality representative.
