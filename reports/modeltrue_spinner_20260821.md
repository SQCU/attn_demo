# Module-true spinner: the full model on real spinner documents

Registered BEFORE implementation and any run, 2026-08-21. Standard in
force: any render claiming contact with eps-ZTC runs THE MODULE CODE —
the eps-ZTC estimators (a/b_epsilon_ztc_estimator over the encoder's
packed states), the real header assembly (metadata-RVQ tokens, route
token span, pack_causal_route_prefix), and the counted machinery. No
local Haar, no local brickify, no projection-only shortcuts.

## Construction (declared)

Spinner frames (gray board; isoluminant C=3 board; the 2026-08-20
schedules) become PackedSparseHaarCoefficients documents through the
repository's own sparse ground-truth pipeline: a new source
(src/data/sources/spinner_sparse_documents.py, modality
"spinner_boards") whose transform fills candidate coefficient rows and
then hands EVERYTHING to the shared module chain —
haar_coefficients_from_child_moments (orthonormal coefficient former),
plane_inverse (compact Morton rank), sparse_parseval_rms,
stream_sparse_haar_ground_truth_ztc (support threshold, ancestor
closure, measure_sparse_ztc_critical_edges, finalize_sparse_ztc_rows),
reject_sparse_coefficients with compile_ground_truth_epsilon_rejection
— exactly the calls the analytic dragon source makes. The driver
(tools/render_modeltrue_spinner.py) mirrors
evaluate_checkpoint_envelope's preparation verbatim (data module ->
staged -> references -> token workspace -> prepare_ground_truth_batch
-> model at random init -> _execute_public_codec) and renders decoded
coefficients per frame via sparse_haar_prefix_device_view_from_rows
through src/data/video_export.

## Registered expectations

E1 (module inventory, zero bypasses): one forward per route mode
executes, verified by module hooks on the live model: encoder metadata
RVQ (integer metadata header tokens), route_token_embedding (program
token span), a_epsilon_ztc_estimator and b_epsilon_ztc_estimator
(head + rvq: the embedding and transformer blocks of the eps-ZTC
estimators), RVQ quantize/publish, counted decode, coefficient
reconstruction. The report lists the fired module classes from the
actual call path.

E2 (gt-route reconstruction class, exploratory): ground_truth route
mode carries the GT rows; at random init the decoder's coefficient
reconstruction is untrained, so reconstruction is NOT
coefficient-identity — the honest expectation is the init-contractive
class (near-flat output with model-colored artifacting), consistent
with every prior real-module render at init. The input-side view
(references through sparse_haar_prefix_device_view) must reproduce the
board exactly; that is the document-boundary check.

E3 (iso documents carry distinct channels, pre-model): measured at the
document level on references.values — per-channel plane extraction
must show pairwise-distinct channels for the iso board (isoluminant
chroma edges), and the input-side view video must be the pink/teal
board. Gray board documents carry three equal channels by content.

## Videos (registered inventory)

modeltrue_input_gray / modeltrue_input_iso (document-boundary check),
modeltrue_gt_route_gray / modeltrue_gt_route_iso (full model, GT
routes, random init), modeltrue_public_iso (full public codec at init
— the honest init baseline of the WHOLE pipeline). All through
src/data/video_export; kymographs viewed before verdicts; evidence to
figures/evidence_mirror/modeltrue_spinner/.

## Results (scored against the registrations above)

E1 CONFIRMED. 65 watched modules fired in every run (hooks on the live
model). The inventory (figures/evidence_mirror/modeltrue_spinner/
inventory_*.json) includes, from the actual call path:
a_epsilon_ztc_estimator.head.contextualizer.attention and
b_epsilon_ztc_estimator.head.contextualizer.attention
(dc_attention.projected_attention.ProjectedAttention — the estimator
transformer blocks), both estimators' rvq document-pooling chains
(ConfiguredProjection -> IndependentInputProjectionBank ->
_CachedFourOverSixLinear, the 2:4-lineage bank), encoder.metadata_rvq
(IntegerMetadataRVQ header tokens), route_token_embedding (program
token span), encoder.backbone and decoder.backbone (12
_PackedCausalBlock each, ProjectedAttention + _PackedSequenceMLP), and
decoder.metadata_embedding. RVQ quantize/publish and the counted
decode execute inside _execute_public_codec's call path
(execute_sit_with_capacity_growth / decode_sit_with_capacity_growth).
Zero bypasses: the documents themselves came from
haar_coefficients_from_child_moments + plane_inverse +
sparse_parseval_rms + stream_sparse_haar_ground_truth_ztc +
reject_sparse_coefficients — the shared dragon chain.

E2 CONFIRMED as registered. Document-boundary check exact: the
input-side videos are BYTE-IDENTICAL to the historical board renders
(modeltrue_input_gray.mp4 = 963,005 B = the 08-20 gt bytes;
modeltrue_input_iso.mp4 = 808,148 B = the iso gt bytes) — the
module-serialized documents decode back to the same frames
bit-for-bit through the eval's own prefix view. GT-route decode at
random init is the init-contractive colored-speckle class (viewed:
dense model-colored speckle, temporal streaking, a persistent
position-fixed seam), decoded_rows == GT rows every batch.

E3 CONFIRMED. Iso documents: channel distinctness 0.396-0.398 per
batch measured on references pre-model (gray board: 0.000, equal
channels by content); the input video is the pink/teal board.

Public mode at init (the whole-codec honest baseline): decoded rows
~32,78x vs GT ~19.4-20.0k (~1.65x over-retention from the init field),
render is a fine periodic quasi-stationary color texture (viewed), no
blacks anywhere — the eval state-poisoning fix holds on this new path.

Video inventory (ws-2 x264): input_gray 963,005; input_iso 808,148;
ground_truth_gray 4,379,203; ground_truth_iso 4,100,910; public_iso
2,648,569 B. Kymographs mirrored and viewed.

## Autoembed mode (registered BEFORE running)

Mode: same document pipeline (spinner_boards source, real
serialization), model pass = the projection pair ONLY —
encoder.project_scale_values directly into
decoder.project_content_rows. No backbones, no latent bottleneck, no
estimators in the value path: this mode is the projection-bank member
of the init family, and the header/estimator machinery is absent BY
TYPE here (a projection pair has no sequence, so there is nothing for
headers or estimators to condition).

Registered expectation E4: projection-pair-at-init on real documents
is STRUCTURE-PRESERVING with channel-coupling color artifacts — the
board's topology survives the round trip on both boards; the iso
board's pink/teal hue is scrambled to arbitrary hues (per the family
diptych); the gray board emerges colorized by the untrained coupling.
Byte inventory recorded; kymographs viewed before the verdict.

## Autoembed verdict (E4)

E4 PARTIAL. Confirmed: channel-coupling color artifacts on both
boards — the gray board emerges colorized (red/green/blue mottle) and
the iso board's pink/teal is fully scrambled (red/green/deep-blue
zones); hue-scrambling as registered. Weaker than registered:
structure preservation is FAINT, not crisp — the kymographs (viewed)
show content-following vertical streak texture inside dominant
position-fixed horizontal banding, unlike the earlier (non-module,
tool-local-document) diptych whose chirp trajectories survived
crisply. The module projection banks at init are closer to the
contractive end than the toy-document render suggested — a real
difference between the module banks and every stand-in, which is the
point of running the module code. Inventory: 3 watched modules fired
(the projection banks); header/estimator machinery absent BY TYPE in
this mode, as declared.

Autoembed bytes: modeltrue_autoembed_gray.mp4 2,554,697;
modeltrue_autoembed_iso.mp4 859,645. The grid is complete on ONE
document pipeline: autoembed / tensor autoencode (GT-route full model)
/ codec-GT / codec-public.
