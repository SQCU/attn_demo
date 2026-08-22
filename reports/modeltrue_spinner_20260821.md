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
