# Vine capability audit: inventory, abnegations, differential, surface

Corpus: 104 aligned samples, 78 ledgered measurement rows, 7,023 classified
seams, 1,311 certified GEMM sites. Full agent analyses in the session
workflow wf_b44e73da-0dd; scripts under the session scratchpad. All numbers
computed from artifacts, none estimated by hand.

## 1. What the parsing actually produces (inventory)

52,757 pygraph nodes (82.1% carrying vine lines); 46,641 name-heuristic
dataflow edges (17.6% phantom call→leaf bridges); a control forest; a
616-name leaf-kernel vocabulary (69% of call expressions are opaque
leaves); TypeFlow union-find typing with 17,767 recorded conflicts;
manifest function map (1,917 fns — returns 54.5% T_Any); nominal structs
100% opaque (the NamedTuple field-struct path has never fired);
class_attribute_types (368,771 attrs, 57.9% external:*) — the single most
load-bearing metadata; dispatch hints exist for only 30% of the corpus.

## 2. Large-model time surface (627.2 ms of measured BIG-tier wall)

- 37.0% addressable by current mechanisms — but 182.6 ms of that is
  host-stall reclaimed by cudagraphs alone; realized fp8 wins net 13.4 ms
  and fp8 LOST time on 6 of 9 fired models.
- 38.5% stranded by NAMED abnegations: non-fired dense linears
  (qkv/proj/fc2 on bf16/bf16_unknown rungs) 106.5 ms; grouped 3x3 convs
  94.5 ms (regnety at an implied ~36 TF/s where the same die does 200 on
  dense linears — Inductor/cudnn demonstrably not optimal); authorized
  conv1x1 never fired that round 36.4 ms.
- 24.5% no mechanism designed: norms 54.2 ms, SDPA 29.8 ms, reshape/copy
  28.9 ms, explicit attention-map traffic 21.7 ms (swinv2_large is 43%
  cosine-attention maps and 82% no-mechanism; cait 46% talking-heads maps).

Bucket geomeans (best candidate vs inductor): <1ms 1.098, 1–10ms 1.131,
10–50ms 1.010, 50ms+ 1.537. The 10–50ms trough is the campaign.

## 3. Algorithmic differential vs Inductor (why these are ours)

Inductor is per-dynamo-graph and semantics-preserving BY CONTRACT. The
span computes what it cannot: (1) the numerics ladder with a-posteriori
parity — measured BF16 x3.31–4.65 on 84–231 ms ViTs where Inductor's
entire mode stack is x1.005–1.11; fp8/nvfp4 are the same lever squared,
scaling WITH model size; (2) whole-program interprocedural view (1 source
site = 24+ instances); (3) counterfactual self-composition; (4) the draw
distribution itself (population-calibrated gates, congruence-amortized
compilation); (5) persistent tile-local scheduling past the
kernel-per-node model (device-proven 1.57–1.72x, UNINTEGRATED); (6)
global layout assignment deleting the population-stable 11.3%
bijection-seam traffic (certificate-rich, UNMEASURED); (7) CUDA-graph
composition OVER rewritten programs (measured: composition beats both
parents).

## 4. Abnegation ledger (ranked by stranded large-model value)

1. bf16_unknown rung = the procrastinated interprocedural absorption walk:
   494/1311 sites (37.7%) stranded on "dataflow gap on some path"; 75% are
   the interprocedural-bridging class; concentrated on attention/pool/head
   owners of large ViTs. THE enabler for the 106.5 ms dense-linear pool.
2. Batched attention matmuls: recognize_matmul2d's 2D gate strands 88
   ALREADY-fp8-CERTIFIED attention matmul sites; attention grows O(L^2 d).
3. SDPA/attention-variant cores: 274 SDPA nodes in 39/104 samples; zero
   mechanisms. The non-standard variants (cosine, talking-heads) are
   exactly where torch's flash path does not apply and where parity-gated
   restructuring is legal for us and illegal for Inductor.
4. Grouped conv = block-diagonal contraction: 94.5 ms at ~36 TF/s implied.
   A recognizer + vendor-guts (bmm/grouped GEMM) extension, not a new idea.
5. Persistent macrokernels: 15 crush certificates (7 L2-resident, predicted
   up to 5x) wired to NO candidate; the 61/62-sample macro segments are the
   region grammar for it.
6. fp8 gate calibration: 9 fired models now carry (m,k,n)->win/loss in
   decision records; fit the gate from the population instead of the
   hand 2x-ridge margin that lost 6/9.
7. Site-matching funnel: 43% of authorized sites lost at fx_match
   (stack-trace file@line) — a multiplicative tax on every mechanism.
8. nvfp4 is presentation (24 certified sites run fp8; 444 weight_static
   sites are the real audience as width grows).
9. Patch-embed k=s convs: stride==kernel is exactly reshape+GEMM; cheap
   recognizer extension.
10. Layout/bijection assignment: 11.3% of all seams are relabelings whose
    strategy is "never materialize"; pure bandwidth; unmeasured.

Deprioritized with evidence: horizon caps bind ZERO times in 1,643 sites —
budget spent there is wasted. 98/103 stored plans are pre-schema-2:
re-derive (plans are derived artifacts, no fresh draws needed).

## 5. Unconsumed vector space (produced, feeding nothing)

Crush certificates; dependency-relation classes (region grammar beyond
contraction+pointwise); macro segments; 23 scan certificates (Blelloch
lowering of carried loops — a class Inductor cannot parallelize AT ALL);
congruence/WL classes (compile-once-per-isomorphism-class); fragment index
(blocked on perf sparsity 1/1060); predicted_us_saved (value-ordered
budgeting); chain frontier histograms (the intrinsic shopping list);
roster defect classes beyond host_sync; population families (fix an
exemplar, cover the family).
