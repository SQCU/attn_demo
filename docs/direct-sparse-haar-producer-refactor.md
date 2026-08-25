# Direct sparse Haar producer refactor

This note records the decomposition that survived source-to-source review of
the sparse analytic producer.  It is deliberately about data flow and public
function boundaries, not about preserving whichever kernel happens to be
current.  The current tree traversal remains a numerical reference only until
the direct producer matches it; it is not the desired production algorithm.

## The three executable boundaries

The production call graph now names the three transformations directly:

```text
synthesize_image_patterns(compiled_shader, source_operands, output_arenas)
  -> (compiled_pattern_stream, pattern_continuation)

stream_sparse_haar_ground_truth_ztc(pattern_or_frame_stream, haar_arena)
  -> (counted_ground_truth_coefficients, haar_continuation)

reject_sparse_coefficients(
    counted_ground_truth_coefficients,
    predicate(measure, operands),
    rejection_arena,
)
  -> (counted_selected_coefficients, rejection_continuation)
```

The tuples contain tensor views and device scalar state over caller-owned
arenas.  They do not contain copied coefficient lists, padded validity masks,
source dictionaries, or a source-specific continuation callback.  The source
updates the stable operands of its compiled pattern or raster stream; another
call to the Haar/ZTC function publishes the next counted span into the same
arena.  Rejection can consume either span without a host retirement or a
different coefficient representation.

The rejection boundary is literally higher order.  A
`CompiledCoefficientRejection` contains a compiled measure with its operands
and a compiled predicate with its operands.  The sole public function evaluates
`predicate(measure(coefficients, measure_operands), predicate_operands)`.
Consequently a weighting program with one operand or 120 operands changes the
operand relation and compiled leaf, not the upstream Haar transform, source
renderer, or sampler control flow.

Image pattern authorship is similarly construction-time composition.  The
configured shader is compiled to one straight-line callable; source kind and
artifact identity remain device tensor data.  Its output is only a packed
pattern program and stable continuation slots.  Haar, Morton addressing, ZTC,
epsilon selection, embedding, and viewing are not available at that boundary.

The former `sparse_document_renderer`, `sparse_document_scene`,
`sparse_document_synthesizer`, and compatibility alias were deleted after all
production callers migrated.  They are not retained as a second authority.

The exact workstation receipt for analytic sample identities 256--383 at four
scales remains 16,168 live rows, matching the pre-decomposition relation.
After warm-up, public stage latency was 0.80--0.90 ms and public transform plus
retirement was 4.57--14.96 ms as source complexity varied.  A six-call wall
receipt over the same public data-module API sustained approximately 12.5k
documents/s.

### 100,096-document data-plane receipt

The larger steady-state receipt establishes a concrete repository state in
which the analytic data plane is fast enough to supply ordinary autoencoder
training and evaluation.  It is not an enqueue-only microbenchmark and calls
no private renderer or publication method.  Every measured batch executes the
public composition

```text
acquire_coefficient_program(128)
  -> stage_coefficient_program(staged, 4)
  -> retire_coefficient_program(staged)
  -> release_coefficient_program(staged, consumer_stream)
```

over the equal-weight Dragon/text source configuration.  Text samples retain
the configured solid, checkerboard, and Dragon-SDF background distribution.
The configured rejection budget is 128 coefficient blocks per document.
Twelve construction, compilation, and capacity-growth batches were excluded;
the receipt then processed 100,096 documents in 782 batches on one RTX 5090.

```text
documents                                  100,096
elapsed                                       6.21094 s
document throughput                      16,116.08 /s
published-row throughput              2,058,444.73 /s
mean published rows/document                127.726
mean batch latency                            7.938 ms
p50 / p95 / p99 batch latency       7.937 / 8.519 / 8.776 ms
batch-latency coefficient of variation        5.67%
median host issue latency                      0.677 ms
median synchronized retirement wait            7.254 ms
```

The exact software and hardware envelope was:

```text
attn-demo             baa6809059ac5cde32ee7be2822bc65db5bf9430
de-fault-transformer  0e0cd11100360d4d58a1709e37569b2b5238a09a
dc-attention          2be80f69287a116c57d54ddd1c78557682d4a1ef
PyTorch               2.13.0+cu130
CUDA runtime          13.0
NVIDIA driver         595.84
accelerator           NVIDIA GeForce RTX 5090 (SM120)
```

This receipt proves the composed analytic
pattern-synthesis -> Haar/ground-truth-ZTC -> rejection/publication path at
that version boundary.  It does not certify the decoded-PNG frame source
discussed below and does not include token preparation or a neural forward or
backward pass.  Those are separate measured boundaries; neither may be folded
into this number after a later change.

### 100,608-document video/Dragon/text distribution receipt

The follow-up source-rate measurement uses the same public four-call boundary,
batch size 128, four admitted scales, and six excluded warm-up batches per
source span.  It gives equal document mass to video frames, Dragon, and text:
33,536 documents per arm.  The video arm is itself split equally between the
two configured cel-media populations.  Source spans are batch-homogeneous;
this measures a uniform source PDF without imposing the unrelated constraint
that every physical batch contain all three source kinds.

```text
source          documents        seconds      documents/s     rows/document
video              33,536        144.701           231.76       2,058.96 / 7,402.14
Dragon             33,536          1.422        23,581.50         108.17
text               33,536          3.256        10,299.04         147.65
uniform total     100,608        149.379           673.51
```

Video accounts for 96.9% of the measured distribution wall time.  Its first
population sustains 182.13 documents/s at 702.77 ms/batch: 597.69 ms issuing
CPU PNG decode/host packing and 105.03 ms awaiting accelerator completion.
The second sustains 318.57 documents/s at 401.77 ms/batch: 221.91 ms issuing
and 179.79 ms awaiting completion.  The latter population's batch-latency
coefficient of variation is 37.0%, above the 15% stability boundary.  The
analytic text receipt remains stable at 2.46% CV.  Dragon's very small median
latency (2.51 ms) is interrupted by content-dependent tails (10.95 ms p95), so
its 204% CV must not be hidden by its high aggregate rate.

This run also found a semantic error in the supposedly budgeted path.  The
source configuration supplies a 128-row rejection budget, but
`publish_sampled_epsilon_support` applies only the epsilon threshold.
`apply_counted_rejection_budget` is imported and exported by the device leaf
without being composed into the public rejection predicate.  The resulting
2,059--7,402 video rows/document are therefore not a valid 128-row budget
receipt.  They are useful specifically as the current rate-limit trace: PNG
decoding and host packing dominate, while missing count rejection also bloats
the coefficient relation delivered downstream.

The exact measured attn-demo revision is
`603268a686ec607df9d013eda7ade622225a91ed`; the DFT, DCA, PyTorch, CUDA,
driver, and accelerator envelope is unchanged from the preceding receipt.
The committed reproducer is
`tools/benchmark_sparse_source_distribution.py` and accepts source spans as
configuration operands rather than carrying a video-specific branch.

### Counted-carrier repair and repeated 100,608-document receipt

The raw text sample relation, coefficient-tree work relation, and reduced text
point relation are three different physical carriers.  Sharing the tree arena
with unreduced glyph samples made one high-detail text batch request a 9.49 GB
tree-work growth even though the published relation averaged fewer than one
hundred rows per document.  Revision `603dacb55` assigns raw samples their own
measured high-water carrier; the tree and reduced-point capacities no longer
grow when only that intermediate relation overflows.  The coefficient values,
reduction, source distribution, and caller-visible packed publication are
unchanged by this storage correction.

The same equal-document-PDF experiment was then repeated over 100,608 fresh
documents at batch size 128 and four admitted scales.  Every frame publication
remained below the configured 768-row bound.  Text and Dragon publications were
substantially smaller:

```text
source          documents        seconds      documents/s     rows/document
video              33,536         20.352          1,647.79         765.68
Dragon             33,536          0.713         47,006.62          29.48
text               33,536          5.027          6,670.57          97.60
uniform total     100,608         26.093          3,855.75              --
```

Against the preceding 673.51-document/s uniform receipt, this is 5.72 times
the aggregate source bandwidth, or 0.758 decimal orders of magnitude.  The
text producer is stable at 1.15% batch-latency CV.  Video is now the only
macroscopic source limit: its 1,647.79-document/s mean is accompanied by a
38.64 ms median, 150.86 ms p95, and 62.85% CV.  That tail belongs to planned
video decode/seek scheduling rather than coefficient publication and remains
the next source-side pipeline target.

The same receipt rejects the current decoded-PNG frame source as the acceptance
implementation: it spends about 577 ms per 128 documents in CPU PNG
decode/packing and 107--117 ms in full-raster coefficient discovery, for about
183 documents/s and roughly 264k rows before rejection.  The shared
Haar/ZTC/rejection boundary is no longer the cause.  Frame corpora must enter as
a retained accelerator media stream or as persisted outputs of the same
ground-truth Haar/ZTC function; repeatedly decoding PNG and rediscovering an
unchanged field during training cannot be presented as the sparse data engine.

### Counted-capacity and retained-video receipt

The next pass changed storage and scheduling without changing source meaning.
Counted intermediate arenas now reserve measured high water plus one eighth
rather than doubling every physical relation.  Raster scale zero and scale one
share the identical four child moments from which their approximation and
detail projections are formed.  Raster contribution publication initializes
only keys before a producer which overwrites every emitted value.  The video
ring retains six two-batch decode groups; this is the measured point which
amortizes one 256-frame encoded span without retaining the failed sixteen-batch
surface population.

On one SM120 accelerator, the individual steady receipts became:

```text
source          documents/s       rows/s       batch p50
video              3,123.57    2,395,781          24.37 ms
text               9,207.22      898,906          13.86 ms
Dragon            47,006.62    1,385,458           2.72 ms
```

A fresh equal-PDF run over 100,608 documents at revision `37e2b93a2`, using
33,536 documents from each source, measured 6,035.76 documents/s in aggregate.
Its longer video span measured 2,752.95 documents/s and 2,107,889 rows/s; text
measured 8,888.01 documents/s and 864,248 rows/s; Dragon measured 46,991.96
documents/s and 1,385,458 rows/s.  Against the earlier 3,855.75-document/s
100,608-document receipt, the composed distribution is 1.565 times faster.

Two tempting changes were rejected by end-to-end receipts.  Replacing the
width-16 shared reduction with register shuffles preserved its 8/4/2/1
arithmetic tree but reduced video throughput to 2,909.90 documents/s; register
occupancy cost more than the removed barriers.  Changing the decoder ring to
eight one-batch workers reduced retained surfaces but destroyed encoded-span
amortization, yielding 1,863.93 documents/s and a 103.15 ms batch median.

The remaining video tail is visible rather than hidden: the accepted long run
has a 24.66 ms median and 112.29 ms p95.  Decode futures currently retain full
RGB surfaces until the two-slot source caller asks for their coefficient
publication.  The next material pipeline change is therefore to consume a
planned decoded span immediately through the already-shared raster-to-Haar,
ZTC, rejection, and compaction functions, retain only the compact counted
coefficient result, and release the RGB surfaces.  This increases the legal
lookahead horizon without increasing resident raster storage or introducing a
second transform implementation.

## The useful strategy

The transcript already supplied the constructive algorithm:

> “Haar is linear. Every sparse source contribution can be scattered directly
> into its affected coefficient keys.”

> “A coordinate determines its scale and Morton ordinals independently. Morton
> ordering requires no neighbor traversal or autoregression.”

> “A pixel/primitive affects only one spatial cell per scale. With (K) sparse
> source contributions and (L) admitted scales, the work is approximately
> (O(KL)), independent of raster area.”

> “Haar coefficients need only four child moments. Those moments can be
> generated analytically or accumulated directly; they do not require
> recursively visiting every descendant.”

> “ZTC closure is a keyed bottom-up OR/reduction over significant
> coefficients. It does not require constructing the rejected nodes.”

Those observations prescribe this composition:

```text
source authoring
  -> counted sparse spatial contributions
  -> scale-parallel direct Haar scatter
  -> one keyed radix segmented reduction
  -> shared coefficient support and ZTC publication
```

The source-specific function ends after authoring a relation.  A text renderer
emits covered sample coordinates and optical-density contributions.  A solid,
checker, Dragon, frame, or later source emits the appropriate sparse points or
analytic moments.  None owns a Haar transform, Morton tree traversal, ZTC
implementation, or publication policy.

The codec-owned transform consumes only counted tensor relations.  A spatial
coordinate is data, not a Python object.  Scale and Morton address are computed
in parallel.  Duplicate spatial or coefficient keys are combined by the same
stable segmented-reduction functional.  The device logical count is
authoritative; physical arena capacity is storage, never an image property.

This is also the module boundary requested earlier:

> “write all of this as literal shared functional code that any dataset source
> imports from within our codec source instead of inlining.”

> “each generated data type needs to be factorized out into a function which
> can run either on cpu or on accelerator ... finally, each type needs to be run
> by the same ‘sparse dataset renderer caller’ which behaves exactly uniformly
> for all dataset sources”

The accelerator implementation is the active production implementation.  A
host implementation, where useful for an isolated reference, must implement
the same public relation and cannot become a silent fallback.

## The harmful strategies being retired

The repeated regressions share one shape: data leaked into program structure,
then the resulting serialization or capacity scan was mistaken for required
image work.

> “The configured Dragon Triton renderer is silently replaced with CPU Torch
> because the data module is opened on CPU.”

That made backend selection implicit and introduced a semantically different
algorithm.  A configured producer now either constructs its declared backend
or fails at construction.

> “execute_stable_counted_epsilon_ztc_route() iterates over scales in Python
> and launches kernels with SCALE=scale and SCALES=scale_count as compile-time
> constants.”

That turned scale depth from tensor data into a serial launch and compilation
schedule.  Scale is an integer operand used by the scatter, never a host loop
or specialization identity.

> “it expands and sorts chromatic glyph pixels on the host, then evaluates
> dragon/checker/solid background logic together inside every text traversal
> lane.”

That coupled independent source authoring, repeated spatial discovery, and
forced transfers between responsibilities.  Text coverage, background
evaluation, direct Haar scatter, and reduction are separate composed
functionals.

> “The benchmark runs frontier sampling before its compile/warm-up boundary.”

That measured setup rather than the public steady operation.  Performance
receipts must use real public inputs, warm the same production callable, and
synchronize the measured boundary.  Enqueue or asynchronous retirement times
are not kernel latency.

> “the first version scans the full high-water text hash across every scale.”

The hash table was a capacity-shaped intermediate.  It introduced probing,
epoch state, active-slot publication, full-capacity scans, and duplicate
spatial lookup merely to recover a keyed relation that radix reduction already
represents directly.  The replacement emits raw counted optical-density rows,
reduces equal `(document, row, column)` keys once, evaluates one composed sample
per surviving point, and scatters those points to Haar coefficients.

The active tree producer exposed the same structural error in another form: a
representative batch materialized 943,996 intermediate quadtree regions to
publish 17,548 coefficient blocks, about 54 intermediate nodes per retained
block.  It avoided a dense raster but still computed the rejected tree.  Direct
scatter removes that intermediate address space entirely.

The general prohibition follows from the representation rather than style:

> “remember that even our metadata about scales and maskedness is sparse in the
> fully sparse autoencoder defs so loops are extra forbidden and only
> scattergather shaped implementations can ever be correct”

## Replacement functionals

The text tranche is the first replacement because it presently causes the
largest redundant spatial discovery:

1. Count covered output samples for every authored glyph/channel in parallel.
2. Prefix-scan those counts into caller-owned raw-row storage.
3. Emit keyed optical-density contributions directly, with no open-address
   insertion, probe, epoch, or active-slot list.
4. Radix-reduce equal spatial keys and saturate their summed density.
5. Evaluate background and text compositing once per reduced spatial point.
6. Call the shared point-to-Haar scatter across all admitted scales.
7. Radix-reduce equal coefficient keys and call shared ZTC publication.

The next tranche replaces background quadtree expansion with source-authored
analytic points or moments using the same transform and publication boundary.
No source is permitted to copy these seven steps into its renderer.

## Acceptance boundary

The replacement is accepted when all of the following hold on the workstation
accelerator:

- Identical authored inputs produce the same counted coefficient addresses,
  support topology, and values as the current reference within the existing
  floating-point tolerance.
- The active source call contains no host scale loop, tree walk, open-address
  hash scan, capacity-derived validity semantics, CPU fallback, or source-space
  enumeration.
- Runtime and storage scale with authored sparse contributions, admitted depth,
  and retained coefficient rows—not raster area or the unvisited quadtree.
- The same transform and publication functions are imported by every source.
- Batch-128, four-scale source production moves from the current 3.7–4.4 ms
  synchronized receipt toward the approximately 1 ms budget without changing
  the dataset definition.

Once parity is established, the current tree and hash implementations are
deleted from the production call graph rather than retained as fallbacks.

## What the implementation measurements adjudicated

The useful performance instruction was the broad one:

> “then get rid of every serialization and reduce the bottleneck of the source
> production to ~1ms per batch of images. you have a *gpu* and a data structure
> which is *totally geometrically defined*.”

The first direct relation made that geometry explicit, but one attempted
decomposition still expanded roughly 650,000 sparse font-coverage samples into
7–10 million output contributions.  Its emitter alone took 62.45 ms.  This was
the wrong direction even though it was nominally “sparse”: it exchanged a hash
scan for a much larger intermediate relation.  It was reverted rather than
incrementally decorated.

The retained decomposition emits output-geometry candidates in parallel,
compacts the live spatial relation before radix reduction, evaluates one value
per surviving point, and prefixes the background relation directly into the
point-to-Haar scatter.  Consequently there is one coefficient reduction rather
than a text reduction, concatenation, and second reduction.  On the fixed
batch-128 workstation sample, synchronized GPU time moved from 8.789 ms for the
initial direct relation to 6.903 ms after live-point compaction and 5.686 ms
after fusing prefix publication with Haar scatter.  The direct emitter itself
is 0.279 ms; the remaining time is chiefly relation initialization, story/text
authoring and evaluation, radix aggregation, and tree publication.

The functional comparison against the pre-refactor direct producer retained
identical document, scale, Morton-ordinal, and successor-mask relations.  The
largest coefficient difference was 9.54e-7 and the largest field-coordinate
difference was 6.20e-6, both attributable to the changed floating-point
reduction grouping rather than a changed dataset definition.

This measurement also sharpens the harmful-strategy warning:

> “are you sure there wasn't a version of this data preparation code which was
> like i dunno let's say at least 200x faster than the iterative approaches
> you're bouncing around earlier in the repo history, which was then mutated or
> bungled somehow when an edit affecting some unrelated property decided to
> replace the entire function inline instead of factorizing or decomposing
> behaviors”

Replacing one pathological intermediate with another is not the refactor.  The
review criterion is the size and lifetime of each counted relation and the
number of reductions and launches composed around it.  The active producer now
contains no open-address text hash, epoch state, active-slot scan, or separate
relation-concatenation pass; those dead implementations and their workspace
state have been deleted rather than kept as alternate paths.

The next performance boundary is therefore not “optimize the hash.”  It is to
stop enumerating millions of output-geometry candidate locations when glyph
coverage can be lowered to analytic point or moment contributions with bounded
intermediate cardinality, while retaining the same shared scatter, reduction,
and publication calls.

## Structural receipt

The deterministic source-graph comparison over the exact five-file baseline
moved from 6,564 to 5,476 lines, 122 to 109 definitions, 106 to 94 normalized
behaviors, 55 to 45 call edges, and 78 to 61 loops.  The new
`text_sparse_point_compiler.py` did not exist in that saved path set.  Including
it makes the current graph six files, 6,249 lines, 120 definitions, 104
behaviors, 52 call edges, and 67 loops—still smaller than the old graph while
providing the new direct relation.

This is not yet a clean terminal structure.  The source-shape confrontation
still identifies `analytic_field_triton.py` (2,471 lines),
`sparse_haar_functional.py` (981 lines), and
`text_sparse_point_compiler.py` (773 lines) as accumulated modules.  The next
split must follow the already-distinct relations—text authoring, counted point
publication, spatial reduction/value evaluation, and codec-owned Haar
scatter—not introduce wrapper types or another scheduler.

## Configured producer function composition

The subsequent review found a separate inversion at the source/compiler
boundary. Source configuration selected renderer functions, but scene
authorship reduced them to integer tags. The coefficient kernel then decoded
those tags inside a universal field traversal, evaluated several unrelated
renderer algebras under masks, and selected one result. This erased the
configured function precisely where specialization and composition belonged.

The corrected data flow is:

```text
renderer configuration
  -> ordered coefficient-moment functionals
  -> construction-time composition compiler
  -> one configured moment functional

authored document identity + artifact identity
  -> one device producer-ordinal scheduler
  -> producer ordinal per document

configured moment functional
  + producer ordinals
  + counted geometry wave
  -> one coefficient contribution relation
```

The producer ordinal has no renderer semantics in the shared kernel. It is
only an index into the ordered function composition emitted for this source
configuration. Numerical leaf functions never inspect source-kind tags, and
shared geometry code never names Dragon, text, solid, checkerboard, or a later
source.

Triton does not treat a tuple of JIT functions as an indexable compile-time
value. Calling the whole tree once per leaf was therefore tried and rejected:
on batch 128 it produced 5.95--18.30 ms source calls with 47.5% coefficient of
variation and, for the checked eight-document sample, changed the published
row count from the reference 917 to 888. The rejected implementation remains
in commit `c6fd258c7` as evidence rather than an alternate path.

The retained implementation compiles the configured tuple into one ordinary
Triton functional at source construction. The hot kernel calls that one
functional once per visited node; there is no renderer loop, global renderer
switch, duplicated tree, or fixed four-renderer ABI. On the same ws-1 device,
the exact batch-128, four-scale, sample-ID 256--383 comparison measured:

| implementation | mean synchronized source latency | rows |
|---|---:|---:|
| pre-change `5f339dc27` | 5.9596 ms | 16,168 |
| configured composition `88c99d760` | 5.9637 ms | 16,168 |

The configured version's fixed-input coefficient of variation was 0.68%.
This establishes non-regression of the compiler boundary, not completion of
the producer-performance work.

The source-shape comparison over the original eight-file tranche changed from
125 definitions, 97 normalized behaviors, and 98 call edges to 128, 101, and
95 respectively. The removed mixed evaluator explains the edge reduction;
the construction compiler is a new behavior and lives outside that original
path set. The remaining finding is still `FUNCTION_THICKET` in
`analytic_coefficient_tree_triton.py`: host-authored scale waves and an
intermediate coefficient tree remain production work. The final direct
producer must delete that traversal, not conceal it behind the configured
functional.

## Compact text and retained-video continuation

The next tranche applied two different lifetime reductions at the source
boundary.  Text samples are now emitted directly into their compact spatial
relation; the former raw candidate relation and its hundreds-of-megabytes
per-slot lifetime no longer exist.  The final emitter evaluates each candidate
once, performs a tile-local compaction, and reserves one output segment per
tile.  The existing radix reduction remains the sole authority for canonical
`(document, row, column)` order.  On the same 8,192-document, batch-128,
four-scale span, the predecessor and replacement published the identical
796,941 coefficient rows:

```text
text implementation                 documents/s     batch p50
two-pass compact emitter               9,158.25        13.982 ms
one-pass compact emitter                9,455.47        13.545 ms
```

This is a storage correction and a 3.25% sustained speedup, not the terminal
text producer.  Its remaining cost is the enumeration of output-geometry
glyph candidates and the subsequent radix/tree publication.  Reintroducing a
raw candidate carrier to avoid that enumeration would merely restore the
discarded memory pathology.

Video decode now passes each planned decoded span immediately through the
same raster moment, Haar, ZTC, rejection, and counted-compaction functions
used by every raster source.  A bounded lookahead ring retains only the compact
coefficient carrier; the RGB DLPack surfaces are released as soon as their
copy-completion event is ordered.  No second transform exists in the decoder
or retained-carrier code.

The raster leaf itself was then reduced from one full-raster scan per admitted
detail scale to one finest-scale pixel scan plus scale-parallel moment
reductions.  Finest moment totals are retained in an affine row-major relation
for hierarchy reads while the caller-visible child moments remain in compact
Morton order.  Compact-Morton inversion is evaluated once per coefficient
subwarp and shared by its sixteen lanes, rather than recomputed sixteen times.
At revision `a1f392565`, a sustained 8,192-document video span published the
same 6,276,286 rows as its predecessors and measured:

```text
documents/s       rows/s       batch p50       batch p95
   3,284.32     2,516,275         26.56 ms       141.30 ms
```

Increasing configured decode lookahead from six to twelve workers was measured
and rejected: it did not improve the long source-distribution receipt enough
to justify twice the retained surface population.  The ablation is preserved
in commit `380ffb6ff` rather than left as a selectable source profile.  The
long tail is now encoded-video decode/seek work: utilization samples reached
73--86% on the decoder engine while SM utilization varied between 10% and 73%.
The shared Haar median is no longer the sustained limit.

One scheduling experiment is retained as negative evidence.  Revision
`e4282fa92` placed the two complete raster transforms on separate CUDA streams.
It reduced some already-prefetched batch waits to 3.35 ms but made color
conversion and coefficient publication compete for the same accelerator,
lowering a 100,608-document equal-PDF video/text/Dragon receipt to 5,786.14
documents/s.  The accepted composition keeps the decoder-ready event explicit
but schedules complete transforms on one source-owned device stream.  This is
the important distinction: independent relations and readiness events are
functional boundaries; concurrent execution is a scheduling decision and is
accepted only when the end-to-end source distribution gets faster.

The bounded six-file source-shape comparison records the price of this
behavior.  It moved from 2,323 lines, 67 definitions, 62 normalized behaviors,
and 45 call edges to 2,587 lines, 76 definitions, 71 behaviors, and 55 call
edges.  The added surface purchased deterministic video demand compilation,
bounded retained coefficient lookahead, and one-scan raster pyramids; behavior
and definitions grew together rather than as alias-only drift.  The remaining
`MEGAFILE_GRAVITY` finding is concrete: `frame_sparse_documents.py` is 971
lines and still owns allocation, source construction, transform scheduling,
and retirement.  Its required quotient is the already-named retained
coefficient relation and its arrival/release operations—not a wrapper class,
callback registry, or a second source interface.

The final 100,608-document equal-PDF receipt at revision `05f727fa0` measured
5,981.12 documents/s: video 2,700.54, text 9,088.76, and Dragon 47,044.78
documents/s over 33,536 documents from each source.  This is effectively flat
against the preceding 6,035.76-document/s aggregate while removing the large
text candidate carrier and bounding RGB lifetime.  The next order of magnitude
cannot honestly be attributed to another Haar tweak.  A direct RGB-versus-P010
decoder receipt measured 1,796.82 versus 1,797.59 frames/s for one decoder;
native surfaces do not change the encoded-video ceiling.

The source boundary scales normally across accelerator-local media engines.
Two concurrent, unmodified source pipelines on ws-2 measured 2,716.30 and
2,726.36 video documents/s, or 5,442.66 documents/s in aggregate, without
P2P transport or shared host objects.  Four training accelerators therefore
provide approximately 10.9k video documents/s of aggregate input bandwidth at
this corpus resolution.  A future dedicated-loader topology may transfer the
already compact coefficient carrier over P2P; it must not transmit RGB or
introduce a second video-to-Haar implementation.

## Serial video decode boundary

The decoder-engine receipt above located a ceiling; it did not define the
accepted video-source boundary.  A video input is a specified serial syntax,
not an API which promises a raster frame.  The accepted boundary is:

```text
container bytes
  -> access-unit byte spans and presentation/reference identities
  -> codec parameter sets and slice headers
  -> entropy-coded macroblock/block syntax
  -> prediction references/motion plus quantized transform coefficients
  -> caller-queried child moments
  -> shared sparse Haar, ZTC, rejection, and counted publication
```

The codec parser returns a tensor program describing block positions,
prediction kinds, reference identities, motion, quantization, transform scans,
and coefficient values.  It does not return RGB, choose coefficient support,
run Haar, or invoke a source scheduler.  The sparse source caller supplies its
queried work relation and rejection predicate.  Reconstruction of reference
samples and inverse transform work is restricted to the dependency closure of
those queries, and its four-child moments enter the same public relation used
by every other source.

The initial native format surface is Matroska plus length-prefixed H.264/AVC.
Its first codec tranche is progressive 8-bit 4:2:0 High-profile CABAC: parameter-set
parsing, exact slice-data offsets, CABAC context initialization, I-slice
macroblock prediction syntax, coded-block flags, significant maps, and signed
quantized 4x4/8x8 transform coefficients.  Inter prediction extends the same
block program rather than introducing another decoder interface.  HEVC is a
second codec implementation behind that identical program relation.

This supersedes RGB/P010 decoder surfaces as the production path.  Such frame
APIs may remain only as output-oracle comparisons while the native decoder is
validated.  They are not data preparation, a fallback, or an alternate
training source.  No decoded-frame archive or coefficient archive is part of
the execution model: future sample identities determine keyframe-rooted byte
spans, live packet transport reads those spans, and the block program is
consumed before its bounded staging slot is retired.

The first serial receipt was taken on ws-1 from the 1912-by-802 AVC stream in
the third *Animatrix* segment.  One 1,016-byte IDR access unit lowered to the
exact coded 120-by-51 macroblock domain, four nonzero transform blocks, and
seven signed quantized coefficients.  The reference C++ syntax decoder
sustained 3,185 such access units per second after warm-up.  This is a syntax
correctness receipt, not the final throughput result: the accepted
accelerator implementation batches the independent slice lanes from the
preplanned sampling horizon and publishes into counted caller-owned arenas.

The receipt also exposed why a codec block program must preserve codec-level
sparsity rather than expand a video into macroblock-shaped frame storage.  A
fully inherited inter frame is one frame reference plus no exception blocks;
it is not thousands of materialized `skip` rows.  Intra/inter mode runs,
prediction references, motion residuals, and transform-coefficient exceptions
are relations in the program.  The moment consumer evaluates only their
caller-queried dependency closure.  This keeps the direct serial decoder
compatible with the same budget operand that controls generated text,
procedural geometry, and ordinary image sources.

The direct CUDA tranche subsequently measured the complete packed-slice
front end through CABAC I/P/B macroblock syntax, prediction partitions, and
signed transform-coefficient publication on one RTX 5090.  Its 64-byte
macroblock rows point directly to contiguous 32-byte prediction and transform
row spans; four counted 64-row page families replace globally contended
per-row allocation.  Resolved motion state is stored component-major across
independent entropy lanes, while only the literal left and top-left causal
state is carried within a lane.  No raster frame or dense coefficient plane is
produced.

The same AOT kernel and media horizon measured:

| access units | median latency | access units/s |
|---:|---:|---:|
| 1,000 | 248.56 ms | 4,023.16 |
| 4,000 | 473.66 ms | 8,444.93 |
| 6,000 | 503.71 ms | 11,911.50 |
| 13,763, resolved references and queried transform inversion | 1,339.64 ms | 10,273.64 |
| 13,763, plus queried macroblock residual assembly | 1,391.18 ms | 9,893.05 |

All runs used one device lowering call and returned the same counted
program schema without publication overflow.  The scaling curve is the
operational reason the presentation-order sampler compiles a future decode
horizon: independent serial entropy machines must be numerous enough to fill
resident warp capacity.  It is not permission to size intermediate storage by
the entire horizon.  The program is consumed through a bounded page ring; the
future byte schedule and resident program capacity remain independent.

The latter two rows use the keyframe-rooted four-slot schedule over the first
*Animatrix* stream.  Transform inversion and residual assembly are distinct
device functionals: the former returns one counted spatial block per coded
transform, and the latter joins those blocks through the macroblock's direct
transform span into the queried macroblock relation.  Their combined measured
increment is about 1% of the syntax/reference path.

Prediction closure is now one further composed functional.  The entropy pass
publishes compact direct-address topology while transform/value rows remain
conditioned by the caller's sparse macroblock hash.  The closure consumes that
topology, resolved slice-reference lists, and the same counted query relation.
It appends intra-neighbor and motion-filter dependencies to that relation by
device-side rejection/hash insertion.  One cooperative grid processes every
row of a dependency wave in parallel; only the graph depth separates waves.
There is no Python depth loop, entropy replay, host count read, or row-capacity
validity mask.

Two rejected physical organizations explain the current one.  Reusing the
selected-program page allocator for all topology rows caused global page
allocation contention and overflow.  A persistent work-stealing kernel then
made every row contend on one global head and spent about 1.27 seconds closing
only tens of thousands of nodes.  Direct-address topology plus cooperative
wave scatter reduced that closure to the small remainder of the ordinary
syntax pass.

The topology-only 13,763-access-unit, four-slot path closed 194,304--246,400
root queries to 261,309--402,828 macroblocks per slot.  Twenty identical-work
repetitions measured a 1,265.47 ms median, 10,875.81 access units/s, and 4.60%
latency coefficient of variation.  Ring storage is compiled per scheduled
slot; assigning every slot the largest packet horizon instead attempted a
fourth 5.51 GiB topology allocation and is not retained.

Value availability no longer requires a second CABAC pass.  The direct
macroblock row now retains physical spans into the ordinary variable-length
prediction and transform relations, and the same entropy pass publishes every
nonzero coefficient belonging to those transforms.  At 13,763 access units,
that complete one-pass syntax relation measured 1,340.57 ms, 10,266.52 access
units/s, and 4.15% latency coefficient of variation.  Its four slots retained
9.44--12.45 million prediction rows, 2.98--4.44 million transform rows, and
6.92--9.76 million nonzero coefficients without a raster frame or dense
spatial coefficient plane.

Residual production is also query-conditioned.  One public functional derives
every queried macroblock's direct topology address, calls the shared integer
inverse-transform functional for only that macroblock's transform span, and
emits one closure-sized 384-sample residual row.  It supersedes the former
capacity-sized spatial-transform carrier.  The full syntax, closure, and
residual path measured 1,378.82 ms, 9,981.76 access units/s, and 10.03% latency
coefficient of variation.  The remaining image decode work is reference-sample
prediction, deblocking, RGB child-moment accumulation, and shared Haar
publication; none licenses expansion into raster frames or dense spatial
coefficient rows.

Reference-sample closure distinguishes two requirements on the same sparse
macroblock key.  A prediction dependency needs the neighbor's pre-deblock
samples.  An inter reference needs its deblocked samples, which additionally
closes over only that macroblock's filter neighbors.  Treating both as one
untyped edge recursively grew the requested relation toward whole frames and
is retained only as rejected evidence.  The typed monotone relation closes
194,304--246,400 roots to 437,179--732,760 rows across the four full-horizon
slots.

The device fixed point now carries two counted frontier queues rather than
rescanning all accumulated rows after each wave.  One queued bit coalesces
concurrent requirement upgrades, while one device scalar broadcasts the next
frontier count to the cooperative grid.  The latter is essential: allowing
each block to read a counter while block zero reset it produced a semantically
incomplete 462,260-row first slot and is preserved in the rejected
`655c93bfa` revision.  The corrected full path measured 1,436.92 ms,
9,578.09 access units/s, and 5.55% latency coefficient of variation.  This is
only about 1.5% faster than the correct whole-relation scan; it removes
asymptotic repeated work but does not pretend closure bookkeeping is the next
throughput lever.

## Compiled width of the complete sparse-video path

The complete coefficient path is composed from six separately callable
functionals. Their current source boundaries are:

1. serial packet syntax to the block program in `avc_program_cuda.cu` (with
   direct-prediction normalization in `avc_direct_prediction_cuda.cu`);
2. caller moment queries to typed prediction closure in
   `avc_prediction_dependency_cuda.cu`;
3. counted closure rows to causal packet wave relations in
   `avc_sample_schedule_cuda.cu`;
4. wave relations to sparse reconstructed/deblocked macroblock samples in
   `avc_sample_reconstruction_cuda.cu`;
5. queried sample tiles to four-child moments in
   `avc_query_child_moments_cuda.cu`; and
6. the shared moment-to-Haar-to-ZTC-to-rejection composition in
   `video_sparse_coefficient_publication.py`.

`video_sparse_decode.py` is the ordinary tuple-returning composition of those
leaves. It contains no codec implementation of its own. The future sample
compiler in `video_decode_compiler.py` lowers presentation samples to
keyframe-rooted demands, partitions whole causal demands into bounded ring
slots, and records the exact sample, demand, access-unit, causal-depth,
coefficient-byte, and optimistic resident-wave widths of every slot. Source
construction therefore decides temporal width before execution; image depth
or a Python loop is not a kernel specialization.

The relevant widths are different:

- serial entropy depth is within a slice, while independent slices and GOPs
  provide the entropy width;
- reference depth is within one keyframe-rooted demand, while demands provide
  the reconstruction width;
- dependency closure, schedule scatter, moment evaluation, and coefficient
  publication are row- or tile-parallel;
- the coefficient carrier itself costs about 210 KiB/frame at 548 rows and
  384 bytes/row, only about 2.1 GB/s at 10,000 frames/s.

The 1,000-frame contiguous-prefix workload contains only seven GOP demands and
is consequently a latency/underfill receipt, not the wide-source throughput
point. On that exact workload, the accepted resident implementation moved
from approximately 255 to 328 and then 341.78 frames/s as CTA reconstruction
and empty-level execution were corrected. Three subsequent organizations were
measured and removed in separate commits:

- assigning every macroblock phase a globally contended task-ring entry fell
  to 139.86 frames/s;
- compiling one, two, four, or eight warps per macroblock from a cost which
  omitted cooperative barrier participation fell to 149.25 frames/s; and
- cooperatively staging the bounded 6,912-byte inter-reference neighborhood
  fell to 166.44 frames/s because its shared-memory footprint reduced resident
  causal width.

These results distinguish traffic reduction from useful parallelism. The next
schedule is compiled from independent GOP/slice/tile width, and the production
functionals remain separately callable rather than being fused into one
format-specific traversal.

### Exact width compiler and complete-path receipt

The execution compiler no longer treats a training publication batch as the
storage or scheduling unit of the serial codec.  It first preserves whole
keyframe-rooted causal demands and packs those demands into resident program
slots.  It independently packs the sampled coefficient budgets which consume
each resident program into publication batches.  A large GOP can therefore be
decoded once and feed several bounded coefficient publications; a small model
batch can share one wide entropy horizon with other future batches.  Neither
case replays the codec merely to satisfy an unrelated tensor batch shape.

The bounds are compiled from the registered kernels and the selected device.
On the measured SM120 accelerator the current exact kernels report:

```text
resident CABAC lanes                         43,520
resident reconstruction CTAs                   340
maximum CTAs in one causal demand cluster       16
```

The compiler records per-program-slot entropy-lane fill and reconstruction-CTA
fill, and per-publication-batch sample, coefficient-row, and coefficient-byte
counts.  Storage maxima remain explicit caller operands.  They limit arenas;
they do not become a second estimate of useful parallel width.

After direct `(packet, macroblock address) -> counted sample row` publication,
hardware-derived cluster width, and full residual-program retention for every
node admitted by topology closure, the exact 1,536-document path measured:

```text
decoded access units                         1,927
queried root contributions                  98,304
reconstructed unique macroblocks         2,138,764
serial syntax                                  846--852 ms
sample reconstruction/deblocking             1,650--1,653 ms
complete path                                 2,533--2,542 ms
complete throughput                              604--606 documents/s
latency coefficient of variation                   0.50--0.53%
```

That receipt presents only 4.43% of resident CABAC lane width, but presents
320 of 340 resident reconstruction CTAs.  The two remaining scaling arms are
therefore categorically different:

- entropy throughput comes from compiling a sufficiently wide collection of
  independent slices and GOPs from the future sampling horizon;
- reconstruction throughput comes from reducing causal/barrier epochs and
  increasing exact work per resident tile, not by inventing parallelism inside
  one entropy chain.

Two locally plausible changes were measured and removed.  Allocating program
pages in bundles of up to sixteen changed complete throughput by about 0.1%;
allocator atomics were not the entropy limit.  Precomputing separable
interpolation tiles changed complete throughput from 606.4 to 604.3
documents/s; its additional barriers cancelled its arithmetic reuse.  Neither
organization remains as an alternate implementation.  Compiling each
macroblock's coefficient-support cells once for deblocking is retained because
it removes repeated transform-program scans without introducing a second
algorithm, although its current whole-path effect is neutral.

### Production-source review boundary

The useful implementation pattern is one public composition whose operands
are compiled before execution.  Presentation order and decode order are two
tensor relations over the same sampled identities.  A small resident ring owns
storage and CUDA events; media parameters, packet spans, coefficient budgets,
epsilon operands, and publication rows remain scheduled operands.  Each slot
calls the six functionals above and returns counted coefficient storage plus
its continuation without copying or converting through RGB.  Stream-authored
SPS/PPS/VUI state supplies image geometry and color conversion.  The future
sampling horizon increases independent entropy and reconstruction width; it
does not allocate one decoder workspace per future batch.

Several approaches were useful only as evidence of what the production source
must not do:

- A scalar C++ decoder established neither the production ABI nor the required
  width.  The required operation is the accelerator composition itself.
- A benchmark which supplied hand-authored capacities, global parameter sets,
  or a fixed BT.709 transform did not exercise the source contract.  Those
  values are compiled from the selected packet relation and encoded stream.
- An NVDEC/PyNVVideoCodec path which materialized RGB never called the sparse
  coefficient kernels and was therefore an alternate task, not a slower
  backend.  It was removed rather than retained as a fallback.
- A physical arena extent is never a logical document extent.  Publication,
  retention, model preparation, and statistics consume the device logical row
  count; unused capacity is neither copied nor embedded.
- Approximately 10,000 access units/s describes the serial syntax front end.
  It is not a complete sparse-coefficient-source result.  Only the composed
  six-functional path may report output documents/s.

This boundary makes later optimization local: a reconstruction kernel may be
replaced without changing sampling, packet transport, moment publication, or
Haar/ZTC/rejection semantics.  Conversely, adding a source feature cannot
inline or replace those leaves merely because it is introduced through a
dataset configuration.

### Compiled ownership boundary

The future-plan compiler owns every permutation and every physical extent.
For each resident program and coefficient publication it emits compact
scale-major group offsets, exact work counts, exact document and coefficient
counts, conservative sparse-contribution bounds, contiguous pinned operand
columns, and the program slot that owns the publication.  It does not emit a
dense coefficient tree or a raster.

Construction reduces those relations to one exact high-water per physical
double-buffer parity and allocates the reusable arenas once.  In particular,
sample-reconstruction capacity follows the compiled unique
`(packet, macroblock)` bound; repeated coefficient contributions retain their
separate publication bound.  Neither uses the configured dense macroblock
envelope.  Document, coefficient, brick-work, metadata, color, and rejection
storage each follow their own compiled extent.  One extent is never substituted
for another “just in case.”

Execution has one form.  It narrows the owned arenas, asynchronously copies
contiguous planned columns, expands only the selected brick work into the
caller-owned publication view, and invokes the shared moment, Haar, ZTC, and
rejection functionals.  Color transforms are a resident-superwindow result and
are gathered into publication storage; they are not recomputed per consumer
batch.  There is no allocation, indexed host temporary, optional prior arena,
capacity scan, grow/replay, alternate source path, or host decision derived
from a device count in this sequence.  Tensor predicates and counted terminals
remain operands of fixed calls rather than authorities over the call graph.
