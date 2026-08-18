# Direct sparse Haar producer refactor

This note records the decomposition that survived source-to-source review of
the sparse analytic producer.  It is deliberately about data flow and public
function boundaries, not about preserving whichever kernel happens to be
current.  The current tree traversal remains a numerical reference only until
the direct producer matches it; it is not the desired production algorithm.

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
