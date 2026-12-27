# From a released field to CCC bytes, dictionary IDs and training windows

The [verbatim assignment](ccc-tile-assignment-verbatim.md) gives the algorithm. The [dictionary cost analysis](ccc-dictionary-tile-algorithm.md) specifies the literal input, output, recurrence and workspace. Its input here is a borrowed indexed source. The existing HC01 observation is the original display clock and the composited colour field. An archive can also describe the original file bytes and their parser-declared spans. Those are separate observations of the same work. Reconstruct the file from the latter and the displays from the former.

## Where each operation lives

Field callers enter [program::issue](../src/data/cca/field_program.h) directly or through its synchronous `encode` wrapper with a release and a sink. A different sink changes who consumes the published spans. It has no say in their content, ordering or cuts.

| Operation | Implementation | What is passed onward |
|---|---|---|
| Parse, restrict and expand | [field_indexed.h](../src/data/cca/field_indexed.h), [field_flow.h](../src/data/cca/field_flow.h) | Borrowed descriptor and palette views, then local runs on intersecting squares. Empty intersections settle a prerequisite. |
| Compose temporal intervals | [field_time.h](../src/data/cca/field_time.h) | Sparse assignments for the most recent display and the carry into the next event. |
| Lift changed sites | [field_resident.h](../src/data/cca/field_resident.h) | A rank query for old and new values, three detail bands and a sparse low assignment to the enclosing square. |
| Change colour basis, project and round | [field_machine.h](../src/data/cca/field_machine.h), [field_project.h](../src/data/cca/field_project.h), [AIR lowering](../src/data/air/field.h) | A rank word for each occupied result with four presence masks, digits and excess bytes. |
| Give ranks their enclosing order | [field_geometry.h](../src/data/cca/field_geometry.h), [field_rank.h](../src/data/cca/field_rank.h), [field_order.h](../src/data/cca/field_order.h) | Ordered views. Intersections of adjacent support words combine by bitwise OR. |
| Disclose support before values | [ccctok.h](../src/data/ccctok.h), [field_disclosure.h](../src/data/cca/field_disclosure.h) | One header rule and one placement product. Byte spans and projected fields differ in how their payloads are read. |
| Spell roles and combine unresolved edges | [clodtok_tiles.h](../src/data/clodtok_tiles.h), [clodtok_book.h](../src/data/clodtok_book.h), [clodtok.h](../src/data/clodtok.h) | The same dictionary program serves raw intervals, borrowed pages, structural words, fitting and replay. |
| Publish or consume | [field_disclosure.h](../src/data/cca/field_disclosure.h), [field_tape.h](../src/data/cca/field_tape.h), [clodtok.h](../src/data/clodtok.h) | Byte views, ID views, a paired observation, scoped windows or direct writes at final offsets. |

## Placement is shared by the forward and inverse operations

The [operation table](../src/data/tile_program.def) assigns the name of each operation to one argument layout, tensor contraction when available, and direct AIR entry. The table generates the operation enumeration, the descriptors used in placement, the emitted archive and the driver binding. Its phase entries implement dependent parts of a single operation. The [router](../src/data/tile_router.h) owns service estimates and outstanding work across the whole process. The vector lowering, direct AIR lowering and projected tensor lowering consume the same ranks and return to the same continuation.

For each ready operand the producer supplies byte strides, row extents, any sparse lookup operands, the address of the destination and its completion. The [row queue](../src/data/tile_cohort.h) coalesces compatible inputs on arrival, on a change of binding, at the physical working set or at producer yield. The input can be a singleton. A 64-bit end mask and base ordinal per 64 physical rows identify the contributor of row $j$ by a masked population count. Each contributor supplies its original displacement. The [dictionary operation](../src/data/clodtok_tiles.h) uses this rule twice, once over matching positions and once over the associated partial products. Only descriptors and positions are grouped. The grouping introduces zero bytes and zero tokens into the logical stream.

The [page views](../src/data/tile_views.h) use the Mesh slab, byte offset, shape, element type and strides. The scheduler can split disjoint rows. A single row of a matrix product includes its required reduction interval. A completed product publishes its contribution even while unrelated products are in flight. A write dependency is local to the consumer of the write. The end of an externally synchronous call joins the outstanding completions. On a document stream the returned page set can immediately accept another request.

| Logical operation | Parallel domain | Additional tensor lowering |
|---|---|---|
| Indexed runs and display transitions | intersecting spatial runs and live clock panels | The time-mask transpose accumulates the bits of eight draws and eight clears per occupied column. |
| Stable ordering | digit, input run, lane | An exclusive rank on digit populations uses the same rank program as decoding. |
| Spatial change and temporal projection | occupied endpoint pairs and incident time edges | One fixed 16 by 16 matrix per endpoint evaluates the signed colour and spatial basis. |
| Coefficient channels | present records at a temporal key | Count the occupied lanes and rank the carry bytes, split into two base-128 limbs. |
| Support and reconstruction | occupied 64-way words, with independent levels | Population ranks take one tensor column per 16 words. |
| Dictionary match and expansion | disjoint disclosures, 32-lane words and unresolved products | Rank the chosen starts and recover the inverse offsets from the lengths. |
| General ordinal | 32 logical entries in two halves | Ten base-128 digits for each unsigned 64-bit total. |

These tensor operations use exact integer-valued binary16 arithmetic. A triangular matrix of ones supplies 16 inclusive sums. The maximum intermediate for an unsigned digit is $16(127)=2032$. Eight draw bits and eight clear bits sum to at most $2(255)=510$. For width recovery a 32-entry group totals at most $32(128)=4096$, split into radix-32 digits. The largest column sum is then $16(128)=2048$. Carries, tags, ordering and address arithmetic stay integral. A device route through the ANE includes the AIR gather and scatter. For operations without a tensor contraction the router compares the SIMD and AIR implementations. A projection is eligible only when all its input and output views fit the submitted geometry. The direct GPU and SIMD implementations also handle these operations.

The [stable order](../src/data/tile_order.h) uses digit populations in lexicographic order by digit then run. The address of record $i$ in run $r$ with digit $d$ is

$
  P(d,r) + |\{j < i \mid j\text{ in run }r,\ d(j)=d\}|,
  \qquad P(d,r) = \sum_{(d',r') < (d,r)} H(d',r').
$

The two terms establish a disjoint partition of the output and preserve equal keys. Applying this from low digits to high digits leaves equal clock keys in spatial rank order. The live writer and the display comparison share that definition.

## Dependencies and lifetimes

The [temporal program](../src/data/cca/field_time.h) ranks intersecting runs by row. PaintIndex and Promote build references to sparse changes. Bind relates a time panel to those rows. Incidence transposes the draw and clear masks. Endpoint and Overlay construct the local assignments and their ordered interval products, then Timeline applies the entering state. An empty input keeps its identity. A rightmost total without a consumer disappears from the scan.

A temporal summary distinguishes an empty interval from a nonempty interval with no assignments. For a nonempty later interval, its displayed and carried assignments both inherit the earlier **carry**. The earlier displayed value remains available for computing changes. Clear and restore can therefore affect the first otherwise idle clock after a display. Within a register, the leading set bit of the earlier assignment mask determines a predecessor. A panel boundary changes the work partition only. A panel can hold at most 64 event positions because the mask is a 64-bit integer. The next panel starts from the ordered scan, even for an arbitrarily long release.

The spatial lift is evaluated on both endpoint states before subtracting. Projection uses the forward and inverse geometry's common incident edges. Each coefficient receives a single rounding after the exact Q32 sum. A bound on the sum of absolute contributions selects a signed 64-bit or wide contraction. Both have SIMD and direct AIR lowerings. The wide AIR implementation splits integer products into limbs. For the colour basis alone the coefficients are 0 and ±1. Its intermediate integers are exactly representable in binary16. Presence uses the signed result before the nonzero zigzag conversion. In particular a present −1 has digit zero. A zero excess can require an address in a child while contributing no payload there.

The [support projection](../src/data/tile_pyramid.h) accepts occupied ordinals, measured words, pairs or channel records. It forms the union of ancestors by ordered OR on the occupied groups. Its output and its child counts agree with the [reader](../src/data/tile_tree.h). The [binding operations](../src/data/tile_binding.h) index sites across levels, resolve repeated addresses in their declared order and scatter to requested intervals. Refinements apply digit planes to their admitted sites. These operations use the same placement table as the writer.

The shared [tile operations](../src/data/tile.h) provide an ordered neighbour reduction and an ordered exclusive scan. A right child needs its entering prefix and the left total. A left child inherits the entering prefix. The [sequence product](ccc-sequence-tile-replacement.md) carries the count, signed integer credit, path rank and selected middle state. Its tree supplies output offsets directly. A one-state interval can discard the common score. The descent combines the selected start masks with the accumulated rank. The dictionary lookup at those starts yields the final indices. A dictionary word cannot cross an actual disclosure boundary.

Requests share a page pool and keep their own writable cursors and completion state. A read dependency releases the producer's pages at its final consumer. The byte sink keeps rank pages observable until the team's next submission. The ID sink drops those references when spelling completes. A training window owns its destination pages and can outlive that submission. A caller with a known output size can give a writable span directly. For an unknown-size Python result, the writer first determines sizes, then places the result directly in the final Python allocation. Each pair cursor carries the last target and its pre-action scope into the next window. The loss mask is indexed by the target's ordinal.

## Physical schedule and its limits

[Device setup](../src/data/tile_device.mm) binds shared pages, argument tables, allocators and reusable command storage. [The emitter](../src/data/air/emit.cc) constructs the AIR archive directly. The macOS driver interface for its submission and shared events uses the Metal framework. There is no shader source compiler in this build.

[Requests](../src/data/tile.h) admits documents into a fixed set of page tables. The last producer of a required input publishes the corresponding continuation. On Apple platforms, ready CPU work uses the system dispatch queue. Device completion hands back a submission slot and makes the corresponding output available. The issuer is free to work on other inputs throughout. Each in-flight ANE request owns a premapped input and output pair. Four surfaces share a compiled program. Each program has one submission owner that drains ready bits and releases ownership after the driver accepts its requests. Other programs and the GPU can continue independently. A surface handoff is an event dependency. The program keeps command storage and compiled functions alive across documents. Hardware thread residency between dispatches is under driver control.

The operating system controls physical placement. Cache affinity is a hint and other groups may steal work. Host page reuse, hardware cache residency and off-chip traffic are three different quantities. A file mapping permits borrowed input and read-ahead. Page faults can occur after mapping. This schedule does not promise a particular latency, a literal placement in L1 or a dedicated DMA path. Parsing a variable-length source stream, consuming a causal dictionary action and writing a single ordered archive still have their own format dependencies.

## Reading the measurements

The [M5 Max field report](ccc-m5-stream-roofline.md) records the build, commands, rosters, controller ranges and arithmetic units.

[Field throughput](../tools/closure_atlas/field_throughput.cc) accepts a dictionary, roster, document concurrency, rounds, saved tape root or dash, and an optional sink. Use `paired`, `bytes`, `ids`, `window`, `byte-dst` or `id-dst`. The two preallocated destinations use reference lengths supplied outside the measured operation. The columns ending in `_read` are denominators. A zero discrepancy with no observations provides no evidence. Comparison uses an already recorded tape, with a separate reader for scopes and next-action pairs. The [motion report](../tools/closure_atlas/homestuck_motion.cc) also evaluates the inverse, the original clock, independent displays, joint prefixes and direct chirplet projections.

[Measured placement and throughput](ccc-m5-stream-roofline.md) separate stream timing from the paired comparison. Use elapsed wall time for throughput. Sum producer counters only within like units. The endpoint byte count measures useful input and output. It excludes cache traffic, spills, metadata and temporary communication. Controller counters are node-wide. An instruction census of a single CPU execution describes that execution's path. It cannot be substituted for a trace of a heterogeneous execution.
