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

## Dependencies and lifetimes

A temporal summary distinguishes an empty interval from a nonempty interval with no assignments. For a nonempty later interval, its displayed and carried assignments both inherit the earlier **carry**. The earlier displayed value remains available for computing changes. Clear and restore can therefore affect the first otherwise idle clock after a display. Within a register, the leading set bit of the earlier assignment mask determines a predecessor. A panel boundary changes the work partition only. A panel can hold at most 64 event positions because the mask is a 64-bit integer. The next panel starts from the ordered scan, even for an arbitrarily long release.

The spatial lift is evaluated on both endpoint states before subtracting. Projection uses the forward and inverse geometry's common incident edges. Each coefficient receives a single rounding after the exact Q32 sum. A bound on the sum of absolute contributions selects signed 64-bit AIR operations or a signed 128-bit CPU contraction. For the colour basis alone the coefficients are 0 and ±1. Its intermediate integers are exactly representable in binary16. Presence uses the signed result before the nonzero zigzag conversion. In particular a present −1 has digit zero. A zero excess can require an address in a child while contributing no payload there.

The shared [tile operations](../src/data/tile.h) provide an ordered neighbour reduction and an ordered exclusive scan. A right child needs its entering prefix and the left total. A left child inherits the entering prefix. The [sequence product](ccc-sequence-tile-replacement.md) carries the count, signed integer credit, path rank and selected middle state. Its tree supplies output offsets directly. A one-state interval can discard the common score. The descent combines the selected start masks with the accumulated rank. The dictionary lookup at those starts yields the final indices. A dictionary word cannot cross an actual disclosure boundary.

Each request has a page table, a worker set and disjoint writable cursors. A read dependency releases the producer's pages at its final consumer. The byte sink keeps rank pages observable until the team's next submission. The ID sink drops those references when spelling completes. A training window owns its destination pages and can outlive that submission. A caller with a known output size can give a writable span directly. For an unknown-size Python result, the writer first determines sizes, then places the result directly in the final Python allocation. Each pair cursor carries the last target and its pre-action scope into the next window. The loss mask is indexed by the target's ordinal.

## Physical schedule and its limits

[Device setup](../src/data/tile_device.mm) binds shared pages, argument tables, allocators and reusable command storage. [The emitter](../src/data/air/emit.cc) constructs the AIR archive directly. The macOS driver interface for its submission and shared events uses the Metal framework. There is no shader source compiler in this build.

[Requests](../src/data/tile.h) admits documents into a fixed set of page tables. The last producer of a required input publishes the corresponding continuation. On Apple platforms, ready CPU work uses the system dispatch queue. Device completion hands back a submission slot and makes the corresponding output available. The issuer is free to work on other inputs throughout. The ANE has a separate mapped surface pair and program identity per slot. A surface handoff is an event dependency. The program keeps command storage and compiled functions alive across documents. Hardware thread residency between dispatches is under driver control.

The operating system controls physical placement. Cache affinity is a hint and other groups may steal work. Host page reuse, hardware cache residency and off-chip traffic are three different quantities. A file mapping permits borrowed input and read-ahead. Page faults can occur after mapping. This schedule does not promise a particular latency, a literal placement in L1 or a dedicated DMA path. Parsing a variable-length source stream, consuming a causal dictionary action and writing a single ordered archive still have their own format dependencies.

## Reading the measurements

The [M5 Max field report](ccc-m5-stream-roofline.md) records the build, commands, rosters, controller ranges and arithmetic units.

[Field throughput](../tools/closure_atlas/field_throughput.cc) accepts a dictionary, roster, document concurrency, rounds, saved tape root or dash, and an optional sink. Use `paired`, `bytes`, `ids`, `window`, `byte-dst` or `id-dst`. The two preallocated destinations use reference lengths supplied outside the measured operation. The columns ending in `_read` are denominators. A zero discrepancy with no observations provides no evidence. Comparison uses an already recorded tape, with a separate reader for scopes and next-action pairs. The [motion report](../tools/closure_atlas/homestuck_motion.cc) also evaluates the inverse, the original clock, independent displays, joint prefixes and direct chirplet projections.

Use elapsed wall time for throughput. Sum producer counters only within like units. The endpoint byte count measures useful input and output. It excludes cache traffic, spills, metadata and temporary communication. Controller counters are node-wide. An instruction census of a single CPU execution describes that execution's path. It cannot be substituted for a trace of a heterogeneous execution.
