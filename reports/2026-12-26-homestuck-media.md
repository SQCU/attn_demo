# Sparse GIF motion and the Homestuck action archive

26 December 2026 · [Interactive report](../cmux-assets/main/closure-atlas/ccc/homestuck-media/index.html) · [All measurements](../cmux-assets/main/closure-atlas/ccc/homestuck-media/) · [ccctok and clodtok](../docs/ccctok-clodtok.md) · [Earlier markup study](2026-12-26-homestuck-markup.md)

A GIF supplies two useful observations. One recovers **the exact file** including palette indices, timing blocks and LZW spelling. The other recovers **the displayed field** including each composited BGRA channel, delay and loop declaration. The same CCA3 reader and the same 768-entry clodtok dictionary carry both. Each observation stands alone. Playing the second requires neither the original file nor the first tape.

The source for the run was the local v2 Asset Pack for the Unofficial Homestuck Collection. The private action archive also includes the original markup fields measured in the earlier study. The repo contains the code, the dictionaries, the measured tables and an offline interactive report. The source material, ID tapes and viewer library stay in the private run directory.

## Follow one sparse update

In `pack/advimgs/ps/autoparry.gif`, each display lasts 5 centiseconds and occupies 650 × 70 pixels. The second image descriptor covers just 8 × 41 at (527, 16). There are 328 new palette indices. Its original byte range is [1398,1441), with the preceding eight bytes supplying its graphics control. A compositor that holds the first display gets 774 channel values wrong. Pixels, channel differences, palette indices and coefficient sites have different units.

The field writer emits 6,333 key coefficients. **399 scalar Haar coordinates change. They produce exactly 399 real temporal coefficients.** The motion layers take 2,222 CCC bytes and 1,012 clodtok IDs. The [earlier version](../cmux-assets/main/closure-atlas/ccc/homestuck-media/pairs.tsv) stored 2,568 temporal scalars on this same file.

| Last complete joint stage | CCC bytes admitted | IDs admitted | Key terms | Motion terms | Wrong BGRA channel values |
|---|---:|---:|---:|---:|---:|
| 0 | 39 | 35 | 3 | 1 | 273,000 |
| 8 | 4,131 | 3,388 | 2,337 | 144 | 35,904 |
| 10 | 15,332 | 10,779 | 6,333 | 399 | 0 |
| Closed root | 15,333 | 10,780 | 6,333 | 399 | 0 |

Every row has two displays on the same clock. A cut removes refinement across those displays. The last root close changes the grammar state and adds no pixel. The [prefix measurements](../cmux-assets/main/closure-atlas/ccc/homestuck-media/cuts.tsv) include all 11 cuts on this file.

## What the writer actually materializes

1. [The GIF source](../src/data/cca/gif_field.h) reads an image header and one LZW index scanline at a time. It respects [GIF89a](https://www.w3.org/Graphics/GIF/spec-gif89a.txt) descriptor offsets, palettes, transparency, interlace passes, delays and disposal. Equal color runs on successive lines can paint one rectangle. For restore-to-previous, the undo list retains only changed runs. A clear or restore and the next paint commit together. The transient cleared image has no display time.
2. [The spatial tree](../src/data/cca/field_chirplet.h) represents a constant region by its average, splits only touched nonuniform regions, and recycles children after collapse. It commits only dirty ancestors. Each update compares the old and new lifted bands. A hold contributes its duration and zero coefficient changes. The encoder never assembles a displayed movie to find differences.
3. The reversible integer Haar pair is `s = floor((a+b)/2)` and `d = a-b`. The inverse is `b = s-floor(d/2)` and `a = b+d`. Lift vertically then horizontally. A lone child passes unchanged, so a 650 × 70 image has exactly its actual spatial extent. Color differences are written as `(G, B-G, R-G, A)`. The empty spatial tree inherits opaque neutral gray. The signed DC change from that reference and the detail changes share the same address convention.
4. The temporal transpose merges occupied tracks in order. Each track stores spatial gaps and nonzero integers. A tick can have no track at all. One scratch index per display ordinal and one sparse worklist per active spatial history are reused. The inverse merges signed updates into active coefficient streams. Rendering requires one output display and row pairs along the inverse Haar hierarchy. Full reference displays belong to evaluation and playback.

The large allocations to avoid are the space × time coefficient cube, dense masks for absent sites, duplicate quadratures and reconstructed display histories. A highly textured picture can still have many live tree nodes. A dense update can occupy every coordinate. This implementation makes the cost depend on actual support, the clock, the tree and the requested output.

### The temporal measurement and its inverse

Let `X_t` denote a single integer spatial coordinate on display `t`. The key is `X_0`, the sparse event is `d_t = X_t - X_(t-1)`, and the signal being measured is `r_t = X_t - X_0`. A clip of `n` displays has at most `n-1` independent temporal coordinates for that spatial coordinate. The profile uses display **ordinal** for the chirplet argument. Original delays in centiseconds control playback. Variable delays do not rescale the filter.

On each half-open interval `[l,h)` inside `[1,n)`, define

```text
u_i = (i-l+1/2)/(h-l) - 1/2
g_i = cos(2π u_i²)
a_i = sin(2π (u_i-u_i²))
```

One smooth row on the entire residual uses `k = g/sum(g)` and pivot 1. Bisect each interval of length at least two at `p = l + floor((h-l)/2)`. Its contrast row removes DC with `b = a - g sum(a)/sum(g)`, then sets `k = b / sum(b[p:h])`. A unit step at the pivot has unit response. The real dot product against `r` can therefore be evaluated using the pivot change plus weighted changes strictly inside the interval.

```text
W_j = round(2^32 sum_{i=j}^{h-1} k_i)
A_p = floor(1/2 + 2^-32 sum_{l<j<h, j≠p} W_j d_j)
c_p = d_p + A_p
d_p = c_p - A_p         (recover finer pivots first)
```

The smooth row also uses this expression with `p=l=1`. The pivot weight is implicit. Accumulate products in a signed 128-bit integer before rounding. Forward and inverse use the same Q32 weights. Equal-length contrasts share their weights. Bisection gives at most two lengths at a given depth, so stored filter weights grow linearly in the number of displays. The pivot contributes directly. Its only additional contributions go to strict interval ancestors. This is a reversible real lifting construction with quadratic phase. The [independent calculation](../tools/closure_atlas/homestuck_motion.cc) analyzes the residual samples directly with complex phase factors.

With two displays the sum is empty. The unit-response motion measurement reduces to the signed step. There is no second independent quadrature. Across 2,035 two-display GIFs, 109,199,605 changing scalar coordinates produced exactly 109,199,605 motion terms. With more displays, a single step can contribute to several containing intervals. Across the entire collection 2,412,050,776 nonzero first differences yielded 3,111,648,872 temporal values. Rate one describes the dimension of the transform. It does not imply that the number of nonzeros always falls.

### The actual closure order

The [field wire](../src/data/cca/field_wire.h) begins with `CCA3`. Its root metadata names the `HC01` profile, and its root value supplies the source clock. Width, height, display count, loop declaration, time base and durations are public at that boundary. The whole GIF is one available release. This experiment establishes progressive disclosure within that release. It does not establish that a later arrival could have been encoded as part of an earlier release.

For spatial depth `s` and temporal depth `t` the stage is `max(s,t)`. The physical child number encoded in metadata is `2 × stage + motion`, so key values precede motion of the same stage. Within a motion child, order temporal depth, spatial depth, interval rank, channel and rank in the newly admitted spatial shell. The shared `Frontier` rank and inverse skip the entire previous rectangle. With only a key the same construction specializes to the spatial shells.

An empty layer writes nothing. In a present layer the writer emits the role and extent when required, then sparse 64-way support words, then one first digit per occupied site. The support gives each digit its address. Zero coefficients have no site or value token. A zero digit **at an occupied site** means −1. The first digit occupies eight bits. Digit 255 requests a varint excess in a child after the digits. Every layer is opened the same way whether or not excess follows. Equal clock, layer and support give the same placement bytes even when magnitudes differ. Each next layer discloses its own support when reached.

The vocabulary tiles header, metadata, support, value and close intervals through the usual clodtok implementation. A complete joint stage is a byte cut and an ID cut. The reader admits only finished layers. For a missing temporal refinement, synthesis uses zero in that coordinate of the lifting transform. This still permits motion explained by coarser coordinates. Holding the key is a distinct intervention that drops every motion layer.

## What survived the round trip

[Field counts](../cmux-assets/main/closure-atlas/ccc/homestuck-media/field-summary.tsv) · [Every source and cut offset](../cmux-assets/main/closure-atlas/ccc/homestuck-media/fields.tsv) · [Public reader example](../cmux-assets/main/closure-atlas/ccc/homestuck-media/public-replay.tsv)

| Observation | Documents | Displays | Key coefficients | Motion coefficients |
|---|---:|---:|---:|---:|
| Still | 6,343 | 6,343 | 747,070,381 | 0 |
| Animated | 6,278 | 42,385 | 869,213,747 | 3,111,648,872 |
| Combined | 12,621 | 48,728 | 1,616,284,128 | 3,111,648,872 |

3,724 animations have two through five displays. There were 176 holds across all animations. The full field representation used 7,421,396,623 CCC bytes and 5,569,650,857 clodtok positions. The two units answer different questions. Disk storage wraps the little-endian 16-bit positions in Zstandard. This wrapper is outside the tokenizer.

The measurement starts with each original GIF on disk. The field writer saves the ID stream, then the reader reopens it. Four comparisons cover distinct failure modes.

* The decoded bytes matched the writer, and spelling those bytes again reproduced every ID sequence. All delays and loop declarations matched the separate descriptor parser.
* Inverse lifting recovered every compact event track. For 5,828,123,591 evaluations of the real projection on moving spatial histories, the largest difference between the integer result and direct floating-point projection was 0.500000058283. The inverse is exact because it uses the same rounded lift in reverse.
* The reader consumed 137,496 physical ID prefixes. Each produced the same sparse field and clock as selecting the corresponding stage from the full document. Each prefix also re-encoded to its original actions. This concerns declared stage boundaries. A partial vocabulary entry or a cut within an unfinished layer has a different commitment state.
* An independent FFmpeg decoder took the original descriptor packets. Across 58,699,918,024 BGRA channel values there were **zero differences** against the full replay. Holding the key changed 6,095,976,214 of those values. That intervention exercises the temporal path even on animations with little motion.

### Storage and working memory

The [earlier field writer](../cmux-assets/main/closure-atlas/ccc/homestuck-media/paired.tsv) at `3c0d889b` finished 5,658 of the same files. On just those files, the new representation reduced CCC bytes from 86,679,681,410 to 5,645,889,612 and IDs from 56,193,227,427 to 4,246,826,514. Every paired file got smaller. The comparison measures representation size. The earlier run was incomplete, so the ratios cannot be extrapolated to the rest.

[Five runs per build and file](../cmux-assets/main/closure-atlas/ccc/homestuck-media/highwater.tsv) measured two large fields concurrently on one M6 worker. Each process read one GIF and wrote a complete ID tape, or read the tape and emitted full raw displays to the null device. Wall time and maximum resident bytes are separate medians from macOS `time -l`. The process totals include startup and file I/O.

| Source | Operation | Time before → after | Peak resident MB before → after |
|---|---|---:|---:|
| `ps1499_1.gif` | Write | 2.89 → 2.01 s | 474.4 → 321.3 |
| | Play | 1.63 → 1.70 s | 299.6 → 204.0 |
| `034.gif` | Write | 1.89 → 1.26 s | 301.4 → 217.2 |
| | Play | 1.05 → 1.04 s | 185.9 → 120.3 |

The baseline `5bdd711c` already used sparse coefficient tracks. `38d4f570` releases tracks at last use, moves the wire into the parser and streams the storage wrapper. `d86773f5` uses the dirty tree's increasing x order within each depth, band and row. Each changed location contributes one shared rank and one signed channel vector. Only touched row keys are sorted. The row directory costs O(height + depth), and the reusable change list grows to the largest actual display update. The CLI still holds one wire and the resulting ID list during spelling. The measurements show lower memory use and faster writing. There is no consistent playback speedup.

[The archive-wide rerun](../cmux-assets/main/closure-atlas/ccc/homestuck-media/recheck.tsv) compared the two builds by file. Every measurement except the storage byte count matched, including each document length and all of its byte and ID boundaries. With those boundaries fixed, comparing the two decompressed tapes in the same path order matched all 5,569,650,857 IDs. Streaming Zstandard changed 5,335 file sizes. Total disk use went from 5,449,639,869 to 5,450,918,632 bytes, up 0.0235%. The installed tapes and the storage column in the original tables retain the former wrapper. Both readers recover the same actions. The subsequent public binding change at `e0e5e23e` also reproduced the complete window table and the paired loader draws.

### A reference with the same displays

[Reference files](../cmux-assets/main/closure-atlas/ccc/homestuck-media/reference.tsv) · [Totals](../cmux-assets/main/closure-atlas/ccc/homestuck-media/codec-summary.tsv) · [Selection and commands](../tools/closure_atlas/homestuck_reference_fields.sh)

The comparison selects the 10th, 50th and 90th percentile of descriptor coverage in each display-count group (2, 3, 4, 5, 6–10, 11–30 and 31+), plus `autoparry.gif` and `brutalaffront.gif`. Its 23 clips contain 458 displays. Both references decoded exactly. They used the same externally supplied display clock. The CCC field carries its clock inside the wire.

| Representation | Bytes |
|---|---:|
| Original GIF files | 5,150,966 |
| Lossless H.264, libx264rgb medium QP 0 | 20,610,481 |
| CCC appearance and motion wire | 70,632,407 |
| Independent lossless JPEG frames | 111,476,372 |

The field beat the independent lossless JPEG sequence on 21 of 23 clips and H.264 on none. It costs 3.43 times the H.264 elementary stream in aggregate. This profile exposes progressively readable support and signed values. It has no inter-frame block motion search and no entropy coder on that wire. These measurements do not establish an MPEG compression floor.

## The rest of the archive

[Files and roles](../cmux-assets/main/closure-atlas/ccc/homestuck-media/assets.tsv) · [Byte inverses](../cmux-assets/main/closure-atlas/ccc/homestuck-media/roundtrip.tsv) · [Control flow](../cmux-assets/main/closure-atlas/ccc/homestuck-media/swf.tsv) · [Runtime](../cmux-assets/main/closure-atlas/ccc/homestuck-media/playback.tsv) · [Links](../cmux-assets/main/closure-atlas/ccc/homestuck-media/relations.tsv)

The [inventory](../tools/closure_atlas/homestuck_works/index.rs) includes non-hidden files except `archive/data/plugins`. The 18,790 original observations contain 4,469,739,350 bytes, including 3,256 PNGs, 1,685 JPEGs, the GIFs, the Flash files and the archive's ancillary documents. The writer kept all 669,427 declared physical spans. The original observations cost 4,418,451,972 direct clodtok IDs and 4,511,701,228 IDs through ccctok. The source parsers declare byte intervals and parents. For example, an archived JPEG has marker and scan spans. Its entropy-coded scan bytes survive unchanged.

| Observation | Documents | Exact source of the inverse |
|---|---:|---|
| Original | 18,790 | Local file bytes |
| SWF tags and static branches | 942 | Decompressed tag streams and declared AVM graph documents |
| Runtime | 471 | Bounded action and frame observations from the instrumented player |
| Packet stream | 353 | PK01 packet descriptions and payloads |
| Track links | 1 | Catalog, identifiers and page relations |

Each of these 20,557 documents recovered its own bytes and original action spelling through both the direct and ccctok routes. Their 7,044,139,110 bytes include related representations of the same underlying files. Only the original view promises to restore a particular container bit for bit. A physical span tree is one tree even for a mux with interleaved streams. The packet view separately preserves demux observations.

[ActionScript parsing](../tools/closure_atlas/homestuck_works/avm.rs) splits method-local code at entries, control transfers and exception boundaries. It visits successors in a specified order, emits shared blocks once, and retains local offsets on edges, including back edges. Unvisited components begin at their next declared entry. Reassembling by original offsets recovered 22,332 bodies (17,699 AVM1 and 4,633 AVM2) in all 471 files. There are 45,624 blocks, 11,001 splits and 1,356 back edges. [Twelve targets](../cmux-assets/main/closure-atlas/ccc/homestuck-media/unresolved.tsv) across ten files have no matching local instruction boundary. Their declared offsets remain in the graph. This convention retains bytecode identity and makes no claim of invariance to arbitrary recompilation.

The [Ruffle hook](../tools/closure_atlas/homestuck_works/ruffle.patch) records actual entries and branch outcomes. [The observer](../tools/closure_atlas/homestuck_works/observe.rs) runs 24 initial ticks and 8 subsequent ticks, comparing idle, four click locations and three keys. Each schedule is repeated from fresh state with networking disabled. There were no differences on repeated schedules or before the intervention. Input changed the recorded trace in 83 movies and the frame-number sequence in 63. The schedule covers a finite set of decisions. A frame number by itself makes no claim about displayed pixels.

The Flash tag view includes 480,037,857 bytes of sound payloads from 367 files. Standalone packet observations include 1,203,534 audio packets and 110,678 video packets, including cover images. The catalog has 797 tracks and 647 Bandcamp identifiers. Credits associate 179 tracks with 156 pages. All 230 asset links resolved locally. The recording count for separately supplied Bandcamp tracks was zero. A credit or an identifier supplies metadata only. For recordings present in an authorized local library, `OWNED_TRACKS` accepts a TSV of catalog key and absolute local file path. The [catalog builder](../tools/closure_atlas/homestuck_works/catalog.rs) copies those files into the private run and declares their file and packet views.

## Consumption through the shared data header

[Catalog construction](../tools/closure_atlas/homestuck_catalog.h) · [Native reader](../src/data/cca/field_tape.h) · [Loader](../src/data/cca/live_corpus_loader.py) · [Public examples](../docs/ccctok-clodtok.md)

`actions.tsv` joins the existing action locations, ancestor identifiers, observation names, modalities and complete cut offsets. The 20,557 byte observations, 12,621 fields and 16,276 original markup fields share one vocabulary. The new index references existing tapes. `actions.runs` holds changes of the 16-bit scope seen **before** each action. Its run lengths serve only the storage reader. Only the current scope, never its duration or the following scope, is available for the current lookup. On this archive the index takes 276,777,147 bytes. Expanding every scope to a separate 16-bit element would take 25,551,235,932 bytes.

For `kind = "action_tapes"` the optional `observation` selector filters the source before sampling. Available choices here are `original`, `field`, `tag-stream`, `static-branches`, `observation` (player traces), `packet-stream`, `track-links` and `markup`. For example, `modality="motion"` can refer to a file, packet view or coefficient field. The supplied `spectral.toml` selects only fields. The sampling label never becomes an extra token.

| Configuration | Selected input |
|---|---|
| `actions.toml` | All indexed observations |
| `spectral.toml` | Indexed Haar images and joint Haar/chirplet motion |
| `fields.toml` | Individual field tapes via `fields/motion.tsv` |
| `live-fields.toml` | Original GIFs and the parser's source roster |

Use `sample` for wire bytes, `draw` for one complete document of IDs and scopes, and `iter_windows` for the native bounded reader with a matched dictionary and action index. A different dictionary gets the same reconstructed CCC wire for a fresh spelling. Large documents can outgrow a physical batch. The reader keeps the last target as the next input, ends that chain at a document boundary and never creates a pair between documents. The native copy releases the GIL. Python schedules draws and owns the batch arrays. Full-document reads and retokenization can still require memory proportional to a whole document.

A parent string goes through the loader's split rule, starting with zero and applying `splitmix64(h XOR byte)` per byte. Remainder zero modulo ten selects holdout here. A file and its derived observations travel together. Markup fields share a page parent. Archive indexes, repeated works and embedded material can contain related bytes across parent names. These are grouped partitions for checking the loader, without a claim of statistically independent test data.

For prompt-conditioned presentation (`is_chat=True`), fields admit a configured fraction of completed joint stages rounded to the nearest count, always at least one when available, leaving a refinement to predict when possible. A byte tree normally stops after placement and before the first value. If there is no such cut the closing action remains to predict. A target is scored exactly when its position is outside the prompt. The wire, scope history and document remain unchanged.

* [All windows](../cmux-assets/main/closure-atlas/ccc/homestuck-media/windows.tsv) cover 49,454 observations, 12,775,617,966 actions and 12,775,568,512 within-document next-ID pairs. Inputs, targets, scope, loss mask, prompt cuts and wire length all agreed with replay. The number of pairs is exactly the number of actions less one per document.
* [Packed draws](../cmux-assets/main/closure-atlas/ccc/homestuck-media/packed-draws.tsv) compare the public iterator with independent full-document draws on rank 1 with stride 4, using 8 × 2,048 predictions per batch. Both splits, prompts on and off, eight modalities and mixed selection gave 108 batches and 892 within-batch document boundaries. There were zero input, target, scope, mask or domain differences.
* [Field draws](../cmux-assets/main/closure-atlas/ccc/homestuck-media/spectral-draws.tsv) matched live sources, individual tapes and the filtered catalog. The same wire survived alternate MinGram spelling. For the original book, all 12 serialization, 8 enclosure and 4 mixed Engram addresses agreed across the three presentations.
* [Memory](../cmux-assets/main/closure-atlas/ccc/homestuck-media/window-memory.tsv) records process high-water bytes through every complete batch of three long documents. The 31,683,708-ID motion field reached 54.5 MB. The 203,640,087-ID MP4 reached 52.7 MB. Holding just the latter's ID and scope arrays in memory would cost 814.6 MB.
* [Public byte inverses](../cmux-assets/main/closure-atlas/ccc/homestuck-media/bindings.tsv) also include an LLVM bitcode module and a 201,618,473-byte MP4 with 73,516 spans. The upstream declarations travel through the same byte-tree writer and caller-owned inverse. The older 8 MiB grouping and 16-bit parent cutoff no longer determine source structure. The native interface uses 32-bit parent indices and 64-bit byte offsets.

These comparisons stop at the causal inputs and targets. Model training and perplexity are outside this measurement.

## Replaying the local archive

In a fresh run `P="$RUN/private"`. On the collection machine the installed directory is `/Users/mdot/datasets/uhc-v2-works-ccctok-768-20261226`. It includes the live roster and a link to the original pack. Open `Closure Atlas.app` from within that folder, choose a file, scrub its clock, select a stage and toggle **Hold keyframe**. The viewer reads just the field tape through the selected offset. A zero-delay display can be inspected manually. `overview.html` is a separate offline report with plots of the measured cuts.

```sh
P=/Users/mdot/datasets/uhc-v2-works-ccctok-768-20261226
f=pack/advimgs/ps/autoparry.gif
book="$P/clodtok-768.ccv"
"$P/hsreplay" "$P" ccc media "$f" > original.gif
"$P/hsmotion" tokenize "$book" original.gif replay.u16.zst
"$P/hsmotion" replay "$book" replay.u16.zst full > complete.bgra
"$P/hsmotion" replay "$book" replay.u16.zst prefix:3388 > stage8.bgra
"$P/hsmotion" replay "$book" replay.u16.zst key > hold.bgra
"$P/hsreplay" "$P" ids field "$f" | head -c 6776 |
    "$P/hsmotion" replay "$book" - full > from-stream.bgra
cmp stage8.bgra from-stream.bgra
```

The last two readers admit exactly 3,388 little-endian U16 IDs. Each BGRA file in this example holds two 650 × 70 displays. The CLI prints the dimensions and clock on stderr. The ID count is in the final field of each `stage/bytes/ids` entry in `fields/motion.tsv`. The same `hsreplay` command accepts `ids`, `wire` and `scopes` with `media`, `field` and `text`. For example `"$P/hsreplay" "$P" ccc text markup 005662 content` restores an original markup field.

## Reproducing the run

The [collection entry point](../tools/closure_atlas/homestuck_works.sh) builds the C++20 tools and Rust parser in the private run directory. Set `RUFFLE_SRC` to a clean local [Ruffle checkout at dbc35ddb](https://github.com/ruffle-rs/ruffle/tree/dbc35ddbb30d7435cc85aa5f6bea50b1374b2975). The hook is applied in a private source copy. The run used a Rust toolchain, a JDK for the player build, giflib, Zstandard and FFmpeg development libraries. The offline references also require an `ffmpeg` binary with lossless JPEG and libx264rgb support. Use pkg-config or set `AV_PREFIX`, `GIF_ROOT` and `ZSTD_ROOT`. The latter two prefixes should have static archives in `lib`. The AppKit viewer builds on macOS. Set `TEXT_ARCHIVE` to the directory containing the matching book and `text/markup.*` files to include those records. `EARLIER_FIELDS` optionally names the directory of earlier per-worker measurement tables.

```sh
sh tools/closure_atlas/homestuck_measure.sh --works "$PACK" "$RUN" all
sh tools/closure_atlas/homestuck_measure.sh --works "$PACK" "$RUN" reference
sh tools/closure_atlas/homestuck_measure.sh --works "$PACK" "$RUN" report
PY=.venv/bin/python sh tools/build_enclosure.sh
export PYTHONPATH="$PWD:$PWD/.venv/lib${PYTHONPATH:+:$PYTHONPATH}"
```

The first command runs `build`, `declare_sources`, `tapes`, `fields`, `compare`, `catalog`, `windows`, the macOS `viewer` build and `report`. Each mode can be repeated independently on the same run. `reference` adds the independent encoder comparison and per-cut error table. The second `report` embeds those measurements in the offline HTML. The paired process timings, public binding and loader observations are separate measurements from the committed builds.
