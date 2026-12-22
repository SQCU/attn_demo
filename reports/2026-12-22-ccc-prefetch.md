# Replayable prefetch for CCC MinGram

22 December 2026 · [Question](../docs/metadata-access-SPEC.md#q37--replayable-prefetch-and-buffering-depth) · [Inspect the page clocks][atlas] · [All measured runs][runs] · [Native reader][queue]

**A queue can absorb a temporary deficit. Lookahead can also reduce the amount of work per draw.** These effects have different conditions. The first needs spare time elsewhere in the cycle. The second needs reusable source work. For a continuous rate shortfall with wholly separate reads, additional readers can supply the missing capacity.

The measurements below use a real source and a counterfactual consumer. No model or training loop participates. A [1B active parameter workload at 600 effective TFLOP/s][budget] calls for about **4,145 contexts of 1,024 next-ID targets per update**. That gives 14.1483 seconds for forward, 28.2965 seconds for backward and 42.4448 seconds for a complete update. A continuous prefill asks for 300,000 targets/s. A uniform consumer covering forward and backward asks for 100,000 targets/s. A third consumer takes the whole input during forward and leaves the reader running during backward.

| Demand on one reader | What worked on this MPEG pack |
|---|---|
| Uniform 100k/s, separate reads | Two pages of 64 contexts, 0.50 s initial fill |
| 300k/s forward then backward, separate reads | 2,375–2,400 contexts initially ready, 16.78–17.06 s fill |
| Continuous 300k/s, independent draws with replacement | Eight initial pages of 64 contexts and shared work for pending repeats, 2.87 s fill over [100 updates][continuous] |

For continuous 300k/s **without** shared work, a single reader fell short at both two and 64 pages. Four independently paced readers could each handle a quarter of that demand. The page timing view shows the difference between waiting at startup and waiting in the middle of a sequence.

## What the three depths mean

* The input service has 24 slots for Metal reads and 12 native workers on each measured M6. Those slots already overlapped in the earlier one-window measurement.
* The output queue admits $K$ pages of $g$ contexts, including one page held by the consumer. $K=2$ means one filling while one is in use. $P$ counts the ordered pages required before starting. The producer can begin as soon as the seed, starting ordinal, source snapshot and draw law are known.
* The earlier [one, two and three window comparison][adjacent] took adjacent contexts from one file. Here **each draw independently names its own file and offset** under the seeded sampling law. Two requests for the same file can use different windows. Joining their physical work preserves both logical draws.

The base experiment uses 1,024 immutable MPEG-2 documents with MP2 audio. The five-update sequence has 20,725 draws and 21,222,400 targets. Each output is 1,025 short IDs and 1,024 short scope addresses. The one-window path charges the entire document to each draw. The five updates then request **59.135 GB** of pack extents. These are logical bytes submitted to local Metal I/O on warm files. They do not measure SSD traffic.

## What changes with buffering alone?

The following pairs use the same M6 per comparison. Times include initial fill, consumer holds, waits and scheduling overhead. The wait column excludes initial fill. All rows force a fresh read and parse per draw.

| Host | Input demand | Page size | $K$ | Initial fill | Input wait | Elapsed |
|---|---|---:|---:|---:|---:|---:|
| m6v2 | 300k/s | 64 | 1 | 0.49 s | 170.83 s | 242.08 s |
| m6v2 | 300k/s | 64 | 2 | 0.56 s | 76.31 s | 147.63 s |
| m6v1 | 300k/s | 64 | 2 | 0.50 s | 74.23 s | 145.47 s |
| m6v1 | 300k/s | 64 | 64 | 0.53 s | 74.27 s | 145.55 s |
| m6v2 | 100k/s | 64 | 2 | 0.50 s | **0** | 212.74 s |

[Overlap on m6v2][overlap] · [Depth on m6v1][deep] · [Through backward on m6v2][backward]

With one page the next draw cannot use that storage until the consumer finishes. The second page allows overlap. At 300k/s, all 323 subsequent deadlines still miss on m6v1, even with 64 pages. At 100k/s on m6v2, every deadline clears with two pages and the smallest post-start margin is 103 ms. These rows distinguish average demand from the rate during the active part of a cycle.

## Forward in bursts, backward for replenishment

Let $G=gT$ targets per page, $R$ the peak consumption rate, $M$ the available tokenizer supply in useful targets/s and $n$ the number of pages in a forward burst. Page $j$ is due at $jG/R$ starting at $j=0$. With $Q_0$ useful targets ready at the start, the constant-rate approximation gives

$$
Q_0 + M jG/R \ge (j+1)G,\qquad
Q_0 \ge G[1+(n-1)(1-M/R)_+].
$$

This follows by taking the largest prefix deficit. More generally, with cumulative admitted demand $D(t)$ and ordered supply $A(t)$, the needed initial stock is $\max_t[D(t)-A(t)]_+$ on the chosen horizon. For a repeated cycle, supply must also cover the entire period on average. Sustained $M<R$ with no refill interval drains a reserve of $Q_0$ in approximately $Q_0/(R-M)$ seconds.

The burst rows use **five contexts per page** because $4{,}145=829\times5$. That gives a 17.067 ms forward period and exactly 829 page boundaries per update. The clock holds the last page through the backward interval. This preserves all 20,725 independently drawn windows. The first 96 file completions supply the initial rate estimate. The controller adds a pipeline allowance and uses $M/1.1$ for sizing. The factor 1.1 is a planning margin chosen for this evaluation. It confers no statistical coverage. It then updates the limit throughout the run.

| Host | Policy | First take | Ready pages at first take | Late deadlines | Wait |
|---|---|---:|---:|---:|---:|
| [m6v2][burst2] | 32 pages | 1.17 s | 32 | 3,124 | 67.71 s |
| m6v2 | Adaptive | 17.06 s | 477 | 0 | 0 |
| [m6v7][burst7] | Adaptive | 16.80 s | 480 | 0 | 0 |
| m6v7 | 32 pages | 1.17 s | 32 | 3,136 | 69.26 s |
| [m6v4][burst4] | Two whole updates | 29.24 s | 1 whole update | 0 | 0 |
| m6v4 | Adaptive | 16.88 s | 477 | 0 | 0 |
| [m6v10][burst10] | Adaptive | 16.78 s | 475 | 0 | 0 |
| m6v10 | Two whole updates | 29.72 s | 1 whole update | 0 | 0 |

Every row read 59,134,654,464 bytes. The first two pairs compare 4,144 deadlines after initial fill. The whole-update strategy asks for an entire input at once and then has four further deadlines. A full-update page takes 16,986,210 bytes. The adaptive queue reserves that much **in total** and starts once 2,375–2,400 contexts are ready. Double buffering whole updates reserves twice as much. The reserve moves work before first use and restores it during backward. It does not raise the rate at which independent documents can be parsed.

The [cycle records][phases] include every measured period. A small initial reserve gives earlier first use, which can be preferable for latency even where it loses on total time. An arrival process slower than 100k/s on average could not maintain this cycle indefinitely with any finite queue.

## When a longer lookahead reduces the work

For draw $i$ the [counter generator][reader] uses a SplitMix64 mixing step on $s+2i$ for a file, then $s+2i+1$ for a starting position. Arithmetic is unsigned modulo $2^{64}$. Multiply-high reduction maps a word to the required extent. With $L_d$ IDs on file $d$, the starting position is in $[0,L_d-T)$. The offset can be resolved after spelling. Planning the file identity requires no knowledge of that tape length. The measured seed is 20261222.

The [issuer][impl] keeps a FIFO of the earliest pending draw for each document, with a hash table for matching later draws and preallocated links for their destinations. Dispatch removes the document from the table and seals its list. One worker parses the file, writes the canonical support and values, and computes the same sealed MinGram paths as for a single request. It gathers only the intersecting pieces into the requested intervals and expands scope runs only there. A later request cannot modify that worker's list. No whole-document token cache is necessary. The source still has to be read and spelled for each physical job.

In these unpaced runs the consumer hashes and releases each page immediately. Each comparison uses 64 pages of 64 contexts. The two orders of measurement help separate host speed and ordering effects from the work saved.

| Host | Separate reads | Joined reads | Separate targets/s | Joined targets/s | Speedup |
|---|---:|---:|---:|---:|---:|
| [m6v7][limits] | 20,725 | 4,620 | 144,515 | 651,714 | 4.51× |
| [m6v3][limits3] | 20,725 | 4,621 | 97,813 | 424,363 | 4.34× |
| [m6v5][limits5] | 20,725 | 4,622 | 104,763 | 466,809 | 4.46× |

For a pass through 1,024 distinct files in manifest order, the two m6v7 runs both issued 1,024 reads and requested exactly 2,922,739,712 bytes. They took 7.12 and 7.22 seconds. There is no pending duplicate to join. A live source also cannot expose an unreleased future file just because its ordinal is predictable.

On [m6v4][whole], holding a whole 4,145-context update per page with $K=2$ and a 14.1483 s consumer period gave the following result.

| Work per physical read | Reads | Initial fill | Later waits | Total input wait |
|---|---:|---:|---:|---:|
| One window | 20,725 | 28.95 s | 4 of 4 | 59.38 s |
| All pending windows of that file | 4,040 | 7.06 s | 0 of 4 | 0 |

The first two pages were both visible at startup. Their first appearances were charged 1,008 and 16 reads. Once both pages are occupied, each further update becomes visible only when a page is released. That gives 1,001, 1,009 and 1,006 further reads. With a paced consumer, the number of still mergeable requests can differ from the unpaced run at the same depth. Measure both before predicting throughput.

## Choosing the depth from the tokenizer

Every $4Q$ physical completions, where $Q$ is the number of input slots, the [controller][impl] estimates file capacity in reads/s from two sums. For $b$ completed jobs, $w$ workers, worker times $u_i$ and offer-to-finish residence times $v_i$, in seconds,

$$
\hat c=b\min\left(\frac{w}{\sum_i u_i},\frac{Q}{\sum_i v_i}\right).
$$

The estimator excludes consumer idle time and smooths successive observations with weight ½. It is an occupancy estimate. The elapsed rates above come from wall clocks. Set the minimum active depth to cover one live page, the input slots and a p95 file residence time

$$
K_0=1+\left\lceil \frac{\max(Q,v_{95}R/T)}{g}\right\rceil.
$$

Clip to the declared minimum and maximum. With $H=\max(0,(K-1)g-Q)$ pending draws and a uniform independent population of $N$ files, the expected number of distinct documents in an isolated block is

$$
D_N(H)=N[1-(1-1/N)^H].
$$

For continuous demand with shared reads, [the same calculation][queue] in the live controller and the offline planner searches for the first permitted $K$ with $\hat c\,T\,H/D_N(H)\ge1.1R$. If one read per draw suffices it uses the floor. Growth is immediate at the next observation. A contraction requires three successive lower proposals and removes at most a quarter of the depth per decision, rounded to at least one page. Draws already admitted remain valid. Fixed depth uses equal limits. The burst rule above prices the full deficit even if there are no repeats.

The occupancy formula is exact in expectation for a fixed block of ideal independent uniform draws. It is a heuristic for the sliding queue. New arrivals cannot join a dispatched request and can join one waiting near the front. Timing, file costs, backpressure and edge effects all matter. The estimate is independent of any putative model speed observed in training.

| Uniform files | Projected depth for 300k/s | Depth with a 64-page cap | Projected targets/s at that depth |
|---:|---:|---:|---:|
| 1,024 | 33 | 33 | 336,742 |
| 65,536 | 1,966 | 64 | 151,320 |
| 1,048,576 | 31,424 | 64 | 147,067 |

[All scenarios][estimates] use 64-context pages, the [baseline][baseline] rate of 143.35 files/s and a p95 of 194.0 ms. The larger populations change only the assumed chance of a repeat. No such packs were created. A high projected depth is a warning about working set size. It causes no corresponding allocation.

## A known rate change

With the same seed and counter positions, the [m6v12 consumer][change] takes 64 pages at 100k/s, 144 at 300k/s, then the remaining 116 at 100k/s. At 64 contexts per page a 12-page notice is 7.864 s at the lower rate. It gives the controller the upcoming peak at page 52 while the actual clock accelerates at page 64.

| Measurement order | No notice | 12 pages of notice |
|---|---:|---:|
| [No notice first][change] | 14 waits, 1.749 s | 0 waits |
| [Notice first][reverse] | 14 waits, 1.785 s | 0 waits |

In the first announced run the depth recorded at admission went from 2 to 36 and eventually returned to 2. The announced and unannounced runs issued 14,266 and 14,255 reads respectively. Earlier preparation explains the difference in waiting time. The sampled IDs and addresses were identical. Advance notice uses known consumer cadence. No future payload, target or measured future tokenizer time enters the controller.

The [fixed-depth m6v7 run][fixed] had 188 later misses in 323 deadlines at 16 pages. At 32 pages, all eight misses were within the first ten pages. At 64 pages the last miss was at page 10. Increasing depth alone leaves a startup transient. Starting with eight ready pages and a variable limit cleared all 323 subsequent deadlines on [m6v8][prime8], [m6v9][prime9] and [m6v11][prime11]. A page holding just one context on m6v11 also cleared 20,724 deadlines with a 512-context initial reserve. The host sometimes polled up to 7.45 ms late in that case. The smallest input margin was 1.51 s.

## A 100-update source clock

The [continuous run on m6v6][continuous] asked one reader for 414,500 draws, or 424,448,000 next-ID targets, in 6,477 pages. Each complete page was due every 218.45 ms. The last carried 36 contexts. There was no queue restart at an update boundary.

The first page was ready at 0.514 s. Consumption began at 2.871 s with eight ready pages. **All 6,476 subsequent input deadlines cleared.** The smallest input margin was 1.272 s. The active limit reached 34 pages and ended at 33, inside the fixed 64-page allocation. The job issued 202,330 reads totaling 577,513,887,744 requested source bytes. The process peaked at 1.384 GB.

The programmed holds totaled 1,414.827 s. Total wall time including initial fill was 1,417.700 s, or 299,392 targets/s overall. This measures one seeded sequence at a requested rate. A zero input wait establishes readiness on that clock. It cannot establish model utilization or a guarantee for different file sizes, scheduling conditions or source populations.

## Replay, cancellation and independent readers

For a fixed manifest and dictionary, let $(d_i,a_i)$ be the file and offset for ordinal $i$. Its logical result is exactly the shifted IDs and inherited addresses over that interval on the sealed tape of $d_i$. Each physical job writes only to its own listed destinations. The worker finishes every listed write before returning its slot. The issuer publishes each page only after every contributing job finishes. The consumer can take only the next logical page. By induction, any sequence of successful releases has delivered precisely that prefix of the draw law. Neither completion order nor a change in $K$ can skip or duplicate an ordinal.

A checkpoint needs the immutable source and vocabulary identities, draw law, seed, window width, stride and **first unconsumed ordinal**. Save the end of the intended interval separately. The issuer's high-water mark may be far ahead. The [restart measurement][resume] discarded 486 speculative reads after the consumer released page 100, then resumed at draw 6,464. That is 1.386 GB of additional input requests. All ordered location bytes and all ID and scope bytes gave the same two SHA-256 digests as uninterrupted delivery. Cancellation waits for writes to owned destinations before destroying them. No page contents, PRNG state or physical dispatch order are needed at restart.

For $m$ independent readers, rank $r$ gets ordinals $r+mj$ below the global end. Quotient and remainder by $m$ recover each ordinal's reader and local position uniquely. For a strided parent replay, apply the same construction in its local index. This also explains the ragged tail. Four readers own 5,182, 5,181, 5,181 and 5,181 draws. The [reference stream][split] was independently hashed by residue class as it was being consumed in the original order. The [identity results][identity] show one location digest and one output digest across all 56 observations of the 20,725-draw sequence. Each reference partition matched both independent reader runs. The longer 414,500-draw run has just one observation.

Each reader on m6v4, m6v7, m6v10 and m6v11 was paced at 75k targets/s with **all joining disabled**. With 16 contexts per page, two pages leave only 16 positions of lookahead once the consumer owns one. The [first run][priorlane] missed one deadline by 2.52 ms before measuring enough observations. Applying $K_0$ before the first timing estimate starts each reader with three pages. All [four source clocks][floor] then met every post-start deadline. These are independently paced source producers. The measurement excludes network transport, cross-host startup skew, reassembly and tensor-parallel model execution. No synchronized 300k/s network delivery is inferred from them.

## Timing, memory and evidence

The [consumer][consumer] retains each page for its allotted service interval. Given actual first take $s_0$, ordered readiness $a_j$, and hold duration $h_j$, define $d_1=s_0+h_0$, $w_j=[a_j-d_j]_+$ and $d_{j+1}=d_j+w_j+h_j$. In an uninterrupted paced run, total wait is the largest positive excess of observed readiness over the original cumulative deadlines. The calculation uses the actual bounded queue, including backpressure. It cannot be replayed at an arbitrary depth while assuming the same readiness times. Earlier completions may be out of order. The recurrence carries any delay of an earlier page forward.

The [raw observations][raw] include admission and ready clocks, planned deadline, actual take, hold and release, estimated capacity and the depth when a page was admitted. The consumer hashes output during each hold. Its clock is outside the reader. The absolute deadlines prevent timer oversleep from lowering the requested rate every period. The host can still poll or release late. The [reduction][reduce] reports the largest polling lag and leftover wall time separately. For a restart, the first successful take after reopening also pays for reprime. An unpaced row has no consumer deadline.

The reader reserves $K_{\max}g(4T+2)$ bytes of ID and scope storage up front. At 64 pages of 64 contexts that is 16,785,408 bytes. Changing the active depth changes work admitted, with no reallocation. The ring also holds descriptors and location receipts. Metal staging, the dictionary, native parser state, transform and spelling scratch and measurement arrays are additional. The run table records the process high-water mark, shared across consecutive runs in a process. The hot path never materializes an array covering all windows of all files.

The [native executable][linkage] imports zero CPython API symbols. It uses one issuer per queue, persistent workers, a Metal I/O queue, preallocated slot storage, atomic publication and credit return. `poll()` is nonblocking and constant time. An empty queue leaves the consumer free to work elsewhere. The issuer can park on an ARM event when waiting only for returned storage. The source may still be limited by the oldest unfinished page. The native libraries contain synchronization primitives, and the measurements do not establish that every library operation is lock-free. No application-level update barrier, GIL, Python callback, synchronous file open per draw or trainer is needed in this path.

All [twelve M6 publications][sources] matched the 1,024 source identities. Each machine has 12 logical CPUs and 16 GiB. Before varying lookahead, the revised gather matched the [earlier complete tape receipts][prior] and selected ID and scope bytes on the existing header and random-window schedule. The new sampling law uses separate counters for documents and positions. Its controls are the other runs on that same law. Achievement of the same two digests is evidence of byte agreement. It does not require the same number or ordering of physical requests.

| Evidence directory | Executed revision | Interpretation |
|---|---|---|
| `baseline` | `84788d5c` | Original sampled-window controls and full-tape drain |
| `first`, `restart`, `limits` | `5db2b890` | Initial relative timer, cancellation and unpaced supply |
| `paced` | `c4415d7f` | Absolute deadlines, rate notice, adaptive priming and 100-update run |
| `lanes` | `30ce96b3` | Independent readers before the startup slot correction |
| `floor` | `ba0d4187` | Immediate slot coverage and reversed rate announcements |
| `burst` | `d831c465` | Finite peak and replenishment, including the initial measured reserve |
| `rebuilt` | `8f623b7e` | Clean build after moving first-window validation before drain and omitting the hash table for separate reads |

The final [full drain](../cmux-assets/main/closure-atlas/ccc/prefetch/baseline/rebuilt-service.tsv) recovered 6,968,006,265 targets and matched all 1,024 document checksums. The [audit records and window bytes](../cmux-assets/main/closure-atlas/ccc/prefetch/baseline/rebuilt.sha256) matched the baseline. The macOS [linker output](../cmux-assets/main/closure-atlas/ccc/prefetch/baseline/rebuilt-linkage.txt) includes a common-section alignment reduction from 32 KiB to 16 KiB on both binaries. The clean run covers the manifest and the uniform partition reference. The long, timed series above remain measurements of their listed revisions.

The first relative timer accumulated wakeup overhead, for example 2.45 s in the 100k/s run. Use `paced`, `floor` and `burst` for the paced conclusions. The unpaced measurements have no programmed sleep between pages. Runs use the same pack and seed for comparison. They are timing observations, with no independence claim about repeated source content. The two clocks, the two file reuse policies and the two admission policies answer distinct questions.

## Reproduce

From the root on an M6, reduce the retained raw traces with the current planner. It uses the same [scenario table][scenarios] as the throughput calculation.

```sh
A=cmux-assets/main/closure-atlas
Q="$A/ccc/prefetch"
OUT=$(mktemp -d)
sh tools/build_ccc_metrics.sh "$OUT"
"$OUT/ccc_metrics" --prefetch "$Q" configs/ccc_capacity.tsv configs/ccc_prefetch.tsv
```

To collect fresh observations, set `ATEN_ROOT` to the native library distribution and `FFMPEG` to the FFmpeg 7.1 executable for publication. The native syntax reader uses the separately pinned FFmpeg sources. Run from a committed revision with the current [plans][plans]. The selector after the table names rows to run in order. Each invocation below starts with a pass over the manifest. Choose a different output directory for each invocation.

```sh
export DYLD_LIBRARY_PATH="$ATEN_ROOT/lib"
sh tools/closure_atlas/build.sh "$OUT/scene"
sh tools/build_ccc_publish.sh "$OUT"
sh tools/build_ccc_native.sh "$OUT"
"$OUT/ccc_publish" mpeg "$OUT/pack" "$A" "$OUT" "$OUT" 8
"$OUT/ccc_prefetch" mpeg "$OUT/pack/mpeg/sources.tsv" "$OUT/pack/mpeg.bin" \
  "$A/ccc/mingram.ccv" "$OUT/forward" 12 24 configs/ccc_prefetch.tsv scan shallow burst bulk
"$OUT/ccc_prefetch" mpeg "$OUT/pack/mpeg/sources.tsv" "$OUT/pack/mpeg.bin" \
  "$A/ccc/mingram.ccv" "$OUT/notice" 12 24 configs/ccc_prefetch.tsv scan vary lead
```

Other row selections include `scan unique peak ceiling` for maximum supply, `scan feedback resume` for cancellation, `scan continuous` for the long run and `scan split` for reference lane digests. Run `scan lane0` through `scan lane3` on four separate readers to consume those partitions. The service accepts the same source manifests as the [other media][budget]. Only the MPEG population was timed for this buffering comparison.

[atlas]: ../cmux-assets/main/closure-atlas/ccc/prefetch/index.html
[runs]: ../cmux-assets/main/closure-atlas/ccc/prefetch/summary/runs.tsv
[estimates]: ../cmux-assets/main/closure-atlas/ccc/prefetch/summary/horizons.tsv
[identity]: ../cmux-assets/main/closure-atlas/ccc/prefetch/summary/identity.tsv
[sources]: ../cmux-assets/main/closure-atlas/ccc/prefetch/sources.tsv
[raw]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/
[baseline]: ../cmux-assets/main/closure-atlas/ccc/prefetch/baseline/mpeg-service.tsv
[overlap]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v2/runs.tsv
[deep]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v1/runs.tsv
[backward]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/floor/m6v2/runs.tsv
[limits]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/limits/m6v7/runs.tsv
[limits3]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v3/runs.tsv
[limits5]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v5/runs.tsv
[whole]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v4/runs.tsv
[change]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v12/runs.tsv
[reverse]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/floor/m6v12/runs.tsv
[fixed]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v7/runs.tsv
[prime8]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v8/runs.tsv
[prime9]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v9/runs.tsv
[prime11]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v11/runs.tsv
[resume]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v10/runs.tsv
[split]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/floor/m6v9/split-parts.tsv
[priorlane]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/lanes/m6v7/lane1.tsv
[floor]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/floor/
[linkage]: ../cmux-assets/main/closure-atlas/ccc/prefetch/linkage.txt
[burst7]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/burst/m6v7/runs.tsv
[burst2]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/burst/m6v2/runs.tsv
[burst10]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/burst/m6v10/runs.tsv
[burst4]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/burst/m6v4/runs.tsv
[continuous]: ../cmux-assets/main/closure-atlas/ccc/prefetch/raw/paced/m6v6/runs.tsv
[phases]: ../cmux-assets/main/closure-atlas/ccc/prefetch/summary/phases.tsv
[queue]: ../src/data/ccc_prefetch.h
[impl]: ../src/data/ccc_prefetch.cc
[consumer]: ../tools/closure_atlas/ccc_prefetch.cc
[reduce]: ../tools/closure_atlas/ccc_metrics.cc
[reader]: ../src/data/ccc_reader.h
[budget]: 2026-12-22-ccc-throughput.md
[adjacent]: 2026-12-22-ccc-throughput.md#holding-context-length-fixed-while-increasing-the-read
[prior]: ../cmux-assets/main/closure-atlas/ccc/throughput/ordered/mpeg-native.tsv.gz
[scenarios]: ../configs/ccc_capacity.tsv
[plans]: ../configs/ccc_prefetch.tsv
