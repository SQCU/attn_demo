# How many source bytes must CCC MinGram process per second?

22 December 2026 · [Question and scope](../docs/metadata-access-SPEC.md#q36--batch-supply-and-critical-batch-size) · [Change the budget](../cmux-assets/main/closure-atlas/ccc/throughput/index.html) · [Rate function](../src/data/ccc_capacity.h) · [All observations][base]

**At 1B active parameters and 600 effective TFLOP/s, the input requirement is about 38–175 kB/s across the eight sources when a dataset pass uses every shifted target.** At the same compute rate, reading a whole new document for every 1,024 targets would require **108–279 MB/s**. Almost all the difference comes from how much useful training material is consumed per read.

Only the source side was measured for this calculation. Model throughput is an independent input. A slower training implementation cannot make this reader appear more capable. The calculator has no model runtime dependency.

## Convert compute to a deadline

One target is the next ID on a canonical CCC tape, including a support or metadata ID where present. A context of length $T=1{,}024$ has $T+1$ IDs, shifted by one. Contiguous contexts may share the boundary ID. Every target is counted once. The last interval may be shorter. The units below are full-context equivalents and preserve document boundaries.

[McCandlish et al., equations 2.11–2.12](https://arxiv.org/pdf/1812.06162#page=7) relate the steps $S$ and examples $E=BS$ needed to achieve a given loss. Their fitted tradeoff is $(S/S_{\min}-1)(E/E_{\min}-1)=1$, giving $B_{\rm crit}=E_{\min}/S_{\min}$. At $B=bB_{\rm crit}$ this predicts $S/S_{\min}=1+1/b$ and $E/E_{\min}=1+b$. A single successful batch choice does not identify both minima. The sizing calculation below only needs the order of magnitude of the chosen batch.

The [October 2024 NanoGPT Muon record](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_1_short/2024-10-10_Muon/eb5659d0-fb6a-49e5-a311-f1f89412f726.txt#L300-L345) used 512 sequences of 1,024 tokens across its devices. Its [tied embedding and 12 blocks](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_1_short/2024-10-10_Muon/eb5659d0-fb6a-49e5-a311-f1f89412f726.txt#L132-L204) give $P_0=50{,}257(768)+12(12)(768^2)=123{,}532{,}032$ parameters.

Use the proposed linear extrapolation, with multiplier $a$ and rounding to a whole number of contexts.

$$
B=T\max\left(1,\operatorname{round}\left(\frac{a\,524{,}288}{T}\frac{P}{P_0}\right)\right).
$$

$B$ counts predictions across the entire update. Replicas of the same input within a tensor-parallel group count once. Splitting this work into microbatches changes the delivery deadlines. In this projection $a$ multiplies the speedrun anchor. The main case has $a=1$. Multipliers 0.5 and 2 give a **sensitivity range** of 2.12M to 8.49M predictions at 1B parameters. This interval represents two planning choices. It carries no statistical coverage or claim about the actual critical batch.

For scale, the [later five-stage NanoGPT schedule](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/config.py#L69-L82) uses 131,072 → 262,144 → 393,216 → 327,680 → 131,072 input positions across successive stages. These are 128 → 256 → 384 → 320 → 128 equivalents of length 1,024. Taking just these ratios to the old 512-context anchor as alternative multipliers at 1B gives 1.06M → 2.12M → 3.18M → 2.65M → 1.06M positions. This exercise holds $P_0$ fixed and changes only the batch prior. The later run has its own architecture, sequence lengths and additional prediction objectives. Extra losses on an existing input do not automatically require additional source reads.

Let $F$ be effective aggregate FLOP/s and $P_a$ the active dense-equivalent parameter count per target. Use the [leading-order Transformer cost](https://arxiv.org/pdf/2001.08361#page=7) of $\kappa P_a$ FLOPs per target. Set $\kappa=2$ for continuous forward or KV prefill, 4 for the backward time budget, and 6 for the whole update. This is a sizing approximation. Attention at long context, embedding lookups, communication, optimizer work and recomputation can change the cost. A measured or assumed cost per target can replace $\kappa P_a$ directly.

The [scenarios](../configs/ccc_capacity.tsv) assume twelve devices at 100 TFLOP/s each and 50% utilization, giving $F=600\times10^{12}$. This is a counterfactual throughput budget. The source runs make no claim about achieved model FLOP/s.

| Total / active parameters | Contexts per update | Targets per update | Full update | Targets/s |
|---|---:|---:|---:|---:|
| 123.5M / 123.5M | 512 | 524,288 | 0.648 s | 809,507 |
| 500M / 500M | 2,072 | 2,121,728 | 10.61 s | 200,000 |
| 1B / 1B | 4,145 | 4,244,480 | 42.44 s | 100,000 |
| 1.095B / 1.095B | 4,537 | 4,645,888 | 50.86 s | 91,348 |
| 2B / 2B | 8,289 | 8,487,936 | 169.76 s | 50,000 |
| 1B / 125M | 4,145 | 4,244,480 | 5.31 s | 800,000 |

The last row varies active work separately from the batch prior. It illustrates the risk of sizing a loader from total parameter count for a sparse model.

## The model and loader inequality

For source $i$ let $X_i$ be total physical source bytes, $Y_i$ the number of next-ID targets actually consumed and $s_i$ the measured seconds for that work. Set $\beta_i=X_i/Y_i$ in bytes per target. A complete pass over tapes of lengths $n_j$ has $Y_i=\sum_j(n_j-1)$. This includes ragged tails. No target connects two documents. The full target count is independent of the source polling rate.

$$
R=\frac{F}{\kappa P_a},\quad
t_\mathrm{model}=\frac B R,\quad
X_{\mathrm{update},i}=B\beta_i,\quad
t_{\mathrm{source},i}=\frac{B s_i}{Y_i}.
$$

A source can keep up in the mean if

$$
\boxed{\frac{X_i}{s_i}\ \ge\ \frac{B\beta_i}{t_\mathrm{model}}
                       \ =\ \frac{F\beta_i}{\kappa P_a}.}
$$

**Batch size cancels from the steady rate.** It determines burst size, startup inventory and time between updates. It can also affect achieved utilization. For a batch-dependent efficiency use $F(B,T)$ in the same equation.

The same inequality can be inverted. At measured service time $s_i$ per pass, a single reader keeps up for $P_a \ge F s_i/(\kappa Y_i)$ with fixed effective throughput. For example, one fresh MPEG document per context supplies about 146,649 targets/s on average. At 600 effective TFLOP/s, continuous prefill crosses that capacity near 2.05B active parameters. A 1B prefill would demand 300,000 targets/s. Reusing the released tape changes $Y_i$ by orders of magnitude without changing the source data.

For the 1B example, the forward time is 14.15 s and the backward time is 28.30 s. Loading during both gives 42.44 s. A prefill-only consumer needs three times the full-update rate. A loader that has only the backward interval to supply the next batch needs 1.5 times that rate. Backpropagation reuses the current batch.

## One pass through a dataset

Each row uses 1,024 documents and five passes of the same persistent native reader. An independent consumer takes every target in document order. The service column divides the total measured time by the number of 4,244,480-target equivalents delivered. The next two columns are **observed elapsed times** from an empty queue to the last target of the first update and the first 100 updates, respectively. Both report the worst of the five warm-file runs. Decimal MB and kB are used throughout.

| Source | Bytes/target | MB/update | Reader service | First update | First 100 | Required kB/s | Measured MB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| UTF-8 source bundles | 1.752 | 7.44 | 6.56 ms | 28.6 ms | 680 ms | 175.2 | 1,134 |
| LLVM bitcode | 0.893 | 3.79 | 1.52 ms | 13.2 ms | 158 ms | 89.3 | 2,492 |
| Raw RGB | 1.059 | 4.49 | 7.24 ms | 36.4 ms | 760 ms | 105.9 | 621 |
| JPEG | 0.560 | 2.38 | 4.74 ms | 73.9 ms | 529 ms | 56.0 | 501 |
| PCM in WAV | 0.379 | 1.61 | 4.15 ms | 28.0 ms | 447 ms | 37.9 | 387 |
| Motion projection | 1.254 | 5.32 | 9.26 ms | 65.6 ms | 1,000 ms | 125.4 | 575 |
| Raw video with PCM | 0.995 | 4.22 | 8.14 ms | 58.1 ms | 867 ms | 99.5 | 519 |
| MPEG-2 with MP2 | 0.419 | 1.78 | 4.45 ms | 123.2 ms | 509 ms | 41.9 | 400 |

[Measured delivery times][updates] · [Yields and inverse comparisons][lineage] · [All projections][cap] · [Deadline rows][deadlines]

One reader at the slowest observed rate for each medium cleared the full-pass demand by at least 4,519× at this operating point. A low byte requirement can result from a long ID sequence. For example, 1.133 GB of WAV produced 2.991 billion IDs. Lower input bandwidth by itself says nothing about compression, model quality or training efficiency per source byte.

The [consumer][stream] makes an update boundary by limiting the next read to the remaining target count. The next update resumes at exactly the next target with its preceding ID. A document boundary ends a window. The next document supplies a fresh first ID. No filler enters either count. Across five passes per source the consumer visited 118,758,557,815 target positions in 116,007,435 windows. Of these 64,930 windows were short, giving a mean length of 1,023.72. Each pass covered at least 185 complete updates. The first 100 in each pass used no repeated trace and included no waiting for model compute.

The output boundary has its own byte rate. At 100,000 targets/s a packed 16-bit ID stream costs 200 kB/s. A 1,024-target window carrying 1,025 IDs and 1,024 inherited scope addresses costs 4,098 bytes, or about 400 kB/s. The exact cost for $Y$ targets across $W$ windows is $4Y+2W$ bytes. This excludes additional network replicas, temporary copies and internal transform traffic.

### What changes when a document is opened for one draw?

The [replayable prefetch measurements](2026-12-22-ccc-prefetch.md) keep
the independent draws fixed. They separate a continuous prefill from a
forward burst followed by backward, and measure how far a reader needs
to look ahead to reuse physical work when a file recurs.

As a stress case, read and tokenize each source and take exactly one 1,024-target window. Keep the full corpus available. This measures the cost of repeatedly returning to source bytes without reusing the rest of an already prepared tape. The last column shows the smallest number of 1,024-target windows per document that covers the **prefill** rate when charged the slowest measured full-pass service time. For that column solve $\sum_j \min(kT,n_j-1)\ge R_{\rm prefill}\max s_i$ for the smallest integer $k$.

| Source | GB/update | Required MB/s during training | Required MB/s during prefill | One-window supply MB/s | Windows for prefill |
|---|---:|---:|---:|---:|---:|
| Text | 5.59 | 131.8 | 395.3 | 1,171 | 1 |
| LLVM | 6.13 | 144.3 | 433.0 | 3,383 | 1 |
| Raw RGB | 8.15 | 192.0 | 576.0 | 623 | 1 |
| JPEG | 10.99 | 259.0 | 776.9 | 502 | 2 |
| PCM | 4.58 | 108.0 | 324.0 | 405 | 1 |
| Motion | 10.22 | 240.9 | 722.6 | 615 | 2 |
| Raw video | 10.22 | 240.9 | 722.6 | 530 | 2 |
| MPEG | 11.83 | 278.7 | 836.2 | 409 | 3 |

The prefill deadline fails on average for one fresh JPEG, motion, video or MPEG document per context. No fixed queue depth cures a sustained deficit. Reading the next few windows of the same tape, or preparing complete tapes ahead of time, changes the inequality. The [reuse sweep][reuse] prices partial consumption using the measured cost of visiting every target inside the worker. Charging the slowest ordered delivery instead gives the same minimum counts here.

### Holding context length fixed while increasing the read

In the four cases that fell short, the [additional measurements][reads] ask for a contiguous interval of $kT$ targets from each of the same documents. A single read returns $kT+1$ IDs followed by $kT$ scopes. Window $j$ takes IDs $[jT,(j+1)T]$ inclusive and addresses $[jT,(j+1)T)$ from their respective arrays. Neighboring windows reuse one boundary ID. This construction leaves the model context at 1,024. It does not require a longer attention window or any change to canonical spelling.

The entries below are measured targets/s, computed as total delivered targets over five passes divided by total elapsed seconds. The threshold is **300,000** for this prefill. A dash means the two-window case already cleared the threshold in all five passes, so a third window was not measured.

| Source | One window | Two adjacent | Three adjacent |
|---|---:|---:|---:|
| JPEG | 193,742 | 394,041 | — |
| Motion | 255,380 | 530,452 | — |
| Raw video + PCM | 219,921 | 441,516 | — |
| MPEG + MP2 | 146,649 | 291,069 | 435,017 |

For MPEG, the source-rate requirement at 300,000 targets/s falls from 836.2 MB/s at one window per read to 418.1 MB/s at two and 278.7 MB/s at three. Observed input throughput was 408.8, 405.7 and 404.2 MB/s respectively. Even the fastest two-window pass missed the target at 297,084 targets/s. The slowest three-window pass supplied 433,671 targets/s. The implied mean service time for 4,244,480 targets with three-window reads is 9.76 s against 14.15 s available.

The additional [interval receipts][spans] match the original inputs and complete tape identities for all 5,120 document and read-size pairs. Each measured output matched its own audited slice, including its scope addresses. This gain requires a sampling policy that can use adjacent windows. With independent draws the one-window price applies when each draw requires a separate parse. Pending draws of different offsets in the same immutable file can also [share a parse](2026-12-22-ccc-prefetch.md#when-a-longer-lookahead-reduces-the-work).

### Mixtures

For target fractions $p_i$, a shared reader needs $R\sum_i p_i\beta_i$ bytes/s and spends the fraction $R\sum_i p_i s_i/Y_i$ of its time preparing data under a linear time-sharing assumption. With dedicated readers, apply each constraint individually. Storage, CPU or network contention may reduce their combined capacity.

[Equal target fractions][mix] across the eight rows give 91.4 kB/s in the full-pass case and 199.5 MB/s for one draw. Equal document counts instead give 70.4 kB/s for a full pass. These are illustrative mixtures. Motion and raw video use the same underlying releases.

## Why the mean cannot rule out a bubble

Let $d_j$ be the deadline for group $j$, starting at zero. Let $a_j$ be the first time an unthrottled reader has completed the cumulative target demand through that group. Each document is credited only after its last target has been visited. To maintain deterministic document order, take a running maximum of document completion times. This is conservative for a reader able to deliver part of a tape earlier.

For a startup lead $L$ and $K$ output slots, define $c_{-1}=-L$, $a_{-1}=0$, with $d_{j-K}=-\infty$ before slot reuse begins. The consumer releases a slot when it takes its contents.

$$
c_j=\max(c_{j-1},d_{j-K})+(a_j-a_{j-1}).
$$

Subtract $a_j$ on both sides. By induction the offset $c_j-a_j$ is the larger of $-L$ and all the slot constraints $d_{i-K}-a_{i-1}$ through $i=j$. Supply meets every deadline precisely when $c_j\le d_j$ for all $j$ in this model. Start with $L=\max(0,\max_j(a_j-d_j))$. Feasibility is monotone in $K$, so binary search gives the least number of slots.

The [planner][fn] applies that recurrence to 100 projected updates, separately for requests of one context, 64 contexts and a whole update. At 1B active parameters with one context due every 10.24 ms, the largest required reserve across the five traces per source was as follows.

| Source | Whole tape slots | One-draw slots |
|---|---:|---:|
| Text | 3 | 2 |
| LLVM | 1 | 2 |
| Raw RGB | 3 | 3 |
| JPEG | 5 | 9 |
| PCM | 3 | 3 |
| Motion | 8 | 7 |
| Raw video | 7 | 8 |
| MPEG | 5 | 14 |

Each whole-tape row uses the ordered consumer clock. Charging the entire final document at each deadline gives a maximum startup lead of 123.89 ms in this case. The observed time for just the first update can be shorter because the consumer can return part of the last tape. Eight full windows hold 32,784 bytes. This is an output reserve in normalized units. Actual allocations also include extra boundary IDs for split windows, in-flight files, dictionaries, transform scratch and retained document tapes. Peak process memory ranged from about 0.53 GB to 2.55 GB in the ordered runs. Grouping 64 contexts per request changes the servicing period to 655.36 ms. One group slot sufficed in all full-pass traces after initial fill. That slot holds about 262 kB.

These are **conditional buffer sizes**, with service increments held fixed when a producer pauses. The traces include concurrently read files. Replaying a saturated trace cannot capture every scheduling effect of backpressure. The [deadline table][deadlines] records the lead, the number of trace passes, the late groups at the chosen depth and one slot below, and whether steady supply suffices. Each 1B full-pass replay fits inside one measured pass. Beyond one pass, the calculation repeats the observed cadence. An unsustainable input can cover a finite horizon with a large initial stock, which cannot be extended indefinitely.

Across all 5,040 replays, the selected reserve gave zero late groups at its computed lead. Wherever it used at least two slots, reducing its depth by one caused at least one late group. This establishes minimality in this discrete model with the recorded increments.

## A scheduling defect visible only at deadlines

At saturation, always taking the lowest numbered ready slot allowed newly recycled slots to dominate. In one [raw image trace][oldimage], document 11 finished reading after 1.399 ms and waited until 3,219 ms to start processing. The [worker][reader] now compares the offer times of ready slots and claims the oldest with a single atomic compare-exchange. An unfinished read cannot block other ready work.

| Full-tape source | Largest ordered delivery gap before | After | Mean MB/s before → after |
|---|---:|---:|---:|
| Raw RGB | 3,382 ms | 26 ms | 585 → 597 |
| MPEG | 7,284 ms | 70 ms | 381 → 394 |
| Text | 1,013 ms | 16 ms | 1,120 → 1,124 |
| Motion | 4,069 ms | 75 ms | 599 → 593 |

The [paired runs][order] use the same documents, lanes and depth. Gaps exclude initial startup. A small loss of average motion throughput accompanied a large reduction in the worst delivery gap. No model clock enters that comparison.

## What the native measurement includes

* [The publisher][pub] rebuilds immutable packs from recorded compositions before timing. Text bundles contain whole UTF-8 modules. LLVM uses actual bitcode ranges supplied by the backend. RGB stills are 1,024 × 640. JPEG uses 2,560 × 1,280 4:4:4 inputs. WAV carries signed 16-bit stereo PCM at 48 kHz. Raw video consists of releases of 3–7 RGB24 frames at 512 × 320 and 50 Hz with synchronized PCM. MPEG carries MPEG-2 video and MP2. The motion projection reads the same source as video and emits the declared motion coefficients. Inverting that projection back to a whole video requires the retained image and audio field data.
* The [catalog][catalog] resolves manifests and the 1,024 LLVM charts before timing. The reported input bytes are pack extents. For instance, LLVM chart bytes add 3,611,532 bytes once to a 1,513,613,824-byte pack. The publisher also reproduces the companion stack dumps. The eight timing rows exclude those dumps.
* The timed path covers concurrent Metal I/O from local files, parsing or field analysis, canonical support-before-values serialization, exact [MinGram spelling][spelling] with a [1,024-entry vocabulary][dict], selection or delivery, and slot retirement. In `delivery` the reader publishes a whole tape with sparse scope runs. The consumer polls for the next tape in order, copies one requested interval into its output buffer and immediately checksums both the shifted IDs and the addresses. It reuses a source slot when its final interval has been copied. Different consumers can own disjoint slot ranges. The measurements used one consumer per reader. In [`drain`][service] the worker visits the full tape itself. In `sample` the worker emits just the requested interval after solving the complete sealed dictionary paths. It samples the header periodically and otherwise uses a deterministic per-document counter. It still pays to scan the whole document.
* One persistent source engine ran per measured host. Text, LLVM, JPEG and MPEG used 12 CPU workers and 24 outstanding slots. PCM, RGB, video and motion used eight and 16. The [host receipts][hosts] identify seven M6 machines, each with 12 logical CPUs and 16 GiB. Motion and video ran consecutively on their shared host. The mean process CPU use includes the issuing lane. The twelve-device compute budget is independent of this deployment.
* [Metal I/O queues][io] and staging buffers persist. Each read issues a command buffer. The page ownership and bitmap handoff follow the local `~/mesh/rdma/mesh.h` design. Workers claim independent slots, release completions with atomics and can park on an ARM event. No Python interpreter, per-batch controller, application mutex or step barrier participates in that path. The service uses native ATen, Accelerate where supplied by its libraries, and CPU parsing and dynamic programming. Atomic synchronization, device completion, allocation and library internals still exist. These numbers describe local files after a warmup pass. They establish neither cold storage capacity nor GPU, ANE or RDMA saturation.
* The [reproduction rows][repro] match all 8,192 input and tape identities and selected windows against earlier receipts. All documents exceed one MiB. The [lineage][lineage] connects them to the earlier independent inverse receipts. The 40 ordered consumer passes recovered all 40,960 ID checksums. The sums of per-document scope checksums matched the worker runs on all 40 passes. The five passes per source reuse the same 1,024 documents. They measure timing variability, without claiming corpus diversity beyond these packs.
* The [ordered source receipts][raw] were produced at `cc40f356`. A [clean WAV rebuild][clean] after argument handling changes also matches the source and tape receipts. Building with `PY=does-not-exist` uses the native ATen libraries. The [linkage table][link] lists the executable and both tensor library dependencies. Two C++ TensorImpl reference methods contain the string `pyobject` in their names. They belong to libc10. The reader imports zero CPython API symbols.

The earlier [ingress comparison][old] used other spelling modes and Python measurement adapters. An exploratory trainer was also run before the scope correction. It was stopped, its implementation and observations were removed from this change, and its last committed state remains at `3620b417` for provenance. No trainer timing, gradient measurement or model output is used anywhere in the capacity calculation.

## Reproduce or change the curve

Use the repository root on a Mac with the native build tools. `Q` points at the [evidence tree][base]. The first invocation reduces the existing evidence. The second uses only two arrival traces, with target weights 1 and 3, and writes a separate result directory. Inputs may be raw TSV or gzip.

```sh
Q=cmux-assets/main/closure-atlas/ccc/throughput
OUT=$(mktemp -d)
sh tools/build_ccc_metrics.sh "$OUT"
"$OUT/ccc_metrics" "$Q" configs/ccc_capacity.tsv
"$OUT/ccc_metrics" --plan configs/ccc_capacity.tsv "$OUT/mix" \
    text 1 "$Q/ordered/text-arrivals.tsv.gz" \
    mpeg 3 "$Q/ordered/mpeg-arrivals.tsv.gz"
```

Change a row of [the scenario table][config] to choose total and active parameters, peak TFLOP/s, utilization, normalized context, number of updates and batch multiplier. Setting `deadlines` to zero skips the finite replay. The arrival trace fixes the number of targets originally emitted by each document. Rebuild the sample trace if changing the sampled window itself. In the weighted example `$OUT/mix/summary/mixture.tsv` gives 75,254 B/s for a full pass in the 1B case.

For fresh measurements, put the native ATen distribution in `ATEN_ROOT` and its library directory on `DYLD_LIBRARY_PATH`. For the existing text composition, extract the versions of the modules recorded with the corpus. The files passed to the service are the immutable pack and its declared manifest.

```sh
A=cmux-assets/main/closure-atlas
mkdir -p "$OUT/modules" "$OUT/read"
git archive 4d7a8e1411b4e465b5c8cd736eb535ed240173ec \
    $(cut -f2 "$A/ccc/actions/documents/modules.tsv") | tar -xf - -C "$OUT/modules"
sh tools/build_ccc_publish.sh "$OUT"
sh tools/build_ccc_native.sh "$OUT"
"$OUT/ccc_publish" text "$OUT/packs" "$A" "$OUT" "$OUT/modules" 8
"$OUT/ccc_service" text "$OUT/packs/text/sources.tsv" "$OUT/packs/text.bin" \
    "$A/ccc/mingram.ccv" "$OUT/read" 12 24 1024 16 12 5 --arrivals
"$OUT/ccc_metrics" --plan configs/ccc_capacity.tsv "$OUT/new" \
    text 1 "$OUT/read/text-arrivals.tsv"
budget=$(awk -F '\t' '$1=="billion" {print $12;exit}' "$Q/summary/capacity.tsv")
mkdir "$OUT/ordered"
"$OUT/ccc_service" text "$OUT/packs/text/sources.tsv" "$OUT/packs/text.bin" \
    "$A/ccc/mingram.ccv" "$OUT/ordered" 12 24 1024 16 12 5 --deliver "$budget"
"$OUT/ccc_metrics" --plan configs/ccc_capacity.tsv "$OUT/observed" \
    text 1 "$OUT/ordered/text-output.tsv"
```

`ccc_service` takes worker count, slot count, predictions per window, warm document count for the earlier closed-batch benchmark, the period used for header draws and the repeat count. `--arrivals` and `--deliver` include every document in every pass. The latter also writes observed update endpoints in `text-updates.tsv`. The startup dictionary load, one audit pass, file logging and offline calculations lie outside the timing intervals. When planning with only an ordered output trace, its full-tape route is called `drain`. The combined report distinguishes that observation as `delivery` alongside the in-worker `drain` timing.

For other packs, run [the scene build](../tools/closure_atlas/build.sh) with `"$OUT/scene"` for raw RGB, JPEG, video and MPEG. Supply matching `JPEG_INCLUDE` and `JPEG_LIBRARY` when building the publisher for JPEG. Set `FFMPEG` for MPEG. Use [the program build](../tools/closure_atlas/build_programs.sh) with `"$OUT"` and LLVM 21.1.8 for bitcode and its charts. WAV uses the ten published soundtracks. Publish `video` once for both `video` and `motion`. The published digests in the manifests fix the corpus used in this report.

To reproduce a longer source read, pass 2048 or 3072 instead of 1024 to `ccc_service --arrivals` in a separate output folder and leave the planner context unchanged. For example, `"$OUT/ccc_metrics" --plan configs/ccc_capacity.tsv "$OUT/three" mpeg 1 "$Q/reads/3072/mpeg-arrivals.tsv.gz"` prices the existing three-window observations. Select the `sample` rows.

[base]: ../cmux-assets/main/closure-atlas/ccc/throughput/
[fn]: ../src/data/ccc_capacity.h
[service]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/service.tsv
[lineage]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/lineage.tsv
[cap]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/capacity.tsv
[deadlines]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/deadlines.tsv
[reuse]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/reuse.tsv
[reads]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/reads.tsv
[spans]: ../cmux-assets/main/closure-atlas/ccc/throughput/reads/
[mix]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/mixture.tsv
[oldimage]: ../cmux-assets/main/closure-atlas/ccc/throughput/arrivals/image-arrivals.tsv.gz
[reader]: ../src/data/ccc_reader.mm
[stream]: ../src/data/ccc_stream.h
[updates]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/updates.tsv
[raw]: ../cmux-assets/main/closure-atlas/ccc/throughput/delivery/
[clean]: ../cmux-assets/main/closure-atlas/ccc/throughput/closure_end/
[link]: ../cmux-assets/main/closure-atlas/ccc/throughput/closure_end/linkage.tsv
[order]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/ordering.tsv
[pub]: ../tools/closure_atlas/ccc_publish.cc
[catalog]: ../src/data/ccc_catalog.h
[spelling]: ../src/data/piece_engine.h
[dict]: ../cmux-assets/main/closure-atlas/ccc/mingram.ccv
[hosts]: ../cmux-assets/main/closure-atlas/ccc/throughput/reader/
[io]: ../src/data/enclosure_file.h
[repro]: ../cmux-assets/main/closure-atlas/ccc/throughput/summary/reproduction.tsv
[old]: 2026-12-22-ccc-actions.md
[config]: ../configs/ccc_capacity.tsv
