# M5 Max field stream and dictionary roofline

## What was measured

Revision `352a5d8d` produced **5,569,650,857 dictionary indices in 9.495 s** on one M5 Max. The [stream counters](ccc-m5-stream/352a5d8d/stream.tsv) give **586.61 million tokens/s** from admission through publication, 552.59 million/s including preparation. No run demonstrated full bandwidth or compute saturation. These are aggregate rates across variable-length inputs. One document can occupy multiple overlapping submissions.

The [field program](ccc-end-to-end-tile-program.md) reads the indexed GIF stream, composes the displayed field and its clock, takes spatial lifts and temporal chirplet projections, discloses HC01 support and values, and assigns dictionary entries over every role. A sample here is a display or coefficient change inside that observation. Byte identity for this run concerns the 7,421,396,623 serialized CCC bytes. Recovering the original 921,917,461 compressed GIF bytes would require a separate observation of those files.

The measurement uses 22 outstanding document page sets from one shared pool, two request workers per set, 12 AIR command slots, eight spatial ANE surfaces with 131,072 sites each and four rank surfaces with 8,192 columns each. The stream timer includes remaining faults and per-document accounting. It excludes initial device setup, read-ahead and binding, the separate comparison and printing. Independent programs were using this machine.

| Inputs | Documents | Million tokens/s | Controller GB/s | Active ANE GFLOP/s | ANE GFLOP/s with nonzero weights | AIR Q32 Gop/s |
|---|---:|---:|---:|---:|---:|---:|
| All | 12,621 | 586.61 | 176.30–208.30 | 79.75 | 29.91 | 3.09 |
| One display | 6,343 | 325.56 | 169.38–201.38 | 54.72 | 20.52 | 0 |
| Two to five | 3,724 | 541.02 | 178.30–210.30 | 78.72 | 29.53 | 1.11 |
| Six or more | 2,554 | 706.85 | 165.38–197.38 | 86.88 | 32.58 | 5.44 |
| Largest 24 by wire length, four passes | 96 | 881.10 | 150.36–182.36 | 86.20 | 32.35 | 9.30 |

## Which operations ran where

The [paired run](ccc-m5-stream/352a5d8d/paired-routes.tsv) compares the new representation and its expansion against an earlier tape. The four dictionary operations received the following counts of logical inputs. Each row partitions its own domain. The first two count CCC bytes and the last two count indices. In the ANE column, AIR performs gather and scatter around a real integer-valued tensor product. The counts describe placement of a composite operation. A randomly placed occurrence on the accelerator cannot establish high utilization.

| Operation | CPU SIMD | GPU AIR | AIR + ANE |
|---|---:|---:|---:|
| Match | 448,479,809 | 6,942,168,607 | 30,748,207 |
| Select | 2,137,141,297 | 5,284,037,926 | 217,400 |
| Measure widths | 3,051,337,719 | 2,518,101,961 | 211,177 |
| Expand | 2,843,617,617 | 2,725,849,350 | 183,890 |

The separate full-speed encoder placed 99.06% of spatial sites on the ANE. The rank path filled only 167,959 of 1,695,744 issued columns across 207 planes. The spatial path filled 739,412,656 of 739,508,224 sites across 5,642 planes. Mean outstanding spatial chains were 1.16 of eight. Column fill and chain concurrency are distinct.

## What sets the ridge

* **Shared memory.** [Apple lists 614 GB/s for the 40-core GPU configuration](https://support.apple.com/en-us/148301). The [controller reader](../tools/closure_atlas/field_counters.h) weights the lower and upper edges of the IOReport DCS bandwidth bins by residency. These bound the whole machine's average including unrelated traffic. The all-input interval reached **28.71–33.92%**. Adding the device counters to AMCC would double count.
* **Useful endpoints.** Source input, CCC wire and final 16-bit output rates were 0.097, 0.782 and 1.173 GB/s. The wire is a logical length over views. At least 11.14 GB of index values were produced. Streaming those bytes alone at 614 GB/s takes 18.1 ms. That quotient omits intermediate accesses, parsing, arithmetic and handoffs.
* **ANE.** A spatial site takes two columns. A rank projection takes one column per vector of 16 elements. A column uses 32 bytes of FP16 input and 32 bytes of output with 256 multiply-adds, giving 8 nominal FLOP/B. The counts with nonzero weights are 192 FLOPs per spatial column and 272 per rank column. Active rates exclude unused columns. Issued rates include them. The 15.81 TFLOP/s convolution in Mesh's `docs/ane_userspace_api_h17g_h18g.md` §7 and a separate 262,144-site streaming calibration of 145.919 GB/s imply a conditional ridge of 108.35 FLOP/B and roof of 1,167.35 GFLOP/s. The active rate reaches 6.83% of that roof. The [same-build isolated curve](ccc-m5-stream/352a5d8d/spatial.tsv) for 131,072 sites measured 57.09 GB/s and 456.69 nominal GFLOP/s at eight outstanding surfaces. The complete stream achieved 17.46% of that nominal rate. Interface bytes and controller traffic measure different things.
* **AIR.** Count a signed multiply and add per occupied Q32 product. The measured intensity of 1.202 op/B uses the logical sparse operands. Separate calibration at 969.084 Gop/s and 506.097 GB/s yields 1.915 op/B at the ridge and a 608.08 Gop/s roof. The full-stream projection rate reached 0.51% of that roof. The [concurrent-build calibration](ccc-m5-stream/352a5d8d/q32.tsv) records how the periodic product varied on this machine. The GPU was active for 99.36% of the stream interval. This measures time in active power states. It gives no lane occupancy.
* **CPU.** The process occupied an average of 15.89 of 18 cores. Six Super cores have 128 KiB L1D each and share 16 MiB L2. Twelve Performance cores have 64 KiB L1D each and share 8 MiB L2 per six cores. The system schedules physical threads. Page table membership alone gives no cache hit guarantee.

Integer Q32 operations, trie reads, bitwise operations, nominal convolution FLOPs and output indices are different units. These ratios use the whole stream duration for a specified operation. No device-wide FLOP count or attribution of all memory traffic to this process follows.

## Dictionary in isolation

The [interval counters](ccc-m5-stream/352a5d8d/interval.tsv) cover 40 applications to 18,950,341 bytes of a single released value span from `ps1499_1.gif`. It produced 16,886,884 indices. There were 2,314 physical leaves of at most 8,192 bytes and 12 binary reduction levels. Every interior physical boundary is included. This measures one submitted interval at a time.

| Direction | Mean ms | Billion indices/s | Logical endpoint GB/s | Controller GB/s |
|---|---:|---:|---:|---:|
| Spell | 8.144 | 2.074 | 6.47 | 6.04–38.04 |
| Expand | 3.209 | 5.262 | 16.43 | 11.51–43.51 |

The [agreement table](ccc-m5-stream/352a5d8d/agreement.tsv) gives comparison denominators and differences for each consumer. The window run covered 358,971,150 targets and their scopes on 24 files. The full comparison covered every ID and every byte of the wire and the inverse expansion. [Natural media and closure evaluations](ccc-m5-stream/352a5d8d/algebra.txt) and [their actual routes](ccc-m5-stream/352a5d8d/algebra-routes.tsv) are separate.

## Reproduction

Use revision `352a5d8d`, the local Asset Pack, the earlier `motion.tsv` and the corresponding tree of saved indices. The invocation uses Mesh's direct AIR emitter, the driver command and event API, and the mapped ANE surfaces. The build takes its compiler snapshot from the pinned Mesh revision in [build_tile_device.sh](../src/data/build_tile_device.sh). Set `MESH_ROOT` if it lives outside `$HOME/mesh`. The runtime headers and generated `rdma/.build/mfx_wire.h` come from that installation.

```sh
repo="$HOME/attn_demo"
data="$HOME/datasets/uhc-v2-works-ccctok-768-20261226"
ref="$data/tile-evidence/63476c0a/m6v10/complete"
book="$data/clodtok-768.ccv"
out="$data/tile-evidence/$(git -C "$repo" rev-parse --short=8 HEAD)/m5max"
export AV_PREFIX=/opt/homebrew/opt/ffmpeg ZSTD_ROOT=/opt/homebrew/opt/zstd
export CCCTOK_DRAM_GB_S=614 CCCTOK_ANE_GB_S=145.919 CCCTOK_ANE_TFLOPS=15.81
export CCCTOK_Q32_GB_S=506.097 CCCTOK_Q32_GOPS=969.084
export CCCTOK_REQUEST_WORKERS=2 CCCTOK_AIR_STREAMS=12 CCCTOK_ANE_SITES=131072
sh "$repo/tools/closure_atlas/homestuck_works.sh" "$data/pack" "$out" build_fields
cd "$out"
awk -F '\t' 'NR>1 && $2=="ok" {
    sub(/^pack\//,"",$1)
    print $1 > "all.lst"
    list=($5==1?"static.lst":$5<=5?"short.lst":"longer.lst")
    print $1 > list
    print $14, $1
}' "$ref/motion.tsv" | LC_ALL=C sort -rn | head -24 | cut -d' ' -f2- > heavy
bin/field_throughput "$book" all.lst 22 1 - ids > full22.tsv 2> full22.rates
bin/field_throughput "$book" all.lst 12 1 "$ref" paired > paired-all.tsv 2> paired-all.log
file=pack/advimgs/ps/ps1499_1.gif
bin/field_traffic "$book" --sequence "$file" "$ref/$file.u16.zst" 40 18 > sequence.tsv
```

The separate paired comparison found zero unequal IDs, unequal wire bytes, expansion differences and rank discrepancies. The reference came from an earlier run on another machine. A second check used `hsmotion encode` in direct mode on `ps1499_1`, `034`, `autoparry` and `brutalaffront`. All four preserved the clock, recovered the original change set and matched the independent 291,414,000 BGRA bytes across 210 displays. All 46 requested disclosure cuts were checked. These observations cover the HC01 archive field path. Other formats and other dictionaries require their own measurements.
