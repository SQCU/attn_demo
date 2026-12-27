# M5 Max field stream and dictionary roofline

## What was measured

Revision `e677b577` produced **5,569,650,857 clodtok indices in 15.9685 seconds** from 12,621 archive entries on one M5 Max. This is 348.79 million tokens/s. The whole machine used **59.52–91.52 GB/s** against 614 GB/s peak. The largest observed upper bound among the five rosters was 102.37 GB/s. None establishes full bandwidth or compute saturation.

The [field program](ccc-end-to-end-tile-program.md) reads the indexed GIF stream, composes the displayed field and its clock, takes spatial lifts and temporal chirplet projections, discloses HC01 support and values, and assigns dictionary entries over every role. A sample here is a display or coefficient change inside that observation. Byte identity for this run concerns the 7,421,396,623 serialized CCC bytes. Recovering the original 921,917,461 compressed GIF bytes would require a separate observation of those files.

[Stream counters](ccc-m5-stream/e677b577/stream.tsv) cover admission through publication, with 18 sets of pages, 12 AIR command slots and 4 ANE program slots. The timer excludes startup, mapping and read-ahead requests, external comparison and printing. It includes remaining faults and per-document accounting. For the full list engine startup took 116 ms and acquisition 118 ms. Compute the rate by dividing the sum of actual emitted lengths by elapsed wall time. Individual intervals overlap.

| Roster | Documents | Million tokens/s | AMCC read + write GB/s | CPU instructions/token | AIR Q32 Gop/s | ANE nominal GFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| All entries in archive order | 12,621 | 348.79 | 59.52–91.52 | 607 | 2.36 | 1.62 |
| Still | 6,343 | 182.80 | 62.11–94.11 | 1,014 | 0.65 | 1.03 |
| Two to five displays | 3,724 | 265.60 | 50.33–82.33 | 710 | 1.09 | 1.43 |
| Six or more displays | 2,554 | 417.04 | 50.47–82.47 | 467 | 3.59 | 1.78 |
| Largest 24 by wire bytes, four rounds | 96 | 739.53 | 70.37–102.37 | 245 | 7.85 | 1.81 |

Rosters are separate runs. The largest 24 are selected using earlier recorded lengths. Their throughput substantially overstates that of the full collection. One pass of each roster measures this configuration and gives no confidence interval.

## What sets the ridge

* **Shared memory.** [Apple lists 614 GB/s for the 40-core GPU configuration](https://support.apple.com/en-us/148301). The [controller reader](../tools/closure_atlas/field_counters.h) weights the lower and upper edges of the IOReport DCS BW bins by residency. They bound the machine-wide average over the measured interval, with unrelated activity included. The total was 9.69–14.91% of peak. The observed AGX bin was 0–1 GB/s. The ANE L0 and L1 bins were 0–2 and 0.07–2.07 GB/s. Traffic between caches and processor registers need never reach those counters. Adding those bins to AMCC would double count.
* **Useful endpoints.** Input, CCC wire and final 16-bit output rates were 0.058, 0.465 and 0.698 GB/s. The wire is a logical length over views. At least 11.14 GB of index values were produced. Even granting a full 614 GB/s exclusively to that output would take 18.1 ms if every output byte went to DRAM. That quotient omits intermediate accesses, parsing, arithmetic and the device handoffs.
* **ANE.** Section 7 of `~/mesh/docs/ane_userspace_api_h17g_h18g.md` measured 15.81 TFLOP/s for a large FP16 convolution and 134.9 GB/s for streaming its weights on this SoC. Under that reference model the ridge is 15,810 / 134.9 = **117.2 FLOP/B**. The colour basis maps four FP16 inputs to four FP16 outputs. Counting 16 multiply-adds gives 32 nominal FLOPs for 16 interface bytes or **2 FLOP/B**. The corresponding roof is min(15,810, 134.9 × 2) = **269.8 GFLOP/s**. The measured 1.623 nominal GFLOP/s averaged across the whole pipeline is **0.60% of that roof**, or 0.0103% of the large-convolution reference. The reference uses a different shape and data path. There is no measured shape-specific hardware limit here. The same transform reduces algebraically to two subtractions and two retained channels, giving 101 million useful subtractions/s on ANE. Gathering and scattering add further traffic.
* **AIR.** A fixed-point sum uses signed integer products and additions. 18,856,362,652 occupied channel products out of 69,762,249,664 rectangular slots give 27.03% occupancy. The reported 2.36 Gop/s counts two integer operations per occupied product. The sparse kernel reads a packed quad only under its presence bit and a nonzero filter. Trie lookup, rank, mask and scatter operations have different costs. GPU performance states showed 94.6% active time and zero time at the highest state. That says nothing about the percentage of lanes issuing useful work.
* **CPU.** Process counters gave 16.27 cores on average and 211.69 billion retired instructions/s. Six Super cores have 128 KiB L1D each and share 16 MiB L2. Twelve Performance cores have 64 KiB L1D each and share 8 MiB L2 per six cores. The system schedules physical threads. Page table membership alone gives no cache hit guarantee.

There is no end-to-end hardware FLOP count in these observations. Integer Q32 operations, instructions, nominal convolution FLOPs and index counts have different units. For a streaming arithmetic kernel of peak P and bandwidth B the ridge is P/B. A measured peak of the same operation and a byte count at the same memory boundary are required for an efficiency claim.

## Dictionary in isolation

The [interval counters](ccc-m5-stream/e677b577/interval.tsv) cover 40 applications to 18,950,341 bytes of a single released value span from `ps1499_1.gif`. It produced 16,886,884 indices. There were 2,314 physical leaves of at most 8,192 bytes and 12 binary reduction levels. The interval includes every interior physical boundary. This measures one submitted interval at a time. The roster above overlaps inputs.

| Direction | Mean wall time | Billion indices/s | Logical input + output GB/s | Controller GB/s |
|---|---:|---:|---:|---:|
| Assign | 8.192 ms | 2.06 | 6.44 | 6.82–38.82 |
| Expand | 1.981 ms | 8.52 | 26.61 | 21.44–53.44 |

Both directions transferred 52,724,109 logical endpoint bytes. A 293 µs budget implies 180 GB/s at the endpoints alone. Command times summed across streams overlap and cannot be added to estimate elapsed time.

## Reproduction

Use the local Asset Pack, the earlier `motion.tsv` and the corresponding tree of saved indices. The invocation uses Mesh's direct AIR emitter, the driver command and event API, and the mapped ANE surfaces. The build takes its compiler snapshot from the pinned Mesh revision in [build_tile_device.sh](../src/data/build_tile_device.sh). Set `MESH_ROOT` if it lives outside `$HOME/mesh`. The runtime headers and generated `rdma/.build/mfx_wire.h` come from that installation.

```sh
repo="$HOME/attn_demo"
data="$HOME/datasets/uhc-v2-works-ccctok-768-20261226"
ref="$data/tile-evidence/63476c0a/m6v10/complete"
book="$data/clodtok-768.ccv"
out="$data/tile-evidence/$(git -C "$repo" rev-parse --short=8 HEAD)/m5max"
export AV_PREFIX=/opt/homebrew/opt/ffmpeg ZSTD_ROOT=/opt/homebrew/opt/zstd
export CCCTOK_DRAM_GB_S=614 CCCTOK_ANE_GB_S=134.9 CCCTOK_ANE_TFLOPS=15.81
sh "$repo/tools/closure_atlas/homestuck_works.sh" "$data/pack" "$out" build_fields
cd "$out"
awk -F '\t' 'NR>1 && $2=="ok" {
    sub(/^pack\//,"",$1)
    print $1 > "all.lst"
    list=($5==1?"static.lst":$5<=5?"short.lst":"longer.lst")
    print $1 > list
    print $14, $1
}' "$ref/motion.tsv" | LC_ALL=C sort -rn | head -24 | cut -d' ' -f2- > heavy
bin/field_throughput "$book" all.lst 18 1 - ids > full18.tsv 2> full18.rates
bin/field_throughput "$book" all.lst 12 1 "$ref" paired > paired-all.tsv 2> paired-all.log
file=pack/advimgs/ps/ps1499_1.gif
bin/field_traffic "$book" --sequence "$file" "$ref/$file.u16.zst" 40 18 > sequence.tsv
```

The separate paired comparison found zero unequal IDs, unequal wire bytes, expansion differences and rank discrepancies. The reference came from an earlier run on another machine. A second check used `hsmotion encode` in direct mode on `ps1499_1`, `034`, `autoparry` and `brutalaffront`. All four preserved the clock, recovered the original change set and matched the independent 291,414,000 BGRA bytes across 210 displays. All 46 requested disclosure cuts were checked. These observations cover the HC01 archive field path. Other formats and other dictionaries require their own measurements.
