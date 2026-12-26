# What one shared dictionary spells

26 December 2026 · M6 mini `m6v1` · revision `44d01d23` · [Module contract and worked example](../docs/ccctok-clodtok.md)

The 768-entry **clodtok** book used all 768 entries in the archived validation splits. Of the 211 compounds used to spell structure there, **208 also occurred in values**. That is an overlap of actual predicted symbols, prior to any hashing for Engram lookup. A collision of byte strings makes no claim about semantic equivalence.

## Measured population

[The replay program](../tools/closure_atlas/clodtok_replay.cc) recovered each archived CCA3 wire once by expanding the original unmarked MinGram IDs. It used the original index to recover document and prompt boundaries. Every configuration then received the same ordered wires. The original 2,048-entry, value-only spelling occupied 20,917,333 positions. Re-encoding with that old dictionary under a new segmentation rule would change the baseline.

Training the dictionaries used the first complete pretraining documents from each of eight sources, in archive order, up to 256 documents and 1 MiB per source. The [fit record](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/fit.tsv) accounts for **1,389 documents and 8,174,962 wire bytes**. Each source has weight 1/8. No validation or chat rows were supplied to fitting. The archive lacks reliable independent parent identifiers. The two validation splits here are the historical split labels.

| Input kind | Documents | Wire bytes | Support bytes | Support positions | All positions at 768 | Documents with a value |
|---|---:|---:|---:|---:|---:|---:|
| Text | 2,452 | 17,614,930 | 2,009,096 | 259,902 | 8,872,899 | 2,452 |
| Chat | 575 | 2,393,990 | 279,045 | 38,042 | 1,223,328 | 575 |
| Image | 1,034 | 12,891,769 | 2,808,128 | 1,696,857 | 7,771,096 | 1,030 |
| Motion | 967 | 1,519,214 | 410,000 | 214,467 | 926,013 | 511 |
| Audio | 1,032 | 4,743,846 | 543,288 | 360,246 | 3,450,416 | 1,024 |
| Total | 6,060 | 39,163,749 | 6,049,557 | 2,569,514 | 22,243,752 | 5,592 |

This is an archive of already declared observations. The historical media paths used quantized Haar fields including motion differences. A particularly important limitation is that 456 of 967 motion documents carried no positive-width value span. They remain in the denominator. These counts say nothing about reconstruction of original JPEG scans, MPEG packets, PCM or motion chirplets, or about LLVM or stack traces.

## What changed when the vocabulary shrank

Each row includes all 256 byte atoms, every structural position and every charged marker. The last column covers 577 validation documents totaling 3,638,962 wire bytes. The saved [per-split, per-modality counts](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/replay.tsv) also give the longest-last twins.

| Book | Structure positions | Value positions | All positions | Validation positions |
|---|---:|---:|---:|---:|
| [clodtok 768](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/clodtok-768.ccv) | 2,699,285 | 19,544,467 | 22,243,752 | 2,040,739 |
| [MinGram 768](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/mingram-768.ccv) | 2,682,800 | 18,502,874 | 21,185,674 | 1,939,708 |
| [clodtok 2,048](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/clodtok-2048.ccv) | 2,274,622 | 15,419,904 | 17,694,526 | 1,617,377 |
| [MinGram 2,048](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/mingram-2048.ccv) | 2,278,931 | 14,799,857 | 17,078,788 | 1,559,717 |

* The original 6,214,363 structural bytes became 2,699,285 positions with clodtok 768. In detail, 106,248 header bytes took 89,799 positions, 54,950 metadata bytes took 36,364, 6,049,557 support bytes took 2,569,514 and 3,608 close bytes took 3,608.
* All 512 learned compounds in clodtok 768 appeared in multiple modalities across the archive. Ninety-nine appeared in all five. Every one of its 316 structural compounds also occurred in values. The [usage record](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/usage.tsv) takes a union over entries, avoiding double counting across splits.
* The marked 768-entry book used **5.21% more validation positions** than unmarked MinGram 768. Shrinking clodtok from 2,048 to 768 cuts the output row count by **62.5%** and increases validation positions by **26.18%**. At width 768 that removes the dimensional necessity of a linear head losing directions in the softmax contrast space. There is no trained-model result here.

## Which equalities were observed

For each of six books, all 6,060 documents recovered identical wire bytes, including independent concatenation of the positive-length leaf spans. Every decoded forest agreed with the byte reader field by field, including sites, values, spans, enclosure parents, extents and flags. Every canonical ID sequence reproduced itself after decoding and re-encoding. For every position, incremental pre-action scope agreed with bulk prefill. The unmarked longest-last variants and MinGram gave identical aggregate counts in every split and modality.

For each book, separately encoding only the bytes up to the first values reproduced the ID and scope prefix on all 5,592 eligible documents. The same held at all 1,206 archived prompt cuts. Both kinds of prefix also expanded back into the original prefix bytes. These measurements start with **the already supplied wire prefix**. The old [chat length disclosure](2026-12-26-astra-pretraining-readiness-gate.md) remains present there. Neither these comparisons nor counts of common IDs establish source-level noninterference or transfer.

## Public API and reproduction

A separate [public API run](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/public-replay.tsv) at the same revision used two actual byte arrays. The text was the concatenation in C-locale filename order of `docs/metadata*.md` (707,773 bytes). The binary input was the first 524,288 bytes of the archived pretraining ID file, presented as opaque octets. `ccctok.tokenize` received the TEXT tag on the former and its default byte tag on the latter. `clodtok.fit_joint` received one document per group with equal weights. One and two workers returned identical bytes and statistics. The [fit summary](../cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/public-books/vocab_training_summary.json) belongs to this two-input run. The six main dictionaries above use eight sources.

The three small books restored both arrays exactly, including original zero octets. Both imported ctok reference dictionaries also restored the text through the reversible representation. They contain 48,975 and 15,443 entries respectively after import, with longest pieces of 128 and 64 bytes. These are the imported byte dictionaries. For source-normalized message counts use `clodtok.reference_message`.

The historical archive is local data. Reproduction requires the same original unmarked dictionary and four original index and ID files. With a committed checkout on a worker and a separate output directory, run the following in a scratch copy of that archive.

```sh
for split in pretrain_train pretrain_val chat_train chat_val
do
  jq -r '[.tok_start,.tok_len,.wire_bytes,.prompt_tok_len,.source,.modality,.doc_id] | @tsv' \
    "$archive/mingram/$split.docs.jsonl" > "$archive/mingram/$split.tsv"
done
clang++ -std=c++20 -O3 -mcpu=native -pthread -Isrc/data \
  tools/closure_atlas/clodtok_replay.cc -o "$build/clodtok_replay"
"$build/clodtok_replay" "$archive" "$output"
```

The input vocabulary is `$archive/vocabs/mingram.ccv`. The command writes six CCV1 dictionaries and three TSV files. No model training, throughput estimate or generation procedure is involved.
