# What can the CCC measurements actually distinguish?

22 December 2026, Pacific time · [Question](../docs/metadata-access-SPEC.md#q40--correctness-and-coverage) · [Derivation](../docs/metadata-correctness-coverage.md) · [Lean](../formal/closure/Observations.lean) · [Tables](../cmux-assets/main/closure-atlas/observations/)

For the three properties on the public reader and physical files, see
[the end-to-end measurements](2026-12-22-ccc-laws.md). The results below
isolate the earlier grammar and the adapters available in the frozen revision.

**The old closure atlas gets every published MinGram spelling right
without using a single compound.** Its 27,648 nonempty value strings
exercise none of the 768 compounds in the published vocabulary. A
literal-only writer could pass this entire comparison. A second
population, derived from the vocabulary, uses all 768. The third
population asks which operations occur on actual inputs.

I froze the implementation under observation at `50760d80`, from
11:59 Pacific on 22 December, to keep the recent loader work out of
the comparison. The new observers ran on M6 nodes. The formula,
counterexamples and coverage refer to the named populations below.
No pipeline or training result enters them.

## 1. Can future occupancy be seen at the first cut?

In the [joint chart](../formal/closure/Atlas.lean), the first two
sites are disclosed together. Five more follow. Each site is absent,
present with a measured zero, or present with +1. There are $3^7=2,187$
legal observations and $3^2=9$ first views. Change one site and leave
the other six exactly fixed. Each site has $3^6$ contexts, two changes
of support and one change of value at fixed support. Count each
unordered pair once.

| Single change | Possible and observed pairs | Staged prefixes changed | Whole-support prefixes changed |
|---|---:|---:|---:|
| Admitted support | 2,916 | 2,916 | 2,916 |
| Admitted value at fixed support | 1,458 | 1,458 | 1,458 |
| Future support | 7,290 | 0 | 7,290 |
| Future value at fixed support | 3,645 | 0 | 0 |

The [interventions](../cmux-assets/main/closure-atlas/observations/interventions.tsv)
also record the control projection. None of the 1,458 admitted value
changes modified controls. An experiment varying only future **values**
would have found no difference between these two schedules.

Here are [two actual inputs](../cmux-assets/main/closure-atlas/cl3/atlas.tsv),
ordinals 0 and 9. Both early sites are absent. Only the second input
has a measurement at the first future site. These are decimal body IDs
through the first view, with the common declaration left out.

| Disclosure | Ordinal 0 | Ordinal 9 |
|---|---|---|
| Staged | `0` | `0` |
| Whole support | `0` | `1 2 1 0` |

Across the entire chart the [two maps](../cmux-assets/main/closure-atlas/observations/views.tsv)
find 9 staged prefixes and $9\cdot 2^5=288$ whole-support prefixes.
All nine coarse views split under whole support. No two required views
merge. The whole-support writer implements its own declared view exactly
because that view includes all five later occupancy flags. It fails the
stricter promise to disclose just the first two sites at that cut.

These five flags have $2^5$ possible configurations. Under a uniform
law on the ternary sources their conditional information is
$5h_2(2/3)\simeq4.5915$ bits. Five bits would require uniform independent
occupancy. The value of a future occupied site remains hidden under
both schedules.

The [other charts and controls](../cmux-assets/main/closure-atlas/observations/pairs.tsv)
give concrete pairs at each cut. The [proof of the two-map reduction](../formal/closure/Observations.lean)
covers arbitrary legal representatives. A physical absence of a future
site is a convenient representative only in a domain where it is legal.

## 2. Does a live cursor have exactly the right choices?

The older Lean enumeration supplies
$2(2^7+3^7+3^7)=9,004$ chart-and-schedule observations, conditioned on
three fixed declarations and two disclosure policies. I regenerated
[the reference](../cmux-assets/main/closure-atlas/cl3/atlas.tsv) and
compared the actual table byte for byte with the archived one. The
[native observation](../tools/closure_atlas/ccc_observations.cc)
uses the reference **before** calling the writer. It factors those
words at every prefix, independently of what the cursor offers.

| Literal CL3 body, six finite languages | Observed |
|---|---:|
| Prefixes including terminals | 17,382 / 17,382 |
| Required outgoing byte edges | 17,376 |
| Excluded byte labels, including at terminals | 4,432,416 |
| Terminal memberships | 9,004 |
| Missing or extra edges, early or missing stops | 0 |

The [choice table](../cmux-assets/main/closure-atlas/observations/choices.tsv)
separates `suspended-reader` from `encoder-image`. Only the former
queries a running cursor. For a dictionary the latter compares the two
languages obtained from the complete independent and native spellings.
It cannot establish that an online scored MinGram sampler ever offers
exactly that set. A corpus prefix also cannot establish that an
unobserved continuation is illegal. See [the nine checked statements](../cmux-assets/main/closure-atlas/observations/proofs.txt).

For metadata I varied the old and new octets of field 4 of the original
[six-field meter](../cmux-assets/main/closure-atlas/cl3/unit-staged.cl).
All [65,536 transitions](../cmux-assets/main/closure-atlas/observations/metadata.tsv)
matched the expected placement, XOR, recovered fields and unread suffix.
The 256 equal pairs inherit. The 65,025 changes to a nonzero byte and
255 clearings each owe one XOR and no extra site count. This checks a
fixed type and extent. Changing either can itself explain a changed
field with zero edited sites.

## 3. Is the dictionary rule actually exercised?

The [spelling table](../cmux-assets/main/closure-atlas/observations/spelling.tsv)
compares every possible tiling of each short string with the native
choice. The flat operand here is the entire CL3 body treated as an
unstructured string. The CCC operand is each announced value interval.
The sparse chart supplies all expected value lengths from its ternary
digits. To recover a staged cut independently, take the reference
observation with the same first sites and empty future, then remove
one empty count per remaining stage. In whole disclosure only future
ranks remain after the cut. Control intervals, value roles and cuts
are compared separately. The [exception table](../cmux-assets/main/closure-atlas/observations/exceptions.tsv)
has only its column headings.

The 1,024-entry [published dictionary](../cmux-assets/main/closure-atlas/ccc/mingram.ccv)
has no matches beyond the atoms on those binary ranks. In a calibration
dictionary adding all four binary pairs, the staged measured chart
has 864 strings with competing shortest paths. With the pair scores
$0,-1,-2,-3$ in lexicographic order, scores distinguish 648 and the
longest-leading rule settles the remaining 216. The native IDs match
the independent enumeration throughout.

### Every ordered pair from the published dictionary

For $a,b$ in the vocabulary, let $x=w(a)w(b)$. Its shortest spelling
has at most two pieces. Look up the entire string and every split
into two dictionary words. Rank candidates by count, summed score,
then leading width. This [finite reference](../tools/closure_atlas/ccc_word_pairs.h)
uses no production trie or suffix table. Repeat each pair flat, in a
single sparse value section, and in two successive stages.

Each sparse section has 47 sites. The longest published piece has
12 bytes, so twice that many octets fit at even coordinates 0 through
46. Nonzero octets occupy their positions. NUL is the baseline of this
particular octet field. Its absence remains distinct from an observed
zero on the earlier ternary chart. [Lean generates](../formal/closure/OctetViews.lean)
the [placements](../cmux-assets/main/closure-atlas/observations/placements.tsv).
In two stages each word begins at its own local origin. These are
different declarations applied to the same two operands.

| Observed opportunity | Flat | One section | Two stages |
|---|---:|---:|---:|
| Ordered pairs examined | 1,048,576 | 1,048,576 | 1,048,576 |
| Distinct compounds selected | 768 | 768 | 768 |
| Two nonzero inputs collapsed to one ID | 782 | 782 | 0 |
| Multiple shortest paths | 9,823 | 9,823 | 0 |
| Scores distinguished candidates | 9,805 | 9,805 | 0 |
| Leading width settled a top tie | 18 | 18 | 0 |
| Two-piece boundary moved | 4,921 | 4,921 | 0 |
| ID or inverse discrepancies | 0 | 0 | 0 |

[All counters](../cmux-assets/main/closure-atlas/observations/word-pairs.tsv) ·
[Specific winners](../cmux-assets/main/closure-atlas/observations/word-examples.tsv)

For example, ID 1 followed by ID 168 expands to octets `01 a8`.
In one section the body is `2 0 0 0 | 399` in decimal IDs. Across
the two stages it is `1 0 | 1` followed by `1 0 | 168`. The bars show
where values begin. The second octet can never revise the committed
first-stage IDs. All 1,024 possible second words were varied at every
first word. The two-stage population has zero opportunities for an
intra-leaf tie. The 2,048 NUL occurrences in the sparse cases were
omitted at their sites. The flat route retained them.

This covers all **input pairs**, including alternative decompositions
of the same expanded string. It does not exhaust longer histories.
Two stages within one publication also leave ragged multi-publication
histories as a separate obligation.

## 4. Which of these distinctions occur on actual sources?

I used the [mixed input list](../cmux-assets/main/closure-atlas/ccc/shared-loader/mixed/sources.tsv)
and its [external source ordinals](../cmux-assets/main/closure-atlas/ccc/shared-loader/mixed/ordinals/)
only to specify input byte ranges. The [source observer](../tools/closure_atlas/ccc_source_observations.cc)
starts from those bytes. No earlier writer output or acceptance result
serves as its reference. Each row has an independent flat and typed
outcome. The same physical bytes can legitimately be presented with
different declarations.

| Input | Presentations | Distinct byte strings | Distinct strings admitted as typed observations |
|---|---:|---:|---:|
| Text | 4 | 4 | 4 |
| LLVM bitcode with spans | 4 | 4 | 4 |
| Runtime stack | 4 | 4 | 0 |
| JPEG | 14 | 14 | 14 |
| MPEG program stream | 14 | 14 | 14 |
| Integer PCM in WAVE | 14 | 14 | 14 |
| RGB image | 8 | 8 | 8 |
| RGB motion or audiovisual field | 46 | 30 | 20 |
| Floating-point audio | 42 | 26 | 0 |
| Historical coefficient records | 128 | 64 | 0 |
| PNG | 4 | 4 | 0 |
| **Total** | **282** | **186** | **78** |

The [population](../cmux-assets/main/closure-atlas/observations/population.tsv)
records the first identical physical input by exact byte comparison.
Sixteen motion, sixteen audio and 64 coefficient entries recur in
another presentation. Flat MinGram expanded to every input byte on
282/282 presentations. The frozen typed adapter admitted **94/282**
presentations and **78/186** distinct byte strings. It lacks the
required stack, binary32, historical coefficient and PNG routes here.
Ten raw video presentations require a rational frame rate the frozen
interface cannot express. Their clocks were left unchanged. These
fractions apply only to this input panel and this revision.

The 14 JPEG, MPEG and WAV inputs per kind comprise four atlas examples,
two Animatrix excerpts, two Utena excerpts and six Ghost in the Shell
excerpts. The latter are derivative acquisitions from reference films.
None of the claims is MKV recovery. Coded MPEG motion operands and
chirplet coefficients from raw motion are different source families.
The [vocabulary table](../cmux-assets/main/closure-atlas/observations/vocabulary.tsv)
lists the actual compound IDs used per source and route. In typed
values the atlas inputs together used 768 compounds. The historical
ones used 552.

### What the source observation checks

* For the flat bytes and each typed value interval, compare every
  selected edge with all matching dictionary entries by the suffix
  recurrence. Candidate lookup uses a separate first-two-byte index.
  The [per-input results](../cmux-assets/main/closure-atlas/observations/sources.tsv)
  contain 427,503,836 flat IDs and 135,279,395 typed **value** IDs.
  Among the latter, 1,245,972 decisions had competing minimum counts.
  No selected edge disagreed with its reference. The
  [question comparison](../cmux-assets/main/closure-atlas/observations/questions.tsv)
  also derives the required placements and scalars directly from
  the source facts. All 207,075,667 expanded octets agree. This
  includes 353 implied continuation tails which cost no final digit.
* Recompute joint depths, section capacities and prerequisite offsets
  from the declared products. Compare the ordered sections, literal
  control IDs, expansion and decoded typed rows. A separate
  description reader reconstructs the products from the decoded
  header. All [856 products and 706 stages](../cmux-assets/main/closure-atlas/observations/declarations.tsv)
  agree in description and boundaries across the 94 typed
  presentations. Re-emission from the recovered rows also agreed
  on every ID. This measurement ends at the typed rows. The
  [physical inverse](2026-12-22-ccc-laws.md) uses a different revision.
* On each [declared section](../cmux-assets/main/closure-atlas/observations/sections.tsv)
  vary one legal value where possible, then separately remove the
  entire occupied section or insert a first site in an empty one.
  There were 2,208 value changes, 2,208 removals and 105 insertions.
  All expected control changes and invariances held. No unrelated
  leaf changed. All 4,114 edits with a preceding level kept its prefix.
  The 94 presentations include repeats. On the 78 distinct inputs the
  corresponding totals are 1,728 value changes, 1,833 placement
  interventions and 3,218 comparable earlier prefixes.
* An initial choice of just the last editable section selected MP2
  for every MPEG. The all-section observation reaches 56 DCT,
  14 motion-vector and 14 MP2 sections as well as the syntax and
  packet fields. All 56 escape sections were empty, so their
  insertion was exercised and their value-change coverage remains
  empty. Typed interventions can be outside the language of valid
  physical files. The observer claims only a property of the
  declared sparse operations.

**What remains unmeasured.** The finite literal cursor has a complete
next-choice comparison. An online scored MinGram sampler on arbitrary
headers and continuations does not. Source-specific trust in the
parser, fresh release schedules, and independent unseen programs or
captures need their own populations. None of these observations
measures a neural model's prediction quality.

## Reproduction

Use a runtime Mac with Lean 4.34.0 and the native C++ toolchain. Set
`SRC` to the committed observer checkout, `BASE` to a clean archive
of `50760d80`, and `OUT` to a fresh working directory. Ship both
committed trees to the node before running. All source streams are
read by native code. The finite part requires no media library.

```sh
mkdir -p "$OUT"
sh "$SRC/formal/closure/build.sh" --observations "$OUT/ref" > "$OUT/proofs.txt"
A="$BASE/cmux-assets/main/closure-atlas"
cmp "$OUT/ref/atlas.tsv" "$A/cl3/atlas.tsv"
clang++ -O3 -std=c++20 -mcpu=native -I"$BASE/src/data" \
  "$SRC/tools/closure_atlas/ccc_observations.cc" -o "$OUT/observe"
"$OUT/observe" "$A/cl3" "$A/ccc/mingram.ccv" "$OUT/ref/placements.tsv" "$OUT/finite"
```

For the source observations, `PANEL` names the read-only mixed input
directory. Its `sources.tsv` names each manifest and binary blob.
The ordinal tables identify the selected ranges. Replaying these
measurements requires the actual input blobs and their declared span
files. Private source media are absent from the checked-in tables.
Set `TORCH` to the local libtorch distribution with `include` and `lib`.

```sh
export CCC_CPU_FLAGS=-mcpu=native
sh "$BASE/tools/build_enclosure.sh" "$OUT/lib" --native
sh "$BASE/tools/build_mpeg_syntax.sh" "$OUT/lib" --native
clang++ -O3 -std=c++20 -mcpu=native -ffp-contract=off -DNDEBUG -fPIC \
  -isystem "$TORCH/include" -c "$BASE/src/data/enclosure_spectral.cc" -o "$OUT/lib/spectral.o"
clang++ -O3 -std=c++20 -mcpu=native -ffp-contract=off -DNDEBUG -I"$BASE/src/data" \
  "$SRC/tools/closure_atlas/ccc_source_observations.cc" "$OUT/lib/spectral.o" \
  "$OUT/lib/jpeg.a" "$OUT/lib/mpeg.a" -L"$TORCH/lib" -Wl,-rpath,"$TORCH/lib" \
  -ltorch_cpu -lc10 -lz -o "$OUT/sample"
DYLD_LIBRARY_PATH="$TORCH/lib" "$OUT/sample" "$PANEL" "$A/ccc/mingram.ccv" "$OUT/sources"
```
