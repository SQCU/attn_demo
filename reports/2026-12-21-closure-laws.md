# Which closure laws survive a byte boundary?

21 December 2026 · [Contract](../docs/metadata-access-SPEC.md#q23--the-byte-contract) · [Wire](../docs/metadata-file-tokenizer.md) · [Proofs](../formal/closure) · [Native observations](../cmux-assets/main/closure-atlas/laws) · [Recorded inputs](../cmux-assets/main/closure-atlas/bytes)

**Canonical replay holds for the formal CL2 grammar. Three stronger
claims have counterexamples in the running reader and writer.** The
grammar repeats some forced counts. A suspended reader can have no legal
completion. Different views can end at the very same byte. These are
independent claims, and all three can fail on a uniquely decodable code.

The [normal forms for these witnesses](2026-12-21-closure-normal-forms.md)
derive the proposed bytes, the legal next choices and the exact disclosure
boundaries. The observations below remain pinned to CL2 at `e570d351`.
[CL3 validation](2026-12-21-cl3.md) follows each case into the current
writer and reader, including the change to digit admissibility on import.

Fix the public prior, the parser's declaration and the partition of new
facts into ordered releases. A comparison class preserves the facts
observable at every promised cut and the obligations for the future.
Physical order of distinct sparse pairs disappears. An observable physical
program-counter mapping survives as metadata. A change in availability
can change the declaration and even the coefficient basis.

| Law | Result | Evidence |
|---|---|---|
| Equivalent presentations converge and distinguishable observations stay distinct | Proved for legal sparse pairs and groups on a fixed chart. The native finite comparison found zero splits and zero merges under each prior. | [Pairs](../formal/closure/Section.lean) · [Groups](../formal/closure/Body.lean) · [325 classes](../cmux-assets/main/closure-atlas/laws/equivalence.tsv) |
| Metadata support precedes edits. Body support precedes values. | The receiver obtains both address lists before consuming the corresponding values. Holding the support fixed preserves the prefix through that boundary. | [Header](../formal/closure/Envelope.lean) · [Body](../formal/closure/Receiver.lean) · [Interventions](../cmux-assets/main/closure-atlas/laws/operands.tsv) |
| Inversion and stable retokenization | The independently specified read rules consume exactly the writer's language. Rewriting any valid completion preserves all prefix bytes, even within an integer. | [Inverse](../formal/closure/Inverse.lean) · [Fragment comparisons](../cmux-assets/main/closure-atlas/laws/fragments.tsv) |
| Extension without rewriting | The same released history produces the same committed prefix under all futures. Opening another named chart can leave the first unfinished. | [Public state](../formal/closure/Stream.lean) · [Shared histories](../cmux-assets/main/closure-atlas/laws/branches.tsv) |
| Intersection and compatible union | Proved for restrictions of a common partial map. Every ordered pair in both finite selection families recovered the expected bytes. | [View algebra](../formal/closure/Views.lean) · [Mask comparisons](../cmux-assets/main/closure-atlas/laws/restrictions.tsv) |
| Every entailed decision disappears | **False.** An occupied singleton and an unchanged-length edit of one byte both repeat the count. | [Three count witnesses](../cmux-assets/main/closure-atlas/laws/forced.tsv) |
| Every suspension permits a legal continuation | **False.** A partial integer can already exceed its semantic bound. | [First impossible digit](../cmux-assets/main/closure-atlas/laws/progress.tsv) |
| A byte cut alone identifies every requested view | **False.** A value entailed by placement can advance the observation without another byte. | [Coincident cuts](../cmux-assets/main/closure-atlas/laws/disclosure.tsv) |

## Three counterexamples

### Forced metadata

The two recorded programs share this body, shown in hexadecimal.

```text
03 | 01 | 02 | 02 00 01 | 08 06 10 30 22
```

The first byte declares all three sections occupied. Their capacities
are 1, 2 and 4. The receiver already knows the first section has exactly
one member. CL2 still requires the second byte, `01`, at zero-based
offset 75 in [IN01](../cmux-assets/main/closure-atlas/bytes/operands/implicit.wire)
and 85 in [EX01](../cmux-assets/main/closure-atlas/bytes/operands/shuffled.wire).
The [concrete inverse](../formal/closure/Recorded.lean) identifies the five
instruction values as 5, 4, 9, 25 and 18. Both programs have the same
instruction relation. Their headers preserve the other distinctions.

The same problem occurs in metadata. Follow the recorded meter with
another publication changing its one-byte unit from V to W. The second
record starts `01 06 01 04 01 01 01`. It announces a publication, six
fields, one changed field, field four and a new extent of one. Its
inherited extent and representation are unchanged. The count at offset
5 must be one. The next byte is the actual XOR edit. Both happen to be
`01`. Only the edit chooses among different possible unit values.

[The count proof](../formal/closure/Support.lean) uses only the public
constraint `1 ≤ K ≤ N`. For a positive extent this forces the count
exactly when `N = 1`. Extra constraints could force other decisions.
This witness refutes complete omission without requiring a global
shortest-code argument. The byte remains mandatory in CL2.

### Suspension and progress

At the first program count, replace `01` with `80` and stop. The
[receiver](../src/data/enclosure_cursor.h) suspends at digit one of
the same question. Every minimal base-128 integer starting this way
is at least 128. Its maximum legal value here is one. No suffix works.
The reader has accepted a fragment for buffering. It has never accepted
a complete record with that count.

The [progress law](../formal/closure/Dialogue.lean) applies to a prefix
with a completion. The [impossibility proof](../formal/closure/Publication.lean)
explains why the presence of a pending question cannot serve as a mask
of legal next bytes. A generator requiring a valid continuation after
every draw needs the residual language of the prefix.

### A cut can have more than one meaning

Project the IN01 program to port presence, preserving its three supports.
Assign each occupied site the singleton value +1. The following is a
new coefficient observation. It intentionally forgets the opcodes.

| Joint level | Requested facts | Whole publication byte cut | Visible facts at that cut | Separate publication cut | Visible facts there |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 73 | 5 | 77 | 1 |
| 1 | 3 | 73 | 5 | 88 | 3 |
| 2 | 5 | 73 | 5 | 101 | 5 |

All values follow from the support. A deterministic function of the
same 73 bytes cannot return three distinct observations. An explicit
level argument recovers each projection. If the receiver must also
remain ignorant of the later support, publish the levels separately.
The original instruction values have distinct whole-publication cuts at
81, 83 and 85 bytes. [Both traces](../cmux-assets/main/closure-atlas/laws/disclosure.tsv)
use the same reader.

## What the proofs establish

Let $A$ fix the prior and grammar, $P$ be canonical packets of header
edits and occupied rows, and $W$ be a tape. The reader is a relation
with a specified unconsumed suffix. Its derivation is independent of
the spelling function. The stream theorem is

$$
\operatorname{Decodes}_A(W,P)
\iff \operatorname{Admissible}_A(P)\land W=E_A(P).
$$

The separate [injectivity proof](../formal/closure/Stream.lean) gives
$E_A(P)=E_A(Q)\iff P=Q$ on that domain. Together they give both inverse
laws. A physical source first passes through its declared normalization
$C_A$. For an admitted source the promised inverse is $C_A(x)$. For the
full source-level biconditional, a parser must preserve exactly the
distinctions in the chosen source equivalence.

* [Integer and rank equations](../formal/closure/Wire.lean) and the
  [minimal integer reader](../formal/closure/Read.lean) establish
  consumption with arbitrary following bytes. The [scalar rules](../formal/closure/Scalars.lean)
  cover asymmetric signed bounds, measured zero and nonzero raw octets.
* The [ordinal proof](../formal/closure/Positions.lean) factors a strictly
  increasing support into gaps and maximal runs. The [reader proof](../formal/closure/Reader.lean)
  inverts the gap, implicit separator and length decisions. It uses no
  dense complement. The [field proof](../formal/closure/Metadata.lean)
  recovers extent and type and characterizes nonzero XOR exceptions
  relative to the effective inherited field.
* The [dependent dialogue](../formal/closure/Dialogue.lean) formalizes
  the [OCaml description](../docs/metadata-bidirectional-ocaml.md).
  Equal admitted answers force the same next program. The viability of
  each alternative is an explicit premise of the branching argument.
  Equal suffix keys alone imply no such equality of programs.
* The [stream proof](../formal/closure/Stream.lean) quantifies over a
  deterministic interpretation of the received header and public state.
  A final close byte makes an additional commitment. It lies outside
  the open prefix protected by the extension law.

**Proof boundary.** Lean checks a mathematical specification. The
production Python and C++ were exercised separately. The proof assumes
representable extents, legal normalized inputs, stable identities and
a fixed public interpretation. It reasons over natural numbers with
explicit 64-bit recognition for the integer theorem and the tagged
extent. It does not prove machine arithmetic, memory safety, external
file adapters, the chart compiler, coroutine implementation, or all
malformed-input behavior. Source-specific admissibility can further
restrict both sides of the inverse. It must be the same restriction
on both sides. No equivalence between independently fitted windows
is assumed.

The [clean Lean 4.34.0 build](../cmux-assets/main/closure-atlas/laws/proof.txt)
reports dependencies for 40 public statements. Only `propext`,
`Classical.choice` and `Quot.sound` occur. The build imports only Lean's
Init library and the local proof modules. The final dependency pass uses
trust level zero.

## What happened on native bytes

**Canonicity.** In [the finite comparison](../tools/closure_atlas/equivalence.py)
two indexed edits independently occur or disappear. Each of four
original readings is absent, measured zero or its recorded value. Add
the original signed observation. This gives $2^2 \cdot 3^4 + 1 = 325$
classes. Permute every surviving list of header and body pairs
independently, including the empty list. This gives 3,213 input strings.
Of the 325 classes, 298 have more than one physical presentation. All 325 distinct
outputs survive under each prior, fresh and following the meter.
[Per-class results](../cmux-assets/main/closure-atlas/laws/classes.tsv)
record zero parse, inverse and replay errors. Header prefixes separate
five classes and complete support prefixes separate 65 under each prior.

**Across operands.** [The common traversal](../tools/closure_atlas/operand_laws.py)
covers 15 framed records and six program or runtime records, including
text, printed LLVM IR, image, JPEG, PCM, video with motion and sound,
and sparse readings. It compares 62 physical presentations including
the originals. Reversing group and pair order where applicable caused
zero spelling discrepancies. All 2,088 declared LLVM prerequisite
comparisons placed the dependency earlier. One opaque header edit on
each record preserved its edit support. One legal value change in each
of 20 nonempty records preserved its entire support prefix. This is a
comparison of declared observations. The altered observations need not
be valid source files.

**History.** The [80 stage rows](../cmux-assets/main/closure-atlas/laws/cuts.tsv)
give exact projected recoveries on the original schedule comparisons
and on the edited staged stream. Deleting the last occupied level left
all 57 earlier staged prefixes fixed and changed all 57 corresponding
whole-publication prefixes. In the whole publication the receiver was
promised every occupied address up front. The [two named programs](../cmux-assets/main/closure-atlas/laws/schedules.tsv)
admit 20 interleavings. All 18 nonempty shared histories with multiple
futures had one committed spelling. The [fragment ledger](../cmux-assets/main/closure-atlas/laws/fragments.tsv)
covers all 29,960 splits $u|v|w$ of six recorded publications including
empty fragments. Receiving $u$ then $v$ agreed with receiving $uv$ on
the exposed state and keys. Resuming with $w$ recovered the same
observation and wire.

**Masks and locality.** For the original readings and for measured
zeros, form all 64 selections of the two indexed edits and four body
sites. Over [8,192 ordered pairs](../cmux-assets/main/closure-atlas/laws/restrictions.tsv),
applying two selections gave the intersection and requesting both
together gave the union, byte for byte. The union law assumes a common
observation and compatible overlaps. It makes no claim about merging
arbitrary edits with conflicting contents. The [prehash witnesses](../cmux-assets/main/closure-atlas/laws/neighborhoods.tsv)
show both directions of disagreement. Site 6 keeps its enclosure key
when site 5 is inserted, changing its suffix from `01 06 01` to `01 04 01`.
For measured zeros, sites 5 and 6 have the same suffix `00 00 00` but
different enclosing coordinates. The suffix can match again after an
earlier divergence. This cannot authorize reuse of a full causal history.

## Reproduce

The algebra ran on M6v8 and the production core on M6v9. Fresh builds
of revision `d60d7d9b` reproduced the [Lean dependencies](../cmux-assets/main/closure-atlas/laws/proof.txt)
and all [twelve native ledgers](../cmux-assets/main/closure-atlas/laws/replay.sha256)
byte for byte. No training, rendering or source reanalysis is needed.
Run from `attn_demo`. The native build uses the existing C++20,
Python and pybind11 toolchain. `PY` selects that Python executable.

```sh
set -e
sh formal/closure/build.sh
export PY=python3
work=$(mktemp -d)
sh tools/build_enclosure.sh "$work/core" --core
export PYTHONPATH="$work/core:$PWD"
atlas=cmux-assets/main/closure-atlas
for module in equivalence restrictions continuations operand_laws
do
    "$PY" -S -m "tools.closure_atlas.$module" "$atlas/bytes" "$work/laws"
done
for ledger in "$atlas"/laws/*.tsv
do
    cmp "$ledger" "$work/laws/$(basename "$ledger")"
done
```

The native programs [enumerate inputs](../tools/closure_atlas/equivalence.py),
[project requests](../tools/closure_atlas/restrictions.py),
[resume publications](../tools/closure_atlas/continuations.py) and
[compare operand presentations](../tools/closure_atlas/operand_laws.py).
All use [the shared header](../src/data/header.py). The CL2 grammar and
the archived input streams remain unchanged.
