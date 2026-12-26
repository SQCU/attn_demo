# Constraints for one streaming CCC implementation

26 December 2026 · Design constraints and derivation. The byte examples are
archived observations. The execution plan below has no performance result yet.

**A support writer has no value operand.** Its inputs are a public domain,
the already established obligations and the ordered addresses that are
present. Its output determines which value questions exist. A value writer
can compute its stores concurrently, but no fact about those stores can
enter the preceding placement. This distinction lets us remove a reduction
over magnitudes and a synchronization point at the same time.

## A complete example with an inherited declaration

At revision `c940137d`, the meter has a billion metadata positions with
exceptions at 3 and 999,999,999. A separate billion-site signed field has
four occupied sites. The first publication occupies 103 bytes, including
the signature and declaration. Bytes `[0,33)` place the metadata,
`[33,94)` supply its values, `[94,99)` place the readings, and
`[99,103)` supply their ranks. The chart declares the signed alphabet
before any reading is observed.

Here are the **entire next two records** of the archived stream, in hex.
The previous header is now available. Spaces and bars cost no bytes.

```text
header    placement         values
02 06 00 | 04 00 01 02 01 | 04       01 03 00
02 06 00 | 04 00 01 02 01 | fe a5 1d 01 03 00
```

* `02 06 00` means staged publication, six fields, zero changed fields.
  Both metadata exceptions are inherited. Neither gets a new occurrence.
* Four readings form the maximal runs `[0,2)` and `[5,7)`. The first gap is
  zero and its length minus one is one. The mandatory separator consumes
  site 2. The next gap is two from site 3, followed by another length
  minus one of one.
* The first record reads `+3, −1, −2, +1`. Only the first value changes,
  to `+240000`. Its rank grows from 4 to 479998. Even the final `00`
  is informative here. It means +1. An empty field under this chart
  requires only the placement count `00` and supplies no value.

Reversing the order of the addressed input pairs preserves the full first
spelling. Changing the magnitude preserves exactly the first 99 bytes
of the standalone publication, or eight bytes under the repeated header.
Writing a maximum width derived from the readings, the payload byte
length or the next record offset before those values fails this example.

The original bytes and allocation receipts are in Git history. These
commands inspect the artifacts without running historical source.

```sh
git show c940137d:cmux-assets/main/closure-atlas/cl3/meters/meter.txt
git show c940137d:cmux-assets/main/closure-atlas/cl3/meters/mixed.cl | od -An -v -j103 -N26 -tx1
git show c940137d:cmux-assets/main/closure-atlas/ccc/laws/literal/storage.tsv | head -2
```

## What the declaration fixes

For a complete input, require recovery of both the original bytes and the
declared closure facts. For arbitrary received bytes, require literal
replay and the bindings established so far. Those are [two distinct
inverses](metadata-total-decoding.md#the-two-inverses). A deliberate
projection has its own declared view.

The parser supplies a reversible physical layout, stable identities,
prerequisites, refinement axes, scalar domains, defaults and release
boundaries. Carry physical inverse permutations where order matters.
Opaque input bytes, including names, remain byte spans. Use numeric
operations and offsets for control. Acquire the support from the source
and its declared baseline. Pass the resulting addresses to placement with
no payload pointer. The shared traversal never dispatches on a modality name.

Within a release, take the joint depth of a coordinate as the maximum
of its declared axis depths, offset by completion of prerequisite roots.
Break ties by the [declared order](metadata-file-tokenizer.md#one-declaration-and-one-order).
Temporal detail in an available volume participates in the same rule.
Later arrivals extend the committed stream. Changing a compute tile,
delivery fragment or worker schedule cannot change a release.

For fixed public context, let $U_q$ be the promised evidence at cut $q$,
and $Z_q$ the visible bytes and every feature the consumer can inspect.
Require [ExactView](../formal/closure/Stages.lean#L8) at each promised cut.

$$
Z_q(x)=Z_q(y)\quad\Longleftrightarrow\quad U_q(x)=U_q(y).
$$

At placement, equal earlier facts and equal support give equal prefixes
even if ranks differ. Conversely, distinct admitted supports remain
distinguishable. A later support change leaves the preceding stage fixed.
The scope for the next prediction and its serial history are functions of
the consumed prefix. Internal allocation offsets remain private. A dictionary
can tile each completed interval independently, including header, metadata,
support, values and close. Its choices preserve every expanded control byte
and stop at each disclosure boundary. See [ccctok and clodtok](ccctok-clodtok.md)
for the shared spelling rule and the limits of the current CCA3 declaration.

A restricted view keeps the original identities of retained sites. If a
gap depended on an excluded sibling, compute it in the restricted domain.
Deleting an interval verbatim is correct only when the surviving bytes
already spell that restriction. For example, retained stages 0, 2 and 4
must still denote stages 0, 2 and 4. Encode the surviving ordinals by the
same support operation when the prior does not entail them.

## One support operation

Use the [same operation](metadata-file-tokenizer.md#the-four-uses-of-support)
for changed fields, changed octets, occupied sections and occupied sites.
The public count interval is $[L,N]$.
Selection by a parent can establish $L=1$. A changed field whose type or
extent changed can have zero octet edits. Emit nothing for a singleton
interval and execute its consequence. An empty support discharges its
descendant questions. A measured zero, a pending answer and a failed
claim have separate consequences.

For $K$ strictly increasing live addresses $s_i$, equal successive values
of $s_i-i$ identify one run. For each head at occupied ordinal $i$ with next head $j$
(or $K$), compute

$$
b=\begin{cases}0&i=0\\ s_{i-1}+2&i>0\end{cases},
\quad m=K-i,\quad f=N-b-m,\quad g=s_i-b,\quad a=j-i-1.
$$

Apply the bounded rule once to $K$ in $[L,N]$, then to each $g$ in
$[0,f]$. Apply it to $a$ in $[0,m-1]$ only when
$g<f$ and $m>1$. Otherwise the length is forced. A head owns the entire
run across lane and page boundaries. Adjacent comparisons, lane masks
and a segmented scan establish the heads and ends. The [independent
map](metadata-dictionary-actions.md#sparse-runs-as-an-independent-map)
needs neither a prior encoded digit nor a bitmap of the ambient domain.
The sufficient inputs at a head are the two occupied ordinals, first
site, preceding run end, count and extent. No payload load is due here.

## Exact emitted length of a bounded integer

Here is a closed form for the [bounded digit rule](../formal/closure/Bounded.lean).
This derivation specializes that rule to machine integers. The Lean file
proves the original recurrence. The closed form below is a paper proof.

For an admitted $L\le x\le H$, put

$$
D=\min\bigl(x,\max(H-x,\min(x-L,\lfloor x/2\rfloor))\bigr).
$$

For a 64-bit unsigned operand let $\operatorname{clz}_{64}$ count leading
zero bits. The emitted byte count is

$$
\ell= [L\ne H]\left(1+\left\lfloor
\frac{63-\operatorname{clz}_{64}(D\mathbin{\mathrm{OR}}1)}{7}
\right\rfloor\right).
$$

**Proof.** A non-singleton interval requires a first digit. After $k\ge1$
continuations let $B=128^k$. Another byte is necessary exactly when $x\ge B$
and some other legal positive quotient has the same residue. The nearest
larger candidate exists if $H-x\ge B$. The nearest smaller candidate
exists if both $x-L\ge B$ and $x\ge 2B$, since its quotient must still be
positive. These tests combine to $D\ge B$. Counting the powers of 128
that satisfy this inequality yields the formula. Always $D\le\lfloor H/2\rfloor$,
so nine digits suffice for a 64-bit interval.

Emit the low $\ell$ base-128 digits. Digit $i$ has its high bit set
exactly when $x$ shifted right by $7(i+1)$ is nonzero. Even the **last
emitted** digit can carry that bit. In $[0,128]$, 128 spells `80`.
In $[0,256]$, it spells `80 01`. In $[0,255]$ every answer spells its
own byte. For $[1,1]$ there is no byte. All use the same rule.

The writer obtains disjoint destinations by an exclusive scan of the
counts in canonical order. The lengths are private work coordinates.
No table indexed by $H$, retry on wide values or serialized length lane
is needed. Fixed signature bytes and literal octets retain their specified
framing. Across $P$ opened support domains and $R$ maximal runs there are
at most $P+2R$ bounded placement questions. With $V$ outstanding scalar
questions, the corresponding spans occupy at most $9(P+2R+V)$ bytes,
excluding other framing. Reserve by scanned actual lengths. The bound
is for analysis only.

## The inverse and the storage boundary

Use one transition description in both directions. A live lane holds the
current operation, scope reference, remaining count, next address, integer
bounds, residue, shift and buffer offsets. These are numeric fields. The
writer supplies an answer. The reader supplies only the next available
octet. Both apply the same forced consequences before requesting more input.

For a continuing digit with low seven bits $d$, update both endpoints
using unsigned saturating subtraction $S(a,b)=\max(0,a-b)$.

$$
L'=1+\lfloor S(L,d+1)/128\rfloor,\qquad
H'=\lfloor S(H,d)/128\rfloor.
$$

An empty interval lifts the failed term exactly once. A singleton binds
the remaining quotient immediately. A terminal digit must belong to the
current interval. Use masks for these outcomes and for lanes waiting on
input or output. Preserve the incomplete integer without advancing a second
time. [Local unenclosure](metadata-total-decoding.md#read-and-unenclose)
keeps the literal failed term and transfers the **next** byte to the
nearest independently established question. It requires no search,
exception unwinding or reparse.

Once a run's gap $g_i$ and length $r_i$ are established, its first site
is $g_i+\sum_{j<i}(g_j+r_j+1)$ and its first value ordinal is
$\sum_{j<i}r_j$. These are two exclusive scans within the domain.
One incoming run advances the same two sums. An incomplete run retains
its own question. A SIMD lane boundary has no significance to either sum.

Each complete value commits immediately. With a five-byte octet span,
`03 00 01 01 | 35 14` binds sites 0 and 1, establishes absence at 2 and
3 and leaves site 4 pending. The established outer byte prefix is
`35 14 00 00`. Appending `05` finishes it. Buffering all three values
until the final octet would hide two known bindings. Never manufacture
a zero for site 4. A separate literal replay view retains the received
wire, including malformed terms, through borrowed spans or a streaming sink.

**Registers hold the transition. Storage holds information that must
survive between transitions.** For example, at a support cut, a reader
of an arbitrary $K$-subset of $N$ sites has to distinguish
$\binom{N}{K}$ placements. For a one-pass reader, at least
$\lceil\log_2\binom{N}{K}\rceil$ bits must survive somewhere if the
suffix can be identical. Store the placement once in caller-owned
output as runs or retained wire spans. The value cursor references
that output. A borrowed span pins its page until the last use. A general
prerequisite graph likewise needs addressable records for live references.
A fixed register count cannot encode an unbounded document.

Use fixed input, output and scratch pages supplied before execution.
The caller drains completed pages and supplies space for outstanding
obligations. A page boundary suspends the existing state. It never
inserts a new declaration, splits a run, changes the byte spelling or
converts a resource shortage into a failed claim. A count that has
yet to be established can delay a placement. In a live stream the
source seals the current disclosure group before its count is published.

## What qualifies the implementation

* One native transition system covers every modality, width, density,
  fragment size and malformed suffix. The scalar law and source
  prerequisites come from the declaration. No string types, string
  comparisons, per-term objects, dynamic allocation, growing stacks,
  interpreter callbacks or rare-case serializer. Refill and drain use
  the same numeric cursor. A fixed lookup table may implement a function
  of public operands. No input-dependent table construction is needed.
* Process occupied lanes with comparisons, bit operations, population
  counts, scans and masked stores. Scan independent runs and digit widths
  within a sealed group. Keep independent streams in flight. The actual
  outstanding question orders a live read. Neither representation requires
  a global barrier per digit. Unpredictable data-dependent branches in
  the inner transition are a defect. Inspect generated instructions and
  count misses and spills on the target machine. A source-level select
  alone gives no machine-code guarantee.
* Charge work to source discovery, declared operations, live addresses
  or runs, emitted digits and requested output. An indexed input with
  four live rows costs no sweep over a billion addresses. A raw input
  without a support index requires reading the bytes that establish
  support. Dense reconstruction necessarily writes the requested extent.
  Keep these costs separate. A singleton alphabet can leave a large
  interval as one implied run.
* Compare the public writer and reader on the same declarations, releases
  and sources. Inspect exact recovered bytes, typed bindings, omitted
  obligations, protected prefixes, fragmentation and midpoint edits.
  Compare semantic beam identity after deletion. A replay of the input
  tape checks a different inverse. Verify these properties before using
  the timings. The [composition laws](../formal/closure/Composition.lean)
  concern the admitted grammar. They do not certify a native binary.
* Count allocator calls across all workers in both directions. Any
  nonzero count during processing fails the allocation requirement.
  Report branch misses per live answer, cycles per useful
  byte, bytes moved, first committed output, tail latency and sustained
  throughput. Use at least 1 MiB per direction and a thousand-document
  workload. Include dense, sparse, irregular, long-digit and interrupted
  inputs in the breakdown. Separate ingress, parser, CCC, optional
  dictionary and physical inverse costs. Compare against the fastest
  equivalent serializer on the same hardware with the same useful work
  and concurrency. Report the rate ratio for each input class so a slow
  case cannot disappear into the mean.

The [historical measurement](../reports/2026-12-22-ccc-laws.md#did-the-omitted-occurrences-occupy-memory-first)
illustrates the distinction. The literal meter row in the archived
`storage.tsv` records 62 allocation requests for encoding (6,134 bytes)
and 136 for reading through finish, including its canonical re-encoding
(12,372 bytes). These counted
replaceable C++ allocation functions on the observing thread. The old
writer established a useful spelling while failing the allocation
requirement. No branch-miss or register-residency result follows from
those counters.
