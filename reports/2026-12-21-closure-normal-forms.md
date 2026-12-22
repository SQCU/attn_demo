# What should the receiver know at each byte?

21 December 2026 · [Three native witnesses](2026-12-21-closure-laws.md#three-counterexamples) · [Receiver equivalence](../docs/metadata-access-relations.md#the-receivers-equivalence) · [One interpreter](../docs/metadata-bidirectional-ocaml.md#one-interpreter) · [Kernel record](../cmux-assets/main/closure-atlas/laws/normal-forms.txt)

**Choose the disclosure boundary first. Then suppress exactly the steps
that the receiver can take on its own.** An occupied parent can make a
count disappear. Withholding that same parent from an earlier view can
make the count informative again.

| Witness | Canonical action under the stated promise |
|---|---|
| A required count has a single possible answer | Bind it silently, execute its continuation and consume no byte. |
| The next octet leaves zero legal completions | Reject that transition. There is no canonical observation to recover. |
| Three port views coincide at byte 73 | For exact outer views, move the later support into its own stages. For a query against already disclosed support, use the logical level. |

**Implementation update.** [CL3](2026-12-21-cl3.md) implements these
forms, including contraction inside an integer. The live
[reader comparison](../cmux-assets/main/closure-atlas/cl3/index.html)
uses the new public format declaration. The derivation below starts from
CL2 at `e570d351`. All byte strings are hexadecimal fragments.
Vertical bars show boundaries and cost no bytes.

## The public question

Fix the parser's declared geometry, prior bindings, availability history,
publication schedule, and the observations promised at each cut. Call this
shared information $\Gamma$. Unknown future occupancy stays private.
At any reached question consider the legal completions of the admitted
prefix. Group answers only when the receiver can interchange them at
every promised observation and after every legal continuation. This
[continuation equivalence](../docs/metadata-access-relations.md#the-receivers-equivalence)
also preserves the legality of future inputs. Identical current pictures
alone do not establish it.

| Situation at a required decision | Reader and writer |
|---|---|
| No such question in this enclosure | Traverse nothing. A descendant of an absent branch has no entry. |
| No viable answer | The prefix or declaration is inconsistent. |
| One viable answer | Derive it and update the state, including any publication. Emit $\epsilon$. |
| Multiple distinguishable answers | Keep the agreed encoding of the choice. Suspend for input only at a viable open choice. |
| A declared end | Finish. If stopping and continuing are both possible, their distinction must be conveyed. |

This is the operational consequence of [the Bricken reading](../docs/metadata-access-relations.md#1-which-occurrences-can-disappear).
The inherited answer acts inside the enclosure without being copied.
An inapplicable question, a forced binding, a measured zero and an
interrupted transport have different consequences even if no byte arrives.
The [question reduction](../formal/closure/NormalForm.lean) is idempotent.
It preserves the trace of answers, cuts and continuations. Its productivity
premise requires each counted alternative to have a legal future.

For a unique spelling, keep the existing [declared order](../docs/metadata-file-tokenizer.md#one-declaration-and-one-order)
and the labels of surviving choices. Within each publication, give edit
support before edits, then body support before body values. Among available
sections order by joint refinement stage, declared root and coordinate.
The same rule applies to a port, a wavelet, a time-varying chirplet
coefficient and a byte in an indexed field. A parser must supply those
coordinates and dependencies.

## 1. An occupied singleton and a changed byte

Let $K$ be the number of exceptions in a scope of size $N$. With no other
restrictions the public domain is $[L,N]$. Use $L=1$ when the parent
already selected an occupied section. For a field already selected as
changed, use $L=1$ when its storage kind and extent match the prior.
Otherwise use $L=0$. A type or length change can explain the difference
with zero edited octets. The prior must include the convention for new fields.

For $L\le K\le N$, at the level of whole integer questions use

$$
C(L,N,K)=
\begin{cases}
\epsilon & L=N,\\
U(K) & L<N.
\end{cases}
$$

$U$ is the existing minimal unsigned base-128 spelling. Continue with
the same maximal runs. $L>N$ is impossible. An empty optional scope of
capacity zero is forced empty. In a capacity-one **optional** scope,
`00` and `01` still distinguish absence and presence. Where the declaration
imposes further constraints, apply the rule to the actual viable domain.

### The two program bodies

`03` selects all three sections of capacities 1, 2 and 4. Their site
sets are $\{0\},\{0,1\},\{0,1\}$. Only the first site's count follows
from the occupied-section list alone.

```text
CL2          03 | 01 | 02 | 02 00 01 | 08 06 10 30 22
whole view   03 |    | 02 | 02 00 01 | 08 06 10 30 22
```

The surviving `00` selects a real gap of zero in the final section.
The following `01` selects a run of length two. Both program bodies
recover the instructions 5, 4, 9, 25 and 18. Their distinct declarations
and any observable program-counter mapping survive.

### Field four changes from V to W

```text
              record  fields  changed  ordinal  tag  count  XOR
CL2             01      06      01       04     01    01    01
whole view      01      06      01       04     01          01
```

Here `01` at relative offset 5 repeats the entailed count. The final
`01` is the actual update $0\mathrm{x}56\oplus0\mathrm{x}57$. The same
prior also permits other updates. Removing that octet would destroy the
distinction. These are semantic steps. Deleting repeated byte patterns
would lose the field boundary.

[CountScope](../formal/closure/CountScope.lean) derives the read/write
equivalence with the bound carried into the scope.
[ReducedRecords](../formal/closure/ReducedRecords.lean) proves that both
new fragments have exactly the claimed inverse among all well-typed
candidates and leave an arbitrary following suffix untouched.

## 2. The impossible continuation

For the public language $\mathcal L_\Gamma$ of legal complete spellings
and a received prefix $p$, define

$$
R_p=\{t\mid pt\in\mathcal L_\Gamma\},\qquad
B_p=\{b\mid\exists t,\;bt\in R_p\}.
$$

An empty residual is failure. An admitted terminal has $\epsilon\in R_p$.
A prefix-free question makes termination unambiguous. A pending input
request alone establishes neither fact. Use the live children $B_p$.

In the old count slot, $K\in[1,1]$. Only `01` can start the answer.
The [recorded `80`](../cmux-assets/main/closure-atlas/laws/progress.tsv)
would require $K\ge128$. **There is no repair by appending digits, treating
it as a pause, or silently mapping it to one.** In the new whole view
the first slot consumes nothing. The next count has domain $[1,2]$ and
accepts exactly `01` or `02`, with `02` selected in the example.

The same decision is available midway through an integer without
enumerating counts. For a remaining interval $[L,H]$ a final digit
$d<128$ is possible exactly when $L\le d\le H$. After a continuation
digit $128+d$, a minimal numeral must have $K=d+128q$, $q\ge1$. Thus

$$
L'=\max(1,\lceil(L-d)/128\rceil),\qquad H'=\lfloor(H-d)/128\rfloor.
$$

The edge exists iff $L'\le H'$. Repeat on $[L',H']$. This
[interval calculation](../formal/closure/NextDigit.lean) is exact when
every integer in the public interval has a legal continuation. With
holes in the domain intersect with the actual continuation constraints.

The same omission principle can be applied **inside** the numeral.
In $[0,128]$, `80` determines 128, so the receiver infers the `01`
suffix. In $[0,256]$, `80 01` and `80 02` are both live. The second
octet is then essential. Contracting digits changes the wire convention
further than omitting entire singleton questions. The concrete count
examples above have one-byte answers and agree under both conventions.

[Branches](../formal/closure/Branches.lean) proves that contracting
forced edges of a fixed prefix-free tree preserves unique consumption
and is idempotent. Every emitted digit has a different viable sibling at
the same emitted prefix. [Residual](../formal/closure/Residual.lean)
gives the inverse relation. Restricting the original program to a viable
prefix and then contracting gives exactly the remaining traces obtained by
contracting first and restricting to the corresponding emitted prefix.
This statement covers a cut inside a numeral. It makes no claim that a
full future language must be materialized or is cheap to decide for
arbitrary source constraints.

## 3. The same prefix at three levels

Let $U_i$ be the requested view through level $i$ and $P_i$ everything
observable up to that cut, including visible lengths, framing and any
other side information. For a fixed $\Gamma$ an exact cut requires

$$
P_i(x)=P_i(y)\quad\Longleftrightarrow\quad U_i(x)=U_i(y).
$$

Left to right gives recoverability. Right to left prevents premature
disclosure. Equivalently for deterministic discrete observations and
all source distributions, $H(U_i\mid P_i,\Gamma)=0$ and
$I(X;P_i\mid U_i,\Gamma)=0$. A single legal pair with the same outer
view and different readable fine support refutes the second direction.
An ordered chain of recognizable prefixes requires nested observations.

In the [presence projection](../cmux-assets/main/closure-atlas/laws/disclosure.tsv)
each occupied site has the sole possible value +1. At byte 73 the whole
support is known. A query at `(73, level)` can return one, three or five
ports. A decoder receiving only those 73 bytes has one input. Adding a
delimiter after the support cannot make any of the fine ports unknown.

**For exact coarse-to-fine cuts, publish support at its own level.**
Within each stage publish all its support before any of its values.
A demand for every future address before the first value is incompatible
with withholding independently variable future addresses at that cut.

Take the fixed public chart with one optional section at each of three
stages. Its capacities are known. Its occupancy is private until each
stage. Use that section's site count itself to distinguish empty from
nonempty. There is no advance occupancy list. The section identity follows
from the public schedule. This yields the following **body fragments**.

| Stage | New occupied sites | Presence only | Signed program | Cumulative ports |
|---|---|---|---|---:|
| 0 | {0} | `01` | `01 08` | 1 |
| 1 | {0,1} | `02` | `02 06 10` | 3 |
| 2 | {0,1} | `02 00 01` | `02 00 01 30 22` | 5 |

Here the first `01` answers a genuine question. Nobody sent `03`.
If the chart itself requires a root, derive its presence silently.
A logical cut can then occur at the same offset as a previous cut.
A receiver can run those publications in order, or take an explicit
view index. An independently observable choice of whether or when to
release needs its own evidence. Padding cannot supply it.

For a pair that separates the two contracts, shift only the last two
occupied sites from {0,1} to {1,2}. Leave all five values equal to +1.
The declarations, counts, lengths and first two levels agree.

```text
                         last sites {0,1}    last sites {1,2}
whole support first      03 02 02 00 01      03 02 02 01 01
staged support           01 | 02 | 02 00 01  01 | 02 | 02 01 01
```

The whole support reveals which pair was chosen before the first value
cut. The two staged bodies agree through `01 02` and the next count.
Keeping only the first two stages now removes the distinction itself.
In a uniform draw between these two alternatives the first whole-support
cut reveals one bit about the final placement. The staged cut through
level 1 reveals zero bits about it. This follows from the two partitions
without a fitted probability model.

[Stages](../formal/closure/Stages.lean) proves concatenation, exact
disclosure and both concrete inverses for this public schedule.
`moved_ports` derives the four strings above. `moved_disclosure` proves
the two directions of the cut criterion for the staged pair and refutes
the criterion for the whole-support pair.
The presence body ends its stages after 1, 2 and 5 bytes. The signed
body ends them after 2, 5 and 10 bytes. These counts exclude headers.
The existing CL2 `Part` publications with headers already demonstrate
the three presence cuts at 77, 88 and 101 bytes. A full exact-disclosure
claim also requires checking the declaration and transport for early
fine information.

## Scope of the determination

A writer with the whole buffer can still owe several exact disclosures.
A streaming writer can only use the facts public at each commitment.
Both follow the same rule on the current frontier. Refragmenting a
transport changes neither the declarations nor the decisions. Changing
the release history can change both. A forced step may advance an
enclosure key without extending the serialized suffix. Any reuse of an
autoregressive prefix still requires the actual preceding bytes and
shared context to match.

The result is canonical relative to the public question order, disclosure
schedule and surviving digit labels. It establishes no global optimum over
other code trees. The [Lean 4.34.0 build](../cmux-assets/main/closure-atlas/laws/normal-forms.txt)
at `6685a7cb` on M6v8 checks the original 40 dependency entries and 41
additional ones. Run `sh formal/closure/build.sh` to reproduce the audit.
Only `propext`, `Classical.choice` and `Quot.sound` occur. The proofs
concern the mathematical reader and writer. They do not certify a native
implementation of the proposed changes.
