# Streaming a family of audiovisual programs

[Q17](metadata-access-SPEC.md#q17--a-streaming-audiovisual-and-debugger-demonstration) · [Q18](metadata-access-SPEC.md#q18--a-distribution-over-recurrent-programs) · [Tokenization and GPT analysis](metadata-streaming-tokenization.md) · [Reading map](metadata-access-AGENDA.md)

**Draw a program, run it once, then describe the same run from several
positions of observation.** A small recurrent program edits arithmetic
bytecode and writes to a debugger register. That register drives a moving
image and a synthesizer. The program also supplies sparse sound and image
details. It is deterministic once its rules and initial register history
are fixed. Draw new rules and histories across the training population.

The first demonstration should show the loaded instruction, the register
before and after the step, the bytes and IDs consumed so far, the sound
and the picture on one clock. Stop the input after the coarse part.
Execution continues through the released interval with a recognizable
sound and image. Resume with the fine part. Localized details change
without revising a single register, instruction or earlier token.

This is a proposed experiment with a [worked ten-tick message](#a-ten-tick-message).
The examples below are calculations. No new machine, recording, tokenizer
or training run is claimed.

For the shortest walkthrough, take [two programs of different depth](#two-depths-one-visible-prefix).
Their first four observed bytes agree. The next byte distinguishes
them. Compare the bytes of [the programs themselves](#a-program-is-itself-sparse-data),
then see why [earlier generated IDs stay fixed](metadata-streaming-tokenization.md#what-must-be-stable-under-generation).

## Implementation order

| Step | What to implement once | What becomes observable |
|---|---|---|
| 1 | [Sample bytecode and initial state](#a-distribution-over-machines) with independent choices of memory width, memory depth, processing width and processing depth. | A population of programs, several initial histories per program and held-out families. |
| 2 | [Drive the existing guest](#an-instruction-register-and-media-on-one-clock) and capture actual load, execution, write, audio and picture observations. | One reference run with integer times, code versions and named fields. |
| 3 | [Choose the receiver](#what-the-receiver-knows) and replay that run under several [arrival schedules](#three-releases-of-the-same-source). | Which observations have actually arrived and which are still owed. |
| 4 | [Lower the observations](#one-sparse-operation-for-both-passes) to the shared reader's questions. Implement rank and inverse rank on the live domains. | Real omissions in both metadata and values, exact reconstructions and playable cuts. |
| 5 | Give the questions a [canonical byte and ID spelling](metadata-streaming-tokenization.md#one-tree-two-spellings). | The same decoder can read transport bytes, accept generated IDs and resume a partially answered question. |
| 6 | Publish paired descriptions and [train the plain GPT](metadata-streaming-tokenization.md#the-first-gpt). | Comparable rates, useful prediction by field, and decoded continuations on unseen programs. |

The minimal path uses the integer guest and the two local Haar details.
A [direct spectral description](#when-only-the-media-arrive) of the
rendered buffers exercises the existing chirplet machinery on the same
source. Keep it as a separate measurement of the representation.

## A distribution over machines

Call the recurrent part the controller. Draw each parameter independently
and uniformly for a new program. These small sets are proposed starting
values. They give 108 shapes before drawing a single instruction.

| Symbol | Choices | Literal meaning |
|---|---|---|
| $W$ | 4, 8, 16 | Byte registers per recurrent state vector |
| $L$ | 2, 4, 8, 16 | State vectors retained in a delay line |
| $B$ | 4, 8, 16 | Instructions evaluated in parallel in each processing layer |
| $D$ | 1, 2, 4 | Successive processing layers per tick |

Draw the initial history $X_{1-L},\ldots,X_0$ as $WL$ independent
uniform bytes. A fixed public host interprets a new instruction table
$\theta$ for each program. Keep $\theta$ fixed across ticks. Draw
several histories for the same table as well as many different tables.
The random sampler is a corpus author. It has no role during execution.

At tick $t$, layer zero reads $X_t$. A layer with $M$ inputs has
$B$ ordered output slots. Thus $M=W$ for the first layer and $M=B$
thereafter. Slot $j$ reads ports $j\bmod M$ and $(j+s)\bmod M$, in that
order, with $1\le s<M$. For input bytes $u,v$ and signed bias $b$, each
slot computes one of the following expressions modulo 256.

| Operation | Value before reduction |
|---|---|
| Sum | $u+v+b$ |
| Difference | $u-v+b$ |
| Fold | $u+\min(v,256-v)+b$ |
| Threshold | $u+3\,\mathbf 1\{v\ge128\}+b$ |

Draw one default operation per layer uniformly and a default bias
uniformly from $(-3,-1,0,1,3)$. Default $s=1$. Independently at each
slot, change each of the three fields with probability $1/8$, uniformly
among the alternatives to its default. The default itself cannot be an
override. The layer's default declarations are visible instructions
when code is the observation. Bias zero can override bias three.

For the last layer's output $h$, define the byte vector $F_\theta(x)$ by

$$
F_\theta(x)_j=x_j+
\begin{cases}
h_{j\bmod B} & B\le W,\\
\sum_{k\bmod W=j} h_k & B>W
\end{cases}
\pmod {256}.
$$

Here $0\le j<W$ and the sum ranges over $0\le k<B$. Evaluate from a
snapshot, then commit the new vector in one operation.

$$
X_{t+1}=X_{t-L+1}+F_\theta(X_t)\pmod {256}.
$$

The layer instructions can execute in any order within their layer.
Their outputs have stable slot identities. The oldest vector is read
before its ring storage is reused. The feedback edge advances only after
the entire next vector is defined. A tick takes $DB$ layer evaluations
and $O(W+B)$ additional arithmetic. Two successive layer buffers suffice
besides the program and the $WL$ bytes of state.

### How much memory does this actually create?

From the new delay line and the rules, recover the discarded vector by
subtracting $F_\theta(X_t)$ from $X_{t+1}$. The new delay line still
contains $X_t$ because $L\ge2$. This is a bijection on $256^{WL}$
states for every instruction table, even a table whose layers discard
information. A uniform initial state therefore stays uniform. Every
run of $L$ consecutive full vectors is independent and uniform
conditional on the rules.

For an observer of full vectors who knows the program,

$$
\begin{aligned}
H(X_{t+1}\mid X_{t-L+2:t},\theta)&=8W,\\
H(X_{t+1}\mid X_{t-L+1:t},\theta)&=0.
\end{aligned}
$$

The oldest missing vector costs exactly $8W$ bits. Here a colon denotes
an inclusive interval. No older observations or additional state are
given to the first observer. This gives a control for the effective
history available to a predictor. If the entire initial history is in
the prompt and stepping is shared, all later vectors are forced.

The guarantee concerns full register snapshots. A projector onto a
sound, a visible register or a few moving pixels can forget whole
directions of the state. $DB$ measures executed instructions. A program
can also simplify algebraically or have a short orbit. Report observed
periods where detectable, changed outputs under paired changes to one
initial byte, and which lanes influence the delivered observations
over the chosen horizon. Keep the sampled population intact and
stratify the results. Treat the integers $W,L,B,D$ as declared
complexity, with effective predictability measured separately.

## An instruction, register and media on one clock

There are two machines in the example. The controller above is a new
finite program. The arithmetic guest below is a restricted instance of
the existing [closure-bytecode example](metadata-access-RECORD.md#bytecode-and-arrivals).
The host couples them. No unrestricted native process or debugger is
needed to make the distinctions observable.

### Reading a control word

Take the four bytes of $X_{t+1}$ at lanes $(4t+j)\bmod W$ for
$j=0,1,2,3$ in that order. This visits every lane over $W/4$ ticks,
including when the processing layer is narrower than the state.
Within each byte take the least significant bit first. Number the 32
bits from zero. Interpret any consecutive field with its first bit
least significant. These bits are taps on the running machine.
There is **no fresh random input at a tick**.

| Bits | Observation |
|---|---|
| 0–4 | Patch $P=1$ when the field is zero. |
| 5–9 | Presentation change $G=1$ when the field is zero. |
| 10–12, 13 | Register write $R$ is active when the three-bit field is zero. Bit 13 gives its sign. |
| 14–18 | Audio detail $A$ is active below 28 if $R$ is active, below 1 otherwise. |
| 19–23 | Visual detail $V$ is active below 28 if $A$ is active, below 1 otherwise. |
| 24–26, 30 | For active $A$ with active $R$, copy the register sign and flip it when bits 24–26 give zero. With no write use bit 30. |
| 27–29, 31 | For active $V$ with active $A$, copy the sound sign, invert for the current presentation bit $g=1$, and flip again when bits 27–29 give zero. With no sound detail use bit 31. |

Sign bit zero means $-1$, one means $+1$. An inactive detail contributes
zero. Use $g$ **after** this tick's toggle. These particular projections
make two interactions easy to calculate. The controller's recurrent
dynamics determine the actual time series. A code exposing the entire
control word can derive all five observations.

### A bytecode load and a debugger step

Start with guest register $x_0$ in $0,\ldots,15$, a root operation
`SUM` or `DIFF`, an operand $a$ in $0,\ldots,3$, and a bit $b$. Draw
these independently and uniformly for a new guest. The presentation
bit $g$ and oscillator phase $p$ initially equal zero. The program is
`op(ADD a, CONST b)` with ordered ports. Run one guest tick per call.

For `x=4, SUM, a=2, b=1` a complete initial `IN01` load is

```text
49 4e 30 31   04 00 00 00   01 00   13   04 02 00   0c 01 00
magic         x             ticks   SUM  ADD 2      CONST 1
```

1. If $P$ occurs, toggle $b$ at the right operand and advance the code
   version. A write of zero to byte 15, counting from zero, changes the
   running program when $b=1$. If $G$ occurs, toggle $g$. Both persist.
2. Execute the guest with the current $x_t$ and version. Record the
   instruction openings, both terminal values and the guest's reported
   return $y_t=(x_t+a)\pm b$. The root op fixes the sign.
3. The host applies the debugger write and publishes
   $x_{t+1}=(y_t+R)\bmod256$. When there is no write, use $R=0$.
   Preserve both the guest return and the subsequent host register.
   Even for negative guest returns the host uses the residue in $0..255$.
4. Render the interval using $x_{t+1},g,p$ and the two optional details.
   Hand $x_{t+1}$ to the next invocation as the seed. The opening
   program and every update are in the guest's checked arithmetic range.

The host must actually acquire the guest events to make this a debugger
demonstration. A reference calculation of $y_t$ alone cannot show what
was loaded. The existing C interpreter reports `O`, `T` and `S`. It
takes a complete byte array. Timed loads, versioning, feedback between
invocations, host writes and media are proposed additions. A host may
supply the current seed as an invocation operand. Exact image recovery
then rebuilds the seed field in the agreed header.

### A deterministic picture and sound

Choose a 50 Hz program clock. Tick $t$ produces samples $320t$ through
$320t+319$ at 16 kHz and a 64 by 32 single-channel picture at time
$t/50$. These are output rates. A release can contain many such
intervals. Let $x=x_{t+1}$.

* **Sound.** Set $\Delta=512+32(x\bmod16)+256g$. For local sample
  $i$ take $z=(p+i\Delta)\bmod65536$. The signed 16-bit baseline is
  $16384-|z-32768|$. In the 32-sample block starting at
  $32(x\bmod10)$ add $2048A$ to its first half and subtract $2048A$
  from its second half. Advance $p$ by $320\Delta$ modulo 65536.
* **Motion.** At integer pixel $0\le u<64$, $0\le v<32$ the baseline is
  $80+64\,\mathbf1\{(u-x)\bmod64<8\}+32\,\mathbf1\{(v+\lfloor x/2\rfloor)\bmod32<4\}+16g$.
  Choose the 8 by 8 tile with top left corner
  $(8(x\bmod8),8(\lfloor x/8\rfloor\bmod4))$. Add $16V$ to the upper
  half and subtract $16V$ from the lower half. Each pixel fits in one
  unsigned byte.

The two details are signed, zero-mean Haar contrasts on known supports.
Their locations move with the register. Once that register is known,
no time, sample address, tile address or coefficient scale needs to
accompany the sign. The coarse view sets both refinements aside.
Neither detail changes the phase, program state or any future support.
Both can be recovered exactly from the difference against the baseline
on their selected support. For instance the audio difference on the
first half minus the second, summed and divided by $32\cdot2048$, gives
$A$. Coincidental silence in the baseline never names a missing record.

A reader that wants only the code and register need never render these
buffers. An audio or image viewer can reconstruct at its own rate.
Reading a selected contribution from a sequential message can still
require parsing previous choices. Price an index or restart if random
access is promised.

## What the receiver knows

Fix one observation contract per document. Its identity is shared in
the examples. An on-wire choice among contracts needs a transmitted
identifier. The identity of a run, its sampler seed and the split label
belong in an offline catalog unless explicitly part of a prompt.

| Receiver | What to spell | What follows |
|---|---|---|
| Full replay | Guest header, controller shape, defaults and exceptions, initial delay line, horizon and any observed timing | All controller states, patches, guest steps, register values, audio and images. A second recording of them would be redundant. |
| Live guest and media, the first GPT task | Guest header, release sizes, changes $P,G,R$ and details $A,V$. Keep the controller and its initial history private to the source. | Active guest bytecode and ordered execution, the post-write register history, coarse and full media. Many controllers can have this observation. |
| Loading program only | Guest load and observed patches, or actual controller declarations as they become known | Which instructions are installed. Execution and future edits require more facts. |
| Register history only | Initial state, clock, selected next states or innovations against a shared predictor, and changes to which registers are watched | The observed states. Many different instruction sequences give the same transition. |
| Direct captured media | Declared sample geometry, quantized signal description, sparse support, metadata and value changes | Exact recovery of the finite description and synthesis at its declared fidelity. Unknown register operands cannot be assumed. |

The second row is the joint multimodal experiment. The first row is a
compression control. Randomizing the program increases variation across
documents. Conditional on the whole program, initialization, clock and
deterministic execution, the remaining output entropy is still zero.
A separate task may ask a GPT to **imitate execution** by predicting
that expanded output. It must charge those additional targets and
state that it is measuring computation.

### Two depths, one visible prefix

Here is a small calculation that crosses the recurrence depth. Take
$W=B=4$, $L=2$ and the example guest with $x_0=4$. All controller
instructions are sums with offset one and bias zero. Machine I has
one layer. Machine II has two. Write $[a]$ for four copies of byte $a$.

On these particular equal-lane inputs a sum layer doubles every lane,
so $F_{\rm I}([a])=[3a]$ and $F_{\rm II}([a])=[5a]$ modulo 256.
Choose the two starting histories to match the first two exposed words.

| Machine | Private $X_{-1}$ | Private $X_0$ | First $X_1$ | Second $X_2$ | Third $X_3$ |
|---|---|---|---|---|---|
| I | [253] | [1] | [0] | [1] | [3] |
| II | [251] | [1] | [0] | [1] | [5] |

For example $253+3=256$ and $251+5=256$ both wrap to zero. Then
$X_2=X_0+F([0])=[1]$. At the third step the older term is zero.
The difference comes entirely from the program applied to the same
newest vector.

| Tick and machine | Patch | Presentation toggle | Write | Audio | Visual | Post-write guest register |
|---|---:|---:|---:|---:|---:|---:|
| 0, both | 1 | 1 | −1 | +1 | +1 | 5 |
| 1, both | 0 | 0 | −1 | −1 | −1 | 6 |
| 2, I | 0 | 0 | −1 | −1 | −1 | 7 |
| 2, II | 0 | 0 | absent | absent | −1 | 8 |

At tick 2 the three-bit write field is zero for byte 3 and one for
byte 5. In a three-tick release the [coarse ranks](#one-sparse-operation-for-both-passes)
start `1 1 1 3` for both. The next domain has five answers. Machine I
takes rank 3 for the last negative write. Machine II takes rank 0 to
close. The next correct **target** differs while the legal set stays
identical. In a fair mixture of just these two matched examples, with
no recipe in the prompt, that choice costs one bit. Exposing the
depth settles it in this two-example mixture. The full population
requires more information about the rules.

Using the [digit and byte conventions](metadata-streaming-tokenization.md#one-tree-two-spellings)
below, the two complete **observation messages** in hex are

```text
                header  ticks  coarse    detail    end
Machine I           45     03  11 13 60  22 12 50   00
Machine II          45     03  11 13 00  22 12 c0   00
```

Right after `45 03 11 13` the two readers have processed the same
four coarse changes. The permitted IDs are 512 through 516. The
correct continuations start with 515 and 512 respectively. The
following detail ranks are `2 2 1 1 1 1` and `2 2 1 1 3`. The last
3 skips the audio site and specifies the visual sign at once.

These histories are chosen for exposition. To obtain matched pairs
at scale, sample a common length-$L$ block of independent uniform
vectors for two programs of equal $W,L$. Apply each program's inverse
to obtain its own initial history. Each history has the correct
marginal law. The first $L$ words coincide exactly and the next can
diverge. Group the pair on one side of any data split. Report how
often the difference survives the observation projection.

### A program is itself sparse data

For the full controller, encode the shape by zero-based mixed-radix
rank in the ordered table of $W,L,B,D$ choices, with $D$ fastest.
Each layer has a default op and bias, with ranks in 4 and 5 in the
orders given above. Visit only changed fields in slot order, breaking
ties by operation, second-port offset and bias. Relative to the defaults
these fields have 3, $M-2$ and 4 alternatives. The
[common operation](#one-sparse-operation-for-both-passes) below describes
them with $B(M+5)$ possible single changes at the start of that layer.
An altered port is metadata. An altered bias is a value. An unchanged
field has neither a record nor a default-valued target. The initial
uniform delay line really does cost $8WL$ bits under this source law.
A generation seed standing in for those bytes would change the law
and must be counted.

For a simple complete recipe, take the aligned guest header followed
by the seven-bit shape. Write each layer's declarations and exceptions,
aligning after each layer. There is no alignment between shape and
first layer. Follow with the initial vectors oldest first in lane order,
then release sizes and end. For changed fields rank the alternatives
in their original order with the inherited choice removed. Rank offsets
in increasing order. Use setup IDs for the
shape, declarations and initial bytes and coarse IDs for the sparse
layer choices. Use the short-gap split for these changes.

This variant needs no tick bodies. For a run whose release boundaries are
unobserved, a duration alone is enough. The op and bias declarations are
part of the **loaded code**. Changing the defaults and compensating in
every cell can preserve execution while changing that code. The inverse
recovers the declarations. It never has to find a shortest program with
the same output.

With this contract the two previously matched programs have the
following complete **recipe messages**. The bars are explanatory.

```text
I    45 | 00 20 00       | fd fd fd fd 01 01 01 01 | 03 00
II   45 | 02 20 00 10 00 | fb fb fb fb 01 01 01 01 | 03 00
```

The shapes have ranks 0 and 1. Every layer contributes two bits `00`
for sum, three bits `010` for bias zero, and six bits `000000` for no
changes in a domain of 37 alternatives. Six alignment bits complete
the first layer after the shape. Five complete the second layer when
present. The two recipes are 14 and 16 bytes. The observed messages
were nine bytes each. At three ticks the recipes carry additional
information. At a longer duration their program and delay-line costs
can be amortized. Both observations and byte totals should be shown.

### When the loader really is live

For a sequential guest load the decoder can commit the seed, then the
root and then each complete operand as known. The fixed example's magic,
tick count, child roles and high operand bytes are entailed. Wait on an
incomplete instruction, preserving its fragment if that is part of the
observation. If a load or patch must be independently visible before
the next tick, give it its own publication boundary. The compact
two-pass format below promises publication at the release deadline.

A canonical sequence of paths forgets the physical order of an explicit
PC table. To reproduce that table use the existing layout residual.
To preserve **chronological** arbitrary load fragments, give their
records a time, version, offset, length and actual bytes wherever these
cannot be inferred. Apply completed writes in event order. A later
write to the same address needs its version. A missing page is pending.
An identical store can disappear when only memory contents matter.
A trace of store instructions must retain it. A gap in debugger coverage
requires an explicit observation of loss or a new snapshot if it could
be confused with an unchanged register.

A strict sender cannot keep an unreported out-of-order fragment after
its raw buffer expires. Emit the partial load and placement as accepted
facts, or make the retained fragment an explicit part of the resource
contract. The deterministic path order for completed trees cannot
by itself meet every live archival deadline.

For a register-only variant one possible predictor is $x_t$ at the first
step and $(2x_t-x_{t-1})\bmod256$ thereafter. Emit nonzero differences
modulo 256 using 255 alternatives. This skips a constant velocity run
with no access to the guest program. When the observer wants just the
next state, wraparound is unambiguous. The value written in a particular
instruction or the sequence of intermediate writes is a richer request.
For a full controller register dump the same rule may perform poorly.
The independent-uniform-vector calculation gives an explicit reason.

## Three releases of the same source

Use the [previous ragged partitions](metadata-streaming-and-bytecode.md#one-sequence-two-partitions)
as a matched example. The unit here is one **machine tick**, whereas
the earlier note partitioned instruction definitions. A tick can have
no exceptional fields, several of them, and different amounts of program
work. Release length is independent of any hidden detail in this design.

| Availability | Releases for one 265-tick replay | What can be committed together |
|---|---|---|
| Ahead of time | All 265 ticks in one buffer | A register and coarse AV pass over all 5.3 seconds before the first fine detail |
| Low streaming | 111, 66 and 88 ticks, from the 63–128 range | Each supplied span can be fitted and refined before the next arrives |
| High streaming | 53 releases beginning 7, 6, 7, 3, 5, from the 3–7 range | Only the current 60–140 ms of newly available material and facts recoverable from previous codes |

For corpus generation draw fresh ragged lengths and vary the final
horizon too. Declare how the last release is shortened or choose the
horizon at a release boundary. A prearranged ten-tick example below
uses 7 and 3. No length or partition is a property of the grammar.

Keep three interfaces separate. The simulator owns private state and
produces the reference capture. The encoder sees only its admitted
prefix and the new release. The receiver sees only the shared contract
and the incoming representation. A retained state is legitimate when
it can be recovered from the prefix. The simulator's future word,
unreleased audio, full-run normalization and future code edits cannot
enter a live encoder. For strict online capture, release a view to
the encoder only when its actual fields have arrived. A missing input
at a deadline needs a pending obligation or a recorded absence with
a defined meaning.

Each release begins by announcing its actual length. Then publish the
coarse pass, then the detail pass. The source can already have both
in memory. The publication order controls what the reader learns.
A cut in the live log preserves completed older details plus the current
coarse view. A cut in the all-at-once message can retain only the
coarse view of the entire run. These are different promises. Transport
fragmentation of either fixed message changes no promise.

### What physically crosses the capture boundary?

In the guest-and-media experiment give the writer the actual guest
bytes, patch and presentation records, guest returns, sampled host
registers, PCM and luminance. Withhold the controller instructions,
the initial delay line and all the 32-bit control words. The following
is the writer's route to the five observations.

1. Parse the guest once. Compare the timed right-operand bytes and
   presentation bit with the last installed values to obtain $P,G$.
   Use the current code version for the corresponding step.
2. Subtract the observed return $y_t$ from the new host register modulo
   256. Residues 255, 0 and 1 give $-1,0,+1$. A different residual
   is outside this particular family. Preserve it in a wider register
   contract if the source permits it.
3. Advance the baseline renderer from its recovered phase and guest
   state. Subtract that baseline from the observed buffers. Restrict
   to the two named contrasts to recover $A,V$. The visual signed sum
   is divided by $64\cdot16$. For exact capture, any remaining
   difference outside those contrasts needs its own description or
   a different source contract.
4. During acquisition retain only the two ordered lists of changes
   for this release and the state needed to advance. At the release
   deadline the count $m$ is known. Select ranks from the two lists,
   publish each pass and release the buffers. The reader can replay
   the compact coarse list from the release's starting state to locate
   a later detail. No per-pixel or per-sample address history is
   required.

With $k$ exceptions and the fixed periodic site layout, the rank work
is linear in $k$ plus emitted digits and boundaries. Acquiring and
checking raw media is separate work. A source exposing the changed
coefficients directly can avoid the full capture scan. Report these
as different input costs. Retain the run and rendered reference as
evaluation artifacts outside the live encoder.

## One sparse operation for both passes

At the start of a pass the receiver knows the ordered sites and the
number $w_j$ of nondefault alternatives at each site. The alternative
itself can both select an address and convey its entire value. From
the first unsettled site $i$ the next question has

$$
d=1+\sum_{j\ge i}w_j
$$

answers. Rank zero closes the remainder with the inherited actions.
Rank $1+\sum_{i\le k<j}w_k+a$ skips the unchanged sites up to $j$ and
applies its alternative $0\le a<w_j$. Continue **after the whole site**.
If the remaining weight is zero, close immediately with no occurrence.
There is no trailing gap, empty override, optional extra seal or explicit
choice to keep a single default. Padding never supplies an answer.

For a fixed release of $m$ ticks both passes happen to start with
$4m$ nondefault alternatives. The following table gives their one-based
absolute numbers for local tick $i$.

| Pass | $4i+1$ | $4i+2$ | $4i+3$ | $4i+4$ |
|---|---|---|---|---|
| Coarse | Toggle $b$ | Toggle $g$ | $R=-1$ | $R=+1$ |
| Detail | $A=-1$ | $A=+1$ | $V=-1$ | $V=+1$ |

In the coarse pass the two signs are alternatives of one register site.
In the detail pass the first two and last two columns are pairs of
alternatives. Let $u$ be the number of alternatives already covered.
A new nonzero rank $r$ names absolute number $u+r$. Advance $u$ to the
**last** alternative of its site. The current $d$ is $4m-u+1$.
Division and a two-row table suffice for placement. The same arithmetic
with the layer field widths encodes the controller overrides.
A large sparse forest can use prefix weights on occupied segments.

A fixed observed history has exactly one increasing list of changed
sites. At every step either its first change forces a unique nonzero
rank or there are no changes and the zero rank is forced by the source.
Conversely every positive rank fixes a site and its change, leaves
a strictly smaller suffix, and excludes every alternate spelling of
earlier defaults. Induction gives the inverse. Changes of the inherited
value at later ticks are computed from the changes already chosen.

Closing a region means that the omitted actions follow from its rule.
The rule can require real computation. With constant $b$ and no register
writes the register advances by $a\pm b$ per tick. A reader asking only
for the endpoint can jump $n$ ticks by adding $n(a\pm b)$ modulo 256.
It need never build a register mask. At fixed $g$ the oscillator can sum
increments over the short cycle of $x\bmod16$. Rendering every requested sample
still costs work proportional to the output.

## A ten-tick message

Use the guest above, with the controller hidden. This is one hand-chosen
**observation** for inspecting the format. It is realizable in the
family. Choose $L=16$. Every specified sequence of ten control words has
a completion to sixteen full state vectors. Invert sixteen updates to
obtain an initial history. Corpus sampling uses fresh histories.

Tick numbers below count from the start of the run. A dot means the
inherited action at a settled site. The viewer holds unresolved sites
separately until an answer determines them.

| Tick | Code or presentation edit | Guest return | Debugger write | Next register | $A$ | $V$ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | · | 7 | · | 7 | · | · |
| 1 | · | 10 | +1 | 11 | +1 | +1 |
| 2 | · | 14 | · | 14 | · | · |
| 3 | $b:1\to0$ | 16 | · | 16 | · | · |
| 4 | $g:0\to1$ | 18 | · | 18 | · | · |
| 5 | · | 20 | · | 20 | · | · |
| 6 | · | 22 | −1 | 21 | −1 | +1 |
| 7 | · | 23 | · | 23 | · | · |
| 8 | · | 25 | · | 25 | · | · |
| 9 | · | 27 | · | 27 | · | · |

The [byte and token rules](metadata-streaming-tokenization.md#one-tree-two-spellings)
use most significant bit first for ranks. The guest fields give
`0100 0 10 1` or `45` in hexadecimal. The small domains in this example
take one ID per answer. A vertical bar is an annotation.

| Release and pass | Successive domain sizes $d$ | Ranks | Bits before alignment | Bytes in hex |
|---|---|---|---|---|
| 7 coarse | 29, 21, 16, 11 | 8, 5, 5, 9 | `01000 00101 0101 1001` | `41 56 40` |
| 7 detail | 29, 23, 21, 3 | 6, 2, 17, 2 | `00110 00010 10001 10` | `30 a3 00` |
| 3 coarse | 13 | 0 | `0000` | `00` |
| 3 detail | 13 | 0 | `0000` | `00` |

The first coarse rank 8 selects $R_1=+1$. The next rank 5 advances to
13, the patch at tick 3. Another 5 advances to 18, the presentation
change at tick 4. Rank 9 lands on 27, the negative write on tick 6.
Both signs of this site are now exhausted, so $u=28$. The coarse pass
finishes with no seal. In the detail pass the first rank 6 selects
$A_1=+1$. The third rank 17 lands at 25, selecting $A_6=-1$. Advancing
over both audio signs leaves only the two visual alternatives and
the closing option. The last rank 2 supplies $V_6=+1$.

```text
Bytes     45 | 07 | 41 56 40 | 30 a3 00 | 03 | 00 | 00 | 00
IDs   1024 260 256 258 257 | 7 | 520 517 517 521 | 774 770 785 770 | 3 | 512 | 768 | 0
```

The last three identical bytes have different effects. The first closes
an empty set of patches and writes, advancing the register from 21 to
27. The second confirms the coarse media for those three ticks. The
third ends the episode. None is a numerical zero standing in for a
missing coefficient.

| Received whole bytes | Last published view |
|---:|---|
| 1 | The guest's installed code and initial register |
| 2 | Seven ticks have been announced |
| 3 or 4 | No complete coarse pass yet. A parser may also have completed individual answers and a partial digit. |
| 5 | Register and coarse audiovisual replay through tick 6. Fine information is pending. |
| 8 | Both signed details at ticks 1 and 6 have been applied. |
| 9 | Three more ticks have been announced. |
| 10 | State through tick 9 with the later details pending |
| 11 | Complete observations through tick 9, with continuation still possible |
| 12 | The sender has ended the episode. |

A byte reader must distinguish what the raw bits reveal from the last
view published to a viewer. For example the first byte of a pass may
reveal an entire decision and part of another. The phase boundary is
a cut a sender can actually produce without any bits of the next pass.

### The same observations already buffered

If all ten ticks are available together, the first pass has 41 alternatives.
The last changed site of each pass is now followed by three quiet ticks.
Both passes need a closing choice.

```text
Coarse d    41 33 28 23 13         ranks   8 5  5 9 0
Detail d    41 35 33 15 13         ranks   6 2 17 2 0

Bytes     45 | 0a | 20 52 a4 00 | 18 24 48 00 | 00
IDs   1024 260 256 258 257 | 10 | 520 517 517 521 512 | 774 770 785 770 768 | 0
```

After byte 6 the entire coarse show plays, including the last three
ticks. Cutting the first message after its coarse pass gave only seven.
The final observed events, guest history and AV samples coincide.
This equality was designed into the source and the exact event
projection. It makes no demand on independently fitted lossy windows.

## When only the media arrive

For this arm, capture the actual output buffers and remove the program
and registers from the receiver's context. Keep the same episode
identity and true sample times. The direct description must pay for
everything the guest once supplied. The earlier moving Haar support
is no longer implied. One concrete path uses the existing finite FSQ8
[analysis and synthesis](../src/data/header.py#L64).

1. At the deadline close the current available support. Use direct
   evaluation with $T=1$, one channel, and extents $(320m)$ for mono
   or $(m,32,64)$ for the moving luminance field. Keep sample rate,
   origin, boundary law, units and ordering recoverable. A single
   still uses its own declared $T=0$ presentation.
2. Fit once on this material. Freeze the ordered finite atom records
   before issuing a refinement. Use an agreed chart and ordered slot
   budget for that scope, or send their actual changes. A normalization
   or atom order fitted using the whole run is available only in the
   ahead-of-time arm. If a promise excludes any fine dependence in the
   coarse order, use public slot order or order by coarse facts alone.
3. Use the header's scalar field order and the exact discrete codes.
   For rank $R$ and channel count $C$, one atom has $F=3R+R^2+2C$
   fields, here 6 and 20. With $K$ occupied ordered slots, map the
   $KF$ digits to the same sparse questions. A simple progressive
   spelling first sends changes from known high nibbles, then changes
   from the declared low-nibble defaults. Each site has 15 nondefault
   choices per pass. A high nibble matching its default does not
   prohibit a later low-nibble change. Do not disclose a fine support
   bitmap in the coarse header.
4. If even atom occupancy is optional, supply the next occupied slot
   or a seal. A missing atom has no parameter questions. A present
   atom whose parameters all equal the inherited template still needs
   placement if that fact is observable. A requested subset of details
   keeps its enclosing dependencies and original slot names.
5. Compare the recovered **ordered codes** and chart bit for bit. Then
   compare the synthesized signal to the captured samples separately.
   Re-fitting a synthesis is outside the inverse. For a common exact
   description also compare one unsplit 8-bit digit per field against
   the sparse high and low passes.

The [September scalar grammar](../src/data/chirplet_token_grammar.py#L33)
has $26+4R+8F$ header bytes before parameter digits, excluding BOS and
EOS. That is 78 for mono and 198 for single-channel motion. Use that
header once when fields are fixed. A subsequent window can inherit the
fixed fields, derive extents from the announced length, and signal
changes of chart or other fields only where needed. A proposed public
template must be shared exactly. A per-window physical gain buried in
floating-point chart bounds is still metadata. Validate chart
alternatives through the source's finite domains before synthesis.

Splitting a dense sequence of digits can increase rate. The [earlier
support and beam analysis](metadata-beams-and-engram.md#two-closures-precede-emission)
explains why exact global chirplet influence also need not respect a
rectangular crop. This direct-media arm tests whether defaults, omitted
sites and useful conditional structure exist in the actual descriptions.
The constructed guest example demonstrates the mechanism under known
conditions.

## Who owns the work

| Boundary | Reuse | Explicit addition |
|---|---|---|
| `Documents/closure-bytecode` | `IN01` and `EX01` definitions, typed opening queue, layout residual, checked guest, interpreter traces | Recurrent controller instructions, ring state, a live load and step interface, host register writes, deterministic renderer and capture |
| `attn_demo` | [Shared coefficient header](../src/data/header.py#L64), existing charts, finite digits, geometry and source-authored identities | One public description of available fields, domains, defaults and publications, one rank interpreter with byte and ID observers, lowering of the host capture and the direct signal description |
| Corpus publication | [Existing publisher](../tools/publish_chirplet_gpt_corpus.py#L26) and its byte and ID artifacts | Episode and program grouping, release times, observation contract, exact cuts, measured units and an independent replay receipt |
| `dff_sparsify` | Existing shared causal LM and ragged document isolation | Grammar-owned vocabulary and positions, role accounting, prefix-based continuation and paired reporting |

These are boundaries for a proposed first implementation. Keep numeric
signal operations behind the existing header. A single question
interpreter consumes the different declared domains. Every model
receives a sequence of ordinary IDs. There is no requirement to infer
the medium from shape or add a separate network per medium. The
production eight-location SiT patch is independent of this experiment.

The [evidence ledger](metadata-access-RECORD.md#recurrent-programs-and-live-observations)
identifies what already exists. The [tokenization note](metadata-streaming-tokenization.md)
gives the remaining inverse, capacity and evaluation arguments.
