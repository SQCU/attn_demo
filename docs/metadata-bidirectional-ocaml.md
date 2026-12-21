# One bidirectional description in OCaml pseudocode

[Question Q15](metadata-access-SPEC.md#q15--a-bidirectional-reader-and-writer) · [The two beams](metadata-beams-and-engram.md#two-overlapping-requests-through-the-same-vocabulary) · [Research map](metadata-access-AGENDA.md)

Write the dependencies **once**. A question names a fact and its current
legal answers. Writing looks up that fact and sends its rank. Reading
receives the rank. **Both continue with the answer at that rank.**
The continuation can use the answer to decide which questions exist.

Read the [beam grammar](#the-two-byte-beam) first for the format, the
[interpreter](#one-interpreter) for execution, or the [nested example](#one-metadata-choice-changes-the-value-domain)
for the effect of metadata on a value.

This is a paper description. The [SML specification](literal-metadata-coefficient-sequence.sml#L69)
still owns the coefficient address and selection laws. Here a path is a
root and a persistent sequence of original edge digits. The small examples
print each digit as an integer. A general stage carries a mixed-radix
tuple. All ordinals below are nonnegative mathematical integers of
sufficient width.

## A question determines its answer type

```ocaml
type field = Amplitude | Immediate | Coordinate of int | Property of int
type op = Sum | Diff | Add | Mul | Const

type _ slot =
  | Child : path -> int slot
  | Pair  : path -> (int * int) slot
  | Cell  : path * field -> int slot
  | Next  : path * int -> int option slot
  | Op    : path -> op slot

type 'x domain = {
  n    : int;
  rank : 'x -> int option;
  at   : int -> 'x;
}

type 'a program =
  | Return of 'a
  | Ask : 'x slot * 'x domain * ('x -> 'a program) -> 'a program
  | Cut of view * (unit -> 'a program)
  | Reject of error
```

`path`, `view` and `error` are abstract. A view records committed facts
and outstanding obligations against the shared baseline. The slot
constructors name operations on that public structure. No image, audio,
motion or bytecode selector appears in the reader.

A domain is a pair of inverse operations on the legal answers. For
$0\le i<n$, `rank (at i) = Some i`. Conversely, `rank x = Some i`
implies $0\le i<n$ and `at i = x`. Everything else ranks to `None`.
An interval needs only its bounds. A sparse domain may use rank and
select on occupied segments. Small domains such as the six pairs or
the arithmetic opcodes can use a literal enumeration.

```ocaml
let interval lo hi =
  { n = max 0 (hi - lo + 1);
    rank = (fun x -> if lo <= x && x <= hi then Some (x-lo) else None);
    at = (fun i -> lo + i) }

let given d x =
  match d.rank x with
  | None   -> { d with n = 0; rank = (fun _ -> None) }
  | Some _ -> { n = 1; at = (fun _ -> x);
                rank = (fun y -> if y = x then Some 0 else None) }

let enum a =                             (* distinct finite alternatives *)
  { n = Array.length a;
    rank = (fun x -> Array.find_index ((=) x) a);
    at = (fun i -> a.(i)) }
```

`given` restricts a legal domain using a fact both parties already know.
It cannot use private evidence. Equality here is equality of finite
answers. `at` is invoked only at an in-range rank.

| Situation | Action |
|---|---|
| No question in this scope | Never construct the `Ask` or visit its descendants. |
| A required question has no legal answer | Reject the inconsistent description. |
| Exactly one answer | Take it immediately, with no bits or token. |
| Several answers | Transfer one rank, even if the selected answer is numerical zero. |
| Answer or bits have yet to arrive | Suspend at the same question. |

## Writing the dependencies once

```ocaml
let rec bind : type a b. a program -> (a -> b program) -> b program =
  fun p f ->
    match p with
    | Return x      -> f x
    | Reject e      -> Reject e
    | Ask (q,d,k)   -> Ask (q,d,fun x  -> bind (k x) f)
    | Cut (v,k)     -> Cut (v,  fun () -> bind (k ()) f)

let ( let* ) = bind
let ask q d = Ask (q,d,fun x -> Return x)
let cut v   = Cut (v,fun () -> Return ())
```

`let* x = ask q d in rest` means that `rest` is a continuation
expecting the type of answer to `q`. The body is built along the chosen
branch. A child that never opens consumes no placeholder and creates
no subtree of questions. In a compact representation, the captured
environment needs only the live scope, cursor and shared operands.

## Where direction matters

Use a persistent bit cursor or an output sink with a partial byte.
`lookup facts q` is a typed query against the available source, returning
a semantic answer. The question determines its result type. The index
of `io` says what extra input a step is allowed to consult. Reading
takes `unit`. Writing takes the current facts **as an argument**.
The saved writer contains only its output cursor and the shared program.

```ocaml
type _ io =
  | Read  : cursor -> unit io
  | Write : sink   -> facts io

type 'a attempt = Ready of 'a | Wait of need | Bad of error

(* lookup : facts -> 'x slot -> 'x attempt
   take   : int -> cursor -> (int * cursor) attempt
   put    : int -> int -> sink -> sink *)

let transfer : type s x. s -> s io -> x slot -> x domain -> (int * s io) attempt =
  fun input io q d ->
    let w = bit_length (d.n - 1) in        (* here d.n >= 2 *)
    match io with
    | Read src ->
        (match take w src with
         | Ready (i,rest) -> Ready (i, Read rest)
         | Wait need      -> Wait need
         | Bad e          -> Bad e)
    | Write dst ->
        (match lookup input q with
         | Wait need -> Wait need
         | Bad e     -> Bad e
         | Ready x   ->
             match d.rank x with
             | None   -> Bad Illegal_answer
             | Some i -> Ready (i, Write (put w i dst)))

let align_zero : type s. s io -> s io attempt =
  fun io ->
    let pad = (8 - bit_offset io mod 8) mod 8 in
    if pad = 0 then Ready io
    else match io with
    | Write dst -> Ready (Write (put pad 0 dst))
    | Read src ->
        match take pad src with
        | Ready (0,rest) -> Ready (Read rest)
        | Ready _        -> Bad Nonzero_padding
        | Wait need      -> Wait need
        | Bad e          -> Bad e
```

This spelling uses $\lceil\log_2 n\rceil$ bits, most significant first.
A non-power-of-two domain has unused words. The common interpreter
rejects them. `take` is atomic from the caller's perspective. On `Wait`
keep the original cursor, including any fragment. `put` appends exactly
the requested bits. `bit_offset` counts bits consumed or produced from
the aligned origin, even across chunks. `align_zero` reaches the next
byte boundary and checks every padding bit on input. Alignment is
framing, so it never supplies a semantic answer.

## One interpreter

```ocaml
type occurrence = Chosen : 'x slot * 'x * int -> occurrence
type ('s,'a) state = 's io * 'a program

type ('s,'a) step =
  | Choice  of occurrence * ('s,'a) state
  | Publish of view * ('s,'a) state
  | Await   of need * ('s,'a) state
  | Done    of 'a * 's io
  | Invalid of error

let rec advance : type s a. s -> (s,a) state -> (s,a) step =
  fun input ((io,p) as state) ->
  match p with
  | Reject e -> Invalid e
  | Ask (q,d,k) ->
      if d.n = 0 then Invalid Contradiction
      else if d.n = 1 then advance input (io, k (d.at 0))
      else
        (match transfer input io q d with
         | Wait need -> Await (need,state)
         | Bad e -> Invalid e
         | Ready (i,_) when i < 0 || i >= d.n -> Invalid Unused_rank
         | Ready (i,io') ->
             let x = d.at i in
             Choice (Chosen (q,x,i), (io', k x)))
  | Cut (v,k) ->
      (match align_zero io with
       | Ready io' -> Publish (v, (io', k ()))
       | Wait need -> Await (need,state)
       | Bad e -> Invalid e)
  | Return x ->
      (match align_zero io with
       | Ready io' -> Done (x,io')
       | Wait need -> Await (need,state)
       | Bad e -> Invalid e)

let reader grammar src = (Read src, grammar)
let writer grammar dst = (Write dst, grammar)
```

Use `advance () read_state` or `advance current_facts write_state`.
The caller advances the returned state after each `Choice` or `Publish`.
A choice exposes a typed occurrence to an optional tokenizer. A publication
makes a completed view available. Bytes can disclose facts before the
next publication. Keep the previous published view if later input stops
mid-field. `Done` returns the unconsumed suffix to the enclosing grammar.
A standalone object can require an empty suffix. End of input at `Await`
means an incomplete object, never an implicit negative or a successful seal.

On resumption, append input to the saved cursor or supply the newly
available facts to the saved writer. Keep the continuation, output
fragment and inherited bindings. Construct the grammar solely from
public context. Its closures must not capture a source object through
another name. The continuation receives `d.at i` in both directions,
so the writer cannot pass a private source reference through an answer.
There is no replay of a completed transfer. A cut with an empty payload needs no bytes.
The cut is identifiable because both parties run this same program.

## The two-byte beam

The [earlier example](metadata-beams-and-engram.md#one-beam-down-to-the-bits)
has two distinct tips, siblings at depth three. Use `child p i` to extend
a path by its original digit. `enum` ranks distinct entries by zero-based
array index. `shared ctx q` returns `Some x` only when the public
context already settles the answer. In particular, a private target
never narrows the reader's domain.

```ocaml
let choose ctx q d =
  match shared ctx q with
  | None   -> ask q d
  | Some x -> ask q (given d x)

let quarters = interval 0 3
let pairs = enum [| (0,1); (0,2); (0,3); (1,2); (1,3); (2,3) |]

let beam ctx field =
  let* a = choose ctx (Child root) quarters in
  let u = child root a in
  let* b = choose ctx (Child u) quarters in
  let p = child u b in
  let* (i,j) = choose ctx (Pair p) pairs in
  let left = child p i and right = child p j in
  let* () = cut (Pending (left,right)) in
  let refine path =
    let base = 16 * high_nibble ctx path field in
    choose ctx (Cell (path,field)) (interval base (base+15))
  in
  let* x = refine left in
  let* y = refine right in
  Return (Bindings (field, [(left,x); (right,y)]))
```

`Pending` and `Bindings` construct views over the baseline. The same
`beam ctx Amplitude` describes the field in a selected image cell,
time–frequency cell or motion slice. Only the enclosing coordinate
schedule and interpretation change. In the worked case each inherited
high nibble is `A`. `Cell` asks for a **full value**. Its local rank is
the low nibble. No separate procedure splices low digits into values.

### Where the writer gets its answers

For a complete target, the writer can be given a sparse map containing
just `210 ↦ 163` and `213 ↦ 173`. Here are the observations used by
`lookup`. These patterns specialize its typed cases to the example.

```ocaml
Child p     -> unique_key (occupied_children facts p)
Pair p      -> two_sorted_keys (occupied_children facts p)
Cell (p,f)  -> value_at facts p f
```

`occupied_children` projects the keys onto their next digit under
`p`. A prefix index can implement it without iterating over absent
coordinates. The shape of a complete target must match the grammar.
In this example validate two distinct depth-three keys with a common
parent, the declared field, the inherited high digits and any shared
request. Extra private bindings and contradictions with forced answers
are errors. Checking this precondition matters because a singleton
question never consults the writer. One may instead project a larger
source onto the requested view first. State which object is being encoded.

On a partial target, answer only when all admissible completions agree.
A first known tip fixes the first two digits under this sibling contract.
It may leave the other child and even the first tip's position in sorted
order undecided. Then `Pair` waits. An empty partial map proves nothing
about absence. No operation scans the other 80 nodes of the complete
four-way tree.

### Walk both directions

| Question | Writer's fact | Rank | Bits | Reader's answer |
|---|---:|---:|---|---|
| Child of root | 2 | 2 | `10` | Open `2` |
| Child of `2` | 1 | 1 | `01` | Open `21` |
| Pair at `21` | $(0,3)$ | 2 | `010` | Open `210` and `213` |
| Publish | Both ports pending | — | `0` | Check padding and publish |
| Cell at `210` | 163 | 3 | `0011` | $160+3=163$ |
| Cell at `213` | 173 | 13 | `1101` | $160+13=173$ |

The two bytes are `10010100 00111101`, or `94 3d`. After `94` the
reader publishes exactly the two obligations. Advancing without more
bytes returns `Await` at `Cell 210`. Feeding `3d` completes the object.
Replacing the tips by `211 ↦ 167` and `213 ↦ 173` gives pair rank 4 and
the bytes `98 7d`. With a shared exact route, the first three questions
are singletons, the route cut is already aligned, and the two respective
messages reduce to `3d` and `7d`.

`94 30` is a complete first beam whose second value is 160. That last
zero rank had sixteen alternatives. `95` has a nonzero pad bit.
`9c` attempts pair rank 6. These latter two prefixes fail before
publication. A cut has its own obligations even when the preceding
model symbol was legal.

## Sparse metadata and sparse values use the same loop

The sibling pair is a special shape. For arbitrary changes on an ordered
scope of length $N$, ask for the next changed coordinate or the end of
the scope. Keep `i` inclusive and `limit` exclusive. Use an actual
source rank/select operation to move from the local ordinal to a path.

```ocaml
let next_domain i limit =
  { n = 1 + limit - i;
    rank = (function
      | None -> Some 0
      | Some j when i <= j && j < limit -> Some (1 + j - i)
      | Some _ -> None);
    at = (fun r -> if r = 0 then None else Some (i + r - 1)) }

let changes ctx scope limit enter initial =
  let rec loop i acc =
    if i = limit then Return acc
    else
      let* next = choose ctx (Next (scope,i)) (next_domain i limit) in
      match next with
      | None -> Return acc
      | Some j ->
          let p = address_at scope j in
          let* acc' = enter p acc in
          loop (j+1) acc'
  in
  if limit < 0 then Reject Invalid_extent else loop 0 initial
```

`changes ctx scope limit enter initial` folds just the changed entries.
`enter` is a grammar fragment. An entry can change a binding, carry a
value or open another sparse scope. Here `fields` describes the
exceptions to an inherited environment for this record only.

```ocaml
let record ctx p acc =
  let fields = field_scope p in
  let* env =
    changes ctx fields (field_count p)
      (fun k env ->
         let* x = choose ctx (Cell (k, metadata_kind k))
                           (nondefault_values env k) in
         Return (bind_field env k x))
      (inherited ctx p)
  in
  let* x = choose ctx (Cell (p, payload_kind env)) (values env p) in
  Return (insert acc p env x)

let records ctx scope count =
  changes ctx scope count (record ctx) empty
```

In this example field identifiers have an agreed order. The public
choice of a metadata key determines the legal values for that key.
The resulting bindings determine how to interpret the payload. To
encode optional precision stages, let `enter` apply the same `changes`
to the stages of a live field. To preserve a connector with no payload,
use a structural entry whose body opens its children directly. A field
whose value is already determined cannot appear as an optional override
unless that occurrence has its own observable meaning.

`Next` has a useful type, `int option slot`. Its **answer** `None`
means the scope is sealed. By contrast `Wait` concerns the availability
of the answer. The public query `shared ctx (Next (p,i))` returns
`None` for an unknown choice and `Some None` for a known seal.
A writer can obtain a next key from a sorted exception iterator when
the intervening gap is known complete. Absence of a currently available
key alone cannot establish a seal.

For $k$ explicit changes this loop asks at most $k+1$ position questions,
regardless of $N$. At the end of the domain it asks no question.
A completely inherited scope needs no occurrence if its emptiness is
public. Otherwise even an empty list must distinguish its end. This
simple fixed-width rank spelling can cost up to
$(k+1)\lceil\log_2(N+1)\rceil$ position bits. It establishes the sparse
inverse. A different rank spelling can exploit a distribution of gaps.

### One metadata choice changes the value domain

Take six possible records, numbered 0 through 5. Only 1 and 4 have
payloads. Each record inherits a single binary field $h=0$. The only
possible override sets $h=1$. The payload domain is the interval
$[4h,4h+3]$. The target has value 0 at record 1 and value 6 at record
4. Here is the complete application of `records`.

| Question | Answer | Bits |
|---|---|---|
| Next record from 0 | 1, rank 2 of 7 alternatives | `010` |
| Next changed field of record 1 | End, keep $h=0$ | `0` |
| Value at record 1 | 0 in $[0,3]$ | `00` |
| Next record from 2 | 4, rank 3 of 5 alternatives | `011` |
| Next changed field of record 4 | Field 0 | `1` |
| New value of field 0 | Only 1 is legal | No occurrence |
| Value at record 4 | 6 in $[4,7]$ | `10` |
| Next record from 5 | End of scope | `0` |
| Final alignment | Three fixed padding bits | `000` |

The result is `01000001 11100000`, or `41 e0`. The first transmitted
zero value is a real answer. The four unselected records have no field
or value question. The second field's identity entails its new value.
The decoder applies it before interpreting `10` as 6. That is an
example where metadata changes the meaning of the next value and
one of the metadata occurrences disappears entirely.

After `41` alone, two of the three bits of the second position rank
have arrived. The reader retains those bits at the unfinished `Next`,
with no second record yet committed. Feeding `e0` continues that
question. This is a real difference between a byte boundary and a
completed choice.

### What a pause can retain

A reader waiting for the low digits after `94` already has their two
addresses. A writer that has only learned `210=A3` may have the opposite
problem. It can derive two child choices but cannot yet name the pair.
The continuation contains those digits. It does not contain the private
value `A3`.

Under the [strict streaming assumption](metadata-streaming-and-bytecode.md#encoder-state-and-decoder-state),
only earlier codes and the latest group survive. If `A3` will disappear,
the writer must encode it in time. For instance, use the same `changes`
grammar on an agreed release scope with one entry, publish that update,
and open a new scope for later refinements. In each update `None`
closes just that update. Arbitrary future siblings remain eligible.
A receiver must know the scope and spelling, either by agreement or
a distinct earlier choice. If the pair-first spelling is compulsory
and neither retention nor an earlier code is allowed, that schedule
cannot preserve the value.

Chunking the **same** spelling is different. The saved cursor or sink
can retain its incomplete codeword. If the transport permits only whole
bytes at a release deadline, end the release on an aligned cut. A saved
private source record is additional storage and cannot be smuggled into
the public continuation. No fixed number of events per release is assumed.

## A bytecode grammar with the same interpreter

Here is a finite arithmetic fragment of the [ordered guest language](metadata-streaming-and-bytecode.md#what-the-existing-bytes-settle).
The depth bound, seed and tick count are shared. Both ports of a fork
are present. The queue determines the next instruction address. An
opcode supplies both data and a change in future access.

```ocaml
let arithmetic ctx max_depth =
  let all    = enum [| Sum; Diff; Add; Mul; Const |] in
  let leaves = enum [| Add; Mul; Const |] in
  let rec walk current next_rev tree =
    match current, next_rev with
    | [], [] -> Return (Complete tree)
    | [], _ ->
        let pending = List.rev next_rev in
        let* () = cut (Open_depth (tree,pending)) in
        walk pending [] tree
    | p :: rest, _ ->
        let ops = if depth p = max_depth then leaves else all in
        let* op = choose ctx (Op p) ops in
        match op with
        | Sum | Diff ->
            let l = child p 0 and r = child p 1 in
            walk rest (r :: l :: next_rev) (fork tree p op)
        | Add | Mul | Const ->
            let* k = choose ctx (Cell (p,Immediate)) (interval (-32768) 32767) in
            walk rest next_rev (leaf tree p op k)
  in
  walk [root] [] empty_tree
```

`fork` and `leaf` extend the program at the named path. The writer
answers `Op p` and `Cell (p,Immediate)` from its actual instruction at
`p`. The reader inserts exactly those facts in its own tree. A program
whose structure is already known can supply singleton opcodes through
`shared`. Openings still install the correct children.

For the diamond at depth bound two, the structure is
`Diff (Sum (Add 3, Mul 2), Add 1)`. The signed immediate rank is
$k+32768$. At the final depth only three leaf operators are legal.

| Depth | Ordered ranks before alignment | Bytes | Published observation |
|---|---|---|---|
| 0 | 1 on three bits | `20` | Difference, L and R pending |
| 1 | 0 and 2 on three bits each, then 32769 on sixteen | `0a 00 04` | Left sum and right increment, LL and LR pending |
| 2 | 0 on two bits, 32771 on sixteen, 1 on two, 32770 on sixteen | `20 00 d8 00 20` | Full program |

This nine-byte body is a pencil-and-paper spelling for the restricted
fragment. It uses the common interpreter, with different questions
from the beam. It is **not** the existing `IN01` format. The intermediate
cuts preserve structural knowledge. Only the final tree determines
$(x+3+2x)-(x+1)=2x+2$ in this grammar. A summary-first contract can
use the [earlier affine inverse](metadata-streaming-and-bytecode.md#an-executable-transition-before-its-instructions)
to make a root transition executable sooner.

The beam grammar itself also applies to the [two known program
regions](metadata-beams-and-engram.md#the-same-two-bytes-in-four-readers).
Use `beam ctx Immediate` with the six licensed port choices grouped in
pairs. For the contract $(k+5)-k$, committing $k$ determines the other
constant. Apply that consequence without constructing another `Ask`.
The same `94 3d` then refines two internal values while preserving both
returns of 5.

## Tokenization consumes occurrences

A token observer can operate on `Choice` alone. Here is the [small
extension of the pilot vocabulary](metadata-beams-and-engram.md#two-overlapping-requests-through-the-same-vocabulary)
for the four-way beam. The pair label uses the **original** pair rank.
If a public constraint narrows the available pairs, its local wire rank
can change while its identity stays fixed.

```ocaml
let beam_id (Chosen (q,x,_wire_rank)) =
  match q with
  | Child _             -> 2050 + x
  | Pair _              -> 2054 + original_pair_rank x
  | Cell (_,Amplitude)  -> 6 * 256 + x
  | _                   -> outside_this_vocabulary ()
```

| Bytes | Fine IDs | Address symbols after projection |
|---|---|---|
| `94 3d` | 2052, 2051, 2056, 1699, 1709 | 372, 371, 376, 346, 346 |
| `98 7d` | 2052, 2051, 2058, 1703, 1709 | 372, 371, 378, 346, 346 |

In the shared-route case the first three IDs disappear. An inverse
tokenizer knows the next slot and domain from the grammar. For example,
it recovers $x$ from the amplitude ID by subtracting 1536, checks
membership in the current interval and obtains the wire rank. The
projected ID 346 has no unique inverse. It belongs only to the memory
address computation. Alignment bits produce no occurrences. No learned
predictor participates in the inverse.

An ordinary Engram can read the suffix of these projected IDs. An
[additional observer](metadata-engram-neighborhoods.md#the-change-to-the-ocaml-description)
can also read a binding captured when the grammar posed the question.
For example a forced override can affect the memory key even though
it produced no `Choice`. The annotation leaves the bits, fine tokens
and inverse below unchanged.

## Why one program is enough

Fix the public context, source projection and finite domains. Assume
that the grammar progresses through finitely many forced steps between
observable events, and that the writer supplies a compatible source.
At matching states the two executions have the same question, domain
and continuation.

* A singleton gives both executions the same `at 0` without a transfer.
* Otherwise the writer answers $x$, obtains rank $i$, and sends it.
  The reader obtains $i$. Both evaluate the same `k (d.at i)`. The
  inverse law gives `d.at i = x`.
* At a cut the writer adds canonical zero padding and the reader
  checks it. Both publish the same view and start the next field at
  the same byte boundary.
* A wait changes no committed answer. At return the results agree.

Thus reading a written description recovers the selected facts and
every published view. Rewriting a canonical message recovers its bytes
if the recovered description preserves all decisions needed by `lookup`.
A rendered picture alone or a register return can forget those choices.
The reverse law applies to the chosen description, before that further
projection.

For autoregressive generation [a finer suspension point](metadata-streaming-tokenization.md#the-small-change-to-the-shared-reader)
exposes one digit of a rank before the answer is known. The same
question can then take several causal model steps. The [prefix law](metadata-streaming-tokenization.md#what-must-be-stable-under-generation)
keeps each digit fixed across continuations.

The interpreter visits one branch per answered question. Its work
includes domain construction, source lookup, forced deductions and
frontier maintenance. Their costs depend on the chosen data structures.
A small program can still ask an expensive question. Skipping a million
sites cheaply needs a successor or interval operation that actually
skips them. Independent known branches can be evaluated in parallel
when their effects commute. The grammar fixes their order in the
message. It does not require the source transform to run in that order.
