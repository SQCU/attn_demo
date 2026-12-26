# CCC · Live value choices

Verbatim answer from 22 December 2026, Pacific time. See [ccctok and clodtok](docs/ccctok-clodtok.md) for the current modules and [the CL3 guide](docs/ccc-tokenizer.md) for the original setting.

---

Yes. The phrase “asks whether there exists a canonical continuation” describes the mathematical specification. **The equivalent computation can be two table lookups and a bitwise AND.**

I've derived and validated that equivalence for the actual 1,024-word dictionary.

## 1. The literal data flow

Take three physical bytes:

```text
128  0  1
```

The ordinary byte declaration supplies a zero baseline.

```text
Physical sites       0    1    2
                     │         │
Occupied values     128        1
                     └────┬────┘
                          │
Dictionary lookup      [128,1]
                          │
Value ID                 518
```

The actual serialized body is:

```text
2  0  0  518
└──┬──┘   │
placement value
```

The three placement answers establish two occupied sites, an initial gap of zero and a first run of length one. The remaining position follows by entailment.

The dictionary receives **exactly two bytes**. The unoccupied position never participates in dictionary computation.

## 2. What the decoder actually needs

Four quantities suffice to determine the available value IDs.

| State | Meaning |
|---|---|
| `q` | Dictionary spelling state |
| `H` | Declared scalar alphabet |
| `h` | Outstanding scalar digit interval |
| `m` | Number of occupied values remaining |

The address cursor separately maintains where decoded values belong.

For this dictionary, I measured **724 distinct spelling classes**, which fit in ten bits.

We can therefore express the equivalent operation in ML-like pseudocode.

```ocaml
let choices q grammar h m =
    bitwise_and
        spelling.(q)
        fits.(grammar).(h).(min m 12)
```

Each operand is a 1,024-bit vector.

**That's 16 independent 64-bit ANDs, or eight 128-bit SIMD ANDs**, once the tables are available.

For an already supplied token, even constructing that bitvector is unnecessary.

```ocaml
let receive q grammar h m id =
    let q' = next.(q).(id) in
    let paid, need, h' = digit grammar h id in

    if q' = reject || m < need then
        None
    else
        Some (q', h', m - paid)
```

`paid` counts values actually completed. `need` specifies the minimum number of outstanding values required for that action to be viable.

## 3. Why the apparent recursion disappears

For this particular vocabulary, I found the following exact threshold.

| Result of expanding the candidate ID | `need` |
|---|---:|
| Completes at a scalar boundary | `paid` |
| Leaves a partial scalar with an available closing digit | `paid + 1` |
| Leaves a partial scalar whose closing digits would all merge backward | `paid + 2` |

The last case is particularly interesting. The existing dictionary contains a word that can finish that scalar and begin another one simultaneously.

Consequently, the existence of a future completion reduces to a comparison against a small integer. No future sequence needs to be constructed or explored.

## 4. What I verified

| Comparison | Cases | Disagreements |
|---|---:|---:|
| Original spelling transitions against reduced states | 1,624,064 | 0 |
| Closing-digit lookup against actual destination states | 224,981 | 0 |
| Factored decision against existing live masks | 242,688 | 0 |
| Factored decision against individual admission calls | 242,688 | 0 |

The comparisons include outstanding lengths through \(2^{48}\).

The general production reader remains unchanged. The simplified equivalent is implemented in the measurement code and justified algebraically for this dictionary. Other dictionaries require their own equivalence argument.

[Full derivation and pseudocode](docs/metadata-action-factorization.md) · [Measurements](cmux-assets/main/closure-atlas/ccc/retie/factor.tsv) · [End-to-end report](reports/2026-12-22-ccc-retie.md)

The central result is that **the existential statement about future continuations can be compiled into a local access relation over a handful of integers.** This is remarkably close to the original motivation for the Bricken construction.
