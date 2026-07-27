# Codec rewrite — pseudocode, and the literal ban that enforces it

Design before code. Nothing here is implemented yet; this document is the thing to argue
with. Three parts: what the stream is, how dropout makes the low-rate regime *exist*, and
the file layout plus the lint that makes a hardcoded hyperparameter impossible rather than
merely discouraged.

---

## 0. Vocabulary, deleted

**"Slot" is gone.** `srvq_schema.py` defines it as *"each slot names ONE ATOM — a coefficient
position within its round's scale and an fp4 amplitude"*, and `srvq.py` carries it as
`codes: [B, rounds, slots] int64`: one integer per slot, from a 512-entry codebook. **A slot
is a token.** The word bought nothing and cost the project weeks — it let

> *"the shortest prefix is `slots` tokens"*

sit in a doc without anyone reading it as **"the smallest image this codec can emit is 32
tokens"**, against a target of 7. Everything below counts in tokens.

Likewise `TOKENS_PER_IMAGE = 1200` is the *input patch grid* and is not a budget of anything.
It is deleted along with the patch grid it describes.

---

## 1. The stream

```
  the code stream of one document is an ORDERED SEQUENCE OF TOKEN IDS.
  it is ragged: documents differ in length, and length is the rate.

  spec.stream.tokens_per_round : int[levels + 1]     # a VECTOR, not one number
  spec.stream.max_tokens       : sum(tokens_per_round)

  round r covers wavelet scale r.  ROUNDS ARE SCALES -- that part was right and stays.
  what changes is that tokens_per_round is a config-supplied ladder rather than a
  scalar `slots` repeated levels+1 times.  a geometric ladder (few coarse tokens, many
  fine ones) is then a CONFIG, not a code change, and the study can sweep it.
```

Why the flat ladder was fatal: `slots = 32` uniform meant round 0 alone cost 32 tokens, so
**no prefix shorter than 32 existed to be trained or measured**. A ladder like
`[4, 6, 10, 18, 32, 56, 98]` makes the coarse end cheap and 7 lands inside round 1.

---

## 2. Quantizer dropout — the actual fix

`srvq.py:58` argues truncation must land on round boundaries because tokens within a round
are computed jointly by one op. That is an implementation convenience that decided the
project's rate ladder. It goes.

The standard 21st-century RVQ answer is **structured / quantizer dropout** (SoundStream,
EnCodec, DAC): during training, each item independently keeps only a prefix of the quantizer
stack, so *every* prefix length becomes a trained operating point and the decoder is never
surprised by a short stream at eval.

```
  TRAINING STEP
    for each document d in the concatenated ragged batch:
        n_d = spec.dropout.sample(spec)          # a PREFIX LENGTH IN TOKENS, per document
        keep tokens [0 .. n_d) of d's stream, drop the rest

    recon = decoder(kept_tokens, spec)
    loss  = distortion(recon, target) + codebook_terms

  # every n in [1, max_tokens] is trained.  7, 17 and 27 are not special cases needing
  # special support -- they are three of the lengths the sampler already covers.
  # this is the whole reason the low-rate regime becomes REACHABLE rather than
  # "unreachable by construction and no sweep can find it" (handoff 5.5).
```

Dropout is at **token granularity**, not round granularity. A mid-round cut is exactly what
the old rule forbade and exactly what a 7-token image requires.

```
  spec.dropout.support   : int[]        # prefix lengths given extra mass, e.g. 7, 17, 27
  spec.dropout.floor     : int          # never fewer than this many tokens
  spec.dropout.shape     : injected sampler object, NOT a string naming one
```

The sampler is **injected as an object**, never selected by a string inside model code —
partly because a string is a literal and the lint forbids it, and partly because
"one implementation needs no defence" applies to samplers too.

---

## 3. What the encoder may not be

Handoff §5.4: `_SupportEncoder` holds `nn.Parameter(torch.empty(tokens, width))` with
`tokens = grid_h * grid_w`. That is the raster patch grid as a learned parameter — it cannot
accept another resolution **at all**, and it is the same raster-scan assumption the corpus
now exists to rule out.

```
  ENCODER  (src/models/encoder.py)
    in : one document's wavelet coefficients, per scale, RAGGED
         the spec
    out: token ids [n_tokens]

    # NO dense b,c,h,w.  NO parameter whose shape depends on the page raster.
    # documents are concatenated and isolated by a FLEX-ATTENTION MASK, never stacked.

    queries = learned_queries(spec)                   # [max_tokens, dim] -- FIXED, and the
                                                      # only thing whose count is fixed
    ctx     = coefficient_embedding(coeffs, spec)     # ragged, length = this doc's support

    residual = ctx
    for r in rounds(spec):
        q_r      = cross_attend(queries.round(r), residual.scale(r),
                                mask = flex_mask(doc_ids))
        code_r   = quantize(q_r, codebook(spec, r))
        residual = residual - decode_atoms(code_r, spec)
    return concat(code_r for r in rounds(spec))
```

Cross-attention into a fixed set of learned queries is what makes the token count independent
of the page's size. The page shape then varies freely and the encoder does not notice — which
is what makes handoff §5's resolution-invariance claim `MEASURED` instead of asserted.

---

## 4. File layout, and the ban

```
  src/models/*.py     THE LINTED TREE.  no numeric, string or bytes literal, anywhere,
                      transitively.  encoder, decoder, quantizer, attention, embedding.
  configs/*.json      every scalar in the system.
  spec.py             loads a config into a typed spec object.  OUTSIDE the linted tree,
                      because this is where literals are supposed to live.
```

**Everything a model file needs comes off the spec.** The blast radius is total and that is
the point:

| what a model file cannot write | what it writes instead |
|---|---|
| `nn.Linear(256, 512)` | `nn.Linear(spec.width.model, spec.width.ff)` |
| `x.softmax(dim=-1)` | `x.softmax(dim=spec.axis.feature)` |
| `if norm == "rmsnorm"` | the norm module is injected by the spec |
| `x * 2` | `x * spec.scale.residual` |
| `x[0]` | `x[spec.axis.first]` |
| a docstring | a `#` comment |

Docstrings are string literals and are therefore banned. Comments are not literals and
survive untouched, so this repo's commentary habit is unaffected — it moves from `"""` to
`#`. That is a deliberate consequence, not an oversight: a docstring is the one place a
magic number reliably hides in prose.

`0` and `1` are literals too, so axis indices and unit scales come off the spec. If that
reads as extreme: it is exactly the rule that makes "the model file contains no assumption
about the data" a *checkable* statement instead of a claim in a comment.

---

## 5. The lint

Two severities, because two different things are wrong in two different ways.

```
  WARN   -- any *.py under the scoped folders contains a numeric/str/bytes literal,
            OR imports a module that does.  reported for EVERY file in scope, including
            files nothing imports.  a dirty file sitting unused in src/models/ is a
            latent violation and the scan says so.

  FATAL  -- the IMPORT CLOSURE of the entry point contains a violating module.
            this crashes the script, with a logged error, before any training runs.
            reaching a violation through an import is not a style problem: it means the
            program that is about to run has a hardcoded hyperparameter in it.
```

The distinction the user asked for, stated once: *a foldered file breaking the rule is a
warning; an imported file breaking the rule is a crash.*

```
  TRANSITIVE RESOLUTION
    follow `import` / `from ... import` to files inside the repo root.
    STOP at site-packages.  torch is full of strings and bytes and always will be;
    following into it would make the rule vacuous by making it unsatisfiable.
    third-party roots are an explicit ALLOWLIST -- an import of something not on it,
    from inside the linted tree, is itself a finding.
```

```
  ALLOWED CONSTANTS
    None, True, False           # ast.Constant, but not a number, string or bytes
    Ellipsis
    nothing else.
```

Detection is an `ast` walk for `ast.Constant` whose value is `int | float | complex | str |
bytes`, plus the `ast.JoinedStr` parts of f-strings, plus `ast.Bytes`-shaped constants. No
regex — a regex over source would trip on comments and miss `getattr(x, chr(...))`-style
evasion, and the ast is the thing the interpreter actually sees.

---

## 6. Order of work

1. this document
2. `lint_no_literals.py` — the two severities, transitive, ast-based
3. **the proof**: fixture trees under `tools/lint_fixtures/`, one clean, one with an
   *unimported* dirty file (must WARN) and one with an *imported* dirty helper (must
   CRASH with a logged error), run by `--selftest` so the linter demonstrates itself the
   way `lint_chromatic_floor.py` demonstrates CIEDE2000 against Sharma
4. only then: `src/models/`, the spec, and the codec

Nothing in step 4 starts until step 3 prints both outcomes.
