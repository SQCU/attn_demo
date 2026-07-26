# binding resolution: no undeclared inductive biases

status: BINDING. this is not advice. the enforcement mechanism is specified in §4 and a
change that violates it should not land.

---

## 1. what this is about

a hyperparameter is a knob a **search** turns to optimize a stated objective.

an inductive bias is a **structural commitment** — usually a constant, a shape, a
weighting, or a schedule — that encodes a belief about the data or about the solution,
and that the search never questions because nobody registered it as a question.

the difference is not the value. it is whether the value was **searched, cited, measured,
or forced** — or whether it was chosen because it seemed reasonable.

## 2. the rule

> **every constant on the model, loss, codec or data path must declare its provenance,
> and "it seemed reasonable" is not a provenance.**

four legal provenances, and nothing else:

| tag | meaning | evidence required |
|---|---|---|
| `REFERENCE` | it is what the paper or reference implementation uses | citation: paper + section, or repo + file |
| `SEARCHED` | it is a declared hyperparameter the descent search optimizes | the search dimension it belongs to |
| `MEASURED` | it came out of a committed measurement | the script that produced it, in-tree |
| `FORCED` | it is determined by something else | the constraint: a shape identity, a standard, a hardware limit |

anything that cannot carry one of those four is **deleted, or promoted to `SEARCHED`**.
there is no fifth tag and there is no grandfather clause.

## 3. why — the record

this codebase has produced a long series of results that turned out to be measurements of
our own assumptions:

- **tile size chosen from Computer Modern's glyph geometry.** "glyphs are ~4-5px tall so
  tile at the character cell" — a prior fitted to one font at one size. a synthesized 5.6:1
  typeface added to the corpus showed an 8x8 tiling was **2.31x** biased against a quarter
  of the data. the fix was not a better argument about tile size; it was data that made the
  assumption fail loudly.
- **`exp(-k/gamma)` slot decay and `alpha`** in the MTP head. ours, not DeepSeek's. so a flat
  result cannot distinguish "MTP does nothing" from "our schedule does nothing" — which is
  disqualifying for a study whose purpose is to falsify a published MTP claim.
- **`num_anchors = 160`**, and before it a `topk` sampler that froze on the same 64 of 200
  valid positions every step of every epoch — anchoring, on CUDA, entirely within rows that
  were blank in 100% of samples. a beautifully clean null that measured nothing.
- **`ink_pos_weight`, binary BCE, bit error** — a loss shaped by the belief that the data is
  1-bit text.
- **the paired encoder/decoder format** — a belief that text and image are different domains,
  in a study whose objective forbids the distinction.
- **`z_loss`** — a regularizer with no relation to images or text tokens.
- **1-bit rasterization itself** — the largest one, and the last to be seen: it made
  "identity beats every wavelet family above k=256" true, which is a fact about binary masks
  and not about images.

the common shape: **a constant that came from eyeballing a sample is a hypothesis awaiting
falsifying data.** it survives because it looks like engineering.

## 4. enforcement

**4.1 — the provenance lint.** every numeric literal and default in the model/loss/codec/
data path carries a provenance tag adjacent to it, in the form the lint can read. the lint
walks those files, collects tagged and untagged constants, and **fails on any untagged
constant**, in the same manner as `lint_mask_traffic.py` and the attention-dtype allowlist:
an explicit reviewed allowlist, a planted violation proving the check can fail, and a test
in the suite.

**4.2 — the falsifying-data test.** when a constant is tagged `MEASURED`, the measurement
must be reproducible in-tree, and the corpus it was measured on must contain data that
could have overturned it. a compaction number measured only on Computer Modern is not
`MEASURED`; it is `MEASURED` on a subset that agrees with us.

**4.3 — the search registry.** `SEARCHED` constants are declared as search dimensions with
a stated default. a search dimension is not a "reference case implying an alternative" —
it is the experiment. the distinction must be legible to the lint, and if it cannot be
encoded mechanically, that must be stated rather than resolved by rejecting legitimate
hyperparameters.

## 5. corollaries that have already bitten

- **the instrument may distinguish anything; the objective may distinguish nothing.** binning
  a loss readout by modality is measurement. bucketing a curriculum by modality makes the
  sampling distribution a function of modality, and that is a domain distinction inside the
  objective.
- **an experiment demonstrating neither improvement nor degradation has failed**, not
  returned a null. if you cannot make it plainly worse, you have not shown you could have
  seen it get better.
- **fixing code to match the spec does not create an ablation arm.** pre-fix behaviour is a
  bug, not a baseline.
- **check what the x-axis costs.** equal steps at unequal per-step cost is not a comparison.

## 5b. a measurement is a claim with an implicit timestamp, and the tree does not show it

the same family as §3, one level up. every constant in §3 was a belief about the DATA that
nobody registered as a question. this one is a belief about TIME: a number written into the
tree reads as a claim about the present, and nothing beside it says when it stopped being
one.

> **the tree states what is true now. git states what was true then.**

a superseded measurement is therefore **deleted, not annotated.** not "(superseded)", not
struck through, not kept "for context" — a struck-through table is still a table, and
somebody will read it and act. if a number is not current, its place is in the commit that
produced it.

**what this already cost.** a consolidation pass read a claim in the tree saying *"flex ties
dense"*, concluded that a tie did not justify two attention implementations, and deleted
`flex_masks.py`, keeping dense masked SDPA — which materializes a mask and makes the flash
backend ineligible. the claim was **true when written and false when read**: it predated the
BlockMask-from-bounds rewrite, after which flex measured 49.09 ms/step against dense's 51.16
with less memory. the agent reasoned correctly from evidence that had silently expired. the
defect was not the reasoning and it was not the original measurement; it was that the
expired number was still sitting where a reader would take it as current.

two corollaries:

- **a measurement is scoped to the code, corpus and metric it was taken on.** when any of
  those three is retired, every number taken against it is retired with it, whether or not
  anyone re-derives a replacement. "we have not re-measured it yet" is not a reason to leave
  the old number in place; it is the reason to delete it.
- **the method survives the number.** "test tiling family-neutrality geometrically, because
  per-tile entropy is confounded by ink density" is a method and stays. the specific ratio it
  produced on a corpus that no longer exists does not. deleting a result should never delete
  the reason the experiment was worth running — if it would, restate the method and drop the
  number.

## 6. the last integration phase

before the study runs, one review pass whose only job is to find inductive biases that
sounded justified — the ones that survived precisely because they read as competent
engineering. every constant gets a tag or gets deleted. that pass is not optional and it
comes last, after consolidation, because consolidation is still deleting things and a
constant inside dead code does not need a provenance.
