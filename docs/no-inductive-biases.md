# binding resolution: no undeclared inductive biases

status: BINDING. this is not advice. a change that violates it should not land.

---

## 1. the distinction

a hyperparameter is a knob a **search** turns to optimize a stated objective.

an inductive bias is a **structural commitment** — a constant, a shape, a weighting, a
schedule — that encodes a belief about the data or about the solution, and that the search
never questions because nobody registered it as a question.

the difference is not the value. it is whether the value was **searched, cited, measured,
or forced**.

## 2. the rule

> **every constant on the model, loss, codec or data path declares its provenance.**

four legal provenances, and nothing else:

| tag | evidence required |
|---|---|
| `REFERENCE` | citation: paper + section, or repo + file |
| `SEARCHED` | the search dimension it belongs to |
| `MEASURED` | the committed in-tree script that produced it |
| `FORCED` | the constraint: a shape identity, a standard, a hardware limit |

anything that cannot carry one of those four is **deleted, or promoted to `SEARCHED`**.
there is no fifth tag and there is no grandfather clause.

## 3. enforcement

**3.1 — the provenance lint.** every numeric literal and default on the model/loss/codec/
data path carries a provenance tag adjacent to it, in a form the lint can read. the lint
walks those files and **fails on any untagged constant** — reviewed allowlist, a planted
violation proving the check has teeth, a test in the suite.

**3.2 — `MEASURED` requires falsifying data.** the measurement is reproducible in-tree, and
the corpus it was taken on contains data that could have overturned it. a number measured
only on the subset that agrees with it is not `MEASURED`.

**3.3 — `SEARCHED` is a registry, not an inference.** search dimensions are declared by name
with a stated default. no syntactic rule separates a search dimension from a leftover
alternative, so every key is accounted for by name.

## 4. scope of a measurement

a measurement is scoped to the code, the corpus and the metric it was taken on. when any of
the three is retired, every number taken against it is retired with it.

> **the tree states what is true now. git states what was true then.**

a superseded number is **deleted, not annotated** — not "(superseded)", not struck through,
not kept for context. "we have not re-measured it yet" is the reason to delete it, not a
reason to leave it.

**the method survives the number.** a measurement technique worth reusing is restated as a
technique; the value it produced on a retired corpus is not.

## 5. corollaries

- **the instrument may distinguish anything; the objective may distinguish nothing.**
- **an experiment demonstrating neither improvement nor degradation has failed**, not
  returned a null. if you cannot make it plainly worse, you have not shown you could have
  seen it get better.
- **fixing code to match the spec does not create an ablation arm.** pre-fix behaviour is a
  bug, not a baseline.
- **check what the x-axis costs.** equal steps at unequal per-step cost is not a comparison.
- **one implementation needs no defense.** prose explaining why the current mechanism was
  chosen over another keeps the other alive as a candidate. delete the comparison; keep the
  mechanism, its correctness contract, and any trap a reader would otherwise re-derive.

## 6. the last integration phase

before the study runs, one review pass whose only job is to find inductive biases that read
as competent engineering. every constant gets a tag or gets deleted. it is not optional and
it comes last, because a constant inside dead code does not need a provenance.
