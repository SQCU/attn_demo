# Continuous epsilon/ZTC field probe

The existing epsilon-successor heads remain intact. This probe adds a second
representation of the same support law to answer a narrower question: can one
prediction encode the complete threshold-indexed successor field, rather than
receiving one epsilon coordinate and emitting one categorical mask?

For each stored Morton row and each of its four child spans, the exact target
is the log of the largest valid coefficient magnitude in that span divided by
the document RMS. This is the critical epsilon at which the child changes from
live to dead. Four critical locations therefore specify every deterministic
ZTC mask at every positive epsilon. The learned field adds one positive
precision per child and evaluates the monotone survival logit

```text
(predicted log critical epsilon - requested log epsilon) * precision
```

The network never receives epsilon. Training evaluates the emitted field at
all nine historical epsilon anchors (`0.001` through `10`) and at fresh
log-uniform coordinates on every step. The late teacher reads the encoder's
final residual sequence. A narrower one-layer causal student reads the packed
embedding sequence before the first backbone layer and is self-supervised from
the detached teacher probabilities. Both retain the ordinary document-causal
sequence operation.

The per-row float field is a supervision and diagnostic space, not a transport
format. A document-global residual VQ uses six stages with 256 atoms per stage.
Each selected high-dimensional atom is projected through a nonlinear binary
Morton-ordinal basis to reconstruct all eight real field coordinates at all
ragged rows of that document. Thus the public program is six token IDs, or 48
nominal bits, per image. It does not scale with dense image dimensions, scale
count, or the number of represented coefficient rows. There are no exact
exception rows or fallback route attached to the program.

The five-minute probe logs three independently useful facts:

- unquantized deep and shallow field accuracy, measuring estimator
  learnability;
- decoded six-token deep and shallow field accuracy, measuring whether the
  compact representation preserves the support law;
- RVQ fit loss, empirical code entropy, and the nominal ratio against an
  eight-value fp16 field materialized at every packed row.

The ground-truth target preparation is linear in already materialized packed
coefficient rows. It allocates neither an epsilon axis nor any absent part of a
dense coefficient tree.
