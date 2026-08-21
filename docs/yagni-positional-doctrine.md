# YAGNI: the positional doctrine

Conclusion of the full positional analysis (see
dual-metadata-header-design.md for the derivations): **you aren't gonna
need it** — for ANY inductive bias applying spatial relations to
embeddings. The implementation is: spatial relations explicitly
in-channel as embeddings (the tokenized header code systems), plain
attention, plain 1-D RoPE over canonical order. Nothing else.

## Status of the derived mechanisms

Everything derived in the analysis — leaf-clock gauges, base-arity
frequency ladders, per-segment rotation policies, phase-prefix heads,
data-conditioned rotations — is recorded as ANALYSIS, not as
implementation guidance. Each is an existence proof that the relation
in question is cheaply composable by attention from in-channel data
(low-rank bilinear on exact phase features; depth <= 2; dense
gradients; benign landscapes). The existence proofs are the
justification FOR doing nothing: if a relation is provably composable
in minutes from what is already in channel, baking it is pure
liability.

## The burden-of-proof inversion

Search for disproofs of YAGNI and the pattern is one-sided: the
geometry of high-dimensional operations supplies limitless support —
near-orthogonality gives enormous compositional capacity over
in-channel data; width (the lottery-ticket regime) makes needed
circuits reliably findable when the information is present; free
high-dimensional descent is better conditioned than descent on any
constraint surface a baked bias creates. The counterpositions ("we are
gonna need it") have no complementary answers: every WAGNI mechanism
must be maintained across modalities, gauges, aspect ratios, and
context lengths, and every mismatch is a pathology. This repository's
own history is the dataset: every catalogued failure came from added
structure (hand featurization, sign kernels, gradient forks, frontier
recursion, channel reductions, byte tables) and not one from missing
structure.

## The principle

The construction is toward doing nothing and knowing WHY the doing
nothing is less pathological in optimization: a bias is a constraint
surface with a mismatch mode; in-channel data plus attention is a free
geometry with a composition mode. Mismatches fail silently and
permanently; compositions fail loudly and trainably. Prefer the
failure mode you can see.

Fixed hand-written features in payload remain banned (that is not
"doing nothing"; it is doing the wrong thing). Learned in-channel
embeddings of spatial relations — header tokens, recovery-supervised
codes — are the doing-nothing path: data, not architecture.
