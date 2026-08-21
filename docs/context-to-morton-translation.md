# Context order to Morton tree: the translation the decoder learns

No analytical writeup existed of how the decoder translates rejection-
sampling results — post-truncation coefficients as ordered in the
context window — into a concrete Morton tree. This is that writeup.

## 1. Ordering carries no addressing information, by design

Every row in the packed stream carries its absolute tree address
(scale, Morton ordinal) as DATA: both coordinates are radix-decomposed
into bytes and embedded (EmbeddingBag sum over 2 x radix_count lanes,
the same treatment for 63-bit ordinals as for scales). Position in the
context window is therefore only a CAUSALITY ordering — it decides
which rows may condition on which — and never a code for placement.
This is why truncation composes: gather any subset of rows and each
row's meaning travels with it.

Formally: the decoder's unembedding is address-conditioned,
c_hat(n) = U(state(n), address_embedding(n)), and writing the output
into the tree is a pure scatter by address. The map from context order
to tree order IS the scatter; there is nothing sequential to learn
about placement.

## 2. What the decoder actually has to learn

The learnable object is the conditional

    p( c(n) | address n, retained prefix rows )

and one more thing that is easy to miss: ABSENCE IS EVIDENCE. The
rejection rule is external, deterministic given (seed, operands), and
shared by both sides. Therefore, given the retained set R and the
public operands, the event "address m is absent from R" is informative:
under the trunk statistic it upper-bounds the subtree magnitude at m
(tau*(m) < log eps up to the rule's stochastic margin). The decoder may
condition on this without any causal violation, because absence at
addresses preceding row n in the canonical order is a function of the
prefix it already sees. A decoder that exploits absence-as-evidence
gets the sparsity pattern itself as a free side-channel describing the
image — this is the analytical link between the eps/ZTC rejection
machinery and coefficient decoding, and it is why the truncation
pattern must be replayable (address-keyed stateless draws) rather than
incidental.

## 3. Which orderings are decodable

The canonical stream sort (document, scale-major, Morton) is one
convenient TOPOLOGICAL order of the closure DAG — parents precede
children, so coarse-to-fine conditioning is realized by the causal
band. But decodability does not require the canonical sort. The
requirements are exactly:

  R1. every row carries a well-formed absolute address;
  R2. the emitted set is ancestor-closed (or the decoder completes
      closure with predicted/zero parents);
  R3. the emission order is topologically consistent with the closure
      DAG (a parent is emitted before its descendants), so the causal
      mask realizes coarse-to-fine conditioning.

Any order satisfying R1-R3 is decodable and unembeddable by the
existing rules; the canonical sort is a performance choice (banded
masks, O(K) storage), not a semantic one.

## 4. The generative case: GPT-2 emitting arbitrary Morton subspans

Suppose a GPT-2-class model is trained to predict image embeddings (or
tokenizations thereof) directly and emits a sequence of (embedding,
address) rows covering arbitrary subspans of the Morton tree, using
context alone. Under R1-R3 this is decodable by construction, because
the factorization the repository already imposes is

    p(row_i | prefix) = p(address_i | prefix) . p(embedding_i | address_i, prefix)

i.e., address prediction is part of the generative task. The model
must learn (a) to emit addresses that extend the closure DAG
consistently — which is exactly the eps/ZTC field task in another
guise: choosing which subtree regions carry structure — and (b) to
emit embeddings whose address-conditioned unembedding yields the
coefficients. The context window is a SET of addressed rows, not a
positional code; a subspan is self-describing; interleaving subspans
of different documents or regions is admissible so long as R3 holds
within each document's DAG.

Two consequences worth stating:

- The eps/ZTC field program and a generative address-emitter are the
  same object at different rates: the field program is the amortized,
  document-level description of WHERE structure lives (decoded
  pointwise); an autoregressive address-emitter is the unamortized,
  sequential realization of the same distribution. The RVQ tokens
  condition the latter exactly as they condition the field decode —
  through the causal prefix.

- Morton position preservation is mechanically trivial precisely
  because addresses are explicit and absolute. Nothing about window
  position, truncation, packing, or capacity growth can corrupt
  placement; the only corruptible thing is closure, which is why every
  truncation algorithm in docs/eps-ztc-field-algorithms.md ends with
  the leaf-to-trunk closure scan.
