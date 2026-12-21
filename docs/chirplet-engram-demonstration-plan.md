# Demonstrating chirplet-only signals and Engram vocabulary projections

Research demonstration plan, 2026-09-29. Companion to the
[literature and claims review](multimodal-chirplet-engram-literature-review.md).
The deliverable is six connected code examples with corresponding measured
figures and playable artifacts. The full connected demonstration remains
proposed. The first [natural-image codec study](../reports/2026-09-29-natural-image-chirplet-codec.md)
now measures rank-two spatial chirplets, auxiliary-time integration, iterative
gradient analysis, hard FSQ descriptions, and native-image reconstruction.
It supplies parts of samples 1–4 before amortized analysis or sequence modeling.

The later [selective detail analysis](metadata-beams-and-engram.md)
works through the relationship between this atom vocabulary, the
coefficient hierarchy and program descriptions. Its [overlapping requests](metadata-beams-and-engram.md#two-overlapping-requests-through-the-same-vocabulary)
trace the same surviving value through two different suffix contexts.

The representation question is whether a learned, compact chirplet description
preserves a declared signal at useful rate. The Engram interface question is
whether its discrete description admits a useful address projection and
ordinary lookup-table gradients. Surjectivity itself is an algebraic property
of the finite map; cross-modal semantic invariance is not a prerequisite.

## Samples and figures

| Sample | Code must demonstrate | Corresponding evidence |
| --- | --- | --- |
| **1. Shared complex chirplet synthesis** | One rank-generic evaluator for a Gaussian envelope with linear/quadratic complex phase, learned location/envelope/chirp parameters, and complex coefficient value lanes. Spatial and temporal coordinates use this atom family. Evaluate requested coordinate spans without materializing every atom on the complete acquisition grid. | **Figure 1: atom atlas.** Real/imaginary parts, envelope, and phase for 1D, 2D, and spatiotemporal atoms. Vary scale, orientation, signed chirp, and cross-coordinate phase terms. A shared parameter record accompanies each rendering. |
| **2. Declared presentation-time functionals** | The same synthesized field can be sampled, integrated, or periodically presented through declared operands. A still image integrates an auxiliary coordinate and assigns its contributions to one displayed time. Moving images retain displayed time. Audio and multichannel trajectories retain their declared sample-time law. | **Figure 2: presentation atlas.** Still image; video contact sheet plus MP4; audio waveform/spectrogram plus WAV; trajectory/time-series plot. Show their support rank, temporal rank, value-lane count, and presentation law. Include a still-image temporal-width sweep described below. |
| **3. Jointly learned analysis and sparse reconstruction** | One trainable analysis path predicts chirplet parameters and values from ragged documents. Train it through analytic synthesis with complete targets and independently varied support/rate budgets. No frozen pretrained codec or modality-local analysis model. | **Figure 3: learning and rate–fidelity.** Initial/middle/final reconstructions, coefficient support/value distributions, and named error after synthesis. Sweep atom/support budget and parameter precision separately. Show measured analysis/synthesis time and memory. |
| **4. Hard FSQ description and exact parameter parsing** | Bounded learned coordinates become hard scalar levels with straight-through rounding, reversible integer packing, a compact grammar, and parameter decoding. The persisted description alone supplies every reconstruction operand. Full fine codes remain available. | **Figure 4: description accounting.** Trace one complete atom and one refinement from parameters to integer IDs and back. Plot serialized bits/bytes and AR positions against named synthesis error. Break out headers, references, amplitudes, geometry, and precision payload. |
| **5. Surjection and canonical n-gram address tracing** | A field-aware finite map `P: V -> V'` groups fine IDs into coarse address IDs. Apply canonical DeepSeek Engram suffix 2/3-grams and its multi-head hash addressing. Keep reconstruction on the full-ID branch. | **Figure 5: vocabulary fibres and address traffic.** Fine IDs grouped by `P`, a concrete 2/3-gram trace, and measured frequency/occupancy at several coarsening strengths. Distinguish deliberate coarsening from subsequent hash collisions. Render the same fine description while changing only the address map. |
| **6. Trainable Engram interface** | A connected forward/backward example uses hard address IDs, learned quantized-coordinate input embedding, Engram rows, its contextual gate, and a defined prediction loss. Record gradients into analysis, input embedding, gate projections, and selected table rows. | **Figure 6: gradient paths and learning.** Parameter-group gradient norms, per-row data-gradient accumulation, and learning versus elapsed time with and without Engram at matched declared fidelity and description rate. Report normalized AR description perplexity with its analysis checkpoint/version. |

Samples 1–5 establish the representation and addressing prerequisites.
Sample 6 establishes that the learned discretizer and Engram tables actually
participate in optimization. A large MoE/memory allocation sweep is a later
scaling study; the first demonstration can use a small shared trainable path.

## The shared atom and the still-image construction

An illustrative evaluator has

$$
\chi_j(r)=\exp[-\tfrac12(r-\mu_j)^T A_j(r-\mu_j)]
\exp[i(\omega_j^T(r-\mu_j)+\tfrac12(r-\mu_j)^T C_j(r-\mu_j))],
\qquad X'(r)=\operatorname{Re}\sum_j a_j\chi_j(r).
$$

`A_j` is positive definite and `C_j` symmetric. Complex `a_j` carries phase
and channel values; a separate phase field is unnecessary in this chart.
Use constrained trainable parameter charts rather than a frozen dictionary
of whole atoms. A scalar signal, colour field, or multichannel trajectory
changes support/value operands rather than choosing another neural model.

For the still-image example, choose a separable atom

$$
\chi_j(s,u)=\psi_j(s)\rho_\sigma(u),\qquad
\int\rho_\sigma(u)\,du=1,\qquad
I(s;\tau_0)=\operatorname{Re}\sum_j a_j\int\chi_j(s,u)\,du.
$$

`rho_sigma` is a normalized Gaussian temporal envelope. Figure 2 narrows
`sigma`, plots the auxiliary-time contribution, and shows the integrated
image assigned to `tau_0`. The intended image remains the same under the
declared integral. This demonstrates the point-time limit without making
serialization position a physical time coordinate. Integrating an arbitrary
moving scene would instead produce an exposure integral; do not silently
substitute that different functional.

Periodicity for a looping image sequence must be part of synthesis, for
example through periodization of the same chirplets with declared numerical
tolerance. Display wrapping alone does not make a nonperiodic field seamless.
For graph-valued time series, include the graph support/evaluation law and
count it in the description rather than claiming an undeclared Euclidean
chart captures graph topology.

## An explicit surjection sample

For one parameter field with 1,024 fine scalar levels, a four-bit precision
coarsening gives 64 address levels:

```python
# One illustrative field; field namespaces are preserved in the full map.
fine = torch.arange(1024, dtype=torch.int64)
coarse = fine >> 4
fibre_counts = torch.bincount(coarse, minlength=64)  # 16 IDs per fibre

# Reconstruction always receives fine_ids.
address_ids = fine_ids >> 4
grams2 = address_ids.unfold(0, 2, 1)
grams3 = address_ids.unfold(0, 3, 1)
```

This is an illustrative finite map, not an implementation of the hash or
the repository's serializer. For the actual grammar, preserve field/opcode
namespaces and exact structural operands; coarsen declared quantized fields.
Construct n-grams within each document with defined boundary handling.
Define `V'` as the image of the map. Enumerating a small field's fibres
demonstrates surjectivity; the production factorization can establish the
same property without enumerating a huge Cartesian product.

For Figure 5, print full codes, projected codes, suffix tuples, hash-head
indices, and retrieved row identifiers for the same short span. Record
memory accesses directly. Hashing uses the canonical Engram mechanism,
not nearest-neighbour retrieval or hidden-state quantization. The relevant
published interface is [Engram §§2.2–2.3](https://arxiv.org/html/2601.07372v2).

## The gradient sample must show both carriers

The essential connected construction is:

```text
learned analysis -> bounded coordinates u
  -> q = u + stopgrad(round(u) - u)
       -> learned input embedding -> shared trainable backbone
       -> decoded chirplet parameters -> analytic synthesis loss
  -> integer full IDs -> P -> hash -> trainable Engram rows
                              -> contextual gate in the backbone
```

The quantized vector is hard in the forward pass. Its surrogate derivative
provides an analysis gradient; integer indices provide ordinary table-row
gradients. Repeated addresses accumulate data gradients at their row. Record
that accumulation rather than assuming an optimizer updates only accessed
rows. A plain integer embedding lookup alone does not train the network
that generated its index. [FSQ Appendix A](https://arxiv.org/html/2309.15505v1)
supplies the straight-through rounding and reversible-index precedent.

For the initial learning figure, use a fixed grammar/version and include
headers, refinements, and EOS in the AR probability. Coarsening strength
changes only the address branch; retain full fine prediction labels and
reconstruction. If two runs learn different description mappings, their raw
token perplexities are not directly comparable even with the same grammar;
compare elapsed time, complete-description rate, and declared fidelity.
The experiment measures whether shared memory improves training, without
requiring each entry to identify an invariant human event.

## Evidence that avoids a circular demonstration

Hand-authored chirplet fields are useful for showing the atom algebra and
round trips. Include acquired or independently generated fields as well to
demonstrate learned approximation: sharp and textured still images, moving
edges/occlusions, speech/music/transients, and nonstationary multichannel
trajectories. A synthesized atom reconstructed by its own evaluator cannot
establish learned compression of those populations.

Retain source identities, checkpoint/configuration, full serialized
descriptions, figure data, and playable outputs. Sample across independent
documents and show distributions alongside selected renders. Measure
coefficient support/value/rate in the declared task representation, and
label acquisition-space diagnostics as error after the named synthesis
functional. Rate includes side information. Elapsed time includes analysis,
quantization, lookup, backward/optimizer work, and required synthesis.

## Existing code and the specific missing piece

The current [finite-product transform](../src/data/finite_product_chirplet.py)
declares chirp-modulated Fourier transforms on temporal axes and Haar on
spatial axes. Thus its current motion renders do not establish the requested
chirplet-only spatial representation. The new
[parametric codec](../src/data/parametric_chirplet_codec.py) uses chirplets on
every support axis; its first measured case is spatial image reconstruction.
Shared motion/audio learning and the remaining presentation atlas are still
to be measured. Existing production evidence retains its original basis
declaration.

The useful existing foundations are the shared coefficient boundary in
[header.py](../src/data/header.py), declared geometry and ragged sampled
fields, complete support selection, serialization order, production
embedding/unembedding, and bounded presentation/evaluation paths. Source
changes belong behind these shared owners. Channels remain value lanes;
the current eight-coefficient neural patch is distinct from logical grammar
digits or rows. The
[sequence specification](literal-metadata-coefficient-sequence-revision-plan.md)
and [metric authority](representation-ontology-and-metric-authority.md)
remain the production contracts.
# Measured GPT continuation of this plan

The typed FSQ8 grammar and encoder-free real-media corpus publisher now live in
`src/data/chirplet_token_grammar.py` (exported by `src/data/header.py`) and
`tools/publish_chirplet_gpt_corpus.py`. Chirplet analysis remains here; the GPT,
canonical DeepSeek Engram, sparse FFN, likelihood and gradient experiment is
documented in
[`dff_sparsify/docs/chirplet_engram_gpt_20260930.md`](/Users/mdot/dff_sparsify/docs/chirplet_engram_gpt_20260930.md).
The pilot finds a useful address-coarsening effect with unchanged fine labels,
but no additional fine-MoE benefit at its small data/compute scope. It includes
actual autoregressive code continuations and analytic renders. It does not yet
establish high-quality signal generation or a pretraining scaling law.
