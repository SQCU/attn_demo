# Continuous Morton-causal Spectral Image Tokenizer

This implementation follows the encoder/decoder data flow of *Spectral Image
Tokenizer* (arXiv:2412.09607) without its vector quantizer.

For each coefficient document, the data module:

1. applies the orthonormal separable Haar transform;
2. treats the coarsest approximation as scale zero;
3. concatenates spatially corresponding horizontal, vertical, and diagonal
   detail patches at each subsequent scale;
4. emits the same number of spatial patches at every scale;
5. orders those patches by scale, then by Morton position within the scale.

The paper reference gives each scale its own patch embedding and output
projection because its raw patch width differs. The resolution-extensible
ablation instead uses fixed-width Morton chunks and ties projection parameters
by coefficient row type, as specified in
`docs/sit-high-resolution-sparse-scaling.md`. The transformer uses the paper's approximation/details
parameterization: approximation and detail rows have independent Q/K/V
projections, layer norms, and two-layer GELU MLPs, but participate in one
self-attention sequence. The attention output projection is shared.

The single authorized change is attention ordering. The paper's scale-causal
mask permits bidirectional interaction among all positions of the current
scale. Here the scale-major, Morton-minor sequence instead uses ordinary causal
self-attention. A state can read lower scales and earlier Morton positions in
its own scale, but cannot read a later position.

The initial paper-replication configuration used four scales and 64 Morton
positions per scale, giving exactly 256 continuous latent vectors per image.
Current coefficient-native configurations use independently ragged row counts
and explicit maximum context capacities. The center currently
contains no VQ, FSQ, BPE, support tree, router, or discrete token IDs. The
continuous encoder output is passed directly to the decoder.

The three configured input shapes have equal coefficient area but aspect ratios
1:4, 1:1, and 4:1. They remain independent packed documents with offsets; they
are not stacked or shape-bucketed.
