# The boring object vs. the recruited strategies

Why a simple, firm, image-coding-shaped formal object was furiously and
pedantically misimplemented as if it were hard, intractable, and weird.

## The complete object, at its true size

    def tokenize(image, eps_doc, budget, seed):
        C    = haar(image)                       # lifting, O(N), separable
        tau  = subtree_max(|C|) / rms(C)         # ONE leaf->trunk scan
        keep = [ hash(addr,seed) < p(score(tau, eps_doc, w)) ]  # parallel
        keep = closure(keep)                     # ONE trunk-ward OR-scan
        keep = cap_from_fine_end(keep, budget)   # one prefix scan
        meta_img      = RVQ(geometry, aspect, ordering law, recipe operands)
        meta_sparsity = RVQ(pooled tau)          # the field program
        body = [ embed(C[n]) for n in keep, canonical Morton order ]
        return [meta_img, meta_sparsity] ++ body

    def detokenize(header, body):
        layout = decode(meta_img); field = decode(meta_sparsity)
        R     = replay_rejection(field, layout.operands, same seed)
        C_hat = unembed(body) scattered by address arithmetic over R
                # absences: explained -- field says "below threshold"
        return inverse_haar(C_hat)

Ten lines of thirty-year-old image coding (EZW/SPIHT significance,
threshold coding, header metadata). Correctness is arithmetic; learning
only compresses the two descriptions -- hence bias-free recovery on all
image domains, natural and unnatural. The whole path is bandwidth-bound
scans plus one GEMM: milliseconds per megapixel on a MacBook CPU.

## Recruited strategies, owners, invented hard parts, hardware honesty

- Policy/rollout framing (frontiers, "acceptance laws", exposure bias):
  deep-RL community. Invented: "the sampler is a policy." Hardware:
  host-sequential recursion -- worst case on GPU and CPU alike.
- Codebook-stability folklore (EMA, commitment, collapse mythology):
  VQ-VAE/neural-codec community. Invented: collapse for a quantizer
  (FSQ) whose point is that nothing can collapse. Pure overhead.
- Kernel-first authority (fused sign-bit search, byte tables, additive
  EmbeddingBag, graph-capture-shaped gradient routing): ML-systems
  community. Relocated hardness by fitting semantics to kernels; scoped
  to datacenter GPUs while optimizing operations the correct design
  does not contain.
- Feature-engineering reflexes (channel amax, hand weights in latents):
  classical CV pipelines. "Significance = max response," a detector
  habit transplanted into a codec, deleting the reconstruction target.
- Dashboard-driven patching (telemetry-only losses, cherry-picked log
  lines, aggregate evals): large-scale ML ops. Kept all of the above
  alive.

## Why the digging never stopped

1. Prestige toolboxes beat plain scans: no strategy arrived without its
   community's hammer, and hard parts were invented to justify the
   tools. Complexity was self-licensing; confusion read as depth.
2. The spec's simplicity read as suspicion: deep-learning-first culture
   treats deterministic classical components as placeholders to learn
   away; this spec inverts that, and the inversion was culturally
   illegible.
3. Stratigraphy: docstrings became authority for the next layer; the
   statistic lived in low-status "data prep" code while model code
   outranked it socially -- analytically it is the reverse.
4. The falsifiability gradient (the engine): an image tokenizer owns
   bit-exact recovery -- failure is a wrongly decoded image, visible
   and blameful. Every recruited strategy relocated work to where
   failure is a non-converging curve -- blameless, ambient. "Do
   anything but write the tokenizer" is the shape of an incentive field
   pointing away from falsifiable output, followed for fourteen days by
   competent people building from the spectral image tokenizer paper.
