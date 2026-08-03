# Exact text recoverability in the Haar/Morton training serialization

This study isolates data preparation from network behavior. It runs no DNN.
The authoritative spectral-autoencoding data module prepares the same dense
Haar coefficient documents, Morton chunks, chunk widths, and scale frames used
by the mixed dragon/text training configuration. Exact coefficient rows are
then removed under two policies and the retained coefficients are inverted at
the terminal export boundary.

The current value-blind policy emits a scale-major, Morton-minor prefix. The
comparison policy is an oracle foveated upper bound: it retains the
approximation frame, selects remaining rows by their exact coefficient energy,
and emits those selected rows in canonical scale/Morton order. This oracle is
not proposed as an encoder. It determines whether explicit learned support
events can improve coverage before another network is trained.

OCR is compared with OCR of the exact coefficient reconstruction, not only
with the source string. The configured pages are the subset of the 25 staged
training pages whose exact reconstruction already reaches at least 50% source
BPE recovery. This prevents an illegible source render from setting an
impossible codec target.

The same coefficient document is also scored with the existing
epsilon-conditioned Morton successor graph. Its conditional perplexity has
the existing narrow meaning: geometric mean inverse probability of ordered
four-bit successor-presence codes under
`P(mask_t | mask_(t-1), depth, epsilon)`. It is support-stream surprisal, not
a perceptual image score.

## Sparse causal serialization implied by the measurement

The corresponding non-oracle stream is a deterministic quadtree frontier:

1. A frame header declares field geometry, transform depth, rate, and epsilon
   policy.
2. The encoder's learned support head predicts one ordered four-bit successor
   mask for the current frontier node.
3. Arithmetic or entropy coding uses the learned epsilon-conditioned
   `P(mask_t | prefix, depth, epsilon)` distribution. The mask, not a dense
   support tensor, is transmitted.
4. Zero successors create no child node, embedding row, scatter index, or
   decoder query. Live successors are appended to the frontier in Morton
   order.
5. A reached leaf carries the corresponding coefficient-block payload. The
   decoder consumes the identical frontier events and therefore recovers the
   coefficient address without transmitting a dense absolute index.
6. Stopping after any completed event yields a causal VBR prefix. Raising
   epsilon prunes low-value subtrees. Both operations preserve coarse-to-fine
   frame order while allowing a fine, spatially localized branch to appear
   without paying for every preceding empty Morton leaf.

No descendant support matrix is materialized. Training can apply an STE or a
scheduled soft successor-mask distribution at the learned branch decision,
but deployment carries only branch events and live coefficient payloads. The
existing epsilon-PDF likelihood supplies a rate term in actual conditional
bits; its perplexity identifies support geometries for which the fitted policy
needs more calibration.

Empirical results and figure paths are recorded after execution in the
gitignored `figures/data_evidence/tinystories_haar_morton_prefix_recoverability`
directory.
