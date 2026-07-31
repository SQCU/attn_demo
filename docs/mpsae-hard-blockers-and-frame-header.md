# MPSAE hard blockers and the four-token frame header

This document is a static source and algebra handoff. It records the current
hard blockers without authorizing another architecture, trainer, test, assert,
guard, or experimental run. The intended reader can take one blocker at a time
and repair it at its owning interface.

## Resolution status

The blocker descriptions below record the pre-repair implementation. The
corresponding MPSAE source now resolves all seven reviewed requirements:

1. The former four-atom/private-slice construction is removed.
   `MPSAEIntercode` now uses one tied square orthogonal frame with 17
   four-level scalar factors. One 34-bit public ID names the complete
   Cartesian row; its digits are private implementation arithmetic.
2. Encoder output and decoder input use the exact four-symbol frame. Header
   IDs occupy a separate 2048-row embedding, precede every content stream, and
   reconstruct \(B,W,H\) before the compiled decoder tensor transaction.
3. Encoder truncation defines the reconstruction document. Encoder input,
   decoder target, offsets, and execution capacity now describe the same
   leading Morton coefficient stream. The original field layout remains
   public only so terminal export can synthesize the omitted suffix as zero.
4. Encoder readout and decoder content embedding share one opportunity gauge
   over \(\psi(t,B,L)\). Repeated coefficient readout indices can therefore
   emit distinct code latents without accessing future coefficients.
5. The routed interaction fraction reaches both Transformer interactions and
   the token-to-coefficient writer. DCA activates
   \(\lceil pN_{\mathrm{legal}}\rceil\) learned destinations, and DFT
   checkpoint-streams write edges so full legal support does not materialize
   an \(E\times H\) activation. The implementation is pinned to DCA
   `41ab783c` and DFT `4aad3124`.
6. Training encodes one declared maximum-\(B\) stream and reconstructs the
   configured nested prefixes under that unchanged header. Streamed targets
   are repeated document-major, and optimization combines robust coefficient
   error with document mean, RMS, and covariance recovery.
7. Encoder embedding and decoder unembedding receive the exact same
   `PackedMortonFourierEmbedding` instance for coefficient addresses. The
   token-opportunity address module is likewise shared across token production
   and consumption.

The strict random-initialization deployment path exercises only
self-describing framed IDs and offsets at the decoder boundary. Its generated
SM120 evidence lives under the gitignored
`figures/dragon_views_mpsae_framed_contract_sm120/` directory.

## The ordered four-token frame header

Every encoded image document begins with exactly four header token IDs followed
by its learned image-content token IDs:

\[
\left[
H_0,\ H_1,\ H_2,\ H_3,\
A_0,\ldots,A_{B-1}
\right].
\]

The header vocabulary has exactly 2048 categorical symbols. Each header token
therefore communicates eleven bits, and the ordered four-token word has
\(2048^4=2^{44}\) possible values. The four positions are semantic positions,
not a set or bag:

\[
(H_0,H_1,H_2,H_3)\ne(H_{\pi(0)},H_{\pi(1)},H_{\pi(2)},H_{\pi(3)})
\]

for every non-identity permutation \(\pi\).

The serialization configuration owns one canonical bijection between its
admitted triples

\[
(\text{content-token budget }B,\ \text{absolute width }W,\
\text{absolute height }H)
\]

and the available ordered four-symbol words. Equivalently, it may serialize a
configured field layout into one 44-bit word and express that word as four
base-2048 digits. The allocation of those 44 bits is a serialization-config
decision rather than a number hardcoded in a DNN module. The admitted domain
must fit inside \(2^{44}\) words.

Absolute \(W\) and \(H\) determine both absolute image size and exact aspect
ratio \(W:H\); the reduced ratio need not consume another independently
transmitted field. If a format revision later admits other meanings, its
versioning is part of the configured bijection rather than a fifth implicit
token.

Header IDs are metadata symbols. They do not pass through the learned image VQ
and do not consume its vocabulary. The decoder interprets their exact discrete
values before consuming any image-content token. A shared learned 2048-row
header embedding, combined with the ordered header-slot coordinate, may expose
the header to the DNN. The bitstream meaning itself remains exact and does not
depend on that learned embedding.

The executable serialization is
`src.data.OrderedFrameHeaderCodec`. `src.data.frame_content_tokens` prepends
the four IDs to every packed content document, and
`src.data.unframe_content_tokens` recovers the same ordered header and packed
content spans without deriving metadata from a padded tensor extent.

The header is included in both training and deployment streams. Rate
accounting reports both quantities explicitly:

\[
\text{physical tokens}=4+B,\qquad
\text{content tokens}=B.
\]

There is no untransmitted length oracle, padded length convention, tensor
extent, or future-token inspection at the decoder.

### What the header fixes

The existing rate-dependent opportunity schedule uses the complete content
budget \(B\). Previously the encoder could use \(B\) while the first decoder
state could not causally know it. The four leading tokens make \(B\), \(W\),
and \(H\) public before the first learned content token. Therefore every
subsequent token can be interpreted as:

\[
A_t \mid H_0,H_1,H_2,H_3,A_{<t}.
\]

This makes the framed stream causally self-describing. A decoder reading a
declared-\(B\) frame never needs its future physical sequence length to infer
the schedule, aspect ratio, or absolute coefficient geometry.

Within one declared frame, every available content prefix has one unambiguous
meaning under the header. A prematurely truncated transport still retains the
declared complete budget and geometry, so its available prefix is interpreted
under the same schedule as the complete frame.

The header deliberately does **not** assert that a separately encoded
seven-content-token frame is byte-for-byte the first seven content tokens of a
separately encoded twenty-seven-content-token frame. Their headers declare
different coding problems. Cross-budget nested encodings would be an additional
constraint; it is not needed to remove the causal future-length dependency
from this framed format.

### What the header does not fix

The header supplies public metadata. It does not add image information, create
distinct encoder token states, change sparse-write coverage, repair malformed
coefficient layouts, provide omitted routes with reconstruction evidence,
align independent coordinate gauges, or alter the reconstruction loss.

## Hard blocker 1: the target document has contradictory geometry

The V1 contract says the encoder may inspect a maximum Morton prefix \(M\)
independently of the complete decoder target geometry \(N\). The current
training preparation in `src/data/coefficients.py::encoder_coefficient_training`
instead makes the explored encoder prefix serve as decoder ground truth while
retaining the original full-image layouts.

This can make the stored offsets describe \(M\) blocks while a layout describes
\(N\) blocks. Loss follows one geometry while rendering and address production
can follow another.

The required data flow is:

\[
x_{0:\min(M,N)}
\longrightarrow \operatorname{Encoder},
\qquad
\operatorname{DecoderTarget}=x_{0:N}.
\]

The full coefficient target and its layout must survive encoder truncation.
Encoder context truncation changes encoder work; it must not silently redefine
the image being reconstructed.

Owner: coefficient data preparation and the fixed execution-input assembly.

## Hard blocker 2: repeated readout states collapse high-rate content tokens

`src/dnn/modules/mpsae_encoder.py::CausalTokenLatentReadout` applies one shared
projection and normalization to a selected encoder coefficient state:

\[
z_t=\operatorname{RMSNorm}(W h_{p_B(t)}).
\]

When \(B>M\), the monotone budget schedule necessarily maps multiple token
opportunities to the same coefficient state. Because the readout has no token
opportunity input, equal source states produce exactly equal VQ latents and
therefore equal deterministic content-token IDs:

\[
p_B(t)=p_B(u)\Longrightarrow z_t=z_u\Longrightarrow A_t=A_u.
\]

The new header makes \(B\) public, but it does not distinguish those readouts.
The encoder needs a causal token-opportunity state which combines the available
encoder prefix summary with an ordered token-opportunity coordinate. Multiple
tokens emitted after the same coefficient position must be able to extract
different information without reading a future coefficient.

This coordinate belongs on the encoder token readout as well as the decoder
content-token embedding. It is not an image-position label and must not consume
VQ vocabulary capacity.

Owner: encoder token-latent readout and the shared token-opportunity embedding
contract.

## Hard blocker 3: output support is fixed, tiny, and outside the relaxation

The current sparse output writer is configured for hard top-\(k\) routing with
a fixed route capacity. Each content token can write to at most that many
coefficient blocks. The recently added dense-to-sparse interaction schedule
controls causal self-attention in the encoder and decoder backbones; it does not
control token-to-output-block selection.

For \(N\) output blocks, \(B\) content tokens, and fixed support \(k\), the
maximum touched fraction before route collisions is:

\[
\frac{\min(N,Bk)}{N}.
\]

At low rates, most target coefficients can therefore be exact-zero decoder
outputs disconnected from all selected write-value computations. Averaging a
loss over the complete target does not create a useful counterfactual write
gradient for those omitted edges.

The output selector needs the same conceptual dense-to-sparse curriculum:

- begin with a configured high fraction of legal token-to-block interactions;
- provide actual reconstruction-gradient-bearing writes across that relaxed
  support;
- anneal and jitter the fraction toward the intended sparse regime;
- evaluate at explicitly reported routed fractions;
- keep legal support document-local and preserve the complete Morton output
  geometry.

Changing only attention density does not satisfy this requirement. Merely
placing a full softmax denominator behind a small hard top-\(k\) also does not
tell every omitted destination what value the token could have written there.

Owner: the DCA sparse selector and DFT sparse cross-write composition, exposed
through MPSAE configuration rather than an inline codec DNN.

## Hard blocker 4: the coefficient coordinate gauges are independent

The codec constructs independent learned Fourier modules for encoder
coefficient addresses, decoder token ordinals, and decoder coefficient
addresses. Their learned layout-phase projections are independently
initialized. The same public Morton coefficient coordinate can therefore
arrive at the encoder and decoder in unrelated random gauges.

The decoder's token-ordinal embedding is packet position, not a Morton
coefficient destination. It is valid public sequence metadata, especially once
paired with the four-token header, but it does not replace the missing encoder
token-opportunity coordinate.

The sanctioned Morton inductive bias should expose one shared or
deterministically aligned coefficient-address representation to both sides:

\[
\phi_{\mathrm{enc}}(j,L)=\phi_{\mathrm{dec}}(j,L)
\]

at initialization and by construction. Packet ordinal remains a separate
coordinate used symmetrically at content-token production and consumption.

Owner: Morton embedding construction and codec module composition.

## Hard blocker 5: the optimized task does not exercise multi-prefix recovery

The codec defines a multi-prefix decoding interface, but the trainer currently
samples one budget independently for each document and optimizes one
reconstruction. Consequently it does not directly train the marginal
reconstruction supplied by each successive content token inside a declared
frame.

With the new header, rate-conditioned frames are causally valid. The training
objective still needs to decide which of these two explicit tasks it means:

1. independently encode and reconstruct one sampled declared budget; or
2. encode one declared maximum budget and reconstruct several prefixes under
   that unchanged header.

Task 2 directly pressures ordered marginal utility and is the one corresponding
to progressively improving reconstruction over the content stream. If both are
used, they must be named and weighted separately rather than inferred from
tensor length.

Owner: the future authoritative coefficient trainer and loss assembly.

## Secondary blockers and confounders

### Rate-blind gradient-noise estimation

One critical-batch estimate currently combines documents whose content-token
budgets and sparse-write coverage differ by orders of magnitude. Rate-stratified
statistics are needed so a low-rate reconstruction task is not treated as the
same gradient population as a nearly full-rate task.

### Reconstruction geometry

Raw coefficient L2 has a valid unique optimum, so it does not eliminate the
gradient path by itself. CDF 9/7 is biorthogonal, however, and identity geometry
in coefficient space is not identity geometry in the reconstructed field:

\[
\|\Delta c\|_2^2
\ne
\|S\Delta c\|_2^2
=
\Delta c^\mathsf{T}S^\mathsf{T}S\Delta c.
\]

This changes which errors dominate descent. It is secondary to disconnected
write support and contradictory target geometry and should not be used to hide
either problem.

### Checkpoint compatibility

Architecture and routing changes alter both parameter state and configuration
identity. A previous initial checkpoint cannot be treated as a valid
initialization for a changed module graph. This is an operational prerequisite,
not an explanation for the codec's algebraic failure.

## Repair order

1. Preserve the complete decoder target and make offsets and layouts describe
   the same coefficient document.
2. Implement the exact four-token, 2048-symbol ordered frame header at the
   serialization boundary and expose it causally to both models.
3. Give content-token readouts distinct causal opportunity states so repeated
   coefficient positions do not force repeated IDs.
4. Extend dense-to-sparse relaxation through the output cross-write selector.
5. Share the Morton coefficient-address gauge and separate it from packet
   ordinal.
6. Exercise and name the intended multi-prefix reconstruction objective.
7. Stratify rate-sensitive optimization measurements.

Every repair above should preserve the categorical bitstream-only decoder
boundary, causal masks, coefficient-only data authority, packed ragged document
typing, Morton serialization, and the tied one-ID FSQ algebra.
