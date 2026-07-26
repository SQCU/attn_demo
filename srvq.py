# srvq.py -- support-conditioned residual vector quantization, as the CANONICAL tokenizer
# for the tinystories->latex-raster study.
#
# ============================================================================================
# PROVENANCE
# ============================================================================================
# This is a port of `SupportConditionedRVQ` from
#     /Users/mdot/dox/experiments/iji-arm-port/iji_model/model.py  (class at ~line 121)
# with its `ChannelConfig` (iji_model/config.py) and the srvq-v1 channel config
# (iji_model/configs/models/srvq-v1.json).  The design statement quoted from that module's
# docstring, which this port preserves:
#
#     "every round obtains fresh, normalized queries from the complete source support and
#      prior-round codes.  It never represents refinement by repeatedly subtracting
#      low-precision vectors from one latent.
#      Slots in one round are independent and execute together.  Round r may consume only
#      source support and explicitly-present codes from rounds < r.  This is a strict
#      round-causal dependency, not bidirectional attention and not a sentinel encoded in a
#      tensor payload."
#
# It is NOT subtractive residual VQ.  If you find yourself writing `latent = latent -
# selected`, you have reverted the thing this module exists to be.
#
# WHAT WAS KEPT, EXACTLY
#   * round-causal structure: round r cross-attends to the full support and to the code
#     vectors of rounds < r only.
#   * slots within a round are independent and computed in one batched op.
#     code_count == slots * rounds.
#   * per round: slot queries + round embedding -> cross-attend support (masked by
#     source presence) -> cross-attend prior code vectors (masked by code presence) ->
#     norm -> SwiGLU FF -> project to code_dimension -> norm.
#   * selection score `2*q.table - ||table||^2` (nearest neighbour up to a constant that is
#     identical across k for a fixed q, so argmax of this == argmin of ||q - table||^2),
#     with an optional additive `code_bias` for `categorical` selection.
#   * argmax / multinomial / teacher-forced selection.
#   * straight-through from the code query to the selected entry (see deviation 7).
#   * codebook_loss = ||selected - sg(q)||^2, commitment_loss = ||q - sg(selected)||^2,
#     both masked by presence and normalized by (present count * code_dimension).
#   * the presence prefix: an explicit variable code-depth curriculum drawn from
#     `prefix_depth_probabilities`.  This is the progressive/scalable property.
#   * codebook init normal(std=code_dimension**-0.5); slot/round embeddings normal(std=
#     width**-0.5).
#
# WHAT WAS CHANGED, AND WHY (every deviation is deliberate and config-visible)
#   1. `nn.MultiheadAttention` -> an explicit q/kv projection + F.scaled_dot_product_attention.
#      Mathematically the same thing for bias=False, dropout=0.0, batch_first=True,
#      need_weights=False (in-proj, SDPA, out-proj).  MHA's forward carries python branches
#      on `need_weights`/fastpath that are graph breaks under torch.compile(fullgraph=True),
#      and this repo's performance story is no-recompile static shapes.  See tests.
#   2. Losses are returned UNWEIGHTED.  The reference multiplies commitment_loss by
#      commitment_weight inside the module.  This repo's `pgptlformer.LossBundle` carries
#      `aux={name: (tensor, weight)}` and `total()` takes no arguments precisely so a weight
#      lives next to its term; pre-multiplying here would either double-apply the weight or
#      hide it from `LossBundle.scalars()`.  `SRVQOutput.loss_terms` is already in the
#      `{name: (tensor, weight)}` shape and splices straight into `LossBundle.aux`.
#   3. The presence prefix is quantized to ROUND boundaries.  The reference truncates at
#      any code POSITION; that alternative is DELETED, not defaulted-off.
#      Reason, and it is structural rather than cosmetic: slots within a round are
#      independent and computed jointly, so a mid-round cut declares some slots absent that
#      were produced by the same op as the slots kept.  Round boundaries are exactly the
#      cuts at which the round-causal dependency graph stays self-consistent -- round r' < r
#      never consumed anything from round >= r, so dropping rounds >= r leaves a computation
#      that is bit-identical to the one a shallower model would have run.  The reference
#      channels have code_count = 8 (slots=4, rounds=2), where a mid-round cut is a small
#      perturbation; here slots=32, so a mid-round cut would routinely mean half a round.
#      A mid-round cut is not a variant of this codec, it is an inconsistent one.
#   4. The support encoder is BIDIRECTIONAL, with no option to be otherwise.  The reference
#      `CausalSupportEncoder` is strict-causal because its source is a streamed time series.
#      An image is not streamed: the codec is not autoregressive over patches, and
#      left-to-right causality would forbid a patch from seeing the glyph it is part of.
#      `encoder_causal: true` was a config key and is DELETED.
#      NOTE this does not touch round-causality, which is over CODES and is preserved.
#   5. THERE IS NO LEARNED RECONSTRUCTION DECODER, and `decoder_layers` is deleted.  The
#      reference decodes code vectors back to samples with a cross-attention stack over
#      coordinate queries.  Here the codec's output is a SUPPORT in the wavelet basis and
#      the reconstruction is the inverse transform of the ground-truth coefficients on that
#      support -- see THE WAVELET FRONT END below.  A learned decoder would make the
#      reconstruction a function of the code vectors rather than of the coefficients they
#      point at, which is the other half of the support-vs-value question and not the half
#      this codec answers.
#   7. The straight-through is written `selected.detach() + (code_query - code_query.detach())`
#      rather than the reference's `code_query + (selected - code_query).detach()`.  Same
#      gradient exactly, same value in exact arithmetic, but in float `a + (b - a)` is not
#      `b` -- and the decode invariant needs the forward value to BE the table row, because
#      that is what `lookup` hands the decoder.
#   6. Repo idioms: `pgptlformer.getnorm` for every norm (so `norm` is a config key drawn
#      from the same NORM_KINDS table as the trunk), `pgptlformer.swiglu` for the FF
#      activation with the same fused single-matmul up/gate projection the trunk uses,
#      and `config_utils` value-reads throughout.
#
# ============================================================================================
# WHAT THE CODEC CONSUMES, AND WHAT IT IS MEASURED AGAINST
# ============================================================================================
# THE IMAGE IS THE JPEG XL q90 DECODE.  data/prepare_tinystories_jxl.py composites a
# continuous-tone RGB page (see image_arms.py: three augmentation arms, linear-light
# compositing, 8-bit sRGB), hands it to cjxl -q 90, and stores the DECODE.  The pre-encode
# float buffer is a local inside the compositor and dies when it returns, so there is no
# lossless raster anywhere in this pipeline and no metric in this file may reference one.
# This codec's input is that decode, in [0, 1], shape [B, page_h, page_w, channels].
#
# THERE IS ONE RECONSTRUCTION OBJECTIVE: mean squared error against those samples.  Its
# telemetry is RMSE in 8-bit code values (`srvq/recon_rmse8`) and the PSNR that follows
# from it -- the same two numbers image_arms.render_page reports for the q90 round trip
# itself (`q90_rmse` / `q90_psnr`), so the codec and the reference codec are quoted on one
# scale and a comparison is arithmetic rather than translation.
#
# ============================================================================================
# THE WAVELET FRONT END -- what the codec actually chooses
# ============================================================================================
# THE SPECIFICATION, verbatim:
#
#     "given a pre-transformation into wavelet basis function coefficients, use an internal
#      codebook which recovers a sparse subset of ground-truth wavelets, such that the most
#      energy -- and the most image-semantic content -- is recovered at any level of imposed
#      sparsity."
#
#     q90 decode --W--> coefficients --SRVQ--> sparse support --W^-1--> reconstruction
#
# THE TRANSFORM IS CDF 9/7, and it is not a config key.  ITU-T Rec. T.800 (08/2002) |
# ISO/IEC 15444-1:2002 -- the JPEG 2000 core coding system -- offers exactly two
# transformations (Table A.20: "9-7 irreversible filter" / "5-3 reversible filter").
# Clause 3.4 names the 9-7 pair; clause 3.52 defines "irreversible" as a process that
# "disallows lossless recovery ... can only lead to lossy compression", and G.2's note that
# the irreversible component transformation "may only be used for lossy coding" is the same
# split on the colour side.  We are lossy at q90, so we take the lossy-mode filter.  Its
# forward lifting steps are F.4.8.2 (1D_FILTD 9-7I) and its lifting parameters are Table
# F.4, which is where wavelets.CDF97_ALPHA..CDF97_K come from verbatim.  `wavelets.py`
# implements that transform and takes no family argument, so there is nothing to ablate.
#
# THE BITSTREAM IS THE CODE INDICES.  THAT IS THE ENTIRE BITSTREAM.  A CODE IS AN ATOM:
# entry k of (round r, slot s) decodes to a POSITION and an AMPLITUDE, both functions of that
# entry's vector and of nothing else, and a token is an index into that dictionary.  Nothing
# rides alongside: no values, no block exponents, no side channel of any kind.  The rate is
# code_count * log2(codebook_size) and `rate_bits_per_page` has no second term to add.
#
# THIS IS THE WHOLE POINT, so it is stated as the two traps it replaces, because both looked
# like careful engineering and both were the same mistake.
#
#   TRAP 1: RETAIN THE GROUND-TRUTH COEFFICIENT AT EACH SELECTED POSITION.  "The values are
#   the true values" reads as faithful and is not.  A float32 coefficient carries an 8-bit
#   exponent, so keeping it spends 8 bits of per-coefficient dynamic range that no rate
#   accounting ever charged for -- a per-coefficient scale smuggled through a mantissa.  It
#   made the magnitude side of the problem disappear instead of be learned; the values were
#   78% of the rate; and the top-k null it implied needed 31,642 float32 coefficients to
#   match q90, which is a strawman because no codec stores float32 coefficients.
#
#   TRAP 2: DELETE THE MANTISSA AND ADD A SHARED-SCALE FIELD.  Quantize the amplitudes to
#   fp4 (E2M1) and put the dynamic range in per-block E8M0 exponents, MX-style.  This is the
#   SAME side channel with better paperwork: 1,264 bits of the 3,568 -- 35% of the rate --
#   spent re-supplying magnitude in parallel.  Two things make it wrong here rather than
#   merely expensive:
#     * MX's block exponent is the right design for a tensor with NO DICTIONARY.  It is what
#       nvfp4 is for -- activations and weights, where nothing learned can absorb the range.
#       This codec has a dictionary per (round, slot), the round index already carries the
#       band's characteristic magnitude, and the atom carries the rest: a large-amplitude
#       atom and a small-amplitude atom are two different entries, and choosing between them
#       is what the index already pays log2(codebook_size) bits for.  The field expressed,
#       in a per-image channel, what the codebook expresses for free -- and codebook entries
#       are model weights, amortized over the corpus and transmitted zero times.
#     * WHICH ATOM IS CHOSEN IS LEARNED; a block exponent is a fixed `amax` over 32
#       elements.  Half the amplitude information in a supposedly learned sparse coding space
#       would have been decided by a heuristic nobody chose.
#   Quantizing the STORED entries to fp4 was the same error one level down: fp4 binds what is
#   TRANSMITTED, and what is transmitted is an index, already discrete and already
#   log2(codebook_size) bits.  Constraining the stored values reduced the bitstream by zero
#   bits and then needed a 1,264-bit field to undo.  Codebook entries live at whatever
#   precision the model trains in.
#
# IF THE DICTIONARY CANNOT SPAN THE RANGE, THAT IS A CAPACITY FINDING and it is reported as
# one.  The remedies are more entries or per-round specialization -- both of which are in the
# declared search dimensions -- and NOT a side channel under a new name.  A trap worth
# naming for whoever trains this first: at initialisation every round's entries are drawn
# from one distribution, while LL_7 coefficients are orders of magnitude larger than the
# finest detail band's, so early descent is dominated by the coarse rounds.  Per-round
# magnitude is a thing the dictionary has to LEARN, which is the point; a data-dependent
# initialisation would be the side channel again, wearing an init's clothes.
#
# ============================================================================================
# THE DECODE INVARIANT.  This one is load-bearing; if it breaks, this is not a codec.
# ============================================================================================
#     THE DECODER READS THE TOKEN STREAM AND FIXED SHARED PARAMETERS.  IT READS NOTHING
#     DERIVED FROM THE IMAGE BEING DECODED.
#
# Shared parameters -- the codebooks and the four key tables -- are legitimate, in exactly
# the way a JPEG quantization table is: they ship with the decoder, they are the same for
# every page, and they cost nothing per page.  Anything computed FROM THIS PAGE at decode
# time is an oracle, and a codec with an oracle is a saliency map with a rate attached.
#
# WHAT ENFORCES IT, structurally rather than by docstring:
#   * `decode_from_code_tokens(code_tokens)` takes the ids and nothing else.  There is no
#     coefficient plane, no scale plane, no encoder call and no ground truth in its
#     signature or its body, and there is nothing left one could be smuggled in as.
#   * it reaches the codebook through `SupportConditionedRVQ.lookup`, which is a GATHER on
#     the parameter table by id.  The round loop -- the part that cross-attends the complete
#     source support and the prior codes -- is ENCODER-SIDE ONLY.  That attention is how a
#     slot decides WHICH id to emit; once the ids exist, decoding is a table lookup and a
#     sum, so the question "what do later rounds attend to when there is no source" does not
#     arise: at decode time no round attends to anything.
#   tools/describe_study.py demonstrates it rather than asserting it: encode a batch, decode
#   the ids alone, and check the reconstruction is identical.
#   tests/test_study_description.py holds that check, because the failure mode is invisible
#   in every rate and distortion number -- they all look BETTER.
#
# ============================================================================================
# THE CAPACITY CEILING -- what 2,304 bits can and cannot say
# ============================================================================================
# Naming an ARBITRARY 256 of 98,304 positions costs log2 C(98304, 256) = 2,561 bits, BEFORE
# any amplitude at all.  The whole bitstream is 256 * log2(512) = 2,304 bits, amplitudes
# included.  It is 257 bits under the address-only floor, and that is not an accounting
# error: THIS CODEC CANNOT EXPRESS AN ARBITRARY SUPPORT, and the rate is exactly the size of
# what it can express.
#
# The stream space and the reconstruction space are the same size by construction.  There
# are codebook_size^code_count = 512^256 = 2^2304 distinct token streams, each decoding to
# one reconstruction, so 2,304 bits is not an estimate of the addressing cost -- it IS the
# addressing cost, and the budget closes as an identity rather than as an inequality.  What
# the 257-bit gap says is how hard the restriction bites: the codec reaches 2^2304 of the
# roughly 2^2561 possible supports, about one in 2^257 of them, and each one it reaches
# arrives with its amplitudes already fixed by the dictionary.
#
# WHAT ONE CODE ADDRESSES, exactly: ONE coefficient position -- (channel, band, row, column)
# inside its own round's bands -- and ONE amplitude to place there.  Not a vector of
# coefficients, not a region, not an offset.  Slot s of round r has its own dictionary of
# `codebook_size` entries, so it can place its atom at one of at most `codebook_size`
# positions, and a round of `slots` slots can reach at most slots * codebook_size of its
# n_r positions and can occupy at most `slots` of them at once.
#
# So the ceiling is real and it is worst at the fine scales.  With slots=32 and K=512 the
# finest round can ever reach 16,384 of its 73,728 positions -- 22% -- and the coarse rounds
# reach all of theirs several times over.  THIS IS THE INTERESTING PROPERTY OF THE WHOLE
# APPROACH, not a defect to be engineered around: a learned dictionary buys its cheap
# addressing by being able to point only where it has learned to point, and the price is
# paid in distortion.  `SRVQCodec.addressing()` is that arithmetic and
# `SRVQCodec.reachable_positions()` is how much of it the built model actually uses (the
# dictionary's entries may collide on a position, and at initialisation they do);
# tools/describe_study.py prints both beside the rate so a reader checks the budget instead
# of trusting a total.
#
# ============================================================================================
# ROUNDS ARE SCALES, and that now does double duty.  `rounds == levels + 1`: round 0
# selects within LL_n, round r within the (LH, HL, HH) triple at decomposition level r,
# coarse to fine, and every coefficient of the Mallat plane belongs to exactly one round
# (wavelets.level_map is that addressing).  So (i) truncating after round d IS the d-th
# sparsity level, which is the property `prefix_depth_probabilities` was already assuming
# and could not have, because an unordered set has no d-th anything; and (ii) the round
# index is WHERE THE CROSS-SCALE DYNAMIC RANGE LIVES.  CDF 9/7 coefficient magnitudes span
# orders of magnitude between LL_7 and the finest detail band and fp4 spans a factor of 12;
# the shared scales absorb the between-band range so that fp4 only ever has to carry the
# shape within a block.  The round-causal structure is untouched: round r still draws fresh
# queries from the COMPLETE support and from present codes of rounds < r, and nothing
# subtracts a rounded vector from a latent.
#
# HOW A CODE BECOMES AN ATOM.  The selected codebook vector is matched against four small
# learned key tables -- channel, band (approx | LH | HL | HH), row, column -- and the
# position is the argmax of the sum of the four inner products.  The score is additive over
# the four axes, so the joint softmax over the round's positions FACTORISES into four
# independent softmaxes and the joint argmax factorises into four independent argmaxes;
# that is what makes selecting one position out of the finest round's 73,728 an outer
# product of a 3-, a 3-, a 64- and a 128-way softmax instead of a 73,728-way one.  A single
# position is still freely addressable, which is all a slot needs.  The AMPLITUDE is a
# linear readout of the same vector, quantized to E2M1.  Both are functions of the entry
# and of nothing else, so a decoder holding the tables reconstructs the atom from the id.
# Two slots landing on one position ADD, which is what a dictionary of atoms does.
#
# HOW IT GETS A GRADIENT.  Straight-through, once and nowhere else: the position field's
# forward value is the hard one-hot outer product and its backward is the soft one, so every
# position in the round receives gradient in proportion to what sits there.  The amplitude
# needs no relaxation -- it is continuous.  There is no temperature and there is no
# anti-collapse machinery.
#
# THE NULL: TOP-k BY MAGNITUDE.  A linear codec keeps the largest coefficients, it costs
# nothing, and a learned sparsifier is only interesting if it beats that at equal sparsity.
# Nothing quantizes the null and nothing quantizes the codec's amplitudes, so the two differ
# in exactly one thing: WHICH coefficients each one keeps.  Every forward computes it at the
# same per-round budget (`srvq/null_rmse8`, `srvq/null_psnr`, `srvq/null_energy_frac`).  It
# is a DISTORTION reference and not a rate reference -- pricing it would need a value
# precision, which is the question the dictionary answers by not asking it.  It is not an arm
# and it is not in the objective; it is the zero of the scale.
#
# MATCHED DISTORTION, NOT MATCHED RATE.  The comparison against JPEG XL is: hold q90's
# distortion, and count the bits each codec spends to reach it.  Rate is the RESULT.  Both
# codecs are quoted as RMSE in 8-bit code values against their own input -- q90's is
# image_arms.render_page's `q90_rmse`, the codec's is `srvq/recon_rmse8`.
#
# tools/describe_study.py renders real q90 pages, measures q90's bits and RMSE on them, and
# reports the SUPPORT SIZE at which the null reaches that distortion together with the
# address-only information floor log2 C(N, k) for a support that size.  It multiplies nothing
# by an invented value width, so that number is a LOWER bound on any codec that transmits its
# support explicitly -- if this codec's rate sits above it, the dictionary has bought
# nothing.
#
# THE THREE RECONSTRUCTION DOMAINS, AND WHAT IS ACTUALLY AVAILABLE.  The specification asks
# for a Wasserstein reconstruction metric over pixels, an SDF fit and an SVG fit.  Only the
# PIXEL domain is defined for the corpus as it exists.  The dragon arm's field is built from
# a signed distance transform and its polyline is genuine vector data, but neither is
# retained past image_arms.render_page; the checkerboard arm has no outline and no
# distance function to be the ground truth of; only the subpixel arm has real glyph
# outlines, upstream in LaTeX, and the pipeline throws them away at rasterisation.  So an
# SDF or SVG target here would be a fit to the reconstruction's own rasterisation wearing
# the name of a ground truth, and it is not built.  What is built is the pixel-domain
# Wasserstein-1 (`srvq/recon_w1_8`), exact because a 1-D W1 between two equal-size
# empirical samples is the mean absolute difference of their sorted values.  It is blind to
# where a sample sits, which is exactly why it is reported beside RMSE and not instead of
# it.
#
# WHAT WAS DELETED, 2026-07-25, AND WILL NOT COME BACK.  The previous corpus was a 1-bit
# PBM raster from `pdftoppm -mono`, bit-packed 16 bytes/row x 30 rows into 480 tokens at
# ids 256..511.  That is a LOSSLESS RASTER ENCODING, so everything that hung off it was
# measuring a bit-packing and not an image: `ink_pos_weight`, the BCE-with-logits
# reconstruction term, its ln(pos_weight) decision threshold, `predict_ink`, bit-error
# rate, ink recall, ink precision, ink F1, `unpack_image_tokens`,
# `pack_bits_to_image_tokens`, `validate_raster_batch`, `decode_to_image_tokens`, and the
# 30x1 full-height column tiling those measurements chose.  Deleted, not deprecated.  Every
# codebook-utilization number and every SimVQ arm this header used to report was measured
# on that corpus and is therefore void; it has been removed rather than restated with a
# caveat, because a caveated number is a number somebody will quote.
#
# THE TILING IS THE RENDERER'S PATCH, NOT A CHOICE.  `patch` is a single square edge, and
# image_arms.PATCH fixes it at 16: 16 px is 2 DCT blocks at the corpus's page size, and a
# 256x128 page is 16x8 = 128 patch tokens of 16*16*3 = 768 samples each.  The
# `tile_height`/`tile_width` pair it replaces existed to express non-square tiles, which
# existed to express a glyph-shaped prior on a 1-bit raster.  There is no such prior here.
# The tiling now runs over the MALLAT PLANE rather than the raster: the transform is a
# change of basis and not a change of size, so the patch grid is unchanged and each token
# carries a 16x16x3 window of coefficients instead of samples.
#
# THE RATE IS the token stream and nothing else, and it is the RESULT of holding q90's
# distortion,
# never a constraint imposed on the codec.  tools/describe_study.py puts the codec's bits
# per page beside q90's measured bits per page on the same images and reports both
# distortions; whether the codec wins, loses or ties there is a finding.
#
# ============================================================================================
# HOT PATH RULES (this repo's, and they are enforced by tests)
# ============================================================================================
#   * Every shape is static.  The round loop is a python `for` over a construction-time int,
#     so it unrolls at trace time; there is no data-dependent shape anywhere.
#   * No `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize()`, and no python branch
#     on a tensor value in any forward path.  Every check that could be a hot-path assert
#     lives in `__init__` (shapes, config coherence).
#   * Telemetry returns device tensors.  Nothing is formatted, nothing is synced; the caller
#     hands them to loader.DeferredScalarLog like every other scalar in this repo.
#
# ============================================================================================
# INTEGRATION -- where each seam landed, and the one thing that is subtle
# ============================================================================================
# WIRED.  This section was written before the wiring and is kept as the contract; each seam
# now names the code that satisfies it, and the two places where the plan was wrong are
# marked CORRECTION rather than quietly rewritten.
#
# 0. THE SUBTLE ONE, first, because it changes what a "target" is.
#    Under the analytic tokenizer the decoder targets were a COLUMN OF THE NPZ.  Under SRVQ
#    they are a FUNCTION OF THE MODEL'S OWN PARAMETERS, recomputed every step: the codec
#    encodes the raster and argmaxes, and those ids become `targets` / `decoder_input_ids`.
#    Three consequences the wiring must not paper over:
#      * `targets` are int64 ids from an argmax, so NO gradient flows from the main CE back
#        into the codec through them.  The codec is trained ONLY by its own three terms
#        (`srvq_recon`, `srvq_codebook`, `srvq_commit`).  That is what joint end-to-end
#        means here, and it is not the same as "the CE trains the tokenizer".
#      * the label set therefore DRIFTS while the trunk learns to predict it.  Main CE is
#        comparable between the two arms of this study (both drift identically at a fixed
#        seed) but is NOT comparable to any analytic-tokenizer run.
#      * the codec forward must run under the same autocast region as the trunk, and its
#        parameters must be in the optimizer.
#    WIRED: `SRVQCodec.build_decoder_stream` builds the row (rolled-in pad, codes, eos,
#    trailing pad -- the layout mtp_head's masks assume), `pgptlformer.forward_t5` calls it
#    before anything reads `decoder_input_ids`, and the codec is a SUBMODULE of
#    PGPT_Lformer, so it is inside the same autocast region and the same compiled graph and
#    its parameters are in model.parameters() by construction.
#
#    CORRECTION, not anticipated here: with the presence-prefix curriculum on, the target
#    row must be TRUNCATED to the drawn depth.  Rounds past the draw were computed but
#    declared absent -- their scales contributed nothing to the support and neither loss saw
#    them -- so their argmax ids are not the ids a full-depth encode would produce, and
#    training the trunk on them is training it on noise.  `build_decoder_stream` takes
#    `active_codes` for exactly this and puts the eos at the end of the drawn prefix.
#
# 1. loader.py -- Hyperparameters.model_config gains `"srvq": None`, so that
#    tests/test_config_schema.py's schema/dataclass equality still holds once
#    srvq_schema.SRVQ_MODEL_KEY is installed (see srvq_schema.py's header for that half).
#    WIRED, and the configs moved up into configs/ in the same commit.
#
# 2. loader.py -- the batch has to carry the IMAGE.  the corpus npz stores `img`
#    [N, page_h, page_w, 3] uint8 (the q90 decode); `srvq.samples_from_uint8(img)` ->
#    [B, page_h, page_w, 3] float in [0, 1] is static-shape and sync-free, so it can be
#    called on the batch as it arrives.  there is no one-time raster validation any more:
#    the old one checked that every token lay in the 256..511 byte range a bit-packing
#    needed, and uint8 samples have no such convention to violate.
#
# 3. pgptlformer.py -- `forward_t5` builds `aux` (see LossBundle) as:
#        aux = {}
#        if z_loss is not None:   aux["z"]   = (z_loss, self.z_loss_coefficient)
#        if mtp_loss is not None: aux["mtp"] = (mtp_loss, self.mtp_head.alpha)
#    SRVQ adds three entries, already in that exact shape and ALREADY CARRYING THEIR OWN
#    WEIGHTS, so the merge is one line and cannot drop or double-apply a weight:
#        aux.update(srvq_out.loss_terms)
#    The names are `srvq_recon`, `srvq_codebook`, `srvq_commit`.  `main` stays the pure
#    decoder CE over code ids -- nothing here is ever folded into it.
#    WIRED, as exactly that one line.
#
# 4. loader.py -- logging.  `LossBundle.scalars()` will now emit `srvq_recon_loss`,
#    `srvq_recon_weighted`, `srvq_codebook_loss`, ... automatically, so LOG_KEYS just needs
#    the names appended.  The utilization telemetry is separate and is NOT part of the
#    bundle: `SRVQOutput.telemetry` is a dict of detached device tensors keyed `srvq/...`;
#    the scalar-valued ones (`srvq/util_frac`, `srvq/perplexity`, `srvq/dead_codes`,
#    `srvq/batch_perplexity`, `srvq/recon_bit_error`, `srvq/recon_ink_recall`,
#    `srvq/recon_ink_precision`, `srvq/active_code_frac`) go straight into
#    DeferredScalarLog; the per-round and per-slot tensors (`srvq/util_frac_slot`,
#    `srvq/perplexity_slot`, `srvq/dead_codes_slot`, `srvq/batch_perplexity_slot`,
#    `srvq/util_frac_round`) are [rounds, slots] / [rounds] and want the array logger.
#    WIRED.  The split is `SRVQCodec.TELEMETRY_SCALAR_KEYS` / `TELEMETRY_ARRAY_KEYS`, so
#    the trainer routes by name and never inspects a shape per step, and a test asserts the
#    two tuples partition an actual forward's telemetry with the declared ranks.  There was
#    no array logger: `loader.DeferredArrayLog` is one, on the same deferred-pinned-copy
#    discipline as DeferredScalarLog, writing logs/<run>/srvq_telemetry.npz every
#    `srvq_array_log_every` steps (0 = off).  The telemetry crosses the forward boundary in
#    a new `LossBundle.telemetry` field -- the alternative was widening the forward's
#    return arity or stashing tensors on a module across a torch.compile boundary.
#
# The presence-prefix draw is the trainer's call, once per step, outside the compiled
# region: `active = codec.sample_active_codes(batch, device=device)`, passed as
# `active_codes=`.  Omitting it means "every code present", which disables the curriculum.
#    WIRED as the top-level hyperparameter `srvq_prefix_curriculum` (default true).  The
#    handle the trainer draws from is taken BEFORE torch.compile so the multinomial runs
#    eagerly; validation always encodes at full depth, so the val number does not move with
#    a random depth.

from __future__ import annotations

import dataclasses
import math
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config_utils import ConfigError, cfg_choice, cfg_get
from pgptlformer import NORM_KINDS, getnorm, swiglu
from wavelets import band_slices, from_mallat, max_levels, to_mallat, wavedec2, waverec2

__all__ = [
    "SELECTION_KINDS", "WAVELET_FAMILY", "QuantizedCodes", "SRVQOutput",
    "SupportConditionedRVQ", "SRVQCodec", "samples_from_uint8",
]

SELECTION_KINDS = ("nearest", "categorical")

# The NAME of the transform `wavelets.py` implements, for the things that report what the
# codec is.  It is a label, not a switch: `wavelets.py` has one transform and takes no
# family argument, and there is no config key.
# PROVENANCE: REFERENCE -- ITU-T Rec. T.800 (08/2002) | ISO/IEC 15444-1:2002, Table A.20,
# which lists the two transformations a JPEG 2000 codestream may declare: "9-7 irreversible
# filter" and "5-3 reversible filter".  Clause 3.4 names the 9-7 pair and clause 3.52
# defines irreversible as "disallows lossless recovery ... can only lead to lossy
# compression".  The corpus is lossy (cjxl -q 90), so the lossy-mode filter is the one.
WAVELET_FAMILY = "cdf97"

# ============================================================================================
# corpus npz -> codec input.  LOADER SIDE, not the hot path.
# ============================================================================================

def samples_from_uint8(img: torch.Tensor) -> torch.Tensor:
    """[N, page_h, page_w, channels] uint8 sRGB (the corpus's `img`, i.e. the q90 decode)
    -> the same shape in float32 [0, 1].

    THE WHOLE ADAPTER.  It is a divide.  It is written down as a named function anyway so
    that there is exactly one statement of what "the image" is on the way into the codec,
    and so the [0, 1] convention the MSE term assumes is asserted in one place instead of
    being an unwritten agreement between the loader and the loss.

    Static shape, no host sync, no branch on a tensor value, so it is safe inside a
    compiled step.  It does NOT convert out of gamma sRGB: the codec models the stored
    8-bit sRGB samples, which are what the corpus contains and what q90 was measured on.
    Converting to linear light here would put the reconstruction error on a different
    scale from image_arms' q90_rmse and make the two uncomparable."""
    return img.to(torch.float32) / 255.0


# ============================================================================================
# dataclasses
# ============================================================================================

@dataclasses.dataclass(frozen=True)
class QuantizedCodes:
    """Dense device view accompanied by explicit code-position presence.

    Field-for-field the reference's QuantizedCodes, with `code_vectors` added (the selected
    table rows WITHOUT straight-through, which is what the codes-only decode path needs)."""
    codes: torch.Tensor                     # [B, rounds, slots] int64
    present: torch.Tensor                   # [B, rounds, slots] bool
    logits: torch.Tensor                    # [B, rounds, slots, codebook_size]
    queries: torch.Tensor                   # [B, rounds, slots, code_dimension]
    selected_vectors: torch.Tensor          # [B, rounds, slots, code_dimension]
    straight_through_vectors: torch.Tensor  # [B, rounds, slots, code_dimension]
    codebook_loss: torch.Tensor             # scalar, UNWEIGHTED
    commitment_loss: torch.Tensor           # scalar, UNWEIGHTED


@dataclasses.dataclass(frozen=True)
class SRVQOutput:
    """Everything one codec step produced, with the loss terms already in LossBundle shape.

    `loss_terms` is `{name: (tensor, weight)}` and is spliced directly into
    `pgptlformer.LossBundle.aux`.  It is NOT a total; nothing here is pre-weighted, and
    there is deliberately no field called `loss`.  See LossBundle's docstring for the
    incident that arrangement exists to prevent."""
    quantized: QuantizedCodes
    code_tokens: torch.Tensor                        # [B, code_count] int64 vocab ids
    code_present: torch.Tensor                       # [B, code_count] bool
    coefficients: torch.Tensor                       # [B, channels, page_h, page_w] Mallat
    support: torch.Tensor                            # [B, channels, page_h, page_w] in [0,1]
    reconstruction: torch.Tensor                     # [B, page_h, page_w, channels] samples
    loss_terms: Mapping[str, Tuple[torch.Tensor, float]]
    telemetry: Mapping[str, torch.Tensor]            # detached device tensors


# ============================================================================================
# building blocks
# ============================================================================================

class _SwiGLUFeedForward(nn.Module):
    """The trunk's FF, verbatim in structure: ONE fused up/gate matmul, then swiglu, then
    the down projection.  (pgptlformer.vit22_tformer builds exactly this pair around
    `dense_swiggy`; the reference SRVQ's `SwiGLU` module is the same computation written as
    two named projections.)"""

    def __init__(self, width: int, multiplier: int):
        super().__init__()
        hidden = width * multiplier
        self.fused_denseproj_in = nn.Linear(width, hidden * 2, bias=False)
        self.swiggy = swiglu()
        self.denseproj_out = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.denseproj_out(self.swiggy(self.fused_denseproj_in(x)))


class _Attention(nn.Module):
    """Multi-head attention as in-proj -> SDPA -> out-proj.

    Deviation 1 from the port notes: this is `nn.MultiheadAttention(bias=False,
    dropout=0.0, batch_first=True, need_weights=False)` written out, so that
    torch.compile(fullgraph=True) captures it without a graph break.

    `key_mask` is [B, S] bool with True = REAL KEY (i.e. the complement of torch's
    `key_padding_mask`), broadcast to SDPA's bool attn_mask convention where True means the
    element takes part.  Callers must guarantee no row is fully masked; SupportConditionedRVQ
    does, structurally -- see the note on `_prefix_presence`.

    The mask is handed to SDPA as [B, 1, 1, S] and BROADCAST, never expanded to
    [B, H, Q, S].  That is not a style preference: see lint_mask_traffic.py.  The decoder's
    cross-attention at B=256, H=8, Q=128, KV=320 would be 83,886,080 bools = 83.9 MB per
    layer per step materialized, against 81.9 KB broadcast -- 1024x -- and it would buy
    nothing, because the mask does not vary along either the head or the query axis."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ConfigError(f"srvq width ({width}) must be divisible by heads ({heads})")
        self.width, self.heads, self.head_dim = width, heads, width // heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.kv_proj = nn.Linear(width, width * 2, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, query, memory, key_mask=None):
        b, q_len, _ = query.shape
        q = self.q_proj(query).reshape(b, q_len, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(memory)
        k, v = kv.chunk(2, dim=-1)
        s_len = memory.size(1)
        k = k.reshape(b, s_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, s_len, self.heads, self.head_dim).transpose(1, 2)
        # [B, 1, 1, S], broadcast by SDPA. never .expand()-ed -- see the docstring.
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(b, q_len, self.width)
        return self.out_proj(out)


class _SupportEncoder(nn.Module):
    """Support encoder over patch tokens.  Reference: `CausalSupportEncoder`.

    Deviation 4: BIDIRECTIONAL, with no option to be otherwise.  The reference is
    strict-causal because its source is a streamed time series; an image is not streamed,
    and left-to-right causality over patches would forbid a patch from seeing the glyph it
    is part of.  `encoder_causal` was a config key and is deleted, not defaulted-off.
    Round-causality -- which is over CODES, in the quantizer -- is untouched."""

    def __init__(self, *, tokens, features, width, heads, layers, ff_mult, norm_kind):
        super().__init__()
        self.tokens, self.width = tokens, width
        self.input_projection = nn.Linear(features, width, bias=False)
        self.positions = nn.Parameter(torch.empty(tokens, width))
        self.attn = nn.ModuleList(_Attention(width, heads) for _ in range(layers))
        self.attn_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.ff = nn.ModuleList(_SwiGLUFeedForward(width, ff_mult) for _ in range(layers))
        self.ff_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(layers))
        self.final_norm = getnorm(norm_kind, shape=width)
        nn.init.normal_(self.positions, std=width ** -0.5)

    def forward(self, source, source_present):
        # source [B, tokens, features]; source_present [B, tokens] bool, True = real token.
        x = self.input_projection(source) + self.positions.unsqueeze(0)
        # [B, 1, 1, S], broadcast. the mask does not vary along the query axis and there
        # is no longer any arm in which it could; see lint_mask_traffic.py.
        mask = source_present[:, None, None, :]
        for attn, an, ff, fn in zip(self.attn, self.attn_norms, self.ff, self.ff_norms):
            h = an(x)
            x = x + _masked_self_attn(attn, h, mask)
            x = x + ff(fn(x))
        return self.final_norm(x)


def _masked_self_attn(attn: _Attention, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """self-attention with an explicit [B, 1, S, S] boolean mask (True = may attend).

    Split out of `_Attention` because `_Attention.forward` takes a KEY mask, which cannot
    express the causal case; both share the same projections."""
    b, s, _ = h.shape
    q = attn.q_proj(h).reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    k, v = attn.kv_proj(h).chunk(2, dim=-1)
    k = k.reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    v = v.reshape(b, s, attn.heads, attn.head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return attn.out_proj(out.transpose(1, 2).reshape(b, s, attn.width))


def _prefix_presence(*, batch, positions, device, active_codes):
    """Explicit nested-prefix presence, [B, positions] bool.

    Reference: `_explicit_prefix_presence`.  `active_codes` is an integer [B] tensor of
    code-position counts; position i is present iff i < active_codes[b].

    INVARIANT relied on downstream: active_codes >= 1 for every row, so round 0 always has
    at least one present slot, so the prior-code attention at rounds >= 1 never sees a fully
    masked key row.  A fully masked softmax row is NaN -- this repo has already paid for
    that lesson once in the flex-prefill path.  `sample_active_codes` guarantees it by
    construction (it returns index+1, and with round granularity a multiple of `slots`),
    and __init__ rejects a prefix distribution that could produce 0."""
    if active_codes is None:
        return torch.ones((batch, positions), dtype=torch.bool, device=device)
    index = torch.arange(positions, device=device).unsqueeze(0)
    return index < active_codes.unsqueeze(1)


# ============================================================================================
# the quantizer
# ============================================================================================

class SupportConditionedRVQ(nn.Module):
    """Round-causal, support-conditioned vector quantizer.

    Port of the reference class of the same name; see the file header for the exact
    kept/changed list.  The serialized result is a terse sequence of categorical ids.  Round
    queries revisit the source support and prior codes; nothing subtracts a rounded vector
    from a latent."""

    # SIMVQ (arXiv:2411.02038) was implemented here as a three-way config choice
    # off/per_position/shared and is DELETED, 2026-07-25.  Two independent reasons, and
    # either alone is sufficient: (a) every number that motivated it and every number that
    # measured it was taken on the 1-bit bit-packed corpus, so the whole six-arm result is
    # void; (b) it was a codebook reparameterization offered as an ALTERNATIVE, and the
    # study has none.  What survives is the diagnosis it was a response to, which is a
    # property of the code and not of the corpus: `codebook_loss` is ||selected - sg(q)||^2
    # and `selected` is a GATHER, so its backward scatters gradient into the argmax
    # winner's row and nowhere else, and an entry that is never selected never moves.
    # There is still NO anti-collapse machinery in this file (no EMA codebook, no dead-code
    # restarts, no rotation trick, no entropy bonus).  If the codebook collapses on the
    # continuous-tone corpus, this is where that is demonstrated, from scratch.

    def __init__(self, *, width, heads, ff_mult, slots, rounds, codebook_size,
                 code_dimension, selection, norm_kind):
        super().__init__()
        if selection not in SELECTION_KINDS:
            raise ConfigError(f"srvq selection must be one of {SELECTION_KINDS}, got {selection!r}")
        self.width, self.heads = width, heads
        self.slots, self.rounds = slots, rounds
        self.codebook_size, self.code_dimension = codebook_size, code_dimension
        self.selection = selection
        self.code_count = slots * rounds

        self.slot_queries = nn.Parameter(torch.empty(slots, width))
        self.round_embeddings = nn.Parameter(torch.empty(rounds, width))
        self.codebooks = nn.Parameter(
            torch.empty(rounds, slots, codebook_size, code_dimension))
        if selection == "categorical":
            self.code_bias = nn.Parameter(torch.zeros(rounds, slots, codebook_size))
        else:
            self.register_parameter("code_bias", None)

        self.code_to_model = nn.Linear(code_dimension, width, bias=False)
        self.query_to_code = nn.Linear(width, code_dimension, bias=False)
        self.support_attention = nn.ModuleList(_Attention(width, heads) for _ in range(rounds))
        # round 0 has no prior codes; the reference builds `rounds` prior-attention modules
        # and leaves index 0 unused.  Building `rounds - 1` instead would renumber every
        # subsequent module and make a checkpoint from the reference unloadable, so the
        # unused slot is kept and never called.
        self.prior_attention = nn.ModuleList(_Attention(width, heads) for _ in range(rounds))
        self.attention_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(rounds))
        self.feed_forward_norms = nn.ModuleList(getnorm(norm_kind, shape=width) for _ in range(rounds))
        self.feed_forwards = nn.ModuleList(
            _SwiGLUFeedForward(width, ff_mult) for _ in range(rounds))
        self.query_norm = getnorm(norm_kind, shape=code_dimension)

        nn.init.normal_(self.slot_queries, std=width ** -0.5)
        nn.init.normal_(self.round_embeddings, std=width ** -0.5)
        nn.init.normal_(self.codebooks, std=code_dimension ** -0.5)

    def forward(self, support, *, source_present, active_codes=None, teacher_codes=None,
                sample=False, generator=None):
        """support [B, S, width]; source_present [B, S] bool.

        `active_codes` [B] int (nested prefix length in CODE POSITIONS), `teacher_codes`
        [B, rounds, slots] int, `sample` a python bool.  All three are python-level or
        whole-tensor: no branch here reads a tensor VALUE."""
        batch = support.size(0)
        present = _prefix_presence(batch=batch, positions=self.code_count,
                                   device=support.device, active_codes=active_codes)

        prior_vectors, prior_presence = [], []
        logits_by_round, codes_by_round, queries_by_round = [], [], []
        selected_by_round, straight_through_by_round = [], []
        codebook_losses, commitment_losses = [], []

        base_slots = self.slot_queries.unsqueeze(0).expand(batch, -1, -1)
        for r in range(self.rounds):
            # --- fresh queries from the COMPLETE source support, every round -------------
            query = base_slots + self.round_embeddings[r]
            query = query + self.support_attention[r](query, support, key_mask=source_present)
            if prior_vectors:
                # --- and from explicitly-present codes of rounds < r ONLY ----------------
                prior = torch.cat(prior_vectors, dim=1)
                prior_mask = torch.cat(prior_presence, dim=1)
                query = query + self.prior_attention[r](query, prior, key_mask=prior_mask)
            query = self.attention_norms[r](query)
            query = query + self.feed_forwards[r](self.feed_forward_norms[r](query))
            code_query = self.query_norm(self.query_to_code(query))

            # --- selection: 2 q.t - ||t||^2 is argmin ||q - t||^2 up to a q-only constant -
            table = self.codebooks[r]
            table_norm_squared = table.float().square().sum(dim=-1)
            score = 2.0 * torch.einsum("bsd,skd->bsk", code_query.float(), table.float())
            score = score - table_norm_squared.unsqueeze(0)
            if self.code_bias is not None:
                score = score + self.code_bias[r].unsqueeze(0)

            if teacher_codes is not None:
                codes = teacher_codes[:, r].to(torch.int64)
            elif sample:
                probabilities = score.float().softmax(dim=-1)
                codes = torch.multinomial(
                    probabilities.reshape(-1, self.codebook_size), 1, generator=generator,
                ).reshape(batch, self.slots)
            else:
                codes = score.argmax(dim=-1)

            gather_index = codes[..., None, None].expand(
                batch, self.slots, 1, self.code_dimension)
            selected = table.unsqueeze(0).expand(batch, -1, -1, -1).gather(
                2, gather_index).squeeze(2)
            # WRITTEN AS `selected.detach() + (code_query - code_query.detach())` AND NOT
            # AS the reference's `code_query + (selected - code_query).detach()`.  The two
            # have the same gradient exactly -- d/d code_query = 1, d/d table = 0 -- and
            # the same forward value in exact arithmetic.  In FLOAT they do not: a + (b - a)
            # is not b, it is b plus a rounding error.  That error is the difference between
            # the decode invariant holding exactly and holding approximately, because the
            # decoder reaches the table through `lookup`, which returns b itself.  A
            # load-bearing invariant checked with a tolerance is an invariant with an
            # argument attached, so the forward value is made exact instead.
            straight_through = selected.detach() + (code_query - code_query.detach())

            begin = r * self.slots
            round_present = present[:, begin:begin + self.slots]
            normalizer = round_present.sum().clamp_min(1).to(torch.float32)
            weight = round_present.unsqueeze(-1).to(torch.float32)
            codebook_losses.append(
                ((selected - code_query.detach()).float().square() * weight).sum()
                / (normalizer * self.code_dimension))
            commitment_losses.append(
                ((code_query - selected.detach()).float().square() * weight).sum()
                / (normalizer * self.code_dimension))

            prior_vectors.append(
                self.code_to_model(straight_through)
                + self.slot_queries.unsqueeze(0)
                + self.round_embeddings[r])
            prior_presence.append(round_present)
            logits_by_round.append(score)
            codes_by_round.append(codes)
            queries_by_round.append(code_query)
            selected_by_round.append(selected)
            straight_through_by_round.append(straight_through)

        return QuantizedCodes(
            codes=torch.stack(codes_by_round, dim=1),
            present=present.reshape(batch, self.rounds, self.slots),
            logits=torch.stack(logits_by_round, dim=1),
            queries=torch.stack(queries_by_round, dim=1),
            selected_vectors=torch.stack(selected_by_round, dim=1),
            straight_through_vectors=torch.stack(straight_through_by_round, dim=1),
            # UNWEIGHTED (deviation 2): the weights ride in SRVQOutput.loss_terms.
            codebook_loss=torch.stack(codebook_losses).mean(),
            commitment_loss=torch.stack(commitment_losses).mean(),
        )

    def lookup(self, codes):
        """[B, rounds, slots] int64 -> [B, rounds, slots, code_dimension] table rows.

        The codes-only path: reconstruct from ids alone, with no encoder and no support."""
        batch = codes.size(0)
        index = codes.to(torch.int64)[..., None, None].expand(
            batch, self.rounds, self.slots, 1, self.code_dimension)
        # THE SAME TABLE THE ENCODER SELECTED FROM.  The reference's `get_codebook_entry`
        # returns `self.embedding(indices)` -- the FROZEN basis, un-transformed -- which is
        # a bug there and would be a much worse one here, because this is the path
        # `decode_from_code_tokens` uses to render a t5's emitted code stream: the decoder
        # would be handed vectors the quantizer never produced.
        full = self.codebooks
        table = full.unsqueeze(0).expand(batch, -1, -1, -1, -1)
        return table.gather(3, index).squeeze(3)


# ============================================================================================
# code vector -> one atom: a position and an fp4 amplitude
# ============================================================================================

class _CoefficientAtoms(nn.Module):
    """Turns a selected codebook vector into ONE ATOM -- a position in its round's
    coefficient set and an fp4 amplitude to put there -- and a round's slots into the
    contribution field over that round's bands.

    A position is (channel, band, row, column) and the score is the SUM of four inner
    products against four key tables.  Additive over the axes means the joint softmax over
    the round's positions factorises into four independent softmaxes and the joint argmax
    into four independent argmaxes, so the finest round's 73,728-way choice is a 3-, a 3-,
    a 64- and a 128-way one.  Any single position is still reachable, which is the whole
    requirement on a slot.

    The row and column tables are SHARED across rounds and sliced to the round's band
    shape.  A round's own identity is already in the query (`round_embeddings`) and in its
    own codebook, so a per-round table would be a second copy of a distinction that is
    already made, at the cost of one table per scale.

    THE AMPLITUDE is a linear readout of the SAME vector, at whatever precision the model
    trains in.  It is a readout rather than its own table so that an atom is one thing: the
    entry's vector determines where it goes and how big it is, and there is no second
    parameter with an initialisation of its own to justify.  It is NOT quantized -- what is
    transmitted is an index, already discrete and already log2(codebook_size) bits, and
    constraining the stored value would reduce the bitstream by exactly zero bits.

    ONE straight-through, and nowhere else.  The position field's forward value is the hard
    one-hot outer product and its backward is the soft one, so every position in the round
    receives gradient in proportion to what sits there.  The amplitude is continuous and
    needs no relaxation.  There is no temperature.

    Slots that land on the same position ADD.  Nothing is clamped -- two atoms on one
    coefficient is a legal thing for a dictionary to express, and clamping it would be the
    support-mask reading of a codec that no longer has a support mask."""

    # (approx, LH, HL, HH).  PROVENANCE: FORCED -- a separable 2-D decomposition level has
    # exactly these four bands and no others; wavelets.band_slices names the same four.
    BAND_KINDS = 4

    def __init__(self, *, channels, code_dimension, max_band_height, max_band_width):
        super().__init__()
        self.channel_keys = nn.Parameter(torch.empty(channels, code_dimension))
        self.band_keys = nn.Parameter(torch.empty(self.BAND_KINDS, code_dimension))
        self.row_keys = nn.Parameter(torch.empty(max_band_height, code_dimension))
        self.col_keys = nn.Parameter(torch.empty(max_band_width, code_dimension))
        self.amplitude_readout = nn.Linear(code_dimension, 1, bias=False)
        # PROVENANCE: REFERENCE -- the reference SupportConditionedRVQ initialises the
        # codebook these keys are matched against at normal(std=code_dimension**-0.5)
        # (iji_model/model.py); a key table drawn from a different scale would put the
        # initial scores at a different temperature than the selection scores they share a
        # vector with.
        for p in (self.channel_keys, self.band_keys, self.row_keys, self.col_keys):
            nn.init.normal_(p, std=code_dimension ** -0.5)

    @staticmethod
    def _axis(vectors, keys):
        """[B, S, D] x [n, D] -> (softmax, one-hot argmax), both [B, S, n]."""
        score = vectors @ keys.t()
        hard = F.one_hot(score.argmax(dim=-1), score.size(-1)).to(score.dtype)
        return score.softmax(dim=-1), hard

    @staticmethod
    def _outer(channel, band, row, col, weight):
        """the four axis distributions -> [B, channels, bands, rows, cols], summed over
        slots.  `weight` [B, S] carries the presence prefix and the atom amplitude."""
        a = channel.unsqueeze(-1) * band.unsqueeze(-2) * weight[..., None, None]
        g = row.unsqueeze(-1) * col.unsqueeze(-2)
        return torch.einsum("bsck,bshw->bckhw", a, g)

    def amplitudes(self, vectors):
        """[B, slots, D] -> [B, slots] atom amplitudes, in coefficient units."""
        return self.amplitude_readout(vectors).squeeze(-1)

    def forward(self, vectors, present, *, band_lo, band_hi, height, width):
        """vectors [B, slots, D], present [B, slots] float -> two fields over the round's
        bands, both [B, channels, band_hi - band_lo, height, width]:

            contribution -- the summed atom amplitudes, in coefficient units
            support      -- 1 where at least one slot landed, for telemetry only
        """
        bands = self.band_keys[band_lo:band_hi]
        pc, hc = self._axis(vectors, self.channel_keys)
        pb, hb = self._axis(vectors, bands)
        py, hy = self._axis(vectors, self.row_keys[:height])
        px, hx = self._axis(vectors, self.col_keys[:width])
        amplitude = present * self.amplitudes(vectors)
        # The two branches carry DIFFERENT gradients on purpose.  `hard` is the forward
        # value and the amplitude's gradient path -- exact, and localised at the position
        # the atom actually landed on.  `soft` is the position scores' gradient path, at a
        # detached amplitude, so an amplitude does not get a second gradient through the
        # relaxation it is not responsible for.
        soft = self._outer(pc, pb, py, px, amplitude.detach())
        hard = self._outer(hc, hb, hy, hx, amplitude)
        contribution = hard + soft - soft.detach()
        with torch.no_grad():
            support = self._outer(hc, hb, hy, hx, present).clamp(max=1.0)
        return contribution, support


# ============================================================================================
# the codec
# ============================================================================================

class SRVQCodec(nn.Module):
    """THE codec:

        samples --CDF 9/7--> coefficients --codes--> sparse support --W^-1--> samples

    Config is the nested `srvq` block; see srvq_schema.SRVQ_SCHEMA for every key, its type,
    range, default and doc.  Every value is read here by VALUE through config_utils, at
    construction, once."""

    # THE TELEMETRY CONTRACT, stated once so the trainer routes by NAME rather than by
    # inspecting a shape every step.  The scalar half goes to loader.DeferredScalarLog
    # (one log column each); the array half is [rounds, slots] except the *_round keys,
    # which are [rounds], and goes to loader.DeferredArrayLog.  A split that drifts from
    # the thing it splits is a log file full of zeros with nothing to say so, which is what
    # `telemetry_array_shapes` and TELEMETRY_SCALAR_KEYS are read against.
    TELEMETRY_SCALAR_KEYS = (
        "srvq/util_frac", "srvq/perplexity", "srvq/dead_codes", "srvq/batch_perplexity",
        "srvq/recon_rmse8", "srvq/recon_psnr", "srvq/recon_w1_8", "srvq/active_code_frac",
        "srvq/support_energy_frac", "srvq/null_rmse8", "srvq/null_psnr",
        "srvq/null_energy_frac",
    )
    TELEMETRY_ARRAY_KEYS = (
        "srvq/util_frac_slot", "srvq/perplexity_slot", "srvq/dead_codes_slot",
        "srvq/batch_perplexity_slot", "srvq/util_frac_round",
        "srvq/support_frac_round", "srvq/support_energy_frac_round",
    )

    def __init__(self, config: Mapping):
        super().__init__()
        self.config = dict(config)
        c = self.config

        # THE PAGE IS THE RENDERER'S PAGE AND THE PATCH IS THE RENDERER'S PATCH. these
        # are not choices this file makes; image_arms.PAGE_W/PAGE_H/PATCH/N_CH fix them,
        # and a config that disagrees with the corpus it reads will fail on the first
        # batch's reshape rather than silently model a different image.
        self.page_h = cfg_get(c, "page_height", types=int)
        self.page_w = cfg_get(c, "page_width", types=int)
        self.channels = cfg_get(c, "channels", types=int)
        # ONE square patch edge, not a (height, width) pair. the pair existed to express
        # non-square tiles, which existed to express a glyph-shaped prior on a 1-bit
        # raster; there is no such prior on a continuous-tone RGB page and a rectangular
        # patch would be an unmotivated inductive-bias choice.
        self.patch = cfg_get(c, "patch", types=int)
        if self.page_h % self.patch or self.page_w % self.patch:
            raise ConfigError(
                f"srvq patch {self.patch} does not divide the page "
                f"{self.page_h}x{self.page_w}")
        self.grid_h, self.grid_w = self.page_h // self.patch, self.page_w // self.patch
        self.tokens = self.grid_h * self.grid_w
        self.features = self.patch * self.patch * self.channels

        # --- THE TRANSFORM, AND THE SCALE HIERARCHY THE ROUNDS ARE ------------------------
        # `levels` is the only shape key of the front end; `rounds` is not a key.
        #
        # PROVENANCE of `levels`: SEARCHED, declared as `model_config.srvq.levels` in
        # lint_study_choices.SEARCH with the stated default 7.  It sets the number of
        # rounds, hence the token count, hence the rate, and the rate is the quantity this
        # study MEASURES at matched distortion -- so it is a search axis by definition.
        # 7 is the deepest a 128x256 page admits and that is a fact about the shape, but
        # USING the deepest is a choice and was tagged FORCED once by pointing at the
        # ceiling instead of at the decision to sit on it.  The deepest bands are shorter
        # than the 9-tap filter, so their coefficients are mostly boundary; that shows up in
        # `srvq/support_energy_frac_round` rather than being hidden behind a shallower cap.
        #
        # PROVENANCE of the identity rounds == levels + 1: FORCED -- the constraint is the
        # specification's own sentence, "round r selects support within decomposition level
        # r, coarse to fine".  A `levels`-level separable decomposition has exactly `levels`
        # detail scales plus one approximation and every coefficient of the Mallat plane
        # belongs to exactly one of them (wavelets.level_map), so any other count leaves a
        # scale with no round or a round with no scale.
        self.levels = cfg_get(c, "levels", types=int)
        structural = max_levels(self.page_h, self.page_w)
        if not 1 <= self.levels <= structural:
            raise ConfigError(
                f"srvq levels={self.levels} is outside [1, {structural}] for a "
                f"{self.page_h}x{self.page_w} page: past {structural} an axis drops below "
                f"2 samples and wavelets.wavedec2 raises")
        self.rounds = self.levels + 1
        self.round_geometry = self._build_round_geometry()

        self.width = cfg_get(c, "width", types=int)
        self.heads = cfg_get(c, "heads", types=int)
        self.ff_mult = cfg_get(c, "ff_mult", 4, types=int)
        self.slots = cfg_get(c, "slots", types=int)
        self.code_count = self.slots * self.rounds
        self.codebook_size = cfg_get(c, "codebook_size", types=int)
        self.code_dimension = cfg_get(c, "code_dimension", types=int)
        self.code_token_base = cfg_get(c, "code_token_base", 0, types=int)
        norm_kind = cfg_choice(c, "norm", NORM_KINDS, default="rmsnorm")
        selection = cfg_choice(c, "selection", SELECTION_KINDS, default="nearest")

        self.encoder = _SupportEncoder(
            tokens=self.tokens, features=self.features, width=self.width, heads=self.heads,
            layers=cfg_get(c, "encoder_layers", types=int), ff_mult=self.ff_mult,
            norm_kind=norm_kind)
        self.quantizer = SupportConditionedRVQ(
            width=self.width, heads=self.heads, ff_mult=self.ff_mult, slots=self.slots,
            rounds=self.rounds, codebook_size=self.codebook_size,
            code_dimension=self.code_dimension, selection=selection, norm_kind=norm_kind)
        self.atoms = _CoefficientAtoms(
            channels=self.channels, code_dimension=self.code_dimension,
            max_band_height=max(g["height"] for g in self.round_geometry),
            max_band_width=max(g["width"] for g in self.round_geometry))

        # --- objective weights: they travel with their terms, never folded in -------------
        self.reconstruction_weight = float(cfg_get(c, "reconstruction_weight", 1.0,
                                                   types=(int, float)))
        self.codebook_weight = float(cfg_get(c, "codebook_weight", 1.0, types=(int, float)))
        self.commitment_weight = float(cfg_get(c, "commitment_weight", 0.25,
                                               types=(int, float)))
        # THERE IS NO ink_pos_weight, NO DECISION THRESHOLD AND NO BINARY DECISION.  the
        # reconstruction objective is mean squared error against continuous samples in
        # [0, 1]; there is nothing to threshold, so there is nothing to disagree about.

        # --- presence-prefix curriculum ---------------------------------------------------
        # ROUND granularity, always. see deviation 3 in the file header: slots within a
        # round are computed jointly, so a mid-round cut declares absent some slots
        # produced by the same op as the slots kept. `prefix_depth_granularity` was a
        # config key offering the reference's position granularity and is DELETED.
        probs = cfg_get(c, "prefix_depth_probabilities", types=list)
        if len(probs) != self.rounds:
            raise ConfigError(
                f"srvq prefix_depth_probabilities has {len(probs)} entries; it must have "
                f"one per round ({self.rounds}); entry i weights a prefix of i+1 rounds")
        if any((not isinstance(p, (int, float))) or isinstance(p, bool) or p < 0
               for p in probs):
            raise ConfigError("srvq prefix_depth_probabilities must be non-negative numbers")
        if float(sum(probs)) <= 0.0:
            raise ConfigError(
                "srvq prefix_depth_probabilities sum to 0; every prefix depth would be "
                "impossible and torch.multinomial would raise on the first step")
        self.register_buffer("prefix_depth_probabilities",
                             torch.tensor([float(p) for p in probs], dtype=torch.float32),
                             persistent=False)

        # --- utilization telemetry.  INSTRUMENT, NOT CONTROLLER --------------------------
        # Nothing in any forward path reads this buffer, and no parameter is ever written
        # from it.  See the header: there is no anti-collapse machinery in this file.
        self.utilization_ema_decay = float(cfg_get(c, "utilization_ema_decay", 0.99,
                                                   types=(int, float)))
        if not 0.0 <= self.utilization_ema_decay < 1.0:
            raise ConfigError("srvq utilization_ema_decay must be in [0, 1)")
        self.dead_code_threshold = float(cfg_get(c, "dead_code_threshold", 1e-3,
                                                 types=(int, float)))
        self.register_buffer(
            "code_usage_ema",
            torch.zeros(self.rounds, self.slots, self.codebook_size, dtype=torch.float32),
            persistent=True)

        # every shape assertion this module could ever want lives here, at construction.
        if self.width % self.heads:
            raise ConfigError(f"srvq width {self.width} not divisible by heads {self.heads}")
        if self.code_token_base < 0:
            raise ConfigError("srvq code_token_base must be >= 0")

    # -- the scale hierarchy ------------------------------------------------------------------

    def _build_round_geometry(self):
        """One entry per round, in round order, describing where that round's coefficients
        live in the packed Mallat plane.

        Round 0 is the approximation LL_n (one band); round r >= 1 is the (LH, HL, HH)
        triple at decomposition level r, coarse to fine, which is `wavelets.band_slices`'
        ("lh"|"hl"|"hh", r - 1) and matches `Subbands.details` indexing and
        `wavelets.level_map == r`."""
        sl = band_slices(self.page_h, self.page_w, self.levels)
        rows, cols = sl["approx"]
        geometry = [{"band_lo": 0, "band_hi": 1,
                     "height": rows.stop - rows.start, "width": cols.stop - cols.start,
                     "slices": [(rows, cols)]}]
        for level in range(self.levels):
            slices = [sl[(name, level)] for name in ("lh", "hl", "hh")]
            heights = {r.stop - r.start for r, _ in slices}
            widths = {c.stop - c.start for _, c in slices}
            if len(heights) != 1 or len(widths) != 1:
                # The three bands of one level differ in shape exactly when that level's
                # input has an odd axis, and then a row/column distribution shared across
                # the triple would address rows that only two of the three bands have.
                raise ConfigError(
                    f"srvq levels={self.levels} puts an odd axis at level {level + 1} of a "
                    f"{self.page_h}x{self.page_w} page, so its LH/HL/HH bands have "
                    f"different shapes ({sorted(heights)}x{sorted(widths)}) and one "
                    f"position distribution cannot address all three")
            geometry.append({"band_lo": 1, "band_hi": 1 + len(slices),
                             "height": heights.pop(), "width": widths.pop(),
                             "slices": slices})
        return geometry

    def positions_per_round(self):
        """[rounds] python ints: how many coefficients round r may select from.

        The support SIZE per round is `slots` (or fewer, when two slots collide); this is
        the set it is drawn from, and the two together are the sparsity the specification
        asks the codec to be good at."""
        return [self.channels * (g["band_hi"] - g["band_lo"]) * g["height"] * g["width"]
                for g in self.round_geometry]

    def analyze(self, samples):
        """[B, page_h, page_w, channels] samples -> [B, channels, page_h, page_w] packed
        CDF 9/7 coefficients (Mallat layout, LL in the top-left).

        The channel axis moves to the front because the transform is 2-D over the last two
        dims and the three channels are transformed independently; the plane has exactly as
        many coefficients as the raster has samples, which is what makes "a change of basis,
        not a change of size" checkable by inspection."""
        planes = samples.permute(0, 3, 1, 2)
        return to_mallat(wavedec2(planes, self.levels))

    def synthesize(self, coefficients):
        """The inverse of `analyze`: [B, channels, page_h, page_w] -> samples."""
        bands = from_mallat(coefficients, self.levels,
                            shape=(self.page_h, self.page_w))
        return waverec2(bands).permute(0, 2, 3, 1)

    def coefficients_to_support(self, coefficients):
        """[B, channels, page_h, page_w] -> [B, tokens, features], the encoder's input.

        Patch-major (row-major over the patch grid), then row-major within the patch, then
        channel.  The channel axis is INSIDE the feature vector rather than being a batch
        axis: the three channels of a subpixel-antialiased glyph edge are correlated by
        construction (see image_arms arm 2), and a codec that scored them independently
        could not see that correlation."""
        b = coefficients.size(0)
        x = coefficients.permute(0, 2, 3, 1)
        x = x.reshape(b, self.grid_h, self.patch, self.grid_w, self.patch, self.channels)
        return x.permute(0, 1, 3, 2, 4, 5).reshape(b, self.tokens, self.features)

    def atom_field(self, code_vectors, present):
        """[B, rounds, slots, code_dimension] + [B, rounds, slots] bool ->
        (contribution, support), each [B, channels, page_h, page_w].

        `contribution` IS the coefficient plane the codes reconstruct -- there is nothing
        further to apply to it.  `support` is 1 where at least one atom landed and exists
        for telemetry only."""
        b = code_vectors.size(0)
        field = code_vectors.new_zeros(b, self.channels, self.page_h, self.page_w)
        support = torch.zeros_like(field)
        for r, g in enumerate(self.round_geometry):
            contribution, hit = self.atoms(
                code_vectors[:, r], present[:, r].to(code_vectors.dtype),
                band_lo=g["band_lo"], band_hi=g["band_hi"],
                height=g["height"], width=g["width"])
            for j, (rows, cols) in enumerate(g["slices"]):
                field[:, :, rows, cols] = contribution[:, :, j]
                support[:, :, rows, cols] = hit[:, :, j]
        return field, support

    @torch.no_grad()
    def magnitude_null(self, coefficients, present):
        """THE NULL: top-k by magnitude, at the same per-round budget the codec spent.

        Round r keeps its `slots` largest-magnitude coefficients (all of them, when the
        round holds fewer than `slots`) and keeps nothing in a round the presence prefix
        declared absent.  Nothing quantizes them, because nothing quantizes the codec's
        amplitudes either -- the ONLY difference between the two is WHICH coefficients each
        one keeps, which is the only way a null is worth reporting.

        The null is a DISTORTION reference, not a rate reference.  It is the best any
        support of that size can do, so the codec beating it would mean the dictionary
        found coefficients that matter more than the largest ones; the codec losing to it
        is the honest outcome the specification names.  Pricing it would need a value
        precision, which is the question the dictionary answers by not asking it -- see
        tools/describe_study.py, which quotes the null's SUPPORT SIZE and its address-only
        information floor and multiplies nothing by an invented value width.

        The budget is a CEILING on what the codec spent, because two of the codec's slots
        may collide on one position and the null's never do."""
        b = coefficients.size(0)
        plane = torch.zeros_like(coefficients)
        for r, g in enumerate(self.round_geometry):
            band = torch.stack([coefficients[:, :, rows, cols]
                                for rows, cols in g["slices"]], dim=2)
            flat = band.reshape(b, -1)
            k = min(self.slots, flat.size(1))
            keep = torch.zeros_like(flat)
            keep.scatter_(1, flat.abs().topk(k, dim=1).indices, 1.0)
            keep = (keep * present[:, r, :1].to(flat.dtype)).reshape(band.shape)
            for j, (rows, cols) in enumerate(g["slices"]):
                plane[:, :, rows, cols] = coefficients[:, :, rows, cols] * keep[:, :, j]
        return plane

    # -- shape helpers ---------------------------------------------------------------------

    def telemetry_array_shapes(self):
        """{name: shape} for TELEMETRY_ARRAY_KEYS, so the array sidecar can size its
        pinned buffer at construction rather than from the first batch it happens to
        see."""
        per_round = {"srvq/util_frac_round", "srvq/support_frac_round",
                     "srvq/support_energy_frac_round"}
        return {k: ((self.rounds,) if k in per_round else (self.rounds, self.slots))
                for k in self.TELEMETRY_ARRAY_KEYS}

    def addressing(self):
        """The budget, per round, as arithmetic -- no data and no forward pass.

        Each entry: how many positions the round holds, how many its dictionaries can ever
        REACH (slots * codebook_size, before collisions), how many can be occupied AT ONCE
        (slots), and the bits the round's tokens cost.  The point of printing it is that
        `sum(bits)` and `code_count * log2(codebook_size)` are the same number and the
        reachability column is where the capacity ceiling shows up."""
        rows = []
        for n in self.positions_per_round():
            rows.append({
                "positions": n,
                "reachable": min(self.slots * self.codebook_size, n),
                "reachable_ceiling": min(1.0, self.slots * self.codebook_size / n),
                "simultaneous": min(self.slots, n),
                "token_bits": self.slots * math.log2(self.codebook_size),
            })
        return rows

    @torch.no_grad()
    def reachable_positions(self):
        """[rounds] int64 device tensor: how many DISTINCT positions each round's
        dictionaries actually map to, on the parameters as they currently stand.

        `addressing()['reachable']` is the ceiling; this is the realised value, and the gap
        between them is entries that collide on a position. At initialisation the gap is
        large, and it is a utilization number rather than a defect -- it belongs beside
        `srvq/dead_codes`, and like every utilization number here it is reported and never
        acted on.

        A DIAGNOSTIC, not a step: it runs over the whole codebook, it is called by
        tools/describe_study.py, and nothing in any forward path reads it."""
        counts = []
        for r, g in enumerate(self.round_geometry):
            vectors = self.quantizer.codebooks[r].reshape(-1, self.code_dimension)
            bands = self.atoms.band_keys[g["band_lo"]:g["band_hi"]]
            channel = (vectors @ self.atoms.channel_keys.t()).argmax(dim=-1)
            band = (vectors @ bands.t()).argmax(dim=-1)
            row = (vectors @ self.atoms.row_keys[:g["height"]].t()).argmax(dim=-1)
            col = (vectors @ self.atoms.col_keys[:g["width"]].t()).argmax(dim=-1)
            nb, h, w = g["band_hi"] - g["band_lo"], g["height"], g["width"]
            index = ((channel * nb + band) * h + row) * w + col
            hit = torch.zeros(self.channels * nb * h * w, device=index.device)
            hit.scatter_(0, index, 1.0)
            counts.append(hit.sum().to(torch.int64))
        return torch.stack(counts)

    def rate_bits_per_page(self):
        """THE WHOLE RATE: code_count * log2(codebook_size) bits, and there is nothing else.

        The bitstream is the code indices.  Not indices plus values, not indices plus block
        exponents, not indices plus anything -- an index is already discrete and already
        log2(codebook_size) bits, and the atom it names carries its own position and its own
        amplitude out of a dictionary that is model weights, amortized over the corpus and
        transmitted zero times.

        Arithmetic on the code layout, so it needs no data.  It is a RESULT and never a
        constraint -- the comparison against JPEG XL q90 holds q90's DISTORTION and counts
        what each codec spends to reach it."""
        return self.code_count * math.log2(self.codebook_size)

    def sample_active_codes(self, batch, *, device=None, generator=None):
        """Draw explicit nested-prefix lengths from the configured distribution -> [B] int64.

        Reference: `SRVQChannel.sample_active_codes`.  The `+1`, and the `*slots` that
        makes the cut a ROUND boundary, is what guarantees active_codes >= slots >= 1,
        which is what keeps the prior-code attention from ever seeing a fully masked key
        row.  Entry i of the distribution weights a prefix of i+1 rounds.  Called by the
        TRAINER, once per step, outside the compiled region; it allocates a [B] device
        tensor and syncs nothing."""
        p = self.prefix_depth_probabilities
        if device is not None and p.device != device:
            p = p.to(device)
        drawn = torch.multinomial(p, batch, replacement=True, generator=generator)
        return (drawn + 1) * self.slots

    def build_decoder_stream(self, code_tokens, *, seq_len, pad_token_id, eos_token_id,
                             active_codes=None):
        """[B, code_count] code ids -> (targets, decoder_input_ids), both [B, seq_len] int64.

        THIS IS THE SEAM WHERE A TARGET STOPS BEING DATA.  Under the analytic tokenizer the
        decoder targets were a column of the npz; here they are an argmax over this
        module's own parameters, rebuilt every step.  The row is laid out exactly as
        `paired_loader`'s is, so every mask, every convention and every downstream assert
        keeps meaning what it meant:

            targets            [ c_0 ... c_{n-1}  eos  pad ... ]
            decoder_input_ids  [ pad  c_0 ... c_{n-1}  eos  pad ... ]

        i.e. decoder_input_ids is targets rolled right by one with a pad rolled in, which is
        `t5_utils`' convention and the "position 0's decoder input is the rolled-in pad"
        invariant that mtp_head._select_anchors depends on (it forces anchors >= 1 so that
        no attention row is fully masked).  Padding is trailing-only, which is the other
        invariant paired_loader.validate_decoder_pad_convention exists to pin.

        `active_codes` [B] is the presence prefix the curriculum drew.  n = active_codes
        TRUNCATES the target row to the depth the codec was actually run at.  That is not
        cosmetic: with a prefix draw, rounds >= the drawn depth were computed but declared
        absent, the decoder never consumed them and the reconstruction loss never saw them,
        so their argmax ids are not the ids a full-depth encode would have produced.
        Training the trunk to predict them would be training it on noise.  None = every
        code present, the full 'code_count' row.

        Static shapes, tensor-only, no host sync and no python branch on a tensor value.
        The one python comparison is `seq_len` against `code_count`, two construction-time
        ints -- the same kind of check mtp_head.forward makes on len(borrowed_kvs)."""
        if seq_len < self.code_count + 2:
            raise ConfigError(
                f"seq_len {seq_len} cannot hold the decoder row: 1 rolled-in pad + "
                f"code_count {self.code_count} codes + 1 eos = {self.code_count + 2}")
        b, dev = code_tokens.size(0), code_tokens.device
        codes = code_tokens.to(torch.int64)
        body = torch.cat(
            [codes, torch.full((b, seq_len - self.code_count), pad_token_id,
                               dtype=torch.int64, device=dev)], dim=1)
        if active_codes is None:
            n = torch.full((b, 1), self.code_count, dtype=torch.int64, device=dev)
        else:
            n = active_codes.to(device=dev, dtype=torch.int64).reshape(b, 1)
        pos = torch.arange(seq_len, device=dev)[None, :]
        targets = torch.where(pos < n, body,
                              torch.full_like(body, pad_token_id))
        targets = torch.where(pos == n, torch.full_like(body, eos_token_id), targets)
        # roll right by one with a pad rolled in. written as a cat rather than
        # torch.roll + an in-place write to column 0, which is the same row without the
        # mutation -- and without depending on the last column happening to be pad.
        decoder_input_ids = torch.cat(
            [torch.full((b, 1), pad_token_id, dtype=torch.int64, device=dev),
             targets[:, :-1]], dim=1)
        return targets, decoder_input_ids

    # -- telemetry --------------------------------------------------------------------------

    @torch.no_grad()
    def _update_and_report_utilization(self, codes, present):
        """codes/present [B, rounds, slots] -> detached device tensors.  No sync, no format.

        `present` matters: a code position that the presence prefix declared absent was
        still ARGMAXed (slots in a round are computed jointly), and counting it would
        overstate utilization at shallow prefix depths."""
        rs, k = self.rounds * self.slots, self.codebook_size
        flat = codes.reshape(-1, rs).transpose(0, 1).contiguous()          # [R*S, B]
        w = present.reshape(-1, rs).transpose(0, 1).to(torch.float32)      # [R*S, B]
        counts = torch.zeros(rs, k, dtype=torch.float32, device=codes.device)
        counts.scatter_add_(1, flat, w)

        batch_p = counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)
        batch_perplexity = torch.exp(
            -(batch_p * torch.log(batch_p.clamp_min(1e-12))).sum(dim=1))

        # EVAL BATCHES DO NOT MOVE THE EMA. d = 1.0 leaves the buffer exactly as it was
        # (mul by 1, add with alpha 0) while still reporting the window and this batch's
        # own perplexity, so a validation pass reads the instrument without writing to it.
        # written as a value rather than a branch: same kernels either way, nothing to
        # recompile, and no path where the update is silently skipped in training.
        d = self.utilization_ema_decay if self.training else 1.0
        self.code_usage_ema.mul_(d).add_(counts.reshape(self.rounds, self.slots, k),
                                         alpha=1.0 - d)
        ema = self.code_usage_ema
        ema_p = ema / ema.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        perplexity = torch.exp(-(ema_p * torch.log(ema_p.clamp_min(1e-12))).sum(dim=-1))
        alive = ema > self.dead_code_threshold
        util_slot = alive.to(torch.float32).mean(dim=-1)                   # [R, S]
        dead_slot = (~alive).sum(dim=-1).to(torch.float32)                 # [R, S]
        return {
            "srvq/util_frac_slot": util_slot,
            "srvq/util_frac_round": util_slot.mean(dim=-1),
            "srvq/util_frac": util_slot.mean(),
            "srvq/perplexity_slot": perplexity,
            "srvq/perplexity": perplexity.mean(),
            "srvq/dead_codes_slot": dead_slot,
            "srvq/dead_codes": dead_slot.sum(),
            "srvq/batch_perplexity_slot": batch_perplexity.reshape(self.rounds, self.slots),
            "srvq/batch_perplexity": batch_perplexity.mean(),
        }

    @torch.no_grad()
    def _report_reconstruction(self, samples, coefficients, support, recon, present):
        """Everything measured about the reconstruction, including the null it is measured
        AGAINST.  Detached device tensors; no sync, no formatting, no branch on a value.

        The two codecs are quoted on one scale on purpose: `srvq/recon_rmse8` is RMSE in
        8-bit code values against this codec's own input, which is the same definition
        image_arms.render_page uses for q90's round trip (`q90_rmse` / `q90_psnr`).  The
        reconstruction is clamped to the representable range FOR THE METRICS ONLY -- a
        number quoted against 8-bit sRGB may not credit or charge a codec for a sample that
        could not be stored -- and never for the objective."""
        target = samples.float()
        out = {}

        def pixel_metrics(prefix, image):
            err8 = (image.float().clamp(0.0, 1.0) - target) * 255.0
            mse8 = (err8 ** 2).mean()
            out[f"srvq/{prefix}_rmse8"] = mse8.sqrt()
            out[f"srvq/{prefix}_psnr"] = \
                10.0 * torch.log10(255.0 ** 2 / mse8.clamp_min(1e-12))

        pixel_metrics("recon", recon)
        null = self.magnitude_null(coefficients, present)
        pixel_metrics("null", self.synthesize(null))

        # THE PIXEL-DOMAIN WASSERSTEIN, and it is the only one of the specification's three
        # domains the corpus supports -- see the file header on why an SDF or an SVG target
        # would be a fit to a rasterisation wearing a ground truth's name.  A 1-D W1 between
        # two equal-size empirical samples is exactly the mean absolute difference of their
        # sorted values, so this is measured rather than approximated.  It is blind to where
        # a sample sits, which is why it is reported beside RMSE and not instead of it.
        b = samples.size(0)
        a = recon.float().clamp(0.0, 1.0).reshape(b, -1).sort(dim=-1).values
        t = target.reshape(b, -1).sort(dim=-1).values
        out["srvq/recon_w1_8"] = (a - t).abs().mean() * 255.0

        # ENERGY, which is the specification's own criterion ("the most energy ... at any
        # level of imposed sparsity"), per round and pooled, for the codec and for the null.
        energy = coefficients.float().square()
        total = energy.sum(dim=(1, 2, 3)).clamp_min(1e-12)
        null_support = (null != 0).to(energy.dtype)
        out["srvq/support_energy_frac"] = (
            (energy * support.float()).sum(dim=(1, 2, 3)) / total).mean()
        out["srvq/null_energy_frac"] = (
            (energy * null_support).sum(dim=(1, 2, 3)) / total).mean()

        kept, held = [], []
        for g in self.round_geometry:
            m = torch.stack([support[:, :, rows, cols] for rows, cols in g["slices"]], dim=2)
            e = torch.stack([energy[:, :, rows, cols] for rows, cols in g["slices"]], dim=2)
            kept.append(m.float().mean(dim=(1, 2, 3, 4)))
            held.append((e * m.float()).sum(dim=(1, 2, 3, 4)) / total)
        out["srvq/support_frac_round"] = torch.stack(kept, dim=0).mean(dim=-1)
        out["srvq/support_energy_frac_round"] = torch.stack(held, dim=0).mean(dim=-1)
        return out

    # -- forward ----------------------------------------------------------------------------

    def forward(self, samples, *, active_codes=None, teacher_codes=None, sample=False,
                generator=None, source_present=None):
        """samples [B, page_h, page_w, channels] float in [0, 1] -- the JPEG XL q90 decode,
        via `samples_from_uint8`.  Returns SRVQOutput.

        `source_present` defaults to all-true: the page is a fixed size and every patch
        token is real.  It is kept as an argument for faithfulness to the reference and
        because a future variable-size page would need it."""
        batch = samples.size(0)
        # THE PRE-TRANSFORMATION.  Everything downstream of here sees coefficients, not
        # pixels: the support encoder tiles the Mallat plane, the rounds address its scales,
        # and the reconstruction is the inverse transform of what survives.
        coefficients = self.analyze(samples)
        support_in = self.coefficients_to_support(coefficients)
        if source_present is None:
            source_present = torch.ones((batch, self.tokens), dtype=torch.bool,
                                        device=samples.device)
        support = self.encoder(support_in, source_present)
        q = self.quantizer(support, source_present=source_present,
                           active_codes=active_codes, teacher_codes=teacher_codes,
                           sample=sample, generator=generator)

        # A CODE IS AN ATOM: a position and an amplitude, both out of the codebook entry.
        # The ground-truth coefficients are read to build the encoder's support and to score
        # the result; not one of their values, and no function of them, reaches the
        # reconstruction.  That is the decode invariant, enforced by there being nothing
        # else to pass.
        field, support_mask = self.atom_field(q.straight_through_vectors, q.present)
        recon = self.synthesize(field)

        # THE ONE RECONSTRUCTION TERM.  mean squared error against continuous samples in
        # [0, 1].  The reconstruction is NOT squashed or clamped for the objective: an
        # inverse wavelet transform of a sparse fp4 field overshoots at edges (ringing),
        # that overshoot is real error, and clamping it would zero the gradient exactly on
        # the atoms whose absence caused it.
        recon_loss = F.mse_loss(recon.float(), samples.float())

        loss_terms = {
            "srvq_recon": (recon_loss, self.reconstruction_weight),
            "srvq_codebook": (q.codebook_loss, self.codebook_weight),
            "srvq_commit": (q.commitment_loss, self.commitment_weight),
        }
        telemetry = dict(self._update_and_report_utilization(q.codes, q.present))
        with torch.no_grad():
            telemetry.update(self._report_reconstruction(
                samples, coefficients, support_mask, recon, q.present))
            telemetry["srvq/active_code_frac"] = q.present.to(torch.float32).mean()

        return SRVQOutput(
            quantized=q,
            code_tokens=q.codes.reshape(batch, self.code_count) + self.code_token_base,
            code_present=q.present.reshape(batch, self.code_count),
            coefficients=coefficients,
            support=support_mask,
            reconstruction=recon,
            # {name: (tensor, weight)} -- LossBundle.aux shape, nothing pre-weighted.
            loss_terms=loss_terms,
            telemetry=telemetry,
        )

    # -- the codes-only reconstruction path (sampling / rendering) --------------------------

    def decode_from_code_tokens(self, code_tokens, *, present=None):
        """[B, code_count] vocab ids (as the t5 decoder emits them) ->
        [B, page_h, page_w, channels] reconstructed samples.

        THE WHOLE BITSTREAM AND NOTHING ELSE.  The ids carry the atoms -- position and
        amplitude both -- and there is no second argument, because there is nothing else in
        the stream.  No coefficients, no scales, no encoder, no ground truth: a t5's emitted
        code stream decodes to a picture on its own.

        `present` [B, code_count] bool defaults to all-true; pass a prefix mask to render a
        truncated code stream (the presence-prefix curriculum, and the scale ordering of the
        rounds, are exactly what make that a coarser picture rather than an arbitrary one).

        A caller that wants 8-bit sRGB does `(x.clamp(0, 1) * 255).round()` at the point of
        display, which is a display concern and not the codec's."""
        batch = code_tokens.size(0)
        codes = (code_tokens.to(torch.int64) - self.code_token_base).reshape(
            batch, self.rounds, self.slots)
        if present is None:
            present = torch.ones((batch, self.rounds, self.slots), dtype=torch.bool,
                                 device=code_tokens.device)
        else:
            present = present.reshape(batch, self.rounds, self.slots)
        field, _ = self.atom_field(self.quantizer.lookup(codes), present)
        return self.synthesize(field)
